# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""Image requests on the Gemma 4 bases (`--images on`): the same engine that reads text reads the pictures.

The placement, scope and cache-boundary rules are shared with the Qwen route (`decisio.serve.placed_images`); this
module is what is Gemma's: the placeholder, the soft-token arithmetic, the engine.

A request's text carries its images as marks (`decisio.serve.image_marks`): one where each image's reference stands,
in the state or in one question's own text. This module renders the text exactly as the text route does (system turn,
layout header, spaced tail, answer slot, label forms), cuts it at the marks and puts the model's image placeholder
`<|image|>` there, so a request with images and the same request without them differ by the image tokens only.
vLLM expands each placeholder to the begin-of-image token, the image's soft tokens and the end-of-image token.

Scope. An image in the state sits in the shared prefix, which every question reads from the cache. An image in a
question's instructions or criteria sits in that question's own part of the prompt: no other question reads it and no
other question's tokens count it. The header layout lists every question's instructions before the state; a question's
image appears there as the text "[image N]" and as pixels only in that question's own part.

Cache boundary. The prefix ends after the state's last image's end token, never inside an image block: the engine's
cache hits whole blocks, and an image's tokens attend to each other (below), so a block boundary inside an image block
is not a state to resume from. Where the state's own text after its last image is too short to carry the last whole
block past the image, the prefix is extended by newline tokens up to the block boundary (`_prepare_images`).

Bidirectional image blocks. On the sliding-window layers the tokens of one image attend to each other, not only to
the tokens before them (the model's `use_bidirectional_attention = "vision"`, from the token types the processor
returns beside the ids). vLLM 0.31.0 does this itself for the image tokens it expands; the CPU stand-in
(`decisio.serve.hf_letters.HFGemmaImageLettersEngine`) passes the token types to the model.

    eng = GemmaImageLettersEngine(os.environ["DECISIO_MODEL"], image_budget=280, max_images=16)
    probs, info = eng.answer(f"{mark(1, tag)} The photo.", [question], images=[img], tag=tag)
"""

from __future__ import annotations

from decisio.serve import image_marks as marks
from decisio.serve.box_images import BoxImageRequests
from decisio.serve.placed_images import PlacedImageRequests
from decisio.serve.vllm_engine import LettersEngine

IMAGE_TOKEN = "<|image|>"
# the most images one request may carry unless `--max-images` says otherwise: vLLM sizes its start-up profile of the
# image path from it and from the budget, and that cost is not measured yet
DEFAULT_MAX_IMAGES = 16


def state_key(prefix_ids, picture_ids) -> bytes:
    """The key of an image state's mean: the shared prefix's sent ids and its pictures' content ids
    (`placed_images.image_id`), which together fix the expanded prefix the mean is read from."""
    from hashlib import sha256

    import numpy as np

    h = sha256(np.asarray(list(prefix_ids), dtype="<i8").tobytes())
    h.update("|".join(picture_ids).encode())
    return h.digest()


class GemmaImageRequests(BoxImageRequests, PlacedImageRequests):
    """Mixin for a LettersEngine on a Gemma 4 base: `answer(..., images=[...])` for a text that carries marks. Needs
    `self.tok` and the LettersEngine request-building attributes; the engine's `score_prompts` takes `row_mm`."""

    images_enabled = True
    image_budget = marks.DEFAULT_BUDGET
    max_images = DEFAULT_MAX_IMAGES

    def _image_setup(self, budget, max_images):
        if budget not in marks.BUDGETS:
            raise ValueError(f"--image-budget: one of {', '.join(map(str, marks.BUDGETS))}, not {budget}")
        if max_images < 1:
            raise ValueError("--max-images must be at least 1")
        self.image_budget, self.max_images = int(budget), int(max_images)
        self.image_token_id = self.tok.convert_tokens_to_ids(IMAGE_TOKEN)
        if not isinstance(self.image_token_id, int) or self.image_token_id < 0:
            raise ValueError(f"the tokenizer has no {IMAGE_TOKEN}: this checkpoint reads no images")

    def image_facts(self) -> dict:
        facts = {"enabled": True, "budget": self.image_budget, "max_images": self.max_images, "route": "same engine"}
        window = getattr(self, "image_window", None)
        if window is not None:  # the budgets whose largest image block fits the base's sliding window
            facts["allowed_budgets"] = list(marks.allowed_budgets(window))
        return facts

    def image_tokens(self, img) -> int:
        """What one image adds to a prompt on this engine: its soft tokens at the server's budget, plus the begin and
        end tokens (the processor's arithmetic, `decisio.serve.image_marks.soft_tokens`)."""
        return marks.image_tokens(img.height, img.width, self.image_budget)

    def expanded_tokens(self, img) -> int:
        """One `<|image|>` placeholder becomes the begin token, the image's soft tokens and the end token."""
        return self.image_tokens(img)

    def state_image_blocks(self, ids, n_sent, state_images) -> list[tuple[int, int]]:
        """[(start, end)] of each of the state's image blocks in the engine's expanded prompt: from the begin-of-image
        token to the end-of-image token, inclusive, for the placeholders in `ids[:n_sent]` (the shared prefix, as
        `_prepare_images` returns it) and `state_images`, the state's pictures in order. The positions the residual
        head's state mean of an image state is taken over (docs/tasks.md, "The residual head")."""
        if self.placeholder_ids != [self.image_token_id]:
            raise ValueError("the image blocks are located for a one-token placeholder (the Gemma 4 bases)")
        out, extra = [], 0
        for j, t in enumerate(ids[:n_sent]):
            if t == self.image_token_id:
                if len(out) == len(state_images):
                    raise ValueError("the prefix has more image placeholders than the state has pictures")
                e = self.expanded_tokens(state_images[len(out)])
                out.append((j + extra, j + extra + e))
                extra += e - 1
        if len(out) != len(state_images):
            raise ValueError("the prefix's image placeholders and the state's pictures differ")
        return out

    def image_state_row(self, state, images, questions, tag) -> dict:
        """What a state-mean read of an image state needs, built as `answer` builds the request (the standalone prompt
        of `questions`, the residual head's one question): the first row, the shared prefix's sent length, the state's
        pictures and their content ids, the image blocks (`state_image_blocks`) and a key of the expanded prefix (its
        sent ids and the pictures' ids), which equals for two requests whose prefixes the engine expands alike. The
        caller holds the engine's lock."""
        from decisio.serve.placed_images import image_id

        rows, p_sent, _, state_found, _, _, _ = self._prepare_images(state, images, questions, tag)
        if not state_found:
            raise ValueError("the state carries no image")
        pictures = [images[i - 1] for i in state_found]
        ident = [image_id(img) for img in pictures]
        ids = rows[0][0]
        return {
            "row": rows[0],
            "prefix": p_sent,
            "pictures": pictures,
            "ids": ident,
            "blocks": self.state_image_blocks(ids, p_sent, pictures),
            "key": state_key(ids[:p_sent], ident),
        }


class GemmaImageLettersEngine(GemmaImageRequests, LettersEngine):
    """The vLLM letters engine of a Gemma 4 base with image input on: the multimodal class, `max_images` images per
    prompt, the soft-token budget `image_budget`; every text-path setting as the served default."""

    def __init__(self, model, image_budget=marks.DEFAULT_BUDGET, max_images=DEFAULT_MAX_IMAGES, engine_kw=None, **kw):
        from decisio.families import family_of

        if image_budget not in marks.BUDGETS:
            raise ValueError(f"--image-budget: one of {', '.join(map(str, marks.BUDGETS))}, not {image_budget}")
        from decisio.families import read_config

        family = kw.get("family") or family_of(model, kw.get("revision"))
        self.image_window = marks.image_window_limit(read_config(model, kw.get("revision")))
        marks.check_budget_fits_window(image_budget, self.image_window)
        # video and audio stay off; the image limit is the one place a request's pictures are bounded in memory
        engine_kw = {
            "limit_mm_per_prompt": {**family.limit_mm, "image": int(max_images)},
            "mm_processor_kwargs": {"max_soft_tokens": int(image_budget)},
            **(engine_kw or {}),
        }
        LettersEngine.__init__(self, model, engine_kw=engine_kw, **kw)
        self._image_setup(image_budget, max_images)
        # the multimodal path compiles on its first picture: warm it as the text path is
        self.warm_images()

    def facts(self):
        return {**super().facts(), "images": self.image_facts()}
