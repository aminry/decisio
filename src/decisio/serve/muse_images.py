# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""Image requests on Muse Glimmer 1.5 (`--images on`): the same engine that reads text reads the pictures.

The placement, scope and cache-boundary rules are shared with every base that reads images
(`decisio.serve.placed_images`). What is Muse's:

- the placeholder is the one token its chat template writes for a picture, `<|patch|>`; the engine replaces it with
  `<|image_start|>`, the picture's patch tokens and `<|image_end|>`, so a picture adds its tokens and two;
- a picture's tokens follow its size: the processor picks the grid of 28 by 28 pixel blocks (14-pixel patches merged
  2 by 2) closest to the picture's proportions with at most `max_image_tokens` blocks, and resizes the picture to it
  (`grid`, the processor's own arithmetic); a smaller picture is not enlarged;
- the budget (`--image-budget`) is that cap. vLLM 0.31.0's processor takes it from the checkpoint only (4,096), so a
  lower budget is applied here: the picture is resized to the budget's grid with the processor's own filter
  (Lanczos), and the processor then finds it already on its grid and leaves it as it is. The engine's prompt lengths
  are checked against this arithmetic on every request (`decisio.serve.placed_images`).

    eng = MuseImageLettersEngine(os.environ["DECISIO_MODEL"], image_budget=560, max_images=6)
    probs, info = eng.answer(f"{mark(1, tag)} The photo.", [question], images=[img], tag=tag)
"""

from __future__ import annotations

import itertools
import math

from decisio.serve import image_marks as marks
from decisio.serve.placed_images import PlacedImageRequests
from decisio.serve.vllm_engine import LettersEngine

DEFAULT_MAX_IMAGES = 16
# the checkpoint's own cap (processor_config.json, `max_image_tokens`)
CHECKPOINT_BUDGET = 4096
# one token is one block of this many pixels on a side (14-pixel patches merged 2 by 2)
BLOCK = 28
PLACEHOLDER = "<|patch|>"


def grid(height: int, width: int, max_tokens: int, block: int = BLOCK) -> tuple[int, int]:
    """(rows, columns) of blocks a picture is read at: the integer grid closest to the picture's proportions with at
    most `max_tokens` blocks, the processor's own rule (transformers' MuseGlimmerImageProcessor `smart_resize`, vLLM
    0.31.0's `_grid_size`), written out so the server needs no processor call to count tokens."""
    ideal_h, ideal_w = height / block, width / block
    ratio = ideal_w / ideal_h if ideal_h > 0 else 1.0
    if ideal_h * ideal_w > max_tokens:
        ideal_h = (max_tokens / ratio) ** 0.5
        ideal_w = ideal_h * ratio
    candidates = [
        (h, w)
        for h, w in set(
            itertools.product((math.floor(ideal_h), math.ceil(ideal_h)), (math.floor(ideal_w), math.ceil(ideal_w)))
        )
        if h >= 1 and w >= 1 and h * w <= max_tokens
    ]
    if not candidates:
        candidates = [(max(1, round(ideal_h)), max(1, round(ideal_w)))]
    return min(candidates, key=lambda g: abs(g[0] / g[1] - height / width))


def check_budget(budget: int) -> int:
    budget = int(budget)
    if budget not in (*marks.BUDGETS, CHECKPOINT_BUDGET):
        raise ValueError(f"--image-budget: one of {', '.join(map(str, (*marks.BUDGETS, CHECKPOINT_BUDGET)))}")
    return budget


def fit_to_budget(img, budget: int):
    """The picture as the processor reads it at `budget`: resized to its grid (Lanczos, the processor's filter) when
    the budget is below the checkpoint's own cap, unchanged otherwise (the processor resizes it itself)."""
    from PIL import Image

    if budget >= CHECKPOINT_BUDGET:
        return img
    rows, cols = grid(img.height, img.width, budget)
    size = (cols * BLOCK, rows * BLOCK)
    if size == img.size:
        return img
    if grid(size[1], size[0], CHECKPOINT_BUDGET) != (rows, cols):
        raise AssertionError("the budget's grid is not a fixed point of the processor's rule")
    return img.convert("RGB").resize(size, Image.LANCZOS)


class MuseImageRequests(PlacedImageRequests):
    """Mixin for a LettersEngine of Muse Glimmer with `--images on`: `answer(..., images=[...], tag=...)` for a text
    that carries marks, in the text route's own format (system turn, header layout, tail, answer slot, dialect)."""

    images_enabled = True
    image_prompt = "placed"
    max_images = DEFAULT_MAX_IMAGES
    image_budget = CHECKPOINT_BUDGET
    placeholder_tail = 0
    box_enabled = False  # no Box dialect is measured for this base

    def _image_setup(self):
        to_id = self.tok.convert_tokens_to_ids
        self.image_token_id = to_id(PLACEHOLDER)
        self.image_pad_id = self.image_token_id
        if (
            not isinstance(self.image_token_id, int)
            or self.tok.convert_ids_to_tokens(self.image_token_id) != PLACEHOLDER
        ):
            raise ValueError(f"the tokenizer has no {PLACEHOLDER} token: not a Muse Glimmer checkpoint")

    def pad_tokens(self, img) -> int:
        rows, cols = grid(img.height, img.width, self.image_budget)
        return rows * cols

    def check_image(self, img) -> None:
        if img.width < 1 or img.height < 1:
            raise ValueError("the picture has no pixels")

    def image_tokens(self, img) -> int:
        """What one picture adds to `usage.input_tokens`: its patch tokens and the begin and end tokens around them."""
        return self.pad_tokens(img) + 2

    def expanded_tokens(self, img) -> int:
        return self.image_tokens(img)

    def image_fmt(self):
        return self.fmt

    def warms_single_question(self) -> bool:
        return PlacedImageRequests.warms_single_question(self)

    def answer(self, state, questions, adapter=None, images=None, tag=None):
        if images:
            for img in images:
                self.check_image(img)
            images = [fit_to_budget(img, self.image_budget) for img in images]
        return super().answer(state, questions, adapter, images=images, tag=tag)

    def image_facts(self) -> dict:
        return {
            "enabled": True,
            "budget": self.image_budget,
            "max_images": self.max_images,
            "route": "same engine",
            # a picture's tokens follow its size: one per 28 x 28 pixels on the grid closest to its proportions, at
            # most the budget's
            "pixels": {"per_token": BLOCK * BLOCK, "max_tokens": self.image_budget},
        }


class MuseImageLettersEngine(MuseImageRequests, LettersEngine):
    """The vLLM letters engine of Muse Glimmer with image input on: the checkpoint's own multimodal class, `max_images`
    images per prompt, video off; every text-path setting as the served default."""

    def __init__(self, model, max_images=DEFAULT_MAX_IMAGES, image_budget=CHECKPOINT_BUDGET, engine_kw=None, **kw):
        from decisio.families import family_of

        if int(max_images) < 1:
            raise ValueError("--max-images must be at least 1")
        family = kw.get("family") or family_of(model, kw.get("revision"))
        self.max_images = int(max_images)
        self.image_budget = check_budget(image_budget)
        engine_kw = {"limit_mm_per_prompt": {**family.limit_mm, "image": self.max_images}, **(engine_kw or {})}
        LettersEngine.__init__(self, model, engine_kw=engine_kw, **kw)
        self._image_setup()
        self.warm_images()

    def facts(self):
        return {**super().facts(), "class": "multimodal", "images": self.image_facts()}
