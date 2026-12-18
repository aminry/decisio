# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""Image requests on Qwen3.5-4B (`--images on`): the same engine that reads text reads the pictures.

The placement, scope and cache-boundary rules are shared with every base that reads images
(`decisio.serve.placed_images`); the placeholder and the token arithmetic are the Qwen route's
(`decisio.serve.image_engine.ImageRequests`): each picture is written as the chat template writes one,
`<|vision_start|><|image_pad|><|vision_end|>`, and the engine expands the pad token to the picture's tokens, which the
processor sets from the picture's own size (16-pixel patches merged 2x2, within the processor's pixel bounds).

The budget (`--image-budget`, as on the Gemma bases: 70, 140, 280, 560 or 1120) is the most tokens one picture may take.
It sets the processor's upper pixel bound, `budget * 32 * 32` pixels (a token is one 32 by 32 block), and the processor
scales a larger picture down, keeping its proportions, to sides that are multiples of 32 within it; the lower bound
stays the processor's own (a picture is read at 64 tokens at the least). Unlike Gemma's, Qwen's processor does not
enlarge a small picture to fill the budget.

What differs from the Qwen MoE's `--image-model` route: one engine reads text and pictures, so a request with pictures
is the text route's request (its system turn, layout, tail, answer slot and label forms) with the image tokens added,
read at the text temperatures (times the base's `image_temperature_scale` where it has one), and a text request is
answered by the same engine. The engine is the checkpoint's multimodal class, Qwen3_5ForConditionalGeneration, whose
M-RoPE gives a text prompt the token's own position on all three axes; the head-capable form of it
(`DecisioQwen3_5ImageHiddenReadout`) keeps the intent head for text requests. Box is read by the same engine
(`decisio.serve.box_images`, the Qwen dialect: `bbox_2d`, x first, a 0-1000 grid).

    eng = QwenImageLettersEngine(os.environ["DECISIO_MODEL"], image_budget=560, max_images=16)
    probs, info = eng.answer(f"{mark(1, tag)} The photo.", [question], images=[img], tag=tag)
"""

from __future__ import annotations

from decisio.readout import box as boxmod
from decisio.serve import image_marks as marks
from decisio.serve.box_images import BoxImageRequests
from decisio.serve.image_engine import ImageRequests
from decisio.serve.placed_images import PlacedImageRequests
from decisio.serve.vllm_engine import LettersEngine

# the most images one request may carry unless `--max-images` says otherwise, as on the Gemma bases: vLLM sizes its
# start-up profile of the image path from it and from the processor's largest picture
DEFAULT_MAX_IMAGES = 16
# a token is one 32 by 32 block of the resized picture (16-pixel patches merged 2 by 2)
TOKEN_PIXELS = 32 * 32


def budget_bounds(budget: int, min_pixels: int, default_budget: int | None = None) -> tuple[int, int]:
    """The processor's pixel bounds that read a picture at no more than `budget` tokens: `budget` blocks of 32 by 32
    pixels as the upper, and the processor's own lower bound, kept under three quarters of the upper so that its
    rounding up of a small picture cannot pass it (at 70 tokens, 65,536 pixels is 64 tokens, and a 33 by 17 picture
    scaled up to it rounds to 72). The processor scales a larger picture down, keeping its proportions, to sides that
    are multiples of 32 within the upper bound. A side is never read under 32 pixels, so a picture of an extreme shape
    (over 100 to 1; the processor refuses 200 to 1) can take a few tokens more."""
    if budget not in marks.BUDGETS and budget != default_budget:
        raise ValueError(f"--image-budget: one of {', '.join(map(str, marks.BUDGETS))}, not {budget}")
    hi = budget * TOKEN_PIXELS
    return min(int(min_pixels), hi * 3 // 4), hi


class QwenImageRequests(BoxImageRequests, ImageRequests):
    """Mixin for a LettersEngine of a dense Qwen3.5 base with `--images on`: `answer(..., images=[...], tag=...)` for a
    text that carries marks, in the text route's own format. Needs `self.tok`, `self.processor` (`_image_setup`) and
    the LettersEngine request-building attributes."""

    images_enabled = True
    image_prompt = "placed"
    max_images = DEFAULT_MAX_IMAGES
    image_budget = marks.DEFAULT_BUDGET
    box_dialect = boxmod.QWEN

    def box_blocked(self) -> str | None:
        """Why this engine cannot write a box, or None: the head-capable class puts its hidden state in reserved
        logit columns that greedy writing must switch off, which needs the engine in the server's process."""
        if getattr(self, "hidden_class", False) and getattr(self, "engine_process", "in") != "in":
            return (
                "Box with decisio's hidden-readout class needs the engine in the server's process (--engine-process "
                "in): the reserved logit columns cannot be switched off in another process; or serve the text-only "
                "class without a head (--model-class text-only)"
            )
        return None

    def _apply_budget(self, budget):
        """Set the budget and, with it, the processor's pixel bounds (what the engine's expansion, the usage figures and
        the Mac's own processing all read)."""
        ip = self.processor.image_processor
        if getattr(self, "_processor_min", None) is None:  # the checkpoint's own lower bound, whatever a budget set
            self._processor_min = int(ip.size["shortest_edge"])
        lo, hi = budget_bounds(
            int(budget), self._processor_min, getattr(getattr(self, "family", None), "image_budget", None)
        )
        self.image_budget = int(budget)
        try:
            ip.size = {"shortest_edge": lo, "longest_edge": hi}  # transformers' image processor
        except AttributeError:  # mlx-vlm's own: `size` is read from its two attributes
            ip.min_pixels, ip.max_pixels = lo, hi

    def image_fmt(self):
        """The text route's own format: a request with images differs from the same request without them by the image
        tokens only."""
        return self.fmt

    def warms_single_question(self) -> bool:
        return PlacedImageRequests.warms_single_question(self)  # the base's own rule, as for its text

    def pixel_bounds(self) -> tuple[int, int]:
        """(the fewest, the most) pixels the processor resizes a picture to."""
        ip = self.processor.image_processor
        return int(ip.size["shortest_edge"]), int(ip.size["longest_edge"])

    def image_facts(self) -> dict:
        lo, hi = self.pixel_bounds()
        unit = self.processor.image_processor.patch_size * self.merge
        return {
            "enabled": True,
            "budget": self.image_budget,
            "max_images": self.max_images,
            "route": "same engine",
            # a picture's tokens follow its size: one per `unit` x `unit` pixels after the processor's resize, within
            # the bounds the budget sets
            "pixels": {"min": lo, "max": hi, "per_token": unit * unit},
        }


class QwenImageLettersEngine(QwenImageRequests, LettersEngine):
    """The vLLM letters engine of Qwen3.5-4B with image input on: the multimodal class (its head-capable form unless
    `--model-class text-only`), `max_images` images per prompt; every text-path setting as the served default."""

    def __init__(self, model, max_images=DEFAULT_MAX_IMAGES, image_budget=marks.DEFAULT_BUDGET, engine_kw=None, **kw):
        from transformers import AutoProcessor

        from decisio.families import family_of

        if int(max_images) < 1:
            raise ValueError("--max-images must be at least 1")
        family = kw.get("family") or family_of(model, kw.get("revision"))
        self.max_images = int(max_images)
        # the budget's pixel bounds, from the checkpoint's own processor, for vLLM's processor too
        # Only the operator's engine options can authorize checkpoint processor code.
        processor_options = {
            key: value for key, value in (engine_kw or {}).items() if key in ("trust_remote_code", "code_revision")
        }
        processor = AutoProcessor.from_pretrained(model, revision=kw.get("revision"), **processor_options)
        lo, hi = budget_bounds(image_budget, processor.image_processor.size["shortest_edge"], family.image_budget)
        # video and audio stay off; the image limit is the one place a request's pictures are bounded in memory
        engine_kw = {
            "limit_mm_per_prompt": {**family.limit_mm, "image": self.max_images},
            "mm_processor_kwargs": {"size": {"shortest_edge": lo, "longest_edge": hi}},
            **(engine_kw or {}),
        }
        LettersEngine.__init__(self, model, engine_kw=engine_kw, **kw)
        self._image_setup(model, kw.get("revision"), **processor_options)
        self._apply_budget(image_budget)
        # the multimodal path compiles on its first picture: warm it as the text path is
        self.warm_images()

    def facts(self):
        return {**super().facts(), "class": "multimodal", "images": self.image_facts()}
