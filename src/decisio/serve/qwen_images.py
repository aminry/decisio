# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""Image requests on Qwen3.5-4B (`--images on`): the same engine that reads text reads the pictures.

The placement, scope and cache-boundary rules are shared with every base that reads images
(`decisio.serve.placed_images`); the placeholder and the token arithmetic are the Qwen route's
(`decisio.serve.image_engine.ImageRequests`): each picture is written as the chat template writes one,
`<|vision_start|><|image_pad|><|vision_end|>`, and the engine expands the pad token to the picture's tokens, which the
processor sets from the picture's own size (16-pixel patches merged 2x2, within the processor's pixel bounds). There is
no soft-token budget: a larger picture costs more tokens, as the model reads it everywhere else.

What differs from the Qwen MoE's `--image-model` route: one engine reads text and pictures, so a request with pictures
is the text route's request (its system turn, layout, tail, answer slot and label forms) with the image tokens added,
read at the text temperatures (times the base's `image_temperature_scale` where it has one), and a text request is
answered by the same engine. The engine is the checkpoint's multimodal class, Qwen3_5ForConditionalGeneration, whose
M-RoPE gives a text prompt the token's own position on all three axes; the head-capable form of it
(`DecisioQwen3_5ImageHiddenReadout`) keeps the intent head for text requests. Box is a Gemma reader and is refused.

    eng = QwenImageLettersEngine(os.environ["DECISIO_MODEL"], max_images=16)
    probs, info = eng.answer(f"{mark(1, tag)} The photo.", [question], images=[img], tag=tag)
"""

from __future__ import annotations

from decisio.serve.image_engine import ImageRequests
from decisio.serve.placed_images import PlacedImageRequests
from decisio.serve.vllm_engine import LettersEngine

# the most images one request may carry unless `--max-images` says otherwise, as on the Gemma bases: vLLM sizes its
# start-up profile of the image path from it and from the processor's largest picture
DEFAULT_MAX_IMAGES = 16
BOX_REFUSED = (
    "Box is served on the Gemma bases only (a Gemma 4 base with --images on, on the vLLM server); this server reads "
    "images on Qwen3.5-4B for noul, choice and score questions"
)


class QwenImageRequests(ImageRequests):
    """Mixin for a LettersEngine of a dense Qwen3.5 base with `--images on`: `answer(..., images=[...], tag=...)` for a
    text that carries marks, in the text route's own format. Needs `self.tok`, `self.processor` (`_image_setup`) and
    the LettersEngine request-building attributes."""

    images_enabled = True
    box_enabled = False
    image_prompt = "placed"
    max_images = DEFAULT_MAX_IMAGES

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
            "route": "same engine",
            "max_images": self.max_images,
            # a picture's tokens follow its size: one per `unit` x `unit` pixels after the processor's resize
            "pixels": {"min": lo, "max": hi, "per_token": unit * unit},
        }

    def box_blocked(self) -> str | None:
        return BOX_REFUSED


class QwenImageLettersEngine(QwenImageRequests, LettersEngine):
    """The vLLM letters engine of Qwen3.5-4B with image input on: the multimodal class (its head-capable form unless
    `--model-class text-only`), `max_images` images per prompt; every text-path setting as the served default."""

    def __init__(self, model, max_images=DEFAULT_MAX_IMAGES, engine_kw=None, **kw):
        from decisio.families import family_of

        if int(max_images) < 1:
            raise ValueError("--max-images must be at least 1")
        family = kw.get("family") or family_of(model, kw.get("revision"))
        self.max_images = int(max_images)
        # video and audio stay off; the image limit is the one place a request's pictures are bounded in memory
        engine_kw = {"limit_mm_per_prompt": {**family.limit_mm, "image": self.max_images}, **(engine_kw or {})}
        LettersEngine.__init__(self, model, engine_kw=engine_kw, **kw)
        self._image_setup(model, kw.get("revision"))
        # the multimodal path compiles on its first picture: warm it as the text path is
        self.warm_images()

    def facts(self):
        return {**super().facts(), "class": "multimodal", "images": self.image_facts()}
