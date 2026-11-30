# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""Images on Qwen3.5-4B (`--images on`, decisio.serve.qwen_images) on the CPU stand-in.

The engine is the CPU stand-in (decisio.serve.hf_letters.HFImageLettersEngine with `same_engine=True`) on a small
checkpoint of the same family, Qwen/Qwen3.5-0.8B-Base, under the 4B's served format, so the checks are about the flags,
the prompt, the scoping, the token counts and the wire format, not about any number:

  Q1  the flags: `--images on` serves qwen3.5-4b with no budget (the processor sizes a picture by its pixels), refuses
      `--image-budget` there and `--images on` on the Qwen MoE; the engine's class is the multimodal head-capable class
      (the head stays on for text), or the checkpoint's own multimodal class with `--model-class text-only`
  Q2  an image stands where its reference stands, and a request with images differs from the same request without
      them by the image tokens only, in the text route's own format (system turn, header layout, tail, answer slot)
  Q3  scope: a question's own image is in its row alone; the cached prefix ends after the state's last image
  Q4  a text request answers bit for bit the same with images on as without, through the server too
  Q5  usage.input_tokens counts the text and every image against the processor (its tokens and the two vision tokens)
  Q6  a request with images is served at the text temperatures (times the base's scale where it has one)
  Q7  Box is refused with a 400 that says where it is served; /health reports the image settings and box false
  Q8  the plugin: the multimodal head-capable class is registered with the multimodal class's config hook and carries
      the tap; a state-span read takes the token positions from M-RoPE's first row

  uv run pytest -q tests/unit/test_qwen_images.py      (the small checkpoint downloads once)
"""

import base64
import io
import json
import os
import sys
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from decisio.families import QWEN, QWEN35_4B
from decisio.readout.letters import PromptFormat
from decisio.serve import image_marks as marks
from decisio.serve import vllm_engine as sv

MODEL = os.environ.get("DECISIO_IMAGE_TEST_MODEL", "Qwen/Qwen3.5-0.8B-Base")
# the 4B's served format (decisio.families.QWEN35_4B): system turn, header layout, spaced tail at the template's slot
FORMAT = PromptFormat(tail="spaced", slot="template", variants="summed", system_prompt=True, layout="header")
TAG = "0123456789abcdef"
STATE = "Photo:" + marks.mark(1, TAG) + "Title: Blue ceramic mug, 350 ml\nPrice: 12 EUR"
# a tail after the image long enough that the prefix needs no newlines to end past it on a block boundary (Q3)
LONG = STATE + "\nDescription: " + "Hand-made, dishwasher safe, with a matching saucer. " * 8
QS = [
    {"kind": "noul", "instructions": "Does the photo show the listed item?"},
    {"kind": "choice", "instructions": "Which colour is the mug?", "options": ["blue", "red", "white"]},
]


def png(w, h, seed=0):
    rng = np.random.default_rng(seed)
    b = io.BytesIO()
    Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8), "RGB").save(b, "PNG")
    return b.getvalue()


def asset(w=96, h=96, seed=0):
    return {"type": "image", "format": "png", "data_base64": base64.b64encode(png(w, h, seed)).decode()}


def picture(w=96, h=96, seed=0):
    return Image.open(io.BytesIO(png(w, h, seed))).convert("RGB")


@pytest.fixture(scope="module")
def engine():
    from decisio.serve.hf_letters import HFImageLettersEngine

    e = HFImageLettersEngine(MODEL, same_engine=True)
    e.fmt, e.family = FORMAT, QWEN35_4B
    return e


def plain_engine(engine):
    """The text stand-in over the same model and tokenizer: the text route, no image code."""
    from decisio.serve.combine import FairLock
    from decisio.serve.hf_letters import HFLettersEngine

    p = object.__new__(HFLettersEngine)
    p.mode, p.pad_token, p.pad_where, p.adapters = "separate", engine.pad_token, engine.pad_where, {}
    p.tok, p.model, p.model_name, p.revision = engine.tok, engine.model, engine.model_name, None
    p.block_size = p.match_unit = engine.block_size
    p.pad_unit = None
    p._lock, p.scored_rows = FairLock(), []
    p.fmt, p.family = FORMAT, QWEN35_4B
    return p


def make_client(engine, **kw):
    from fastapi.testclient import TestClient

    from decisio.serve.systemone import SystemOne

    so = SystemOne(engine, "decisio-test", **kw)
    return TestClient(sv.make_app(engine, so), headers={"x-decisio-client": "test"}), so


def request_body(**kw):
    return {
        "state": {"listing": "ITEM", "title": "Blue ceramic mug, 350 ml"},
        "questions": {
            "matches": {"type": "noul", "instructions": "Does the photo QPIC show the listed item?"},
            "colour": {
                "type": "choice",
                "instructions": "Which colour is the mug?",
                "criteria": {"blue": None, "red": None, "white": None},
            },
        },
        "assets": {"ITEM": asset(200, 150, 1), "QPIC": asset(120, 120, 2)},
        **kw,
    }


def without_placeholders(ids, engine):
    skip = {engine.vision_start_id, engine.image_token_id, engine.vision_end_id}
    return [t for t in ids if t not in skip]


def parsed(*argv, family=QWEN35_4B):
    args = sv.build_parser().parse_args(["--model", "x", *argv])
    args.family = family
    return args


# ---- Q1 --------------------------------------------------------------------------------------------------------------


def test_q1_the_flags_resolve():
    assert QWEN35_4B.image_route == "qwen" and QWEN.image_route == ""
    assert sv.resolve_images(parsed()) is None
    on = parsed("--images", "on")
    assert sv.resolve_images(on) is None  # no budget: the processor sizes a picture by its pixels
    assert on.model_class is None  # the default class stays the head-capable one
    assert sv.resolve_head_mode(on.model_class, None) == ("hidden-readout", "single-engine")
    with pytest.raises(ValueError, match="--image-budget is for the Gemma bases"):
        sv.resolve_images(parsed("--images", "on", "--image-budget", "280"))
    for flags, why in [
        (["--images", "on", "--image-model", "q"], "--image-model"),
        (["--images", "on", "--one-engine"], "--one-engine"),
        (["--images", "on", "--backend", "hf"], "vLLM server and --backend mlx"),
    ]:
        with pytest.raises(ValueError, match=why):
            sv.resolve_images(parsed(*flags))
    with pytest.raises(ValueError, match="Gemma bases and Qwen3.5-4B"):
        sv.resolve_images(parsed("--images", "on", family=QWEN))
    assert sv.resolve_images(parsed("--images", "on", "--backend", "mlx")) is None


def test_q1_the_engine_class_with_images_on():
    import decisio.vllm_plugin as plugin

    assert sv.model_arch(QWEN35_4B, "hidden-readout", "on") == plugin.QWEN_DENSE_IMAGE_HIDDEN_READOUT
    assert sv.model_arch(QWEN35_4B, "text-only", "on") is None  # the checkpoint's own multimodal class
    assert sv.model_arch(QWEN35_4B, "hidden-readout", "off") == plugin.QWEN_DENSE_HIDDEN_READOUT
    on = types.SimpleNamespace(
        family=QWEN35_4B, model_class="hidden-readout", backend="vllm", engine_process="in", images="on"
    )
    assert sv.tap_enabled(on)  # the head reads its hidden state in the question's own request, as without images
    # every other base keeps its classes: the 12B's head-capable class is multimodal already, the 31B's text-only
    # class stands for its multimodal class
    from decisio.families import GEMMA4, GEMMA4_31B

    assert sv.model_arch(GEMMA4, "hidden-readout", "on") == GEMMA4.classes["hidden-readout"]
    assert sv.model_arch(GEMMA4_31B, "text-only", "on") is None


# ---- Q2, Q3 ----------------------------------------------------------------------------------------------------------


def test_q2_with_and_without_images_differ_by_the_image_tokens_only(engine):
    text = plain_engine(engine)
    rows, p_sent, p_exp, state_found, row_found, counts, end = engine._prepare_images(
        LONG, [picture(300, 200)], QS, TAG
    )
    ids = rows[0][0]
    at = ids.index(engine.image_token_id)
    assert ids[at - 1] == engine.vision_start_id and ids[at + 1] == engine.vision_end_id
    assert engine.tok.decode(ids[: at - 1]).rstrip().endswith("Photo:")
    assert state_found == [1] and row_found == [[1], [1]]
    trows = text._prepare_separate(marks.without_marks(LONG, TAG), QS)[0]
    for (ids, lab), (tids, tlab) in zip(rows, trows):
        assert without_placeholders(ids, engine) == without_placeholders(tids, engine) and lab == tlab
    # the served format: the system turn and the header (every question's instructions before the state)
    whole = engine.tok.decode(rows[0][0])
    assert whole.index("Which colour is the mug?") < whole.index("Title: Blue ceramic mug")
    assert "<|im_start|>system" in whole


def test_q3_a_question_image_is_in_its_own_row_only(engine):
    imgs = [picture(300, 200, 0), picture(200, 120, 1)]
    qs = [
        {"kind": "noul", "instructions": f"Does this match {marks.mark(2, TAG)}?"},
        {"kind": "noul", "instructions": "Is the mug blue?"},
    ]
    rows, p_sent, p_exp, state_found, row_found, counts, end = engine._prepare_images(STATE, imgs, qs, TAG)
    assert state_found == [1] and row_found == [[1, 2], [1]]
    assert rows[0][0].count(engine.image_token_id) == 2 and rows[1][0].count(engine.image_token_id) == 1
    # the prefix ends after the state's image (its end-of-vision token), never inside it
    prefix = rows[0][0][:p_sent]
    last = max(i for i, t in enumerate(prefix) if t == engine.image_token_id)
    assert prefix[last + 1] == engine.vision_end_id and p_sent > last + 1
    assert end == last + 2 + (engine.pad_tokens(imgs[0]) - 1)  # in expanded units: the image's pads, then its end


# ---- Q4 --------------------------------------------------------------------------------------------------------------


def test_q4_a_text_request_answers_the_same_with_images_on(engine):
    text = plain_engine(engine)
    state = {"ticket": "Order 5521 arrived with a cracked screen. The customer wants it fixed before Friday."}
    on, _ = engine.answer(state, QS)
    off, _ = text.answer(state, QS)
    for a, b in zip(on, off):
        assert np.array_equal(a, b)
    c1, _ = make_client(engine)
    c2, _ = make_client(text)
    body = {"state": state, "questions": {"t": {"type": "noul", "instructions": "Is the device damaged?"}}}
    assert (
        c1.post("/v1/systemone", json=body).json()["answers"] == c2.post("/v1/systemone", json=body).json()["answers"]
    )


# ---- Q5, Q6 ----------------------------------------------------------------------------------------------------------


def test_q5_usage_counts_the_text_and_every_image(engine):
    client, _ = make_client(engine)
    body = request_body()
    r = client.post("/v1/systemone", json=body)
    assert r.status_code == 200, r.text
    bare = json.loads(json.dumps(body).replace("ITEM", "item").replace("QPIC", ""))
    del bare["assets"]
    t = client.post("/v1/systemone", json=bare)
    assert t.status_code == 200, t.text
    ip = engine.processor.image_processor
    want = 0
    for w, h in ((200, 150), (120, 120)):
        g = ip(images=[picture(w, h)], return_tensors="pt")["image_grid_thw"][0].tolist()
        want += g[0] * g[1] * g[2] // engine.merge**2 + 2
    got = r.json()["usage"]["input_tokens"] - t.json()["usage"]["input_tokens"]
    # the marks' words differ from the bare request's by a few tokens of text; the images are all the rest
    assert abs(got - want) <= 8, (got, want)


def test_q6_a_request_with_images_is_served_at_the_text_temperatures(engine):
    from decisio.serve.temperature import apply_temperature

    raw, _ = engine.answer(
        "listing: " + marks.mark(1, TAG) + "\ntitle: Blue ceramic mug, 350 ml",
        [QS[1]],
        images=[picture(200, 150, 1)],
        tag=TAG,
    )
    body = request_body()
    del body["questions"]["matches"]
    body["assets"].pop("QPIC")
    for kw, want in (({"temperature": 1.6}, 1.6), ({"temperature": 1.6, "image_temperature_scale": 0.9}, 1.44)):
        client, so = make_client(engine, **kw)
        got = client.post("/v1/systemone", json=body).json()["answers"]["colour"]["probabilities"]
        expect = apply_temperature(np.asarray(raw[0], dtype=np.float64), want)
        assert np.allclose(list(got.values()), expect, atol=1e-6), kw
    assert QWEN35_4B.image_temperature_scale is None  # measured on images: none needed (docs/running.md)


# ---- Q7 --------------------------------------------------------------------------------------------------------------


def test_q7_box_is_refused_and_health_reports_the_settings(engine):
    client, _ = make_client(engine)
    body = request_body()
    body["questions"] = {"where": {"type": "box", "instructions": "Where is the mug in QPIC?"}}
    r = client.post("/v1/systemone", json=body)
    assert r.status_code == 400 and "does not answer Box questions" in r.text, r.text
    assert engine.box_blocked() and "Gemma bases" in engine.box_blocked()
    h = client.get("/health").json()["images"]
    lo, hi = engine.pixel_bounds()
    assert h == {
        "enabled": True,
        "route": "same engine",
        "max_images": engine.max_images,
        "pixels": {"min": lo, "max": hi, "per_token": 32 * 32},
        "box": False,
    }


# ---- Q8 --------------------------------------------------------------------------------------------------------------


def test_q8_the_multimodal_class_is_registered_with_its_own_hook():
    sys.path.insert(0, str(Path(__file__).parent))
    from stub_vllm import stub_vllm

    import decisio.vllm_plugin as plugin

    with stub_vllm("0.31.0") as registry:
        plugin._registered = False
        try:
            assert plugin.register()
            arch = plugin.QWEN_DENSE_IMAGE_HIDDEN_READOUT
            assert registry.config_map[arch] == registry.config_map["Qwen3_5ForConditionalGeneration"]
            cls = registry.resolve(arch)
            assert cls.__mro__[1].__qualname__ == "TapReadout"
            assert any(b.__name__ == "Qwen3_5ForConditionalGeneration" for b in cls.__mro__)
        finally:
            plugin._registered = False


def test_q8_a_state_span_read_takes_mrope_s_first_row():
    import torch

    from decisio.vllm_plugin import tap

    d = 4
    wide = torch.arange(5 * 2 * d, dtype=torch.float32).reshape(5, 2 * d)  # [final | layer 7] for 5 tokens
    pos = torch.arange(10, 15)
    means = []
    for p in (pos, pos.unsqueeze(0).expand(3, -1)):  # a text class's positions, and M-RoPE's three rows
        tap.span_begin(11, 14, {7: 0})
        tap.span_add(wide, p, d)
        means.append(tap.span_end()[7])
    assert np.array_equal(means[0], means[1])
    assert np.array_equal(means[0], wide[1:4, d:].mean(0).numpy())


def test_q8_the_family_profile_is_checked():
    from decisio.families import check_profile_temperatures

    check_profile_temperatures(QWEN35_4B)
    check_profile_temperatures(replace(QWEN35_4B, image_temperature_scale=0.94))
