# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""Images on Qwen3.5-4B (`--images on`, decisio.serve.qwen_images) on the CPU stand-in.

The engine is the CPU stand-in (decisio.serve.hf_letters.HFImageLettersEngine with `same_engine=True`) on a small
checkpoint of the same family, Qwen/Qwen3.5-0.8B-Base, under the 4B's served format, so the checks are about the flags,
the prompt, the scoping, the token counts and the wire format, not about any number:

  Q1  the flags: `--images on` serves qwen3.5-4b at the family's budget (the most tokens a picture may take, the
      processor's upper pixel bound), takes `--image-budget` of 70 to 1120 and refuses any other and `--images on` on
      the Qwen MoE; the engine's class is the multimodal head-capable class (the head stays on for text), or the
      checkpoint's own multimodal class with `--model-class text-only`
  Q2  an image stands where its reference stands, and a request with images differs from the same request without
      them by the image tokens only, in the text route's own format (system turn, header layout, tail, answer slot)
  Q3  scope: a question's own image is in its row alone; the cached prefix ends after the state's last image
  Q4  a text request answers bit for bit the same with images on as without, through the server too
  Q5  usage.input_tokens counts the text and every image against the processor (its tokens and the two vision tokens)
  Q6  a request with images is served at the text temperatures (times the base's scale where it has one)
  Q7  /health reports the image settings, with box true: Box is read by the same engine (tests/unit/test_qwen_box.py)
  Q9  the budget: the processor's upper pixel bound, at most the budget's tokens per picture, the arithmetic the
      processor's, and /health and usage follow it
  Q10 every encoding reaches the engine; the limits (20 megapixels, a shape over 200 to 1, formats, animation,
      --max-images) and what a request with images does not take are refused with their reasons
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
    assert sv.resolve_images(on) == QWEN35_4B.image_budget  # the family's budget unless the flag says otherwise
    assert on.model_class is None  # the default class stays the head-capable one
    assert sv.resolve_head_mode(on.model_class, None) == ("hidden-readout", "single-engine")
    for budget in marks.BUDGETS:  # every budget the Gemma bases take, none refused by a window (no sliding window)
        assert sv.resolve_images(parsed("--images", "on", "--image-budget", str(budget))) == budget
    with pytest.raises(ValueError, match="--image-budget 300: one of"):
        sv.resolve_images(parsed("--images", "on", "--image-budget", "300"))
    with pytest.raises(ValueError, match="--image-budget needs --images on"):
        sv.resolve_images(parsed("--image-budget", "280"))
    for flags, why in [
        (["--images", "on", "--image-model", "q"], "--image-model"),
        (["--images", "on", "--one-engine"], "--one-engine"),
        (["--images", "on", "--backend", "hf"], "vLLM server and --backend mlx"),
    ]:
        with pytest.raises(ValueError, match=why):
            sv.resolve_images(parsed(*flags))
    with pytest.raises(ValueError, match="Gemma bases and Qwen3.5-4B"):
        sv.resolve_images(parsed("--images", "on", family=QWEN))
    assert sv.resolve_images(parsed("--images", "on", "--backend", "mlx")) == QWEN35_4B.image_budget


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


def test_q7_health_reports_the_settings(engine):
    client, _ = make_client(engine)
    assert engine.box_blocked() is None
    h = client.get("/health").json()["images"]
    lo, hi = engine.pixel_bounds()
    assert hi == engine.image_budget * 32 * 32
    assert h == {
        "enabled": True,
        "budget": engine.image_budget,
        "route": "same engine",
        "max_images": engine.max_images,
        "pixels": {"min": lo, "max": hi, "per_token": 32 * 32},
        "box": True,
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


# ---- Q9: the budget ----------------------------------------------------------------------------------------------

SIZES = [(64, 64), (200, 150), (512, 512), (768, 1024), (1080, 1920), (3000, 4000), (4000, 3000), (33, 17), (100, 1900)]


def test_q9_the_budget_is_the_processors_upper_pixel_bound():
    from decisio.serve.qwen_images import budget_bounds

    for b in marks.BUDGETS:
        assert budget_bounds(b, 65_536) == (min(65_536, b * 768), b * 1024)  # 53,760 at 70, the processor's own above
    with pytest.raises(ValueError, match="one of 70, 140, 280, 560, 1120"):
        budget_bounds(100, 65_536)


@pytest.mark.parametrize(
    ("key", "model", "revision", "temperature"),
    [
        ("qwen3.5-9b", "Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a", 1.20136293325129),
        ("qwen3.8-27b", "Qwen/Qwen3.8-27B-FP8", "c3a462cc3d38cf351f3b26cbd763469eeb74ef81", 1.0753299664088496),
    ],
)
def test_new_image_profiles_keep_the_measured_defaults(key, model, revision, temperature):
    from decisio.families import BASES
    from decisio.serve.qwen_images import budget_bounds

    fam = BASES[key]
    assert (fam.model, fam.revision, fam.image_temperature_scale) == (model, revision, temperature)
    assert fam.temperature == 1.0 and fam.choice_temperature is None
    assert fam.image_route == "qwen" and not fam.classes
    assert sv.resolve_images(parsed("--images", "on", family=fam)) == 16384
    assert sv.resolve_images(parsed("--images", "on", "--image-budget", "560", family=fam)) == 560
    assert budget_bounds(16384, 65536, fam.image_budget) == (65536, 16777216)
    assert sv.resolve_head_mode(None, family=fam) == ("view", None)
    with pytest.raises(ValueError, match="without the intent head"):
        sv.resolve_head_mode("hidden-readout", family=fam)
    with pytest.raises(ValueError):
        budget_bounds(16384, 65536, QWEN35_4B.image_budget)


@pytest.mark.parametrize(
    ("key", "share", "options", "expected"),
    [
        ("qwen3.8-27b", 0.49, {}, 128),
        ("qwen3.8-27b", 0.49, {"max_num_seqs": 128}, 128),
        ("qwen3.8-27b", 0.49, {"max_num_seqs": 64}, 64),
        ("qwen3.8-27b", 0.49, {"max_num_seqs": 256}, None),
        ("qwen3.8-27b", 0.90, {"gpu_memory_utilization": 0.49}, 128),
        ("qwen3.8-27b", 0.90, {}, 256),
        ("qwen3.5-9b", 0.49, {}, 256),
        ("qwen3.5-4b", 0.49, {}, 256),
    ],
)
def test_qwen_image_start_passes_the_shared_card_sequence_limit_to_vllm(monkeypatch, key, share, options, expected):
    from decisio.families import BASES
    from decisio.serve.qwen_images import QwenImageLettersEngine

    captured = {}

    class Stop(Exception):
        pass

    def llm(**kw):
        captured.update(kw)
        raise Stop

    class Processor:
        @staticmethod
        def from_pretrained(model, revision=None):
            return types.SimpleNamespace(image_processor=types.SimpleNamespace(size={"shortest_edge": 65536}))

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=llm))
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoProcessor=Processor))
    fam = BASES[key]
    args = parsed("--images", "on", family=fam)
    budget = sv.resolve_images(args)
    kw = dict(family=fam, image_budget=budget, max_images=6, gpu_memory_utilization=share, engine_kw=options)
    if expected is None:
        with pytest.raises(ValueError, match=r"max_num_seqs.*128"):
            QwenImageLettersEngine("stand-in", **kw)
        assert not captured
    else:
        with pytest.raises(Stop):
            QwenImageLettersEngine("stand-in", **kw)
        assert captured["max_num_seqs"] == expected
        assert captured["limit_mm_per_prompt"]["image"] == 6
        assert captured["mm_processor_kwargs"]["size"] == {
            "shortest_edge": 65536,
            "longest_edge": budget * 1024,
        }


@pytest.mark.slow
@pytest.mark.parametrize("budget", marks.BUDGETS)
def test_q9_a_picture_takes_at_most_the_budget_and_the_arithmetic_is_the_processors(engine, budget):
    from decisio.serve.qwen_images import budget_bounds

    old = engine.image_budget
    try:
        engine._apply_budget(budget)
        lo, hi = engine.pixel_bounds()
        assert (lo, hi) == budget_bounds(budget, 65_536) and hi == budget * 32 * 32 and lo <= 65_536
        ip = engine.processor.image_processor
        for w, h in SIZES:
            img = picture(w, h)
            g = ip(images=[img], return_tensors="pt")["image_grid_thw"][0].tolist()
            tokens = g[0] * g[1] * g[2] // engine.merge**2
            assert tokens == engine.pad_tokens(img), (budget, w, h)
            assert tokens <= budget, (budget, w, h, tokens)
            assert g[1] % 2 == 0 and g[2] % 2 == 0  # sides are multiples of 32 pixels (16-pixel patches, merged 2 by 2)
            assert engine.image_tokens(img) == tokens + 2
            if w * h >= hi and max(w, h) / min(w, h) < 4:  # a large picture is scaled down to fill the budget
                assert tokens > budget * 0.8, (budget, w, h, tokens)
            # the proportions are kept to within a block of rounding (a picture only a few blocks wide excepted)
            if min(g[1], g[2]) >= 8:
                assert abs((g[2] / g[1]) / (w / h) - 1) < 2 / min(g[1], g[2]), (budget, w, h, g)
    finally:
        engine._apply_budget(old)


@pytest.mark.slow
def test_q9_a_small_picture_is_not_enlarged_past_the_processors_lower_bound(engine):
    old = engine.image_budget
    try:
        for b in marks.BUDGETS:
            engine._apply_budget(b)
            lo = engine.pixel_bounds()[0]
            # no enlarging past the processor's lower bound: 256 by 256 pixels, 64 tokens, at every budget
            assert engine.pad_tokens(picture(10, 10)) == 64, b
            assert lo <= 65_536 and engine.pad_tokens(picture(2000, 2000)) <= b
    finally:
        engine._apply_budget(old)


@pytest.mark.slow
def test_q9_health_and_usage_follow_the_budget(engine):
    old = engine.image_budget
    try:
        client, _ = make_client(engine)
        usage = {}
        for b in (70, 1120):
            engine._apply_budget(b)
            h = client.get("/health").json()["images"]
            assert h["budget"] == b and h["pixels"] == {"min": min(65_536, b * 768), "max": b * 1024, "per_token": 1024}
            body = request_body()
            body["assets"] = {"ITEM": asset(1920, 1080, 1), "QPIC": asset(120, 120, 2)}
            r = client.post("/v1/systemone", json=body)
            assert r.status_code == 200, r.text
            usage[b] = r.json()["usage"]["input_tokens"]
        assert usage[1120] - usage[70] > 900  # the 1,080 by 1,920 picture: 66 against 1,100 tokens
    finally:
        engine._apply_budget(old)


# ---- Q10: every encoding, the limits and the refusals of the image route, on this base ---------------------------


def url_of(w=96, h=96, seed=0):
    return "data:image/png;base64," + base64.b64encode(png(w, h, seed)).decode()


NOUL = {"q": {"type": "noul", "instructions": "Is it a mug?"}}


@pytest.mark.slow
def test_q10_every_encoding_reaches_the_engine(engine):
    client, _ = make_client(engine)
    engine.scored_rows.clear()
    r1 = client.post("/v1/systemone", json={"state": {"photo": url_of(), "title": "mug"}, "questions": NOUL})
    r2 = client.post("/v1/systemone", json={"state": "mug", "questions": NOUL, "images": [url_of()]})
    r3 = client.post(
        "/v1/systemone",
        data={"request": json.dumps({"state": "mug", "questions": NOUL})},
        files={"image": ("p.png", png(96, 96), "image/png")},
    )
    r4 = client.post("/v1/systemone", json={"state": "photo: MUG", "questions": NOUL, "assets": {"MUG": asset(96, 96)}})
    for r in (r1, r2, r3, r4):
        assert r.status_code == 200, r.text
    assert len([ids for ids, _ in engine.scored_rows if engine.image_token_id in ids]) == 4
    assert r2.json()["answers"] == r3.json()["answers"]  # the list and the multipart part are the same request


@pytest.mark.slow
def test_q10_the_limits_are_refused_with_their_reason(engine):
    client, _ = make_client(engine)

    def asset_of(img):
        b = io.BytesIO()
        img.save(b, "PNG")
        return {"type": "image", "format": "png", "data_base64": base64.b64encode(b.getvalue()).decode()}

    def post(a, state="x IMG"):
        return client.post("/v1/systemone", json={"state": state, "questions": NOUL, "assets": {"IMG": a}})

    r = post(asset_of(Image.new("RGB", (6000, 3500))))
    assert r.status_code == 400 and "20 megapixels" in r.json()["detail"]["message"]
    r = post(asset_of(Image.new("RGB", (4000, 10))))  # 400 to 1: the processor refuses a shape over 200 to 1
    assert r.status_code == 400 and r.json()["detail"]["error_type"] == "api_usage_error"
    assert "over 200 times" in r.json()["detail"]["message"] and "4000 by 10" in r.json()["detail"]["message"]
    assert post(asset_of(Image.new("RGB", (2000, 10)))).status_code == 200  # 200 to 1 is read
    r = post({"type": "image", "format": "png", "data_base64": base64.b64encode(b"nope").decode()})
    assert r.status_code == 400 and "unsupported image format" in r.json()["detail"]["message"]
    frames = [Image.new("RGB", (32, 32), c) for c in ("red", "blue")]
    b = io.BytesIO()
    frames[0].save(b, "PNG", save_all=True, append_images=frames[1:])
    r = post({"type": "image", "format": "png", "data_base64": base64.b64encode(b.getvalue()).decode()})
    assert r.status_code == 400 and "animated" in r.json()["detail"]["message"]
    old = engine.max_images
    engine.max_images = 2
    try:
        three = {f"I{i}": asset(32, 32, i) for i in range(3)}
        r = client.post("/v1/systemone", json={"state": " ".join(three), "questions": NOUL, "assets": three})
        assert r.status_code == 400 and "at most 2 images" in r.json()["detail"]["message"]
    finally:
        engine.max_images = old


@pytest.mark.slow
def test_q10_what_a_request_with_images_does_not_take(engine):
    client, _ = make_client(engine)
    b = {"state": "x IMG", "questions": NOUL, "assets": {"IMG": asset(64, 64)}}
    r = client.post("/v1/systemone", json={**b, "task": "t1"})
    assert r.status_code == 422 and "no registered task" in r.text
    r = client.post("/v1/systemone", json={**b, "adapter": "nope"})
    assert r.status_code == 404 and "unknown adapter" in r.text
    for extra in ({"layout": "plain"}, {"layout": "header"}, {"over_limit": "truncate"}, {"orders": 2}):
        r = client.post("/v1/systemone", json={**b, **extra})
        assert r.status_code == 200, (extra, r.text)  # the layout applies to images here; the others are read as one
        assert r.json()["usage"]["output_tokens"] == 1
    r = client.post("/v1/systemone", json={**b, "layout": "plain"})
    assert r.headers["x-decisio-route"] == "image" and "layout=plain" in r.headers["x-decisio-prompt"]
