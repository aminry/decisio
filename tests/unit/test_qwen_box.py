# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""Box questions on Qwen3.5-4B (`--images on`, decisio.serve.qwen_images with decisio.serve.box_images) on the CPU
stand-in.

The engine is the stand-in of the 4B's family (Qwen/Qwen3.5-0.8B-Base, the real tokenizer and processor) with a scripted
generation, as tests/unit/test_box_serving.py does for the Gemma bases: the checks are about the Qwen dialect, the
wire, the prompt, the geometry and the refusals, not about any model's boxes.

  Y1  the wire: a scripted reply written the Qwen way (`bbox_2d`, x first, "Ġ" for a space) is a box in the image's
      fractions, in the request's order beside other questions; headers, health and usage
  Y2  the rows: the shared prefix, the Qwen instruction, the forced reply prefix (json fence, list, key), the
      question's own images; one batch for all the Boxes; the presence read on the same prefix
  Y3  the order: x first is read as left, top, right, bottom; a swapped box is flagged as on Gemma
  Y4  the grid: coordinates are fractions of the picture sent, whatever the processor resized it to and whether the
      picture was padded: resized and padded pictures give the box of their own pixels, to the grid's 0.001
  Y5  the refusals are the Gemma route's, and a head-capable engine outside the server's process cannot write a box
  Y6  the readout reads the Qwen reply: byte-level space tokens, a first coordinate of four digits, null for no box

  uv run pytest -q tests/unit/test_qwen_box.py
"""

import base64
import io
import os

import numpy as np
import pytest
from PIL import Image

from decisio.families import QWEN35_4B
from decisio.readout import box as B
from decisio.readout.letters import PromptFormat
from decisio.serve import image_marks as marks
from decisio.serve import vllm_engine as sv

# every test here serves through the CPU stand-in, which loads a small model: the slow tier, the fast one being near its
# time limit
pytestmark = pytest.mark.slow
MODEL = os.environ.get("DECISIO_IMAGE_TEST_MODEL", "Qwen/Qwen3.5-0.8B-Base")
FORMAT = PromptFormat(tail="spaced", slot="template", variants="summed", system_prompt=True, layout="plain")


def asset_of(img):
    b = io.BytesIO()
    img.save(b, "PNG")
    return {"type": "image", "format": "png", "data_base64": base64.b64encode(b.getvalue()).decode()}


def asset(w=96, h=96, seed=0):
    rng = np.random.default_rng(seed)
    return asset_of(Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8), "RGB"))


def sure(tok):
    return (tok, [(tok, 0.0)])


def script(nums, tail=True):
    """The steps of a Qwen reply after the forced prefix: `x_min, y_min, x_max, y_max`, one digit per step, the
    byte-level space token ("Ġ") after each comma, `],` ending the list."""
    steps = []
    for i, n in enumerate(nums):
        if i:
            steps.append(sure("Ġ"))
        steps += [sure(d) for d in str(n)]
        steps.append(sure("]," if i == 3 else ","))
    if tail:
        steps += [sure('Ġ"'), sure("label"), sure('":'), sure('Ġ"')]
    return steps


@pytest.fixture(scope="module")
def engine():
    from decisio.serve.hf_letters import HFImageLettersEngine

    e = HFImageLettersEngine(MODEL, same_engine=True, image_budget=QWEN35_4B.image_budget)
    e.fmt, e.family = FORMAT, QWEN35_4B
    e.box_calls = []
    e.reply = lambda i, r: script([200, 100, 800, 500])

    def generate_rows(rows, adapter=None, row_mm=None, row_mm_uuids=None, max_tokens=32, top=20, **kw):
        e.box_calls.append(
            {
                "rows": [list(r) for r in rows],
                "adapter": adapter,
                "row_mm": row_mm,
                "max_tokens": max_tokens,
                "top": top,
            }
        )
        gens = [e.reply(i, r) for i, r in enumerate(rows)]
        return gens, {
            "generate_ms": 2.0,
            "generated_tokens": [len(g) for g in gens],
            "cached_tokens": [0] * len(gens),
            "engine_prompt_tokens": [len(r) for r in rows],
        }

    e.generate_rows = generate_rows
    return e


@pytest.fixture(autouse=True)
def _reset(engine):
    engine.box_calls.clear()
    engine.scored_rows.clear()
    engine.reply = lambda i, r: script([200, 100, 800, 500])
    engine.fmt = FORMAT


def make_client(engine, **kw):
    from fastapi.testclient import TestClient

    from decisio.serve.systemone import SystemOne

    so = SystemOne(engine, "decisio-test", **kw)
    return TestClient(sv.make_app(engine, so), headers={"x-decisio-client": "test"}), so


def body(**kw):
    out = {
        "state": {"listing": "ITEM", "title": "Blue ceramic mug, 350 ml"},
        "questions": {
            "where": {"type": "box", "instructions": "the mug"},
            "colour": {
                "type": "choice",
                "instructions": "Which colour is the mug?",
                "criteria": {"blue": None, "red": None},
            },
        },
        "assets": {"ITEM": asset(200, 150, 1)},
    }
    out.update(kw)
    return out


def text_of(engine, ids):
    return engine.tok.decode(ids)


# ---- Y1 --------------------------------------------------------------------------------------------------------------


def test_y1_a_qwen_reply_is_a_box_in_the_images_fractions(engine):
    client, _ = make_client(engine)
    r = client.post("/v1/systemone", json=body())
    assert r.status_code == 200, r.text
    ans = r.json()["answers"]
    assert list(ans) == ["where", "colour"]
    # x first: left 200, top 100, right 800, bottom 500 on the 0-1000 grid
    assert ans["where"]["box"] == {"top": 0.1, "bottom": 0.5, "left": 0.2, "right": 0.8}
    assert 0.0 < ans["where"]["confidence"] <= 1.0
    assert ans["colour"]["type"] == "choice"
    assert r.headers["x-decisio-box"] == "calibrated=false; tokens=%d; flags=none" % len(script([200, 100, 800, 500]))
    assert "box=2.0" in r.headers["x-decisio-stages"]
    h = client.get("/health").json()["images"]
    assert h["box"] is True and h["budget"] == engine.image_budget


def test_y1_two_boxes_in_one_batch_and_a_mixed_order(engine):
    engine.reply = lambda i, r: script([[200, 100, 800, 500], [0, 0, 1000, 1000]][i])
    client, _ = make_client(engine)
    b = body()
    b["questions"] = {
        "a": {"type": "box", "instructions": "the mug"},
        "n": {"type": "noul", "instructions": "Is it blue?"},
        "b": {"type": "box", "instructions": "the saucer"},
    }
    r = client.post("/v1/systemone", json=b)
    assert r.status_code == 200, r.text
    ans = r.json()["answers"]
    assert list(ans) == ["a", "n", "b"]
    assert ans["b"]["box"] == {"top": 0.0, "bottom": 1.0, "left": 0.0, "right": 1.0}
    assert len(engine.box_calls) == 1 and len(engine.box_calls[0]["rows"]) == 2


# ---- Y2 --------------------------------------------------------------------------------------------------------------


def test_y2_rows_carry_the_qwen_instruction_and_the_forced_reply(engine):
    client, _ = make_client(engine)
    b = body()
    b["questions"]["where"]["instructions"] = "the mug in QPIC"
    b["assets"]["QPIC"] = asset(64, 64, 2)
    r = client.post("/v1/systemone", json=b)
    assert r.status_code == 200, r.text
    (call,) = engine.box_calls
    (row,) = call["rows"]
    text = text_of(engine, row)
    assert text.endswith(B.QWEN.reply_prefix) and B.QWEN.reply_prefix.endswith('"bbox_2d": [')
    assert "Locate the mug in" in text and "output its bbox coordinates using JSON format." in text
    assert "<|im_start|>assistant\n<think>\n\n</think>\n\n```json" in text and "Answer:" not in text
    assert row.count(engine.image_token_id) == 2  # the state's image and the question's own
    assert call["max_tokens"] == 32 and call["top"] == 20
    assert [m["image"] and len(m["image"]) for m in call["row_mm"]] == [2]
    assert [ids for ids, _ in engine.scored_rows if "Is this in the picture: the mug in" in text_of(engine, ids)]
    # the dialect's layout: no system turn, the state's picture first in the turn and its text after it
    assert "<|im_start|>system" not in text
    first = row.index(engine.image_token_id)
    assert text_of(engine, row[:first]).endswith("<|im_start|>user\n<|vision_start|>")
    assert "listing: [image 1]\ntitle: Blue ceramic mug, 350 ml" in text
    # the presence read is the decision route's own prompt, with its system turn
    yn = [ids for ids, _ in engine.scored_rows if "Is this in the picture: the mug in" in text_of(engine, ids)]
    assert "<|im_start|>system" in text_of(engine, yn[0])


def test_y2_the_state_layout_puts_every_picture_first_in_reading_order(engine):
    tag = "0123456789abcdef"
    state = f"scene_a: {marks.mark(2, tag)}\nscene_b: {marks.mark(1, tag)}\nnote: no mark here"
    out = engine._state_for_box(state, tag)
    assert (
        out == f"{marks.mark(2, tag)}{marks.mark(1, tag)}\nscene_a: [image 2]\nscene_b: [image 1]\nnote: no mark here"
    )
    assert engine._state_for_box("only text", tag) == "only text"
    # the Gemma dialect leaves the state where it stands
    from decisio.serve.box_images import BoxImageRequests

    gemma = object.__new__(type("G", (BoxImageRequests,), {}))
    assert gemma._state_for_box(state, tag) == state


def test_y2_the_forced_prefix_tokenizes_as_the_model_writes_it(engine):
    ids = engine.tok.encode("\n\n" + B.QWEN.reply_prefix + "238", add_special_tokens=False)
    names = [engine.tok.decode([i]) for i in ids]
    assert names[-3:] == ["2", "3", "8"] and names[-4] == " ["  # the bracket, then one token per digit


# ---- Y3 --------------------------------------------------------------------------------------------------------------


def test_y3_a_swapped_box_is_flagged_and_ordered(engine):
    from decisio.serve.systemone import SystemOne, SystemOneRequest

    tag = "0123456789abcdef"
    req = SystemOneRequest(
        state="Photo:" + marks.mark(1, tag) + "Blue mug", questions={"where": {"type": "box", "instructions": "mug"}}
    )
    engine.reply = lambda i, r: script([800, 500, 200, 100])
    out = SystemOne(engine, "decisio-test").answer(req, None, [Image.new("RGB", (96, 96))], image_tag=tag)
    assert out["_timing"]["box"]["questions"]["where"]["flags"] == ["swapped_y", "swapped_x"]
    assert out["answers"]["where"]["box"] == {"top": 0.1, "bottom": 0.5, "left": 0.2, "right": 0.8}


# ---- Y4 --------------------------------------------------------------------------------------------------------------


def model_frame(engine, img, box_px):
    """The 0-1000 coordinates (x_min, y_min, x_max, y_max) a model that sees the processor's resized picture writes
    for a box given in the original's pixels: the picture is stretched to the processor's size, the grid over that."""
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    ip = engine.processor.image_processor
    h, w = smart_resize(
        img.height, img.width, factor=32, min_pixels=ip.size["shortest_edge"], max_pixels=ip.size["longest_edge"]
    )
    x0, y0, x1, y1 = box_px
    sx, sy = w / img.width, h / img.height
    return [
        round(x0 * sx / w * 1000),
        round(y0 * sy / h * 1000),
        round(x1 * sx / w * 1000),
        round(y1 * sy / h * 1000),
    ], (
        h,
        w,
    )


SHAPES = [(300, 400), (1000, 333), (50, 50), (1920, 1080), (4000, 3000)]


@pytest.mark.parametrize("size", SHAPES)
@pytest.mark.parametrize("pad", [None, (40, 10, 0, 90)])
def test_y4_resized_and_padded_pictures_give_the_boxes_of_their_own_pixels(engine, size, pad):
    w, h = size
    img = Image.new("RGB", (w, h), "white")
    box_px = (w * 0.25, h * 0.4, w * 0.75, h * 0.9)
    if pad:  # the caller pads the picture (left, top, right, bottom pixels) before sending it: the box moves with it
        left, top, right, bottom = pad
        padded = Image.new("RGB", (w + left + right, h + top + bottom), "black")
        padded.paste(img, (left, top))
        img, box_px = padded, (box_px[0] + left, box_px[1] + top, box_px[2] + left, box_px[3] + top)
    coords, _ = model_frame(engine, img, box_px)
    engine.reply = lambda i, r: script(coords)
    client, _ = make_client(engine)
    b = body()
    b["questions"] = {"where": {"type": "box", "instructions": "the object"}}
    b["assets"] = {"ITEM": asset_of(img)}
    r = client.post("/v1/systemone", json=b)
    assert r.status_code == 200, r.text
    got = r.json()["answers"]["where"]["box"]
    want = {
        "left": box_px[0] / img.width,
        "top": box_px[1] / img.height,
        "right": box_px[2] / img.width,
        "bottom": box_px[3] / img.height,
    }
    # the answer carries two decimals (as the Gemma route's): the grid's 0.001 and the rounding to 0.01 are all that
    # separates it from the pixels, whatever the processor resized the picture to
    for k, v in want.items():
        assert got[k] == pytest.approx(v, abs=0.0061), (size, pad, k)


# ---- Y5 --------------------------------------------------------------------------------------------------------------


def refused(client, b, needle):
    r = client.post("/v1/systemone", json=b)
    assert r.status_code == 400, r.text
    d = r.json()["detail"]
    assert d["error_type"] == "api_usage_error" and needle in d["message"], d


def test_y5_the_refusals_are_the_gemma_routes(engine):
    client, _ = make_client(engine)
    refused(client, body(orders=2), "one order")
    refused(client, body(task="t1"), "no registered task")
    b = body()
    b["state"], b["assets"] = "A mug.", None
    del b["assets"]
    refused(client, b, "needs an image")
    refused(client, body(layout="header"), "plain layout")


def test_y5_a_header_default_server_reads_the_state_twice_and_still_answers(engine):
    engine.fmt = PromptFormat(tail="spaced", slot="template", variants="summed", system_prompt=True, layout="header")
    client, _ = make_client(engine)
    r = client.post("/v1/systemone", json=body())
    assert r.status_code == 200, r.text
    assert r.json()["answers"]["where"]["box"] == {"top": 0.1, "bottom": 0.5, "left": 0.2, "right": 0.8}


def test_y5_a_head_class_outside_the_server_process_cannot_write_a_box(engine):
    engine.hidden_class, engine.engine_process = True, "separate"
    try:
        assert "engine-process in" in engine.box_blocked()
        client, _ = make_client(engine)
        refused(client, body(), "--engine-process in")
    finally:
        del engine.hidden_class, engine.engine_process
    assert engine.box_blocked() is None


# ---- Y6 --------------------------------------------------------------------------------------------------------------


def test_y6_the_readout_reads_byte_level_tokens_and_the_xy_order():
    steps = script([238, 560, 412, 842])
    pairs, used = B.parse_coordinates(steps, prefix_in_steps=False)
    est = [B.estimate_coordinate(d, t) for d, t in pairs]
    assert [e.greedy for e in est] == [238, 560, 412, 842]
    box = B.assemble_box(est, "xy")
    assert (box.box.left, box.box.top, box.box.right, box.box.bottom) == (0.238, 0.56, 0.412, 0.842)
    assert list(box.edges) == list(B.EDGE_NAMES) and box.edges["x_min"].greedy == 238
    assert B.canonical_edges(["x0", "y0", "x1", "y1"], "xy") == ["y0", "x0", "y1", "x1"]
    with pytest.raises(ValueError, match="order"):
        B.canonical_edges([1, 2, 3, 4], "zz")


def test_y6_a_four_digit_coordinate_and_a_null_reply():
    pairs, _ = B.parse_coordinates(script([0, 0, 1000, 1000]), prefix_in_steps=False)
    assert [e.greedy for e in (B.estimate_coordinate(d, t) for d, t in pairs)] == [0, 0, 1000, 1000]
    with pytest.raises(B.BoxAbsentSignal):
        B.parse_coordinates([sure("null"), sure("],")], prefix_in_steps=False)


def test_y6_the_dialects_are_what_the_engines_say():
    assert B.DIALECTS["gemma"] is B.GEMMA and B.DIALECTS["qwen"] is B.QWEN
    assert B.GEMMA.order == "yx" and B.QWEN.order == "xy"
    assert B.render_box_prompt("the mug", B.QWEN) == "Locate the mug, output its bbox coordinates using JSON format."
    assert B.render_box_prompt(None, B.QWEN).startswith("Locate the main subject of the image, ")
    assert B.render_box_prompt("the mug").startswith("Detect the mug. Output a single bounding box")
