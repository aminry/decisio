# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""The residual head on image tasks (docs/tasks.md, "The residual head" and "Image tasks").

  RH1  the tap's state-span job averages the positions of several ranges (an image state's image blocks), and only
       those
  RH2  the image blocks of a state are located in the engine's expanded prompt: each from its begin-of-image token to
       its end-of-image token, as the CPU stand-in of the vLLM path expands it
  RH3  the vLLM path's reader (`TapHidden.image_state_mean_read`): one engine call with the pictures, every token
       computed, the mean over the image blocks of the layer's states, kept per prefix
  RH4  the Mac's image engine: the state's mean comes out of the prefix's own forward (equal to a cold read and to
       mlx-vlm's own forward), and reading it changes no answer
  RH5  registration and serving: an image task fits the head on top of its gated calibration, as a text task does
       (choice of three or more options and, on images, yes/no), serves exactly `apply_residual_head` on what the task
       serves without it, and certifies on that; out of scope (two options, letter options, 50 examples or fewer, no
       state mean on this server, another base) the record says why and the task serves as before
  RH6  metrics: answers and registrations with the head are counted by route
  RH7  both engines that read images (the CPU stand-in of the vLLM path and the tiny MLX model): an image task with a
       head registers, certifies and serves

  uv run pytest -q tests/unit/test_image_residual_head.py
"""

import base64
import io
import types
from collections import OrderedDict

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from test_image_tasks import FakeImageEngine

from decisio.readout import residual_head
from decisio.readout.calibration import apply_task_prior
from decisio.readout.debias import log_probs
from decisio.serve import image_marks as marks
from decisio.serve import metrics as M
from decisio.serve.systemone import SystemOne, add_routes
from decisio.serve.tasks import IMAGE_ROUTE, TaskStore, head_v2_applies
from decisio.serve.temperature import apply_temperature

torch = pytest.importorskip("torch")

CRIT = {"cat": "a cat", "dog": "a dog", "bird": "a bird"}
KEYS = list(CRIT)
CHOICE = {"type": "choice", "instructions": "Which animal?", "criteria": CRIT}
YESNO = {"type": "noul", "instructions": "Is the animal a cat?"}
TAG = "t3st"


# ---- RH1 the tap's span job over ranges ---------------------------------------------------------------------------


def test_rh1_the_span_job_averages_its_ranges_only():
    from decisio.vllm_plugin import tap

    d = 4
    pos = np.arange(0, 14)
    wide = torch.cat([torch.as_tensor(pos, dtype=torch.float32)[:, None] * 10 + j + torch.arange(d) / d
                      for j in range(2)], dim=-1)  # fmt: skip
    tap.span_begin(3, 12, {7: 0}, ranges=[(3, 5), (8, 12)])
    tap.span_add(wide[:7], torch.as_tensor(pos[:7]), d)  # two steps, as a prompt read in chunks
    tap.span_add(wide[7:], torch.as_tensor(pos[7:]), d)
    got = tap.span_end()[7]
    at = [3, 4, 8, 9, 10, 11]
    assert np.allclose(got, wide[at, d:].mean(0).numpy(), atol=1e-6)
    tap.span_begin(3, 12, {7: 0}, ranges=[(3, 5), (8, 12)])
    tap.span_add(wide[:9], torch.as_tensor(pos[:9]), d)
    with pytest.raises(tap.SpanError, match="computed for 3 of its 6 tokens"):
        tap.span_end()
    for bad in ([(3, 6), (5, 9)], [(8, 12), (3, 5)], [(2, 5)], []):
        with pytest.raises(ValueError, match="ranges"):
            tap.span_begin(3, 12, {7: 0}, ranges=bad)
    tap.span_begin(3, 12, {7: 0})  # no ranges: the whole span, as before
    tap.span_add(wide, torch.as_tensor(pos), d)
    assert np.allclose(tap.span_end()[7], wide[3:12, d:].mean(0).numpy(), atol=1e-6)


# ---- RH2 and RH3 the vLLM path (its CPU stand-in) -----------------------------------------------------------------


def picture(w=64, h=48, seed=0):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8), "RGB")


@pytest.fixture(scope="module")
def hf_engine():
    from test_gemma_images import make_engine

    return make_engine(budget=70, max_images=4)


def test_rh2_the_image_blocks_are_begin_to_end_in_the_expanded_prompt(hf_engine):
    e = hf_engine
    imgs = [picture(), picture(w=40, h=90, seed=1)]
    state = f"Photo: {marks.mark(1, TAG)} and a sketch {marks.mark(2, TAG)} of the same mug."
    q = {"kind": "noul", "instructions": "Is the mug blue?"}
    got = e.image_state_row(state, imgs, [q], TAG)
    e.answer(state, [q], images=imgs, tag=TAG)
    exp = e.forwards[-1]["input_ids"]
    assert len(got["blocks"]) == 2 and got["pictures"] == imgs
    for (a, b), img in zip(got["blocks"], imgs):
        assert exp[a] == e.boi and exp[b - 1] == e.eoi and set(exp[a + 1 : b - 1]) == {e.image_token_id}
        assert b - a == e.expanded_tokens(img)
    other = e.image_state_row(state, [imgs[1], imgs[0]], [q], TAG)
    assert other["key"] != got["key"]  # another picture in the same place is another state
    with pytest.raises(ValueError, match="no image"):
        e.image_state_row("A text state.", [], [q], TAG)


class TapStandIn:
    """The CPU stand-in of the vLLM path as the tap reader sees it: its state-span read (skip_cache) runs the
    stand-in's own forward and adds the layers' rows to the tap's job, as the class's forward does on a card."""

    def __init__(self, e, layer):
        import threading

        self.e, self.layer, self.span_reads = e, layer, 0
        self.llm, self.tok, self._lock = None, e.tok, threading.Lock()

    def __getattr__(self, name):
        return getattr(self.e, name)

    def score_prompts(self, rows, skip_cache=False, row_mm=None, cache_salt=None, **kw):
        from decisio.vllm_plugin import tap

        assert skip_cache and len(rows) == 1 and cache_salt == tap.STATE_MEAN_SALT
        self.span_reads += 1
        exp, kw2 = self.forward_inputs(rows[0][0], row_mm[0]["image"])
        with torch.no_grad():
            out = self.e.model(input_ids=torch.tensor([exp]), output_hidden_states=True, **kw2)
        hs = out.hidden_states
        d = hs[0].shape[-1]
        wide = torch.cat([hs[-1][0], hs[self.layer][0]], dim=-1)
        half = len(exp) // 2
        for a, b in ((0, half), (half, len(exp))):
            tap.span_add(wide[a:b], torch.arange(a, b), d)
        return [np.array([0.5, 0.5])], {}

    def forward_inputs(self, ids, pics):
        e = self.e
        enc = e._image_processor()(images=pics, max_soft_tokens=e.image_budget, return_tensors="pt")
        counts = [int(c) for c in enc["num_soft_tokens_per_image"]]
        exp, k = [], 0
        for t in ids:
            if t == e.image_token_id:
                exp += [e.boi] + [t] * counts[k] + [e.eoi]
                k += 1
            else:
                exp.append(t)
        types_ = torch.tensor([[int(t == e.image_token_id) for t in exp]])
        return exp, {"pixel_values": enc["pixel_values"], "image_position_ids": enc["image_position_ids"],
                     "attention_mask": torch.ones(1, len(exp), dtype=torch.long), "mm_token_type_ids": types_}


def test_rh3_the_tap_reader_reads_the_image_blocks_mean_once_per_prefix(hf_engine):
    from decisio.serve.hidden_engine import TapHidden

    eng = TapStandIn(hf_engine, layer=2)
    reader = TapHidden(eng, layers=(2,), state_mean_layers=(2,))
    imgs = [picture(seed=3)]
    state = f"{marks.mark(1, TAG)}"
    q = {"kind": "noul", "instructions": "Is it a cat?"}
    got = reader.image_state_mean_read(state, [q], imgs, TAG)
    row = hf_engine.image_state_row(state, imgs, [q], TAG)
    exp, kw = eng.forward_inputs(row["row"][0], imgs)
    with torch.no_grad():
        hs = hf_engine.model(input_ids=torch.tensor([exp]), output_hidden_states=True, **kw).hidden_states
    (a, b), = row["blocks"]
    want = hs[2][0, a:b].float().mean(0).numpy()
    assert np.allclose(got[2], want, atol=1e-5) and got[2].dtype == np.float32
    assert eng.span_reads == 1
    again = reader.image_state_mean_read(state, [q], imgs, TAG)
    assert eng.span_reads == 1 and np.array_equal(again[2], got[2])  # kept
    assert "error" in reader.image_state_mean_read("No picture here.", [q], [], TAG)
    assert "error" in TapHidden(eng, layers=(2,)).image_state_mean_read(state, [q], imgs, TAG)


# ---- RH4 the Mac's image engine -----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def mlx_engine(tmp_path_factory):
    pytest.importorskip("mlx_vlm")
    import mlx.core as mx
    from test_mlx_images import make

    e = make(tmp_path_factory, mx, budget=70)
    e.state_mean_layers, e._state_means = (2,), OrderedDict()
    return e


def mlx_reference_mean(e, ids_exp, images, blocks, layer):
    """The layer's mean over the blocks from mlx-vlm's own language model, read cold over the whole expanded prompt
    with the token types (the library's image-block overlay), not decisio's chunked feed."""
    mx = e._mx
    emb = e._embed(mx.array([ids_exp])) * e._embed_scale
    pieces, at, k, i, arr = [], 0, 0, 0, np.array(ids_exp)
    while i < len(arr):
        if arr[i] == e.image_token_id:
            j = i
            while j < len(arr) and arr[j] == e.image_token_id:
                j += 1
            px, pos, n = e._processed(images[k])
            pieces += [emb[:, at:i], e._image_features(px, pos, n).astype(emb.dtype)[None]]
            at, i, k = j, j, k + 1
        else:
            i += 1
    pieces.append(emb[:, at:])
    types_ = mx.array([[int(t == e.image_token_id) for t in ids_exp]])
    sink = []
    e.model.language_model.model(None, inputs_embeds=mx.concatenate(pieces, axis=1), cache=e.model.make_cache(),
                                 mm_token_type_ids=types_, capture_layer_ids=[layer - 1], hidden_sink=sink)  # fmt: skip
    at = np.concatenate([np.arange(a, b) for a, b in blocks])
    return np.array(sink[0][0][mx.array(at)].astype(mx.float32).mean(axis=0))


def test_rh4_the_mac_reads_the_mean_in_the_prefixs_forward(mlx_engine):
    e = mlx_engine
    imgs = [picture(seed=5)]
    state = f"Photo: {marks.mark(1, TAG)}"
    q = {"kind": "noul", "instructions": "Is the mug blue?"}
    e._state_means.clear()
    if e.prefix_cache is not None:
        e.prefix_cache = type(e.prefix_cache)(e.prefix_cache.max_bytes)
    cold = e.image_state_mean_read(state, [q], imgs, TAG)  # nothing kept: a read of its own
    row = e.image_state_row(state, imgs, [q], TAG)
    pre = e._expand(row["row"][0][: row["prefix"]], [e._count(i) for i in imgs])
    ref = mlx_reference_mean(e, pre, imgs, row["blocks"], 2)
    assert np.allclose(cold[2], ref, atol=1e-4)
    e._state_means.clear()
    p_on, _ = e.answer(state, [q], images=imgs, tag=TAG)  # the answer's own prefix feed keeps the mean
    assert row["key"] in e._state_means
    feeds = []
    orig = e._feed_images
    e._feed_images = lambda *a, **k: feeds.append(1) or orig(*a, **k)
    try:
        kept = e.image_state_mean_read(state, [q], imgs, TAG)
    finally:
        del e._feed_images
    assert not feeds and np.allclose(kept[2], cold[2], atol=1e-5)
    layers, e.state_mean_layers = e.state_mean_layers, ()
    try:
        if e.prefix_cache is not None:
            e.prefix_cache = type(e.prefix_cache)(e.prefix_cache.max_bytes)
        p_off, _ = e.answer(state, [q], images=imgs, tag=TAG)
        assert "error" in e.image_state_mean_read(state, [q], imgs, TAG)
    finally:
        e.state_mean_layers = layers
    assert np.allclose(p_on[0], p_off[0], atol=1e-6)  # capturing a layer changes no answer


# ---- RH5 registration and serving ---------------------------------------------------------------------------------


def png(top: int, conf: float, gold: int, seed: int) -> bytes:
    """As test_image_tasks.png, with the gold option in the second pixel, which only the state mean reads."""
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)
    a[0, 0] = (top * 80, int(round(conf * 250)), 0)
    a[0, 1] = (gold * 80, 0, 0)
    b = io.BytesIO()
    Image.fromarray(a, "RGB").save(b, "PNG")
    return b.getvalue()


class HeadImageEngine(FakeImageEngine):
    """A Gemma 4 12B with --images on whose answer is often wrong and whose image state mean knows the gold option
    (the second pixel), as `image_state_mean_read` of either engine returns it."""

    family = types.SimpleNamespace(key="gemma-4-12b", large_calibration_types=("choice", "noul"))
    state_mean_layers = (residual_head.LAYER,)

    def __init__(self, reads=True, **kw):
        super().__init__(**kw)
        self.state_reads = 0
        if not reads:
            self.state_mean_layers = ()

    def image_state_mean_read(self, state, questions, images, tag):
        if not self.state_mean_layers:
            return {"error": "no layers"}
        self.state_reads += 1
        gold = images[0].convert("RGB").getpixel((1, 0))[0] // 80
        seed = int(np.frombuffer(images[0].tobytes(), dtype=np.uint8)[:64].sum())
        x = np.random.default_rng(seed).normal(0, 0.3, 16).astype(np.float32)
        x[gold] += 2.0
        return {residual_head.LAYER: x}


def make(engine=None):
    eng = engine or HeadImageEngine()
    so = SystemOne(eng, "decisio-test", task_store=TaskStore('{"model": "fake"}'))
    app = FastAPI()
    add_routes(app, so)
    return TestClient(app), so, eng


def request(top, conf, gold, seed, question=None):
    return {
        "state": {"photo": "PHOTO", "note": f"listing {seed}"},
        "questions": {"q": question or CHOICE},
        "assets": {"PHOTO": {"type": "image", "format": "png",
                             "data_base64": base64.b64encode(png(top, conf, gold, seed)).decode()}},
    }  # fmt: skip


def labelled(n, accuracy=0.5, seed=0, question=None, k=3):
    rng = np.random.default_rng(seed)
    out = []
    keys = KEYS if (question or CHOICE)["type"] == "choice" else ["yes", "no"]
    keys = keys[:k] if question and question["type"] == "choice" else keys
    for i in range(n):
        gold = int(rng.integers(0, len(keys)))
        top = gold if rng.random() < accuracy else int((gold + 1 + rng.integers(0, len(keys) - 1)) % len(keys))
        out.append({"request": request(top, 0.8, gold, 1000 * seed + i, question), "answer": keys[gold]})
    return out


def expected(so, task, body):
    """What the task serves for `body`, from its record: the plain readout (in (yes, no) order for yes/no), the gated
    calibration or the image temperature, then `apply_residual_head` on the state mean."""
    from decisio.serve.systemone import SystemOneRequest

    eng = so.engine
    img = Image.open(io.BytesIO(base64.b64decode(body["assets"]["PHOTO"]["data_base64"])))
    wire = SystemOneRequest.model_validate({"state": "", "questions": body["questions"]}).questions["q"]
    eq, _, swapped = so.engine_question(wire)
    p, _ = eng.answer("s", [eq], images=[img], tag="x")
    p = np.asarray(p[0], dtype=np.float64)
    p = p[::-1].copy() if swapped else p
    T = so.image_temperature_of(wire.type, None, len(task["options"]))
    cal = task["calibration"]
    p = apply_task_prior(log_probs(p), cal, T) if cal.get("applied") else apply_temperature(p, T)
    x = eng.image_state_mean_read(None, None, [img], None)[residual_head.LAYER]
    return residual_head.apply_residual_head(p, np.asarray(x, dtype=np.float64), task["head_v2"], task["options"])


def served(client, body):
    r = client.post("/v1/systemone", json=body)
    assert r.status_code == 200, r.text
    return r


@pytest.mark.parametrize("question", [CHOICE, YESNO])
def test_rh5_an_image_task_fits_and_serves_the_head_on_its_gated_answer(question):
    client, so, eng = make()
    r = client.post("/v1/tasks", json={"id": "pets", "examples": labelled(200, question=question)})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["route"] == IMAGE_ROUTE and out["head_v2"]["applied"], out["head_v2"]
    assert out["head_v2"]["reason"] == "cross-validated gain" and out["head_v2"]["weight"] == 1.0
    assert not out["head"]["applied"] and "no intent head" in out["head"]["reason"]
    task = next(iter(so.task_store.by_key.values()))
    assert head_v2_applies(task) and eng.state_reads == 200
    keys = KEYS if question["type"] == "choice" else ["yes", "no"]
    right = 0
    for i, ex in enumerate(labelled(60, seed=7, question=question)):
        body = ex["request"]
        a = served(client, body).json()["answers"]["q"]
        p = [a["probabilities"][k] for k in keys] if question["type"] == "choice" else [a["noul"], 1 - a["noul"]]
        assert np.allclose(p, expected(so, task, body), atol=1e-12)
        right += keys[int(np.argmax(p))] == ex["answer"]
    assert right >= 55  # the base answer is right half the time; the state mean knows the gold


def test_rh5_the_certificate_reads_the_served_distribution_with_the_head():
    client, so, _ = make()
    r = client.post("/v1/tasks", json={"id": "pets", "examples": labelled(240), "certify": {"alpha": 0.1}})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["head_v2"]["applied"]
    check = out["certificate"]["served_check"]
    assert out["certificate"]["certified"] and check["max_shift"] < 1e-12 and check["top_answer_changed"] == 0
    a = served(client, labelled(1, seed=9)[0]["request"]).json()["answers"]["q"]
    assert "certified" in a


@pytest.mark.parametrize(
    "case, word",
    [
        ("two options", "at least 3 options"),
        ("letters", "positional letters"),
        ("fifty", "more than 50"),
        ("no reader", "decisio_tap_state_mean_layers"),
        ("other base", "Gemma 4 12B only"),
    ],
)
def test_rh5_out_of_scope_the_record_says_why_and_the_task_serves_as_before(case, word):
    eng = HeadImageEngine(reads=case != "no reader")
    if case == "other base":
        eng.family = types.SimpleNamespace(key="gemma-4-31b", large_calibration_types=("choice", "noul"))
    client, so, _ = make(eng)
    q = CHOICE
    if case == "two options":
        q = {"type": "choice", "instructions": "Cat or dog?", "criteria": {"cat": "a cat", "dog": "a dog"}}
    if case == "letters":
        q = {"type": "choice", "instructions": "Which animal? A cat, B dog, C bird", "criteria": dict.fromkeys("ABC")}
    n = 50 if case == "fifty" else 120
    ex = labelled(n, question=q, k=len(q["criteria"]))
    if case == "letters":
        for e in ex:
            e["answer"] = "ABC"[KEYS.index(e["answer"])]
    r = client.post("/v1/tasks", json={"id": "pets", "examples": ex})
    assert r.status_code == 200, r.text
    rec = r.json()["head_v2"]
    assert not rec["applied"] and word in rec["reason"], rec
    reads = eng.state_reads
    a = served(client, ex[0]["request"])
    assert a.headers["x-decisio-tasks"] == "pets" and eng.state_reads == reads  # no state read when there is no head


def test_rh5_a_text_yes_no_task_keeps_the_text_rule():
    task = {"type": "noul", "head_v2": {"applied": True}, "head": {}}
    assert not head_v2_applies(task) and head_v2_applies({**task, "route": IMAGE_ROUTE})
    assert head_v2_applies({**task, "type": "choice"})


# ---- RH6 metrics ----------------------------------------------------------------------------------------------------


def test_rh6_the_head_is_counted_by_route():
    _, so, _ = make()
    so.observe_requests = True
    monitor = M.Monitoring(so.engine, so, None)
    app = FastAPI()
    app.state.observe_requests = True
    add_routes(app, so)
    app.add_middleware(M.ObserveRequests, monitoring=monitor)
    c = TestClient(app)
    assert c.post("/v1/tasks", json={"id": "pets", "examples": labelled(200)}).status_code == 200
    assert c.post("/v1/systemone", json=labelled(1, seed=3)[0]["request"]).status_code == 200
    text = monitor.exposition().decode()
    assert 'decisio_teach_residual_head_registrations_total{applied="true",route="image"} 1.0' in text
    assert 'decisio_teach_residual_head_answers_total{route="image"} 1.0' in text


# ---- RH7 both engines -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["vllm-path-cpu", "mlx"])
def test_rh7_both_engines_register_certify_and_serve_an_image_head(backend, hf_engine, tmp_path_factory, monkeypatch):
    from decisio.serve.hidden_engine import TapHidden

    monkeypatch.setattr(residual_head, "LAYER", 2)  # the tiny models have four layers
    if backend == "mlx":
        pytest.importorskip("mlx_vlm")
        import mlx.core as mx
        from test_mlx_images import make as make_mlx

        eng = make_mlx(tmp_path_factory, mx, budget=70)
        eng.state_mean_layers, eng._state_means = (2,), OrderedDict()
        hidden = None
    else:
        eng = hf_engine
        hidden = TapHidden(TapStandIn(hf_engine, layer=2), layers=(2,), state_mean_layers=(2,))
    so = SystemOne(eng, "decisio-test", task_store=TaskStore('{"model": "tiny"}'), hidden_engine=hidden)
    assert so.image_head_v2_scope() is None
    app = FastAPI()
    add_routes(app, so)
    client = TestClient(app, headers={"x-decisio-client": "test"})
    rng = np.random.default_rng(0)
    q = {"type": "noul", "instructions": "Is the picture mostly red?"}
    ex = []
    for i in range(120):
        red = bool(rng.random() < 0.5)
        a = rng.integers(0, 60, (48, 48, 3), dtype=np.uint8)
        a[..., 0 if red else 2] += 180
        b = io.BytesIO()
        Image.fromarray(a, "RGB").save(b, "PNG")
        body = {
            "state": {"photo": "PIC", "n": i},
            "questions": {"q": q},
            "assets": {"PIC": {"type": "image", "format": "png",
                               "data_base64": base64.b64encode(b.getvalue()).decode()}},
        }  # fmt: skip
        ex.append({"request": body, "answer": "yes" if red else "no"})
    r = client.post("/v1/tasks", json={"id": "red", "examples": ex, "certify": {"alpha": 0.5, "min_examples": 1}})
    assert r.status_code == 200, r.text
    out = r.json()
    rec = out["head_v2"]
    read = hidden.engine.span_reads if hidden is not None else len(eng._state_means)
    assert rec["layer"] == 2 and rec["reason"] and read >= 60  # every fit example's state mean was read
    if rec["applied"]:
        check = out["certificate"].get("served_check")
        if check is not None:
            assert check["max_shift"] < 1e-9 and check["top_answer_changed"] == 0
    a = client.post("/v1/systemone", json=ex[0]["request"])
    assert a.status_code == 200 and a.headers["x-decisio-tasks"] == "red"
