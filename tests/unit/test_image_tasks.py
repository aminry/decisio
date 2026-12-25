# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""Image tasks: Teach and Certify for requests with images on a base that reads them itself (`--images on`;
docs/tasks.md, "Image tasks").

  I1  registration: examples with images register an image task (choice and yes/no), its record says so, and the
      listing shows it; a mix of text and image examples is refused, so are the features an image task does not have
      (layout, context, fast table, labels, dynamic options, coverage examples, score questions, a question's own image)
  I2  routing: an image task answers the requests with images of its question and no text request; a text task answers
      text requests and no request with images; both can be registered for the same question, side by side
  I3  "task" on a request: an image task on a request with images, a text task on one without; the other way round is a
      422 that names the mismatch
  I4  the no-harm gate: cross-fitted on the fit examples, the calibration is applied only where it beats the model's
      own confidence on log loss without a worse ECE; otherwise the task serves the model's confidence and says so
  I5  the certificate: alpha, coverage and the certified fields on an image request's answer; the served check reads
      zero shift (the answer is scored by the registration's function); the label-count estimate says it has none
  I6  text tasks are unchanged: their key, fingerprint and record carry no image field, and an image request never
      finds them
  I7  metrics: decisio_teach_answers_total and decisio_teach_registrations_total carry the route and the gate's outcome
  I8  both engines that read images (the CPU stand-in of the vLLM path, and the tiny MLX model on Apple silicon): an
      image task registers, certifies and serves the same way, its certified answer equal to its served check

  uv run pytest -q tests/unit/test_image_tasks.py
"""

import base64
import io
import types

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from test_certified_answers import FakeEngine

from decisio.serve import metrics as M
from decisio.serve.systemone import SystemOne, add_routes
from decisio.serve.tasks import (
    IMAGE_ROUTE,
    IMAGE_TASK_BASE_KEYS,
    IMAGE_TASK_BASES,
    TaskStore,
    image_fingerprint,
    mean_log_loss,
    no_harm_gate,
    task_key,
    top_label_ece,
)

CRIT = {"cat": "a cat", "dog": "a dog", "bird": "a bird"}
YESNO = {"type": "noul", "instructions": "Is the animal a cat?"}


def png(top: int, conf: float, seed: int) -> bytes:
    """A picture whose first pixel tells the fake engine its answer: red is the top option, green the confidence;
    the rest is noise, so every picture is its own input."""
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)
    a[0, 0] = (top * 80, int(round(conf * 250)), 0)
    b = io.BytesIO()
    Image.fromarray(a, "RGB").save(b, "PNG")
    return b.getvalue()


def asset(top, conf, seed):
    return {"type": "image", "format": "png", "data_base64": base64.b64encode(png(top, conf, seed)).decode()}


class FakeImageEngine(FakeEngine):
    """FakeEngine (the state's `top:confidence` sets a text answer) that also reads images as a Gemma base with
    `--images on` does: the first picture's first pixel sets the answer. `skew`: the share of the confidence moved
    onto the first option, which a calibration can undo."""

    images_enabled = True
    images_placed = True
    image_budget = 560
    max_images = 8

    # the 12B's calibration scope: from 50 examples, the temperature and bias fitted together, as on Gemma 4 12B
    family = types.SimpleNamespace(key="fake-base", large_calibration_types=("choice", "noul"))

    def __init__(self, skew=0.0):
        super().__init__()
        self.skew = skew
        self.image_reads = 0

    def facts(self):
        return {**super().facts(), "images": {"enabled": True, "budget": self.image_budget}}

    def answer(self, state, questions, adapter=None, images=None, tag=None):
        if not images:
            return super().answer(state, questions, adapter)
        assert tag is not None
        self.image_reads += 1
        r, g, _ = images[0].convert("RGB").getpixel((0, 0))
        top, conf = r // 80, g / 250
        out = []
        for q in questions:
            k = len(q["options"]) if q.get("options") else 2
            p = np.full(k, (1 - conf) / (k - 1))
            p[min(top, k - 1)] = conf
            p = (1 - self.skew) * p
            p[0] += self.skew
            out.append(p)
        return out, {"image_tokens": [10] * len(images)}


def make(engine=None, **kw):
    eng = engine or FakeImageEngine()
    so = SystemOne(eng, "decisio-test", task_store=TaskStore('{"model": "fake"}'), **kw)
    app = FastAPI()
    add_routes(app, so)
    return TestClient(app), so, eng


def image_request(top, conf, seed, question=None):
    return {
        "state": {"photo": "PHOTO", "note": f"listing {seed}"},
        "questions": {"q": question or {"type": "choice", "instructions": "Which animal?", "criteria": CRIT}},
        "assets": {"PHOTO": asset(top, conf, seed)},
    }


def text_request(top, conf, seed, question=None):
    return {
        "state": {"message": f"{top}:{conf}:{seed}"},
        "questions": {"q": question or {"type": "choice", "instructions": "Which animal?", "criteria": CRIT}},
    }


KEYS = list(CRIT)


def labelled(n, accuracy, seed=0, conf_right=0.93, conf_wrong=0.7, question=None, kind="image", k=3):
    """n labelled image (or text) examples: the engine's top option is the gold with probability `accuracy`."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        gold = int(rng.integers(0, k))
        right = rng.random() < accuracy
        top = gold if right else (gold + 1 + int(rng.integers(0, k - 1))) % k
        conf = float(np.clip(rng.normal(conf_right if right else conf_wrong, 0.03), 0.4, 0.996))
        make_req = image_request if kind == "image" else text_request
        req = make_req(top, round(conf, 4), seed * 10_000 + i, question)
        answer = KEYS[gold] if question is None or question.get("type") == "choice" else ["yes", "no"][gold]
        out.append({"request": req, "answer": answer})
    return out


def register(client, body):
    r = client.post("/v1/tasks", json=body)
    assert r.status_code == 200, r.text
    return r.json()


# ---- I1 registration ----------------------------------------------------------------------------------------------


def test_i1_examples_with_images_register_an_image_task():
    client, so, eng = make()
    out = register(client, {"id": "animals", "examples": labelled(60, 0.9)})
    assert out["route"] == IMAGE_ROUTE
    assert out["fingerprint"] == so.task_store.image_fingerprint
    gate = out["calibration"]["gate"]
    assert gate["folds"] == 5 and gate["n"] == 60 and set(gate) >= {"base", "calibrated", "passed", "reason", "rule"}
    assert out["head"]["applied"] is False and "no intent head" in out["head"]["reason"]
    assert out["head_v2"]["applied"] is False and "Gemma 4 12B" in out["head_v2"]["reason"]  # a fake base
    assert eng.image_reads == 60  # each example read alone, with its images
    listed = client.get("/v1/tasks").json()
    assert [t["route"] for t in listed["tasks"] if t["id"] == "animals"] == [IMAGE_ROUTE]


def test_i1_a_yes_no_image_task_registers():
    client, so, _ = make()
    out = register(client, {"id": "cat", "examples": labelled(40, 0.95, question=YESNO, k=2)})
    assert out["route"] == IMAGE_ROUTE and out["type"] == "noul"


def test_i1_text_and_image_examples_together_are_refused():
    client, _, _ = make()
    mixed = labelled(10, 0.9) + labelled(10, 0.9, seed=1, kind="text")
    r = client.post("/v1/tasks", json={"id": "mixed", "examples": mixed})
    assert r.status_code == 422
    assert "text or image, not both" in r.json()["detail"]


@pytest.mark.parametrize(
    "extra, word",
    [
        ({"layout": "plain"}, "layout"),
        ({"context": "Shelter intake rules."}, "context"),
        ({"fast_table": True, "certify": {"alpha": 0.1}}, "fast_table"),
        ({"labels": {"enabled": True}}, "labels"),
        ({"options": "dynamic"}, "options"),
        ({"coverage_examples": ["a text"]}, "coverage_examples"),
    ],
)
def test_i1_what_an_image_task_does_not_have_is_refused(extra, word):
    client, _, _ = make()
    r = client.post("/v1/tasks", json={"id": "x", "examples": labelled(60, 0.9), **extra})
    assert r.status_code == 422, r.text
    assert word in str(r.json()["detail"])


def test_i1_a_score_question_and_a_question_image_are_refused():
    client, _, _ = make()
    score = {"type": "score", "instructions": "How cute?", "criteria": ["not", "very"]}
    ex = [{"request": image_request(0, 0.9, i, score), "answer": 1} for i in range(12)]
    r = client.post("/v1/tasks", json={"id": "s", "examples": ex})
    assert r.status_code == 422 and "choice or yes/no" in r.json()["detail"]
    own = {"type": "noul", "instructions": "Is QPIC a cat?"}
    body = image_request(0, 0.9, 1, own)
    body["assets"]["QPIC"] = asset(0, 0.9, 99)
    r = client.post("/v1/tasks", json={"id": "q", "examples": [{"request": body, "answer": "yes"}]})
    assert r.status_code == 422 and "images are in the state" in r.json()["detail"]


def test_i1_the_second_image_route_takes_no_image_task():
    eng = FakeImageEngine()
    eng.images_enabled = False  # a text engine; a second engine reads the images (--image-model)
    so = SystemOne(eng, "decisio-test", task_store=TaskStore("fp"), image_engine=FakeImageEngine())
    app = FastAPI()
    add_routes(app, so)
    r = TestClient(app).post("/v1/tasks", json={"id": "x", "examples": labelled(20, 0.9)})
    assert r.status_code == 422 and "--images on" in r.json()["detail"]


# ---- I2, I3 routing and "task" ------------------------------------------------------------------------------------


def served(client, body, **headers):
    r = client.post("/v1/systemone", json=body, headers=headers)
    assert r.status_code == 200, r.text
    return r


def test_i2_an_image_task_answers_image_requests_and_a_text_task_text_requests():
    client, so, _ = make(FakeImageEngine(skew=0.3))
    register(client, {"id": "img", "examples": labelled(80, 0.9)})
    register(client, {"id": "txt", "examples": labelled(80, 0.9, kind="text")})
    assert len(so.task_store.by_key) == 2  # the same question, one task per route
    assert served(client, image_request(1, 0.9, 5)).headers["x-decisio-tasks"] == "img"
    assert served(client, text_request(1, 0.9, 5)).headers["x-decisio-tasks"] == "txt"


def test_i2_a_text_task_alone_is_not_applied_to_an_image_request():
    client, _, _ = make()
    register(client, {"id": "txt", "examples": labelled(30, 0.9, kind="text")})
    r = served(client, image_request(1, 0.9, 5))
    assert r.headers.get("x-decisio-tasks", "") == ""
    assert "certified" not in r.json()["answers"]["q"]


def test_i3_task_on_the_wrong_route_is_refused_naming_the_mismatch():
    client, _, _ = make()
    register(client, {"id": "img", "examples": labelled(30, 0.9)})
    register(client, {"id": "txt", "examples": labelled(30, 0.9, kind="text")})
    assert served(client, {**image_request(1, 0.9, 5), "task": "img"}).headers["x-decisio-tasks"] == "img"
    r = client.post("/v1/systemone", json={**image_request(1, 0.9, 5), "task": "txt"})
    assert r.status_code == 422 and "is a text task and this request carries images" in r.json()["detail"]
    r = client.post("/v1/systemone", json={**text_request(1, 0.9, 5), "task": "img"})
    assert r.status_code == 422 and "is an image task and this request carries no images" in r.json()["detail"]


# ---- I4 the no-harm gate ------------------------------------------------------------------------------------------


def test_i4_gate_unit_applies_only_a_fit_that_helps():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 100)
    lps = []
    for g in y:  # overconfident: 0.97 on the top, right 60% of the time
        top = g if rng.random() < 0.6 else (g + 1) % 3
        p = np.full(3, 0.015)
        p[top] = 0.97
        lps.append(np.log(p))
    folds = [i % 5 for i in range(100)]
    flatten = {"format": "decisio-task-prior/1", "K": 3, "bias": [0, 0, 0], "applied": True, "temperature": 4.0}
    sharpen = {**flatten, "temperature": 0.25}

    def as_fit(rec):
        return lambda idx: {**rec, "temperature": 1.0, "applied": True, "bias": [0.0] * 3}

    # a fit whose correction is a no-op cannot beat the base: kept off
    rec = no_harm_gate({**flatten, "temperature": 1.0}, lps, y, as_fit(flatten), 1.0, folds)
    assert rec["applied"] is False and rec["gate"]["passed"] is False and rec["reason"].startswith("no-harm gate")
    # a fit that softens an overconfident readout passes
    from decisio.readout import calibration as C

    helps = lambda idx: C.fit_c_prior([lps[i] for i in idx], [y[i] for i in idx], temperature=1.0)  # noqa: E731
    rec = no_harm_gate(C.fit_c_prior(lps, y, temperature=1.0), lps, y, helps, 1.0, folds)
    assert rec["applied"] is True and rec["gate"]["passed"] is True
    assert rec["gate"]["calibrated"]["log_loss"] < rec["gate"]["base"]["log_loss"]
    assert rec["gate"]["calibrated"]["ece"] <= rec["gate"]["base"]["ece"]
    del sharpen


def test_i4_ece_and_log_loss_are_the_ten_bin_top_label_ones():
    P = np.array([[0.95, 0.05], [0.95, 0.05], [0.55, 0.45], [0.55, 0.45]])
    y = np.array([0, 1, 0, 0])
    # bins: 0.95 (two rows, half right: |0.5 - 0.95|), 0.55 (two rows, all right: |1 - 0.55|)
    assert top_label_ece(P, y) == pytest.approx(0.5 * 0.45 + 0.5 * 0.45)
    assert mean_log_loss(P, y) == pytest.approx(np.mean(-np.log([0.95, 0.05, 0.55, 0.55])))


def test_i4_an_overconfident_task_is_calibrated_and_a_sure_one_keeps_the_models_confidence():
    client, _, _ = make()
    weak = register(client, {"id": "weak", "examples": labelled(120, 0.55, conf_right=0.97, conf_wrong=0.96)})
    assert weak["calibration"]["applied"] is True and weak["calibration"]["gate"]["passed"] is True
    # a base whose confidence is already calibrated (each answer right with the probability it gives): the fit adds
    # only noise, and the gate keeps the model's confidence (seed 0: cross-fitted log loss 0.588 against 0.576)
    cat = {"type": "noul", "instructions": "Is it a cat, really?"}
    rng = np.random.default_rng(0)
    ex = []
    for i in range(120):
        gold, conf = int(rng.integers(0, 2)), float(rng.uniform(0.55, 0.99))
        top = gold if rng.random() < conf else 1 - gold
        ex.append({"request": image_request(top, round(conf, 4), i, cat), "answer": ["yes", "no"][gold]})
    cal = register(client, {"id": "sure", "examples": ex})["calibration"]
    assert cal["applied"] is False and cal["gate"]["passed"] is False and cal["reason"].startswith("no-harm gate")
    assert cal["gate"]["calibrated"]["log_loss"] >= cal["gate"]["base"]["log_loss"]
    assert cal["points"]  # the fit is kept in the record, not applied
    # served as the model's own confidence: the image temperature, no correction
    a = served(client, image_request(0, 0.9, 7, cat)).json()["answers"]["q"]
    assert a["noul"] == pytest.approx(0.9, abs=1e-9)


# ---- I5 the certificate -------------------------------------------------------------------------------------------


def test_i5_an_image_task_is_certified_and_its_answers_carry_the_fields():
    client, so, _ = make()
    out = register(client, {"id": "cert", "examples": labelled(200, 0.97), "certify": {"alpha": 0.1}})
    cert = out["certificate"]
    assert cert["split"]["certify_examples"] == 100 and cert["threshold"] is not None
    assert (
        cert["served_check"]["max_shift"] == 0.0 and cert["served_check"]["task_applied"] == cert["served_check"]["n"]
    )
    assert cert["stack"]["images"] == so.image_task_facts()
    a = served(client, image_request(1, 0.99, 12345)).json()["answers"]["q"]
    assert a["certified"] is True and a["certificate"] == cert["id"]
    low = served(client, image_request(1, 0.45, 12346)).json()["answers"]["q"]
    assert low["certified"] is False
    status = client.get("/v1/tasks/cert").json()["status"]
    assert status["labels_needed"]["status"] == "unavailable" and "image task" in status["labels_needed"]["reason"]


def test_i5_certify_examples_must_be_image_examples_too():
    client, _, _ = make()
    body = {"id": "c", "examples": labelled(120, 0.97), "certify": {"examples": labelled(80, 0.97, 1, kind="text")}}
    r = client.post("/v1/tasks", json=body)
    assert r.status_code == 422 and "text or image" in r.json()["detail"]


def test_i5_a_certified_image_question_is_read_alone_beside_other_questions():
    client, _, eng = make()
    register(client, {"id": "cert", "examples": labelled(200, 0.97), "certify": {"alpha": 0.1}})
    body = image_request(1, 0.99, 777)
    body["questions"]["other"] = {"type": "noul", "instructions": "Is the photo sharp?"}
    out = served(client, body).json()
    assert out["answers"]["q"]["certified"] is True and "certified" not in out["answers"]["other"]
    assert out["usage"]["input_tokens"] > 10


def test_i5_recertify_takes_image_examples_and_refuses_text_ones():
    client, _, _ = make()
    register(client, {"id": "cert", "examples": labelled(200, 0.97), "certify": {"alpha": 0.1}})
    r = client.post("/v1/tasks/cert/certify", json={"examples": labelled(80, 0.97, 3, kind="text")})
    assert r.status_code == 422 and "image task" in r.json()["detail"]
    r = client.post("/v1/tasks/cert/certify", json={"examples": labelled(120, 0.97, 4)})
    assert r.status_code == 200, r.text


# ---- I6 text tasks unchanged --------------------------------------------------------------------------------------


def test_i6_a_text_task_record_and_fingerprint_are_what_they_were():
    client, so, _ = make()
    out = register(client, {"id": "txt", "examples": labelled(60, 0.9, kind="text")})
    assert "route" not in out and "gate" not in out["calibration"]
    assert out["fingerprint"] == '{"model": "fake"}'
    from decisio.serve.systemone import SystemOneRequest, render_text

    q = SystemOneRequest.model_validate(text_request(0, 0.9, 0)).questions["q"]
    assert out["key"] == task_key(q, render_text, so.described(q), so.noul_rendered(q))
    assert so.task_store.image_fingerprint == image_fingerprint('{"model": "fake"}', so.image_task_facts())


def test_i6_a_server_without_images_has_no_image_fingerprint():
    eng = FakeEngine()
    so = SystemOne(eng, "decisio-test", task_store=TaskStore("fp"))
    assert so.task_store.image_fingerprint is None and so.image_task_facts() is None


def test_i6_an_image_task_loads_back_and_applies():
    client, so, _ = make()
    register(client, {"id": "img", "examples": labelled(60, 0.9)})
    full = client.get("/v1/tasks?full=1").json()["tasks"]
    client2, so2, _ = make()
    r = client2.post("/v1/tasks/import", json={"tasks": full})
    assert r.status_code == 200, r.text
    assert served(client2, image_request(1, 0.9, 5)).headers["x-decisio-tasks"] == "img"


def test_i6_another_image_budget_is_another_stack():
    client, so, _ = make()
    register(client, {"id": "img", "examples": labelled(60, 0.9)})
    full = client.get("/v1/tasks?full=1").json()["tasks"]
    eng = FakeImageEngine()
    eng.image_budget = 280
    client2, so2, _ = make(eng)
    r = client2.post("/v1/tasks/import", json={"tasks": full})
    assert r.status_code == 422 and "image setting" in r.json()["detail"]
    assert served(client2, image_request(1, 0.9, 5)).headers.get("x-decisio-tasks", "") == ""


# ---- I7 metrics ---------------------------------------------------------------------------------------------------


def test_i7_teach_counters_carry_the_route_and_the_gate():
    client, so, _ = make()
    weak = labelled(120, 0.55, conf_right=0.97, conf_wrong=0.96)
    so.observe_requests = True
    monitor = M.Monitoring(so.engine, so, None)
    app = FastAPI()
    app.state.observe_requests = True
    add_routes(app, so)
    app.add_middleware(M.ObserveRequests, monitoring=monitor)
    c = TestClient(app)
    assert c.post("/v1/tasks", json={"id": "weak", "examples": weak}).status_code == 200
    assert c.post("/v1/systemone", json=image_request(1, 0.9, 5)).status_code == 200
    text = monitor.exposition().decode()
    assert 'decisio_teach_answers_total{calibration="applied",route="image"} 1.0' in text
    assert 'decisio_teach_registrations_total{calibration="applied",route="image"} 1.0' in text


# ---- I8 both engines that read images -----------------------------------------------------------------------------


def _hf_engine():
    from test_gemma_images import make_engine

    return make_engine(budget=70, max_images=4)


def _mlx_engine(tmp_path_factory):
    pytest.importorskip("mlx_vlm")
    import mlx.core as mx
    from test_mlx_images import make

    return make(tmp_path_factory, mx, budget=70)


def _qwen_dense_engine(key):
    """The CPU stand-in of a dense Qwen base with --images on (QwenImageRequests, as tests/unit/test_qwen_images.py),
    on the small checkpoint of the family, under the served base's own format and family profile: Qwen3.5-9B and
    Qwen3.8-27B read images through the same mixin as Qwen3.5-4B, at their own image temperature scale."""
    from test_qwen_images import FORMAT, MODEL

    from decisio.families import BASES
    from decisio.serve.hf_letters import HFImageLettersEngine

    e = HFImageLettersEngine(MODEL, same_engine=True)
    e.fmt, e.family = FORMAT, BASES[key]
    return e


def _engine(backend, tmp_path_factory):
    if backend == "vllm-path-cpu":
        return _hf_engine()
    if backend == "mlx":
        return _mlx_engine(tmp_path_factory)
    return _qwen_dense_engine(backend.removeprefix("cpu-"))


def test_i8_the_image_task_bases_are_the_families_that_read_images():
    from decisio.families import FAMILIES

    assert set(IMAGE_TASK_BASE_KEYS) == {f.key for f in FAMILIES if f.image_route}
    for key in ("Gemma 4", "Qwen3.5-4B", "Qwen3.5-9B", "Qwen3.8-27B"):
        assert key in IMAGE_TASK_BASES


@pytest.mark.parametrize(
    "backend",
    # the dense Qwen case loads the small Qwen3.5 checkpoint on the CPU (the slow tier); Qwen3.8-27B differs from the
    # 9B here by its image temperature scale alone (test_i8_the_image_task_bases_are_the_families_that_read_images)
    ["vllm-path-cpu", "mlx", pytest.param("cpu-qwen3.5-9b", marks=pytest.mark.slow)],
)
def test_i8_both_engines_register_certify_and_serve_an_image_task(backend, tmp_path_factory):
    eng = _engine(backend, tmp_path_factory)
    so = SystemOne(eng, "decisio-test", task_store=TaskStore('{"model": "tiny"}'))
    app = FastAPI()
    add_routes(app, so)
    client = TestClient(app, headers={"x-decisio-client": "test"})
    rng = np.random.default_rng(0)
    q = {"type": "noul", "instructions": "Is the picture mostly red?"}
    ex = []
    for i in range(24 if backend.startswith("cpu-") else 120):
        red = bool(rng.random() < 0.5)
        a = rng.integers(0, 60, (48, 48, 3), dtype=np.uint8)
        a[..., 0 if red else 2] += 180
        b = io.BytesIO()
        Image.fromarray(a, "RGB").save(b, "PNG")
        body = {
            "state": {"photo": "PIC", "n": i},
            "questions": {"q": q},
            "assets": {
                "PIC": {"type": "image", "format": "png", "data_base64": base64.b64encode(b.getvalue()).decode()}
            },
        }
        ex.append({"request": body, "answer": "yes" if red else "no"})
    r = client.post("/v1/tasks", json={"id": "red", "examples": ex, "certify": {"alpha": 0.5, "min_examples": 1}})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["route"] == IMAGE_ROUTE and "gate" in out["calibration"]
    check = out["certificate"].get("served_check")
    if check is not None:  # made when something is certified: the served answer is the registration's function
        # (the Mac's prefix cache can move the last bit of a float64 probability; nothing changes side)
        assert check["max_shift"] < 1e-9 and check["crossed_threshold"] == 0 and check["top_answer_changed"] == 0
    a = client.post("/v1/systemone", json=ex[0]["request"])
    assert a.status_code == 200 and a.headers["x-decisio-tasks"] == "red"
    assert "certified" in a.json()["answers"]["q"]
