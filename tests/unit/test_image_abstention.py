# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""Abstention thresholds on requests with images, on a base that reads them itself (`--images on`; docs/tasks.md,
"Abstention on image requests").

  IA1  registration: examples with images register an image abstention task, with a declared option or an appended
       one (imajev's extension); its record carries "route": "image", a text task's record no route; a mix of text
       and image examples is refused; a "layout" is taken (tests/unit/test_state_first.py, S5)
  IA2  routing: an image abstention task decides requests with images of its question and no text request; a text
       task decides text requests and no request with images (before, it decided both); both side by side
  IA3  fitted on what it decides: each image example is scored as the served request with images reads its question
       (the image temperature, or the image task's calibration where one asks the question), so the served answer's
       probabilities are the registration's and its choice is `decide` on them
  IA4  a server without its own image engine is unchanged: an image example still needs --image-model there, and
       text examples with imajev's extension (`"images": []`) register a text task on an --images on server; on an
       --image-model server an image example is read by the image route, which has no layout, so a "layout" is refused
  IA5  metrics: decisio_abstention_answers_total and decisio_abstention_registrations_total carry the route
  IA7  the acceptance rule: every abstention task, text or image, also needs a one-sided exact sign test on its
       leave-one-out wins and losses against plain at SIGN_ALPHA; a margin of one or two examples is kept plain
  IA6  both engines that read images (the CPU stand-in of the vLLM path and the tiny MLX model): an image abstention
       task registers and serves, its served probabilities the registration's

  uv run pytest -q tests/unit/test_image_abstention.py
"""

import base64
import io

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from test_certified_answers import FakeEngine
from test_image_tasks import FakeImageEngine, _engine, asset, labelled, make, register

from decisio.serve import abstention as A
from decisio.serve import metrics as M
from decisio.serve.systemone import SystemOne, add_routes
from decisio.serve.tasks import TaskStore

CRIT = {"cat": "a cat", "dog": "a dog", "bird": "a bird", "unknown": "cannot tell"}
YN = {"type": "noul", "instructions": "Is the animal shown a cat?"}


def question(crit=CRIT):
    return {"type": "choice", "instructions": "Which animal?", "criteria": crit}


def image_request(top, conf, seed, q=None, ext=False):
    """A request with one picture; `ext`: in imajev's form (`images`, data URLs), else as an asset."""
    body = {"state": {"photo": "PHOTO", "note": f"listing {seed}"}, "questions": {"q": q or question()}}
    a = asset(top, conf, seed)
    if ext:
        body["state"] = {"photo": "[image 1]", "note": f"listing {seed}"}
        body["images"] = [f"data:image/png;base64,{a['data_base64']}"]
    else:
        body["assets"] = {"PHOTO": a}
    return body


def text_request(top, conf, seed, q=None, ext=False):
    body = {"state": {"message": f"{top}:{conf}:{seed}"}, "questions": {"q": q or question()}}
    if ext:
        body["images"] = []
    return body


def examples(n=30, seed=0, kind="image", q=None, ext=False, k=3):
    """n labelled examples, one in three unanswerable: an unanswerable example is read unsure (half of them with the
    abstain option on top), an answerable one sure of its gold."""
    rng = np.random.default_rng(seed)
    mk = image_request if kind == "image" else text_request
    keys = ["cat", "dog", "bird"][:k]
    out = []
    for i in range(n):
        unans = i % 3 == 0
        top = (k if q is None and rng.random() < 0.5 else int(rng.integers(0, k))) if unans else int(rng.integers(0, k))
        conf = round(float(rng.uniform(0.4, 0.6) if unans else rng.uniform(0.8, 0.97)), 4)
        gold = None if unans else (keys[top] if q is None else ("yes" if top == 0 else "no"))
        out.append({"request": mk(top, conf, seed * 1000 + i, q, ext), "answer": gold})
    return out


def declared(tid="abs", **kw):
    return {"id": tid, "option": {"key": "unknown"}, "match": "option_set", "examples": examples(**kw)}


def appended(tid="abs-yn", **kw):
    return {
        "id": tid,
        "option": {"append": "can't tell"},
        "match": "imajev_extension",
        "examples": examples(q=YN, ext=True, k=2, **kw),
    }


def post(client, path, body, code=200):
    r = client.post(path, json=body)
    assert r.status_code == code, r.text
    return r.json()


def served(client, body):
    r = client.post("/v1/systemone", json=body)
    assert r.status_code == 200, r.text
    return r


# ---- IA1 registration ---------------------------------------------------------------------------------------------


def test_ia1_image_examples_register_an_image_abstention_task():
    client, so, _ = make()
    t = post(client, "/v1/abstention/tasks", declared())
    assert t["route"] == "image" and t["config"]["applied"] and t["config"]["n"] == 30
    y = post(client, "/v1/abstention/tasks", appended())
    assert y["route"] == "image" and y["config"]["n"] == 30
    txt = post(client, "/v1/abstention/tasks", declared("txt", kind="text"))
    assert "route" not in txt  # a text task's record is what it was
    listed = {t["id"]: t for t in client.get("/v1/abstention/tasks").json()["tasks"]}
    assert listed["abs"]["route"] == "image" and "route" not in listed["txt"]


def test_ia1_a_mix_of_text_and_image_examples_is_refused_and_a_layout_is_taken():
    client, _, _ = make()
    body = declared()
    body["examples"] = body["examples"][:15] + examples(15, kind="text")
    r = client.post("/v1/abstention/tasks", json=body)
    assert r.status_code == 422 and "text or image" in r.text
    r = client.post("/v1/abstention/tasks", json={**declared(), "layout": "plain"})  # the state-first opt-in
    assert r.status_code == 200, r.text


# ---- IA7 the acceptance rule ----------------------------------------------------------------------------------------


def _margin(n_unanswerable, n=20):
    """n examples with an appended option: the unanswerable ones read sure of the option, the others sure of their
    gold; plain (without the option) gets every answerable one right and no unanswerable one."""
    u = [i < n_unanswerable for i in range(n)]
    p_abs = [0.9 if x else 0.1 for x in u]
    ok = [not x for x in u]
    return p_abs, u, ok, list(ok), [False] * n


def test_ia7_a_margin_of_one_or_two_examples_is_kept_plain():
    loose = A.fit(*_margin(2), sign_alpha=None)
    tight = A.fit(*_margin(2))
    assert loose["applied"] and not tight["applied"]
    assert tight["loo_wins"] == 2 and tight["loo_losses"] == 0 and tight["sign_p"] == 0.25
    assert tight["acceptance"] == "sign test at 0.01" and "sign test P 0.25" in tight["reason"]
    strong = A.fit(*_margin(10))
    assert strong["applied"] and strong["sign_p"] == 2**-10 and strong["threshold"] == loose["threshold"]
    assert "acceptance" not in loose and "sign_p" not in loose  # the rule without the test, as before


def test_ia7_text_and_image_tasks_take_the_same_rule():
    client, _, _ = make()
    txt = post(client, "/v1/abstention/tasks", declared("txt", kind="text"))["config"]
    img = post(client, "/v1/abstention/tasks", declared())["config"]
    for c in (txt, img):
        assert c["acceptance"] == "sign test at 0.01" and c["sign_p"] <= 0.01 and c["applied"]


# ---- IA2 routing --------------------------------------------------------------------------------------------------


def _always_abstain(so, tid):
    so.tasks[tid]["config"] = {**so.tasks[tid]["config"], "applied": True, "threshold": 0.0}


def test_ia2_a_text_task_does_not_decide_a_request_with_images():
    client, so, _ = make()
    post(client, "/v1/abstention/tasks", declared("txt", kind="text"))
    _always_abstain(so, "txt")
    assert served(client, text_request(0, 0.9, 5)).json()["answers"]["q"]["choice"] == "unknown"
    plain = served(client, image_request(0, 0.9, 5)).json()["answers"]["q"]
    assert plain["choice"] == "cat"  # the argmax: no threshold applies to a request with images


def test_ia2_an_image_task_decides_requests_with_images_only_and_both_live_side_by_side():
    client, so, _ = make()
    post(client, "/v1/abstention/tasks", declared("img"))
    _always_abstain(so, "img")
    assert served(client, image_request(0, 0.9, 5)).json()["answers"]["q"]["choice"] == "unknown"
    assert served(client, text_request(0, 0.9, 5)).json()["answers"]["q"]["choice"] == "cat"
    post(client, "/v1/abstention/tasks", declared("txt", kind="text"))
    so.tasks["txt"]["config"] = {**so.tasks["txt"]["config"], "applied": True, "threshold": 1.0}  # never abstains
    assert served(client, image_request(0, 0.9, 5)).json()["answers"]["q"]["choice"] == "unknown"
    assert served(client, text_request(3, 0.9, 5)).json()["answers"]["q"]["choice"] != "unknown"


def test_ia2_an_appended_image_task_answers_through_imajevs_fields():
    client, so, _ = make()
    post(client, "/v1/abstention/tasks", appended())
    _always_abstain(so, "abs-yn")
    a = served(client, image_request(0, 0.9, 5, q=YN, ext=True)).json()["answers"]["q"]
    assert a["abstained"] is True and 0 < a["unknown_probability"] < 1
    t = served(client, text_request(0, 0.9, 5, q=YN, ext=True)).json()["answers"]["q"]
    assert t["abstained"] is False and t["unknown_probability"] == 0.0  # the text request: no task, as before


# ---- IA3 fitted on what it decides --------------------------------------------------------------------------------


def _scored(so):
    """Record every image example's registration scoring (score_image_example's p) by its picture's first pixel."""
    got = []
    inner = so.score_image_example

    def spy(inp, q, option):
        out = inner(inp, q, option)
        got.append(out)
        return out

    so.score_image_example = spy
    return got


@pytest.mark.parametrize("skew", [0.0, 0.3])
def test_ia3_the_served_answer_is_the_registrations_function(skew):
    """With skew, an image task calibrates the question first: the threshold is fitted, and served, after it."""
    client, so, eng = make(FakeImageEngine(skew=skew))
    if skew:
        register(client, {"id": "cal", "examples": labelled(80, 0.9, question=question())})
    got = _scored(so)
    body = declared()
    t = post(client, "/v1/abstention/tasks", body)
    for ex, (q, p, idx, keys, _, _) in zip(body["examples"], got):
        a = served(client, ex["request"]).json()["answers"]["q"]
        np.testing.assert_allclose([a["probabilities"][k] for k in keys], p, rtol=0, atol=1e-12)
        abstain, best = A.decide(p, idx, t["config"], keys=keys)
        assert a["choice"] == (keys[idx] if abstain else keys[best])
    if skew:
        assert served(client, body["examples"][1]["request"]).headers["x-decisio-tasks"] == "cal"


def test_ia3_an_appended_task_is_fitted_on_both_reads_at_the_image_temperature():
    client, so, _ = make()
    got = _scored(so)
    body = appended()
    t = post(client, "/v1/abstention/tasks", body)
    for ex, (q, p, idx, keys, p0, keys0) in zip(body["examples"], got):
        assert len(p) == 3 and len(p0) == 2 and keys[:2] == keys0
        a = served(client, ex["request"]).json()["answers"]["q"]
        assert abs(a["unknown_probability"] - p[idx]) < 1e-12
        assert a["abstained"] == A.decide(p, idx, t["config"], keys=keys)[0]


def test_ia3_an_appended_task_kept_plain_is_fitted_against_the_question_as_served_without_it():
    """The plain behaviour an appended threshold must beat is the question served without the option: a yes/no image
    question is then read in letters and reversed, as on a Gemma 4 base (the stand-in reads the two forms
    differently)."""
    client, so, _ = make()
    so.noul_rendering = "letters"
    got = _scored(so)
    body = appended()
    body["examples"] = [e for e in body["examples"] if e["answer"] is not None]  # nothing to abstain on: kept plain
    t = post(client, "/v1/abstention/tasks", body)
    assert not t["config"]["applied"]
    for ex, (_, _, _, _, p0, keys0) in zip(body["examples"], got):
        a = served(client, ex["request"]).json()["answers"]["q"]
        assert abs(a["noul"] - p0[keys0.index("yes")]) < 1e-12
        assert a["unknown_probability"] == 0.0 and not a["abstained"]


# ---- IA4 servers that do not read images themselves, and text examples ----------------------------------------------


def test_ia4_a_server_without_its_own_image_engine_still_needs_the_image_model():
    so = SystemOne(FakeEngine(), "decisio-test", task_store=TaskStore('{"model": "fake"}'))
    app = FastAPI()
    add_routes(app, so)
    r = TestClient(app).post("/v1/abstention/tasks", json=declared(ext=True))
    assert r.status_code == 422 and "--image-model" in r.text


def test_ia4_the_image_model_route_refuses_a_layout_on_image_examples():
    from test_assets import Fake

    so = SystemOne(FakeEngine(), "decisio-test", image_engine=Fake(), task_store=TaskStore('{"model": "fake"}'))
    app = FastAPI()
    add_routes(app, so)
    client = TestClient(app)
    r = client.post("/v1/abstention/tasks", json={**declared(), "layout": "plain"})
    assert r.status_code == 422 and "which has no layout" in r.text
    assert client.post("/v1/abstention/tasks", json=declared()).status_code == 200  # without one, it registers


def test_ia4_text_examples_with_imajevs_extension_register_a_text_task_on_an_images_on_server():
    client, so, _ = make()
    body = {
        "id": "txt-yn",
        "option": {"append": "can't tell"},
        "match": "imajev_extension",
        "examples": examples(q=YN, ext=True, k=2, kind="text"),
    }
    t = post(client, "/v1/abstention/tasks", body)
    assert "route" not in t and t["config"]["n"] == 30


# ---- IA5 metrics ----------------------------------------------------------------------------------------------------


def test_ia5_the_abstention_counters_carry_the_route():
    _, so, _ = make()
    so.observe_requests = True
    monitor = M.Monitoring(so.engine, so, None)
    app = FastAPI()
    app.state.observe_requests = True
    add_routes(app, so)
    app.add_middleware(M.ObserveRequests, monitoring=monitor)
    client = TestClient(app)
    post(client, "/v1/abstention/tasks", declared("img"))
    post(client, "/v1/abstention/tasks", declared("txt", kind="text"))
    _always_abstain(so, "img")
    served(client, image_request(0, 0.9, 5))
    served(client, text_request(0, 0.9, 5))
    text = monitor.exposition().decode()
    assert 'decisio_abstention_registrations_total{applied="true",route="image"} 1.0' in text
    assert 'decisio_abstention_registrations_total{applied="true",route="text"} 1.0' in text
    assert 'decisio_abstention_answers_total{abstained="true",route="image"} 1.0' in text
    assert 'decisio_abstention_answers_total{abstained="false",route="text"} 1.0' in text


# ---- IA6 both engines -----------------------------------------------------------------------------------------------


def _picture(red: bool, rng) -> str:
    a = rng.integers(0, 60, (48, 48, 3), dtype=np.uint8)
    a[..., 0 if red else 2] += 180
    b = io.BytesIO()
    Image.fromarray(a, "RGB").save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()


@pytest.mark.parametrize("backend", ["vllm-path-cpu", "mlx"])
def test_ia6_both_engines_register_and_serve_an_image_abstention_task(backend, tmp_path_factory):
    eng = _engine(backend, tmp_path_factory)
    so = SystemOne(eng, "decisio-test", task_store=TaskStore('{"model": "tiny"}'))
    app = FastAPI()
    add_routes(app, so)
    client = TestClient(app, headers={"x-decisio-client": "test"})
    got = _scored(so)
    rng = np.random.default_rng(0)
    q = {
        "type": "choice",
        "instructions": "Which colour fills the picture?",
        "criteria": {"red": "red", "blue": "blue", "unsure": "cannot tell"},
    }
    ex = []
    for i in range(12):
        kind = i % 3  # red, blue, or a grey picture (unanswerable)
        data = base64.b64encode(_grey(rng)).decode() if kind == 2 else _picture(kind == 0, rng)
        body = {
            "state": {"photo": "PIC", "n": i},
            "questions": {"q": q},
            "assets": {"PIC": {"type": "image", "format": "png", "data_base64": data}},
        }
        ex.append({"request": body, "answer": None if kind == 2 else ("red" if kind == 0 else "blue")})
    t = post(
        client,
        "/v1/abstention/tasks",
        {"id": "colour", "option": {"key": "unsure"}, "match": "option_set", "examples": ex},
    )
    assert t["route"] == "image" and t["config"]["n"] == 12
    for e, (_, p, idx, keys, _, _) in zip(ex[:3], got):
        a = served(client, e["request"]).json()["answers"]["q"]
        # the Mac's prefix cache can move the last bits of a probability; the choice is the threshold's on them
        np.testing.assert_allclose([a["probabilities"][k] for k in keys], p, rtol=0, atol=1e-6)


def _grey(rng) -> bytes:
    a = np.full((48, 48, 3), 128, dtype=np.uint8) + rng.integers(0, 8, (48, 48, 3), dtype=np.uint8)
    b = io.BytesIO()
    Image.fromarray(a, "RGB").save(b, "PNG")
    return b.getvalue()
