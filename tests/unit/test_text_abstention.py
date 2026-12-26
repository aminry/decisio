# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""Text abstention tasks are fitted on what the server serves (docs/tasks.md, "Abstention").

On a server set up as the tuned repositories are (yes/no questions asked in letters, a temperature per question type),
each labelled example of a text abstention task is scored as the served request reads its question:

  TA1  an appended option kept plain: the plain behaviour the threshold was compared with is the served answer of the
       request (a yes/no question in letters, reversed to (yes, no), at the yes/no temperature)
  TA2  an appended option applied: the served `unknown_probability` is the registration's read with the option, at
       the question's temperature, and `abstained` is `decide` on it
  TA3  the same for a choice question with an appended option, at the choice temperature
  TA4  a declared option: the served probabilities are the registration's, and the choice is `decide` on them

  uv run pytest -q tests/unit/test_text_abstention.py
"""

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_certified_answers import FakeEngine
from test_image_abstention import YN, examples

from decisio.serve import abstention as A
from decisio.serve.systemone import SystemOne, add_routes
from decisio.serve.tasks import TaskStore

TEMPS = {"noul": 1.7, "choice": 0.8}


def make():
    so = SystemOne(
        FakeEngine(),
        "decisio-test",
        task_store=TaskStore('{"model": "fake"}'),
        noul_rendering="letters",
        temperatures=TEMPS,
    )
    app = FastAPI()
    add_routes(app, so)
    return TestClient(app), so


def scored(so):
    got, inner = [], so.score_example

    def spy(*a, **k):
        out = inner(*a, **k)
        got.append(out)
        return out

    so.score_example = spy
    return got


def register(client, body):
    r = client.post("/v1/abstention/tasks", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def served(client, request):
    r = client.post("/v1/systemone", json=request)
    assert r.status_code == 200, r.text
    return r.json()["answers"]["q"]


def choice_examples(q, n=30, seed=0, declared=None):
    """n text examples of choice question q, one in three unanswerable: an unanswerable one is read unsure (with a
    declared option, half of them with it on top), an answerable one sure of its gold."""
    keys = [k for k in q["criteria"] if k != declared]
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        unans = i % 3 == 0
        top = int(rng.integers(0, len(keys)))
        if unans and declared is not None and rng.random() < 0.5:
            top = list(q["criteria"]).index(declared)
        conf = round(float(rng.uniform(0.4, 0.6) if unans else rng.uniform(0.8, 0.97)), 4)
        request = {"state": {"message": f"{top}:{conf}:{seed * 1000 + i}"}, "questions": {"q": q}}
        if declared is None:
            request["images"] = []  # imajev's extension
        out.append({"request": request, "answer": None if unans else keys[top]})
    return out


def appended(tid, q, k, answerable_only=False):
    ex = examples(q=q, ext=True, k=k, kind="text")
    if answerable_only:
        ex = [e for e in ex if e["answer"] is not None]
    return {"id": tid, "option": {"append": "can't tell"}, "match": "imajev_extension", "examples": ex}


def test_ta1_an_appended_yes_no_task_kept_plain_is_compared_with_the_served_answer():
    client, so = make()
    got = scored(so)
    body = appended("yn", YN, 2, answerable_only=True)  # nothing to abstain on: kept plain
    t = register(client, body)
    assert not t["config"]["applied"]
    for ex, (_, _, _, _, p0, keys0) in zip(body["examples"], got):
        a = served(client, ex["request"])
        assert abs(a["noul"] - p0[keys0.index("yes")]) < 1e-12
        assert a["unknown_probability"] == 0.0 and not a["abstained"]


def test_ta2_an_appended_yes_no_task_applied_serves_the_registrations_read():
    client, so = make()
    got = scored(so)
    body = appended("yn", YN, 2)
    t = register(client, body)
    assert t["config"]["applied"]
    for ex, (_, p, idx, keys, _, _) in zip(body["examples"], got):
        a = served(client, ex["request"])
        assert abs(a["unknown_probability"] - p[idx]) < 1e-12
        assert a["abstained"] == A.decide(p, idx, t["config"], keys=keys)[0]


def test_ta3_an_appended_choice_task_is_read_at_the_choice_temperature():
    client, so = make()
    got = scored(so)
    q = {
        "type": "choice",
        "instructions": "Which animal?",
        "criteria": {"cat": "a cat", "dog": "a dog", "bird": "a bird"},
    }
    body = {
        "id": "ch",
        "option": {"append": "can't tell"},
        "match": "imajev_extension",
        "examples": choice_examples(q),
    }
    t = register(client, body)
    for ex, (_, p, idx, keys, p0, keys0) in zip(body["examples"], got):
        a = served(client, ex["request"])
        if t["config"]["applied"]:
            assert abs(a["unknown_probability"] - p[idx]) < 1e-12
            assert a["abstained"] == A.decide(p, idx, t["config"], keys=keys)[0]
        else:
            np.testing.assert_allclose([a["probabilities"][k] for k in keys0], p0, rtol=0, atol=1e-12)


def test_ta4_a_declared_task_serves_the_registrations_probabilities():
    client, so = make()
    got = scored(so)
    q = {
        "type": "choice",
        "instructions": "Which animal?",
        "criteria": {"cat": "a cat", "dog": "a dog", "bird": "a bird", "unknown": "cannot tell"},
    }
    body = {
        "id": "dec",
        "option": {"key": "unknown"},
        "match": "option_set",
        "examples": choice_examples(q, declared="unknown"),
    }
    t = register(client, body)
    for ex, (_, p, idx, keys, _, _) in zip(body["examples"], got):
        a = served(client, ex["request"])
        np.testing.assert_allclose([a["probabilities"][k] for k in keys], p, rtol=0, atol=1e-12)
        abstain, best = A.decide(p, idx, t["config"], keys=keys)
        assert a["choice"] == (keys[idx] if abstain else keys[best])
