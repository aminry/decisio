# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""A task registered with a declared question list (`"header_questions"`; docs/tasks.md, "Make task requests fast").

H1  every registration read of the task's question lists exactly the task's lines (text and image), and the task
    keeps them
H2  a certified question of such a task is read on the same row whatever else its request asks: its answer is the
    certified read's, bit for bit, alone or beside other questions; two such tasks of one list read one header
H3  without a list a certified question is read alone, its header listing itself only (as before)
H4  a list that leaves out the task's question is refused, naming the example; under the plain layout it is not kept
H5  an example carrying its own list, or a registration that reads none, is refused with the place to give it
H6  an engine whose prefix-cache hits are not exact (vLLM) refuses a task's list with a 422 that names the Mac

uv run pytest -q tests/unit/test_task_header_list.py
"""

import hashlib

import numpy as np
from test_request_layout import cert_server

from decisio.readout.letters import header_instructions
from decisio.serve.tasks import TaskStore  # noqa: F401  (the store the server keeps)

from test_certified_answers import examples, post_task, wire  # isort: skip

ANGRY = "Is the customer angry?"
URGENT = "Is it urgent?"
LIST = ["Which queue?", ANGRY, URGENT]


class HeaderSensitive:
    """Mixed into the cert test engine: its readout moves with the header it is read under (as a real model's does),
    and every read keeps the header each question was asked with."""

    def follows(self, layout):
        super().follows(layout)
        self.headers = []
        return self

    def answer(self, state, questions, adapter=None):
        out, info = super().answer(state, questions, adapter)
        header = tuple(header_instructions(questions)) if self.fmt.layout == "header" else ()
        moved = []
        for q, p in zip(questions, out):
            self.headers.append((q["instructions"], header))
            h = int(hashlib.sha256("|".join(header).encode()).hexdigest()[:8], 16) / 2**32
            p = np.asarray(p, dtype=np.float64) * (1 + 1e-3 * h * np.arange(1, len(p) + 1))
            moved.append(p / p.sum())
        return moved, info


def header_server(layout="header"):
    from test_request_layout import CertFake

    cls = type("HeaderFake", (HeaderSensitive, CertFake), {})
    client, so, _ = cert_server(layout)
    eng = cls().follows(layout)
    so.engine = eng
    return client, so, eng


def task_body(declared=LIST, **extra):
    body = {"id": "q", "examples": examples(400, 0.96), "certify": {}, **extra}
    if declared is not None:
        body["header_questions"] = declared
    return body


def with_questions(text, *others):
    body = wire(text)
    for i, instr in enumerate(others):
        body["questions"][f"o{i}"] = {"type": "noul", "instructions": instr}
    return body


def answer(client, body):
    r = client.post("/v1/systemone", json=body)
    assert r.status_code == 200, r.text
    return r.json()["answers"]


def test_h1_every_registration_read_lists_the_tasks_lines_and_the_task_keeps_them():
    client, so, eng = header_server()
    r = post_task(client, task_body())
    assert r.status_code == 200, r.text
    assert eng.headers and {h for _, h in eng.headers} == {tuple(LIST)}
    assert so.task_store.by_id("q")["header_questions"] == LIST


def test_h2_a_certified_answer_is_the_certified_read_whatever_else_the_request_asks():
    client, so, eng = header_server()
    assert post_task(client, task_body()).status_code == 200
    t = so.task_store.by_id("q")
    q = so_question(client, so)
    certified = so.served_rows(t, [({"message": "1:0.9:x"}, q)])[0]
    seen = []
    for others in ((), (ANGRY,), (ANGRY, URGENT), ("Is it spam?", "Is it late?", ANGRY, URGENT, "Is it a refund?")):
        eng.headers.clear()
        got = answer(client, with_questions("1:0.9:x", *others))["q1"]
        assert got["certified"] is True
        seen.append(got["probabilities"])
        assert [h for i, h in eng.headers if i == "Which queue?"] == [tuple(LIST)]  # read once, on the task's row
    assert all(s == seen[0] for s in seen)
    assert np.allclose(list(seen[0].values()), certified, rtol=0, atol=1e-12)


def test_h2_two_tasks_of_one_list_read_one_header():
    client, so, eng = header_server()
    assert post_task(client, task_body()).status_code == 200
    yes_no = {"a": {"type": "noul", "instructions": ANGRY}}
    angry = [
        {"request": {**wire(f"{i % 2}:0.97:{i}"), "questions": yes_no}, "answer": "yes" if i % 2 == 0 else "no"}
        for i in range(400)
    ]
    r = post_task(client, {"id": "a", "examples": angry, "certify": {}, "header_questions": LIST})
    assert r.status_code == 200, r.text
    eng.headers.clear()
    answer(client, with_questions("0:0.97:x", ANGRY))
    assert {h for i, h in eng.headers if i in ("Which queue?", ANGRY)} == {tuple(LIST)}


def test_h3_without_a_list_a_certified_question_lists_itself_only():
    client, so, eng = header_server()
    assert post_task(client, task_body(declared=None)).status_code == 200
    eng.headers.clear()
    answer(client, with_questions("1:0.9:x", ANGRY))
    assert [h for i, h in eng.headers if i == "Which queue?"] == [("Which queue?",)]
    assert "header_questions" not in so.task_store.by_id("q")


def test_h4_a_list_without_the_tasks_question_is_refused_naming_the_example():
    client, so, _ = header_server()
    r = post_task(client, task_body(declared=[ANGRY, URGENT]))
    assert r.status_code == 422
    assert "examples[0]" in r.json()["detail"] and "Which queue?" in r.json()["detail"]


def test_h4_under_the_plain_layout_the_list_is_not_kept():
    client, so, eng = header_server("plain")
    assert post_task(client, task_body()).status_code == 200
    assert "header_questions" not in so.task_store.by_id("q")
    assert {h for _, h in eng.headers} == {()}


def test_h5_an_examples_own_list_and_a_registration_that_reads_none_are_refused():
    client, so, _ = header_server()
    body = task_body(declared=None)
    body["examples"][0]["request"]["header_questions"] = LIST
    r = post_task(client, body)
    assert r.status_code == 422 and 'beside "examples" on /v1/tasks' in r.json()["detail"]
    r = client.post("/v1/abstention/tasks", json={"id": "x", "examples": [], "header_questions": LIST})
    assert r.status_code == 422 and "not read for an abstention task" in r.json()["detail"]


def test_h6_a_vllm_engine_refuses_a_task_list_and_names_the_mac():
    """On vLLM a prefix-cache hit can move a read's last digits, so a certified question served on a shared prefix would
    not be served as certified: the list is refused, naming the Mac; the same task without it registers."""
    client, so, _ = header_server()
    so.engine.cache_hit_exact = False
    r = post_task(client, task_body())
    assert r.status_code == 422 and "on the Mac (--backend mlx) only" in r.json()["detail"]
    assert post_task(client, task_body(declared=None)).status_code == 200


def so_question(client, so):
    """The wire question of `wire`, as the server reads it."""
    from decisio.serve.systemone import SystemOneRequest

    return SystemOneRequest.model_validate(wire("0:0.5:x")).questions["q1"]


def test_h1_an_image_task_reads_its_examples_and_its_rows_under_its_list():
    from test_image_tasks import labelled
    from test_request_layout import server
    from test_state_first import ImageFollows, _image_examples

    class Listing(ImageFollows):
        def answer(self, state, questions, adapter=None, images=None, tag=None):
            self.headers.append(tuple(header_instructions(questions)))
            return super().answer(state, questions, adapter, images, tag)

    eng = Listing().follows("header")
    eng.headers = []
    client, so = server(eng, "header")
    lines = ["Is the photo sharp?", "Which animal?"]
    r = client.post("/v1/tasks", json={"id": "img", "examples": labelled(80, 0.9), "header_questions": lines})
    assert r.status_code == 200, r.text
    assert set(eng.headers) == {tuple(lines)}
    task = so.task_store.by_id("img")
    assert task["header_questions"] == lines
    eng.headers.clear()
    inp, q, _ = _image_examples(so)[0]
    so.image_rows(task, [(inp, q)])
    assert eng.headers == [tuple(lines)]
