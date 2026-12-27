# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""Tasks fitted state first (`decisio.serve.layout.STATE_FIRST`; docs/tasks.md, "Which layout a task reads").

S1  a text task fitted state first answers its question state first in a header request; the request's untasked
    questions keep the header, and the response is one: answers in the request's order, the tasks, the stages summed
    and `x-decisio-layouts`
S2  a request whose questions all have such a task is read once, state first, with no split
S3  an image task registered with "layout": "plain" on a header server is fitted state first and serves its question
    state first beside an untasked question read under the header; registered without a layout, it is fitted and
    served under the server's
S4  an image task fitted under the header (0.70.0) is served as fitted, by lookup and by `"task"`
S5  an image abstention task on a header server takes `"layout"` as an image task does: registered without one, its
    examples are read under the server's header and its record carries `"layout": "header"`; with `"layout": "plain"`
    they are read state first and its record carries no layout
S6  `merge_group_outputs`: sums, means weighted by questions, the tasks once each, the first group's request id

uv run pytest -q tests/unit/test_state_first.py
"""

from test_image_tasks import FakeImageEngine, image_request, labelled
from test_request_layout import FP, cert_server, server
from test_request_layout import FollowsLayout as _FollowsLayout

from decisio.serve import layout as lay
from decisio.serve.systemone import merge_group_outputs
from decisio.serve.tasks import TaskStore

from test_certified_answers import examples, post_task, wire  # isort: skip


def two_questions(text="0:0.99:x"):
    body = wire(text)
    body["questions"]["other"] = {"type": "noul", "instructions": "Is the customer angry?"}
    return body


# ---- S1, S2 ---------------------------------------------------------------------------------------------------------


def test_s1_a_state_first_task_answers_its_question_state_first_and_the_others_keep_the_header():
    client, so, eng = cert_server("header")
    r = post_task(client, {"id": "p", "layout": "plain", "examples": examples(400, 0.96), "certify": {}})
    assert r.status_code == 200, r.text
    eng.reads.clear()
    r = client.post("/v1/systemone", json=two_questions())
    assert r.status_code == 200, r.text
    out = r.json()
    assert list(out["answers"]) == ["q1", "other"]
    assert out["answers"]["q1"]["certified"] is True and "certified" not in out["answers"]["other"]
    assert r.headers["x-decisio-tasks"] == "p"
    assert r.headers["x-decisio-layouts"] == "header=1; plain=1"
    assert sorted(eng.reads) == ["header", "plain"]  # one read under each layout
    stages = dict(kv.split("=") for kv in r.headers["x-decisio-stages"].split(";"))
    assert "task" in stages  # the certified read, state first, beside the header group's own stages


def test_s2_a_request_whose_questions_all_have_state_first_tasks_is_read_once_state_first():
    client, so, eng = cert_server("header")
    assert post_task(client, {"id": "p", "layout": "plain", "examples": examples(400, 0.96)}).status_code == 200
    eng.reads.clear()
    r = client.post("/v1/systemone", json=wire("0:0.99:x"))
    assert r.status_code == 200, r.text
    assert r.headers["x-decisio-tasks"] == "p" and "x-decisio-layouts" not in r.headers
    assert eng.reads == ["plain"]


def test_s1_an_untasked_request_on_a_header_server_is_read_as_before():
    client, so, eng = cert_server("header")
    assert post_task(client, {"id": "p", "layout": "plain", "examples": examples(400, 0.96)}).status_code == 200
    eng.reads.clear()
    body = two_questions()
    del body["questions"]["q1"]
    r = client.post("/v1/systemone", json=body)
    assert r.status_code == 200 and eng.reads == ["header"] and "x-decisio-layouts" not in r.headers


# ---- S3, S4 ---------------------------------------------------------------------------------------------------------


class ImageFollows(_FollowsLayout, FakeImageEngine):
    """The fake image engine, its prompt format following the layout in effect; every read keeps
    (layout, whether it read images, its question count)."""

    def answer(self, state, questions, adapter=None, images=None, tag=None):
        self.reads.append((self.fmt.layout, bool(images), len(questions)))
        return FakeImageEngine.answer(self, state, questions, adapter, images, tag)


def image_server(layout="header"):
    eng = ImageFollows().follows(layout)
    client, so = server(eng, layout)
    return client, so, eng


def test_s3_an_image_task_registered_state_first_serves_beside_a_header_question():
    client, so, eng = image_server("header")
    r = client.post("/v1/tasks", json={"id": "img", "examples": labelled(80, 0.9), "layout": "plain"})
    assert r.status_code == 200, r.text
    assert {x[0] for x in eng.reads} == {"plain"}  # every registration read state first
    assert so.task_store.layout_of(r.json()) == "plain"
    eng.reads.clear()
    body = image_request(1, 0.9, 5)
    body["questions"]["sharp"] = {"type": "noul", "instructions": "Is the photo sharp?"}
    r = client.post("/v1/systemone", json=body)
    assert r.status_code == 200, r.text
    assert r.headers["x-decisio-tasks"] == "img" and list(r.json()["answers"]) == ["q", "sharp"]
    assert sorted(eng.reads) == [("header", True, 1), ("plain", True, 1)]


def test_s3_an_image_task_registered_without_a_layout_is_fitted_and_served_under_the_servers():
    client, so, eng = image_server("header")
    r = client.post("/v1/tasks", json={"id": "img", "examples": labelled(80, 0.9)})
    assert r.status_code == 200, r.text
    assert {x[0] for x in eng.reads} == {"header"}
    assert so.task_store.layout_of(r.json()) == "header"
    eng.reads.clear()
    body = image_request(1, 0.9, 5)
    body["questions"]["sharp"] = {"type": "noul", "instructions": "Is the photo sharp?"}
    r = client.post("/v1/systemone", json=body)
    assert r.status_code == 200, r.text
    assert r.headers["x-decisio-tasks"] == "img" and "x-decisio-layouts" not in r.headers
    assert {x[0] for x in eng.reads} == {"header"}  # read whole, under the header, as before


def test_s4_an_image_task_fitted_under_the_header_before_is_served_as_fitted():
    client, so, eng = image_server("header")
    with lay.using("header"):  # what 0.70.0 registered: the image task under the server's header
        task, _ = so.register_image_task("old", _image_examples(so), None, None)
    assert so.task_store.layout_of(task) == "header"
    for body in (image_request(1, 0.9, 5), {**image_request(1, 0.9, 5), "task": "old"}):
        r = client.post("/v1/systemone", json=body)
        assert r.status_code == 200 and r.headers["x-decisio-tasks"] == "old", r.text


def test_s5_an_image_abstention_task_takes_a_layout_and_without_one_is_fitted_under_the_servers():
    from test_image_abstention import declared

    for body, want in ((declared(), {"header"}), ({**declared(), "layout": "plain"}, {"plain"})):
        client, _, eng = image_server("header")
        r = client.post("/v1/abstention/tasks", json=body)
        assert r.status_code == 200, r.text
        assert r.json()["route"] == "image"
        assert {x[0] for x in eng.reads if x[1]} == want  # every image example read under that layout
        assert r.json().get("layout", "plain") == want.pop()


def _image_examples(so):
    """The labelled image examples of `labelled(80, 0.9)` as `register_image_task` takes them."""
    import base64
    import io

    from PIL import Image

    from decisio.serve.systemone import SystemOneRequest
    from decisio.serve.tasks import ImageInput

    out = []
    for e in labelled(80, 0.9):
        req = e["request"]
        img = Image.open(io.BytesIO(base64.b64decode(req["assets"]["PHOTO"]["data_base64"])))
        tag = "t0"
        state = {**req["state"], "photo": f"[image 1 {tag}]"}
        q = SystemOneRequest(state=state, questions=req["questions"]).questions["q"]
        out.append((ImageInput(state, [img], tag), q, e["answer"]))
    return out


# ---- S6 -------------------------------------------------------------------------------------------------------------


def test_s6_merge_sums_weights_means_and_keeps_the_first_request_id():
    a = {
        "model": "m",
        "answers": {"q2": {"x": 2}},
        "usage": {"input_tokens": 100, "output_tokens": 2},
        "_timing": {
            "route": "text",
            "layout": "header",
            "tasks": [],
            "prompt_tokens_mean": 100.0,
            "stages": {"engine": 10.0},
            "request_id": "r-a",
        },
    }
    b = {
        "model": "m",
        "answers": {"q1": {"x": 1}},
        "usage": {"input_tokens": 50, "output_tokens": 1},
        "_timing": {
            "route": "text",
            "layout": "plain",
            "tasks": ["p"],
            "prompt_tokens_mean": 40.0,
            "stages": {"engine": 1.0, "task": 5.0},
            "request_id": "r-b",
        },
    }
    out = merge_group_outputs([(a, 2), (b, 1)], ["q1", "q2"])
    assert list(out["answers"]) == ["q1", "q2"]
    assert out["usage"] == {"input_tokens": 150, "output_tokens": 3}
    t = out["_timing"]
    assert t["tasks"] == ["p"] and t["route"] == "text" and t["request_id"] == "r-a"
    assert t["prompt_tokens_mean"] == (100.0 * 2 + 40.0) / 3
    assert t["stages"] == {"engine": 11.0, "task": 5.0}


def test_s6_the_store_lookup_under_state_first_finds_an_image_task_of_a_header_server():
    store = TaskStore(FP["header"], layouts=FP)
    assert store.fingerprint == FP["header"]
    with lay.using(lay.STATE_FIRST):
        assert store.fingerprint == FP["plain"]


# ---- S7 -------------------------------------------------------------------------------------------------------------


def test_s7_the_header_part_lists_the_same_header_so_an_untasked_answer_is_unchanged(monkeypatch=None):
    from test_request_layout import RowEngine

    eng = RowEngine("header")
    client, so = server(eng, "header")
    body = two_questions("1:0.9:y")

    def ask_rows():
        eng.scored.clear()
        r = client.post("/v1/systemone", json=body)
        assert r.status_code == 200, r.text
        return r, [list(ids) for ids in eng.scored]

    before, rows_before = ask_rows()  # no task: one header call, the rows of q1 then other
    assert len(rows_before) == 2
    r = post_task(client, {"id": "p", "layout": "plain", "examples": examples(60, 0.9)})
    assert r.status_code == 200, r.text
    after, rows_after = ask_rows()
    assert after.headers["x-decisio-tasks"] == "p" and after.headers["x-decisio-layouts"] == "header=1; plain=1"
    assert rows_before[1] in rows_after  # the untasked question's row, token for token
    assert after.json()["answers"]["other"] == before.json()["answers"]["other"]


def test_s7_without_the_shared_header_the_untasked_row_would_change(monkeypatch):
    from decisio.serve.systemone import SystemOne

    monkeypatch.setattr(SystemOne, "header_shared", lambda self, *a, **k: None)
    import pytest

    with pytest.raises(AssertionError):
        test_s7_the_header_part_lists_the_same_header_so_an_untasked_answer_is_unchanged()


def test_s6_merge_takes_per_state_and_per_setting_fields_once():
    cut = {"kept_tokens": 900, "of_tokens": 2000, "part": "start"}
    think = {"factor": 1.3, "budget": 512, "types": ["choice"], "tokens": 10}
    a = {"answers": {"a": {}}, "state_truncated": cut, "thinking": think, "_timing": {}}
    b = {"answers": {"b": {}}, "state_truncated": cut, "thinking": {**think, "tokens": 5}, "_timing": {}}
    out = merge_group_outputs([(a, 1), (b, 1)], ["a", "b"])
    assert out["state_truncated"] == cut
    assert out["thinking"] == {"factor": 1.3, "budget": 512, "types": ["choice"], "tokens": 15}
