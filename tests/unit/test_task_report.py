# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project

import json

from test_label_review import _examples, _sure
from test_label_review import _server as review_server
from test_labels_served import _server, ask, make, register, wire

from decisio.serve import labels as LB

REPORT = "/v1/tasks/angry/report"
LABELS = "/v1/tasks/angry/labels"


def test_report_counts_latest_retained_traffic_labels():
    client, _ = make()
    register(client, labels={"audit_pi": 1.0})
    right, _ = ask(client, "yes:0.93:right")
    wrong, _ = ask(client, "yes:0.93:private traffic text")
    another_wrong, _ = ask(client, "yes:0.93:another mismatch")
    missed, _ = ask(client, "no:0.9:missed")
    pending, _ = ask(client, "no:0.9:pending")
    client.post(
        LABELS,
        json={
            "labels": [
                {"request_id": right["request_id"], "answer": "yes"},
                {"request_id": wrong["request_id"], "answer": "yes"},
                {"request_id": wrong["request_id"], "answer": "no"},
                {"request_id": another_wrong["request_id"], "answer": "no"},
                {"request_id": missed["request_id"], "answer": "yes"},
                {"text": "private unjoined label", "answer": "no"},
            ]
        },
    ).raise_for_status()

    response = client.get(REPORT)
    response.raise_for_status()
    traffic = response.json()["traffic"]
    assert traffic["n"] == 4
    assert traffic["text_status"] == "text not stored"
    assert traffic["confusion_counts"] == [
        {"label": "no", "predicted": "yes", "count": 2},
        {"label": "yes", "predicted": "no", "count": 1},
        {"label": "yes", "predicted": "yes", "count": 1},
    ]
    yes = next(row for row in traffic["per_label"] if row["label"] == "yes")
    assert yes["precision"] == {"value": 1 / 3, "n": 3, "too_few": True}
    assert yes["recall"] == {"value": 0.5, "n": 2, "too_few": True}
    assert traffic["top_confusions"][0] == {
        "label": "no",
        "predicted": "yes",
        "count": 2,
        "examples": [
            {"request_id": wrong["request_id"], "question": "q1"},
            {"request_id": another_wrong["request_id"], "question": "q1"},
        ],
    }
    assert response.headers["cache-control"] == "no-store"
    assert "private" not in response.text
    assert pending["request_id"] not in response.text

    client.delete(f"{LABELS}/{wrong['request_id']}").raise_for_status()
    erased = client.get(REPORT)
    assert erased.json()["traffic"]["n"] == 3
    assert wrong["request_id"] not in erased.text


def test_report_empty_task_and_serving_parity():
    client, so = make()
    register(client)
    body = wire("yes:0.93:unlogged")
    before = client.post("/v1/systemone", json=body)
    before.raise_for_status()
    task = client.get("/v1/tasks/angry").json()
    calibration = json.dumps(task["calibration"])
    certificate = json.dumps(task["certificate"])
    response = client.get(REPORT)
    response.raise_for_status()
    traffic = response.json()["traffic"]
    assert traffic["n"] == 0
    assert traffic["confusion_counts"] == traffic["top_confusions"] == []
    assert all(item["recall"] == {"value": None, "n": 0, "too_few": True} for item in traffic["per_label"])
    assert response.json()["registration"]["fit"]["n"] > 0
    assert so.labels_logs == {}
    assert "unlogged" not in response.text
    assert client.post("/v1/systemone", json=body).content == before.content
    task = client.get("/v1/tasks/angry").json()
    assert json.dumps(task["calibration"]) == calibration
    assert json.dumps(task["certificate"]) == certificate
    assert client.get("/v1/tasks/missing/report").status_code == 404


def test_report_fails_closed_when_label_store_cannot_sync(monkeypatch):
    client, _ = make()
    register(client, labels=True)
    ask(client, "yes:0.93:sample")

    def unavailable(self):
        raise OSError("store unavailable")

    monkeypatch.setattr(LB.TaskLabels, "sync", unavailable)
    assert client.get(REPORT).status_code == 503


def test_report_reads_stored_labels_without_starting_background_processing(tmp_path):
    client, so = _server(tmp_path)
    register(client, labels=True)
    a, _ = ask(client, "yes:0.93:kept")
    client.post(LABELS, json={"labels": [{"request_id": a["request_id"], "answer": "no"}]}).raise_for_status()
    expected = client.get(REPORT).json()["registration"]
    so.flush_labels(force=True)
    so.task_backend.close()

    client, so = _server(tmp_path)
    response = client.get(REPORT)
    response.raise_for_status()
    assert response.json()["registration"] == expected
    assert response.json()["traffic"]["top_confusions"][0]["examples"] == [
        {"request_id": a["request_id"], "question": "q1"}
    ]
    assert so.labels_logs == {}
    so.task_backend.close()


def test_report_registration_positions_metrics_and_review():
    client = review_server(_sure)
    fit = _examples(40, wrong={5})
    held = _examples(32, wrong={7})
    for example in held:
        example["request"]["state"] = example["request"]["state"].replace("message", "held")
    registered = client.post(
        "/v1/tasks", json={"id": "reviewed", "examples": fit, "certify": {"alpha": 0.1, "delta": 0.1, "examples": held}}
    )
    assert registered.status_code == 200, registered.text
    response = client.get("/v1/tasks/reviewed/report").raise_for_status()
    report = response.json()["registration"]
    assert report["label_review"] == registered.json()["label_review"]
    assert report["label_review"]["reviewed"]
    assert report["fit"]["n"] == 40
    assert report["held_out"]["n"] == 32
    assert report["fit"]["top_confusions"] == [
        {"label": "sales", "predicted": "access", "count": 1, "examples": [{"list": "examples", "index": 5}]}
    ]
    assert report["held_out"]["top_confusions"] == [
        {"label": "billing", "predicted": "other", "count": 1, "examples": [{"list": "certify.examples", "index": 7}]}
    ]
    assert response.json()["traffic"]["n"] == 0
    assert fit[5]["request"]["state"] not in response.text
    assert held[7]["request"]["state"] not in response.text


def test_report_for_legacy_task_and_serving_with_or_without_metadata():
    client, _ = make()
    register(client)
    body = wire("yes:0.93:sample")
    before = client.post("/v1/systemone", json=body).raise_for_status()
    calibration = json.dumps(client.get("/v1/tasks/angry").json()["calibration"])
    exported = client.get("/v1/tasks", params={"full": 1}).json()
    del exported["tasks"][0]["registration_report"]

    legacy, _ = make()
    legacy.post("/v1/tasks/import", json=exported).raise_for_status()
    report = legacy.get(REPORT).raise_for_status().json()
    assert report["registration"] == {"message": "registration data unavailable; re-register the task to get it"}
    assert legacy.post("/v1/systemone", json=body).raise_for_status().content == before.content
    assert json.dumps(legacy.get("/v1/tasks/angry").json()["calibration"]) == calibration
