# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project

import json
from pathlib import Path

import numpy as np
import pytest
from test_certified_answers import FakeEngine, examples, make, post_task, wire

from decisio.readout import labels_needed
from decisio.readout.labels_needed import estimate
from decisio.serve import labels

FIXTURES = Path(__file__).parents[1] / "data" / "labels-needed"


@pytest.mark.parametrize(("route", "alpha"), [("examples", 0.1), ("examples", 0.05), ("traffic", 0.05)])
def test_matches_frozen_evaluation_prediction(route, alpha):
    # Rank-transformed scores preserve every cut and share in the archived draw.
    # Expected counts and bootstrap seeds come from the frozen evaluation, not the implementation.
    row = json.loads((FIXTURES / f"{route}.json").read_text())
    expected = row["expected"][str(alpha)]
    assert (
        estimate(
            row["scores"],
            row["correct"],
            row["coverage_scores"],
            n_now=row["n_now"],
            route=route,
            alpha=alpha,
            target_share=row["target_share"],
            rng=np.random.default_rng(expected["seed"]),
        )
        == expected["estimate"]
    )


class Engine12B(FakeEngine):
    def facts(self):
        return {**super().facts(), "base": "gemma-4-12b"}


def test_registration_without_traffic_labels_estimates_with_separate_coverage():
    client, _ = make(engine=Engine12B())
    coverage = [e["request"]["state"] for e in examples(300, 1.0, seed=1, start=1_000)]
    body = {"id": "t", "examples": examples(200, 1.0), "certify": {}, "coverage_examples": coverage}
    response = post_task(client, body)
    assert response.status_code == 200, response.text
    task = response.json()
    assert (
        task["labels_needed"]
        == task["status"]["labels_needed"]
        == {
            "route": "examples",
            "alpha": 0.05,
            "status": "available",
            "estimate": 200,
            "target_share": 0.30,
        }
    )
    assert "labels_needed_sample" not in task["monitor"]
    saved = client.get("/v1/tasks?full=1").json()["tasks"][0]
    assert "labels_needed_sample" in saved["monitor"]


def test_examples_forecast_waits_for_distinct_traffic(monkeypatch):
    monkeypatch.setattr(labels_needed, "COVERAGE_MIN", 3)
    client, _ = make(engine=Engine12B())
    training = examples(200, 1.0)
    body = {"id": "t", "examples": training, "certify": {}}
    response = post_task(client, body)
    assert response.status_code == 200, response.text
    assert "labels_needed" not in response.json()
    assert "3 more" in response.json()["status"]["labels_needed"]["reason"]

    for request in [training[0]["request"], wire("0:0.995:live"), wire("0:0.995:live"), wire("0:0.995:live2")]:
        assert client.post("/v1/systemone", json=request).status_code == 200
    status = client.get("/v1/tasks/t").json()["status"]["labels_needed"]
    assert status["status"] == "unavailable" and "1 more" in status["reason"]

    assert client.post("/v1/systemone", json=wire("0:0.995:live3")).status_code == 200
    status = client.get("/v1/tasks/t").json()["status"]["labels_needed"]
    assert status["status"] == "available" and status["estimate"] == 200


def test_registration_refuses_coverage_reused_from_training():
    client, _ = make(engine=Engine12B())
    training = examples(200, 1.0)
    body = {"id": "t", "examples": training, "certify": {}, "coverage_examples": [training[0]["request"]["state"]]}
    response = post_task(client, body)
    assert response.status_code == 422
    assert "coverage_examples" in response.json()["detail"]
    assert client.get("/v1/tasks/t").status_code == 404


@pytest.mark.parametrize(("alpha", "traffic", "n"), [(0.10, True, 160), (0.01, False, 650)])
def test_registration_reports_no_estimate_at_unsupported_levels(alpha, traffic, n):
    client, _ = make(engine=Engine12B())
    body = {"id": "t", "examples": examples(n, 0.98), "certify": {"alpha": alpha}}
    if traffic:
        body["labels"] = True
    response = post_task(client, body)
    assert response.status_code == 200, response.text
    forecast = response.json()["status"]["labels_needed"]
    assert forecast["route"] == ("traffic" if traffic else "examples")
    assert forecast["alpha"] == alpha
    assert forecast["status"] == "unavailable"
    assert "estimate" not in forecast
    assert "labels_needed" not in response.json()


def test_traffic_forecast_waits_for_region_labels(monkeypatch):
    monkeypatch.setattr(labels_needed, "COVERAGE_MIN", 3)
    client, system = make(engine=Engine12B())
    body = {
        "id": "t",
        "examples": examples(200, 1.0),
        "certify": {},
        "labels": {"cert_pi": 1.0, "tau_after": 3},
    }
    response = post_task(client, body)
    assert response.status_code == 200, response.text
    assert "labels_needed" not in response.json()
    assert response.json()["status"]["labels_needed"]["status"] == "unavailable"
    log = system.labels_logs["t"]
    for i in range(3):
        assert client.post("/v1/systemone", json=wire(f"0:0.98:warmup{i}")).status_code == 200
    log._maybe_tau()

    sampled = []
    i = 0
    coverage_count = 0
    while len(sampled) < 100 or coverage_count < 3:
        text = labels.state_text({"message": f"0:0.98:traffic{i}"})
        digest = labels.hk1(log.secret["digest_key"], text)
        response = client.post("/v1/systemone", json=wire(f"0:0.98:traffic{i}"))
        assert response.status_code == 200, response.text
        rid = response.json()["answers"]["q1"]["request_id"]
        row = log.rows[(rid, "q1")]
        assert row["forecast_eligible"]
        if int(digest[-1], 16) % 2:
            assert row["draws"]["cert"]["in"]
            sampled.append(rid)
        else:
            coverage_count += 1
        i += 1

    def status():
        return client.get("/v1/tasks/t").json()["status"]["labels_needed"]

    assert "50 labels" in status()["reason"]
    cohort = [row["request_id"] for key, row in log.traffic_cohort() if row["request_id"] in sampled]
    response = client.post(
        "/v1/tasks/t/labels", json={"labels": [{"request_id": rid, "answer": "option_0"} for rid in cohort[:50]]}
    )
    assert response.status_code == 200, response.text
    assert status() == {
        "route": "traffic",
        "alpha": 0.05,
        "status": "available",
        "estimate": 50,
        "target_share": 0.30,
    }
