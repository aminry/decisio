# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project

import json
from pathlib import Path

import numpy as np
import pytest
from test_labels_served import _server, ask
from test_noul_certified import wire

from decisio.readout.calibration import C_METHOD
from decisio.serve import calibration_refit as refit
from decisio.serve import labels as LB
from decisio.serve.task_store_shared import ObjectBackend


def test_s2_replay():
    # Each archived decision's paired sample is fully represented by its counts of -1, 0 and 1.
    records = json.loads((Path(__file__).parent / "fixtures/calibration_refit_s2.json").read_text())
    for record in records:
        paired = {name: np.repeat([-1, 0, 1], counts) for name, counts in record["counts"].items()}
        for name, differences in paired.items():
            assert refit.promotion_wealth(differences) == pytest.approx(record["wealth"][name], rel=1e-12), record
        assert refit.select_challenger(paired) == record["promoted"], record


def register(client):
    examples = [
        {"request": wire(f"{key}:0.9:registration-{i}"), "answer": key == "yes"}
        for i in range(30)
        for key in ("yes", "no")
    ]
    r = client.post(
        "/v1/tasks",
        json={
            "id": "angry",
            "examples": examples,
            "labels": {
                "audit_pi": 0.2,
                "cert_pi": 0.2,
                "margin_pi_min": 0.2,
                "margin_pi_max": 0.2,
            },
        },
    )
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["calibration"]["method"] == C_METHOD
    assert "calibration_examples" not in out
    return out["calibration"]


def traffic(client, monkeypatch, audit_gold):
    draw = LB.draw
    roles = iter(["self"] * 4 + ["cert", "overlap"] * 2 + ["audit"] * 40 + ["margin"] * 50)

    def controlled_draw(*args, **kwargs):
        role = next(roles)
        result = draw(*args, **kwargs)
        for name, item in result.items():
            item["in"] = name == role or (role == "overlap" and name in ("audit", "margin"))
        return result

    with monkeypatch.context() as patch:
        patch.setattr(LB, "draw", controlled_draw)
        batch = []
        for i in range(98):
            answer, _ = ask(client, f"no:0.51:traffic-{i}")
            batch.append({"request_id": answer["request_id"], "answer": audit_gold if i < 48 else "yes"})
        r = client.post("/v1/tasks/angry/labels", json={"labels": batch})
        assert r.status_code == 200, r.text


@pytest.mark.parametrize("audit_gold", ["yes", "no"])
def test_traffic_labels_refit_off_request_path_and_survive_restart(tmp_path, monkeypatch, audit_gold):
    monkeypatch.setattr("decisio.serve.systemone.SystemOne._start_labels_flusher", lambda self: None)
    monkeypatch.setattr("decisio.serve.systemone.SystemOne.large_calibration_types", ("noul",))
    client, so = _server(tmp_path)
    original = register(client)
    traffic(client, monkeypatch, audit_gold)
    url = "/v1/tasks/angry"
    assert client.get(url).json()["calibration"] == original
    so.flush_labels()
    status = client.get(url).json()
    state = status["status"]["calibration"]
    assert state["last_refitted_at"] > 0
    assert state["fit_labels"] == 50
    assert state["audit_labels"] == 42  # audit takes priority over a fit slice on overlap
    if audit_gold == "yes":
        assert status["calibration"] != original
        assert state["promoted_fit_labels"] == 50
        assert len(so.labels_logs["angry"].fit_use(["calibration:50"])) == 50
        answer, _ = ask(client, "no:0.51:after-refit")
        assert answer["noul"] > 0.5
    else:
        assert status["calibration"] == original
        assert "last_promoted_at" not in state
    so.flush_labels(force=True)
    so.task_backend.close()
    client, so = _server(tmp_path)
    reloaded = client.get(url).json()
    assert reloaded["calibration"] == status["calibration"]
    assert reloaded["status"]["calibration"] == state
    so.flush_labels()
    assert client.get(url).json()["status"]["calibration"] == state
    so.task_backend.close()


def test_legacy_task_keeps_its_registration_calibration(tmp_path, monkeypatch):
    monkeypatch.setattr("decisio.serve.systemone.SystemOne._start_labels_flusher", lambda self: None)
    monkeypatch.setattr("decisio.serve.systemone.SystemOne.large_calibration_types", ("noul",))
    client, so = _server(tmp_path)
    original = register(client)
    legacy = so.task_store.by_id("angry")
    legacy.pop("calibration_examples")
    so.task_store.persist_task(legacy)
    so.task_backend.close()
    client, so = _server(tmp_path)
    traffic(client, monkeypatch, "yes")
    so.flush_labels()
    status = client.get("/v1/tasks/angry").json()
    assert status["calibration"] == original
    assert status["status"]["calibration"]["message"] == "Automatic refits need re-registration."
    so.task_backend.close()


def test_a_background_write_will_not_replace_a_registration_the_replica_has_not_seen():
    obstore = pytest.importorskip("obstore.store")
    objects = obstore.MemoryStore()
    learner = ObjectBackend(objects)
    writer = ObjectBackend(objects)
    learner.save("readout", {"id": "old"})
    learner.sync_once()
    writer.save("readout", {"id": "different-id"})
    assert not learner.save_background("readout", {"id": "old", "changed": True})
    learner.sync_once()
    assert learner.load()["readout"] == [{"id": "old"}, {"id": "different-id"}]


def test_deleting_a_task_during_a_refit_keeps_its_label_log_deleted(tmp_path, monkeypatch):
    monkeypatch.setattr("decisio.serve.systemone.SystemOne._start_labels_flusher", lambda self: None)
    monkeypatch.setattr("decisio.serve.systemone.SystemOne.large_calibration_types", ("noul",))
    client, so = _server(tmp_path)
    register(client)
    traffic(client, monkeypatch, "yes")
    fit = refit.calibration.fit_c_prior
    deleted = False

    def delete_then_fit(*args, **kwargs):
        nonlocal deleted
        if not deleted:
            assert client.delete("/v1/tasks/angry").status_code == 200
            deleted = True
        return fit(*args, **kwargs)

    monkeypatch.setattr(refit.calibration, "fit_c_prior", delete_then_fit)
    so.flush_labels()
    assert deleted and client.get("/v1/tasks/angry").status_code == 404
    assert not any((tmp_path / "tasks" / "labels").rglob("*.jsonl"))
    so.task_backend.close()


@pytest.mark.parametrize("setup", ["head_v2", "learn"])
def test_composed_readouts_show_why_automatic_refits_are_unavailable(tmp_path, monkeypatch, setup):
    monkeypatch.setattr("decisio.serve.systemone.SystemOne._start_labels_flusher", lambda self: None)
    monkeypatch.setattr("decisio.serve.systemone.SystemOne.large_calibration_types", ("noul", "choice"))
    client, so = _server(tmp_path)
    original = register(client)
    traffic(client, monkeypatch, "yes")
    task = so.task_store.by_id("angry")
    if setup == "head_v2":
        task.update(type="choice", head_v2={"applied": True})
    else:
        task["learn"] = {"request": {}}
        monkeypatch.setattr(so.learning, "get", lambda t: None)
    so.flush_labels()
    status = client.get("/v1/tasks/angry").json()
    assert status["calibration"] == original
    assert status["status"]["calibration"]["message"] == "Automatic refits do not apply to this setup yet."
    so.task_backend.close()
