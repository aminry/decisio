# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project

import json

from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families
from test_adapter_request import FakeEngine, wire

from decisio.serve.metrics import Monitoring
from decisio.serve.systemone import SystemOne
from decisio.serve.vllm_engine import make_app


def client(**kwargs):
    engine = FakeEngine()
    so = SystemOne(engine, "test")
    monitor = Monitoring(engine, so, None, **kwargs)
    return TestClient(make_app(engine, so, monitoring=monitor)), monitor


def samples(text):
    return {
        (s.name, tuple(sorted(s.labels.items()))): s.value
        for family in text_string_to_metric_families(text)
        for s in family.samples
    }


def test_request_metrics_and_log_privacy(capsys):
    c, _ = client(log_json=True)
    sentinel = "private-sentinel-123"
    r = c.post("/v1/systemone", json=wire(f"0:0.9:{sentinel}", adapter="metask"))
    assert r.status_code == 200, r.text
    c.post("/v1/systemone", json={"state": sentinel})
    c.get(f"/{sentinel}")
    text = c.get("/metrics").text
    assert sentinel not in text
    m = samples(text)
    assert m["decisio_questions_total", (("type", "choice"),)] == 1
    assert m["decisio_adapter_answers_total", (("adapter", "metask"),)] == 1
    assert m["decisio_errors_total", (("reason", "validation"),)] == 2
    assert m["decisio_first_answer_seconds_count", (("endpoint", "/v1/systemone"), ("route", "text"))] == 1
    assert m["decisio_engine_alive", ()] == 1
    assert m["decisio_process_threads", ()] > 0
    summary = c.get("/v1/metrics/summary").json()
    assert summary["requests"] == 1
    assert summary["latency_seconds"]["p50"] >= 0
    logged = capsys.readouterr().out
    assert sentinel not in logged
    rows = [json.loads(line) for line in logged.splitlines() if line.startswith("{")]
    assert any(row.get("questions") == {"choice": 1} and row["status"] == 200 for row in rows)


def test_metrics_off_and_separate_port():
    c, _ = client(enabled=False)
    assert c.get("/metrics").status_code == 404
    assert c.get("/v1/metrics/summary").status_code == 404
    engine = FakeEngine()
    so = SystemOne(engine, "test")
    c = TestClient(make_app(engine, so, metrics_port=9000))
    assert c.get("/metrics").status_code == 404
    assert c.get("/v1/health").status_code == 404
    assert c.get("/health").status_code == 200


def test_engine_route_is_observed():
    c, _ = client()
    r = c.post(
        "/v1/answer",
        json={"state": "anything", "questions": [{"instructions": "Which?", "options": ["a", "b"], "kind": "choice"}]},
    )
    assert r.status_code == 200, r.text
    assert samples(c.get("/metrics").text)["decisio_questions_total", (("type", "choice"),)] == 1


def test_task_labels_and_registration():
    from test_certified_answers import FakeEngine as CertifiedEngine
    from test_certified_answers import examples
    from test_certified_answers import wire as certified_wire

    from decisio.serve.tasks import TaskStore

    engine = CertifiedEngine()
    so = SystemOne(engine, "test", task_store=TaskStore("fp"))
    monitor = Monitoring(engine, so, None)
    c = TestClient(make_app(engine, so, monitoring=monitor))
    r = c.post("/v1/tasks", json={"id": "routing", "examples": examples(400, 0.96), "certify": {}})
    assert r.status_code == 200, r.text
    r = c.post("/v1/systemone", json=certified_wire("1:0.99:sentinel"))
    assert r.status_code == 200, r.text
    assert r.json()["answers"]["q1"]["certified"] is True
    text = c.get("/metrics").text
    assert 'decisio_task_state{task="routing"' in text
    m = samples(text)
    assert m["decisio_registrations_total", (("kind", "teach"), ("outcome", "success"))] == 1
    assert m["decisio_certificate_answers_total", (("certified", "true"), ("reason", "certified"))] == 1
    monitor.task_labels = False
    text = c.get("/metrics").text
    assert 'task="routing"' not in text
    assert "decisio_certificate_answers_total" in text


def test_engine_death_and_error_metrics():
    from decisio.serve.engine_health import EngineHealth

    engine = FakeEngine()
    so = SystemOne(engine, "test")
    health = EngineHealth(exit_fn=lambda _: None, grace_s=0)
    monitor = Monitoring(engine, so, health)
    c = TestClient(make_app(engine, so, health=health, monitoring=monitor))
    assert samples(c.get("/metrics").text)["decisio_engine_alive", ()] == 1
    health.mark_dead("private detail")
    assert c.get("/health").status_code == 503
    text = c.get("/metrics").text
    assert "private detail" not in text
    m = samples(text)
    assert m["decisio_engine_alive", ()] == 0
    assert m["decisio_errors_total", (("reason", "engine_dead"),)] == 1


def test_stage_traffic_and_batch():
    _, monitor = client()
    monitor.observe_batch(4, 30)
    monitor.record(
        "/v1/systemone",
        200,
        0.1,
        {
            "route": "text",
            "questions": {"noul": 30},
            "features": {"abstention": 5, "abstained": 3, "context": 2},
            "stages": {"prepare": 0.01, "wait": 0.02, "engine": 0.05},
            "images": 1,
            "image_load_seconds": 0.01,
            "prompt_tokens": 1000,
            "cached_tokens": 800,
        },
    )
    m = samples(monitor.exposition().decode())
    assert m["decisio_requests_per_batch_sum", ()] == 4
    assert m["decisio_rows_per_batch_sum", ()] == 30
    assert m["decisio_engine_queue_wait_seconds_sum", ()] == 0.02
    assert m["decisio_prefix_cache_hit_ratio", ()] == 0.8
    assert m["decisio_abstention_ratio", ()] == 0.1
    assert m["decisio_images_per_request_sum", ()] == 1
    assert monitor.summary()["feature_answers"]["context"] == 2


def test_vllm_passthrough(monkeypatch):
    from prometheus_client import CollectorRegistry, Gauge

    from decisio.serve import metrics

    registry = CollectorRegistry()
    Gauge("vllm:kv_cache_usage_perc", "test", registry=registry).set(0.5)
    Gauge("unrelated", "test", registry=registry).set(100)
    monkeypatch.setattr(metrics, "REGISTRY", registry)
    engine = FakeEngine()
    engine.llm = object()
    monitor = Monitoring(engine, SystemOne(engine, "test"), None)
    text = monitor.exposition().decode()
    assert samples(text)["vllm:kv_cache_usage_perc", ()] == 0.5
    assert "unrelated" not in text
    monitor.vllm = False
    assert "vllm:" not in monitor.exposition().decode()


def test_gpu_reads_cached_and_optional_fields(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from decisio.serve.metrics import Hardware

    engine = FakeEngine()
    collector = Hardware(engine)

    class Unsupported(Exception):
        pass

    nvml = Mock()
    nvml.NVMLError = Unsupported
    nvml.nvmlDeviceGetCount.return_value = 1
    nvml.nvmlDeviceGetUtilizationRates.return_value = SimpleNamespace(gpu=50)
    nvml.nvmlDeviceGetMemoryInfo.return_value = SimpleNamespace(used=1024, total=2048)
    nvml.nvmlDeviceGetTemperature.return_value = 55
    nvml.nvmlDeviceGetPowerUsage.return_value = 200000
    nvml.nvmlDeviceGetPowerManagementLimit.return_value = 300000
    nvml.nvmlDeviceGetClockInfo.return_value = 2000
    nvml.nvmlDeviceGetCurrentClocksThrottleReasons.return_value = 0x20
    nvml.nvmlDeviceGetTotalEccErrors.side_effect = Unsupported
    collector.nvml = nvml
    for _ in range(2):
        values = {sample.name: sample.value for family in collector.collect() for sample in family.samples}
        assert values["decisio_gpu_utilization_ratio"] == 0.5
        assert values["decisio_gpu_memory_used_bytes"] == 1024
        assert values["decisio_gpu_temperature_celsius"] == 55
        assert values["decisio_gpu_power_watts"] == 200
        assert values["decisio_gpu_throttled"] == 1
        assert "decisio_gpu_ecc_corrected_errors_total" not in values
    assert nvml.nvmlDeviceGetCount.call_count == 1


def test_mlx_memory(monkeypatch):
    from types import SimpleNamespace

    from decisio.serve.metrics import Hardware

    engine = FakeEngine()
    engine._mx = SimpleNamespace(
        get_active_memory=lambda: 100, get_cache_memory=lambda: 20, get_peak_memory=lambda: 200
    )
    collector = Hardware(engine)
    values = {sample.name: sample.value for family in collector.collect() for sample in family.samples}
    assert values["decisio_mlx_active_memory_bytes"] == 100
    assert values["decisio_mlx_cache_memory_bytes"] == 20
    assert values["decisio_mlx_peak_memory_bytes"] == 200
    assert 0 <= values["decisio_unified_memory_pressure_ratio"] <= 1


def test_learning_and_fixed_table_metrics():
    from types import SimpleNamespace

    engine = FakeEngine()
    so = SystemOne(engine, "test")
    monitor = Monitoring(engine, so, None)
    learner = SimpleNamespace(counters={"logged": 42}, serving=lambda: object(), state=lambda: "active")
    so.learning.learners["fake"] = learner
    so.learning.encoder_dropped = 2
    so.learning.worker["refits"] = 1
    table = {"record": True}
    so.task_store = SimpleNamespace(by_key={"key": {"id": "fixed", "fast_table": table}})
    so.task_status = lambda _: None
    so._ft_runtime = {
        "fixed": SimpleNamespace(rec=table, state="suspended", table_ms=[1, 2, 3]),
        "deleted": SimpleNamespace(rec={}, state="suspended", table_ms=[900]),
    }
    m = samples(monitor.exposition().decode())
    assert m["decisio_learning_rows_logged", ()] == 42
    assert m["decisio_learning_rows_dropped_total", ()] == 2
    assert m["decisio_learning_refits_total", ()] == 1
    assert m["decisio_learning_tables_certified", ()] == 1
    assert m["decisio_fast_tables_suspended", ()] == 1
    assert m["decisio_fast_table_latency_seconds", ()] == 0.002
    so.task_store.by_key.clear()
    m = samples(monitor.exposition().decode())
    assert m["decisio_fast_tables_suspended", ()] == 0
    assert ("decisio_fast_table_latency_seconds", ()) not in m


def test_stats_and_flags():
    from decisio.serve.vllm_engine import build_parser, metrics_engine_kwargs

    parser = build_parser()
    args = parser.parse_args([])
    assert args.metrics == "on" and args.vllm_metrics == "on" and args.metrics_task_labels == "on"
    assert metrics_engine_kwargs(args)["disable_log_stats"] is False
    assert metrics_engine_kwargs(args, primary=False)["disable_log_stats"] is True
    assert metrics_engine_kwargs(parser.parse_args(["--metrics", "off"]))["disable_log_stats"] is True
    assert metrics_engine_kwargs(parser.parse_args(["--vllm-metrics", "off"]))["disable_log_stats"] is True
