# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""Process-local monitoring, with only bounded request metadata retained."""

import json
import subprocess
import sys
import threading
import time
from collections import Counter as Counts
from collections import deque

import psutil
from prometheus_client import REGISTRY, CollectorRegistry, Counter, Gauge, Histogram, ProcessCollector, generate_latest
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily

from decisio import __version__

BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 15, 30, 60)
STAGES = frozenset(
    "prepare wait warm questions engine readout task head state_mean context think calculator box".split()
)
KINDS = frozenset(("noul", "choice", "score", "box"))
ROUTES = frozenset(("text", "image"))
TEACH_OUTCOMES = frozenset(("applied", "gate_kept_base", "not_applied"))
REASONS = frozenset(
    "below_threshold nothing_certified serving_stack_changed traffic_changed state_truncated "
    "header_limited orders_changed think_mode_changed concurrency_changed layout_mismatch "
    "calibration_refit head_refit label_drift no_label_free_score".split()
)
WINDOW_SECONDS = 300


class Hardware:
    """Sample devices at scrape time, at most once every two seconds."""

    def __init__(self, engine):
        self.engine = engine
        self.lock = threading.Lock()
        self.at = float("-inf")
        self.samples = []
        self.process = psutil.Process()
        self.nvml = None
        if getattr(engine, "llm", None) is not None:
            try:
                import pynvml
            except ImportError:
                return
            try:
                pynvml.nvmlInit()
                self.nvml = pynvml
            except pynvml.NVMLError:
                pass

    def collect(self):
        with self.lock:
            if time.monotonic() - self.at >= 2:
                self.samples = list(self.read())
                self.at = time.monotonic()
            return iter(self.samples)

    def read(self):
        def gauge(name, value, labels=(), values=()):
            m = GaugeMetricFamily("decisio_" + name, name.replace("_", " "), labels=labels)
            m.add_metric(values, value)
            return m

        yield gauge("process_threads", self.process.num_threads())
        if sys.platform != "linux":
            yield gauge("process_resident_memory_bytes", self.process.memory_info().rss)
            yield gauge("process_open_fds", self.process.num_fds())
            yield CounterMetricFamily(
                "decisio_process_cpu_seconds", "Process CPU seconds", value=sum(self.process.cpu_times()[:2])
            )
        mx = getattr(self.engine, "_mx", None)
        if mx is not None:
            from decisio.serve.mlx_memory import physical_footprint_bytes

            if (footprint := physical_footprint_bytes()) is not None:
                yield gauge("mlx_physical_footprint_bytes", footprint)
            for name in ("active", "cache", "peak"):
                yield gauge(f"mlx_{name}_memory_bytes", getattr(mx, f"get_{name}_memory")())
            mem = psutil.virtual_memory()
            yield gauge("unified_memory_total_bytes", mem.total)
            yield gauge("unified_memory_available_bytes", mem.available)
            yield gauge("unified_memory_pressure_ratio", 1 - mem.available / mem.total)
            try:
                pressure = subprocess.check_output(
                    ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
                    text=True,
                    timeout=1,
                    stderr=subprocess.DEVNULL,
                )
                yield gauge("unified_memory_pressure_level", int(pressure))
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
        nv = self.nvml
        if nv is None:
            return
        try:
            devices = nv.nvmlDeviceGetCount()
        except nv.NVMLError:
            return
        for name, read in {
            "gpu_utilization_ratio": lambda h: nv.nvmlDeviceGetUtilizationRates(h).gpu / 100,
            "gpu_memory_used_bytes": lambda h: nv.nvmlDeviceGetMemoryInfo(h).used,
            "gpu_memory_total_bytes": lambda h: nv.nvmlDeviceGetMemoryInfo(h).total,
            "gpu_temperature_celsius": lambda h: nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU),
            "gpu_power_watts": lambda h: nv.nvmlDeviceGetPowerUsage(h) / 1000,
            "gpu_power_limit_watts": lambda h: nv.nvmlDeviceGetPowerManagementLimit(h) / 1000,
            "gpu_sm_clock_hertz": lambda h: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM) * 1e6,
            "gpu_memory_clock_hertz": lambda h: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM) * 1e6,
            "gpu_throttle_reasons": lambda h: nv.nvmlDeviceGetCurrentClocksThrottleReasons(h),
            # Idle and user-selected clocks are not thermal or power throttling.
            "gpu_throttled": lambda h: bool(nv.nvmlDeviceGetCurrentClocksThrottleReasons(h) & 0xEC),
            "gpu_ecc_corrected_errors_total": lambda h: nv.nvmlDeviceGetTotalEccErrors(
                h, nv.NVML_MEMORY_ERROR_TYPE_CORRECTED, nv.NVML_VOLATILE_ECC
            ),
            "gpu_ecc_uncorrected_errors_total": lambda h: nv.nvmlDeviceGetTotalEccErrors(
                h, nv.NVML_MEMORY_ERROR_TYPE_UNCORRECTED, nv.NVML_VOLATILE_ECC
            ),
        }.items():
            family = CounterMetricFamily if name.endswith("_total") else GaugeMetricFamily
            metric = family("decisio_" + name, name.replace("_", " "), labels=["gpu"])
            for i in range(devices):
                try:
                    metric.add_metric([str(i)], read(nv.nvmlDeviceGetHandleByIndex(i)))
                except nv.NVMLError:
                    continue
            if metric.samples:
                yield metric


class Monitoring:
    def __init__(self, engine, systemone, health, enabled=True, log_json=False, task_labels=True, vllm=True):
        self.engine, self.systemone, self.health = engine, systemone, health
        self.enabled, self.log_json, self.task_labels, self.vllm = enabled, log_json, task_labels, vllm
        self.start = time.time()
        self.started_monotonic = time.monotonic()
        self.registry = CollectorRegistry()
        self.window = deque(maxlen=10000)
        self.lock = threading.Lock()
        self.hardware = Hardware(engine) if enabled else None
        if not enabled:
            return
        self.registry.register(self.hardware)
        if sys.platform == "linux":
            ProcessCollector(registry=self.registry)
        self.registry.register(self)
        self.requests = self.counter("requests", ["endpoint", "route", "status"])
        self.in_flight = Gauge("decisio_requests_in_flight", "Requests in flight", registry=self.registry)
        self.errors = self.counter("errors", ["reason"])
        self.questions = self.counter("questions", ["type"])
        self.features = self.counter("feature_answers", ["feature"])
        # answers through a registered task, by route (text or image) and calibration outcome (`teach_outcomes`)
        self.teach = self.counter("teach_answers", ["route", "calibration"])
        # task registrations by route and by what the calibration decided ("applied", "gate_kept_base", "not_applied")
        self.teach_registrations = self.counter("teach_registrations", ["route", "calibration"])
        # answers served with a task's residual head (decisio.readout.residual_head), and registrations by whether the
        # head was kept ("true") or not ("false"), by route
        self.teach_head = self.counter("teach_residual_head_answers", ["route"])
        self.teach_head_registrations = self.counter("teach_residual_head_registrations", ["route", "applied"])
        # questions answered through an abstention task, by route and by whether they abstained ("true", "false"), and
        # abstention task registrations by route and by whether the threshold was kept
        self.abstention_answers = self.counter("abstention_answers", ["route", "abstained"])
        self.abstention_registrations = self.counter("abstention_registrations", ["route", "applied"])
        self.certificates = self.counter("certificate_answers", ["certified", "reason"])
        self.adapters = self.counter("adapter_answers", ["adapter"])
        self.tokens = self.counter("prompt_tokens")
        self.cached = self.counter("cached_tokens")
        self.registrations = self.counter("registrations", ["kind", "outcome"])
        self.registration_latency = self.histogram("registration_seconds", ["kind"])
        self.latency = self.histogram("server_seconds", ["endpoint", "route"])
        self.stage = self.histogram("stage_seconds", ["stage"])
        self.first_answer = self.histogram("first_answer_seconds", ["endpoint", "route"])
        self.engine_wait = self.histogram("engine_queue_wait_seconds")
        self.image_load = self.histogram("image_load_seconds")
        self.request_questions = self.histogram("questions_per_request", buckets=(1, 2, 5, 10, 30, 50, 100, 300))
        self.images = self.histogram("images_per_request", buckets=(0, 1, 2, 4, 8, 16, 32))
        self.batch_requests = self.histogram("requests_per_batch", buckets=(1, 2, 4, 8, 16, 32, 64))
        self.batch_rows = self.histogram("rows_per_batch", buckets=(1, 2, 5, 10, 30, 64, 128, 256))
        if getattr(engine, "concurrency", None) == "batched":
            engine.observe_batch = self.observe_batch
        facts = getattr(engine, "facts", lambda: {})()
        card = facts.get("gpu", facts.get("machine", "cpu"))
        dtype = facts.get("dtype", "unknown")
        if getattr(engine, "_mx", None) is not None:
            quantization = facts.get("quantization") or {}
            if isinstance(quantization, dict) and quantization.get("bits"):
                dtype = f"mlx_affine_{quantization['bits']}bit"
            elif callable(parameters := getattr(getattr(engine, "model", None), "parameters", None)):
                from mlx.utils import tree_flatten

                weights = tree_flatten(parameters())
                dtype = str(getattr(weights[0][1], "dtype", "unknown")) if weights else "unknown"
            try:
                card = subprocess.check_output(
                    ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=1, stderr=subprocess.DEVNULL
                ).strip()
            except (OSError, subprocess.SubprocessError):
                pass
        labels = ["version", "base", "engine", "card", "dtype", "max_model_len"]
        info = Gauge("decisio_build_info", "Server build and model", labels, registry=self.registry)
        info.labels(
            __version__,
            facts.get("base", getattr(getattr(engine, "family", None), "key", "unknown")),
            facts.get("engine", "vllm" if "vllm" in facts else "cpu"),
            card,
            str(dtype),
            str(facts.get("max_model_len", getattr(engine, "context_window", "unknown"))),
        ).set(1)

    def queue_waiting(self):
        concurrency = getattr(self.engine, "concurrency_facts", lambda: {})()
        lock = getattr(self.engine, "_lock", None)
        return concurrency.get("waiting", getattr(lock, "waiting", lambda: 0)())

    def observe_batch(self, requests, rows):
        self.batch_requests.observe(requests)
        self.batch_rows.observe(rows)

    def counter(self, name, labels=()):
        return Counter("decisio_" + name, name.replace("_", " "), labels, registry=self.registry)

    def histogram(self, name, labels=(), buckets=BUCKETS):
        return Histogram("decisio_" + name, name.replace("_", " "), labels, buckets=buckets, registry=self.registry)

    def collect(self):
        metrics = {
            "start_time_seconds": self.start,
            "uptime_seconds": time.monotonic() - self.started_monotonic,
            "engine_alive": int(not (self.health and self.health.dead)),
        }
        dead = CounterMetricFamily("decisio_engine_deaths", "Engine deaths", labels=["reason"])
        for reason in ("engine_flag", "engine_error", "probe_failed", "other"):
            dead.add_metric(
                [reason],
                int(bool(self.health and self.health.dead and getattr(self.health, "death_kind", "other") == reason)),
            )
        yield dead
        so = self.systemone
        if so is not None:
            from decisio.serve.image_engine import DEFAULT_MAX_IMAGES

            image_engine = so.image_engine or self.engine
            metrics["image_budget"] = getattr(image_engine, "max_images", DEFAULT_MAX_IMAGES)
            if budget := getattr(image_engine, "image_budget", None):
                metrics["image_budget_tokens"] = budget
            metrics["states_truncated_total"] = so.truncated["requests"]
            metrics["header_limited_total"] = so.header_limited["requests"]
            metrics["header_refused_total"] = so.header_limited["refused"]
            metrics["header_rereads_total"] = so.header_rereads
            learning = so.learning
            learners = list(learning.learners.values())
            metrics["learning_rows_logged"] = sum(x.counters.get("logged", 0) for x in learners)
            metrics["learning_rows_dropped_total"] = learning.encoder_dropped
            metrics["learning_refits_total"] = learning.worker["refits"]
            metrics["learning_tables_certified"] = sum(x.serving() is not None for x in learners)
            metrics["fast_tables_suspended"] = sum(x.state() == "suspended" for x in learners)
            tasks = list(so.task_store.by_key.values()) if so.task_store else []
            metrics["certificates_suspended"] = (
                sum(
                    bool(
                        st
                        and (
                            st["state"] in ("suspended", "label_drift")
                            or (
                                st["state"] == "traffic_changed"
                                and t["certificate"].get("suspend_on_alert", True)
                                and set(st.get("monitor", {}).get("signals", [])) & {"confidence", "unseen_options"}
                            )
                        )
                    )
                    for t in tasks
                    for st in [so.task_status(t)]
                )
                if so.task_store
                else 0
            )
            cache = getattr(so, "_ft_runtime", {})
            runtimes = [
                cache[t["id"]]
                for t in tasks
                if t.get("fast_table") and t["id"] in cache and cache[t["id"]].rec is t["fast_table"]
            ]
            metrics["fast_tables_suspended"] += sum(x.state == "suspended" for x in runtimes)
            table_times = [ms for rt in runtimes for ms in list(rt.table_ms)]
            if table_times:
                metrics["fast_table_latency_seconds"] = sorted(table_times)[len(table_times) // 2] / 1000
        metrics["engine_queue_waiting"] = self.queue_waiting()
        prompt = self.tokens.collect()[0].samples[0].value
        cached = self.cached.collect()[0].samples[0].value
        metrics["prefix_cache_hit_ratio"] = cached / prompt if prompt else 0
        totals = {
            sample.labels["feature"]: sample.value
            for sample in self.features.collect()[0].samples
            if sample.name.endswith("_total")
        }
        asked = sum(sample.value for sample in self.questions.collect()[0].samples if sample.name.endswith("_total"))
        metrics["abstention_ratio"] = totals.get("abstained", 0) / asked if asked else 0
        eligible = totals.get("abstention", 0)
        metrics["abstention_eligible_ratio"] = totals.get("abstained", 0) / eligible if eligible else 0
        for name, value in metrics.items():
            family = CounterMetricFamily if name.endswith("_total") else GaugeMetricFamily
            yield family("decisio_" + name, name.replace("_", " "), value=value)

    def exposition(self):
        result = generate_latest(self.registry)
        if self.systemone is not None:
            result += self.systemone.metrics_text(task_labels=self.task_labels).encode()
        if self.vllm and getattr(self.engine, "llm", None) is not None:

            class Vllm:
                def collect(self):
                    return (m for m in REGISTRY.collect() if m.name.startswith("vllm:"))

            result += generate_latest(Vllm())
        return result

    def summary(self):
        cutoff = time.monotonic() - WINDOW_SECONDS
        with self.lock:
            recent = [r for r in self.window if r[0] >= cutoff]
        latency = sorted(r[1] for r in recent)
        features = Counts()
        for row in recent:
            features.update(row[2])
        tokens = sum(r[3] for r in recent)
        cached = sum(r[4] for r in recent)
        return {
            "window_seconds": WINDOW_SECONDS,
            "requests": len(recent),
            "latency_seconds": {
                f"p{p}": latency[round((len(latency) - 1) * p / 100)] if latency else None for p in (50, 95, 99)
            },
            "feature_answers": dict(features),
            "prefix_cache_hit_ratio": cached / tokens if tokens else None,
            "engine_alive": not (self.health and self.health.dead),
            "engine_queue_waiting": self.queue_waiting(),
            "hardware": {
                s.name + (":" + s.labels["gpu"] if "gpu" in s.labels else ""): s.value
                for m in self.hardware.collect()
                for s in m.samples
            },
        }

    def record(self, endpoint, status, elapsed, data):
        route = data.get("route", "none")
        features = data.get("features", {})
        questions = data.get("questions", {})
        if self.enabled:
            self.requests.labels(endpoint, route, str(status)).inc()
            self.latency.labels(endpoint, route).observe(elapsed)
            if status >= 400:
                self.errors.labels(data.get("error", "validation" if status < 500 else "server")).inc()
            for kind, count in questions.items():
                self.questions.labels(kind).inc(count)
            if questions:
                self.request_questions.observe(sum(questions.values()))
            for feature, count in features.items():
                if count:
                    self.features.labels(feature).inc(count)
            teach = data.get("teach") or {}
            for outcome, count in (teach.get("calibration") or {}).items():
                if count and outcome in TEACH_OUTCOMES and teach.get("route") in ROUTES:
                    self.teach.labels(teach["route"], outcome).inc(count)
            if teach.get("route") in ROUTES and teach.get("residual_head"):
                self.teach_head.labels(teach["route"]).inc(int(teach["residual_head"]))
            reg = data.get("teach_registration") or {}
            if status < 400 and reg.get("route") in ROUTES and reg.get("calibration") in TEACH_OUTCOMES:
                self.teach_registrations.labels(reg["route"], reg["calibration"]).inc()
                if "residual_head" in reg:
                    self.teach_head_registrations.labels(reg["route"], str(bool(reg["residual_head"])).lower()).inc()
            ab = data.get("abstention") or {}
            if ab.get("route") in ROUTES and ab.get("answered"):
                did = int(ab.get("abstained") or 0)
                if did:
                    self.abstention_answers.labels(ab["route"], "true").inc(did)
                if ab["answered"] - did:
                    self.abstention_answers.labels(ab["route"], "false").inc(ab["answered"] - did)
            areg = data.get("abstention_registration") or {}
            if status < 400 and areg.get("route") in ROUTES:
                self.abstention_registrations.labels(areg["route"], str(bool(areg.get("applied"))).lower()).inc()
            for reason, count in data.get("certificates", {}).items():
                self.certificates.labels(str(reason == "certified").lower(), reason).inc(count)
            if data.get("adapter"):
                self.adapters.labels(data["adapter"]).inc(sum(questions.values()))
            for stage, seconds in data.get("stages", {}).items():
                self.stage.labels(stage).observe(seconds)
            if "wait" in data.get("stages", {}):
                self.engine_wait.observe(data["stages"]["wait"])
            if questions and "first_answer_seconds" in data:
                self.first_answer.labels(endpoint, route).observe(data["first_answer_seconds"])
            tokens, cached = data.get("prompt_tokens", 0), data.get("cached_tokens", 0)
            self.tokens.inc(tokens)
            self.cached.inc(cached)
            if "images" in data:
                self.images.observe(data["images"])
                if data["images"]:
                    self.image_load.observe(data["image_load_seconds"])
            if kind := data.get("registration"):
                self.registrations.labels(kind, "success" if status < 400 else "error").inc()
                self.registration_latency.labels(kind).observe(elapsed)
            if questions:
                with self.lock:
                    self.window.append((time.monotonic(), elapsed, features, tokens, cached))
        if self.log_json:
            print(
                json.dumps({"endpoint": endpoint, "route": route, "status": status, "server_seconds": elapsed, **data}),
                flush=True,
            )


def answer_metadata(timing, out, kinds, image_count, image_load_seconds):
    """Only whitelisted scalar metadata; no strings copied from question or response text."""
    features = Counts(timing.get("features", {}))
    certificates = Counts()
    for answer in out["answers"].values():
        if "certified" in answer:
            reason = answer.get("certified_reason")
            certificates["certified" if answer["certified"] else reason if reason in REASONS else "other"] += 1

    for feature in ("thinking", "state_truncated", "header_limited"):
        if feature in out:
            features[feature] += len(kinds)
    return {
        "route": timing["route"],
        "questions": dict(Counts(k for k in kinds if isinstance(k, str) and k in KINDS)),
        "features": {k: v for k, v in features.items() if v},
        **(
            {
                "teach": {
                    "route": timing["teach"]["route"],
                    "calibration": dict(timing["teach"]["calibration"]),
                    "residual_head": int(timing["teach"].get("residual_head") or 0),
                }
            }
            if isinstance(timing.get("teach"), dict) and timing["teach"].get("calibration")
            else {}
        ),
        **(
            {
                "abstention": {
                    "route": timing["abstention"]["route"],
                    "answered": int(timing["abstention"]["answered"]),
                    "abstained": int(timing["abstention"].get("abstained") or 0),
                }
            }
            if isinstance(timing.get("abstention"), dict) and timing["abstention"].get("answered")
            else {}
        ),
        "certificates": dict(certificates),
        "stages": {k: v / 1000 for k, v in timing.get("stages", {}).items() if k in STAGES},
        "prompt_tokens": max(0, timing.get("prompt_tokens_total", timing.get("prompt_tokens_mean", 0) * len(kinds))),
        "cached_tokens": max(0, timing.get("cached_tokens_total", timing.get("cached_tokens_mean", 0) * len(kinds))),
        "images": image_count,
        "image_load_seconds": image_load_seconds,
        **({"batch": {k: timing["batch"][k] for k in ("requests", "rows")}} if timing.get("batch") else {}),
        **({"adapter": out["adapter"]} if out.get("adapter") else {}),
    }


class ObserveRequests:
    def __init__(self, app, monitoring):
        self.app, self.monitoring = app, monitoring

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        monitor = self.monitoring
        start = time.perf_counter()
        status = 500
        first_answer = None
        finished = None
        if monitor.enabled:
            monitor.in_flight.inc()

        async def observed(message):
            nonlocal status, first_answer, finished
            if message["type"] == "http.response.start":
                status = message["status"]
                first_answer = time.perf_counter() - start
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                finished = time.perf_counter() - start
                if monitor.enabled:
                    monitor.in_flight.dec()

        try:
            await self.app(scope, receive, observed)
        finally:
            if monitor.enabled and finished is None:
                monitor.in_flight.dec()
            endpoint = getattr(scope.get("route"), "path", "unmatched")
            data = scope.get("decisio_observation", {})
            if first_answer is not None and status < 400 and data.get("questions"):
                data["first_answer_seconds"] = first_answer
            if scope["method"] == "POST" and endpoint in (
                "/v1/tasks",
                "/v1/abstention/tasks",
                "/v1/tasks/{task_id}/certify",
            ):
                data["registration"] = "certify" if endpoint.endswith("/certify") else "teach"
            if status == 503:
                data["error"] = (
                    "engine_dead"
                    if monitor.health and monitor.health.dead
                    else (
                        "store_unavailable"
                        if endpoint.startswith(("/v1/tasks", "/v1/abstention/tasks"))
                        else "unavailable"
                    )
                )
            monitor.record(endpoint, status, finished if finished is not None else time.perf_counter() - start, data)


def add_monitoring_routes(app, monitor):
    from fastapi.responses import PlainTextResponse

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics():
        return PlainTextResponse(monitor.exposition(), media_type="text/plain; version=0.0.4")

    @app.get("/v1/metrics/summary")
    def summary():
        return monitor.summary()


def run_server(app, monitor, host, port, metrics_port):
    import uvicorn
    from fastapi import FastAPI

    if not monitor.enabled or metrics_port is None:
        uvicorn.run(app, host=host, port=port, log_level="warning")
        return

    # Bind before starting the main server so an occupied monitoring port fails startup.
    config = uvicorn.Config(
        FastAPI(docs_url=None, redoc_url=None, openapi_url=None), host=host, port=metrics_port, log_level="warning"
    )
    add_monitoring_routes(config.app, monitor)
    with config.bind_socket() as sock:
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            uvicorn.run(app, host=host, port=port, log_level="warning")
        finally:
            server.should_exit = True
            thread.join(timeout=5)
