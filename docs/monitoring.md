<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright contributors to the decisio project -->

# Monitoring

A decisio server exposes Prometheus metrics at `GET /metrics` by default.
`--metrics off` turns off metrics and the summary.
`--metrics-port 9091` moves both endpoints to a separate port on the same host (for example, leave the API on port 8000).
The endpoints require no credentials.
Set `--metrics-task-labels off` to omit the individual task series when a server has many registered tasks.
The shared-store and aggregate certificate and feature metrics still appear.

## Metrics

The `route="none"` label means there was no selected text or image decision route, such as a monitoring, health or registration request, or a request refused before route selection.
The dashboard displays this route as `other`.

All times are seconds, and token and question counts are dimensionless.
Counters accumulate since the server started, unless described as gauges.
Histogram buckets are 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 15, 30, 60 and +Inf seconds.
Histograms have the usual `_bucket` (with the `le` label), `_count` and `_sum` series.
The Prometheus client also exports `_created` timestamps for its counters and histograms.

| Metric | Type | Labels | Meaning |
| --- | --- | --- | --- |
| `decisio_build_info` | gauge | version, base, engine, card, dtype, max_model_len | Value 1 identifying the served build and configuration. |
| `decisio_start_time_seconds` | gauge | | Unix time of monitoring startup. |
| `decisio_uptime_seconds` | gauge | | Elapsed time since monitoring startup. |
| `decisio_engine_alive` | gauge | | 1 while the engine is alive and 0 after a confirmed failure. |
| `decisio_engine_deaths_total` | counter | reason | Confirmed engine deaths, by `engine_flag`, `engine_error`, `probe_failed` or `other`. |
| `decisio_requests_total` | counter | endpoint, route, status | Completed HTTP requests by endpoint template, decision route (`text`, `image`, or `none`), and HTTP status. |
| `decisio_requests_in_flight` | gauge | | HTTP requests currently being handled. |
| `decisio_errors_total` | counter | reason | HTTP errors by `validation`, `over_limit`, `engine_dead`, `store_unavailable`, `unavailable` or `server`. |
| `decisio_server_seconds` | histogram | endpoint, route | HTTP request duration through sending the response. |
| `decisio_first_answer_seconds` | histogram | endpoint, route | Time until response headers for a successful answer request (the API sends all answers together). |
| `decisio_stage_seconds` | histogram | stage | The measured stages of an answer request. |
| `decisio_engine_queue_wait_seconds` | histogram | | Time an answer request waited to enter the engine. |
| `decisio_engine_queue_waiting` | gauge | | Requests waiting to enter the engine when its queue length is exposed. |
| `decisio_requests_per_batch` | histogram | | Requests taken together by the engine's batch scheduler. |
| `decisio_rows_per_batch` | histogram | | Question rows submitted together by the batch scheduler. |
| `decisio_questions_total` | counter | type | Questions answered by type (`noul`, `choice`, `score`, `box`). |
| `decisio_questions_per_request` | histogram | | Questions answered per successful decision request. |
| `decisio_prompt_tokens_total` | counter | | Prompt tokens reported by the engine. |
| `decisio_cached_tokens_total` | counter | | Prompt tokens reported as cached by the engine. |
| `decisio_prefix_cache_hit_ratio` | gauge | | Cached divided by prompt tokens since start (0 until there are tokens). |
| `decisio_images_per_request` | histogram | | Loaded images per decision request. |
| `decisio_image_load_seconds` | histogram | | Time spent loading and checking image data. |
| `decisio_image_budget` | gauge | | Maximum images per request. |
| `decisio_image_budget_tokens` | gauge | | Image token budget when the engine exposes it. |
| `decisio_states_truncated_total` | counter | | Requests whose state was shortened. |
| `decisio_header_limited_total` | counter | | Requests whose question header was shortened. |
| `decisio_header_refused_total` | counter | | Requests refused because their question header exceeded the limit. |
| `decisio_header_rereads_total` | counter | | Requests that reread a state with different headers. |
| `decisio_feature_answers_total` | counter | feature | Answers using a feature, including teach, intent head, dynamic options, context, abstention, table answered, table deferred, table explored, calculator, thinking, header layout, state truncation and header limiting. |
| `decisio_abstention_ratio` | gauge | | Share of answered questions that abstained. |
| `decisio_abstention_eligible_ratio` | gauge | | Share of questions with an abstention option that abstained. |
| `decisio_abstention_answers_total` | counter | route, abstained | Questions answered through an abstention task, by route (`text` or `image`) and by whether they abstained ([tasks.md](tasks.md#abstention-on-image-requests)). |
| `decisio_abstention_registrations_total` | counter | route, applied | Successful abstention task registrations, by route and by whether the threshold was kept (`true`) or not (`false`). |
| `decisio_certificate_answers_total` | counter | certified, reason | Answers reporting a certificate, by whether it certified and reason (`certified`, the reasons in [the API](api.md), or `other`). |
| `decisio_certificates_suspended` | gauge | | Registered certificates currently suspended. |
| `decisio_registrations_total` | counter | kind, outcome | Teach and certify attempts by `success` or `error`. |
| `decisio_teach_answers_total` | counter | route, calibration | Answers through a registered task, by route (`text` or `image`) and by what its calibration did: `applied`, `gate_kept_base` (an image task whose no-harm gate kept the model's confidence) or `not_applied`. |
| `decisio_teach_registrations_total` | counter | route, calibration | Successful task registrations from examples, by route and by the same calibration outcome. |
| `decisio_teach_residual_head_answers_total` | counter | route | Answers served with a task's residual head, by route ([tasks.md](tasks.md#the-residual-head)). |
| `decisio_teach_residual_head_registrations_total` | counter | route, applied | Successful task registrations from examples, by route and by whether the residual head was kept (`true`) or not (`false`). |
| `decisio_registration_seconds` | histogram | kind | Duration of those attempts. |
| `decisio_adapter_answers_total` | counter | adapter | Answers using a named loaded adapter. |
| `decisio_fast_tables_suspended` | gauge | | Fixed and learning tables currently suspended. |
| `decisio_fast_table_latency_seconds` | gauge | | Median recent fixed-table read time when there are samples. |
| `decisio_learning_rows_logged` | gauge | | Rows logged by current learning tasks. |
| `decisio_learning_rows_dropped_total` | counter | | Rows dropped by the learning encoder queue. |
| `decisio_learning_refits_total` | counter | | Refits by the learning worker. |
| `decisio_learning_tables_certified` | gauge | | Learning tasks currently serving a live table. |

Stage labels are `prepare`, `wait`, `warm`, `questions`, `engine`, `readout`, `task`, `head`, `context`, `think`, `calculator` and `box`.
A stage appears when the engine or serving path measures it.
Stages can overlap (for example the engine time contains the engine's readout), so their durations should not be added together.
The question count buckets are 1, 2, 5, 10, 30, 50, 100 and 300.
The image count buckets are 0, 1, 2, 4, 8, 16 and 32.
The batch request count buckets are 1, 2, 4, 8, 16, 32 and 64.
The batch row count buckets are 1, 2, 5, 10, 30, 64, 128 and 256.

### Certified tasks and the shared store

Each of the following metrics has a `task` label unless otherwise specified.

| Metric | Type | Meaning |
| --- | --- | --- |
| `decisio_task_state` | gauge | One series for each `state` (`ok`, `traffic_changed`, `suspended`), set to 1 for the current state. |
| `decisio_task_answers_total` | counter | Monitored answers. |
| `decisio_task_certified_answers_total` | counter | Monitored certified answers. |
| `decisio_task_mix_alerts_total` | counter | Answer mix alerts. |
| `decisio_task_window_answers` | gauge | Answers in the current mix window. |
| `decisio_task_mix_line` | gauge | Alert threshold for the mix distance. |
| `decisio_task_mix_distance` | gauge | Total variation distance from the registration mix, when available. |
| `decisio_task_confidence_statistic` | gauge | Confidence drift statistic. |
| `decisio_task_confidence_limit` | gauge | Confidence drift alarm threshold. |
| `decisio_task_confidence_alerts_total` | counter | Confidence alerts. |
| `decisio_task_store_ok` | gauge | Shared store reachable (1) or unreachable (0), without task label. |
| `decisio_task_store_last_sync_age_seconds` | gauge | Time since last sync, or -1 before the first, without task label. |
| `decisio_task_store_manifest_version` | gauge | Replica's current manifest version, without task label. |

### vLLM

`--vllm-metrics on` enables vLLM 0.31.0's statistics and returns its native `vllm:` metric families from the in-memory Prometheus registry.
`--vllm-metrics off` disables those statistics; `--metrics off` disables them too.
The statistics include the scheduler and cache counts, token throughput and engine timings described in [vLLM's metrics reference](https://docs.vllm.ai/en/v0.31.0/usage/metrics/).
The primary engine's frontend receives scheduler statistics with both an in-process and a separate engine core.
Tensor-parallel ranks together form one engine from the frontend's perspective, so the exported engine statistics are aggregate.
A second image engine does not register its own vLLM metrics because vLLM 0.31.0 replaces the previous engine's registry entries when it constructs a new statistics logger.
GPU metrics are sampled for each physical device visible to NVML independently of vLLM's engine statistics.

### Hardware and process

Hardware readings are sampled on a scrape and cached for two seconds.
A field that the device cannot report is omitted.

| Metric | Type | Labels | Meaning |
| --- | --- | --- | --- |
| `decisio_gpu_utilization_ratio` | gauge | gpu | GPU busy fraction (0 to 1). |
| `decisio_gpu_memory_used_bytes` | gauge | gpu | Used device memory. |
| `decisio_gpu_memory_total_bytes` | gauge | gpu | Total device memory. |
| `decisio_gpu_temperature_celsius` | gauge | gpu | Device temperature. |
| `decisio_gpu_power_watts` | gauge | gpu | Power draw. |
| `decisio_gpu_power_limit_watts` | gauge | gpu | Power management limit. |
| `decisio_gpu_sm_clock_hertz` | gauge | gpu | SM clock rate. |
| `decisio_gpu_memory_clock_hertz` | gauge | gpu | Memory clock rate. |
| `decisio_gpu_throttle_reasons` | gauge | gpu | NVML clock throttle bit mask. |
| `decisio_gpu_throttled` | gauge | gpu | Power or thermal throttling active (1). |
| `decisio_gpu_ecc_corrected_errors_total` | counter | gpu | Volatile corrected ECC errors. |
| `decisio_gpu_ecc_uncorrected_errors_total` | counter | gpu | Volatile uncorrected ECC errors. |
| `decisio_process_threads` | gauge | | Server process threads. |
| `decisio_process_resident_memory_bytes` | gauge | | Server process RSS (Mac). |
| `decisio_process_open_fds` | gauge | | Server process open file descriptors (Mac). |
| `decisio_process_cpu_seconds_total` | counter | | Server process CPU time (Mac). |
| `decisio_mlx_physical_footprint_bytes` | gauge | | Process physical footprint on macOS. |
| `decisio_mlx_active_memory_bytes` | gauge | | Active Metal allocations. |
| `decisio_mlx_cache_memory_bytes` | gauge | | MLX's cache of freed buffers. |
| `decisio_mlx_peak_memory_bytes` | gauge | | Peak active Metal allocations. |
| `decisio_unified_memory_total_bytes` | gauge | | Mac's total unified memory. |
| `decisio_unified_memory_available_bytes` | gauge | | Mac's available unified memory. |
| `decisio_unified_memory_pressure_ratio` | gauge | | Fraction of unified memory unavailable. |
| `decisio_unified_memory_pressure_level` | gauge | | macOS pressure level (1 normal, 2 warning, 4 critical). |

Linux also exports the Prometheus Python process collector's `process_cpu_seconds_total`, `process_resident_memory_bytes`, `process_virtual_memory_bytes`, `process_start_time_seconds`, `process_open_fds` and `process_max_fds`.
No NVML or MLX series appear when neither backend is in use.

## Quick summary

`GET /v1/metrics/summary` returns JSON for the latest five minutes, limited to the 10,000 most recent decision requests.
A field can be null until data is available.
A response may look like this.

```json
{
  "window_seconds": 300,
  "requests": 100,
  "latency_seconds": {"p50": 0.045, "p95": 0.090, "p99": 0.110},
  "feature_answers": {"teach": 30, "intent_head": 12},
  "prefix_cache_hit_ratio": 0.83,
  "engine_alive": true,
  "engine_queue_waiting": 0,
  "hardware": {"decisio_process_threads": 20, "decisio_gpu_temperature_celsius:0": 54}
}
```

## Request log

`--log-format json` emits one compact JSON record for each HTTP request in addition to startup and diagnostic output.
The default is `--log-format text`.
The record includes only the route template, HTTP status, timing, counts of each question type, feature counts, cache token counts, adapter name (when used), batch sizes (when batched), and counts by certificate reason (when certified tasks answer).
Request text, states, options, answers, contexts and image bytes are excluded.

```json
{"endpoint":"/v1/systemone","status":200,"server_seconds":0.045,"route":"text","questions":{"choice":1},"features":{"teach":1},"certificates":{"certified":1},"stages":{"engine":0.041,"wait":0.001},"prompt_tokens":400,"cached_tokens":320,"images":0,"image_load_seconds":0.000001,"first_answer_seconds":0.044}
```

## Prometheus and Grafana

For a server started with `--metrics-port 9091`, configure Prometheus as follows.

```yaml
scrape_configs:
  - job_name: decisio
    scrape_interval: 15s
    static_configs:
      - targets: ['decisio:9091']
rule_files:
  - alerts.yml
```

Import the [Grafana dashboard](monitoring/grafana-decisio.json) and select your Prometheus data source.
The Feature answers since start panel shows cumulative counts and excludes the frequently counted `calculator_declined` series so other features are visible; the metric remains available for queries.
The shared store stat displays `Not configured` when the store metric is absent.
The [alert rules](monitoring/alerts.yml) cover engine failure, queue growth, cache pressure, GPU temperature and throttling, errors, certificate and table suspension and shared-store failure.
Adjust the alert thresholds to match your service's workload and hardware.
