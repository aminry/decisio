<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright contributors to the decisio project -->

# The command line

```bash
uv run python -m decisio.serve.vllm_engine [flags]
```

[`reference/flags.md`](reference/flags.md) is the complete table of the flags, their defaults and values, generated from the server's argument parser at release time; this page says what each base takes.

`--base` chooses the base model and brings its checkpoint at a pinned revision and its value for every setting marked "the base's" below; a flag given explicitly overrides it.
With a `--model` and no `--base`, the base is detected from the checkpoint's `config.json`. A checkpoint whose `model_type` no base serves, or whose `config.json` cannot be read, is refused with the supported bases named, because a base's classes, token ranges and temperatures are fitted for its own model; `--base <key>` with the same `--model` is the explicit way to serve it as that base's profile, if it is one. The CPU stand-in (`--backend hf`) is the exception: it takes any small model and uses the Qwen profile.
With neither, the vLLM server serves `gemma-4-31b`, the default base (the CPU stand-in and the MLX backend always name a checkpoint, and refuse to start without one).
`--base` also takes a decisio model repository, `owner/name[@revision]` or a directory holding its `decision_config.json`: the repository's weights are the checkpoint, its file names the base, and the server refuses to start if the file differs from the installed profile (`docs/running.md`, "Model repositories").
The served defaults need no other flag: every default below is what was measured, base by base (`EVAL_CARD.md` sections 1, 6.1 and 7.1).
`gemma-4-31b` is served from its FP8 repository, `tachara-ai/decisio-gemma-4-31b`, and `--model google/gemma-4-31B-it` serves Google's weights instead, quantized to FP8 when they load (vLLM's `fp8_per_tensor` online quantization, which `quantization="fp8"` redirects to), a setting of its profile; `--base gemma-4-31b-bf16` loads them at bf16, which did not leave room for a 32,768-token context on a 96 GB card (`EVAL_CARD.md` section 7; [`running.md`](running.md#the-31b-in-bf16)).
`gemma-4-31b-bf16` is the 31B in bf16, a second precision beside `gemma-4-31b`: it takes every value of the `gemma-4-31b` column below except `--served-name` (`decisio-gemma-4-31b-it-bf16-letters`) and the context ceiling (65,536), none of them measured at bf16 (its temperatures are the FP8 31B's, fitted on its reads), serves `google/gemma-4-31B-it` at its pinned revision with no quantization, and is chosen with `--base` only: a 31B checkpoint without `--base` is still the default 31B.
`qwen3.5-4b` is the small base (`Qwen/Qwen3.5-4B` at a pinned revision, bf16, vLLM server only).
It takes the `gemma-4-12b` prompt settings (system turn, header layout, template answer slot, summed label forms, yes/no as letters) with Qwen's own chat template, temperature 1.0 until its own fit, and a 32,768-token context ([`running.md`](running.md#the-small-bases)).
`gemma-4-12b-fp8` is the 12B in FP8, a second precision beside `gemma-4-12b` (bf16, the default and the one every 12B record is on; [`running.md`](running.md#the-12b-in-two-precisions)): it takes every value of the `gemma-4-12b` column below except `--served-name` (`decisio-gemma-4-12b-it-fp8-letters`), none of them measured on FP8 yet (its temperatures are the bf16 12B's until they are refitted), quantizes `google/gemma-4-12B-it` to FP8 when it loads, as the 31B's profile does, and loads a stored conversion (a `config.json` that declares FP8) as stored; `--backend mlx` refuses it, and `--base gemma-4-12b` refuses an FP8 checkpoint.
`--help` prints the same list with each flag's description.

## Every flag

Where the columns differ, the value is the base's.

### Model and engine

| Flag | `qwen3.6-35b-a3b` | `gemma-4-12b` | `gemma-4-31b` | What it does |
| --- | --- | --- | --- | --- |
| `--base` | | | the default | the base, or a decisio model repository (`owner/name[@revision]`, or a directory); without it, detected from `--model`, or the default if no `--model` either |
| `--model` | `Qwen/Qwen3.6-35B-A3B-FP8` | `google/gemma-4-12B-it` | `tachara-ai/decisio-gemma-4-31b` (its FP8 repository; `google/gemma-4-31B-it` serves Google's weights instead) | the checkpoint, a local directory or a Hugging Face repository id |
| `--revision` | `95a723d08a9490559dae23d0cff1d9466213d989` | `707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7` | `eaf1e4fa30a351ab87d07803ca60f1fa5606f882` (the repository's; `842da3794eaa0b77d5f08bae87a17459d91ff475` for `google/gemma-4-31B-it`) | the checkpoint's revision on the Hub; the pin applies whenever `--model` is the base's own repository |
| `--backend` | `vllm` | `vllm` | `vllm` | `vllm`, `mlx` for Apple silicon (`docs/running.md`), or `hf` for the CPU stand-in used in development. Give matching `--base` and `--model` values when serving a base's own checkpoint. |
| `--model-class` | `hidden-readout` | `hidden-readout` | `hidden-readout` | `hidden-readout`: decisio's text class that also returns the hidden state at the answer position, for the intent head; `text-only`: the same without it, and no head; `view`: a directory built by `decisio.serve.make_text_only`, loaded as it is, needing no plugin |
| `--mode` | `separate` | `separate` | `separate` | `separate`: one prompt per question, the state shared through the prefix cache; `packed`: questions packed into one pooling request (the compact layout only) |
| `--pack` | 16 | 16 | 16 | questions per pack in packed mode |
| `--engine` | `{"compilation_config": {"max_cudagraph_capture_size": 4096}}` | the same | the same | extra `LLM(...)` keyword arguments, as JSON |
| `--adapter` | none | none | none | `name=path` of a vLLM-format LoRA adapter; repeatable. A request uses it only when its body names it (`"adapter": "<name>"`). An adapter whose tensors are named for the other layout than the served class (`base_model.model.model.language_model.layers.` from a multimodal checkpoint, against `base_model.model.model.layers.` on a text-only base, or the reverse) is served from a mapped copy, made before the engine is built, with the tensor bytes unchanged; `/health` reports the mapping in `adapter_names`. An adapter in neither layout is refused at once, before the weights load |
| `--batch-invariant` | off | off | off | `on` or `off`: vLLM's batch-invariant kernels (`VLLM_BATCH_INVARIANT=1`, set before the engine starts). Without the flag a tuned repository's `defaults.batch_invariant` decides, then `VLLM_BATCH_INVARIANT`, then the default: off for every base. `on` opts in. Refused when the environment says the opposite of the flag. In `/health` and the serving-stack fingerprint (`docs/running.md`, "Batch invariance") |
| `--calculator` | `auto` | `auto` | `auto` | `auto` or `off`: exact arithmetic support. `auto` shows the calculator block (line values computed exactly, after the state) only to a model whose repository records the format it was trained with (`defaults.calculator`); a base records none, so it is off. `off`: never. In `/health` and the serving-stack fingerprint when on (`docs/calculator.md`) |
| `--calculator-reader` | `rules` | `rules` | `rules` | `rules` or `cascade`: how the calculator reads a state. `rules`, the default, is the rule reader; `cascade` adds a role tagger and precision gates and may show a block for states the rule reader does not read. Needs `--calculator-tagger`; applies only where the block is shown. Without this flag, `--calculator-tagger` and `--calculator-thresholds`, a tuned repository's `defaults.calculator_reader` decides; any of the three keeps it out. With `cascade`, in `/health` and the serving-stack fingerprint (`docs/calculator.md`, "The cascade reader") |
| `--calculator-tagger` | none | none | none | the cascade reader's tagger: a local directory (its `SHA256SUMS` is checked) or `owner/name@<full commit hash>` on the Hugging Face Hub, loaded once at start. Required with `--calculator-reader cascade`, refused without it |
| `--calculator-thresholds` | none | none | none | the cascade reader's thresholds: a JSON file with `role`, `link` and `flag` (and `band`). Without it the threshold rule is off, so a block is shown only where the rule reader agrees or the state's stated figures reproduce |
| `--calculator-device` | `auto` | `auto` | `auto` | where the cascade reader's tagger runs: `auto` is the serving card for the vLLM backend on CUDA, else the CPU; `cpu`, `cuda` or `mps` asks for one, and a device that is not there stops the start |
| `--calculator-dtype` | `float32` | `float32` | `float32` | the cascade reader's tagger precision: `float32` (what its thresholds are fitted on), or `float16` / `bfloat16`, which halve its memory and time on a GPU and may move a probability inside the margin band; needs `--calculator-reader cascade`; in the serving-stack fingerprint when not `float32` |
| `--emulate-precision-casts` | off | off | on (FP8) | `on`, `off` or `auto`: torch inductor's `emulate_precision_casts` (`TORCHINDUCTOR_EMULATE_PRECISION_CASTS=1`, set before the engine starts), which narrows the difference between two cold starts. `auto` is on for an FP8 base (the 12B FP8, the 31B served FP8, a tuned repository of either) and off for bf16. Refused when the environment says the opposite. In `/health` and the serving-stack fingerprint (`docs/running.md`, "Precision casts") |
| `--deterministic-compile` | off | off | off | `on` or `off`: a compile with no timed choices (`deterministic: true` and `combo_kernels: false` in the engine's inductor compile config, set before the engine starts; the environment variable `TORCHINDUCTOR_DETERMINISTIC=1` is set too). Off unless asked for: on the 12B it makes cold starts agree, on the 31B they agreed without it and turning it on changes answers. Refused when the environment says the opposite of the flag; a value for either key in `--engine` wins. In `/health` and the serving-stack fingerprint (`docs/running.md`, "Deterministic compile") |
| `--default-adapter` | none | none | none | the name of a loaded `--adapter` that answers a request naming none, at its own temperatures; `"adapter": "none"` asks for the base, another name gets that adapter. In `/health` and the serving-stack fingerprint (`docs/running.md`, "A default adapter") |
| `--adapter-temperatures` | none | none | none | `name=file` of a `decisio.adapter/1` file of that adapter's temperatures per question type (`choice`, `noul`, `score`) and, for choice, optionally per band of option count (`choice_bands`); repeatable. A request that names the adapter is served at them; a type the file does not list keeps the base's. It replaces the `decisio_adapter.json` beside the adapter's weights, which is read when the flag is not given. An unusable file, or a name `--adapter` did not load, is refused before the engine is built. `/health` reports them in `adapter_temperatures`, and the adapter's weights hash and temperatures are part of the serving-stack fingerprint ([running.md](running.md#lora-adapters)) |
| `--gpu-memory-utilization` | 0.9 (0.47 with `--image-model`) | 0.9 | 0.9 | the text engine's share of the card. With `--image-model` the two engines share the card, and the default is the measured pair's 0.47; a pair that cannot fit (over 1.0 together, or over 0.96 with a default in it) is refused at start, before either engine is loaded |
| `--max-model-len` | 32768 | the largest that fits the card, 32768 to 65536 | the largest that fits the card, 32768 to 98304 | the longest prompt in tokens. Without it the vLLM server on a Gemma base serves the largest multiple of 8192 that fits the card's KV cache, up to the base's ceiling and not below 32768; given, that length, refused above the ceiling. The Qwen base, `--image-model`, a second engine, `--engine-process separate` and the other backends stay at 32768 ([`running.md`](running.md#the-context-length)) |
| `--kv-cache-dtype` | `auto` | `auto` | `auto` | `auto` (the model's own) or `fp8`, which holds twice the tokens in the KV cache and changes the numerics: a certificate is made under one dtype and suspended under the other |
| `--allow-deep-gemm` | off | off | off | start even when `VLLM_USE_DEEP_GEMM` is set to something other than 0 |
| `--served-name` | `decisio-qwen3.6-35b-a3b-letters` | `decisio-gemma-4-12b-it-letters` | `decisio-gemma-4-31b-it-letters` | the name `GET /v1/models` lists |
| `--host`, `--port` | `127.0.0.1`, 8000 | the same | the same | the listen address; put a reverse proxy in front to expose it |

### The prompt

| Flag | `qwen3.6-35b-a3b` | `gemma-4-12b` | `gemma-4-31b` | What it does |
| --- | --- | --- | --- | --- |
| `--prompt-tail` | `spaced` | `spaced` | `spaced` | `spaced`: a blank line before and after the lettered options, then one line asking for the chosen option's letter alone; `compact`: the compact layout, for tasks registered under it |
| `--answer-slot` | `prefill` | `template` | `template` | where the label is read: after "Answer:" prefilled in the assistant turn, or at the chat template's own first assistant position |
| `--layout` | `plain` | `header` | `header` | `plain`: the state then the question; `header`: the request's questions are listed before the state, the default of the Gemma bases. Held at `plain` while tasks fitted under plain apply, or an adapter or tuned repository recorded no layout (`docs/running.md`, "The header layout"). A state cached for one set of questions is not reused for another under `header`; tasks and certificates are per layout. A request's `"layout"` chooses its own (`docs/api.md`) |
| `--flavor` | none | none | none | a named configuration of the Gemma bases: `calibrated` (calibrated probabilities), `commit` (commits yes/no answers outside the uncertain middle band) or `read-enhanced` (reads short requests twice). The server is named `Decisio-31b-<flavor>`, `Decisio-12b-<flavor>` or `Decisio-12b-fp8-<flavor>`, on the header layout; a flag you give wins and is recorded as an override (`docs/running.md`, "Flavors") |
| `--read-twice-under` | off | off | off | N counted input tokens (the header, the state and each question's text, as `usage.input_tokens` counts): a request read once of at most N has each question's user turn written twice. Never the default: it roughly doubles the input tokens of the requests it applies to, and `usage.input_tokens` counts both copies (`docs/running.md`, "Read twice"). Measured choice N = 2,000 |
| `--read-twice-max-questions` | none | none | none | with `--read-twice-under`: a request with more than R questions is read once; R comes from a timing run on your card |
| `--temperatures-file` | none | none | none | the base's temperatures per type and its choice bands from a `decisio.adapter/1` file (`adapter_temperatures fit`); a `--temperature-<type>` flag beats it, it beats a tuned repository's defaults |
| `--label-variants` | `single` | `summed` | `summed` | the tokens read per label: the one form the slot reads, or every single-token form summed |
| `--system-prompt` | off | on | on | a system turn before each question |
| `--noul-rendering` | `letters-keys` | `letters` | `letters` | how a yes/no question is asked: `letters-keys`, a two-option letter choice, the false side first, the sides named; `letters`, the same with each side shown as its description; `words`, read from the yes and no tokens |
| `--describe-options` | on | on | on | show an option that has a description as its description alone; `--no-describe-options` shows `key: description` |
| `--hide-index-keys` | on | on | on | never show enumerated keys (`option_0`, `option_1`, ...) |
| `--desnake-labels` | on | on | on | show bare snake_case labels as words |

### Temperatures and outputs

| Flag | `qwen3.6-35b-a3b` | `gemma-4-12b` | `gemma-4-31b` | What it does |
| --- | --- | --- | --- | --- |
| `--temperature` | 1.506 | 3.592 | 5.252 | the temperature on the text route's plain readout, `softmax(log p / T)`; 1 switches it off; never changes the most probable option |
| `--temperature-choice` | 1.370 | the global one | 4.672 | the temperature for choice questions |
| `--temperature-noul` | the global one | the global one | the global one | the temperature for yes/no questions |
| `--temperature-score` | the global one | the global one | the global one | the temperature for score questions |
| `--noul-commit`, `--no-noul-commit` | off | off | off | report an uncommitted yes/no probability at the band's edge (below); a tuned repository's `defaults` state their own setting, and either flag overrides it |
| `--think`, `--no-think` | off | off | off | think when unsure ([running.md](running.md#thinking-when-unsure)): a question below its type's threshold times `--think-factor` is read again after the served model has written up to `--think-budget` tokens; a request's `think` field decides for that request, a tuned repository's `defaults.think` turns it on, and `--no-think` turns that off |
| `--think-factor`, `--think-budget` | 1, 512 | 1, 512 | 1, 512 | the factor on the thresholds (choice 0.75, yes/no 0.92, score 0.70) and the most reasoning tokens per question; a tuned repository's defaults state their own |
| `--over-limit` | refuse | refuse | refuse | a state over the engine's prompt ceiling: `refuse` answers 422, `truncate` cuts the state to its start and answers (never certified; [running.md](running.md#states-over-the-limit)); a request's `over_limit` field decides for that request, and a tuned repository's `defaults` state their own setting |
| `--over-limit-tokens` | the context less 1 | the context less 1 | the context less 1 | the prompt ceiling a truncating server cuts to; on the MLX and HF builds the default is `--max-model-len` less 1 |
| `--orders` | 1 | 1 | 1 | 2: two-order averaging, each question also read in a second option order |
| `--branch-log` | none | none | none | a JSONL file for the two orders' disagreement per question |

### Several questions and padding

| Flag | `qwen3.6-35b-a3b` | `gemma-4-12b` | `gemma-4-31b` | What it does |
| --- | --- | --- | --- | --- |
| `--multi-question` | `sequential` | `sequential` | `warm` with the engine in the server's process, else `sequential` | how a request's questions are scored (below) |
| `--register-boundary` | not used (no registration needed) | `before` | `before` | when a single question on a new state registers its boundary for the next question: `after`, once the response is out; `before`, ahead of the question; `off`, never; `off` by default, and the other two refused, when `--engine` turns vLLM's prefix cache off (`docs/running.md`) |
| `--concurrency` | `serial` | `serial` | `serial` | `serial`: one request at a time through the engine, an answer a function of its request alone; `batched`: the requests waiting for the engine scored together in one call, more throughput under concurrent load (measured on the FP8 12B, new 1,000-token states, 8 and 16 clients; measure on your own traffic), an answer can move slightly with its traffic (`docs/running.md`, "Concurrency") |
| `--batch-max-requests` | 16 | 16 | 16 | with `--concurrency batched`, the most requests in one engine call |
| `--engine-process` | `in` (`separate` with an image engine) | `in` (`separate` with an image engine) | `in` | where vLLM's engine runs: `in`, the server's process; `separate`, a process of its own (vLLM's arrangement) (below) |
| `--pad-policy` | `always` | `always` | `always` | `always`: pad every state; `shared`: pad only requests with more than one question; `row`: pad a single-question request's whole row (below); `none`: never pad (the default with `--backend mlx`) |
| `--pad-to` | `block` | `none` | `none` | what a state is padded to: the KV cache block, a token count, or nothing |
| `--pad-where` | `front` | `front` | `front` | where the padding goes: `front`, before the chat template; `user`, at the start of the user turn; `between`, between the state and the question |

### Tasks and abstention

| Flag | `qwen3.6-35b-a3b` | `gemma-4-12b` | `gemma-4-31b` | What it does |
| --- | --- | --- | --- | --- |
| `--tasks` | on | on | on | apply registered per-task calibration and intent heads (`POST /v1/tasks`) |
| `--tasks-file` | none | none | none | a JSON list of tasks to load at start, as `GET /v1/tasks?full=1` returns them |
| `--abstention` | on | on | on | apply registered abstention thresholds (`POST /v1/abstention/tasks`) |
| `--abstention-tasks` | none | none | none | a JSON list of abstention tasks to load at start |
| `--abstain-option` | none | none | none | offer this extra option (for example "can't tell") on requests that use imajev's extension, reported as `unknown_probability` and `abstained`; untrained |

### Images

| Flag | `qwen3.6-35b-a3b` | `gemma-4-12b` | `gemma-4-31b` | What it does |
| --- | --- | --- | --- | --- |
| `--image-model` | none | none | none | the full multimodal checkpoint, as a second engine serving only requests that carry images; measured with the Qwen base only |
| `--image-prompt` | placed | placed | placed | with `--image-model`: `placed` reads each image at its place and a question's own image in that question only, as on the Gemma bases; `legacy` (deprecated, removed in a later release) puts every image at the start of the turn, visible to every question, and marks every image response with `Deprecation` and `Warning` headers |
| `--images` | `off` | `off` | `off` | `on`: the engine that reads text reads pictures too, each at its place in the request (the Gemma bases and Qwen3.5-4B, on vLLM and on a Mac; [api.md](api.md#images-on-gemma-4---images-on)); the Qwen MoE base reads pictures with `--image-model` instead |
| `--image-budget` | | 560 | 280 | with `--images on`: the soft tokens one image may take, 70, 140, 280, 560 or 1120 (1120 is refused on the Gemma 12B); on Qwen3.5-4B ({DEFAULT} unless set) it is the most tokens a picture may take, as the processor's upper pixel bound (budget x 1,024 pixels), and a small picture is not enlarged |
| `--vision-weights` | | none | none | `--backend mlx --images on`: the base's vision add-on (a folder holding `vision.safetensors` and `vision_config.json`) for a conversion without vision weights; without it the add-on is downloaded once at the revision this release pins (Qwen3.5-4B's is in `tachara-ai/Decisio-mini-4b-v1-mlx8-calibrated`) |
| `--max-images` | 128 | 128 | 128 | the most images one request may carry: with `--image-model`, 128 unless set (128 images of 512 by 512 pixels fill the context, so for photos the context ends a request; lower it to save multimodal profiling memory at start-up, raise it for smaller images); with `--images on` (every base that has it, Qwen3.5-4B included), 16 unless set |
| `--image-gpu-memory-utilization` | 0.49 | 0.49 | 0.49 | the image engine's share of the card, beside the text engine's 0.47; a pair with a default in it may total at most 0.96, a pair given in full at most 1.0 |
| `--one-engine` | off | off | off | load only the image engine and serve text requests on it too, for a card that cannot hold both; changes the text route's class |

### The Mac (`--backend mlx`)

| Flag | Default | What it does |
| --- | --- | --- |
| `--prefix-cache-mb` | the base's: 2048 (Qwen and `gemma-4-31b`), 7400 (`gemma-4-12b`) | the cross-request prefix cache's budget in MiB (2^20 bytes); 0 turns it off |
| `--mlx-memory-limit-gb` | what the base needs, at most two thirds of the Mac's memory | the MLX memory limit in GiB; 0 leaves MLX's own (about 80 percent of the memory); a base that does not fit is refused ([Memory on a Mac](running.md#memory-on-a-mac)) |
| `--mlx-cache-limit-gb` | 2 | the MLX cache limit in GiB: freed buffers kept for reuse |
| `--tokenizer` | `Qwen/Qwen3.6-35B-A3B-FP8` | the tokenizer the prompts are built with, so they are the vLLM path's byte for byte |

### Verification

| Flag | Default | What it does |
| --- | --- | --- |
| `--debug-readout` | off | honour the `x-decisio-debug` request header (the raw readout in the response); for reads and diagnostics, not for latency measurement or production (about 130 ms more per single-question request on a 12B) |

## What the behaviour flags do

### Several questions in one request (`--multi-question`)

With `sequential`, the served default, a request with several questions first prefills the state once, then scores each question in its own engine call, reading the state from the prefix cache, so every answer equals the same question sent alone.
With `warm`, for bulk scoring, the questions are scored in one batch after the same prefill: faster (four questions on a new state take about half the time of `sequential` on the Qwen base and about two thirds on the Gemma bases), but a batched answer differs from the same question sent alone, and when two options are close the choice can change (`EVAL_CARD.md` section 4).
With the engine in its own process (`--engine-process separate`) a warm answer can also move between repeats, because that process does not always put a request's questions in one engine step (vllm-project/vllm#59764); with the engine in the server's process (`--engine-process in`) an identical four-question warm request repeated exactly on a server that had answered it before (272 of 272 requests, 5 repeats each, vLLM 0.30.0); a single-question request repeated on such a server can differ slightly (5 of 200 requests, up to 0.031, on vLLM 0.30.0 and 0.31.0 alike; `EVAL_CARD.md` sections 4 and 7.5).
`--engine-process` resolves to `in` for a single-engine server and to `separate` when a second engine is configured (`--image-model`, `--one-engine`), with which `in` is refused; an explicit choice is honoured, and the server prints the arrangement and why at start-up and reports it in `/health` as `engine_process`.
On the Gemma 4 31B base `warm` is the default when the engine runs in the server's process: against `sequential` it changed no choice on the suite, JevBench and the travel requests, by at most 0.0073 in a probability (`runs/2026-10-05_engine-death-gates/`); the other bases keep `sequential`.
With `batch`, every question goes in one engine call that prefills the state itself, with no warm-up.
Measurements: `EVAL_CARD.md` section 4, `runs/2026-10-02_multi-question-and-rendering/`, and the README's example request in `runs/2026-10-01_docker-first-gpu-start/repeat_variability/`.

### Row padding (`--pad-policy row`)

By default every state is padded to end on the KV cache block, so a single question on a state the server has not seen is prefilled in two engine steps, the state and then the question.
With `row`, a single-question request is padded so that its whole row, state and question, ends on the block boundary, and vLLM prefills it in one engine step; requests with several questions are padded as by default.
A request of a task with a context is padded so that the context ends on the block, under `row` as under the default, since every request of the task then shares the context's blocks ([tasks.md](tasks.md#the-context-in-the-prefix-cache)).
It is faster on a new state, and accuracy and calibration stayed within noise on the suite, JevBench, the four Decision Index benchmarks and the intent heads.
Its cost is repeatability: a repeated identical request can move slightly on long prompts, where the default padding returns the same probabilities every time, so it is off by default.
The demos ran with it (`docs/demos/README.md`).
Measurements: `runs/2026-10-02_pad-policy-row/`; not measured on the Gemma base.

### Determinism

**Qwen base.** On a running server a question returns the same probabilities every time, alone or among other questions: each question is scored in its own engine call.
Across server restarts, single-question answers have matched an earlier record on the whole suite in most starts measured, and moved slightly without changing a choice in the others.
**Gemma 4 31B (the default) and Gemma 4 12B.** Neither repeats bit for bit: their logits come out in bf16 after the soft cap, and a state read for the first time and read again from the prefix cache can land a step apart; several questions in one request stay within the bound in the README's settings table.
For the 31B, on one machine, two fresh starts gave the same 200 single-question answers on all 200 items, but asking the same 200 again on the server that had just answered them changed 5 (largest 0.031, no top answer changed); on other machines the same requests differed from an earlier machine's record on every item (median 4.3e-3, largest 0.379, 4 top answers changed). So the 31B repeats exactly on a freshly started server on one machine, and nothing is promised across machines (`EVAL_CARD.md` section 7.5).
The 12B returns the same choice with probabilities that can move slightly (`EVAL_CARD.md` section 6.5).
Any change of rounding moves this model's answers, the batch, the padding or where a long row is split, so every bit-identity claim holds for a fixed configuration and request form.
Every claim here is for the default `--concurrency serial`; with `batched`, an answer also depends on the other requests scored in its engine call (`docs/running.md`, "Concurrency").
Measurements: `EVAL_CARD.md` sections 4 and 6.5.

### Committed yes/no answers (`--noul-commit`)

The rule commits a yes/no answer: a probability strictly between 0.20 and 0.80 is reported at the band's edge on its own side, 0.80 above 0.5 and 0.20 at or below it.
It is useful when a downstream scorer treats middle probabilities as no answer.
The answer never changes; its probability does, and calibration pays for it: log loss and ECE rise.
Measurements: `runs/2026-10-03_noul-commit/`.

### The compact layout (`--prompt-tail compact`)

The compact layout has no blank lines around the options and ends with "Answer with the letter only.".
Tasks registered under one layout are not applied under the other, so a task registered under the compact layout needs `--prompt-tail compact` or registering again.
Packed mode reads the compact layout only, and the image route keeps it.
