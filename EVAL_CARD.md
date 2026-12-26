<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright contributors to the decisio project -->

# Evaluation card

What each base is, what it can do, how it measures, and what was fitted on what.
Sections 1 to 5 are the Qwen base (`--base qwen3.6-35b-a3b`); section 6 is the second base, Gemma 4 12B (`--base gemma-4-12b`); section 7 is the third, Gemma 4 31B (`--base gemma-4-31b`), the default; section 8 is the Decision Index's whole suite on all three, self-run and submitted; section 10 is images on the Gemma bases.
Every number is on the base's served settings as they were when it was measured and names the record it comes from; each run under `runs/` has a `manifest.json` with its configuration and harness versions and a `files.json` with every file's sha256.

## 1. The system measured

| Part | The Qwen base's served settings |
| --- | --- |
| Checkpoint | `Qwen/Qwen3.6-35B-A3B-FP8`, the official weights, untrained by us: no adapter, no fine-tuning |
| Provenance | Official checkpoint from Alibaba's Qwen team, at a pinned revision; no adapter or fine-tuning by us (revision `95a723d08a9490559dae23d0cff1d9466213d989`) |
| Engine | vLLM 0.30.0 with decisio's plugin: the official checkpoint under the hidden-readout class (the text model without its vision tower, plus the hidden state at the answer position); DeepGEMM off; front padding to the 1,056-token block; the questions of a request scored one engine call each after the state is prefilled once (`--multi-question sequential`); CUDA graphs up to 4,096 tokens; the engine in the server's process (`--engine-process in`, the default; the latency rows marked 585 W were measured with it, the other records with it in its own process unless they say so); float32 recurrent state; the suffix-staging patch series optional (latency only) |
| Readout | Letters: each question is one prompt, and its distribution is the softmax over the option letters' logits at the last position |
| Layout of the user turn | **Every figure in this card was measured with the plain layout** (the state, then the question), which every base was served with before the Gemma bases' default became the header layout (the request's questions listed before the state). That layout is not what these figures measure; the effect on the 31B and 12B is in `docs/running.md`, "The header layout". `--layout plain` serves the layout of these figures |
| Prompt | Since 2026-10-03, the spaced layout (`--prompt-tail spaced`): no system prompt; the question's instructions, a blank line, the lettered options, a blank line, and one closing line asking for the chosen option's letter alone (`decisio.readout.spaced`); a yes/no question asked as a two-option letter choice, the false side first, the sides named ("No: ...", "Yes: ...", `--noul-rendering letters-keys`). The image route keeps the compact layout (no blank lines, "Answer with the letter only.", yes/no in words) |
| Rendering rules | An option with a description is shown as its description alone, without its key (`--describe-options`; `--no-describe-options` shows `key: description`); enumerated keys (`option_0`, `option_1`, ...) are hidden either way; bare snake_case labels are shown as words; the answer keys are the request's own |
| Temperature | On the text route's plain readout (`softmax(log p / T)`): T = 1.370 for choice questions, T = 1.506 for yes/no and score questions (1.307 for all under the compact layout); a registered task's correction replaces it; never changes the chosen option |
| Tie-break | Among exactly tied options, the key that sorts first in Unicode code-point order |
| Intent head | Single engine: on every base with an in-process engine and one tensor-parallel rank, the hidden state is read in the question's own request; with a separate engine process or several tensor-parallel ranks, through reserved logit columns in extra requests |
| Image route | `--image-model`: the official checkpoint under the multimodal class as a second engine (0.49 of the card beside the text engine at 0.47), for requests that carry images; not tempered |
| Hardware | One NVIDIA RTX PRO 6000 Blackwell (96 GB) |
| Wire format | TypeSafe's System One (`POST /v1/systemone`), checked before every measurement by a serving check and the conformance checks |

## 2. Capabilities

- Question types: yes/no (`noul`), choice, and score (ordered levels, with an expected level and a confidence).
- Up to 255 options per question, each a key with an optional description.
- Any number of questions per request about one state (a string, an object or an array); the state is prefilled once and shared through the prefix cache, and each question is then scored in its own engine call, so its answer equals the same question sent alone.
  `--multi-question warm` scores them in one batch instead, for bulk scoring, where each answer depends on the batch (section 4).
- Task registration from labelled examples (`POST /v1/tasks`): per-task calibration from 10 examples (about 20 recommended; on Gemma 4 12B, from 50 examples, a temperature and a bias per option fitted together, always applied), an intent head on questions of 10 or more options with 2 examples of every option (kept only when cross-validation on the examples shows a gain), and a label review in the response that flags labels that look wrong (choice and yes/no tasks of 20 or more examples on Gemma 4 12B).
- An opt-in abstention threshold per task (`POST /v1/abstention/tasks`), on a declared or appended "can't tell" option.
- Image input: as many images per request as the context holds (up to `--max-images`, 128 by default) (PNG, JPEG or WebP, up to 20 MB each), as data URLs, multipart, or inside the state.
- Two-order averaging, opt-in (`--orders 2` or a request's `orders`), with the two orders' disagreement logged per question.
- Context: every record here was measured at 32,768 tokens per prompt. The Gemma bases serve the largest context that fits the card, up to 98,304 (31B) and 65,536 (12B); the Qwen base stays at 32,768 (`docs/running.md`, "The context length").

## 3. Numbers

| Measure | Result | Record |
| --- | --- | --- |
| JevBench, 231 published items, harness accuracy | easy 1.000 (48), standard 0.972 (72), hard 0.739 (111); every answer schema-valid (compact layout: hard 0.685) | `runs/2026-10-03_qiv-default/` `jevbench_qiv/*/summary.json` |
| JevBench, ECE / Brier per file | easy 0.014 / 0.001, standard 0.121 / 0.075, hard 0.043 / 0.367 (compact layout: 0.022 / 0.002, 0.157 / 0.112, 0.069 / 0.401) | `runs/2026-10-03_qiv-default/` `served_qiv.json` (the harness's own metric on the answers re-tempered to the served temperatures) |
| JevBench v1.5 open-set reading | choice 77.3; yes/no 13.7, 39% of yes/no answers between 0.20 and 0.80; score 57.2; I_open 49.4 (equal types) (compact layout: 78.3, -10.9 with 54% between, 60.6, 42.7) | `runs/2026-10-03_qiv-default/` `served_qiv.json` |
| JevBench latency, one request at a time | p50 47 to 60 ms, p95 49 to 106 ms by file | `.../summary.json` |
| Decision Index 0.2.1, BANKING77 (3,080) | macro-F1 0.746, accuracy 0.755, ECE 0.008 (compact layout: 0.731, 0.740, 0.042) | `runs/2026-10-03_qiv-default/` `di_qiv/di_report.json`, `served_qiv.json` |
| Decision Index 0.2.1, CLINC150+OOS (5,500) | macro-F1 0.822, accuracy 0.827, ECE 0.099 (compact layout: 0.814, 0.824, 0.170) | same |
| Decision Index 0.2.1, GPQA Diamond (196 scored) | accuracy 0.510, ECE 0.115 (compact layout: 0.490, 0.116) | same |
| Decision Index 0.2.1, MMLU-Pro (12,032) | accuracy 0.613, ECE 0.013 (compact layout: 0.609, 0.009) | same |
| 1,400-item suite, accuracy / ECE | BoolQ 0.860 / 0.092, BANKING77 0.747 / 0.055, ToxicChat 0.960 / 0.029, MMLU 0.873 / 0.057, SciFact 0.793 / 0.105, SciFact clarified 0.853 / 0.070, MMLU-Pro 0.613 / 0.061 (150) and 0.637 / 0.022 (350); pooled 0.770 / 0.033 (compact layout: pooled 0.762 / 0.020) | `runs/2026-10-03_qiv-default/` `served_qiv.json`, `capture_qiv.json.gz` |
| Intent heads from 10 labelled examples per intent | BANKING77 0.840 (150 test items), CLINC150 0.912 (100 test items), means of six draws (compact layout, same six draws: 0.849, 0.900) | `runs/2026-10-03_qiv-default/` `heads6.json`, `intents_*.json.gz` |
| Image input, ImajevBench v2.0-lite (254 labelled items) | 0.717 on all items, 0.791 on the 230 answerable; with "can't tell" offered 0.756 and 0.813 (5 of 24 unanswerable right, 2 false abstentions); p50 166 ms | `runs/2026-09-27_image-input/accuracy.json` |
| Latency, one question per request, state from the cache (0.8.1's served defaults, the engine in the server's process; one RTX PRO 6000 at 585 W, AMD Ryzen Threadripper 9960X) | 20.2 ms server time (median of 20) | `runs/2026-10-06_latency-585w/` |
| Latency, an intent question, state from the cache (engine in its own process; host CPU and power limit not recorded) | 46.5 ms server time, 126.8 ms with its head applied | `runs/2026-09-30_plugin-verification/manifest.json` (`latency.json.gz`) |
| Latency, one question, a state the server has never seen (0.8.1's served defaults, the engine in the server's process; one RTX PRO 6000 at 585 W, AMD Ryzen Threadripper 9960X) | 49.9 ms server time at 300 tokens, 50.0 at 1,000, 85.2 at 3,000 (median of 20); in the 2026-10-02 records the padding and a second engine step at the block boundary accounted for most of it above the forward's own 26 to 67 ms | `runs/2026-10-06_latency-585w/`; `runs/2026-10-02_multi-question-and-rendering/fresh_floor_cache_*.json` |
| Latency, four questions, a state never seen (0.8.1's served defaults, the engine in the server's process; one RTX PRO 6000 at 585 W, AMD Ryzen Threadripper 9960X) | 110.3 ms at 300 tokens, 109.5 at 1,000, 148.3 at 3,000; `--multi-question warm` 59.8, 60.8, 101.9; `--multi-question batch` 52.6, 53.7, 89.5 | `runs/2026-10-06_latency-585w/` |
| Latency, many questions per request (8,000-token state), `--multi-question warm` (batched) | 5.4 ms per question at 100 questions per request (5.4 ms with 20 such requests at once); 2.7 ms at 1,000 | `runs/2026-09-30_plugin-verification/bench_patched_on.json` |
| Latency, the engine in the server's process against its own process, paired on one host (AMD EPYC 7452; power limit not recorded) | in-process minus separate on the Qwen base: -3.8 ms on a cached question; -0.6, -6.4 and -16.9 ms for one question on new states of 300, 1,000 and 3,000 tokens; -18.5, -12.6 and -32.2 ms for four | `runs/2026-10-05_engine-death-gates/` |
| Latency, a second, different question on a 3,000-token state already read, paired with its first read (0.8.1's served defaults, the engine in the server's process; one RTX PRO 6000 at 585 W, AMD Ryzen Threadripper 9960X) | 23.5 ms against 85.1 ms for the first read; the state read from the cache on 20 of 20 states, with no boundary warm-up (the padding keeps the boundary) | `runs/2026-10-06_latency-585w/` |
| Cost per 1,000 decisions, at $1.50 per card-hour | $0.012 one question per request, one at a time; about $0.007 per further question in a request (about 17 ms each, the served default); with `--multi-question warm` $0.0022 at 100 questions per request under load and $0.0012 at 1,000 | same, and the latencies of 2026-10-02 (the engine in its own process; host CPU and power limit not recorded) |

ECE is over 10 equal-mass bins of the top probability; JevBench's ECE is its harness's own (10 equal-width bins).
The rows above give the measurements under both prompt layouts, each with its date.
The latency rows marked 585 W were measured under the served (spaced) layout; the other latency rows under the compact layout, which on one card in one session measured within 3 ms of the spaced one (+0.7 ms on a cached state, 0.0 to +0.5 ms for one question on a new state, +1.8 to +2.9 ms for four; `runs/2026-10-03_qiv-default/` `latency_*.json`).
The image route keeps the compact layout, so its row is unchanged.
The 2026-09-30 JevBench and Decision Index numbers were measured with the text-only view of the checkpoint, the 2026-10-02 ones with the served hidden-readout class; the two answer the 1,400-item suite bit-identically (`runs/2026-09-30_plugin-verification/suite_compare_H.txt`), and the served default of 2026-10-02 reproduced the 2026-09-30 JevBench answers exactly before the description rule was switched on (`runs/2026-10-02_multi-question-and-rendering/jevbench_default/`).
With `--temperature 1` every choice and every accuracy is the same; calibration changes, and with it the v1.5 yes/no and score values, which depend on the probabilities (`runs/2026-09-30_served-default`, arm `temperature_1`); T = 1 is a bit-exact no-op, so that arm's JevBench responses are byte for byte those of the untempered run recorded in `runs/2026-09-27_boards-baseline`.
None of these is a board number: JevBench's official score needs its sealed set, and a Decision Index value needs all 38 of its benchmarks, which section 8 runs.
Nothing was submitted to JevBench's board; the Decision Index runs of section 8 were self-run and submitted for review.
No output of Jev (TypeSafe's hosted model behind the System One API, which JevBench is named after) is in this repository; section 8 and `docs/comparison.md` quote its aggregate values from the public boards, whose files are kept in `runs/2026-10-05_comparison/snapshots/`.
The records keep the format and served names they were written with (before the project's rename); decisio reads both spellings (`decisio.names`).

## 4. What was fitted on what

| Component | Fitted or chosen on |
| --- | --- |
| Model weights | Nothing by us |
| Temperatures T = 1.506 and choice T = 1.370 | Minimum log loss on the served prompt's plain readouts of the private 1,400-item suite above (eight tasks; the choice T on its 800 choice items), each checked by 5-fold cross-validation; on no JevBench item, and on no result of a JevBench or Decision Index run (but 650 of the suite's items are also Decision Index questions: first bullet below) |
| The prompt (the spaced layout, yes/no as named letters) | Chosen after measuring it against the compact layout on the suite, JevBench 231, the four Decision Index benchmarks, conformance, latency and the intent heads, under a pre-registration amended once to retest the heads with six draws |
| Rendering rules | Index keys and de-snaking: selected, with no parameter fitted, on the Decision Index's BANKING77 and CLINC150+OOS rows; the description rule: chosen on 272 steps of a browser-agent demo (wrong "done" on CLICK steps 63 to 12 of 132) and gated against the earlier rendering on JevBench 231 (−0.43 points [−2.60, +1.30]) and the Decision Index's MMLU-Pro (−0.07 [−0.52, +0.37]) and GPQA Diamond (+3.54 [−1.01, +8.08]); each checked to change nothing on the suite |
| Tie-break | A rule; nothing fitted |
| Intent heads and calibration priors | Per task, on 10 labelled training examples per intent (BANKING77, CLINC150), three draws |
| JevBench v1.5 thresholds and weights | JevBench's published method, as written |

- **The temperature's fit set is the suite in section 3,** so the suite's ECE figures are in-sample; all 500 of its MMLU-Pro items and all 150 of its BANKING77 items (650 of the 1,400) are also questions in the Decision Index's public pools (4.2% of its MMLU-Pro and 4.9% of its BANKING77 questions): the same question text and the same options, with our own instruction sentence in place of the kit's. No JevBench item is in the suite. So the temperatures were fitted on readouts of questions the Decision Index also asks, never on a Decision Index result, and T can move ECE on those two benchmarks, never a choice.
- **The rendering rules were selected on the Decision Index's intent rows,** so the BANKING77 and CLINC150+OOS scores measure a configuration chosen on them.
- **The prompt was chosen with JevBench and the Decision Index among its gates,** so those numbers measure a configuration selected partly on them.
- **The intent heads' test items are also in the Decision Index's pools;** no head was registered during any Decision Index run.

Batch-forward finding: on this stack, questions scored in one batch are not the same forward pass as each scored alone.
Identical requests sent in one batch differed by up to 0.59 in a label probability (median 0.029) on 250 intent items, while the same requests sent one at a time agreed to 1.2e-7 (`runs/2026-09-30_plugin-verification/diag_same_row.json`, `diag_same_row_sequential.json`).
So the served default scores each question of a request in its own engine call after the shared prefill (`--multi-question sequential`).
With the questions batched (`--multi-question warm`) and vLLM's engine in a process of its own (`--engine-process separate`), their probabilities vary between repeats on one server: about 0.12 on the README's three-question example, while each of its questions sent alone was identical 30 of 30 times (`runs/2026-10-01_docker-first-gpu-start/repeat_variability/`); on 272 four-question requests from a browser-agent demo, 22 repeated exactly over 5 repeats and a choice changed on 52 (`runs/2026-10-05_engine-process/`; 31 requests moved on its operation question in `runs/2026-10-02_multi-question-and-rendering/`).
That variation comes from the separate engine process: it receives a batch's requests one at a time and starts an engine step with whatever has arrived, so a request's questions do not always share a step (vllm-project/vllm#59764).
With the engine in the server's process (`--engine-process in`), every question is added before the first step, and an identical batched request repeats exactly: 272 of 272 four-question requests, 5 repeats each, also with four concurrent clients sending different requests (vLLM 0.30.0, `runs/2026-10-05_engine-process/`).
A different test, 200 single-question requests asked again on a server that had just answered them, differed on 5 of them (vLLM 0.30.0 and 0.31.0 alike, section 7.5).
That is the default for a single-engine server: an engine fault ended the server with code 70 in both arrangements, and the in-process engine served as fast as the separate one under load with every answer unchanged (`runs/2026-10-05_engine-death-gates/`); a server with a second engine keeps it separate, since two vLLM engines in one process failed every request.
A batched answer is still not the same forward pass as the question sent alone: on those requests all 272 differ from each question sent alone on three of the four questions, by up to 0.39, and 11 to 25 choices change per question; scored against the demo's acceptable actions, accuracy batched against alone is +1.5 points [-1.1, +4.0] on the operation and -3.5 [-7.5, +0.0] on the click target.
The dependence is in vLLM 0.30.0's forward for this model whenever more than one sequence shares an engine step.
It appears in the bf16 checkpoint as in FP8, and with prefix caching off, the GDN prefill on Triton, CUDA graphs off and cuBLAS's deterministic workspace.
It disappears with one sequence per step, and it reproduces on stock vLLM with no decisio code: alone against a batch of two, up to 0.198 in log-probability (`batch_diagnosis/` in the same record); the same batch of two, repeated, differs by up to 0.168 with the engine in its own process and not at all with it in the server's process (0.145 and 0.0, the FP8 and bf16 checkpoints alike, `runs/2026-10-05_engine-process/`), while a lone prompt repeats exactly.
This model's answers move at that scale with any change of rounding, not only the batch: the same lone row prefilled in one step and split at the 1,056-token block boundary differs by up to 0.44 in a probability (median 0.068), so the bit-identity claims here hold for a fixed configuration and request form.
Scored one engine call each, every answer equals the question sent alone: 272 of 272 requests, 5 repeats each, max |dp| 0.
The cost is about 20 ms per further question instead of 3 to 6 batched (four questions on a new 300-token state: 110.3 ms against 59.8 with `--multi-question warm`; 585 W, `runs/2026-10-06_latency-585w/`).
Single-question requests are the same in every mode, bit for bit on the 1,400-item suite.
The issue is reported upstream (vllm-project/vllm#59764).
Across server restarts, single-question answers matched a record from two days earlier on all 1,400 suite items in 4 of 5 starts; the fifth moved 2 items by up to 0.0012, with no choice changed.
The engine's logits are bf16, and label probabilities recomputed from the hidden state match the engine's within 3e-8 only when rounded to bf16 (`diag_same_forward.json`).
The single-engine head therefore sends its three requests one at a time and recomputes in bf16, and its same-forward gate passes at 3.1e-8 (`same_forward.json`).
Every harness in `runs/` sends one single-question request at a time, a serving check bounded the effect of 16 extra questions in a batched request at 6.46e-2 with no change of choice (`gates.log`; with the questions scored one call each it is 0 by construction), and every bit-identity claim compares single-question requests under like request histories.

## 5. Limits

- One card per run and one run per configuration.
- JevBench's v1.5 reading covers 231 of the board's 904 open items, with no judge tier and no sealed half; its published items have been public since v1.2 and may be in any model's pretraining data.
- The Decision Index rows of sections 3, 6 and 7 were rebuilt with the kit for four benchmarks; their counts and the rows' sha256 match (`decisio.bench.di_rows`), but a partial rebuild cannot be checked against the whole suite's hash.
  Section 8's runs used the whole suite, rebuilt with the kit and matched against our recorded hashes.
- The ImajevBench record was made without the rendering rules and the key-order tie-break; 2 of its 254 items ended in exact ties that the harness rejected and are counted wrong.
- Latency is server-side on the card's localhost; cost is the card-hour price divided by measured throughput, with nothing else counted.
- Latency depends on the host and the card's power limit.
  The latency rows marked 585 W come from one RTX PRO 6000 Blackwell Workstation Edition whose power limit was 585 W (default 600 W), on an AMD Ryzen Threadripper 9960X host (`runs/2026-10-06_latency-585w/`).
  On the Gemma bases the limit held the clock back on 72 to 92% of the busy samples, one request at a time included, so a card at 600 W may read new states faster; on the Qwen base it did on 0 to 2%.
  A cached Qwen question depends on the CPU instead: 39.4 ms in-process on an AMD EPYC 7452 host, 18.5 ms on an AMD Ryzen 9 9950X and 20.2 ms on the Threadripper, the same card model and vLLM (`runs/2026-10-05_engine-death-gates/`, `runs/2026-10-06_latency-0.8.1/`).
  Latency rows not marked come from hosts whose CPU and power limit were not recorded.
- The per-item Decision Index records keep each request's id, the payload's sha256 and our response, not the item text (GPQA's authors ask that its items not be published in plain text).

## 6. The Gemma base

`--base gemma-4-12b` serves Gemma 4 12B behind the same routes and wire format; the README's "Choosing a base" compares the two bases.
Every number in this section comes from one session on one card (2026-10-04, `runs/2026-10-04_gemma-base/`), where the Qwen base was measured beside it on the same code, card and items.

### 6.1 The system measured

| Part | The Gemma base |
| --- | --- |
| Checkpoint | `google/gemma-4-12B-it` at revision `707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7`, bf16, the official weights, untrained by us |
| Provenance | Official checkpoint from Google, at a pinned revision; no adapter or fine-tuning by us |
| Engine | vLLM 0.30.0 with decisio's plugin: the checkpoint's encoder-free class `Gemma4UnifiedForConditionalGeneration`, served through its text path with every multimodal input off, under decisio's hidden-readout subclass (the hidden state at the answer position, written after the final-logit soft cap of 30); the TRITON_ATTN attention backend, which vLLM picks for the model's two head sizes; no padding; `--multi-question sequential` |
| Readout | Letters, as on the Qwen base, with every single-token form of each option letter (with a leading space, bare, and as a byte) summed into the letter's probability |
| Prompt | A system turn (`decisio.readout.system_prompt`), then the spaced layout, read at the chat template's own answer position; a yes/no question asked as a two-option letter choice, the false side first, each side shown as its description (`--noul-rendering letters`) |
| Temperature | T = 3.592 for every question type, on the plain readout; no separate choice temperature |
| Intent head | Single engine; the head takes its label log-probabilities from the engine's own readout of the question (by default the question's own request: a tap keeps the answer-position hidden state of that same forward pass, so a head question takes no extra request; a separate engine process or several tensor-parallel ranks read it through reserved logit columns instead, one more request per chunk of them), so a head is fitted and served on exactly the plain readout's probabilities |
| Hardware | One NVIDIA RTX PRO 6000 Blackwell (96 GB); the weights take 22.8 GiB, leaving 57.4 GiB for the KV cache at vLLM's 0.90 share |
| `/health` | The `profile` block quotes the base, the checkpoint and revision, the temperature per question type and the prompt; `cache_hit_unit` 64 and `hash_unit` 16: vLLM keeps this model's cache in groups of 16- and 64-token blocks, hashes prefixes every 16 tokens, and a hit must hold in every group, so hits come in 64-token steps |

The capabilities of section 2 apply, with these differences: several questions in one request return the same choice as each question sent alone, with probabilities within 0.035 rather than bit for bit (6.3); the image route was not measured with this base.

### 6.2 Numbers

| Measure | Result | Record |
| --- | --- | --- |
| JevBench, 231 published items, harness accuracy | easy 1.000 (48), standard 0.972 (72), hard 0.739 (111): 200 correct, as the Qwen base in the same session (0.0 points [-4.3, +4.3], paired) | `jevbench_gemma/*/summary.json`, `report.json` |
| JevBench, ECE per file | easy 0.023, standard 0.033, hard 0.085 | `jevbench_gemma/*/summary.json` |
| JevBench v1.5 open-set reading | choice 80.6; yes/no 49.0, 15% of yes/no answers between 0.20 and 0.80; score 63.7; I_open 64.4 (equal types), +15.0 [+7.0, +23.6] against the Qwen base, paired | `jevbench_gemma/v15.json`, `report.json` |
| JevBench latency, one request at a time | p50 23.5 to 28.1 ms by file | `jevbench_gemma/*/summary.json` |
| Decision Index 0.2.1, BANKING77 (3,080) | macro-F1 0.729, accuracy 0.741, ECE 0.042 | `di_gemma/di_report.json`, `report.json` |
| Decision Index 0.2.1, CLINC150+OOS (5,500) | macro-F1 0.871, accuracy 0.872, ECE 0.079 | same |
| Decision Index 0.2.1, GPQA Diamond (196 scored) | accuracy 0.378, ECE 0.165 (over the 198 rows) | same |
| Decision Index 0.2.1, MMLU-Pro (12,032) | accuracy 0.549, ECE 0.034 | same |
| 1,400-item suite, accuracy / ECE | BoolQ 0.873 / 0.061, BANKING77 0.747 / 0.059, ToxicChat 0.947 / 0.023, MMLU 0.827 / 0.084, SciFact 0.833 / 0.099, SciFact clarified 0.880 / 0.071, MMLU-Pro 0.547 / 0.101 (150) and 0.517 / 0.070 (350); pooled 0.735 / 0.029 | `capture_gemma.json.gz`, `report.json` |
| Intent heads from 10 labelled examples per intent | BANKING77 0.832 (plain readout 0.747), CLINC150 0.908 (0.850), means of six draws; registration 195 s and 441 s | `intents_gemma_*.json.gz`, `report.json` |
| Latency, one question, state from the cache (0.8.1's served defaults, the engine in the server's process; one RTX PRO 6000 at 585 W, AMD Ryzen Threadripper 9960X) | 24.8 ms server time (median of 20) | `runs/2026-10-06_latency-585w/` |
| Latency, one question, a state never seen (same; the boundary registered before the question) | 53.6 ms at 300 tokens, 109.3 at 1,000, 258.6 at 3,000; with `--register-boundary after` (not this base's default), 33.3, 90.3 and 237.1 with the queue idle (below) | same |
| Latency, four questions, a state never seen (same) | 123.3 ms at 300 tokens, 177.4 at 1,000, 336.8 at 3,000 | same |
| Latency, a second, different question on a 3,000-token state already read, paired with its first read (same) | 35.8 ms against 260.0 ms for the first read, the state read from the cache on 20 of 20 states | same |
| The boundary registration's cost on a new state, paired on the same states (same) | +16.1, +24.7 and +28.1 ms at 300, 1,000 and 3,000 tokens; the registered read differs from the fresh one by up to 0.113, and one choice of 60 changed (6.5) | same |
| The registration after the response (`--register-boundary after`; not this base's default, because one-question requests on new states sent back to back each waited behind the previous state's registration: 774 against about 390 ms at 3,000 tokens and 1.6 s against 0.8 at 6,000, our grid of 2026-10-09 on an AMD EPYC 9534 host at 600 W, confirmed directly under `after`, `before` and `off`: back to back, later requests 771 ms under `after` against 417 under `before` and 395 under `off` at 3,000 tokens, and 1,613 against 834 and 818 at 6,000, with no doubling when the client waits for the registrar), paired on the same states and card | first reads with the queue idle 33.3, 90.3 and 237.1 ms at 300, 1,000 and 3,000 tokens, against 56.7, 107.7 and 261.9 before the question and 34.4, 88.3 and 237.7 without registration; a different follow-up question on a 3,000-token state read the state from the cache on 20 of 20 at 0, 50, 200 and 1,000 ms after the answer, taking 267.1, 221.7, 69.8 and 49.7 ms (it waits for the warm-up); one client sending new states back to back saves 4.9 and 22.1 ms at 300 and 1,000 tokens and loses 36.5 ms at 3,000; at 32 and 64 clients 0.99 and 0.98 of the throughput before the question, p95 1.02 and 1.01 times; a first read against its repeat up to 0.031, no choice changed | `runs/2026-10-06_latency-585w/register_boundary.md` |

ECE is as in section 3; the suite's is the tie-robust version over 10 equal-mass bins.
The Qwen base measured in the same session reproduced its record in section 3: 200 correct on JevBench, I_open 49.4, suite 0.770 / 0.033, and its plain readouts chose the record's answer on 1,400 of 1,400 suite items (largest difference 1.1e-16).

### 6.3 Gates

Each claim above was gated before it was written, in a pre-registration fixed before the session:
- Conformance C2, C3 and C4 pass on the 1,400 items (C4 max |dp| 0).
- The intent head is exact: on the 250 intent items, read under like request histories, its label log-probabilities equal the log of the plain readout's probabilities bit for bit (250 of 250; `samelog_gemma.json`).
  The session's own check compared the exponential of those log-probabilities with the probabilities and read 5.55e-17, the rounding of that conversion (`sameforward_gemma.json`).
- Intent heads gain over the plain readout across six draws, +8.6 points on BANKING77 and +5.8 on CLINC150, and BANKING77's first draw, run twice, returned the same rows.
- Several questions in one request: on 272 four-question requests from a browser-agent demo, 5 repeats each, every request chose what each question chose alone; the largest probability difference was 0.035 (`travel_gemma.json.gz`).
- Prefix sharing: in four-question requests on states of 300, 1,000 and 3,000 tokens, questions 2 to 4 read at least the shared prefix minus 64 tokens from the cache (9 of 9; `cache_gemma.json`).
- The feature checks (question types and states, summed label forms, sequential scoring, two-order mode, task registration, abstention) pass (`features_gemma.json`).

### 6.4 What was fitted on what

| Component | Fitted or chosen on |
| --- | --- |
| Model weights | Nothing by us |
| Temperature T = 3.592 | Minimum log loss on this prompt's plain readouts of the private 1,400-item suite of section 3, with 5-fold cross-validation stratified by task, in an earlier session with token rows identical to these on JevBench's 231 items; recomputed on this session's readouts it is 3.608, and a separate choice temperature is not supported (out-of-fold log loss -0.0012 [-0.0051, +0.0029]; `temps_gemma_refit.json`) |
| Flavor temperatures (yes/no 4.84 bf16 and 4.72 FP8, score 7.85; `calibrated`, `commit`, `read-enhanced`, 12B only) | Minimum log loss on the plain readouts under the header layout, judged on calibration by question type. Yes/no: the same private 1,400-item suite, restricted to its 599 yes/no items that share no text with a public benchmark's test set (the one left out is a ToxicChat item; the suite's choice items overlap the Decision Index's pools as disclosed below, and no choice item was used), each precision on its own readouts, 5-fold cross-validation stratified by task (bf16 4.837, FP8 4.719; bootstrap 95% intervals [4.15, 5.39] and [4.12, 5.32]). Score: a private natural calibration split and a 500-item development set, scanned for shared text against the Decision Index's public pools and JevBench's 231 items (none found), since the suite has no score questions. Choice kept at 3.592 (3.52 fitted, flat out of fold). No JevBench item and no Decision Index result was used |
| The prompt (the system turn, the answer position, summed forms, yes/no as letters) | Chosen in an earlier session by ablation on the suite and JevBench 231, then tested in this session against the Qwen base's prompt on this model, its temperature fitted the same way (3.396): suite accuracy +0.14 points [-1.21, +1.43], JevBench hard tier +3.6 [-1.8, +9.0], suite ECE 0.041 against 0.029, JevBench choice ECE 0.074 against 0.064; level on accuracy, worse on calibration, so the system turn stays (`gemma_q.json`, `temps_gemma_q.json`) |
| Intent heads and calibration priors | Per task, on 10 labelled training examples per intent, six draws |

The disclosures of section 4 hold here too: the suite is the temperature's fit set, so its ECE figures are in-sample, the prompt was chosen with JevBench among its measurements, and T = 3.592 was fitted on readouts of the 650 suite questions that are also Decision Index questions (all 500 MMLU-Pro and all 150 BANKING77 items of the suite; section 4).

### 6.5 Reproducibility

Unlike the Qwen base, this base does not return the same probabilities bit for bit for a repeated question.
Its final logits are bf16 after the soft cap, so near the top they lie on a grid of 0.0625 to 0.125 (every one of 212 spacings between leading labels in this session's JevBench readouts is a multiple of 1/16), and a state read for the first time and the same state read from the prefix cache can land a step apart.
On 60 new ticket states of 300 to 3,000 tokens the two reads differed by up to 0.113 at the served temperature, and one choice of the 60 changed (585 W, `runs/2026-10-06_latency-585w/`); in an earlier session on 60 other states they differed by up to 0.066, with no choice changed (400 W, `runs/2026-10-06_latency-0.8.1/`).
In this section's own session, the JevBench answers read on first contact and asked again later had differed by up to 0.035, on 49 of 231 items. On the Qwen base and on the Gemma 4 31B base the two reads of the same JevBench answers were identical (vLLM 0.30.0); a different test, the 31B's second read of 200 single-question requests on a server that had just answered them, differed from the first on 5 of them (largest 0.031), on vLLM 0.30.0 and 0.31.0 alike (section 7.5). With `--register-boundary before` (this base's default) a single question's first read of a state also goes through the prefix cache, so a question asked again returns its first answer; with `--register-boundary after`, the first read is fresh and its boundary is registered after the response, so a question asked again can differ from its first answer by up to that bound (`docs/running.md`).
Between this session and an earlier one on another card of the same type, with the same prompts and temperature, the answers differed by up to 0.128, on 212 of 231 items; two near-tied choices changed, one of them from right to wrong (`repro.json`).
Several questions in one request stayed within 0.035 in their own measurement (6.3). That bound is for several questions against each question sent alone in one session; it is not a bound on a repeat after a restart.
Two freshly started servers did not always repeat each other: it depended on the box and on the request pattern.
On 2026-10-13, on one box (driver 590.48.01), the same 200 single-question requests on two fresh starts of this base differed on every item: median 3.1e-3, largest 0.060 on vLLM 0.30.0 (0.041 on 0.31.0), and one choice changed, an exact tie (top-two margin 0.000).
A second pass on one server differed from its first on 168 of 200 items (largest 0.014).
The two vLLM versions differed from each other on every item by no more than two starts of one version differ (0.056 against 0.060).
The same base on 2026-10-10 had repeated exactly across two starts in its own session, on another box; why the 2026-10-13 box's starts do not (box, driver, kernel path) was not found, and nothing here says how many boxes behave as which (measured by the maintainers on 2026-10-13; the record is not published).
On 2026-10-14, on a third box (driver 595.104.02, vLLM 0.30.0), two fresh starts answered the same 200 single-question requests equally on 200 of 200 (`runs/2026-10-14_s11-session/s10/`).
On that box and vLLM 0.31.0, two fresh starts in `--multi-question sequential` chose differently on 12 of 1,400, 3 of 231 and 7 of 1,088 questions of four-question requests, by up to 0.155, 0.104 and 0.172 in probability, while two warm starts were identical (`runs/2026-10-14_s11-session/W/summary.json`); that comparison changed the stack as well as the request pattern, so neither is named as the cause.
With the questions batched (`--multi-question warm`) and the engine in the server's process, a repeated request moves only as a single question does, between a state's first read and later reads from the prefix cache: on 272 four-question travel requests the first answer differed from the next four, which agreed, on 204, by up to 0.046, with one choice changed (`runs/2026-10-05_engine-process/`).

### 6.6 Limits

- One card and one session; the Qwen base's numbers beside it are from the same session.
- The Gemma base does not fit a 32 GB card on vLLM's defaults.
  Simulated on the 96 GB card with the engine's share cut to 28.8 GB (vLLM's 0.90 of 32 GB), it did not start at 32,768 or at 16,384 tokens of context: its 22.8 GiB of weights left no room for the KV cache.
  Its path to 32 GB machines is its MLX build (`--backend mlx`; the README's "Mac with MLX").
- The image route and `--pad-policy row` were not measured on this base; `--multi-question warm` only on the 272 travel requests of section 6.5.
- An option-count temperature (one that depends on a question's number of options, fitted on the suite only) was tested for this base on 2026-10-07 against a rule written before the run, and is not adopted: the out-of-fold log-loss gain was not wholly below zero (its upper end +0.0005); the temperatures of 6.4 stay as served (measured by the maintainers on 2026-10-07; the record is not published).
- The limits of section 5 on JevBench, the Decision Index rows and the board apply as written; nothing was submitted to JevBench's board, and the Decision Index's whole suite was self-run and submitted (section 8).

## 7. The Gemma 4 31B base

`--base gemma-4-31b` serves Gemma 4 31B behind the same routes and wire format, and it is what a vLLM server started with no flag serves (the default).
It is served from its FP8 repository, `tachara-ai/decisio-gemma-4-31b`, whose card states the check that its tensors equal the ones made by quantizing Google's weights on load; the numbers below were measured with that quantization on load.
Every number in this section comes from one session on one card (2026-10-04, `runs/2026-10-04_gemma-4-31b/`), a different session and card from sections 3 and 6, so its comparisons with the other bases are not paired.

### 7.1 The system measured

| Part | The Gemma 4 31B base |
| --- | --- |
| Checkpoint | `google/gemma-4-31B-it` at revision `842da3794eaa0b77d5f08bae87a17459d91ff475`, the official weights, untrained by us |
| Precision | Quantized to FP8 by vLLM 0.30.0 when it loads (`quantization="fp8"`, part of the base's profile); a pinned FP8 checkpoint replaces this when one exists |
| Engine | vLLM 0.30.0 with decisio's plugin: vLLM's `Gemma4ForCausalLM`, the text class of the `Gemma4ForConditionalGeneration` checkpoint, which loads the language model and leaves the vision tower out (`DecisioGemma4TextOnly`), and the same class returning the hidden state after the final-logit soft cap of 30 (`DecisioGemma4HiddenReadout`); no padding; `--multi-question sequential` |
| Prompt and readout | As the Gemma 4 12B base (section 6.1): a system turn, the spaced layout read at the chat template's own answer position, every single-token form of each option letter summed, yes/no as a two-option letter choice with each side shown as its description |
| Temperature | T = 4.672 for choice questions, T = 5.252 for yes/no and score questions, on the plain readout |
| Several questions | `--multi-question warm` with the engine in the server's process (`sequential` with the engine separate); its gate is in section 7.2 |
| Intent head | Single engine; the head takes its label log-probabilities from the engine's own readout of the question, as on the 12B; its reserved ids start at 210,000 |
| Hardware | One NVIDIA RTX PRO 6000 Blackwell (96 GB); the FP8 weights take 30.61 GiB, leaving 48.6 GiB for the KV cache at vLLM's 0.90 share (57,882 tokens) |
| `/health` | The `profile` block, with `quantization_on_load` "fp8"; `cache_hit_unit` 32 and `hash_unit` 16 |

The capabilities of section 2 apply; the image route was not measured with this base, and `--backend mlx` refuses it (the 31B's text route runs on a 64 GB Mac from its 6-bit MLX conversion for states up to 16,383 tokens, a different engine with its own gates: `docs/running.md`, `runs/2026-10-07_mlx-gemma-31b/`).

### 7.2 Numbers

| Measure | Result | Record |
| --- | --- | --- |
| JevBench, 231 published items, accuracy | easy 1.000 (48), standard 1.000 (72), hard 0.838 (111): 213 correct | `capture_g31.json.gz`, `jevbench_g31/` |
| JevBench, ECE per file (10 equal-width bins, at the served temperatures) | easy 0.020, standard 0.035, hard 0.091 | `capture_g31.json.gz` |
| JevBench v1.5 open-set reading | choice 86.3; yes/no 85.6, 1.4% of yes/no answers between 0.20 and 0.80; score 71.9; I_open 81.3 (equal types) | same |
| Decision Index 0.2.1, BANKING77 (3,080) | macro-F1 0.785, accuracy 0.792 | `di_g31/di_report.json` |
| Decision Index 0.2.1, CLINC150+OOS (5,500) | macro-F1 0.902, accuracy 0.901 | same |
| Decision Index 0.2.1, GPQA Diamond (196 scored) | accuracy 0.520 | same |
| Decision Index 0.2.1, MMLU-Pro (12,032) | accuracy 0.694 | same |
| 1,400-item suite, accuracy / ECE | BoolQ 0.887 / 0.096, BANKING77 0.787 / 0.078, ToxicChat 0.973 / 0.036, MMLU 0.887 / 0.064, SciFact 0.827 / 0.140, SciFact clarified 0.840 / 0.134, MMLU-Pro 0.627 / 0.095 (150) and 0.700 / 0.058 (350); pooled 0.799 / 0.054 | `capture_g31.json.gz`, `temps_g31.json` |
| Intent heads from 10 labelled examples per intent | BANKING77 0.844 (plain readout 0.787), CLINC150 0.970 (0.940), means of three draws; registration 308 s and 699 s | `intents_g31.json.gz` |
| Latency, one question, state from the cache (0.8.1's served defaults, the engine in the server's process; one RTX PRO 6000 at 585 W, AMD Ryzen Threadripper 9960X) | 31.7 ms server time (median of 20) | `runs/2026-10-06_latency-585w/` |
| Latency, one question, a state never seen (same; the boundary registered before the question) | 80.7 ms at 300 tokens, 160.1 at 1,000, 438.1 at 3,000 | same |
| Latency, four questions, a state never seen (same; `--multi-question warm`, the default) | 104.8 ms at 300 tokens, 184.9 at 1,000, 466.9 at 3,000; `--multi-question sequential` 170.1, 252.9, 537.6; `--multi-question batch` 84.5, 161.3, 825.5 | same |
| Latency, a second, different question on a 3,000-token state already read, paired with its first read (same) | 43.3 ms against 439.0 ms for the first read, the state read from the cache on 20 of 20 states | same |
| The boundary registration's cost on a new state, paired on the same states (same) | +20.6, +34.0 and +33.6 ms at 300, 1,000 and 3,000 tokens; the registered read and the fresh one identical (0.0) | same |
| The registration after the response (`--register-boundary after`; not this base's default), paired on the same states and card | first reads with the queue idle 52.0, 149.2 and 415.5 ms at 300, 1,000 and 3,000 tokens, against 78.6, 157.2 and 435.4 before the question; follow-ups read the state from the cache on 20 of 20 at every delay; under load, 0.61 and 0.74 of the throughput before the question at 32 and 64 clients, p95 1.69 and 1.62 times, and the cache kept fewer states (with states filling 1.3 times its reported pool, the 8 earliest evicted, where before kept all 8); so the default stays before | `runs/2026-10-06_latency-585w/register_boundary.md` |
| Several questions, `--multi-question warm` (the default) against `sequential`, engine in the server's process | no choice changed on the suite's 1,400 items or JevBench's 231 in a four-question form (accuracy 0.804 and 0.913 under both), nor on the 272 travel requests; the largest probability difference 0.0073 (travel), 0.0 on the others; warm repeated 272 of 272 | `runs/2026-10-05_engine-death-gates/` |

ECE is as in section 3; the suite's is the tie-robust version over 10 equal-mass bins.

### 7.3 Gates, and the decision

Measured in the session: conformance C2, C3 and C4 pass on the 1,400 items; on the 250 intent items the head's label log-probabilities equal the log of the plain readout's probabilities bit for bit (250 of 250); each of JevBench's 231 items sent twice in a row moved by at most 5.6e-8, and no choice changed (`repeat_g31.json.gz`); that bound holds within one session on one machine, not across sessions (7.5).

The session's pre-registered go rule compared the four Decision Index values with the board's "Decider chat · Gemma-4-31B" row (BANKING77 macro-F1 0.791, CLINC150+OOS macro-F1 0.912, GPQA Diamond 0.490, MMLU-Pro 0.696) and one question on a new 300-token state with 108 ms.
The 31B passed GPQA Diamond (0.520) and the latency (61.8 ms), and missed BANKING77 by 0.0065, CLINC150+OOS by 0.0105 and MMLU-Pro by 0.0021.
**It is a base by the maintainer's decision, overriding that rule.**
The reason: the thresholds were one board row taken as a proxy for the top of the open board; the three misses, 0.2 to 1.1 points, lie within each benchmark's sampling noise; and against the two served bases it is stronger on every accuracy measure:

| Measure | Gemma 4 31B | Qwen3.6-35B-A3B | Gemma 4 12B |
| --- | ---: | ---: | ---: |
| Suite accuracy | 0.799 | 0.770 | 0.735 |
| JevBench correct; hard tier | 213; 93 | 200; 82 | 200; 82 |
| Decision Index BANKING77 / CLINC150+OOS, macro-F1 | 0.785 / 0.902 | 0.746 / 0.822 | 0.729 / 0.871 |
| Decision Index GPQA Diamond / MMLU-Pro, accuracy | 0.520 / 0.694 | 0.510 / 0.613 | 0.378 / 0.549 |
| One question, a new 300 / 3,000-token state | 80.7 / 438.1 ms | 49.9 / 85.2 ms | 53.6 / 258.6 ms |

The Qwen and 12B columns are section 3's and section 6's records, from another session on another card of the same type; nothing in this table is paired, except the latency row, measured for all three bases in one session (0.8.1's served defaults, the engine in the server's process; one RTX PRO 6000 at 585 W, AMD Ryzen Threadripper 9960X; `runs/2026-10-06_latency-585w/`).

### 7.4 What was fitted on what

| Component | Fitted or chosen on |
| --- | --- |
| Model weights | Nothing by us |
| Temperatures T = 5.252 and choice T = 4.672 | Minimum log loss on this base's plain readouts of the private 1,400-item suite of section 3 (the choice T on its 800 choice items, kept because out of fold it lowers their log loss: −0.0115 [−0.0211, −0.0015]), each with 5-fold cross-validation stratified by task, T searched in [0.2, 50]; on no JevBench item, and on no result of a JevBench or Decision Index run (but 650 of the suite's items are also Decision Index questions: section 4, first bullet) |
| The prompt | The 12B base's, unchanged (section 6.4) |
| FP8 on load | Chosen because at bf16 the checkpoint does not start at a 32,768-token context on one 96 GB card (7.5) |

The disclosures of section 4 hold here too, with two more: the go rule this base was measured against was set before the session, and the decision to serve it was taken after seeing its numbers (7.3); and T = 5.252 and choice T = 4.672 were fitted on readouts of the 650 suite questions that are also Decision Index questions (all 500 MMLU-Pro and all 150 BANKING77 items of the suite; section 4).

### 7.5 Limits

- At bf16 the checkpoint does not serve a 32,768-token context on one 96 GB card: its weights (57.91 GiB) leave 20.24 GiB for the KV cache at vLLM's 0.90 share, while one 32,768-token request needs 27.51 GiB; vLLM estimates 24,096 tokens as the most that fits (`bf16_start.txt`), hence FP8 on load.
- Several questions in one request, scored one engine call each as on the other bases, equalled each question sent alone on all 272 travel requests; batched (`--multi-question warm`, engine in the server's process) they repeated exactly and matched each question alone except 6 of 1,088 answers, by at most 0.005, with no choice changed (`runs/2026-10-05_engine-process/`). Against each question in its own engine call, batched answers changed no choice on the suite's 1,400 items, JevBench's 231 or the travel requests, by at most 0.0073 (`runs/2026-10-05_engine-death-gates/`); the suite and JevBench were not measured against each question sent alone.
- **Most published numbers of this base were measured on Google's bf16 quantised on load; the stored FP8 repository scores the same within noise.**
  On JevBench's 231 public items both give 213 right, tier by tier; on 200 suite requests, in one session on one box and one stack (vLLM 0.31.0), 162 are right in each arm and the expected calibration error is 0.075 stored against 0.080 on load.
  The tensors are byte-identical, but the answers are not: none of the 200 is exactly equal (median difference in a probability 0.0036, largest 0.371), and 4 top answers differ (one is right only on the stored side and one only on the on-load side).
  With eager execution on both arms the two answer identically on 200 of 200 requests, so the difference is in the compiled path and not in the weights; the other steps that would isolate it further were not run (the measurements of 2026-10-15, `runs/2026-10-15_s12-session/` and `runs/2026-10-15_s13-session/`).
- Slower than both served bases on states it has not seen before, the more so the longer the state (one question on a new 3,000-token state: 438 ms, against 85 ms on the Qwen base; 585 W).
- One card and one session; the intent heads over three draws, the other bases' over six.
- **A request repeats exactly on a freshly started server; on a server that has already answered it, a repeat can differ (5 of 200 items, up to 0.031, no top answer changed, 31B on vLLM 0.30.0 and 0.31.0, the same on both).**
  On 2026-10-13, on one box and in one session, two separate starts of the served FP8 31B gave the same 200 single-question answers on all 200 items, on vLLM 0.30.0 and on 0.31.0 alike; asking the same 200 again on the server that had just answered them changed 5 (largest 0.031, no top answer changed), identically on both versions (measured by the maintainers on 2026-10-12 and 2026-10-13; the record is not published).
  Repeatability across sessions is not promised.
  On 2026-10-06 the served FP8 profile at v0.8.0, with identical prompts and profile, did not reproduce this section's record: over 1,631 suite and JevBench items every readout differed (median |dp| per task 1e-9 to 3e-6), and near-tied items moved by up to 0.98, changing 28 top answers (1.7%).
  The engine arrangement (in the server's process, the default) and the driver (590.48.01, against the record's 610.43.02) differed; section 8's run of 2026-10-05, at v0.6.0 with the engine in its own process and the record's driver, had reproduced its four Decision Index values exactly.
  The same 200 requests gave the same answers on vLLM 0.30.0 and on 0.31.0 in one session (200 of 200 exactly equal), and on 0.31.0 on two different boxes (drivers 610.43.02 and 590.48.01).
  All of them differed from the record of 2026-10-10, which was taken on a third box (driver 595.99.02), on every item (median 4.3e-3, largest 0.379, 4 top answers changed); the vLLM version is not the cause, and the box's cause was not found.
  A comparison of this base with an earlier record must therefore be paired in the same session (a paired comparison of 2026-10-05, measured by the maintainers; the record is not published).
- The figures in this section are the vLLM FP8 path's; the MLX path is another engine, gated against them (`runs/2026-10-07_mlx-gemma-31b/`) and documented for states up to 16,383 tokens; the image route was not measured and is not served on a Mac.
- An option-count temperature (one that depends on a question's number of options, fitted on the suite only) was tested for this base on 2026-10-07 against a rule written before the run, and is not adopted: the board-style calibration estimate fell 27.0%, where the rule required a third; the temperatures of 7.4 stay as served (measured by the maintainers on 2026-10-07; the record is not published).
- The limits of section 5 on JevBench, the Decision Index rows and the board apply as written; nothing was submitted to JevBench's board, and the Decision Index's whole suite was self-run and submitted (section 8).

## 8. The Decision Index's whole suite, self-run

The kit's whole 0.2.1 suite, 150,759 requests of which 150,317 are scored, was run once per base on one RTX PRO 6000 Blackwell Workstation Edition (`runs/2026-10-05_decision-index/`).
Each base was served by its tag with `--base` alone, and the kit's `http` engine at `87d4650` sent one request at a time.
These are our own Decision Index 0.2.1 runs, first submitted in [apolinario/decision-index#62](https://github.com/apolinario/decision-index/pull/62) on 2026-10-05.
The board lists decisio's rows from later runs under its later editions, with other numbers ([`docs/comparison.md`](docs/comparison.md)); the scores below are ours, not the board's.

| Base | Tag | Decision Index 0.2.1 | Raw index | Breadth | Scored requests answered | Request latency, median / p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.6-35B-A3B (FP8) | v0.4.0 | 48.06 | 60.45 | 46.55 | 150,317 of 150,317 | 70.5 / 261.2 ms |
| Gemma 4 12B (bf16) | v0.4.0 | 49.43 | 61.47 | 47.57 | 150,317 of 150,317 | 37.8 / 275.9 ms |
| Gemma 4 31B (FP8 on load) | v0.6.0 | 57.58 | 67.33 | 56.50 | 150,317 of 150,317 | 56.0 / 439.3 ms |

The suite was rebuilt with the kit and matches our recorded hashes; no request was unsupported or in error.
Request latency is the kit's HTTP wall time per request on this card, one at a time, not the maintainers' measurement.
The four benchmarks of sections 3, 6 and 7 reproduce in these runs: exactly on the Qwen and 31B bases, and within 0.001 on the 12B except GPQA Diamond (two of 196 items), as its bf16 logits allow.
The 31B run was resumed once after a container restart: the same server was started again on the same release (v0.6.0, the release this run was measured on) with an identical `/health`, and the kit sent only the requests not yet answered.
The per-request results, without item text, are in [aminry/decisio-decision-index](https://huggingface.co/datasets/aminry/decisio-decision-index); the area and per-benchmark values are in each run's `scores.json`.
What was chosen with the Decision Index in view is stated in sections 4, 6.4 and 7.4.

### 8.1 Where Jev leads

The public board's Jev row, read from its data file `data/index-v0.2.1.json` at space commit `cdbd1ca` ([multimodalart/jev-decision-index](https://huggingface.co/spaces/multimodalart/jev-decision-index), generated 2026-09-28), beside the three bases, accuracy:

| Benchmark | Jev (board, jev-1.13.0) | Qwen3.6-35B-A3B | Gemma 4 12B | Gemma 4 31B |
| --- | ---: | ---: | ---: | ---: |
| GPQA Diamond | 0.786 | 0.510 | 0.388 | 0.520 |
| MMLU-Pro | 0.827 | 0.613 | 0.550 | 0.694 |

Jev's values are quoted from the board, not measured by us (`runs/2026-10-05_decision-index/board_jev.json`).
Each is the board's `jev.benchmarks[id].raw` (GPQA Diamond id 25: 0.7857; MMLU-Pro id 57: 0.827), the value its index uses and the one it lists beside every model as Jev on the same cases (`models[].results[id].jev`).
Ours are the same field of each run's `scores.json` (`index_benchmarks[id].raw`), so both sides are scored on the same requests: 196 for GPQA Diamond, 12,032 for MMLU-Pro.
The board file holds a second Jev value for GPQA Diamond, `jev.results['25'].score` = 0.7828, which its GPQA Diamond column and benchmark page display as 78.3.
That value is over all 198 questions (its `cases`: 198; 0.7828 is 155 of 198), including the two rows edition 0.2.1 excludes from scoring, while ours and its `raw` 0.7857 (154 of 196) are over the 196 it scores; so 0.7828 is not the comparison with our accuracy.
For MMLU-Pro both fields are 0.827.
In the values above, as of 2026-10-05, on these two knowledge benchmarks Jev is ahead of every base served here.

`docs/comparison.md` extends this to every index benchmark, the five areas, JevBench's 231 published questions, latency, cost and capabilities, for the three bases, Jev and three open-weights entries, as of 2026-10-05, as values and intervals with no marks (the rule of that date, written before computing, stays in `runs/2026-10-05_comparison/` as a record).

## 9. JevBench v1.6.1: what the compared systems' cards state

The README compares decisio on Gemma 4 31B with other systems on JevBench v1.6.1's axes.
This section records what the cards of the compared systems state, quoted as recorded with the card's revision and line (each card is named with its revision and line, so a reader can check the quotation against the card itself; the maintainers' notes of the comparison are not published).
The board's values are the board's own, as its public pages give them.
Jev 1.13.0 is a hosted API with no card, so none is quoted for it.

| Card | Statement | Quoted line | Where |
| --- | --- | --- | --- |
| decisio 31B | training | Nothing was trained. | [line 23, revision 47833608](https://huggingface.co/tachara-ai/decisio-gemma-4-31b) |
| decisio 31B | longest state | Context up to 32,768 tokens per prompt. | [line 37, revision c23ae405](https://github.com/aminry/decisio/blob/c23ae4055b75fe1d8ca3cad0c337d204a8a2110a/EVAL_CARD.md) |
| decisio 31B | option limit | Up to 255 options per question | [line 30, revision c23ae405](https://github.com/aminry/decisio/blob/c23ae4055b75fe1d8ca3cad0c337d204a8a2110a/EVAL_CARD.md) |
| H2O-Lightning-4B | training | decision adapter as a LoRA for the base model | [line 338, revision acaf0d4e](https://huggingface.co/h2oai/h2o-lightning-4b) |
| H2O-Lightning-4B | longest state | --max-model-len 40960 | [line 195, revision acaf0d4e](https://huggingface.co/h2oai/h2o-lightning-4b) |
| H2O-Lightning-4B | option limit | Decides best with up to about 16 options; up to 255 are accepted. | [line 404, revision acaf0d4e](https://huggingface.co/h2oai/h2o-lightning-4b) |
| H2O-Lightning-4B | training data | No benchmark test items in training | [line 52, revision acaf0d4e](https://huggingface.co/h2oai/h2o-lightning-4b) |
| H2O-Lightning-4B | base model | base_model: Qwen/Qwen3.5-4B | [line 3, revision acaf0d4e](https://huggingface.co/h2oai/h2o-lightning-4b) |
| H2O-Lightning-4B | state limit 422 | Inputs over the context limit get HTTP 422 | [line 190, revision acaf0d4e](https://huggingface.co/h2oai/h2o-lightning-4b) |
| Quyet-1.0-Large | training | Gemma-4-31B-it with a merged LoRA fine-tune (rank 16) | [line 20, revision 3a3c5e7d](https://huggingface.co/chinhnc/Quyet-1.0-Large) |
| Quyet-1.0-Large | longest state | state up to 6,000 tokens inside an 8,000-token prompt | [line 23, revision 3a3c5e7d](https://huggingface.co/chinhnc/Quyet-1.0-Large) |
| Quyet-1.0-Large | option limit | At most 10 options per question. | [line 52, revision 3a3c5e7d](https://huggingface.co/chinhnc/Quyet-1.0-Large) |
| Quyet-1.0-Large | base model | base_model: google/gemma-4-31B-it | [line 4, revision 3a3c5e7d](https://huggingface.co/chinhnc/Quyet-1.0-Large) |
| Quyet-1.0-Large | prompt limit | an 8,000-token prompt | [line 23, revision 3a3c5e7d](https://huggingface.co/chinhnc/Quyet-1.0-Large) |

Prompt length, each card's own words, prompt against prompt: Prompt length: 32,768 tokens against 8,000 tokens (4.1 times).
That is decisio's context as its card stated it at revision c23ae405 (a fixed 32,768 tokens).
The 31B now serves the largest length the card holds, at least 32,768 and at most 98,304 tokens (`docs/running.md`, the context length), so against 8,000 tokens the ratio is 4.1 times at the 32,768-token minimum and 12.3 times at 98,304.
These are the limits the cards state, not measured accuracy at those lengths.

## 10. Images on the Gemma bases

A Gemma base started with `--images on` reads pictures in the state, in a question's instructions and in its options, and answers Box questions: where is it in the picture.
This section says how well each base does it, what it costs, and what was fitted on what.
Every figure is on the reporting half of the image eval set (10.2), with intervals where a difference is stated, and comes from one run named below.

### 10.1 The system measured

| Part | The image run |
| --- | --- |
| Hardware | one NVIDIA RTX PRO 6000 Blackwell (96 GB) at 600 W, vLLM 0.31.0 |
| decisio | commits `aa647858ba2a`, `e30c78f9b5ee`, `b262749eb3c4` (the run crossed three builds), with `--images on --image-budget B --max-images N` |
| Models | `google/gemma-4-12B-it` at revision `707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7`; the tuned 12B, `tachara-ai/Decisio-12b-tuned-commit` at `245e00dc45abad14d693b1ebae4d4c7aa9cf72f1`; the 31B base in FP8, `tachara-ai/decisio-gemma-4-31b` at `eaf1e4fa30a351ab87d07803ca60f1fa5606f882` |
| Image budgets | 280 (the 31B's default) and 1,120 soft tokens on the 12B and the 31B, and 560 on the 12B (the 12B at 1,120 is the measurement behind its refusal, 10.5); the tuned 12B at one budget, 280 (the one the 12B base read better); `--max-images` 16 for the accuracy starts and 128 for the memory start |
| Readout | the text route's, unchanged: letters for the decision types, one greedy box reply for Box (10.9); a Box question is read under the plain layout on any server; the 31B with `--images on` is started in its multimodal class, without the head (10.6) |
| Run | 2026-11-14, one session on that card |

**The eval set.**
It is made only to measure, never to train: a generated part, a real-photo part and a public benchmark.

| Part | Content | Items | Licence of the pictures |
| --- | --- | ---: | --- |
| S, generated scenes | shapes, colours, sizes, positions, distractors and counts; two-image comparisons; frame pairs (what changed); options and score levels given as pictures; rendered forms with a field to locate; absent targets; wide and tall images; questions that carry their own picture | 800 (noul, choice, score, per-question-image and Box) | made by the generator |
| R, real photos | Open Images V7 validation: image-level labels give noul and choice questions (verified positives and negatives); single-instance boxes give Box questions with the class as the target | 600 | images CC BY 2.0, labels and boxes CC BY 4.0 |
| I, ImajevBench lite | the 254 development items of ImajevBench v2.0-lite | 254 | CC BY 4.0, images CC0 |

Every item is in one of two halves chosen by item seed: a calibration half, where the image temperatures are fitted, and a reporting half, which every figure below uses.
Every truth that depends on pixels (two-image, picture, position and frame truths) is re-derived from the named image's pixels.
The scorer is the same for every model and for the TypeSafe baseline of `docs/comparison.md`.

### 10.2 Decisions on images

Noul, choice and score questions with the picture in the state, and the per-question-image set, where the picture is in the question's own instructions or options.
Each cell is accuracy / log loss / ECE (10 equal-width bins) on the reporting half; a score row's accuracy is the share of questions whose most probable level is right.
The per-question image row pools three answer kinds (noul, choice and score) and gives accuracy / log loss only.

| part and type | n | 12B base, 280 | 12B base, 560 | 12B base, 1,120 | tuned 12B | 31B base, 280 | 31B base, 1,120 |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| S noul | 53 | 0.981 / 0.081 / 0.037 | 0.962 / 0.103 / 0.076 | 0.868 / 0.289 / 0.077 | 1.000 / 0.130 / 0.119 | 0.981 / 0.090 / 0.011 | 0.981 / 0.071 / 0.038 |
| S choice | 52 | 1.000 / 0.081 / 0.071 | 0.981 / 0.099 / 0.069 | 0.827 / 0.568 / 0.166 | 0.962 / 0.131 / 0.102 | 1.000 / 0.026 / 0.026 | 1.000 / 0.028 / 0.027 |
| S score | 55 | 0.945 / 0.213 / 0.073 | 0.982 / 0.134 / 0.113 | 0.418 / 1.177 / 0.189 | 0.964 / 0.255 / 0.145 | 1.000 / 0.051 / 0.050 | 1.000 / 0.063 / 0.060 |
| S per-question image | 48 | 0.938 / 0.186 | 0.917 / 0.186 | 0.854 / 0.493 | 0.917 / 0.227 | 0.917 / 0.189 | 0.938 / 0.166 |
| R noul | 76 | 0.921 / 0.237 / 0.055 | 0.921 / 0.272 / 0.053 | 0.671 / 0.657 / 0.179 | 0.908 / 0.286 / 0.052 | 0.895 / 0.294 / 0.074 | 0.921 / 0.277 / 0.059 |
| R choice | 83 | 0.783 / 0.664 / 0.136 | 0.783 / 0.669 / 0.116 | 0.590 / 1.043 / 0.144 | 0.807 / 0.532 / 0.131 | 0.735 / 1.024 / 0.212 | 0.759 / 0.968 / 0.192 |
| I noul | 56 | 0.857 / 0.300 / 0.053 | 0.839 / 0.326 / 0.103 | 0.696 / 0.572 / 0.054 | 0.786 / 0.463 / 0.111 | 0.839 / 0.385 / 0.122 | 0.857 / 0.419 / 0.116 |
| I choice | 63 | 0.889 / 0.244 / 0.072 | 0.921 / 0.192 / 0.104 | 0.635 / 0.893 / 0.166 | 0.952 / 0.188 / 0.096 | 0.952 / 0.108 / 0.046 | 0.968 / 0.070 / 0.046 |
| I score | 5 | 1.000 / 0.096 / 0.089 | 1.000 / 0.101 / 0.093 | 1.000 / 0.097 / 0.089 | 0.800 / 0.245 / 0.162 | 1.000 / 0.046 / 0.045 | 1.000 / 0.044 / 0.043 |

The score rows' mean absolute error against the true level is 0.185 for the 12B base at 280 (the other cells are in the run's report).

### 10.3 Box

Mean IoU, the share of boxes at IoU 0.5 or more and at 0.75 or more, and the mean absolute error of the four edges (fractions of the image), over the items whose target is in the picture.
Confidence ECE is the calibration error of the answer's `confidence` against the event IoU >= 0.5.
Absent-target AUROC is how well a score separates the items whose target is in the picture from those where it is not (generated scenes only: the real-photo items all have a target); it is given for the Box answer's own `confidence` and for a companion noul question "is it in the picture", as `docs/box.md` advises.

| measure | n | 12B base, 280 | 12B base, 560 | 12B base, 1,120 | tuned 12B | 31B base, 280 | 31B base, 1,120 |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| S mean IoU | 175 | 0.862 | 0.925 | 0.046 | 0.875 | 0.886 | 0.915 |
| S IoU >= 0.5 | 175 | 0.920 | 0.989 | 0.000 | 0.943 | 0.994 | 0.989 |
| S IoU >= 0.75 | 175 | 0.863 | 0.954 | 0.000 | 0.880 | 0.914 | 0.943 |
| S edge MAE | 175 | 0.014 | 0.007 | 0.238 | 0.012 | 0.008 | 0.007 |
| S confidence ECE | 175 | 0.064 | 0.122 | 0.441 | 0.160 | 0.004 | 0.005 |
| R mean IoU | 151 | 0.818 | 0.828 | 0.213 | 0.804 | 0.828 | 0.831 |
| R IoU >= 0.5 | 151 | 0.861 | 0.868 | 0.113 | 0.861 | 0.868 | 0.868 |
| R IoU >= 0.75 | 151 | 0.815 | 0.801 | 0.007 | 0.781 | 0.801 | 0.795 |
| R edge MAE | 151 | 0.031 | 0.027 | 0.205 | 0.033 | 0.027 | 0.030 |
| R confidence ECE | 151 | 0.136 | 0.135 | 0.351 | 0.208 | 0.188 | 0.191 |
| S absent-target AUROC, Box `confidence` | 32 absent | 0.972 | 0.973 | 0.778 | 0.930 | 0.984 | 0.987 |
| S absent-target AUROC, companion noul | 32 absent | 0.997 | 0.997 | 0.940 | 0.990 | 0.999 | 1.000 |

A Box question writes one box in one greedy reply of at most 32 tokens; the coordinates are read as an expected value over the digits the model considered (10.8).
Its `confidence` is a presence read of the target times how sure the model is of the edges.
No calibration was loaded in this run, so the confidence ECE above is that of the product itself, not of a fitted map (`docs/box.md` says how to load one).
A Box on an absent target that the model answers with `null` gets the whole image at confidence 0, and counts as an absent target in the AUROC.

### 10.4 The tuned 12B against its base

The tuned 12B was trained on text only, with its vision weights untouched.
These are paired differences, tuned minus base, on the same reporting items at the budget of the tuned start, with 95% percentile bootstrap intervals over items (10,000 resamples).

| measure | n | tuned minus base | 95% interval |
| --- | ---: | ---: | --- |
| S decisions, accuracy | 208 | -0.005 | [-0.029, +0.019] |
| R decisions, accuracy | 159 | +0.006 | [-0.025, +0.038] |
| I decisions, accuracy | 124 | -0.008 | [-0.065, +0.056] |
| S decisions, log loss | 208 | +0.045 | [+0.012, +0.076] |
| R decisions, log loss | 159 | -0.046 | [-0.114, +0.015] |
| I decisions, log loss | 124 | +0.051 | [-0.018, +0.122] |
| S Box mean IoU | 175 | +0.013 | [+0.001, +0.026] |
| R Box mean IoU | 151 | -0.014 | [-0.032, +0.002] |
| S Box IoU >= 0.5 | 175 | +0.023 | [+0.006, +0.046] |
| R Box IoU >= 0.5 | 151 | +0.000 | [-0.026, +0.026] |

The rule set before the run was that the tuned model is not worse than its base by more than 2 points of accuracy or of Box mean IoU, on S and on R.
Two readings are given, and no verdict: by the point differences, which lie between -1.4 and +1.3 points (none below -2); by the lower end of the interval, 3 of the 4 measures are below -2 points (S accuracy -2.9, R accuracy -2.5, R Box mean IoU -3.2), by up to 1.2 points beyond it.

### 10.5 Where the picture is read: budgets, and why the 12B refuses 1,120

An image is read at a fixed number of soft tokens, `--image-budget`: 70, 140, 280, 560 or 1,120.
A larger budget gives small objects more tokens and costs more prefill per image.
On Gemma 4's sliding-window layers the window is 1,024 tokens, and the block of an image at budget 1,120 is up to 1,122 tokens, longer than the window.
On the 12B the rows at the top of the picture then fall out of reach of the tokens that follow.
The 31B reads pictures through its own vision encoder and is not affected.
The corner probe puts a black square in each corner of a white image and asks top or bottom and left or right; a model that has lost the vertical axis answers "bottom" for a top square.

| model and budget | corner probe, passed of 8 |
| --- | ---: |
| 12B base, 280 | 8 |
| 12B base, 560 | 8 |
| 12B base, 1,120 | 6 |
| tuned 12B | 8 |
| 31B base, 280 | 8 |
| 31B base, 1,120 | 8 |

What the budgets measured, from the tables above:
- On the 12B, 560 against 280: the decisions of 10.2 are about equal and Box is better (S mean IoU 0.925 against 0.862), at 117 / 155 ms for one image against 85 / 95 ms (median / 95th percentile).
- On the 12B, 1,120 collapses the reading: the corner probe fails, S mean IoU falls to 0.046 and the decisions fall below those at 280.
- On the 31B, 1,120 against 280: a small Box gain (S mean IoU 0.915 against 0.886) at about 3.5 times the first-read latency (504 / 514 ms for one image against 143 / 145 ms).

decisio therefore refuses `--image-budget 1120` at start on the 12B (a rule by architecture: the window above) and takes every budget on the 31B.
The default budget follows these figures, per base: 560 on the 12B (Box mean IoU 0.925 against 0.862 at 280, decisions within about 2 points, and about 1.8 times the tokens of a one-image request, 619 against 346) and 280 on the 31B, where 1,120 is an opt-in (a small Box gain at about 3.5 times the latency).
Detail that needs more tokens is better served by cropping to the region and asking again: the answers' fractions then refer to the crop (`docs/box.md`).

### 10.6 Text answers with images on

The same 200 text-only requests (100 yes/no from BoolQ and 100 choice among 77 options from BANKING77) were answered with `--images off` and with `--images on`.
Two starts of the same model differ by themselves, so the reference for "unchanged" is the largest difference between two starts of the same kind: two images-off starts for the tuned 12B and the 31B, two images-on starts for the 12B (it has no second images-off start).

| model | start | max abs difference in a probability | choices changed | between two starts of the same kind, max / changed |
| --- | --- | ---: | ---: | --- |
| 12B base | images on, budget 280 | 0.1475 | 2 | 0.1216 / 1 |
| tuned 12B | images on, budget 280 | 0.0344 | 2 | 0.0729 / 0 |
| 31B base | images on, budget 280 | 0.4618 | 7 | 0.1341 / 1 |
| 31B base | images on, budget 1,120 | 0.1324 | 3 | 0.1341 / 1 |

On the 12B and the tuned 12B the largest differences are of the size of the start-to-start spread, and 2 choices of 200 changed on each.
The 12B's spread between starts is a fact about the 12B, not about images.
On the 31B the class switch at budget 280 moved BANKING77 from 73 to 69 right answers of 100 (BoolQ unchanged at 90), a change beyond its spread between two images-off starts (both 73).
At budget 1,120 the 31B's largest difference is within that spread (0.1324 against 0.1341), and BANKING77 is 71 of 100.
A deployment that serves mostly text on the 31B can keep images off, or serve images from a separate server.

### 10.7 Memory and first-read latency

Start-up memory is the GPU memory in use once the server answers, and the peak during the start, for each start.

| model | start | ready | seconds to ready | GPU MiB after ready | peak MiB during the start |
| --- | --- | --- | ---: | ---: | ---: |
| 12B base | images off | yes | 192 | 86,705 | 88,067 |
| 12B base | images on, 280, 16 images | yes | 210 | 86,759 | 88,025 |
| 12B base | images on, 560, 16 images | yes | 212 | 86,761 | 88,027 |
| 12B base | images on, 1,120, 16 images | yes | 210 | 86,763 | 88,029 |
| 12B base | images on, 1,120, 128 images | yes | 210 | 86,763 | 88,029 |
| tuned 12B | images off | yes | 192 | 86,705 | 88,067 |
| tuned 12B | images on, tuned start | yes | 211 | 86,759 | 88,025 |
| tuned 12B | images on, 1,120, 128 images | yes | 210 | 86,763 | 88,029 |
| 31B base | images off | yes | 254 | 85,611 | 88,529 |
| 31B base | images on, 280, 16 images | yes | 290 | 85,887 | 88,639 |
| 31B base | images on, 1,120, 16 images | yes | 293 | 86,367 | 88,627 |
| 31B base | images on, 1,120, 128 images | yes | 293 | 86,367 | 88,627 |

First-read latency is the end-to-end time of a request whose text and images are new to the server (nothing is read from the cache), median / 95th percentile in milliseconds over 20 requests, one request at a time; images are generated 512 by 512 pictures at the start's budget.

| model and budget | 1 image | 4 images | 16 images | request tokens per added image |
| --- | ---: | ---: | ---: | ---: |
| 12B base, 280 | 85 / 95 | 202 / 220 | 727 / 768 | 264 |
| 12B base, 560 | 117 / 155 | 353 / 419 | 1,379 / 1,557 | 537 |
| 12B base, 1,120 | 174 / 176 | 633 / 660 | 2,905 / 2,947 | 1,097 |
| tuned 12B | 86 / 95 | 204 / 219 | 732 / 802 | 264 |
| 31B base, 280 | 143 / 145 | 372 / 374 | 1,426 / 1,460 | 264 |
| 31B base, 1,120 | 504 / 514 | 1,955 / 1,991 | 8,728 / 8,783 | 1,097 |

A request's tokens for one image include its text (346 at 280 and 1,179 at 1,120); each added image costs the figure in the last column, a few more than the image's own tokens counted in `docs/api.md`.

A Box question on one image takes 914 ms on the 12B base at 280 and 1,168 ms on the 31B.
A second question on the same pictures reads them from the cache: 22 of 22 requests did, and a probability changed by at most 0.0174 against the first read.

### 10.8 What was fitted on what

| Component | Fitted or chosen on |
| --- | --- |
| Model weights | nothing by us for the images: the vision weights are Google's; the tuned 12B's language-model weights were trained on text only |
| Image temperature, one per model | the calibration half's noul and choice items, by minimum log loss on the model's own answers at its budget; no reporting item and no JevBench or Decision Index item; the 31B's image answers are read at its text temperatures times its fitted scale (1.376), and the Qwen route's placed layout is read at the temperature 0.80 itself (its legacy layout stays at 1.0); the 12B and the tuned 12B apply none, because their fits gained under 0.005 in log loss |
| Box confidence map | not fitted in this run: `confidence` is the uncalibrated product of 10.3, and `--box-confidence FILE` loads a map |
| Default image budget | the figures in 10.2, 10.3 and 10.5 |

| model and budget | image temperature | calibration log loss before / after | reporting log loss before / after |
| --- | ---: | --- | --- |
| 12B base, 280 | 1.045 | 0.325 / 0.325 | 0.293 / 0.293 |
| 12B base, 560 | 1.062 | 0.322 / 0.321 | 0.298 / 0.299 |
| 12B base, 1,120 | 1.105 | 0.688 / 0.686 | 0.672 / 0.671 |
| tuned 12B | 0.866 | 0.323 / 0.319 | 0.301 / 0.296 |
| 31B base, 280 | 1.376 | 0.359 / 0.328 | 0.362 / 0.333 |
| 31B base, 1,120 | 1.333 | 0.343 / 0.318 | 0.338 / 0.314 |

The text temperature (sections 6.4 and 7.4) is unchanged for requests without pictures.

### 10.9 The Box estimator, checked against the exact digit tree

A Box coordinate is written as digits, one token each, so its expected value is a sum over a tree of digit sequences.
The server follows the model's greedy path and expands the other branches whose probability is at least 0.05 with short extra decodes on the cached prefix, up to 16 per question.
The check compares that served value, and the plain greedy value, with the exact expectation over the whole tree on 200 coordinates of the 12B base at budget 280, in fractions of the image.

| estimator | mean error | 99th percentile | largest |
| --- | ---: | ---: | ---: |
| served (greedy path plus expanded branches) | 0.0002 | 0.0048 | 0.0056 |
| plain greedy value | 0.0011 | 0.0268 | 0.0932 |

The rows count the 196 coordinates whose exact tree is complete (mass at least 0.99); 4 coordinates hit the 64-decode cap and have no exact reference.
The rule written before the run was a mean error of at most 0.005 and a 99th percentile of at most 0.02, judged on the complete trees only.

### 10.10 The Qwen base's image route: placed layout against the legacy one

`--image-model` serves the Qwen base's pictures.
Its new layout puts each image at the place its reference stands and keeps a question's own picture to that question; the legacy layout (`--image-prompt legacy`) puts every image at the start of the prompt.
These are paired differences, new minus legacy, on the reporting half of S and I, with 95% bootstrap intervals.

| measure | n | new minus legacy | 95% interval |
| --- | ---: | ---: | --- |
| S decisions, accuracy | 208 | +0.062 | [+0.029, +0.101] |
| I decisions, accuracy | 124 | +0.024 | [-0.016, +0.065] |
| S decisions, log loss | 208 | -0.150 | [-0.206, -0.099] |
| I decisions, log loss | 124 | -0.007 | [-0.036, +0.019] |

On the generated items the placed layout reads better, with an interval above zero; on ImajevBench lite the interval includes zero.
The image temperature fitted on the calibration half is 0.801 for the placed layout and 0.823 for the legacy one; the server reads the placed layout at 0.80 and the legacy layout at 1.0 (see 10.8).
`--image-model` loads the image engine's model at the revision pinned for its base (or the one `--image-model-revision` names), also from an offline cache, and a model it cannot use stops the start before the text engine compiles.

### 10.11 Limits

- One card, one session, one decisio commit; the figures are the reporting half of the eval set, and a smaller or larger set moves the intervals.
- The generated part is easier than photographs: read the R rows for real images.
- Box answers on small objects in a large image are limited by the budget (10.5); crop and ask again.
- Box `confidence` was not calibrated in this run (10.3), so read it to rank and to compare, not as a probability.
- A tuned model other than the tuned 12B has not been measured on images.
- Images are not served with registered tasks, intent heads or thinking when unsure (`docs/api.md`).
- The text figures of sections 3 to 9 were measured without pictures; 10.6 says how far a text request moves on a server started with `--images on`.

### 10.12 Qwen3.5-4B: the image budget and Box

`tachara-ai/Decisio-mini-4b-v1` (revision `d3e06bf4`, bf16) and its base `Qwen/Qwen3.5-4B` started with `--images on --image-budget B --max-images 4` (the models of 10.1 to 10.11 are the Gemma ones).
The budget is the most tokens one picture may take, as the processor's upper pixel bound (B x 1,024 pixels, `docs/api.md`).
One RTX PRO 6000 (96 GB), vLLM 0.31.0, one request at a time, compile caches cleared at each start; the same reads on one Apple M5 Pro (64 GB) through the 8-bit conversion with its bf16 tower.
The sets are the 257 image decision questions of `runs/2026-11-30_qwen35-4b-images`, the reporting half of the Box items of 10.1 (S 207, R 151), and the first 200 rows of the DecisionIndex public vision suite (kit 25c6ec7b, edition 0.3, 11 sets, 18 or 19 rows each; the kit's own scorer, one request at a time through `/v1/systemone`), whose pictures the kit caps at 1.6 megapixels.

**What the budget does** (Decisio-mini-4b-v1, vLLM; the last column is the Mac). The run record is `runs/2026-12-01_qwen35-4b-budget-box`.

| Budget | Accuracy, 257 questions | Log loss | ECE | Tokens per question, median / largest | DI rows, accuracy | DI index (200 rows) | DI rows, tokens median / largest | Time per question, median (Mac) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 70 | 89.88% | 0.331 | 0.046 | 137 / 160 | 58.5% | 45.0 | 158 / 644 | 63 ms (208 ms) |
| 140 | 90.66% | 0.302 | 0.035 | 202 / 226 | 67.5% | 57.5 | 220 / 712 | 65 ms (262 ms) |
| 280 | 90.66% | 0.295 | 0.039 | 332 / 362 | 72.0% | 62.3 | 352 / 950 | 66 ms (343 ms) |
| 560 | 89.49% | 0.308 | 0.045 | 602 / 636 | 73.5% | 64.7 | 612 / 1,504 | 74 ms (530 ms) |
| 1,120 | 89.88% | 0.309 | 0.033 | 796 / 1,185 | 76.0% | 67.7 | 903 / 2,583 | 80 ms (677 ms) |

- The 257 questions are small pictures, mostly 512 by 512: they are read at 256 tokens from 560 up, and the differences between the rows are inside the noise (intervals of about 3 points). The DecisionIndex rows are photographs, charts and screenshots, where the budget matters: the index of these 200 rows rises from 45.0 at 70 to 67.7 at 1,120. The default for the 4B is 1,120.
- Server start: 235 to 245 s at 70 to 280 and 395 to 401 s at 560 and 1,120 (the vision profile of the largest picture); GPU memory after the start is 87.2 to 87.3 GB at every budget (the KV cache takes what is left of the card).
- First-read latency on the card with generated 512 by 512 pictures: at 1,120, 65, 111 and 386 ms for 1, 4 and 16 pictures.
- The Mac against the card, same budget and questions: the same top answer on 99.6% (1,120), 98.8% (560), 98.1% (280), 96.1% (140) and 98.8% (70), mean absolute probability difference 0.011 to 0.015 (the largest single difference 0.60, a near-tie).
- Before the budget the 4B read a picture at up to 16,384 tokens; 1,120 caps it at 1,146,880 pixels, so a 1,920 by 1,080 picture is read at 1,100 tokens instead of 2,040.

**Box.**

| measure | n | 4B at 1,120 | 4B at 560 | 4B at 280 | Qwen3.5-4B base, 560 | 12B base, 560 | 12B base, 280 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S mean IoU | 175 | 0.632 | 0.595 | 0.542 | 0.615 | 0.925 | 0.862 |
| S IoU >= 0.5 | 175 | 0.674 | 0.634 | 0.537 | 0.640 | 0.989 | 0.920 |
| S IoU >= 0.75 | 175 | 0.446 | 0.400 | 0.343 | 0.423 | 0.954 | 0.863 |
| S edge MAE | 175 | 0.042 | 0.045 | 0.051 | 0.044 | 0.007 | 0.014 |
| S absent-target AUROC, Box `confidence` | 32 absent | 0.832 | 0.825 | 0.776 | 0.802 | 0.973 | 0.972 |
| R mean IoU | 151 | 0.786 | 0.781 | 0.775 | 0.803 | 0.828 | 0.818 |
| R IoU >= 0.5 | 151 | 0.868 | 0.868 | 0.868 | 0.874 | 0.868 | 0.861 |
| R IoU >= 0.75 | 151 | 0.722 | 0.728 | 0.715 | 0.748 | 0.801 | 0.815 |
| R edge MAE | 151 | 0.031 | 0.031 | 0.032 | 0.029 | 0.027 | 0.031 |

- On photographs the 4B is where the 12B is at IoU 0.5 (0.868 against 0.868), and a little below it on tight boxes (IoU 0.75: 0.72 against 0.80). On generated scenes it is far below, 0.63 mean IoU against 0.93: there a shape has to be told from distractors of its colour or form, or found by its position, its size or a picture of it.
- The base model reads the same as the tuned one (within 0.02 on S and R, in both directions): the tuning on text neither helped nor hurt grounding. The calibrated repository (the same weights) gives the same boxes.
- The budget helps on scenes (0.54 at 280, 0.60 at 560, 0.63 at 1,120) and not on photographs.
- `confidence` is the uncalibrated product of 10.3. Its ECE on all 358 reporting items is 0.253 at 1,120 and 0.039 through a map fitted on the 342 calibration items (isotonic, `decisio.readout.box.fit_confidence_map`; 0.235 to 0.045 at 560 and 0.238 to 0.032 at 280). On the generated scenes alone the calibrated ECE is 0.12 and on the photographs 0.15: the map is right on average and not in each part. No map ships with the model yet.
- Estimator: the exact digit tree covered a third of the probability mass at its 64-decode cap (mean 0.34), because this model's first digits are spread, so the check of 10.9 does not hold for it; the served estimator's mean difference from the tree is 0.045 and the greedy value's 0.040. On the 50 items the greedy value's mean IoU was 0.60, the served estimator's 0.59 and the partial tree's 0.50: the expectation over digits is no better than the greedy read on this model.
- The Mac writes the same boxes: 93.9% of its 358 boxes (4B, 560) agree with the card's at IoU 0.5 or more, the mean edge difference is 0.0085, and the two are right on 241 and 242 of the 326 items whose target is present.

**How the Box is asked.** The instruction is Qwen's own, "Locate X, output its bbox coordinates using JSON format.", with the reply forced to start inside its `bbox_2d` list, x first on a 0-1000 grid. The turn puts the pictures first and has no system turn: on 24 calibration items the mean IoU was 0.78 to 0.80 so, 0.75 with the system turn and 0.51 to 0.53 with a label ("photo:") before the picture, whether the fence and list were forced or written by the model.

### 10.13 Qwen3.5-9B image decisions

Qwen3.5-9B offers a smaller image model that can also run on a Mac.
On reporting questions it improved most over the tuned 12B on EuroSAT satellite images, German questions and printed-number reading.
The vLLM system used `Qwen/Qwen3.5-9B` at revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a` in bf16, with vLLM 0.31.0, torch 2.13.0 and transformers 5.17.0 on one RTX PRO 6000 Blackwell (96 GB).
The tuned 12B used `tachara-ai/Decisio-12b-tuned-v3-fp8-calibrated` at `c564ce953256e9eb5bdb8ba0ec5d040d82d2f78c` with image budget 560.
Both used one-token letter reads, thinking off, deterministic compile on, context length 32,768 and at most six images per request.

```bash
python -m decisio.serve.vllm_engine --base qwen3.5-9b --images on --max-images 6 --deterministic-compile on --calculator off
```

The comparison used disjoint calibration and reporting halves.
The pooled reporting questions were CORD receipts (362), EuroSAT (318), Fashion-MNIST (321), ImajevBench photographs (106), Open Images photographs (159), printed-number reading (592), Oxford-IIIT Pet (320) and Portuguese invoices (406).
In the calibration half (2,370 labelled questions), the 9B gave 86.1% accuracy and raw log loss 0.427 at the checkpoint's 16,384-token maximum, versus 83.8% and 0.495 at image budget 560.
The default budget and temperature scale 1.20136293325129 were fixed on this half alone.
Use `--image-budget 560` for a smaller image, with calibration at that size still unmeasured on the reporting half.
The image scale multiplies the text temperature of 1.0.
On the reporting half of 2,584 labelled image questions, the measured model gave 88.0% accuracy, fitted-temperature log loss 0.367 and ECE 0.0186 (10 bins), compared to 86.5%, 0.412 and 0.0247 for the tuned 12B after its own image temperature fit.

| Reporting set | n | Tuned 12B | Qwen3.5-9B | Paired accuracy change (95% interval, points) |
| --- | ---: | ---: | ---: | ---: |
| Pooled image questions | 2,584 | 86.5% | 88.0% | +1.43 (+0.31, +2.55) |
| EuroSAT satellite images | 318 | 44.7% | 58.8% | +14.15 (+9.12, +19.18) |
| German questions | 216 | 87.0% | 95.8% | +8.80 (+4.63, +12.96) |
| Printed-number reading | 592 | 93.1% | 98.0% | +4.90 (+2.87, +6.93) |
| CORD receipts (Indonesian) | 362 | 100.0% | 94.5% | -5.52 (-8.01, -3.31) |
| Fashion-MNIST clothing images | 321 | 71.3% | 67.6% | -3.74 (-8.72, +0.93) |

Score questions fell 8.45 points (n=71, interval -16.90 to -1.41) and the generated-scene set fell 4.33 points (n=208, -7.69 to -0.96).
The intervals are paired 95% bootstrap intervals on the same reporting items.
On 100 cold one-question reads at concurrency eight, the vLLM median latency was 1,648.4 ms and p90 7,144.6 ms; on 100 cached reads, the median was 437.6 ms and p90 932.7 ms.
Single-question latency at concurrency one has yet to be measured for this base on vLLM.
On the 40-question raw-to-served parity check, all top answers agreed and the maximum probability difference was below 3e-16; the 12 repeated cold probes agreed exactly.

The Mac diagnostic used `mlx-community/Qwen3.5-9B-6bit` at `76fe4065e622cf34990d3c13ef80ec8531c9a0f7` on a 64 GB Mac, with its own conversion tokenizer and vision processor, running one-token generation without an HTTP server.
It agreed on all 100 top answers with vLLM, p50 509.5 ms and p90 17,122.1 ms, peak MLX memory 11.4 GB and peak physical footprint 18.3 GiB.
All 100 decoded prompts matched, while six had identical unexpanded token IDs due to retokenization of explicit newline padding.
Cold repeatability was exact on the conversion check.
For the MLX server start command and limits see [running.md](docs/running.md#images-on-qwen35-9b---images-on).

The tuned 12B remains the recommended model for image decisions.
The new base has no intent head, and text-only accuracy, full-context MLX memory and MLX HTTP server latency have yet to be measured.
Box questions are refused on this base (10.15).

### 10.14 Qwen3.8-27B image decisions

Qwen3.8-27B gave better-calibrated image probabilities, with strong results on EuroSAT satellite images, German pages and printed-number reading.
The system used `Qwen/Qwen3.8-27B-FP8` at `c3a462cc3d38cf351f3b26cbd763469eeb74ef81`, with the same vLLM settings, hardware and tuned 12B comparison as section 10.13.

```bash
python -m decisio.serve.vllm_engine --base qwen3.8-27b --images on --max-images 6 --deterministic-compile on --calculator off
```

At the checkpoint's default image budget of 16,384 tokens, the calibration half (2,370 labelled questions) gave 88.4% accuracy, raw log loss 0.343 and raw ECE 0.010, compared to 85.8%, 0.458 and 0.043 for the tuned 12B at 560.
At `--image-budget 560`, Qwen3.8-27B gave 86.4% accuracy and raw log loss 0.394 on that half.
The default budget and temperature scale of 1.0753299664088496 were fixed on the calibration half.
The fitted scale multiplies the text temperature of 1.0.
The reporting half gave accuracy 88.7%, fitted-temperature log loss 0.328 and ECE 0.0124, compared to 86.5%, 0.412 and 0.0247 for the tuned 12B, with a paired 95% interval for the ECE difference of -0.0234 to -0.0004 (n=2,584).
The printed-number set evaluates recognition of printed numerals on pages using balanced options and independently corroborated OCR labels; it measures a narrower ability than general document understanding.

| Reporting set | n | Tuned 12B | Qwen3.8-27B | Paired accuracy change (95% interval, points) |
| --- | ---: | ---: | ---: | ---: |
| Pooled image questions | 2,584 | 86.5% | 88.7% | +2.13 (+1.01, +3.25) |
| EuroSAT satellite images | 318 | 44.7% | 64.8% | +20.13 (+14.47, +25.79) |
| German questions | 216 | 87.0% | 96.3% | +9.26 (+5.56, +13.43) |
| Printed-number reading | 592 | 93.1% | 97.6% | +4.56 (+2.53, +6.76) |
| Fashion-MNIST clothing images | 321 | 71.3% | 62.3% | -9.03 (-13.71, -4.36) |

| One-question latency at concurrency one | n | Tuned 12B p50 / p90 | Qwen3.8-27B p50 / p90 |
| --- | ---: | ---: | ---: |
| Cold image | 100 | 155.9 / 383.6 ms | 757.1 / 3,094.4 ms |
| Cached image | 100 | 105.6 / 271.1 ms | 114.2 / 288.6 ms |

The first image read was 4.9 times slower at each model's selected size.
On the 40-question raw-to-served parity check, all top answers agreed and maximum probability difference was below 3e-16; the 12 repeated cold probes agreed exactly.
For separate text and image servers on the same 96 GB card, the allocation of 0.47 and 0.49 with `max_num_seqs=256` failed with 245 Mamba cache blocks available for the image engine.
With `max_num_seqs=128` the engines fit (95,366 of 97,887 MiB combined), the text server stayed healthy, and the image engine passed the repeated cold and parity checks again.
The image server gave p50 765.0 ms cold and 115.9 ms cached in the shared-card test.
See [running.md](docs/running.md#images-on-qwen38-27b---images-on) for the start commands.
The 6-bit MLX conversion `lmstudio-community/Qwen3.8-27B-MLX-6bit` at `05f38c1f39e2f39619653616fe8e96a5d676358e` was stopped by the memory guard during weight loading on a 64 GB Mac (16.3 GiB maximum process footprint on the cached-weight retry, zero completed reads).
The base is vLLM-only.

The tuned 12B remains recommended for image decisions given the loss on Fashion-MNIST and increased first-read latency.
The new base has no intent head, and text-only accuracy and reporting-half calibration at the smaller image budget have yet to be measured.
Its Box accuracy is in 10.15.

### 10.15 Box on Qwen3.5-9B and Qwen3.8-27B

Qwen3.8-27B finds objects in generated scenes almost as well as Gemma 4 12B and better than Qwen3.5-4B, and answers Box questions with the same wire as the 4B.
Qwen3.5-9B matches the 4B on this set, but on plain pictures it writes its box in the picture's pixels instead of the 0-1000 grid the server reads, so its boxes can be wrong with no error; Box questions are refused on it (422).

The system: decisio 0.69.0 from PyPI, vLLM 0.31.0, torch 2.13.0, transformers 5.17.0, on one RTX PRO 6000 Blackwell (96 GB, 600 W), 2026-12-26.
The three bases ran in turn on the same card, each started as a user would, at its own default image budget, with fresh compile caches:

```bash
python -m decisio.serve.vllm_engine --base qwen3.5-4b --images on --max-images 4 --deterministic-compile on --calculator off
```

with `--base qwen3.5-9b` (`Qwen/Qwen3.5-9B` at `c2022362`, budget 16,384) and `--base qwen3.8-27b` (`tachara-ai/decisio-qwen3.8-27b` at `d4a6156a`, FP8, budget 16,384) for the others; the 4B is `Qwen/Qwen3.5-4B` at `851bf6e8`, budget 1,120.
The items are the Box items of 10.1 and 10.12: the reporting half (S 207, of which 32 have no target, and R 151), one request at a time, scored as in 10.3; the calibration half (342) only fits the confidence map of the last column.
The bars were set before any read: the same statuses, error types and `x-decisio-box` header as the 4B on eight wire checks (a plain Box, a Box beside a noul question, two Boxes, a target picture in the question, and the four refusals of `docs/api.md`) and on all 358 requests; a black square in each corner of a white 480-pixel picture found at IoU 0.5 or more four times out of four; and on each part a mean IoU above that of one fixed box (the calibration half's mean box: 0.099 on S, 0.360 on R), its paired interval above 0.
The run record is `runs/2026-12-26_qwen-box-9b-27b`.

| measure | n | Qwen3.5-4B, 1,120 | Qwen3.5-9B, 16,384 | Qwen3.8-27B, 16,384 | Qwen3.8-27B minus 4B (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| S mean IoU | 175 | 0.655 | 0.642 | 0.914 | +0.260 (+0.221, +0.301) |
| S IoU >= 0.5 | 175 | 0.703 | 0.697 | 0.989 | +0.286 (+0.222, +0.353) |
| S IoU >= 0.75 | 175 | 0.497 | 0.526 | 0.926 | +0.429 (+0.354, +0.503) |
| S edge MAE | 175 | 0.040 | 0.039 | 0.008 | -0.032 (-0.041, -0.024) |
| S confidence ECE | 175 | 0.202 | 0.138 | 0.143 | -0.059 (-0.141, -0.004) |
| S absent-target AUROC, Box `confidence` | 32 absent | 0.804 | 0.879 | 0.927 | +0.123 (+0.057, +0.191) |
| R mean IoU | 151 | 0.807 | 0.815 | 0.824 | +0.017 (-0.005, +0.038) |
| R IoU >= 0.5 | 151 | 0.874 | 0.874 | 0.894 | +0.020 (-0.013, +0.053) |
| R IoU >= 0.75 | 151 | 0.762 | 0.755 | 0.795 | +0.033 (-0.020, +0.086) |
| R edge MAE | 151 | 0.028 | 0.028 | 0.025 | -0.003 (-0.008, +0.001) |
| R confidence ECE | 151 | 0.256 | 0.326 | 0.220 | -0.037 (-0.076, +0.026) |
| `confidence` ECE, all 358, raw / through a map fitted on the calibration half | 358 | 0.187 / 0.036 | 0.189 / 0.062 | 0.155 / 0.020 | |
| corner probe | 4 | 4 of 4 | 0 of 4 | 4 of 4 | |
| time per Box question, median | 358 | 440 ms | 684 ms | 1,255 ms | |
| server start | 1 | 351 s | 260 s | 511 s | |

- The intervals are paired 95% bootstrap intervals over the same items (10,000 resamples; items with and without a target resampled together).
  Against the 4B, the 9B's differences are inside the noise on both parts (S mean IoU -0.013, -0.049 to +0.023; R +0.007, -0.012 to +0.027), except a better absent-target AUROC (+0.075, +0.021 to +0.132) and a worse confidence ECE on R (+0.069, +0.019 to +0.134).
- On generated scenes the 27B is near Gemma 4 12B at 560 (mean IoU 0.914 against 0.925 in 10.3, 98.9% of boxes at IoU 0.5 or more against 98.9%); on photographs all three Qwen bases are within 0.02 of each other and of the 12B (0.828).
- Each base read at its own default budget, so the comparison is of the bases as served.
  97 of the set's 820 pictures are over 1,146,880 pixels, which the 4B reads scaled down to 1,120 tokens and the others at their own size; on the 48 reporting items with such a picture (40 with a target) the 27B's mean IoU is 0.859 (4B 0.700, difference +0.159, +0.087 to +0.238), and on the other 310 (286 with a target) it is 0.874 (4B 0.729, +0.145, +0.116 to +0.175), so the 27B's lead does not come from the larger pictures.
- All three answered every request with the 4B's statuses, error types and header form, and none wrote an absent reply (Qwen's reply starts inside the list the server writes, `docs/box.md`).
- `usage.output_tokens` was 126 or 127 at the median for one Box question on every base: the reply (at most 32 tokens) and the decodes of the likeliest other digits (`docs/api.md`).
- **Why the 9B is refused.** It failed the corner check, and a check after the bars were set shows why: a black square in the lower right quarter of a plain white picture of side 320 to 1,280 pixels.
  The 9B wrote the square's position in the picture's pixels: at 800 pixels its box is the pixel reading of the square exactly (IoU 1.0) and 0.06 against the truth; at 1,000 pixels, where the two readings coincide, it is right (0.89); at 480 pixels it is 0 against the truth.
  The 27B was on the 0-1000 grid at every size (IoU 0.92 against the truth at each).
  On this set the 9B was on the grid nearly always (of the present reporting items with one picture, 212 fit the grid and 3 the pixels; the 4B: 216 and 1), so the set alone would not have shown it.
  The server cannot tell from the reply which grid the model used, so a 9B box can be wrong with a 200 and no flag.
  Box on the 9B stays refused until its reply can be put on one grid and measured again.
- The 9B was not measured on a Mac; the refusal applies there too.
