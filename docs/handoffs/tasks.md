<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright contributors to the decisio project -->

# Handoff: per-task corrections on `/v1/systemone`

How a deployment teaches the server about its own tasks, from labelled examples, and what the server does with them.
This is the reference; `docs/tasks.md` is the guide for a first-time user, and `examples/tasks/` a runnable walk-through.
Code: `decisio.serve.tasks`, `decisio.serve.abstention`, `decisio.serve.temperature`, `decisio.serve.hidden_engine`, the routes in `decisio.serve.systemone.add_routes`.

## What a task is

A task is one question's option list: the question type and its options (keys and descriptions) in the served order, plus the instructions for yes/no and score questions, whose options alone do not identify a task.
Any change to the list is a new task and is registered again.
A task is valid only for the model and the rendering it was fitted under (the store's fingerprint: served name, model directory, padding, `--hide-index-keys`, `--desnake-labels`); tasks fitted under another fingerprint are not applied.

## Registering

`POST /v1/tasks` with `{"id": ..., "examples": [{"request": <a /v1/systemone request with one question>, "answer": <key>}, ...]}`.
The server scores every example exactly as it would serve it and fits, with the reference implementations unchanged:

- **Calibration** (`decisio.readout.calibration`), two methods by the number of labelled examples in the request (counted before a certificate's held-out split):
  - *Fewer than 50 examples, or any base but Gemma 4 12B:* one bias per option on top of the question's temperature, softmax(log p / T - bias), fitted and judged on the tempered readout and kept only if 5-fold cross-validation on the examples shows a clear gain; otherwise the task stores it as off and serves exactly as before. At least 10 examples; about 20 recommended.
  - *50 or more examples on Gemma 4 12B (every repository and format), choice and yes/no, no head* (candidate C, `fit_c_prior`, from 0.54.0): the temperature and a bias per option fitted together by maximum a posteriori at four spreads of the bias's prior (`C_GRID`), with log T held close to the question's own temperature (`TB_TAU`), and the four fits mixed by their Laplace evidence: served p = sum of w_j softmax(log p / T_j - b_j). It is always applied: there is no keep-or-drop gate. The label review's folds are calibrated the same way.
  The record stores the temperature it was fitted at; a record fitted at another T (before 0.52.0, at 1), or a gated-bias record of 50 or more examples where the C fit now applies, is not applied (`certified_reason: calibration_refit`) until the task is registered again.
- **The intent head** (`decisio.readout.intent_head`): a linear correction from the hidden state at the answer position, for questions of at least 10 options with at least 2 examples of every option (`MIN_PER_OPTION`; it was 5 before 0.36); the L2 penalty is cross-validated on the examples, and "no head" is one of the candidates. A kept head carries a temperature T (`head.temperature`, with `head.temperature_cv`: out-of-fold log loss and ECE without and with it) and is served as `softmax(logits / T)`; T is fitted on the head's out-of-fold logits (five folds, each refitted at the chosen penalty), searched on log T within 0.2 to 20, and never on held-out examples. A record without a temperature serves as T = 1, so tasks stored before this load and answer as they did; the fit digest a certificate names includes T, so a certificate made on a head without one is not carried over to a head with one.
  Where a head applies, calibration is not stacked on it.
  The head is bound to its option order and is refused with two-order averaging.

`GET /v1/tasks` lists the tasks (`?full=1` with the heads' arrays, the form `--tasks-file` and `POST /v1/tasks/import` load); `DELETE /v1/tasks/{id}` removes one.

## Certification and the monitor

A task registered with a `certify` block also stores a **certificate** (`decisio-certificate/1`, `decisio.readout.certify`) and the **baseline of an answer-mix monitor** (`monitor`, `decisio.serve.monitor`); both are in the task's export and load back unchanged.

- **The held-out split.** The certificate is made on examples the fit has not seen: a separate `certify.examples` list, or `holdout` (default 0.5) of `examples`, chosen by a rule that does not depend on their order (examples with the same input stay together; groups are ordered by the sha256 of the task id and the input; the first groups certify). The calibration and the head are fitted on the rest only. The stored `split` names the method, the sizes and the 16-hex-digit digests of the fit examples' inputs; re-certification refuses any example sharing an input with them.
- **The procedure** is Learn-then-Test with a fixed-sequence arm and a Bonferroni arm, each given half of `delta`, and Clopper-Pearson upper bounds (the shad0w package's `auto` controller, written out in `decisio.readout.certify`). Confidence is the top probability of the answer as served (after the task's correction and `--noul-commit`). Score questions are not certified. The fewest held-out examples that can certify anything is `certify.minimum_examples(alpha, delta)`: 59 at alpha 0.05 and delta 0.1.
- **The serving-stack fingerprint** (`decisio.serve.stack`): the decisio version, base, repository and revision, the engine and its version, the card or device, quantisation, the attention backend, cache units, a hash of the token rows built for a fixed probe question (tokenizer, chat template, system turn and rendering), the temperatures, the serving flags (orders, multi-question, pad policy, rendering, abstention, `--noul-commit`, head engine) and a digest of the task's own fit. Its sha256 is `certificate.stack_sha256`; a server whose fingerprint differs certifies nothing for the task until `POST /v1/tasks/{id}/certify`.
- **The traffic monitor** (`decisio.serve.monitor`) has two signals per certified task, kept in memory (never the question, the state or the option names; the counters start again with the server).
  The *answer mix* compares the option each of the last 500 answers chose with the certification examples' mix every 100 answers once full, by total variation distance, against a line fixed at certification (the 99.9th percentile of the same distance between two independent resamples of the examples, 2,000 draws); it only reports.
  The *confidences* run a CUSUM on how often an answer's top probability falls below the 5th percentile of the certification examples' (0.16.0 and later): normal up to 1.3 times their share, an alarm at 2.5 times, with a limit simulated at certification; a dynamic task's unseen-options share is a third signal.
  When the confidence or unseen-options alert is on, the task's status reads `traffic_changed` (and `decisio_task_state` in `/metrics`) and, by default, every answer is `certified: false` with that reason until it clears: the certify block's `suspend_on_alert` (default true; `false` only reports) decides.
  `POST /v1/tasks/{id}/certify` keeps the old `suspend_on_alert` unless the call names it.
- **Label review** (`decisio.readout.label_review`, 0.53.0): the registration response of a choice or yes/no task of at least 20 labelled examples on Gemma 4 12B carries `label_review`, the examples whose label looks wrong (the task fitted on the other four fifths gives the label 2% or less and another option 90% or more). It covers `examples` and `certify.examples` together, changes no label and stores nothing. docs/tasks.md, "Label review".
- **The fast table** (opt-in, `decisio.serve.fast_table`): a cheap student in front of decisio, whose certificate is the cascade's (the table's threshold, then decisio's on the requests it defers, from the held-out labels; `decisio_only` is what serves when the table is off) and which has its own monitor (an agreement CUSUM, suspended fleet-wide through a shared store). A task with no labels can learn its table from decisio's own answers (`"learn": true`); its certificate is then agreement with decisio, not correctness. Reference: docs/tasks.md, "A fast table in front of decisio" and "A fast table that learns from traffic".

## The head's hidden state

The head needs the final-norm hidden state at the answer position, which vLLM's generate path does not return.
The serving engine runs decisio's hidden-readout class, and the server reads the state one of two ways (`decisio.serve.vllm_engine.single_engine_reader`):

| | The tap (every base, engine in the server's process and one tensor-parallel rank: the default) | Reserved columns (a separate engine process, or several tensor-parallel ranks) |
| --- | --- | --- |
| How | The class keeps the answer-position rows; a vLLM logits processor stores those of the head question's own request (decisio.vllm_plugin.tap) | The class writes the hidden state into reserved logit columns, read in one request per chunk of them (docs/design/hidden-state-readout.md) |
| Requests per head question | one, the plain question's own | the plain readout's and one per chunk (five on the 12B) |
| Head question, client time (12B, one RTX PRO 6000) | 55.2 ms | 150.9 ms |
| Other questions | unchanged, bit for bit (300 plain and 8 image questions) | unchanged, bit for bit (1,400 of 1,400 suite answers) |
| The hidden state | the forward that produced the question's letters | a re-read of the prompt from the prefix cache, 1.5 to 4.5% apart |

A head records the reader it was fitted on; on a tap server a head fitted on the reserved columns is not applied until the task is registered again (`head_refit`).
The two readers give the same declared choice on every evaluation item of the stored intent readouts (BANKING77, 150 items; CLINC150, 100 items; `tests/data/intent_readouts`), each fitting its own head from its own reading of the same hidden states, with probabilities within 1e-2 (`tests/unit/test_head_modes.py`, M3).
Two-engine mode (`--head-engine`, a second copy of the model in vLLM's pooling mode) is removed.

## The residual head

`decisio.readout.residual_head`, stored beside the intent head as the task's `head_v2` (format `decisio-residual-head/1`).
A choice task of 3 or more options, on Gemma 4 12B, whose intent head is not applied (fewer than 10 options, fewer than 2 examples of an option, or its cross-validation declined it), with more than 50 labelled examples in the request (`n_request`, before a certificate's held-out split), and whose options are not positional (below), can serve

    p = softmax(log p_base + alpha * (x @ A + c))

where `p_base` is the distribution the task serves without it (the calibration where applied, else the temperature), `x` is the mean of the layer-36 states over the request's state tokens (the tap's `state_mean`, read once per state in a request of its own with its own cache salt), and `A`, `c` fold the head's standardisation and projection (float64, so the folded form equals the fit).
`intent_head.fit_linear` fits it on `log p_base` of the fit examples (offset), with the same 5-fold penalty choice and a "no head" option; `alpha` in [0, 2] is fitted on that fit's out-of-fold residuals, then multiplied by `clip((n_request - 50) / 150, 0, 1)`.
The 12B's engine reads the layer-36 state mean by default (`vllm_engine.with_default_state_mean`: bf16 `gemma-4-12b`, the tap on, `--engine` naming no tap layers); no other base does.
It is off (the task serves `p_base`, the same array) when the engine reads no layer-36 state mean, when the base is not `gemma-4-12b`, when the question is not a choice question of 3 or more options, when the options are positional, when the intent head serves, at 50 examples or fewer, when the cross-validation prefers no head, when the fitted `alpha` times the weight is 0, and for a request with two orders, thinking, or images.
A task registered before the record existed has no `head_v2` and serves as before; so does one whose record is off, and one whose calibration is stale (`calibration_stale`) or whose intent head is stale (`head_stale`).

**Positional options** (`residual_head.positional_options`): every option key is a single letter or digit, and every option's description, lower-cased and without the key, the words option, choice, answer and letter, and punctuation, is empty (a missing description is empty).
The labels are then slots for options that are in the question's text, and a head fitted on them learns which slot to trust.
The task keeps the base answer and its record says so (`applied: false`, `reason`).

The record: `applied`, `reason`, `layer` (36), `reader` ("tap"), `K`, `options` and `options_sha256` (it serves only the option list it was fitted on, in that order), `n_examples` (the fit examples) and `n_request`, `weight`, `lambda`, `cv_logloss`, `alpha_fitted`, `alpha` (served), `inputs_sha256` (a digest of the state means read), and, when applied, `A` (d x K) and `c` (K).
The fit digest of a task with a certificate includes it, so editing it suspends the certificate as editing the calibration does.
Registration, certification and label review read the state means through `SystemOne.state_mean_read` and serve through `served_rows`, the same function serving uses; the label review's folds fit and apply the head on top of each fold's calibration.
Certification from traffic labels does not read the head: its score is the label-free readout of the plain readout (`labels.label_free`, taken before the calibration and the head), and its certified answers are served with it; only answers it does not certify are served with the head.
Not re-measured: the weight between 51 and 99 examples, and the label review's fold rule above.

## The global temperature

`/v1/systemone` serves a question's plain readout as `softmax(log p / T)` with T = 1.506 (`--temperature`; 1 switches it off, bit for bit), and choice questions at their own T = 1.370 (`--temperature-choice`; `--temperature-noul` and `--temperature-score` exist and are unset, so those types take the global T).
Both were fitted on the suite's plain readouts under the served prompt of 2026-10-03; under the compact layout the one T was 1.307.
It never changes the chosen option.
A registered task's calibration or head replaces it; the image route is not tempered; `/v1/answer` is the raw readout.
How T was fitted, and where it helps and hurts, is in EVAL_CARD.md: on the Decision Index it lowered ECE on MMLU-Pro, BANKING77 and GPQA Diamond and raised it on CLINC150+OOS (0.031 to 0.170, 151 options).

## Re-registration after the 2026-10-03 prompt change

The served prompt changed on 2026-10-03 to the spaced layout (`--prompt-tail spaced`: blank lines around the lettered options and one closing line asking for the chosen option's letter alone; yes/no questions as a two-option letter choice with the sides named, `--noul-rendering letters-keys`).
The layout enters the task fingerprint and the yes/no rendering enters a yes/no question's task key, so tasks fitted under the earlier compact layout load but are not applied, with a start-up warning.
Register them again from the same examples, or serve them unchanged with `--prompt-tail compact --noul-rendering words`.
`--mode packed` reads the compact layout only and needs `--prompt-tail compact`.

## Committed yes/no answers

`--noul-commit` (off by default) is an output transform on yes/no answers (`systemone.commit_noul`): P(yes) strictly between 0.20 and 0.80 is reported as 0.80 if it is above 0.5 and as 0.20 otherwise, so an answer at exactly 0.5 stays no, as the served tie-break has it; outside the band nothing changes.
It runs last, after the temperature or a task's correction; answers decided by an abstention task keep their own probabilities; choice and score questions are untouched.
The served answer never changes, its calibration does.
Measured on 1,474 yes/no items at the served default (`runs/2026-10-03_noul-commit/`):

| | Accuracy | Committed accuracy | Inside 0.20 to 0.80 | Log loss | ECE, tie-robust |
| --- | ---: | ---: | ---: | ---: | ---: |
| served | 83.9% | 67.2% | 25.7% | 0.3977 | 0.044 |
| `--noul-commit` | 83.9% | 83.9% | 0.0% | 0.4145 | 0.078 |

Under the compact layout (yes/no in words, T 1.307) the same items gave 81.4% accuracy with 34.3% inside the band, and the transform moved log loss from 0.4124 to 0.4379 and ECE from 0.033 to 0.072.

Committed accuracy counts an answer right only if it is at or beyond the band's edge on the right side.
On JevBench v1.5, which scores a yes/no answer inside the band as no answer, the yes/no competence rose from 13.66 to 79.57 and I_open A from 49.39 to 71.36 (under the compact layout: -10.9 to 59.15, and 42.69 to 66.04).
Use it only where a scorer or a downstream rule needs a committed probability; anything that reads the probability as a probability is better served without it.

## Abstention

`POST /v1/abstention/tasks` registers a threshold on an abstain option's probability (`decisio.serve.abstention`): the customer's own option (for example "out of scope") or one the server appends (`--abstain-option`, answered through imajev's `unknown_probability` and `abstained` fields).
A task matches by `match`: `option_set` (the question's exact option list), `option_keys` (the question's set of keys alone, for items that share their labels and not their texts: the keys A to D and `idk` over item-specific answers; the whole key set, not the abstain key alone, because the abstain option's probability moves with the number of candidates) or `imajev_extension`. Examples that do not share the match identity are refused with 422.
The threshold is fitted from labelled examples that include unanswerable ones, with leave-one-out cross-validation and an acceptance rule that keeps the plain behaviour when the examples do not justify it; it decides on the distribution after the temperature or the task's correction.

## Exact ties

The declared choice is the most probable option; among options with exactly equal probabilities, the key that sorts first in Unicode code-point order (`systemone.top_index`).
JSON objects are unordered and some clients serialise with sorted keys, so the choice must not depend on the order of the keys on the wire (`tests/unit/test_ties.py`).

## Checking what the server did

With `--debug-readout`, a request may send `x-decisio-debug: readout` (the readout before any task and the path taken) or `hidden` (also the hidden state); registration returns the examples' readouts the same way.
The response headers `x-decisio-route` and `x-decisio-tasks` name the route and the tasks applied, and the body's `decisio_debug` field carries the debug readout.
Task records written before the project's rename (their format ids and, for the Qwen base, the served name they were fitted under differ), still load and apply (`decisio.names`).
