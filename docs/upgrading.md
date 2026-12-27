<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright contributors to the decisio project -->

# Upgrading

What changes for a running deployment from one release to the next, newest first.
The changelog (`CHANGELOG.md`) lists every change; this page is for the ones that change what a deployment serves.

**After any upgrade, certify certified tasks again.** A certificate covers one task on one serving setup, and the setup it is checked against includes the decisio version, the engine and its version, the card and the checkpoint (`docs/tasks.md`, "Certified answers"): after an upgrade the old certificate is suspended (`serving_stack_changed`) until `POST /v1/tasks/{id}/certify` makes it again.

## Unreleased: tasks fitted state first answer header requests, and a task can keep its question list

- **A task fitted under the plain layout (state first) now applies to header requests too.**
  Its questions are read state first, as the task was fitted and certified; the request's other questions keep the request's layout, so their answers do not change (`docs/tasks.md`, "Which layout a task reads").
  Before, such a task applied only to plain requests, and a header request was answered without it (`layout_mismatch` when it was certified).
  A header request with questions of both kinds is read in two parts, one per layout, and says so in `x-decisio-layouts`; its stages sum both parts.
- **Image tasks, and abstention tasks with image examples, take `"layout"` at registration** on `--images on`, as text tasks do: absent, they are fitted under the server's layout, as on 0.70.0, so image tasks registered on 0.70.0 serve as before.
  Before, an image abstention task with a `layout` was refused with 422; on the `--image-model` route it still is.
  `"layout": "plain"` fits one state first: N questions about a picture then share the picture's read, and the residual head's state mean is read once per picture.
- **A task registration takes `"header_questions"`** beside its examples: the task's question is then read on that list's header at registration, certification and serving, so the certified questions of one request share the header and the state (`docs/tasks.md`, "A task's question list").
  A task registered without it is read as before.
  It is served on the Mac (`--backend mlx`) only; on vLLM such a registration is refused with 422, because a read from the prefix cache there can move the last digits of a certified answer.
- **On vLLM, a single question about a picture whose state the engine already registered sends no second warm-up**, as a single text question already did: on the 12B a certified image question read state first now costs 15 to 20 ms past the first instead of about 40.
  Answers are the same; nothing to do.
- **What a certified task costs per request, and the ways round it,** are in `docs/tasks.md`, "Make task requests fast".
- **Text tasks registered on 0.70.0 or earlier serve as they were fitted**: a header task under the header, a plain task state first.
  None is served under a layout it was not fitted under.
- A server whose only plain tasks are image abstention tasks is no longer held at the plain layout.

## Unreleased: text abstention tasks are fitted on what is served, and every task needs a sign test

- An abstention task with an option the server appends (`{"append": ...}`, `match: "imajev_extension"`) on text requests is now fitted on what the server serves: both reads at the question type's temperature (and choice band), and the plain question in the server's rendering with its readout task (#643).
  Before, both reads used the global temperature, and the plain question was read in words with no readout task.
  On a tuned repository these differ: on the tuned Gemma 4 12B the global temperature is 3.592, while choice questions are served at 1.0835 and yes/no questions at 1.4339, in letters.
- **Register such tasks again.** A task registered before keeps its stored threshold, which was fitted on other probabilities than the ones it decides; registering the same examples again may keep a different threshold or none.
  Tasks with a declared option (`{"key": ...}`) were already fitted on what is served; only the sign test below changes them.
- A server with one temperature and yes/no questions in words (the defaults without a tuned repository) fits exactly as before.
- **Every abstention task, text or image, now also needs a sign test** to keep its threshold: leave-one-out, its wins against its losses over the question served without it must pass a one-sided exact sign test at 0.01 (`docs/tasks.md`, "When an abstention threshold is kept").
  A task whose threshold was kept on a margin of one or two examples is kept plain when it is registered again.
  Records gain `acceptance`, `loo_wins`, `loo_losses` and `sign_p` in `config`.
  A task registered before keeps its stored decision until it is registered again.
  This replaces the note below that text abstention tasks keep their rule: since this change they take the image tasks' rule.

## Unreleased: abstention thresholds on requests with images

- On a server whose base reads images itself (`--images on`), `POST /v1/abstention/tasks` now takes examples with images and registers a task for requests with images, with a declared or an appended abstain option (`docs/tasks.md`, "Abstention on image requests").
  Before, such examples were refused unless the server also ran `--image-model`.
- **A text abstention task no longer decides a request with images** on an `--images on` server.
  Before, it did whenever the request asked its question, with a threshold fitted on text, although the docs said no threshold applied there.
  A request with images that relied on it is now answered without a threshold: register an abstention task on image examples for it.
- An image abstention task is accepted only when its leave-one-out gain also passes a one-sided exact sign test at 0.01; its record carries `"route": "image"` and the test's counts.
  Text abstention tasks keep their rule, and text records and answers are unchanged.
- A server whose images are read by `--image-model` is unchanged.
- Two counters are added: `decisio_abstention_answers_total` (route, abstained) and `decisio_abstention_registrations_total` (route, applied) (`docs/monitoring.md`).

## Unreleased: the residual head on every Gemma 4 12B, and `--residual-head on`

- The residual head now serves on FP8 Gemma 4 12B (`--base gemma-4-12b-fp8` and every repository that declares it) for text and image tasks, as on bf16 (`docs/tasks.md`, "Which 12B models get it").
- On a Mac (`--backend mlx`) a Gemma 4 12B server now reads the text state mean itself, so text tasks get the head there too, with no setting; before, only image tasks did.
- New flag `--residual-head on|off` (default `off`).
  `on` adds the two layer-36 keys the head reads to the engine setting in effect: the default one, or your `--engine`, whose other keys are kept.
  Starting with `--engine '{"additional_config": {...}}'` alone, as these notes said before, replaced the default engine setting and so dropped its `compilation_config` (`max_cudagraph_capture_size` 4096); use the flag instead, or repeat that key in your `--engine`.
  The flag is refused on a base the head is not measured on; the raw `--engine` keys keep working.
- Tasks registered on a server that could not read the head (FP8, or text on a Mac) serve as before, with no head, until they are registered again.
- The flag changes only the engine setting a server starts with: a server started with `--residual-head on` serves what one started with the default engine setting plus the two keys serves.

## Unreleased: the residual head on image tasks

- On Gemma 4 12B with `--images on`, an image task registered from more than 50 labelled examples can now get a residual head, as a text task can: for choice questions of 3 or more options and, on images only, yes/no questions (`docs/tasks.md`, "On image tasks").
  Cross-validation keeps it only where it helps, and its record (`head_v2`) says why when it does not.
- On vLLM it needs the same setting as the text head, now `--residual-head on`; on a Mac it needs nothing.
- Image tasks registered before serve exactly as they did, with no head, until they are registered again.
- Text tasks are unchanged: a text yes/no task still gets no residual head.
- Two counters are added: `decisio_teach_residual_head_answers_total` and `decisio_teach_residual_head_registrations_total` (`docs/monitoring.md`).

## Unreleased: qwen3.8-27b from its decisio repository

- `--base qwen3.8-27b` with no checkpoint named now downloads `tachara-ai/decisio-qwen3.8-27b` at the revision this release pins, instead of `Qwen/Qwen3.8-27B-FP8`.
  Its weights are a byte-for-byte copy of Qwen's at the base's pinned revision (every file's sha256 is in its `SHA256SUMS`), so answers do not change.
- Tasks are named for Qwen's checkpoint on both, so registered tasks keep serving.
- To keep downloading Qwen's repository, start the server with `--model Qwen/Qwen3.8-27B-FP8`.

## Unreleased: task calibration on the stock Gemma 4 31B

- On the stock FP8 checkpoint served by `--base gemma-4-31b`, registering a choice or yes/no task with at least 50 labelled examples fits the temperature and per-option bias together. Label review runs on Gemma 4 12B only.
- If an existing task kept the earlier gated-bias fit and now qualifies for the new fit, the server serves the base distribution pending registration. Its certificate reports `calibration_refit`. Register the task again with `POST /v1/tasks` and include its certification settings to make a certificate for the new fit.

## 0.60.0: the tuned 4B on a Mac is served calibrated

### What changed

- **`--image-budget` on Qwen3.5-4B** (the base, `tachara-ai/Decisio-mini-4b-v1` and its Mac conversions): 70, 140, 280, 560 or 1120 tokens at most per picture, default 1120. Before, a picture was read at up to 16,384 tokens: a 1,920 by 1,080 picture is now read at 1,100 tokens instead of 2,040, and `usage.input_tokens` and `/health` `images.pixels` follow. A picture over 200 to 1 in shape is refused as an invalid image.
- **Box questions on Qwen3.5-4B**, on vLLM and on a Mac (`docs/box.md`); `/health` `images.box` is true there. The accuracy is measured and below Gemma 4 12B's on generated scenes (`EVAL_CARD.md` 10.12); on a Mac a Box question takes about 7 s.
- **`tachara-ai/Decisio-mini-4b-v1-mlx8-calibrated` is the Mac build of Decisio-mini-4b-v1:** the same 8-bit weights as `tachara-ai/Decisio-mini-4b-v1-mlx8`, with the calibrated flavor (the temperatures fitted for the weights, choice 1.337 and yes/no and score 1.861, and no yes/no commit rule), the calculator on, and the vision tower for `--images on`.
  It is served as `Decisio-mini-4b-v1-mlx8-calibrated`.
  Its answers have the same top option as the commit flavor's, and its probabilities differ only by the temperatures and the commit rule.
- On a Mac the vision tower is downloaded from this repository, at the revision this release pins, instead of from `-mlx8`; the bytes are the same.

### What to do

- Start new Mac deployments with `--backend mlx --base tachara-ai/Decisio-mini-4b-v1-mlx8-calibrated`.
- A server that reads many large pictures on the 4B and wants the old, uncapped reading has no flag for it; the largest budget, `--image-budget 1120`, is the default and the nearest.
- A deployment that serves `tachara-ai/Decisio-mini-4b-v1-mlx8` (or its first name) keeps working at its pin and gives the same answers as before.

## 0.59.0: Qwen3.5-4B reads images

### What changed

- **`--images on` serves qwen3.5-4b** (the base, `tachara-ai/Decisio-mini-4b-v1` and its `-mlx8` conversion): the engine that reads text reads the pictures too, on the vLLM server and on a Mac (`docs/api.md`, "Images on Qwen3.5-4B"); before, the flag was refused on this base.
- On vLLM the engine is then the checkpoint's multimodal class, in a head-capable form, so text requests keep the intent head.
- On a Mac the vision tower comes from the add-on files in `tachara-ai/Decisio-mini-4b-v1-mlx8`, downloaded once at the revision this release pins and checked by sha256; a text server downloads nothing more.

### What to do

- Nothing: without `--images on` a server is unchanged, and text answers are the same as before.
- To read images, add `--images on` (and on a Mac install the `mlx-images` extra).

## 0.58.1: the tuned 4B is Decisio-mini-4b-v1

### What changed

- **The tuned Qwen3.5-4B's repositories have new names:** `tachara-ai/Decisio-mini-4b-v1` (bf16, vLLM) and `tachara-ai/Decisio-mini-4b-v1-mlx8` (8-bit MLX, a Mac), each pinned at the commit that renamed it.
  Their weights and settings are unchanged; the served names are `Decisio-mini-4b-v1-commit` and `Decisio-mini-4b-v1-mlx8-commit`.
- **The first names still work:** `--base tachara-ai/Decisio-4b-tuned-v1-commit` and `--base tachara-ai/Decisio-4b-tuned-v1-mlx8-commit` serve the renamed repositories at the new pins, and 0.57.0 and 0.58.0 keep serving their own pins through the Hub's redirect.

### What to do

- Nothing: a server started with a first name keeps its answers; use the new names in new deployments.

## 0.58.0: the tuned Qwen3.5-4B on a Mac

### What changed

- **`--backend mlx` serves qwen3.5-4b** from an MLX conversion of a tuned 4B (`docs/running.md`, "Mac with MLX"); before, it refused the base.
- `hub tuned-config --mlx-conversion` takes a full fine-tune (`--trained-weights`, `--blend-lambda`) and records the conversion beside the blend; the weights method of such a file names the trained weights and the blend, where an adapter base's names the adapter and the merge (unchanged, so the published MLX repositories of the 12B still check).

### What to do

- Nothing for a running deployment: the vLLM build, the other bases and their answers are unchanged.

## 0.57.0: a tuned Qwen3.5-4B, served with the calculator

### What changed

- **A full fine-tune of qwen3.5-4b can be a tuned repository** (`docs/running.md`, "Shipping a tuned model").
  Its `decision_config.json` records the fine-tune in `tuned.blend` (the trained weights' sha256 and tensor count, lambda, and the arithmetic: the trained tensors as stored at lambda 1, a blend in fp32 rounded once to bf16 below it) in place of an adapter and a merge, written by `hub tuned-config --base qwen3.5-4b --trained-weights FILE --blend-lambda X`.
  Its `defaults` are any tuned model's, so the calculator block format and its reader, the layout, the temperatures, the commit setting and the flavor come from the file, and `--base <repository>` shows the model the calculator block it was trained with, with no other flag.
- **`tachara-ai/Decisio-4b-tuned-v1-commit`** is the first such repository, served at a pinned revision: `--base tachara-ai/Decisio-4b-tuned-v1-commit`.
- An older decisio refuses such a repository by its base.

### What to do

- Nothing for a running deployment: the bases, the other tuned repositories and their answers are unchanged.
- To serve the tuned 4B, start a vLLM server with `--base tachara-ai/Decisio-4b-tuned-v1-commit`.

## 0.57.0: a residual head on the 12B for choice tasks of three or more options

### What changed

- **A choice task of 3 or more options that the intent head does not serve can get a residual head, on Gemma 4 12B only** (`docs/tasks.md`, "The residual head").
  It is a linear correction fitted at registration on the mean of layer 36's states over the request's state tokens, on top of what the task served before (its calibration, or the temperature alone), kept only when cross-validation on your examples prefers it.
  It is off at 50 labelled examples or fewer, counts for part of its fitted weight from 51 and fully from 200, and a task it is off for is served exactly as before, bit for bit.
- **It needs the engine to read layer 36's state mean**, which is off by default: start the server with `--engine '{"additional_config": {"decisio_tap_layers": [36], "decisio_tap_state_mean_layers": [36]}}'`.
  Since the release after 0.68.0, `--residual-head on` does this without replacing the default engine setting.
  On a server without it, tasks register and serve as before, and each task's new `head_v2` record says why it has no head.
- Where the intent head serves a task (10 or more options, at least 2 examples of each, its cross-validation passing), the task is served exactly as before.
- **Tasks whose options are positional letters or numbers keep the base answer** (every option key a single letter or digit, and no description beyond it): the options are in the question's text and a head would learn only which slot to trust.
  Yes/no, score, two-option and dynamic-option tasks and every other base are not given the head.
- **Measured** offline on stored 12B reads: English fixed-label tasks gained about 2.0 accuracy points at 200 labelled examples; multilingual fixed-label tasks showed no loss in any tested language and small gains in most (a median of about 0.7 points at 200 examples across 25 topic- and sentiment-classification languages, larger on three native-language sets).
  Nothing was measured on other bases, other question types or other languages, and no claim is made for them.
- A task record gains an optional `head_v2` (format `decisio-residual-head/1`, beside `head`); records stored without it load and serve as before.
  The certificate from examples and the label review are made on the distribution the task serves, so they include the head, and the task's fit digest names it.
  Certification from traffic labels does not read the head: it certifies on the label-free readout and serves its certified answers with it, so the head is in no certified answer of that route.

### What to do

- Register tasks again (and certify the certified ones again) to fit the head; a task registered before this release is served as before.
  To use it, start the 12B engine with the state-mean flag above; the tap's extra work is one forward of each new state without the prefix cache, kept for that state's later questions.
- Residual risks, in one place: a small calibration worsening is possible on some topic- and sentiment-classification tasks, and a calibration offset of about one point was measured on one English task.
  The head can also be kept by chance where a state carries nothing the labels need, with a small fitted weight.
  Not re-measured: the weight between 51 and 99 labelled examples, and the label review's fold rule as shipped (its folds apply the head only where registration could fit it).
  If a task's answers move in a way you do not want, register it with 50 examples or fewer, or on a server without the flag, and it serves as before.

## 0.56.0: an erasure recomputes a certificate from traffic labels; answers that age out are dropped from it

### What changed

- **A certificate from traffic labels is made again when an answer of its cohort is erased** (`docs/tasks.md`, "Erasure").
  The erased answer counts as wrong at confidence 1, so erasing labels never makes a certificate better; the new certificate names the one it replaces (`recompute_of`), which is withdrawn at once, whether the new one certifies or not.
- **Answers that age out under `ttl_days` are dropped from the cohort, not counted wrong**, and the certificate is made again on the smaller cohort (`counts.aged`): a certificate weakens as its labels age out, and certifies nothing once too few are left.
- An erased drawn answer leaves a tombstone with nothing of its content (a keyed digest, times, epoch, stack, language tag, option count, which slices drew it); the registration's `labels.stores` lists it.
- The label monitor counts an erased drawn answer as missing, and the average-error calibration counts an erased audit answer as wrong.
- The status shows the certificate in force with `cohort_size` in place of its cohort.

### What to do

- With `ttl_days` set on a task that certifies from traffic labels, set it past the time a certificate should serve, or expect to certify again (the next look, or a new certify request).

## 0.56.0: erase events keep a keyed digest of the request id, never the id

### What changed

- **An erase event keeps a keyed digest of the request id it erased** (HMAC-SHA256 under the task's draw salt), not the request id; the label log names every answer by keyed digest now, so no erased request id is kept anywhere in it.
- An erase event written by 0.55.0 is honoured as before, and the labels thread's first turn after the upgrade merges each such task's log once to rewrite it as its digest.
- A fit's record of the labels it used holds keyed digests too; `assert_disjoint` refuses to compare digests with (request id, question) pairs (use `TaskLabels.assert_disjoint_from_fits`).

### What to do

- Nothing.
  Expect one log merge per task with an erasure on the first labels turn after the upgrade (on a shared store, by the replica that merges).

## 0.56.0: an opt-in signed callback for the Average error (FDR) marks

### What changed

- **A task in the average-error mode can have each closed window's marks POSTed to an https URL** (`docs/tasks.md`, "The marks callback"), with `certify.callback` at registration or `PUT /v1/tasks/{id}/labels/callback`.
  It is off by default.
- Each request is signed (`X-Decisio-Signature`) with a per-task secret shown once, carries an `Idempotency-Key` per window, and is retried after 30 seconds, 2 minutes, 10 minutes, 1 hour and 6 hours before it is given up.
- The URL must be https on port 443 or 8443, and its host must resolve only to public addresses, checked at every delivery.

### What to do

- Nothing unless you opt in.
  To receive the marks, register a callback URL, keep the secret the registration returns (it is shown once), and check each request's signature on its raw body.

## 0.56.0: supported image formats

The image route accepts only PNG, JPEG and WebP and returns an `unsupported image format` error for other formats.

## 0.56.0: Qwen3.5 4B is the small base

Gemma 4 E4B support is removed.
Replace `--base gemma-4-e4b` or an E4B `--model` with `--base qwen3.5-4b` and remove any E4B checkpoint or revision flags.
Register tasks for the new model and certify them again if they need certificates.

## 0.55.0: certification from traffic labels, for a task that takes labels

### What changed

- **A task registered with a labels block and a certify block now certifies from its traffic labels** (`docs/tasks.md`, "Certification from traffic labels"). Its certification labels are drawn from live traffic above a label-free floor, and decisio certifies on them at fixed looks (`certify.looks`, default `[300]`), each at delta divided by the number of looks.
- The certificate from examples serves until the first look; the first look's certificate replaces it, whatever its certified share. Its `certificate_kind` is `"gold"`: the promise is the same, and the certificate's `procedure` (`decisio-certify/traffic-labels-fixed-sequence.v1`) names the route.
- A drawn answer whose label does not come by its due date counts as wrong, and at alpha 0.01 and 0.005 a look whose labels came back for fewer than 1 - alpha of its answers does not certify (`labels_missing`).
- A task without labels keeps its certificate from examples, and nothing is logged. A task with a fast table, or one that learns, keeps its certificate from examples too.
- In our tests on classification tasks where 30% of answers could be certified, drawing the certification labels from live traffic needed about a third as many labels as labelling at random at alpha 0.10, and under half as many at alpha 0.05. This is a measured saving, not a promise, and it applies to tasks whose most confident answers are almost always right.
- On the hard multilingual tasks we tested (60-option intent sets and paraphrase detection), certified coverage stayed small: the largest share at alpha 0.05 was 4%, with up to 2,000 labels.
- At alpha 0.01 and 0.005, none of those multilingual tasks reached a certificate with up to 2,000 labels, so we make no saving or coverage claim at those levels.
- Not built in this release: recomputing a certificate after a label it used is erased.

### What to do

- Nothing for a task without labels. To certify from traffic labels, register the task with a labels block and a certify block, and label the answers the queue asks for.

## 0.55.0: Average error (FDR), opt-in marks on windows of answers

### What changed

- **`"certify": {"mode": "average_error", "alpha": 0.05, "window": 250}`** asks a task that takes labels for marks on windows of its logged answers instead of a certificate (`docs/tasks.md`, "Average error (FDR), opt-in"). It is refused without labels.
- Its promise, at alpha 0.05: "On average over the labelled examples and over windows of answers like this one, at most 5% of the answers marked in a window are wrong. A particular window can have a higher share. Marks are given when the window closes."
- It is not a certificate: no answer is ever `certified: true` in this mode, and its `delta` is `null`. A marked answer is the label-free readout's top option, which can differ from the answer the task served.

### What to do

- Nothing unless you want the mode: then register with it and read the marks from `GET /v1/tasks/{id}/labels/export?view=marks`.

## 0.55.0: a certified fast table is judged on whole-request time on the replica's own traffic

### What changed

- **While a certified task's fast table answers, one block of 20 questions in every 10 blocks is answered by decisio alone**, to measure what the table saves in whole-request time on the replica's own traffic, its CPU cost to the other requests on the host included. When the saving's 90% upper bound falls under the task's `min_saving`, the replica falls back to decisio (`timing`).
- While the table is off for speed, or on a new stack, its features are not computed at all: the shadow timing on every tenth request is gone. Short trials at a growing interval (200 questions, doubling to 3,200) take it back after three trials in a row each save `min_saving`.
- `status.fast_table.switchback` gives the comparisons, the mean saving and its bound; a task that learns logs the blocks decisio answered alone as `no_table` rows.
- Learned tables timed on shared-store replicas keep the earlier timing in this release.

### What to do

- Nothing. Expect about one question in ten of a task with a live table to be answered by decisio.

## 0.55.0: a fast table under `auto` keeps the static student unless the encoder saves more than 10 points more

### What changed

- **`{"kind": "auto"}` keeps the static student unless the encoder's expected saving is more than 10 points above it** (it was 1 point).
  The saving is timed at registration one request at a time; the encoder's CPU cost grows with requests in flight and with questions per request, the static student's barely.
  On an 8-vCPU host, a task where the encoder saved 18% one request at a time was 22% slower than decisio alone with 16 requests in flight; the static students were never slower on any task and load measured there.
- Tables stored before keep the student they were registered with.

### What to do

- Nothing for most tasks. A task registered under `auto` that kept the encoder within 10 points of the static student gets the static one when it is registered again.

## 0.55.0: labels from traffic (opt-in)

### What changed

- **A task can collect labels for some of the answers it served** (`docs/tasks.md`, "Labels from traffic (opt-in)"): register it with `"labels": true` or a labels block.
  The server draws which answers to ask about, and the routes under `/v1/tasks/{id}/labels` take the labels and give the queue, the status and an export.
  Opted-in tasks also get erasure, a daily label budget, status per language and a label monitor that can suspend certification.
- **Nothing is logged for a task that does not opt in**, and its answers carry no request id.
  The registration response of an opted-in task says exactly what is stored.
- **Two changes for every deployment, opted in or not:**
  - a request whose `meta.lang` and `x-decisio-lang` header give different language tags is refused (422);
  - the registration response of a task certified at alpha 0.01 or below that did not opt in has a `labels` block with `enabled: false` and a warning saying what such a task needs. Nothing is turned on.
- **Certificates keep the strict rule:** a drawn answer whose label is not returned by its due date counts as an error, and the over-budget warning says so.
- **Not built in this release:** recomputing a certificate after a label is erased (an erasure leaves a certificate made earlier as it was; make it again to leave the erased labels out).

### What to do

- Nothing, unless you want labels: then add a labels block to the registration (`docs/tasks.md`).
- A client that sends both `meta.lang` and `x-decisio-lang`: send the same tag in both, or only one.

## 0.55.0: on Gemma 4 12B, score tasks of 3 to 4 and of 10 or more levels get the evidence-averaged calibration; two-option choice tasks get no label review

### What changed

- **On Gemma 4 12B (bf16, FP8 and the tuned 12B repositories), a score task of 3 to 4 levels or of 10 or more, registered with at least 50 labelled examples** (counted in the request, before a certificate's held-out split), is calibrated as choice and yes/no tasks are since 0.54.0: its temperature and a bias per level fitted together, weighted by their evidence, always applied.
- Score tasks of 5 to 9 levels, tasks below 50 examples and every other base keep the gated bias.
- **On those servers, a stored score task in those cells of 50 or more examples whose calibration is the gated bias is not applied:** its questions are answered as without the task, and `GET /v1/tasks`, `GET /v1/tasks/{id}` and `/health` name it with the command to register it again, as for the 0.54.0 change.
- **The label review no longer reviews a choice task of two options:** there more than 2% of correct labels were flagged. The registration's `label_review` says `reviewed: false` with the reason. Yes/no tasks and choice tasks of 3 or more options are reviewed as before.

### What to do

- Register again the score tasks of 3 to 4 and of 10 or more levels with 50 or more examples, to have them calibrated by the new fit.

## 0.54.0: two-engine mode (`--head-engine`) is removed

### What changed

- **`--head-engine` and `--head-gpu-memory-utilization` are removed.** Two-engine mode read the intent head's hidden state from a second copy of the model in vLLM's pooling mode, at twice the weights on the card.
- The head reads its hidden state from the serving engine on every base: in the question's own request with the engine in the server's process and one tensor-parallel rank (below), through reserved logit columns otherwise.
- **A server started with either flag refuses to start**, with a message that says why; it does not ignore them.

### Who is affected

| | Before | Now | What to do |
| --- | --- | --- | --- |
| A server started with `--head-engine` (and `--head-gpu-memory-utilization`) | a second engine read the head's hidden state | refused at start-up | drop the flags; the default head reader needs no second copy, so `--gpu-memory-utilization` can go back to its default |
| A task whose head was fitted under `--head-engine` | | with an in-process engine, `head_refit` (below); otherwise it loads as before | register it again |
| Any other server | | unchanged | nothing |

## 0.54.0: the intent head reads its hidden state in the question's own request

### What changed

- **On every base (Gemma 4 12B, 31B and E4B, Qwen3.6-35B-A3B and Qwen3.5 4B, and the tuned repositories of each) with the engine in the server's process (the default) and one tensor-parallel rank, a question answered by an intent head reads its hidden state in its own request**, through decisio's model class and a vLLM logits processor, with no extra request.
  On Gemma 4 12B that is about 55 ms instead of 151 ms per head question on one RTX PRO 6000, and a registration of 1,000 examples in 162 s instead of 255 s.
- The model classes keep their names, so the repositories' profiles are unchanged.
- Every other question's answer is unchanged, bit for bit, and so are the prefix cache and images.
- The hidden state now comes from the forward that produced the question's letters; the reserved columns re-read the prompt from the prefix cache, which gives a state 1.5 to 4.5% apart. **A head fitted before is therefore not applied on such a server:** its questions are answered as without the task, its answers are not certified (`certified_reason: head_refit`), and `GET /v1/tasks`, `GET /v1/tasks/{id}` and `/health` (`systemone.task_store.readout.head_refit`) name it with the command that registers it again.
- With a separate engine process (`--engine-process separate`), or with more than one tensor-parallel rank, the head reads its hidden state through the reserved logit columns as before.

### Who is affected

| | Before | Now | What to do |
| --- | --- | --- | --- |
| A task with a kept intent head, on a server with the engine in its process | the head, its state read in extra requests | answered as without the task, not certified (`head_refit`) | register it again with the same body: `curl -s http://<host>:<port>/v1/tasks -H 'Content-Type: application/json' -d @<your task>.json` |
| A task without a head, or on a server with a separate engine process or several tensor-parallel ranks | | unchanged | nothing |

## 0.54.0: score questions get no intent head

### What changed

- **A score question never fits an intent head**, whatever its number of levels: a head has not been tested on an ordinal answer.
  Its calibration is fitted and served as before.
- The task's head record says why (`head.reason` in `GET /v1/tasks` and `GET /v1/tasks/{id}`).
- A score task whose head was fitted before (a scale of 10 levels or more) keeps its record, but the head is not applied: the question is answered through the task's calibration, and the listing shows the head as not applied, with the reason.

### Who is affected

| | Before | Now | What to do |
| --- | --- | --- | --- |
| A score task of 10 levels or more | an intent head could be fitted and served | calibration only | nothing |
| Any other task | | unchanged | nothing |

## 0.54.0: on Gemma 4 12B, from 50 labelled examples, a task's calibration fits its temperature too

### What changed

- **On Gemma 4 12B (bf16, FP8 and the tuned 12B repositories), a choice or yes/no task registered with at least 50 labelled examples** (counted in the request, before a certificate's held-out split) and no head is calibrated by its temperature and a bias per option fitted together at four spreads of the bias's prior, weighted by their evidence: served p is the weighted mixture of softmax(log p / T - b), with T kept close to the question's own temperature. It is always applied (no keep-or-drop test).
- Below 50 examples, for a task that serves its head, for score questions, and on every other base, nothing changes.
- The registration's label review calibrates its folds the same way.
- **On those servers, a stored choice or yes/no task of 50 or more examples whose calibration is the older gated bias is not applied:** its questions are answered as without the task, its answers are not certified (`certified_reason: calibration_refit`), and `GET /v1/tasks`, `GET /v1/tasks/{id}` and `/health` name it with the command to register it again, as for the 0.52.0 change.

## 0.53.0: label review in the registration response

### What changed

- **A task's registration response flags the labelled examples whose label looks wrong** (`label_review`, `docs/tasks.md`, "Label review"): choice and yes/no tasks with at least 20 labelled examples on Gemma 4 12B and the tuned 12B repositories (bf16, FP8, and on a Mac), from answers of the task fitted on the other examples; on the other bases the field says the review is not available.
- Labels are never changed or dropped, and nothing stored changes.

### Who is affected

| | Before | Now | What to do |
| --- | --- | --- | --- |
| A registration of a choice or yes/no task | no review | `label_review` in the response; registration takes five more fits (and one more read of a certified task's held-out examples) | check the flagged examples; nothing otherwise |
| A stored task | | unchanged; it has no review until it is registered again | nothing |
| A stored task of 50 or more labelled examples that kept calibration and serves no head | the gated bias | answered as without the task, not certified (`calibration_refit`) | register it again with the same body: `curl -s http://<host>:<port>/v1/tasks -H 'Content-Type: application/json' -d @<your task>.json` |
| A task of fewer than 50 examples, or one that serves its head | | unchanged | nothing |

## 0.52.0: a task's calibration works on top of the temperature

### What changed

- **A task's calibration is fitted and served on top of the server's temperature for its question:** `softmax(log p / T - bias)`. Before, a task that kept calibration was fitted and served at temperature 1, without the temperature an untaught question gets, so its probabilities were overconfident; the answer itself was unchanged.
  On a 12B base (temperature 3.592), a BANKING77 task of 200 examples (77 options) that keeps calibration, read on 600 held-out questions:

  | | Expected calibration error | Log loss | Accuracy |
  | --- | --- | --- | --- |
  | 0.51.1 | 0.258 | 3.680 | 72.3% |
  | 0.52.0, the task registered again | 0.085 | 1.375 | 72.2% |
  | the same questions with no task | 0.082 | 1.384 | 72.2% |
- **The acceptance rule reads both arms at that temperature**, so a correction is kept only if it beats the question as it is served without the task.
- **A calibration fitted at another temperature is not applied.** Every task registered before this release was fitted at 1: on a server whose temperature for its question is not 1 (every base and tuned repository), its questions are answered as without the task, and its answers are not certified (`certified_reason: calibration_refit`) until the task is registered again. `GET /v1/tasks`, `GET /v1/tasks/{id}` and `/health` (`systemone.task_store.readout.calibration_refit`) name such tasks, and `POST /v1/tasks/{id}/certify` refuses them, since the stored correction itself has to be fitted again.
- Tasks whose intent head is kept, and tasks whose calibration was declined, are unchanged.

### Who is affected

| | Before | Now | What to do |
| --- | --- | --- | --- |
| A task that kept calibration, on a server with a temperature other than 1 | overconfident probabilities, certified as registered | answered as without the task, not certified (`calibration_refit`) | register it again with the same body: `curl -s http://<host>:<port>/v1/tasks -H 'Content-Type: application/json' -d @<your task>.json` |
| A task with a kept intent head, or whose calibration was declined | | unchanged | nothing |
| A question of no task | | unchanged | nothing |

### Register again, then certify

1. After the upgrade, read the tasks to register again: `curl -s http://<host>:<port>/health` lists them under `systemone.task_store.readout.calibration_refit.tasks`, and `GET /v1/tasks` marks each one with `calibration_refit`.
2. Register each one again with the same body as its registration: `curl -s http://<host>:<port>/v1/tasks -H 'Content-Type: application/json' -d @<your task>.json`.
   The server fits the calibration again at its temperature and stores that temperature in the record.
   A body with a `certify` block makes the certificate again on the new probabilities in the same call, so a certified task needs no separate certify call.
3. Read `/health` again: `calibration_refit` is gone once every task is registered again.

`POST /v1/tasks/{id}/certify` refuses a task in `calibration_refit` (422, "register the task again"), because a certificate made on the old correction would not describe what the server serves.
Every other certified task is suspended after this upgrade like after any other (`serving_stack_changed`) and is certified again with `POST /v1/tasks/{id}/certify`, as the top of this page says.

## 0.51.1: a server's cascade reader shows its blocks

### What changed

- **A server now shows the cascade reader's blocks.** In 0.51.0 a server read its tagger through a lock that dropped an argument the cascade passes, so every reading the tagger took failed and was answered `none; reason=cascade-tagger-error`: the cascade added no block, on every backend, and only the rule reader's blocks (`path=rules_only`) and the date and time block appeared. The cascade read as designed when called directly (`decisio.calculator.annotate`).
- **A failure the cascade turns into no block is logged** at warning level with its traceback and a short id of the state's text.

### Who is affected

| | 0.51.0 | 0.51.1 | What to do |
| --- | --- | --- | --- |
| A repository with `defaults.calculator_reader` (the cascade), or `--calculator-reader cascade` | the rule reader's blocks only; `cascade-tagger-error` where the cascade would have read | the cascade's blocks too (`path=threshold`, `stated_figures`, `rules_agree`) | upgrade; certify certified tasks again |
| Every other server | | unchanged | nothing |

## 0.51.0: a date and time block, and two small bases

### What changed

- **A date and time block, `time-v1`** ([calculator.md](calculator.md#dates-and-times-time-v1)): a model trained with it records `time-v1`, or `calc-v1+time-v1` for both blocks, in `defaults.calculator`.
- **Zone rules come from the `tzdata` package**, now a dependency, not from the host's zone files, so every host applies the same clock-change rules.
- **Two small bases**, `qwen3.5-4b` and `gemma-4-e4b`, on the vLLM server ([running.md](running.md#the-small-bases)); the bases served before are detected as before.

### Who is affected

| | Before | Now | What to do |
| --- | --- | --- | --- |
| A repository that records `calc-v1`, or no calculator | | unchanged | nothing |
| A repository that records `time-v1` or `calc-v1+time-v1`, served by decisio 0.50.x | the calculator is off, with a warning naming the format | the block is shown | upgrade to 0.51.0 |

## 0.51.0: a tuned repository can turn on the cascade reader

### What changed

- **A tuned repository can record the calculator's reader** ([calculator.md](calculator.md#from-the-models-repository)): `defaults.calculator_reader` names the cascade reader, its tagger at a pinned commit and its thresholds, and a server with no reader flags serves it.
- **A tagger that cannot be loaded no longer stops the start.** Before, `--calculator-reader cascade` with a tagger that failed to load (torch or transformers missing, a download refused, files that do not match their `SHA256SUMS`) ended the start; now the server reads with the rule reader and says why in its start line and in `/health`. A malformed flag still stops the start.
- `--calculator-reader` has no default of its own any more: without it, the repository's record decides, else `rules` as before.

### Who is affected

| | Before | Now | What to do |
| --- | --- | --- | --- |
| A repository without `defaults.calculator_reader`, served without reader flags | rule reader | unchanged | nothing |
| A repository with `defaults.calculator_reader`, served by an older decisio | | the key is ignored with a warning; the rule reader serves | nothing |
| A server started with `--calculator-reader cascade` whose tagger fails to load | the start stopped | the server starts on the rule reader, with a `fallback` in `/health` | watch for `CALCULATOR READER rules (fallback)` at start if a stop was relied on |

## 0.51.0: the cascade reader for the calculator (off unless a flag or the repository asks)

### What changed

- **A new opt-in reader for the calculator** ([calculator.md](calculator.md#the-cascade-reader)): `--calculator-reader cascade` with `--calculator-tagger`, `--calculator-thresholds` and `--calculator-device`.
- It may show a block for states the rule reader does not read, behind precision gates, and says which path accepted each block (`x-decisio-calculator`, `/health`).
- The default stays `--calculator-reader rules`: its responses, headers, `/health` and fingerprints are unchanged.

### Who is affected

| | Before | Now | What to do |
| --- | --- | --- | --- |
| Every server without `--calculator-reader cascade` | | unchanged | nothing |
| A server started with `--calculator-reader cascade` on a model that records `defaults.calculator` | | blocks for more states, `path=` in `x-decisio-calculator`, `calculator=` in `x-decisio-stages`, new `/health` fields; certificates made with the rule reader are suspended | certify certified tasks again |

## 0.51.0: the calculator gives no block for counts with a multiplier and for a factor across kinds of unit

### What changed

- **0.50.0's calculator read `2 dozen eggs at $3.00 each` as 2 x $3.00**, and the same for other multiplier words (gross, pair, hundred, ...) and counts like `2 packs of six`. Such items now give no block. A multiplier priced per that same word (`2 dozen at $3.00 a dozen`) is read.
- **A unit factor that joins two kinds of unit** (`1 lb = 0.4536 m`) now gives no block (`conflicting-rules`).

### Who is affected

| | Before | Now | What to do |
| --- | --- | --- | --- |
| A model shown the calculator block, on states with such counts or factors | a block with a wrong line | no block | nothing |
| Every other state | | the same block, byte for byte | nothing |

## 0.50.1: a model field this decisio does not know is ignored, not refused

### What changed

- **A key of a repository's `defaults` (in `decision_config.json`) that this decisio does not know is ignored, with a warning naming it**, and the model loads. Before, the server refused the whole file, so a field added for newer clients stopped older ones from loading the model. The keys it knows are validated as strictly as before. The start-up line lists the ignored keys (`ignored_keys` in `REPOSITORY DEFAULTS`).
- **A `defaults.calculator` format this decisio does not know** (a newer one) is ignored the same way: the server shows no block and says so (`calculator_unknown`). A value that is not a format name is still refused.

### Who is affected

| | Before | Now | What to do |
| --- | --- | --- | --- |
| A repository whose `defaults` carry a key newer than this decisio | the server refused to start | it starts, ignoring the key, with a warning | upgrade decisio to use the new field |
| Every other repository | | unchanged | nothing |

## 0.50.0: exact arithmetic support (the calculator block)

### What changed

- **A new opt-in feature: the calculator** ([calculator.md](calculator.md)). For a model trained with it, decisio computes the line values a state states (items, rates, conversions, adjustments, fees, credits, the taxed base and the tax) exactly and shows them after the state in a fixed block (`calc-v1`), never a total or a verdict. A state it does not read with certainty gets no block.
- A tuned repository records the format its model was trained with (`defaults.calculator`, `hub tuned-config --calculator`); the new server flag `--calculator auto|off` (default `auto`) shows the block only to such a model.
- New request fields `calculator` and `calculator_input`, the response header `x-decisio-calculator`, `/health` `systemone.calculator`, and `python -m decisio.calculator render` for training rows.

### Who is affected

| | Before | Now | What to do |
| --- | --- | --- | --- |
| Every model whose repository records no `defaults.calculator` (every base and every model published before this) | | unchanged: no block, the same prompts, fingerprints and answers | nothing |
| Clients that send `"calculator"` or `"calculator_input"` to such a model | the fields were ignored | answered without the block, with `x-decisio-warning`; an invalid `calculator_input` is a 422 | send them only to a model trained with the block |
| A model trained with the block | | the block is shown with `--calculator auto` | record `defaults.calculator` in its repository |

## 0.49.0: `header_questions` keeps the header's cache across requests

### What changed

- **A request may declare every question the client will ask about its state** (`"header_questions": ["<instructions>", ...]` on `/v1/systemone` and `/v1/answer`).
  Under the header layout the header then lists exactly the declared lines, in the declared order, on every row of the request.
  A client that asks one question at a time about one state, in separate requests, and sends the same list each time, gets the same header and the same prefix on every request, so the cache serves the state after the first one.
  Before, each request listed only its own question, and every request after the first read the whole state again (on the 12B on a Mac, 3,470 to 3,752 ms for a follow-up, against 195 ms under the plain layout).
- Under the plain layout the field is checked and has no effect.
- A list that is empty, has a non-string, an empty line or a repeated line, leaves out a question of the request, or makes a header that does not fit the context is 422 naming the line; a declared header is never cut by the header limit.
  A registration example and a request with images refuse the field.

### What to do

- Nothing, for a deployment whose clients do not send the field: a request without it is built exactly as before.
- A client that asks questions one at a time about one state under the header layout can declare them (`docs/running.md`, "A question list for the header") instead of switching to `"layout": "plain"`.
  The header's measured gains were taken with the header listing the questions asked; a declared list that lists other questions too is not measured yet.

## 0.49.0: the header layout says when a later request reads a state again

### What changed

- **Every text request read under the header layout carries a new response header, `x-decisio-note`.**
  Under the header layout the questions come before the state, so a later request with other questions about the same state reads the whole state again: the prefix cache cannot serve it.
  The note says so, and names the ways out: all the questions about a state in one request, the same `header_questions` on every request about it (above), or `"layout": "plain"`.
  A request that sends `header_questions` gets another note: the cache is shared, and the accuracy of a header that lists questions the request does not ask is not measured yet.
- **`/health` has a new `systemone.header_layout`**: `reads`, `state_rereads`, `states_remembered` and `window`.
  `state_rereads` counts the engine calls under the header layout whose state an earlier call had read under another header.
- Answers, prompts, usage and certificates are unchanged.

### Who is affected

| | Before | Now | What to do |
| --- | --- | --- | --- |
| Clients that ask about one state one question at a time, under the header layout | each request read the whole state, with nothing said | the same, and every response carries `x-decisio-note` | send all the questions about a state in one request, or `"layout": "plain"` on those requests (`docs/running.md`, "A layout per request") |
| Clients that read response headers or `/health` exactly | | `x-decisio-note` and `systemone.header_layout` are new | allow them |

## 0.47.0: the Qwen image route reads images at their places, and the old layout is deprecated

### What changed

- **The Qwen image route (`--image-model`) now writes each image where its reference stands**, and a question's own image is read by that question alone, the rules the Gemma bases follow (`docs/api.md`, "Where an image stands, and who reads it").
  An `assets` placeholder, a `data:image` URI in the state, and a literal `[image N]` in the text of a request that sends the `images` list all name the image's place; an image no text names opens the state.
  Before, every image was put at the start of the turn and every question read every image.
- **The earlier layout is deprecated.**
  It stays for a notice period as `--image-prompt legacy` and is removed in a later release.
  With it every image response carries `Deprecation: true` and a `Warning: 299 - "..."` header naming the flag, and the server logs a warning at start and once for every 1,000 such requests.
- The `images` field, `data:image` URIs, `assets` and imajev's multipart fields keep working; a `box` question is still refused with 400 on this route.
- Qwen image requests report 2 more `usage.input_tokens` per image: the two vision delimiter tokens the engine receives, counted as the Gemma bases count their begin and end tokens.
- The route's measured figures (ImajevBench, the image temperature of 1.0) were taken on the earlier layout.
  They are not measured on the new one yet; a re-measurement follows.

### Who is affected

| | Before | Now | To keep the old behaviour |
| --- | --- | --- | --- |
| A request with images on `--image-model`, answers | every image at the start of the turn, read by every question | each image at its place; a question's own image in that question only | start the server with `--image-prompt legacy` |
| `usage.input_tokens` of a request whose questions carry their own images | each image counted once | the state's images once, a question's own image once for its question | `--image-prompt legacy` |
| Response headers | none for images | none, unless `--image-prompt legacy`: then `Deprecation` and `Warning` | |

Answers of the Qwen image route can differ after the upgrade, because the prompt differs.
If you rely on the earlier answers, start with `--image-prompt legacy` for now, and plan to move to the default before the flag is removed.

## 0.47.0: the 12B reads images at 560 soft tokens by default, and the 31B's image answers use a fitted temperature

With `--images on` and no `--image-budget`, Gemma 4 12B (bf16, FP8 and any tuned 12B repository) now reads images at 560 soft tokens, where every base read them at 280.
An image request costs about 1.8 times the tokens per image, and reads Boxes better.
Pass `--image-budget 280` to keep the old cost.
Gemma 4 31B keeps 280 by default, and 1120 stays an opt-in.
`/health` reports the budget in use.

Gemma 4 31B now serves a request with images at a temperature fitted on images: its text temperature for the question's type times 1.376 (`image_temperature_scale`), so its image probabilities are less sharp than before.
Requests without images, an adapter's own temperatures and Gemma 4 12B are unchanged.

The Qwen image route (`--image-model`) read images at temperature 1.0, and now reads them at 0.80, fitted on the placed layout.
`--image-prompt legacy` keeps 1.0.
Its image probabilities are therefore sharper than before.

## 0.46.0: a prompt over the window is refused on the MLX and HF builds, and a context is checked with its examples

### What changed

- **The MLX and HF builds have a prompt ceiling**: `--max-model-len` (32,768 unless set) less the one generated token, as the vLLM build has.
  Before, they had none, and a request far over the window was fed to the model until memory ran out: a registration with a context of about 240,000 tokens kept the server busy for 17 minutes and ended with the server killed at its memory limit.
  Every row that would reach the model is checked first (`/v1/systemone` with or without a task context, `/v1/answer`, a registration's or a certification's reads, the hidden readout), and one over the ceiling is a 422 that gives its tokens and the ceiling.
- **A registration or a certification is checked before any example is read**: a context over the window, or fitting but not beside an example's own question and state (the explicit `certify.examples` and `POST /v1/tasks/{id}/certify` examples included), is a 422 that names that example and the tokens, and never the context.
  A registration with no context whose example state is over the window is a 422 too.
  A huge text is counted on its first part only, so it is refused at once.
- **An import counts the context and the template only** (a task record keeps no question text), so a context just under the window can load.
- **The MLX prefix cache keeps a task context's entry once**: the entries of the states read after it no longer push it out; with a context of more than about half the cache budget the states of that task are not cached.

### Who is affected

| | Before | Now |
| --- | --- | --- |
| A request on the MLX or HF build whose row is over 32,767 tokens, with or without a task context | read, until memory ran out | 422 with its tokens and the ceiling, or cut with `over_limit: truncate` |
| `/v1/answer` with a prompt over 32,767 tokens on the MLX or HF build | read | 422 |
| A registration or certification with a context, or an example, whose row is over the window | accepted, or never answered | 422 naming the example |
| An import whose context is over the window | accepted | 422 |
| `--over-limit truncate` on the MLX build | needed `--over-limit-tokens` | works to `--max-model-len` less 1 |

To serve longer rows on the MLX build, start it with `--over-limit-tokens N` (the memory it takes is yours to budget).

## 0.46.0: a replaced task's saved record is removed, and a restart serves the task registered last

How it works: [tasks.md, "Saved to disk"](tasks.md#saved-to-disk---tasks-dir) and ["Replicas: a shared store"](tasks.md#replicas-a-shared-store---task-store).

### What changed

- **A task registered (or imported) under another id in an occupied slot** replaces the slot's task in memory, as before, and now also removes the replaced task's file from `--tasks-dir`, or its entry from `--task-store`, once the new record is written.
  A slot is the question (its type and options), the layout and the context.
  Before, the replaced task's record stayed. After a restart the server loaded the slot's records in file-name order, which is not the order of registration, and could serve an older task with its older certificate.
- **A store that already holds two records of one slot** loads the one written last: by file modification time in a directory, by write order in a shared store's manifest.
  The start logs a warning naming both, and lists the other under `at_start.superseded` in `GET /v1/tasks`, `GET /v1/abstention/tasks` and `/health`.
  The other is not served, and `DELETE /v1/tasks/{id}` removes its record.
- **A `--tasks-file` seed whose id the store holds as a superseded record** is left as the store has it, like any id the store holds.

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| `--tasks-dir` or `--task-store`, and you registered a second id for a question (same options, layout and context) | The first restart serves the record written last and warns about the other | Check `at_start.superseded` once after the upgrade; `DELETE /v1/tasks/{id}` each superseded id you do not want back |
| A directory copied with tools that do not keep modification times | The written-last rule reads the copies' times | Copy with times kept (`cp -p`, `rsync -t`), or remove superseded records before the copy |
| One task per question, or no saved store | Unchanged | Nothing |

## 0.46.0: yes/no fast tables, and a task's own saving bar

How they work: [tasks.md, "A yes/no table"](tasks.md#a-yesno-table) and ["The saving bar: `min_saving`"](tasks.md#the-saving-bar-min_saving).

### What changed

- **A yes/no task can have a fast table**, labelled (`"fast_table": {...}` on a registration with examples) or learned from traffic (`"learn": true`); before, `fast_table` was refused for it.
  A table answer reports the table's own P(yes), with `answered_by: "table"`, calibrated by one temperature fitted on the task's fit examples by cross-fitting (on a learned table's fit rows, against decisio's answers), never on the certification examples, so the table stage's certificate holds as proved.
  Under `--noul-commit` the commit rule applies to table answers as to decisio's, and the table's threshold is made on the committed confidences.
  The table records the setting it was made under (`fast_table.commit_band`), and a server with the other setting serves the task through decisio until it is certified again.
  A learned yes/no table's low-confidence guard reads the confidence before the rule, so it can fire under the rule.
- **This is a behaviour change: the default bar a fast table must clear falls from 25% to 10%** of the expected time per request.
  It decides at registration whether a table is kept, at every refit of a learning table whether a version is promoted, and at run time whether a replica keeps using its table under load.
  On a measured suite of ten sets it changed no kept table at 25, 15, 10 or 5%, because a table of the static student either certified nothing or certified 30% of the requests and more.
  The effect is for tasks whose table certifies about 10 to 25% of their requests: such a table can now be kept where it was dropped before.
- **A task can set its own bar**: `"fast_table": {"min_saving": x}`, from 0.01 to 0.90 inclusive (422 outside).
  It is stored in the task's record (`fast_table.min_saving`; `learn.request.min_saving` for a learning task) and reported as `fast_table_report.required` and `status.fast_table.min_saving`.
- **A table registered before keeps its 25% at run time.**
  Its record has no `min_saving`, and is read as the 25% it was kept under, for the run-time fallback and for a re-certification; the same holds for a learning task's refits.
- **The confidence monitor of a yes/no task with a table under `--noul-commit` reads the confidence before the rule**, at registration and re-certification (`"reads": "before_noul_commit"`, now also on the decisio-only baseline of a task with a table), and in serving for every answer, the table's included (its calibrated P(yes)).

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| A choice task with a fast table registered before this release | Its record has no `min_saving`; it keeps its 25% bar at run time and at re-certification | Nothing, or register it again to be held to 10% (or the bar you set) |
| A new choice task with a fast table | Kept, and kept on, when it saves 10% or more, where 25% was needed before; a table that saves 10 to 25% now answers | Set `"min_saving": 0.25` to keep the old bar |
| A learning task registered before this release | Its refits keep promoting only versions that save 25% or more | Nothing, or register it again |
| A yes/no task that asked for `fast_table` | Was refused with 422; now registers with a table where it pays | Nothing |
| A client that reads `fast_table_report` or `status.fast_table` exactly | `required`, `calibration` (a yes/no table) and `min_saving` are new fields; `fast_table_report.request` and `learn.request` carry `min_saving` | Allow them |
| Rolling back to an earlier release with yes/no tables registered | The earlier server serves the table's uncalibrated probability, without the commit rule, and the certificate is suspended (`serving_stack_changed`, the decisio version differs) | Delete or re-register those tasks before rolling back |

## 0.46.0: a request of two orders is not certified, on any server, and says `orders_changed`

How it works: [tasks.md, "Where it stops"](tasks.md#where-it-stops), "One order".

### What changed

- **A certificate records the one order certification reads, whatever the server's `--orders`.**
  Certification always read its examples in one order, but the certificate's serving stack recorded the server's `--orders`.
  On a server started with `--orders 2` that made two errors: a request of two orders, the server's default there, could come back `certified: true` against a threshold made on one-order reads, and a request with `"orders": 1`, read exactly as certified, came back `certified: false` with `serving_stack_changed`.
  Both are fixed: a one-order request is certified as the certificate allows, and a two-order request is not certified.
- **A request read in another number of orders than one carries `certified: false` with its own reason, `orders_changed`**, on every server.
  Before, a two-order request on a default server said `serving_stack_changed`, though the stack had not changed, and the traffic monitor counted it.
  The answer itself is served as before, the traffic monitor does not count it, and the certificate is not suspended: the task's status stays `ok`.
- **The registration-time check (`served_check`) reads in one order**, the path a certified answer takes, on a server started with `--orders 2` too.
  Before, on such a server it read the two-order average and recorded the difference as the certificate's exposure.
- **The server's `--orders` is no longer part of the serving-stack fingerprint.**
  A certificate made on a server started with `--orders 2` is the one a default server makes, and either server serves the other's.

### Existing certificates that recorded `"orders": 2`

A certificate made by an earlier release on a server started with `--orders 2` has `"orders": 2` in its `stack.serving`.
Its reads were one order, so this release reads that value as 1 when it compares the stack; the stored record is not rewritten (the export still shows `"orders": 2`, the same `stack_sha256` and the same certificate id).
Like every certificate an earlier release made, it is suspended after the upgrade (`serving_stack_changed`), because the decisio version is part of the fingerprint (the note at the top of this page).
What the reading as 1 changes is that its status lists `decisio` and whatever else really changed, not `serving.orders`, and that on a stack equal in everything else it is served as certified: its one-order requests as its threshold allows, its two-order requests with `orders_changed`.
Certifying it again records orders 1.
Whether any such certificate exists in a deployment cannot be known from the code; look for `"orders": 2` under `certificate.stack.serving` in `GET /v1/tasks?full=1`.
A table that learns from traffic on such a server learns again after the upgrade, as every learned table does after an upgrade: its rows and versions are tagged with the old fingerprint.

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| A server started with `--orders 2` and certified tasks | Requests without `orders` (two orders) are now `certified: false` with `orders_changed`; requests with `"orders": 1` are certified as the certificate allows | Send `"orders": 1` on the requests that should carry the promise |
| A default server, and clients that send `"orders": 2` to a certified task | Those answers say `orders_changed` instead of `serving_stack_changed`; the answers and the task's status do not change | Read `orders_changed` where you read `serving_stack_changed` for such requests |
| A certificate made by an earlier release on a server started with `--orders 2` | Suspended for the version, as every certificate is after an upgrade; `status.changed` does not list `serving.orders` | Certify it again, which the upgrade asks for anyway |
| Other servers and requests | Unchanged | Nothing |

## 0.46.0: task context

How to use it: [tasks.md, "Task context"](tasks.md#task-context) and [api.md](api.md).

### What changed

- **A task can carry a context**: `POST /v1/tasks` takes an optional `"context"`, a fixed text read before every state of the task (an object or array as compact JSON), on the labelled, dynamic-option and learning registrations.
  Requests send only the part that changes; the registration's examples are read with the context too.
  The text's leading and trailing whitespace is removed before it is read, stored and hashed.
- **The context is part of the task's identity**: the same question with another context is another task, kept beside the first, and the context enters the fit digest that certificates name.
- **A request can name its task**: `"task": "<id>"` on `/v1/systemone` picks among tasks of one question; without it a question finds its task as before, the one without a context when several ask it, and 422 when every one has a context.
  An unknown id, a task of another question or of the other layout, the image route and `/v1/answer` answer the field with 422; so does a registration example that carries it.
- **The questions of one request share one context**: mixing questions of tasks with different contexts, or with and without one, is 422.
- **A state that starts with its task's context** is served as sent, with the new header `x-decisio-warning`, logged once per task.
- **A request read under the other layout than its question's context task** is refused with 422 naming the task and the layout to send, whether it names the task or not: it is never read without the context.
- **Limits count the context**: a context over the window before any state refuses the registration, a row over it is 422 with the context named, and truncation cuts the state only.
- **Abstention reads no context**: registering an abstention task for a question that a task with a context asks is 422, and a question answered through an abstention task is read without a context and never through a task with one.
- **A task with a context is stored in a new record format**, `decisio-task/2`; a task without one keeps `decisio-task/1`, byte for byte.
- **Status shows the context's sha256 and length, never its text**: the task, the listing and `/health`'s `readout_tasks`; the export holds the text.
- **The context is read from the prefix cache after the first request of its task**: the server finds where the context ends in each request's rows and keeps everything up to there once per context ([tasks.md](tasks.md#the-context-in-the-prefix-cache)).
  On MLX that makes a request with a long context several times faster than one that repeats it in its state; on vLLM, whose prefix cache already reuses a repeated prefix, the two run at the same speed and the context's gain is the smaller request ([tasks.md](tasks.md#what-a-context-buys-on-each-engine)).
  On vLLM a server that pads (the Qwen base) sizes the pad from the context's end, not the state's, so the pad is the same on every request of the task, and the context's boundary is registered once per context and adapter, as a state's is (`--register-boundary`), by the letters path and by the intent head's read alike; on MLX the context is an entry of its own in the prefix cache.
  So on the Qwen base a request of a task with a context is the same text as the request that carries the context in its state, but not the same tokens, and its answers can differ slightly.
  On MLX the tokens are the same, read in two steps, which can also move answers slightly (on the 12B on a Mac, probabilities by a median of 6e-5 and at most 0.03, no answer changed).
  `x-decisio-stages` has a new `context=` stage on every such request, a certified task's and an intent head's included.

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| Tasks registered without `context`, clients that send no `task` | Nothing changes: records, keys, fingerprints, certificates and prompts are what they were | Nothing |
| A client that puts the same long instruction in every state | It can send it once, as the task's context | Register the task again with `"context"`, then drop the instruction from the states (a state that still starts with it is read twice and gets `x-decisio-warning`) |
| One question asked against different fixed texts | Each can be its own task, side by side | Register each with its context and send `"task"` on the requests |
| A client that already sent a field named `task` (ignored before) | `/v1/systemone` now applies the named task or answers 422; `/v1/answer` and registration examples answer 422 | Drop or rename the field |
| Clients that read response headers or `/health` exactly | `x-decisio-warning` and the `context=` stage of `x-decisio-stages` are new; a task with a context has `context` in its record and in `systemone.readout_tasks`; on MLX `prefix_cache` has `context_hits` and `context_misses` once a context was read | Allow them |
| A rolling upgrade on a shared task store (`--task-store`), or rolling back, with tasks that have a context | An earlier server refuses a `decisio-task/2` record rather than serve the task without its context: it does not start from a store or a `--tasks-dir` that holds one, refuses it on import, and a running earlier replica stops applying the store's changes (it logs `task store: sync failed` and serves what it has) until it is upgraded or the record is gone. Tasks without a context are read by both | Upgrade every replica before registering a task with a context; to roll back, delete or export and remove those tasks first |

## 0.46.0: certified yes/no tasks, and the certification fields of a task under another rendering

How they work: [tasks.md, "Yes/no questions"](tasks.md#yesno-questions).

### What changed

- **The confidence monitor of a yes/no task certified under `--noul-commit` reads the confidence before the rule.**
  The committed confidences are never below 0.80, so the signal's tail sat at 0.80 with nothing below it and could not alert when unsure answers rose.
  A certificate made from this release on records `"reads": "before_noul_commit"` in its monitor's confidence block, and serving observes the same.
  The certificate itself is unchanged: it is made on the committed probabilities, which the answers report, and its threshold and id are what they were.
- **A yes/no task registered under another `--noul-rendering` than the server's now says so on every answer**: `certified: false`, its `certificate` and `certified_reason: "serving_stack_changed"`.
  Before, such answers carried no certification fields, while the task's status read `suspended`.
- **The same holds for a choice task registered under the other `--describe-options` setting**, for a question whose options the rule changes: its answers carry `certified: false`, its `certificate` and `serving_stack_changed`.

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| A yes/no task certified under `--noul-commit` (or a tuned repository's `defaults.noul_commit: true`) by an earlier release | Its monitor reads as before, so its confidence signal stays blind to unsure traffic | Certify it again (`POST /v1/tasks/{id}/certify`), which the upgrade asks for anyway |
| A yes/no task on a server whose `--noul-rendering` differs from the one it was registered under | Its answers carry `certified: false` with `serving_stack_changed` instead of no fields; the answers themselves do not change | Nothing, or register the task again under this rendering |
| A choice task on a server whose `--describe-options` setting differs from the one it was registered under (for a question with option descriptions) | The same: `certified: false` with `serving_stack_changed` instead of no fields | Nothing, or register the task again |
| Other choice tasks, and yes/no tasks without the commit rule | Unchanged | Nothing |

## 0.45.0: batch-invariant mode off by default again

### What changed

- **vLLM's batch-invariant mode is off by default for the Gemma 4 12B again**, as before 0.39.0: `gemma-4-12b`, `gemma-4-12b-fp8`, their tuned repositories and adapters applied at run time. It stays available: `--batch-invariant on`, or a tuned repository's `defaults.batch_invariant: true` ([running.md](running.md#batch-invariance---batch-invariant)).
- **Why:** its cost grows with the input. On the tuned 12B in FP8, requests over 1,000 tokens ran about 30% slower with it on in production (a field report; the documented 1.03 times was measured on short reads).
- **The trade:** with it off, a repeated request can differ in the last digits, and a near-tie can change its top answer. On the 12B, two reads of 622 requests with the cache on differed on 145 by more than 0.01 and changed 4 top answers (0.6%).

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| The 12B (bf16, FP8, a tuned repository, an adapter) with no `--batch-invariant` flag | The server starts with the mode off: answers shift once (last digits, and an occasional near-tie), long reads are faster, and `/health` says `batch_invariant` off | Nothing, or `--batch-invariant on` to keep 0.39.0 to 0.44.0's behaviour |
| Certificates made on such a server with the mode on | The serving-stack fingerprint holds the mode only when on, so they are suspended (`serving_stack_changed`) | Certify them again |
| Recorded answers (goldens, reference reads) made with the mode on | They will not match bit for bit | Record them again |
| `--batch-invariant on`, or a repository with `defaults.batch_invariant: true` | Unchanged | Nothing |
| The 31B, the Qwen base, the image route, packed mode | Unchanged (it was off) | Nothing |

## 0.44.0: a fast-table image with the static students built in

### What changed

- **Every release also publishes `ghcr.io/aminry/decisio:<version>-table`**: the release image plus `decisio[table]` and the files of both static students (potion-base-8M and potion-multilingual-128M) at their pinned revisions, with its own digest, provenance and SBOM attestations in the release notes ([running.md](running.md#the-fast-table-image)).
  A fast table of kind `static` (base or multilingual) is fitted and served in it with no Hub access.
- **`DECISIO_STUDENTS_DIR`**: a directory decisio reads a student's pinned files from (`<dir>/<repo>/<revision>/<file>`) before the Hugging Face cache or the Hub, each checked against its pinned sha256; the fast-table image sets it to `/opt/decisio/students`. Unset, nothing changes.

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| The release image, or decisio from PyPI | Nothing changes: the release image is built as before, with no new packages | Nothing |
| Fast tables on a host with no route to the Hub | The `-table` image has the static students built in | Run it instead of fetching the files into the volume |
| Fast tables of kind `encoder` with no route to the Hub | The encoder is not built in (436 MB) | Build the variant with `WITH_ENCODER=1`, or fetch its files into the volume as before |

## 0.43.0: a layout per request

How to use it: [running.md, "A layout per request"](running.md#a-layout-per-request-layout) and [tasks.md, "A task under a layout"](tasks.md#a-task-under-a-layout).

### What changed

- **A request can name its layout**: `"layout": "plain"` or `"layout": "header"` on `/v1/systemone` and `/v1/answer`.
  Absent or `null`, the server's layout, as before; any other value is 422.
  A request of either layout is built token for token as a server started with that `--layout` builds it; `x-decisio-prompt` says which.
  The image route has no layout and refuses the field (422), and so does `--mode packed` for `"header"`.
- **Tasks are registered under a layout**: every registration route takes `"layout"` (default: the server's), and a task applies only to the requests of its layout.
  The same question can have a task under each layout; neither replaces the other.
  A question of a certified task of the other layout is answered with decisio's own read, `certified: false` with the new reason `layout_mismatch`; a fast table never answers it and a learning task does not log it.
- **Tasks of both layouts load and apply.** The start no longer warns that plain-fitted tasks are "not applied under header" on a server started with `--layout header`: they apply to the requests that ask for `"layout": "plain"`, and `store.readout.applied` counts them.
  `POST /v1/abstention/tasks/import` no longer refuses a task "fitted under another layout"; `POST /v1/tasks/import` takes a task of either layout.
  `store.abstention` no longer has `other_layout`: an abstention task of either layout applies to the requests of its layout.
- **A certificate is checked against its own layout's serving stack**, so it holds for its layout's requests on a server whose default layout is the other one. On a flavor's server the flavor's layout override in the fingerprint is the request's layout, not the one the server was started with; a server whose requests all use its own layout has the fingerprint it had.
- **A response served under another layout than what answers was trained or fitted under carries `layout_note`**: an adapter, a tuned repository, `--temperatures-file` or a flavor whose recorded layout differs from the request's.
  This includes a server started with `--layout` against such a record, whose responses now say so.
- **The held default stays**: a Gemma base holding tasks fitted under plain still serves plain to the requests that name no layout, so their answers do not change; the start line now says that requests may ask for the header.
- With `--concurrency batched`, requests of the two layouts are never scored in one engine call.

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| Clients that send no `layout` | Nothing changes: every request gets the server's layout, built as before | Nothing |
| A client that asks a series of questions about one state, on a header server | It can keep the cache without a server of its own | Send `"layout": "plain"`; what it gives up is the header's measured gain ([running.md](running.md#a-layout-per-request-layout)) |
| A server started with `--layout header` that holds tasks fitted under plain | Those tasks now apply to the requests that ask for `"layout": "plain"` (before: to none); the start no longer warns, and `store.readout.applied` counts them | Nothing, or remove the tasks if no client asks for plain |
| A header-default server held at plain by plain-fitted tasks | Unchanged for requests that name no layout; a request may now ask for the header | To move the default, register the tasks under `"layout": "header"` and start with `--layout header` |
| A server started with `--layout` against an adapter's, a tuned repository's, the temperatures file's or a flavor's recorded layout | Every response carries `layout_note` | Allow the field, or serve the recorded layout |
| Clients that compare an answer's fields or `/health` exactly | `layout_mismatch` is a new `certified_reason`; `store.abstention.other_layout` is gone | Allow the reason; read `applied` |
| Scripts that import abstention tasks across layouts and expect the 422 | The import loads them | Nothing |

## 0.42.0: the fast table learns from traffic

How to use it: [tasks.md, "A fast table that learns from traffic"](tasks.md#a-fast-table-that-learns-from-traffic).

### What changed

- **A task can learn its fast table from its own traffic, with no labels**: `POST /v1/tasks` with `{"id", "question": <a choice question>, "fast_table": {"learn": true, "kind": "static" | "encoder" | "auto"}}`.
  Decisio answers every request of the task until a table is certified, exactly as without a table.
- **Each request decisio reads for the task is logged**: the students' features (float16), decisio's distribution (float16) and confidence, the row's kind (`no_table`, `deferred`, `explored`, `spot_check`), the serving-stack fingerprint and the time.
  No request text is kept; `"retain_text"` is refused in this version.
  With `--tasks-dir` the rows are append-only segment files under `<tasks-dir>/learn/`; with `--task-store` they are segment files in the shared store, each replica its own (below); without either they are kept in memory and lost at restart, and the task's status says so.
  At most `max_rows` (default 200,000) are kept per task.
- **A background refit** (one thread, one refit at a time, at low priority on Linux) runs every 2,000 new rows or every hour, once a task has 100 rows.
  Its certificate is an agreement certificate, made only on held-out rows drawn independently of the table's confidence (`no_table` and `explored`; spot checks come only from the table's own answers, so they feed the drift guard and not the certificate): at most alpha of the table's answers differ from decisio's, with probability 1 - delta (defaults 0.05 and 0.1).
  It bounds how often the table disagrees with decisio, not how often it is wrong.
- **A refit's version goes live only if** its certificate holds and its expected saving, timed on this host, is at least 25% and more than the live version's.
  A refit that fails leaves the live version live.
  The last 5 versions are kept, and `POST /v1/tasks/{id}/fast_table/rollback` with `{"version": n}` restores one.
- **Exploration**: a share `explore` (default 0.02) of the requests the live table reads is answered by decisio anyway, so the certificate keeps rows drawn like the traffic.
  For a request the table would have answered, that costs decisio's time.
- **Two drift guards suspend a live table** to decisio-only: the share of requests under the table's threshold rising more than 15 points above its share at certification, and a CUSUM on disagreement fed by the spot checks and the explored requests.
  Logging and refits go on, and the next version that certifies goes live.
- **A table answer carries `certificate_kind`**: `agreement` for a learned table, `gold` for a certificate made on labelled examples.
  Every answer that reports `certified` now carries `certificate_kind` too (`gold` for every certificate made before this release).
- **A labelled task can also learn** (`"learn": true` with `examples`): its examples join every refit's fit, and its certificate stays gold, made on its held-out labelled examples.
- **`GET /v1/tasks/{id}`** reports the learning under `status.fast_table` (mode, state, rows, versions, kind, coverage, saving, certificate, exploration, both guards, the last refit), and `/health` gets a short summary under `systemone.fast_table_learning`.
- **Replicas on a shared store (`--task-store`) learn together** (docs/design/task-store.md, "Learning on the shared store").
  Every replica logs its rows to the store, with its replica id and serving-stack fingerprint.
  One replica trains, chosen by a lease in the store (`learner/LEASE.json`), on every replica's rows of its own serving stack; its certificate records the replicas and the rows each gave.
  A published version carries the lease's generation, and a replica that lost the lease while it fitted publishes nothing.
  Every replica picks up a new version at its poll, checks it, and times it on its own requests before its table answers there (status `timing`; decisio answers meanwhile).
  One replica's drift alarm suspends the table on every replica, and a rollback on any replica reaches all of them.
  A restarted replica, or a whole restarted cluster, serves the promoted versions after its own timing; nothing is learned again.
  While the store cannot be reached, serving goes on, rows wait in memory up to 256 MB per server and are then dropped and counted in `/health` (`systemone.fast_table_learning.shared`), and nobody promotes.
  A replica with `--task-store-readonly` never writes to the store: it does not train, log rows or share an alarm, and a rollback there answers 409; it serves the versions as the others do.
  `GET /v1/tasks/{id}` shows the cluster view under `status.fast_table.cluster` on any replica, and the rollback route can answer 409 (read-only replica) and 503 (store out of reach).
  A registration on a shared store adds `learn.registration` to the task record: a task registered again starts its learning afresh.
  `python -m decisio.serve.task_store_shared gc` also removes the learned rows of removed registrations.

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| No fast table, or fast tables without `"learn"` | Nothing changes | Nothing |
| Clients that compare an answer's fields exactly | A certified answer has one more field, `certificate_kind` | Allow the field |
| Replicas on a shared store (`--task-store`) | The replicas on this release learn one table together: every replica's rows reach the trainer, one replica trains, each serves the published versions after its own timing, and rows, versions and state survive restarts in the store | Run one serving stack across the fleet if every replica's rows should count; the store's credentials must allow writes on every replica that is not `--task-store-readonly` |
| A rolling upgrade of such a fleet | A replica on 0.41.0 never reads `tasks/` or `learner/` in the store: it keeps the task's `learn` field, serves its labelled table if it has one, never serves a learned version, logs nothing and never trains, and its traffic is not in the certificate. | Nothing: upgrade the replicas, and their traffic counts from then on |

## 0.41.0: the fast table's student kinds

### What changed

- **`"fast_table": true` now fits the static student by default**: Model2Vec's potion-base-8M (MIT), the mean of the text's token vectors, computed by decisio itself with no new dependency. It reads the whole text. On an Apple M5 Pro it takes about 0.05 ms for a short text and 1.0 ms at 1,400 tokens (table path, one request at a time), against about 6 and 85 ms for bge-base.
- **`"fast_table": {"kind": "encoder"}` keeps the old behaviour**: bge-base-en-v1.5 through ONNX Runtime, as in 0.38.0. One thing differs for a new encoder table: a text longer than the 512-token window is read as its first 256 and last 254 tokens, not its first 510, and the table's `encoder` field names that rule (`BAAI/bge-base-en-v1.5#head256+tail254`).
- **`{"kind": "static", "static_model": "multilingual"}`** fits potion-multilingual-128M for traffic that is not English.
- **`{"kind": "auto"}`** fits the static student (`static_model`, default `base`) and the encoder on the same examples. It certifies each on the held-out examples and times each on this host, one request at a time. It keeps the one with the larger expected saving, as long as that saving is at least 25% and the table's threshold holds. When the two savings are within 1 point it keeps the static one. When neither qualifies there is no table. The registration's `fast_table_report.kinds` lists every kind tried: its table share, its error at the threshold and the upper bound, its expected saving, its mean table time, and which one was kept and why.
- **`"hashed"` is a reserved kind name**: it is refused, because it is not available in this version.
- **Every new table records its feature function** (`fast_table.features`: kind, model, revision, the files' sha256 and the long-state rule) and is only served with that function. A server that computes features some other way serves through decisio and says why in the task's `status.fast_table`.
- **The static model's files are fetched from the Hub at a pinned revision on first use** and checked against pinned sha256 hashes: 31 MB for `base`, 531 MB for `multilingual`. A server without network access needs them in its Hugging Face cache (`hf download minishlab/potion-base-8M model.safetensors tokenizer.json --revision bf8b056651a2c21b8d2565580b8569da283cab23`).
- **Existing tables are served unchanged.** A table stored before this change has no `features`, so it is read as the encoder's table with the 510-token cut it was made with. It is served, exported, imported and certified again exactly as before. Its timing stack is unchanged too, so it is not timed again.

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| No fast table | Nothing changes | Nothing |
| Tasks registered with a fast table before this release | They are served as before | Nothing |
| A new registration with `"fast_table": true` | It fits the static student, not bge-base | Ask for `{"kind": "encoder"}` to keep bge-base, or `{"kind": "auto"}` to let the timing choose |
| Replicas that share a task store, upgraded one at a time | A replica on an older version serves a new table of either kind through decisio, saying "register the task again": it does not know the static model, and a new encoder table names its encoder with the head-and-tail rule (`BAAI/bge-base-en-v1.5#head256+tail254`), which it does not have. It keeps every other part of the task | Upgrade every replica to have the table answer everywhere |
| `decisio.bench.table_latency` | Its `table` arm registers `"fast_table": true`, so it now times the static student | Nothing, unless you want to compare against earlier encoder figures |

## 0.39.0: batch-invariant kernels on by default for the Gemma 4 12B, and no state warm-up without a prefix cache

### What changed

- **vLLM's batch-invariant mode is on by default for the Gemma 4 12B**: `gemma-4-12b` (bf16), `gemma-4-12b-fp8`, a tuned repository of either, and an adapter applied at run time on them, served by vLLM with no image model. With it a request gives the same bits whatever the server read before it. A request read partly from the prefix cache matches the same request with the cache off; without the mode two reads of 622 requests with the cache on (one taking each state from the cache, one mostly computed) differed on 145 by more than 0.01 and changed 4 top answers. An adapter applied at run time also repeats exactly from one read to the next, which it did not before (4 to 7 top answers in 622 changed between reads) ([running.md](running.md#batch-invariance---batch-invariant)).
- **The served probabilities of those servers shift once**, in the last digits, and a few answers near a tie change their option, because the mode computes with other kernels: on 622 requests to the bf16 12B, every probability moved, 139 by more than 0.01 (at most 0.24), and 11 top answers changed. This holds for each of them: the bf16 12B, the FP8 12B, tuned repositories of either, and adapters applied at run time. Records and figures made before it are on the other arithmetic.
- **The serving-stack fingerprint carries the mode**, so a certificate made without it on such a server is suspended (`serving_stack_changed`) until it is certified again. With the mode on it also carries vLLM's batch budget (`max_num_batched_tokens`), because a prompt longer than the budget is prefilled in steps, repeatably but with other arithmetic: a certificate made under another budget is suspended too.
- **It costs time**: on the 12B in bf16 (one RTX PRO 5000), 1.05 to 1.08 times on a read that sends no state warm-up (65 against 62 ms) and 1.33 times on a first read of a new state, which also sends the state's warm-up (102 against 77 ms); in FP8 about 1.03 times (one RTX 5090).
- The 31B (`gemma-4-31b` in FP8, `gemma-4-31b-bf16`), the image route, packed mode and the Qwen base are unchanged.
- **No state warm-up when vLLM's prefix cache is off.** With `--engine '{"enable_prefix_caching": false}'` on a Gemma base, `--register-boundary` now defaults to `off` and no warm-up is sent; `after` or `before` there is refused at start. The warm-up could never be reused without the cache and was sent again on every other repeat: on the 12B (214 questions of a median 361 tokens) a first read took 114 ms against 62 for a repeat, and now every read takes about 65 ms (the mode on). The answers are the same. Such a server's fingerprint now says `register_boundary` `off`, so its certificates are suspended once ([running.md](running.md#a-later-question-about-the-same-state---register-boundary)).
- **The docs no longer say no setting removes the prefix cache's difference** ([tasks.md](tasks.md)): the batch-invariant mode does, now by default on the 12B.

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| The 31B, the image route, packed mode or the Qwen base | Nothing changes | Nothing |
| The 12B in bf16 or FP8, a tuned 12B repository, or an adapter on the 12B, with no flag | The mode is on: answers shift once, certificates are suspended, reads take 1.05 to 1.33 times as long in bf16 (about 1.03 in FP8), and an answer no longer depends on what was read before it | Certify certified tasks again; keep the mode, or start with `--batch-invariant off` to keep the earlier arithmetic |
| `--batch-invariant on` or `off` already, or a repository with `defaults.batch_invariant` | Your setting stands | Nothing |
| A Gemma base with vLLM's prefix cache turned off in `--engine` | No state warm-up: first reads are faster, answers unchanged, certificates suspended once | Certify certified tasks again; drop `--register-boundary after` or `before` if you give it (refused there now) |

## 0.38.0: an opt-in compile with no timed choices, and the fast table's encoder through ONNX Runtime

### What changed

- **`--deterministic-compile on|off`** (default off) sets `deterministic: true` and `combo_kernels: false` in the engine's inductor compile config (and `TORCHINDUCTOR_DETERMINISTIC=1` in the environment) before the engine starts ([running.md](running.md#deterministic-compile---deterministic-compile)). The kernels whose launch settings were picked by timing no longer are. On the Gemma 4 12B it makes cold starts agree (300 of 300 questions identical, against none without it, at about 1% in time per read); on the 31B FP8 the cold starts already agreed in the card check, and turning it on changes answers (24 of 300 top answers). It is recorded in the start line, `/health` and the serving-stack fingerprint, and refused when the environment says the opposite of the flag.
- **The fast table's encoder is the model's published ONNX export, run by ONNX Runtime** (fp32, 4 threads), in place of the torch model. The embeddings are the same to about 1.5e-6, so tables and certificates made on 0.37.0 are unchanged, and it is 2.5 times faster on one short text on Apple silicon (not measured on x86; the registration times what it serves). See [tasks.md](tasks.md#a-fast-table-in-front-of-decisio-opt-in).
- **`decisio[table]` is now onnxruntime and scikit-learn** (sentence-transformers is no longer needed). The export (436 MB) and the tokenizer are fetched from the Hugging Face Hub at the pinned revision on first use, checked against a pinned sha256.
- **The timing stack of a table records the runtime** (ONNX Runtime and tokenizers versions, the export's hash, the threads), so a table timed on 0.37.0 is timed again on each replica before it answers.

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| Any server that does not pass the flag and has no fast table | Nothing changes | Nothing |
| A 12B server with certified tasks on several replicas or fresh nodes | You can turn it on so cold starts answer alike | Start with `--deterministic-compile on`, then certify again: the fingerprint changes, the first start compiles from cold, and answers can differ in the last digits |
| A 31B server | Leave it off: its cold starts agreed without it, and turning it on changes its answers | Nothing |
| A server with `combo_kernels` or `deterministic` in `--engine` | Your value wins | Nothing |
| A task with a fast table from 0.37.0 | It keeps answering the same requests; each replica serves it through the model until it has timed the table on its own requests (30 paired timings) | Install the new extra on every replica; on a server with no route to the Hub, fetch the two files first |

## 0.37.0: tasks whose options change with every request, and an opt-in fast table

### What changed

- **`POST /v1/tasks` takes `"options": "dynamic"`** for a recurring question whose options differ in every request (a brand from a product title, which of a request's tools to call). The task is matched on the question's instructions, each example carries its own options, and a `certify` block is required: the task is always certified, on decisio's top probability whatever the options, with a small re-ranker kept where cross-validation shows a gain ([tasks.md](tasks.md#tasks-whose-options-change-with-every-request)).
- **A new traffic signal**, `unseen_options`, in the status of such a task: the share of requests none of whose options the examples contained, watched where options recur in the examples (`armed` says whether). It suspends certification while it alerts.
- **`"fast_table": true` on `POST /v1/tasks`.** A task of short texts can get a sentence encoder and a classifier on the host CPU in front of decisio. The registration times it against decisio and keeps it only if it saves at least 25% of the time per request. See [tasks.md](tasks.md#a-fast-table-in-front-of-decisio-opt-in).
- **A new extra, `decisio[table]`** (sentence-transformers and scikit-learn). Nothing else needs it.
- **A task with a table has a cascade certificate** (`table_threshold`, per-stage counts, `decisio_only`), its answers carry `answered_by`, and `status.fast_table` shows what each replica does with the table.

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| Any existing task or server | Nothing changes | Nothing |
| A dynamic task on a decisio before 0.37.0 | Its record is refused (an unknown format) | Upgrade |
| A new task registered with `"fast_table": true` | The table is kept or dropped by its timing; the report says which | Install `decisio[table]` on every replica that will serve it |
| Replicas on different CPUs or cards | A replica on a stack other than the table's timing serves the task through the model until it has timed the table itself | Nothing; `status.fast_table` shows it |

## 0.36.0: the intent head needs 2 labelled examples of every option

### What changed

- **`intent_head.MIN_PER_OPTION` is 2, not 5.** A task registered with `POST /v1/tasks` on a question of 10 or more options gets an intent head when every option has at least 2 labelled examples. Before, two or three rare options out of 77 switched the head off for the whole task, and it served calibration only. The head's 5-fold cross-validation and its temperature are unchanged, so the head is still declined where the plain readout wins ([tasks.md](tasks.md)).
- **A declined head names the options that are short.** The `reason` in the registration response lists each option with its example count, and the head record has `short_options`.

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| A server with no registered tasks | Nothing changes | Nothing |
| A stored task whose head was declined for short options | It stays as stored, calibration only | Register it again to get the head |
| A stored task that already has a head, or a question with fewer than 10 options | Nothing changes | Nothing |
| A task registered with 2 to 4 examples of some option | It gets a head where it had none; its answers and its certificate change | Certify it again |

Measured offline on ten decision sets: pooled macro-F1 +1.08 points, BANKING77 at 1,000 examples from 73.4 to 81.2 (31B) and 69.9 to 80.7 (12B); see [tasks.md](tasks.md#when-it-helps-and-when-it-does-not).

## 0.35.0: thinking on chosen question types, a repository's long-state ceiling, and the commit-think flavor

### What changed

- **`--think-types choice,score`** and `defaults.think.types` limit thinking to the named question types ([running.md](running.md#thinking-when-unsure)). Without a list every type may think, as before; with one, the list is in `/health` and the serving-stack fingerprint.
- **`defaults.over_limit_tokens`** (`tuned-config --over-limit-tokens N`) lets a repository state the prompt ceiling a truncating server cuts to; `--over-limit-tokens` still beats it ([running.md](running.md#states-over-the-limit)).
- **A tuned repository can be the `commit-think` flavor** ([running.md](running.md#flavors)). An older decisio refuses such a repository (its flavor name and `defaults` keys are unknown).

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| Any existing repository or server | Nothing changes | Nothing |
| A server with `--think` and no list | Every type may think, as before | Nothing |
| A `commit-think` repository on a decisio before 0.35.0 | Refused | Upgrade |

## 0.34.0: a tuned model can be an MLX repository

### What changed

- **`hub tuned-config --mlx-conversion TOOL@VERSION --mlx-bits N --mlx-group-size G`** writes the `decision_config.json` of an MLX conversion of a tuned model, and `--backend mlx --base owner/name` serves such a repository with its defaults ([running.md](running.md#mac-with-mlx)). A server for vLLM refuses it with the reason. An older decisio reads the file's weights section as an unknown dtype and refuses the repository.

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| Any existing repository or server | Nothing changes | Nothing |
| An MLX tuned repository on a decisio before 0.34.0 | Refused | Upgrade |

## 0.33.0: error-compensating rounding for the FP8 merge, and emulated precision casts on FP8 bases

### What changed

- **`hub_fp8 merge --gptq CALIBRATION`** rounds the merged weights to FP8 with the rounding error of each column carried into the columns after it, using the layer-input statistics of a calibration file ([running.md](running.md#shipping-a-tuned-model)). The stored format, the scales and the load path are unchanged; only some codes move one step. The report and the tuned record say that it was used. Without the flag the output is what it was.
- **`--emulate-precision-casts on|off|auto`** switches torch inductor's `emulate_precision_casts` (`TORCHINDUCTOR_EMULATE_PRECISION_CASTS=1`) before the engine starts, and `auto`, the default, turns it on for FP8 bases: the 12B FP8, the 31B served FP8 (stored or quantized on load) and a tuned repository of either ([running.md](running.md#precision-casts---emulate-precision-casts)). The compiled kernels then keep each bf16 rounding step, which narrows the difference between two cold starts (it does not guarantee they agree). It is recorded in the start line, `/health` and the serving-stack fingerprint, and refused when the environment says the opposite. **It changes FP8 numerics once**: an answer can differ in the last digits from the same request on 0.32.0 or earlier. bf16 servers are unchanged.

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| `hub_fp8 merge` without `--gptq` | Nothing changes | Nothing |
| An FP8 server (12B FP8, 31B, a tuned FP8 repository) with no flag | Emulated casts on; the serving-stack fingerprint changes, so every certificate made on 0.32.0 or earlier is suspended (`serving_stack_changed`); answers can differ in the last digits, so recorded FP8 answers will not match bit for bit; the first start compiles from cold (about 30 to 60 s more on the 12B) | Certify again and record FP8 goldens again; `--emulate-precision-casts off` keeps the earlier arithmetic |
| An FP8 checkpoint served by plain vLLM or another server | Not affected by decisio's flag: two cold starts can still differ | Set `TORCHINDUCTOR_EMULATE_PRECISION_CASTS=1` in the environment before Python starts |
| An FP8 server started with `TORCHINDUCTOR_EMULATE_PRECISION_CASTS=0` in the environment | Refused at start with the reason | Unset the variable, or pass `--emulate-precision-casts off` |
| A bf16 server | Nothing changes | Nothing |
| A checkpoint made with `--gptq` (new) | Same format and speed; some codes differ from round to nearest | Check its answers on a card before relying on it |

## 0.32.0: projections can stay in bf16 inside an FP8 checkpoint, and batch-invariant kernels from a flag or a repository's defaults

### What changed

- **`hub_fp8 convert|merge --keep-bf16 SPEC`** leaves whole layers, a projection in every layer, or single groups in bf16 inside the FP8 checkpoint ([running.md](running.md#shipping-a-tuned-model)); the merge rounds those tensors once, stochastically, from the fp32 merge. Without the flag the output is what it was.
- **`--batch-invariant on|off`** switches vLLM's batch-invariant mode (`VLLM_BATCH_INVARIANT=1`) before the engine starts, and a tuned repository can make it its default (`defaults.batch_invariant`, written by `hub tuned-config --batch-invariant`), so `--base <repository>` runs it with no environment variable ([running.md](running.md#batch-invariance---batch-invariant)).
  It is recorded in the start line, `/health` and the serving-stack fingerprint, and refused when the environment says the opposite. An older decisio refuses a repository that carries the key.
  Off, nothing changes.
- **`hub_fp8 convert|merge` and `hub_bf16 merge` refuse an `--out` that already holds files** unless `--overwrite` is given, because vLLM's compiled-graph cache is keyed by the checkpoint's path and a checkpoint rewritten in place can crash or run a stale graph ([running.md](running.md#shipping-a-tuned-model)).
- **`hub tuned-config --external-form TOOL@VERSION`** records a tuned FP8 checkpoint that another tool made (for example `llm-compressor@0.8.1`, FP8_DYNAMIC) from a hand-written report, instead of refusing it for having no decisio merge report ([running.md](running.md#shipping-a-tuned-model)). An older decisio reads such a file as a merge record without decisio's counts and refuses it.

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| `hub_fp8` without `--keep-bf16` | Nothing changes | Nothing |
| A checkpoint made with `--keep-bf16` (new) | Its config lists the kept modules in `ignore`; vLLM 0.31.0 loaded and served one such 12B checkpoint on one card; check yours | Check on a card before relying on it |
| A server with no flag and a repository without the key | Nothing changes | Nothing |
| `--batch-invariant on`, or a repository that asks for it | Other kernels: about 1.03 times a single read on FP8, 1.6 times on bf16; the answers are not those of the other kernels; certificates made without it are suspended | Measure on your model; certify again |
| A script that writes a conversion or merge into a folder that already has files | Refused with the reason | Use a new folder per checkpoint, or add `--overwrite` and clear vLLM's compile cache |
| A tuned FP8 checkpoint made by another tool (new) | Recorded with `--external-form`; served as a stored FP8 checkpoint | Needs this release or later on the serving side |


## 0.31.0: a tuned repository can be a flavor, and can leave the adapter's repository name out

### What changed

- **A tuned repository's `decision_config.json` (`/2`) can carry a `flavor` block and read-twice keys in `defaults`** ([running.md](running.md#shipping-a-tuned-model)): a repository of a tuned model is then one of the flavors `calibrated`, `commit` or `read-enhanced`, named by its `served_name`.
  The server it starts is named by the file, reads twice where the defaults say so, and reports the flavor and any flag that differs from it, as a base's flavors do; `hub tuned-config --flavor ... --served-name ... --read-twice-under N` writes the file and `hub check` refuses one that disagrees with its flavor.
  A repository with no `flavor` block is served exactly as before, and its digest is unchanged.
- **`tuned.adapter.repository` in a tuned repository's `decision_config.json` is optional** ([running.md](running.md#shipping-a-tuned-model)): `hub tuned-config` without `--adapter-repository` writes the file without it, and the file still records the adapter's revision, sha256s, rank and alpha.
  A file that names the repository is read as before. An older decisio refuses a file without it ("tuned.adapter.repository must be a string").

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| A tuned repository with no `flavor` block | Nothing changes | Nothing |
| A tuned repository with a `flavor` block (new) | Served under its flavor's name; an older decisio serves it as a tuned model with no flavor, and refuses one with read-twice keys | Use this release or later |
| A tuned repository whose file names the adapter's repository | Nothing changes | Nothing |
| A tuned repository whose file leaves it out (new) | Needs this release or later | Use this release or later |

## 0.30.0: the 31B in bf16

### What changed

- **`--base gemma-4-31b-bf16`** serves Google's 31B checkpoint as published, in bf16, with no quantization, beside the default 31B (FP8) ([running.md](running.md#the-31b-in-bf16)).
  Until now the 31B could only be served in FP8 (stored, or quantized on load).
  Its profile, temperatures and layout are the 31B's; its key, served name and fingerprints are its own, so tasks and certificates made on the FP8 31B are not applied to it.
  It needs a card with room for 57.91 GiB of weights and a KV cache; the context ceiling is 65,536, not measured at bf16.

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| `--base gemma-4-31b`, or a 31B checkpoint without `--base` | Nothing changes (FP8) | Nothing |
| `--base gemma-4-31b-bf16` (new) | The bf16 31B, vLLM only | Check `/health` for the context it chose; compare before relying on FP8 records |

## 0.29.0: a header that does not outgrow the context

### What changed

- **Under the header layout a request whose rows would be over the context is answered, not refused.**
  The header lists the instructions of every question on every row, so a request with many long instructions could render a row several times longer than the plain layout's and past the context (a 422).
  The server now lists as many of the questions as fit, in the request's order, and none when no line fits (the plain layout's row).
  The response says so (`header_limited`, `x-decisio-layout`, `/health`), `usage.input_tokens` counts the header that was read, and a certified task's answer in such a request is not certified (`header_limited`).
  A request whose rows fit is built as it always was ([running.md](running.md#a-header-over-the-context---header-limit)).
- **`--header-limit auto|off|TOKENS`.** `off` restores the 422; a number also caps the header's tokens.
- **The 422 for a row nothing can bring under the context says where its tokens are** (header, state, longest question, template) and what to do.

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| The header layout (the Gemma default) and requests whose rows fit | Nothing changes | Nothing |
| The header layout and a request that was refused for its length | It is answered, with a shorter header, and the response says so | Compare against `--layout plain` where the answer matters; or `--header-limit off` for the 422 |
| Certified tasks | An answer in a limited request has `certified: false`, reason `header_limited` | Nothing |
| `--layout plain` or the Qwen base | Nothing changes | Nothing |

## 0.28.1: the 12B's calibrated yes/no temperatures per precision, and a warning from the adapter fit tool

### What changed

- **The 12B's calibrated yes/no temperature is now fitted per precision, on items that share no text with a public benchmark's test set:** 4.84 on bf16 (was 4.83) and 4.72 on FP8 (was 4.83); score stays at 7.85 and choice at the base's 3.592 ([running.md](running.md#flavors)).
  The change is inside the fit's noise (bootstrap 95% intervals of about 4.1 to 5.4); no answer changes, only the confidences move, by at most about 0.01 of a probability.
- **`adapter_temperatures fit` and `fit-split` warn when `--layout` is not given.** The file then records no layout, and a server that loads the adapter treats it as plain-trained and holds a header-default base at plain; the warning says so.
  Give `--layout header` (or `plain`) to record the layout the reads were taken under.

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| `--flavor calibrated`, `commit` or `read-enhanced` on the 12B | Yes/no confidences move slightly (FP8 by the larger step) | Certify tasks again under the flavor |
| Anything else | Nothing changes | Nothing |
| A script that calls the fit tool without `--layout` | Same output, and a warning on stderr | Add `--layout header` or `--layout plain` |

## 0.28.0: a default adapter, the commit flavor, and the 12B's calibrated temperatures

### What changed

- **`--default-adapter NAME`** answers a request that names no adapter with a loaded adapter ([running.md](running.md#a-default-adapter)), so a client that sends no `adapter` field (a benchmark kit, a plain caller) gets the tuned model. `"adapter": "none"` still asks for the base, and a request naming another loaded adapter gets that one. The serving-stack fingerprint holds the default only when one is set. A server started without it is what it was.
- **The `commit` flavor replaces `thinking-commit`.** The flavors are `calibrated`, `commit` and `read-enhanced`; `commit` is the header layout with the commit rule on, the calibrated temperatures and no thinking, served as `Decisio-31b-commit`, `Decisio-12b-commit` or `Decisio-12b-fp8-commit`. Thinking is an ordinary option (`--think`), not a flavor.
- **On the 12B (both precisions) `calibrated` and `commit` start,** with yes/no at 4.83 and score at 7.85 (choice stays at the base's 3.592), fitted by minimum log loss on readouts under the header layout and judged on calibration ([running.md](running.md#flavors)); `read-enhanced` uses the same temperatures. On the 31B `calibrated` and `commit` still refuse to start until its temperatures are fitted.

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| Without `--default-adapter` and without `--flavor` | Nothing changes | Nothing |
| `--default-adapter NAME` (new) | Requests with no `adapter` field are answered by that adapter; certificates made under another default are suspended; a plain request matching a registered task is refused (tasks read the base) | Ask a task's questions with `"adapter": "none"`; certify again under the new setup |
| `--flavor thinking-commit` | Refused: it is not a flavor any more | Use `--flavor commit`, and `--think` if you want thinking |
| `--flavor calibrated` or `commit` on the 12B | Served at the calibrated temperatures | Certify tasks again under the flavor |
| `--flavor calibrated` or `commit` on the 31B | Refused until its temperatures are fitted | Nothing yet |

## 0.27.0: read twice, think-mode temperatures, per-type profile temperatures and flavors (all opt-in), and a truncation fix

### What changed

Read twice:

- **`--read-twice-under N`** writes a request that read once is at most N counted input tokens (the header, the state and each question's text) twice, the second copy after `Read the same input again before answering:`; **`--read-twice-max-questions R`** reads a request with more than R questions once, whatever its size ([running.md](running.md#read-twice---read-twice-under-n---read-twice-max-questions-r)). Both are **off by default and read twice is never the default**: with them off every prompt, fingerprint and task key is what it was.
  On the 31B with the header: N = 2,000 is the measured choice on our own proxies (+3.2 pooled, the smallest within 0.25 points of the best) and +1.8 on a public multi-domain sample with p80 latency about 866 ms; a threshold of 3,000 counted on rows gave +1.9 with p80 at or over a 1,000 ms target. It roughly doubles the input tokens of the requests it applies to (so it is off by default), and `usage.input_tokens` counts both copies. On the 12B the same step added nothing within noise.
- Tasks registered, and certificates made, under one setting are not applied under another.

Think-mode temperatures:

- **A separate temperature for the answers that thought.** A tuned repository's `defaults.think_temperatures`, an adapter file's `think_temperatures`, and `--think-temperature-choice|noul|score` give a temperature per question type for the mix of the plain read and the read after the reasoning ([running.md](running.md#thinking-when-unsure)).
  The single-pass temperatures and bands are unchanged, and so is which questions think: the unsure test still reads the single-pass temperature.
  A type with no think temperature keeps its single-pass temperature, so a repository or a server that does not set them answers exactly as before.
- **`python -m decisio.serve.adapter_temperatures fit-think`** adds them to an adapter file from labelled mixes of questions that thought.
  `python -m decisio.hub tuned-config` carries them into a repository's `defaults` and the think fit's method (never its data).
- **The fingerprint** of a server that thinks holds its think temperatures when it has any (`serving.think.temperatures`); a task certified under other ones is `think_mode_changed`.
  A server that does not think, or has none, keeps the fingerprint it had.

Flavors:

- **`--flavor calibrated|thinking-commit|read-enhanced`** serves a named configuration of a Gemma base on the header layout, named `Decisio-31b-<flavor>`, `Decisio-12b-<flavor>` or `Decisio-12b-fp8-<flavor>` ([running.md](running.md#flavors)). A flag you give still wins and is recorded as an override. `calibrated` refuses to start until its temperatures are fitted; the other two serve with their pending values marked. **A server with no `--flavor` is what it was.**

A base's profile can carry per-type temperatures and bands:

- **A base's profile can hold a temperature for yes/no and for score, and choice temperatures by band of option count**, beside the global and choice ones ([running.md](running.md#refitting-the-bases-temperatures-for-a-layout)). It is the last word of the precedence (a flag, `--temperatures-file`, a tuned repository's defaults, then the profile). **No base sets them in this release**, so every served temperature is what it was; the exported hub profile is unchanged, so repository files exported before this still agree.

Fix:

- **`--over-limit truncate` works under the header layout.** In 0.26.0 the room the cut left for the state did not count the header's list of the request's questions, so a truncated request whose list was longer than the 32-token margin came out over the ceiling and the engine refused it with a 422 (27 of 60 items at a 85,000-token target on a 65,536 ceiling, 12B). The cut now counts the list: the state keeps exactly what the rows leave, and every such request is answered. Nothing changes on the plain layout, and nothing for a server that refuses over-limit states (the default).

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| Without `--read-twice-under` | Nothing changes | Nothing |
| A Gemma base with `--over-limit truncate` (or a request's `over_limit: truncate`) on the header layout | Requests whose question list was longer than 32 tokens got a 422 in 0.26.0 and are answered now, from a state cut by the list's length | Nothing |
| `--read-twice-under N` (new) | Short requests are read twice; tasks and certificates of other settings are not applied | Choose N and R from a run of your own; register and certify again under them |
| Any server that does not use `--think` or a repository with `defaults.think` | Nothing changes | Nothing |
| A thinking server and a repository or file without think temperatures | Nothing changes | Nothing |
| A repository with `defaults.think_temperatures` | Needs this release or later; an older decisio refuses the file (an unknown key of `defaults`) | Run this release or later |
| A server given think temperatures | Thinking answers are served at them; certified tasks made without them are suspended (`think_mode_changed`) | Certify the tasks again |

## 0.26.0: the Gemma bases are served with the header layout (answers change)

### What changed

- **The Gemma bases (the 31B, the 12B and the 12B in FP8) now put the request's questions before the state** (`Questions that will be asked about the context:`, a `- <question>` line each), then the state and the question as before. **Answers change.** Measured on the 31B against the plain layout: +5.0 points on a Decision Index sample, +4.4 on H776 and +7.4 on hard390 (95% intervals [2.9, 6.9], [2.3, 6.4], [3.1, 11.8]), -0.4 on dev500 (within noise); on the 12B the gain was smaller (+3.8 on the Decision Index sample, +3.6 on dev500, +0.9 on H776, which is within noise) and concentrated in requests with many questions about one state ([running.md](running.md#the-header-layout---layout)). The Qwen base is unchanged.
- **Who is not affected: a server that loads something fitted or trained on the plain layout keeps serving plain, and says so.** Stored tasks (a directory, a shared store or a file) that apply to the server, abstention tasks written before this release, and adapters or tuned repositories with no recorded layout hold the layout at plain; the start prints `LAYOUT plain (held at plain; this base's default is header): ...` and `/health` carries `systemone.layout`. Nothing that exists changes on upgrade.
- **How to keep the old behaviour everywhere: `--layout plain`.** How to move a taught deployment to the header: register its tasks again under `--layout header` (a task is kept under the layout it was fitted under; the records of the old ones are not applied under the new layout) and measure.
- **The cost, for clients that ask a series of questions about one state** (agents, games, teach-it loops): a state cached for one set of questions is not reused for another, so each later question costs like a first question (the 31B, 3,000 tokens: 485 ms against 41; 16,000 tokens: 3,370 ms against 94). They want `--layout plain`. Every response carries `x-decisio-prompt: layout=...; tokens=...; cached=...` to see it.
- **Tuned repositories and adapters can record their layout:** `defaults.layout` in a repository's `decision_config.json` (`hub tuned-config --layout`; an older decisio refuses a repository that has the key), `layout` in an adapter's `decisio_adapter.json` (`adapter_temperatures fit --layout`). A model is served on the layout it records, plain when it records none; the fine-tuned adapters have not been measured under the header.
- `usage.input_tokens` counts the header (3 to 10% more on single-question items).
- Tasks registered, and certificates made, under one layout are not applied under another (the same rule as `--prompt-tail`).

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| A Gemma base with nothing stored and no adapter (a new deployment, a board run) | Answers change: the header layout | Nothing, or `--layout plain` to keep the old answers |
| A Gemma base with stored tasks, abstention tasks, or an adapter or tuned repository without a recorded layout | Nothing changes: the server holds `plain` and says why | Register again under `--layout header` when you want to move |
| Clients that ask a series of different questions about one state | Later questions cost like first ones under the header | `--layout plain` |
| The Qwen base | Nothing changes | Nothing |
| A tuned repository that records `defaults.layout` | An older decisio refuses it | Run this release or later |

## 0.25.0: taught tasks kept across restarts, and shared between replicas

### What changed

- **`--tasks-dir PATH`** keeps every taught task (calibration and head tasks, and abstention tasks) in a directory, written through atomically before the response and loaded at start ([tasks.md](tasks.md#saved-to-disk---tasks-dir)).
  A write that fails fails the request (500) and nothing is registered.
  **`--require-tasks N`** refuses to start with fewer than N usable tasks, so a lost store cannot silently become untaught answers.
- **Abstention tasks** can be imported (`POST /v1/abstention/tasks/import`) and removed (`DELETE /v1/abstention/tasks/{id}`), and `GET /v1/abstention/tasks` is their export.
  An abstention task now applies only on the served name it was fitted for; a task fitted under another served name is kept and not applied.
- `GET /v1/tasks`, `GET /v1/abstention/tasks` and `/health` say where tasks are saved and how many are loaded and apply.
- **`--task-store URL`** shares taught tasks between replicas through object storage (S3 and S3-compatible services, `gs://`, `az://`; `decisio[task-store]`, in the image): a task taught on one replica reaches the others within `--task-store-poll-seconds` (5) as the exact fitted record. A write names the version it replaces and answers 409 if the store holds another (`?replace=1` overrides); `--task-store-readonly` makes a replica follow without teaching; an unreachable store stops teaching (503), not serving ([tasks.md](tasks.md#replicas-a-shared-store---task-store)).

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| No `--tasks-dir` | Nothing changes, except that an abstention task fitted under another served name is no longer applied | Nothing; re-register such a task under the served name |
| `--tasks-dir` (new) | Tasks survive a restart; one directory belongs to one server | Put it on a volume that outlives the container; add `--require-tasks N` |
| Several replicas | Each is its own server; `--tasks-dir` does not share tasks between them | Give each its own directory, or start them all with `--task-store` |
| `--task-store` (new) | Tasks are shared; a second registration of one task is a 409, and a certificate is suspended on a replica of another stack | Run one stack if you certify; mark all but one replica `--task-store-readonly` if fitting should stay on one |

## 0.24.0: the 12B in FP8, batching that batches, thinking that reasons

### What changed

- **The Gemma 4 12B in FP8, as a second precision** (`--base gemma-4-12b-fp8`, [running.md](running.md#the-12b-in-two-precisions)).
  The bf16 12B stays the 12B's default and the base every 12B record was measured on.
  FP8 is its own function (on 200 requests the top answer was the same as bf16's on 96%, the largest difference 0.438), with its own served name, task fingerprint and certificates, and it takes the full 65,536-token context on a 32 GB card where the bf16 12B starts only at 4,096.
  A stored FP8 checkpoint is loaded as stored on either Gemma base; `--base gemma-4-12b` with an FP8 checkpoint is refused, naming the FP8 base.
- **`--concurrency batched` no longer stalls.** In 0.23.0 it was slower than serial on requests about new states, because vLLM's tokenizer pool deep-copied the whole tokenizer for each thread tokenizing at once.
  The engine's tokenizer is now used one call at a time.
  Measured on one RTX 5090 with the FP8 12B and new states of about 1,000 tokens: 8.9 and 9.2 requests a second at 8 and 16 clients against 7.2 serial.
  Other bases, client counts and traffic were not re-measured; measure on your own.
  Serial servers are unaffected.
- **Thinking now reasons on a default server.** Think mode (0.21.0 to 0.23.x) did not reason on a default server: decisio's hidden-readout class writes the hidden state into reserved logit columns on every row, a read allows only its labels and never saw them, but the greedy writing of reasoning may sample any token, took those columns, and wrote reserved token ids for the whole budget.
  Every thinking question ran to `--think-budget` tokens and the read after it followed junk; answers that thought in those releases are not what thinking is meant to give.
  The writing call now runs with those columns switched off.
  Measured on one RTX 5090 (vLLM 0.31.0, decisio 0.24.0, the 12B in FP8, 20 questions one at a time, 2026-10-21): real reasoning on all 20, 15 stopped on their own at the end of the turn (median 402 tokens), 5 hard items ran to the 512-token budget, no request failed.
  Ten ids of the readout range appeared in 6,348 written tokens; each is an ordinary word in coherent text (the range holds real vocabulary tokens as well as the hidden-state columns), not a leak (`runs/2026-10-21_5090-think24/`).
  That shows the mechanism works on one card and base, not how much thinking helps.
  A question whose reasoning comes back unusable (mostly reserved ids) is answered at its single pass, marked `thinking: unavailable` with the reason in the response, logged, and counted in `/health` under `systemone.think.unavailable`; the request does not fail.
  Thinking with decisio's hidden-readout class needs the engine in the server's process (`--engine-process in`, the default); with `--engine-process separate`, `--think` is refused at start with the reason (serve a text-only class with a second engine for the head to think there).

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| `--base gemma-4-12b-fp8` (new) | A second 12B, in FP8; its answers differ slightly from bf16's | Choose it for memory and speed; refit temperatures on FP8 reads before relying on them |
| `--concurrency batched` | Throughput on new states is now above serial where measured; answers are unchanged | Measure on your traffic |
| A server with `--think`, a request's `"think": true`, or a repository whose `defaults.think` is on | Thinking answers change: the reasoning is text now, usually shorter than the budget, so they are also faster | Check your factor against measured answers; certify tasks again if you certify under thinking |
| `--think` with `--engine-process separate` | Refused at start, with the reason | Use the default engine process, or a text-only class with a second engine |
| Everything else | Nothing changes | Nothing |

## 0.23.0: batching concurrent requests (opt-in)

### What changed

- **`--concurrency batched`** scores the requests waiting for the engine together, in one engine call, up to `--batch-max-requests` (16) ([running.md](running.md#concurrency)).
  The default stays `--concurrency serial`, one request at a time, unchanged.
  On a batched server a certified task's questions and every task registration and certification read still take the serial path; the other answers can move slightly with the traffic they arrived with.
- **New fields:** `concurrency` in `/health` (`{"mode": "serial"}` on a serial server; the calls and requests per call on a batched one), the header `x-decisio-batch` and `timing.batch` on `/v1/answer` when a request shared a call, and `shared_skipped` in a task monitor's facts when the monitor skipped answers scored in a shared call.
- **A new certificate reason, `concurrency_changed`:** on a batched server the mode is part of the serving-stack fingerprint, so a task certified on a serial server is not served as certified by a batched one, and the other way round.
  The response schema (`docs/reference/openapi.json`) now lists every `certified_reason` the server gives; `state_truncated` and `think_mode_changed` were missing from it.
- **The engine's lock is first come, first served** on the vLLM engine and the CPU stand-in, on every server: under load a request waits for the requests that arrived before it, in order.

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| A serial server (the default) | Nothing changes: the same answers and serving-stack fingerprint; `/health` has one more field | Nothing |
| `--concurrency batched` | Uncertified answers can depend on the traffic; certified tasks made on a serial server are suspended (`concurrency_changed`) | Certify the tasks again on the batched server, or keep serial |
| A client that reads `certified_reason` | A new value, `concurrency_changed`, only from a batched server | Treat it as the other suspension reasons |

## 0.22.0: a tuned 12B repository

### What changed

- **The Gemma 4 12B can be shipped as a tuned repository** (`decisio.decision_config/2`), stored in bf16 as the 12B is served ([running.md](running.md#shipping-a-tuned-model)).
  `python -m decisio.hub_bf16 merge` adds the adapter in fp32 and rounds once to bf16, stochastically and seeded (the seed is in the report and the repository's file); every other tensor is the base's, byte for byte. `python -m decisio.hub tuned-config --base gemma-4-12b` writes the file.
  A tuned 12B is served at its repository's defaults exactly as a tuned 31B is: temperatures and choice bands, the commit setting, `over_limit`, and `think`.
- **A tuned repository's file no longer says anything about the data.** `tuned-config` keeps the method of the temperature fit and drops the fit tools' notes on data, counts and details; `defaults.fit.data` is no longer required (files that have it still load).

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| The bases and `/1` repositories | Nothing changes | Nothing |
| A tuned 31B repository | Nothing changes; a new `tuned-config` writes a `fit` without `data` | Nothing |
| A tuned 12B repository | Needs 0.22.0 or later; an older decisio refuses it by its schema | Run 0.22.0 or later |

## 0.21.0: think when unsure

### What changed

- **A server can read an unsure question again after the served model has written its own reasoning** ([running.md](running.md#thinking-when-unsure)).
  It is off unless asked: `--think`, a request's `"think": true`, or a tuned repository's `defaults.think` (its factor and budget).
  A question below its type's threshold times `--think-factor` (choice 0.75, yes/no 0.92, score 0.70) with at most 16 options is sent again with a fixed prefix, the same model writes up to `--think-budget` (512) tokens, a fixed suffix follows and the options are read again; the two reads are mixed in log space and go through the temperature a single read gets.
- **New fields when it is on:** `thinking` in the response, `usage.thinking_tokens` (and `usage.output_tokens` counts the reasoning tokens), `x-decisio-think-ms` and `x-decisio-think-tokens`, and `systemone.think` in `/health`.
- **A new certificate reason, `think_mode_changed`:** the server's think setting is part of the serving-stack fingerprint when it is on, so a task certified one-pass is not served as certified by a server that thinks, and the other way round.
  Questions of a registered task are always answered at one read.
- **One more kind of vLLM call:** thinking is the only call that generates text; its length is a server setting, never a request field ([SECURITY.md](../SECURITY.md)).

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| A server without `--think` and a request without `think` | Nothing changes | Nothing |
| A tuned repository whose `defaults` carry `think` | Needs 0.21.0 or later; 0.20.0 refuses the file | Run 0.21.0 or later |
| Certified tasks on a server you start with `--think` | Suspended (`think_mode_changed`) | Run without `--think`, or certify the task again |
| The MLX build | `--think` is refused at start | Nothing |

## 0.20.0: tuned repositories, and states over the prompt limit

### What changed

- **A tuned model has its own repository format, `decisio.decision_config/2`.**
  It keeps the base's profile exactly and adds `tuned` (the base, the adapter with its digests, the merge report, every weight file by sha256) and `defaults`: the temperatures per question type, the choice bands, the commit setting, and optionally `over_limit`.
  A plain request to such a repository gets those defaults with no flag and no adapter field; a flag beats the repository, and `--temperature-choice` drops its bands.
  An older decisio reads `/1` only and refuses a `/2` repository by its schema, instead of serving the model at the base's temperatures.
  `python -m decisio.hub_fp8 merge` writes the merged FP8 weights (an adapter added in fp32 and quantized once), and `python -m decisio.hub tuned-config` and `check` write and verify the file ([running.md](running.md#shipping-a-tuned-model)).
- **A state over the engine's prompt ceiling can be answered from its start.**
  `--over-limit truncate`, a request's `over_limit` field, or a tuned repository's `defaults.over_limit` cuts the state (never a question) once per request; the response carries `state_truncated` and the header `x-decisio-state-truncated`, and no answer of a truncated state is certified (`certified_reason: "state_truncated"`).
  The default is `refuse`, as before ([running.md](running.md#states-over-the-limit)).
- **New flags:** `--over-limit`, `--over-limit-tokens`, `--noul-commit` / `--no-noul-commit` (the pair; a tuned repository states its own commit setting).

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| The default base or a `/1` repository, no new flag | Nothing changes: the same temperatures, the same refusals | Nothing |
| A script that reads `/health` | It has new fields (`systemone.over_limit`, and for a tuned repository `systemone.repository_defaults` and `choice_bands`) | Nothing, unless it rejects unknown fields |
| A tuned (`/2`) repository | Served at its defaults; an older decisio refuses it | Run 0.20.0 or later |
| Certified tasks | Suspended by the new version as after any upgrade | Certify them again |

## 0.19.0: decisio's name only on the wire, in new records and in the served name

### What changed

- **Only `x-decisio-debug` and `x-decisio-route` are read as request headers.**
  The earlier spellings of those two headers, with the project's former name in place of `decisio`, are ignored, not refused: a request that still carries one is served as if it did not, so a client that sent the debug header gets no `decisio_debug` field and one that sent the route header gets the route the server picks.
  Responses never carried the earlier spellings.
- **New task records and the Qwen base's served name use decisio's name.**
  A task is written as `decisio-task/1`, with `decisio-task-prior/1`, `decisio-intent-head/1`, `decisio-certificate/1` and `decisio-abstention/1` inside it, and the Qwen base's served name is `decisio-qwen3.6-35b-a3b-letters`; the server writes no record, header or served name that carries the former name.
- **Records and requests that use the earlier names are still accepted.**
  A task record in the earlier format ids loads and applies as written (it is not rewritten), a task fitted under the Qwen base's earlier default served name applies on a server with the current one, and a request's `model` is not checked against the served name, so the earlier served name is accepted and echoed like any other.

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| A client or script that sends the earlier debug or route header | The header is ignored: no debug readout, no route choice | Send `x-decisio-debug` / `x-decisio-route` |
| Stored tasks in the earlier record formats | They load and apply as before | Nothing |
| A client that names the Qwen base's earlier served name in `model` | It is accepted; the response echoes it | Nothing; use the name `GET /v1/models` lists |
| Anything else | Nothing changes | Nothing |

## 0.18.0: adapter temperatures, more than two images, shares that fit one card

### What changed

- **An adapter can carry its own temperatures.**
  A LoRA adapter changes the scale of the readout, and the base's temperatures were fitted on the base.
  `decisio_adapter.json` beside the adapter's weights, or `--adapter-temperatures name=file`, gives the adapter a temperature per question type (`choice`, `noul`, `score`) and, for choice, optionally one per band of option count (`choice_bands`: 2-10, 11-26, 27-255 or your own).
  A request that names the adapter is served at them.
  A request that does not, and an adapter with no file, are served at the base's temperatures as before.
  `python -m decisio.serve.adapter_temperatures fit` and `fit-split` write the file ([running.md](running.md#an-adapters-own-temperatures)).
- **An adapter's identity and temperatures are in the serving-stack fingerprint.**
  `/health` shows them in `adapter_identity` and `adapter_temperatures`, so a different adapter, a retrained one or a changed temperature is a different stack.
  A server with no adapter has none of these keys.
- **The image count of a request is limited by the context, not by a cap of 2.**
  `--max-images` (default 128) is the most images one request may carry on a server started with `--image-model`.
  Lowering it saves multimodal profiling memory at start-up.
- **`--image-model` starts with shares that fit one card.**
  The text engine defaults to 0.47 of the card and the image engine to 0.49, the pair that was measured.
  Before, the defaults (0.90 and 0.50) could not fit together and the start failed in the image engine after the text engine had loaded.
  A pair with a default in it that totals over 0.96, or any pair over 1.0, is now refused at start, before either engine is built.
  A pair you give in full is yours up to 1.0.
  The start prints `ENGINE SHARES`.
- **A Marlin W4A16 checkpoint works with the default in-process engine.**
  The 0.16.0 limit that it needed `--engine-process separate` is gone: every thread that calls the engine now runs on the stream the engine was warmed up on.
- **The OpenAPI file and the flags table are generated from the code.**
  `docs/reference/openapi.json` and `docs/reference/flags.md` are rewritten at release time, and a test fails if they disagree with the code.

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| `--adapter` without a temperatures file | Nothing changes: the base's temperatures | Fit and ship a file if the adapter's answers are over- or under-confident |
| `--image-model` with no memory flag | It starts now; before, the image engine failed to load | Nothing |
| `--image-model` with only one of the two memory flags | The other takes the measured pair's value (0.47 text, 0.49 image), where before it took 0.90 or 0.50 | Give both, or check that the pair totals 0.96 or less |
| A client that sends more than 2 images in a request | Accepted up to `--max-images` and the context | Nothing |
| A Marlin W4A16 checkpoint with `--engine-process separate` | Still works | You may drop the flag |

## 0.17.0: System One's `assets` are read, and too many options is a 422

### What changed

- **A choice with more than 255 options now returns 422 instead of 400.** It is System One's rejection, a `too_long` validation error at `body.questions.<name>.choice.criteria` (`Dictionary should have at most 255 items after validation, not 256`); before, the engine refused it with a 400 and a plain `letter readout supports 1 to 255 options` message. The limit itself, 255, is unchanged.
- **System One's `assets` are now read.** A request that carried images as `assets` (placeholder names mapped to images, the placeholders written in the state or a question's text) was accepted before and answered **without its image**: the placeholder stayed text and nothing said so. Now every placeholder becomes the marker `[image N]` and its image goes to the image engine, in JSON (`data_base64`) and in multipart (`part`); a problem with an asset is a 400 in System One's `api_usage_error` shape. Details and the remaining differences from System One: [`api.md`](api.md#where-this-route-differs-from-system-one).
- **A conformance gate, C5,** compares the request and response fields with System One's published OpenAPI document (`python -m decisio.serve.systemone_conformance c5 --snapshot benchmarks/system_one_wire_0.2.0.json`).

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| A client that checks for status 400 on a choice with more than 255 options | It now gets 422 | Accept 422 (System One's own code) |
| A client that sent `assets` to decisio | Its answers before 0.17.0 were made without the images | Send them again on 0.17.0, on a server started with `--image-model` (the Qwen base); a text-only server answers with "no image engine" |
| A client that sends no `assets` and stays under 255 options | Nothing changes | Nothing |

## 0.16.0: certified tasks, drift protection and the unknown-model refusal

### What changed

- **A certified task is watched for drift by its confidences, and stops certifying while the alert is on.** The traffic monitor gained a second signal beside the answer mix: a CUSUM on how often an answer's top probability falls below the certification examples' 5th percentile. When it alerts, every answer of the task is `certified: false` with the reason `traffic_changed` until it clears (`"suspend_on_alert": false` in the certify block only reports). Measured on the stored FP8 31B on one 96 GB card, replaying 5,363 CLINC150 messages (a task with 10 examples per intent and no out-of-scope option, out-of-scope messages rising from message 1,000 to 30%): under 0.14.0 the answer mix first alerted after message 5,200, with 1,027 wrong certified answers served before it and certification left on; under 0.16.0 the first answer was withheld at message 1,570, with 40 wrong certified answers served between message 1,000 and it, and certification stopped. Registration also warns (`certificate.warnings`) when a choice task has no catch-all option. Details: [`tasks.md`](tasks.md#the-monitor).
- **A task certified before 0.16.0 has no confidence statistic, so it gets no drift protection until it is certified again.** Its monitor baseline was stored without one, and the statistic is built when the certificate is made. It keeps working as before (the answer mix alone, which reports and never suspends). **To get the protection:** certify it again on the running 0.16.0 server with `POST /v1/tasks/{id}/certify`, body `{"examples": [{"request": ..., "answer": ...}, ...]}` (labelled like the task's own; optionally `alpha`, `delta`, `min_examples`, `suspend_on_alert`), on examples that share no input with the task's fit, such as the held-out examples it was certified on. The fit is kept; the call returns the new certificate, and `suspend_on_alert` there is true unless you name it false, whatever the old certificate said. Check it took: `GET /v1/tasks/{id}` shows `status.monitor.confidence` (the statistic and its limit) and the certificate's `warnings`. Importing a task exported by an older version keeps its old certificate until you do this.
- **A certified task's questions are scored by the function that certified them.** A question a certified task matches is scored alone, in request order, by the function the certificate was made with, not batched with the request's other questions, and a task with an intent head is certified on the hidden-state read alone (registration used to read each example plain first, which on vLLM moved the confidences slightly: one measurement certified 153 answers where serving put 154 above the threshold). Registration records `served_check` (a sample of the held-out examples re-read through the serving path). A certificate made before 0.16.0 keeps its gap until it is made again.
- **A `--model` of a type no base serves is refused** instead of being given the Qwen profile; `--base <key>` with the same `--model` is the explicit way to serve it (the CPU stand-in `--backend hf` is unchanged).
- **The MLX backend downloads `--model` at `--revision`**, so `--model tachara-ai/decisio-gemma-4-31b-mlx-4bit --revision v0.15.0` pins the build.
- **Known limit: a Marlin W4A16 checkpoint (compressed-tensors, such as `google/gemma-4-31B-it-qat-w4a16-ct`) needs `--engine-process separate` on 0.16.0**, because the default in-process engine refuses its first request with a `marlin_locks` error; the in-process fix (#215) shipped in 0.18.0, and `--engine-process separate` is no longer needed.

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| A certified task made before 0.16.0 | Works as before; no confidence alert, so no suspension on drift | Certify it again on 0.16.0 (above) |
| A certified task made on 0.16.0 | The confidence alert suspends certification while it is on | Nothing; `"suspend_on_alert": false` to only report |
| A certified task with an intent head | Its next certificate is made on the hidden-state read alone | Nothing |
| `--model` of a checkpoint no base serves, on vLLM or MLX | Refused at start with the supported bases named | Add `--base <key>` if it is that base's profile |
| An MLX server with `--revision` | The conversion is downloaded at that revision (before, it was the repository's main) | Nothing |
| A certified task, exported and imported | The export carries the new baseline and `suspend_on_alert` | Nothing |

## 0.14.0: the default context follows the card

### What changed

- A vLLM server started without `--max-model-len` on a Gemma base now serves **the largest context that fits the card**, up to the base's ceiling (31B 98,304; 12B 65,536) and not below 32,768, instead of a fixed 32,768. The Qwen base stays at 32,768.
  The server asks vLLM for the longest single request the card's KV cache holds and serves the largest multiple of 8,192 of that; `/health` reports the length (`max_model_len`) and why (`max_model_len_source`, for example "auto: fits 81,920 of 98,304 on this card").
- Why: a fixed longer context can fail to start on a smaller card, and a failed start loses the whole run, while a fixed 32,768 leaves out the prompts of 50,000 to 98,000 tokens that a bigger card holds.
  The default now never fails where 32,768 would have started, and never goes above the ceiling.
  How long that is depends on the card and on `--gpu-memory-utilization`, strongly and not linearly: on an H100 PCIe 80 GB the 31B served 98,304 at the default share, 49,152 at 0.85, and did not start at 0.70 (`running.md` has the table); a card where 32,768 does not fit fails to start as it did before.
- Details: [`running.md`](running.md#the-context-length).

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| The 31B or the 12B on vLLM with no `--max-model-len` | A prompt between 32,768 tokens and the chosen length is answered instead of refused with 422; it takes longer the longer it is (the first question about a new 32,000-token state took 8.9 s on the 31B at 600 W) | Nothing, or give `--max-model-len 32768` to keep the old limit |
| The same with `--max-model-len N`, or a `max_model_len` in `--engine` | The same length as before | Nothing |
| The Qwen base, `--image-model`, `--head-engine`, `--engine-process separate`, `--backend mlx` or `hf` | 32,768, as before | Nothing |
| Certified answers | The context length served is part of the serving-stack fingerprint: a certificate made at one length is suspended at another, so one made on 0.13.0 (32,768) is suspended on 0.14.0 on the 31B or the 12B, as it already is by the new version, and a card that fits a different length suspends one made on another card | Register and certify again on the server that will serve; give `--max-model-len` to pin the length across cards |
| A client that relied on 422 for prompts over 32,768 tokens | Those prompts are answered where the card allows it | Check the length on your side, or pin `--max-model-len 32768` |

## 0.12.0: a POST that is not JSON is refused, and vLLM is 0.31.0

### What changed

- **Every POST must be JSON.** A POST whose `Content-Type` is not `application/json` (parameters such as `; charset=utf-8` are fine), or has none, is refused with 415 and `accept-post: application/json` before its body is read, on every route. Before 0.12.0 such a POST was carried out: a web page could make the server do the work (and register or replace tasks) without being able to read the answer. The one other form is `multipart/form-data` on `/v1/systemone` (the image clients), which is accepted when the request carries an `X-Decisio-Client` header with any value. `SECURITY.md`, "Cross-site requests from a web page", says why.
- **A non-finite probability is a 500, not a 400.** If an engine returns NaN or infinity, the model's arithmetic on that device is at fault, not the request: the route answers 500 with a `detail` that names the model and the engine.
- **vLLM is 0.31.0** (the lock file and the image pin it). Rebuild the environment with `uv sync` or pull the new image.
- **New and optional:** certified answers and a traffic monitor in `/v1/tasks` (`docs/tasks.md`), an abstention task that matches by option keys, and `/health`'s `state_boundary` reporting `running` while a registration is being sent.

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| A client that posts form-encoded or `text/plain` bodies, or sends no `Content-Type` | It gets 415 | Send JSON with `Content-Type: application/json` |
| A client that sends `multipart/form-data` to `/v1/systemone` | It gets 415 without the header | Add `X-Decisio-Client: <any value>` |
| A client that treats every 4xx as the request's fault | A model whose arithmetic fails now answers 500 | Treat a 500 with "not finite" as a server fault (`docs/api.md`) |
| An environment built for 0.11.x | It has vLLM 0.30.0 | Rebuild it; measurements made on 0.30.0 are labelled as such in `EVAL_CARD.md` |

## 0.11.0: the model repositories moved to tachara-ai

### What changed

- The three model repositories are now under the Hugging Face organisation `tachara-ai` (Tachara AI Lab), with the same names: `tachara-ai/decisio-gemma-4-31b`, `tachara-ai/decisio-gemma-4-12b` and `tachara-ai/decisio-qwen3.6-35b-a3b`.
  The code, the weights and the settings are the same as in 0.10.0.
- Each repository has a new revision (a new card, and a `decision_config.json` that names 0.11.0), tagged `v0.11.0`; 0.11.0 pins these.
  The 0.10.0 revisions are still in each repository, tagged `v0.10.0`, and 0.10.0 still serves them.

### The old names keep working

- Hugging Face redirects `aminry/decisio-gemma-4-31b`, `aminry/decisio-gemma-4-12b` and `aminry/decisio-qwen3.6-35b-a3b` to the new names.
  A fresh install of 0.10.0 opens all three through the old names at its pinned revisions, with no token (checked on 2026-10-08, after the move).
- 0.11.0 treats an old name as the new one: `--base aminry/decisio-gemma-4-31b` serves `tachara-ai/decisio-gemma-4-31b` at 0.11.0's pin, and `/health` reports the new name.
  `--base aminry/decisio-gemma-4-31b@<commit>` pins that commit as before.

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| A command, script or image that names `aminry/decisio-...` | It works through the redirect, on 0.10.0 and on 0.11.0 | Change the name when convenient |
| A deployment with the models already in its Hugging Face cache | It downloads the new revision of a repository it serves by default (about 31 GB for the 31B) | Pin `@<commit>` to keep the 0.10.0 revision |
| `--base gemma-4-12b` or `--base qwen3.6-35b-a3b` | Nothing: those serve the source checkpoints, as before | Nothing |

## 0.10.0: the default base is Gemma 4 31B

### What changed

- A vLLM server started with neither `--base` nor `--model` serves `gemma-4-31b`.
  Before, it refused to start.
- The container, `docker compose` and the README's Docker path served the Qwen base before, because the image set `DECISIO_MODEL=Qwen/Qwen3.6-35B-A3B-FP8`.
  The image no longer sets it: the entrypoint starts the server with `--base "${DECISIO_BASE:-gemma-4-31b}"`.
- Gemma 4 31B is served from its FP8 repository, `aminry/decisio-gemma-4-31b` (moved to `tachara-ai/decisio-gemma-4-31b` in 0.11.0, above), so the first start downloads about 31 GB and the server does not quantize Google's weights at every start.
  `--model google/gemma-4-31B-it` serves Google's weights at the pinned revision instead, quantized to FP8 each time they load, as before.
- Nothing else changed for the Qwen and Gemma 4 12B bases: their checkpoints, settings, served names and answers are the same as in 0.9.0.
  They are still chosen with `--base qwen3.6-35b-a3b` and `--base gemma-4-12b`.

### Who is affected

| You run | What happens | What to do |
| --- | --- | --- |
| `docker compose up`, or the image, with no `DECISIO_MODEL` set | The container now serves Gemma 4 31B, which is measured on a 96 GB card (an 80 GB H100 also runs it, `docs/running.md`) | To keep the Qwen base, set `DECISIO_BASE=qwen3.6-35b-a3b` (in `compose.yaml`'s `environment`, or `-e` on `docker run`) |
| The image with `DECISIO_MODEL` set | Nothing: a checkpoint alone names its own base, so the container serves what it served | Nothing |
| A derived image that relied on `ENV DECISIO_MODEL` coming from this image | It no longer comes from it, so the default base is served | Set `DECISIO_MODEL` or `DECISIO_BASE` in your image |
| `uv run python -m decisio.serve.vllm_engine --base ...` or `--model ...` | Nothing | Nothing |
| A Mac with `--backend mlx`, or Ollama | Nothing: they always named a base or a conversion (`--backend mlx` needs `--model`), so the default base changes nothing for them | Nothing |
| A client that reads the served name from `GET /v1/models`, or matches `decisio-qwen3.6-35b-a3b-letters` | A server on the default base lists `decisio-gemma-4-31b-it-letters` | Read the name from `/v1/models`, or start the server with `--served-name` |
| Registered tasks (`POST /v1/tasks`, or a `--tasks-file`) fitted on the Qwen base | A server on another base does not apply them: it prints `WARNING: tasks fitted under another model or rendering are not applied` at start, and `POST /v1/tasks/import` refuses them | Register them again from their examples (`docs/tasks.md`), or keep serving the Qwen base |

### What differs in what you get from the default base

- The wire format and the routes are the same.
- The probabilities are another model's, calibrated with its own temperatures and prompt (`docs/cli.md`), so some choices differ from the Qwen base's.
  `EVAL_CARD.md` section 7 has the 31B's measurements and section 3 the Qwen base's; the README's "Choosing a base" says when each is the better choice.
- It reads a new state more slowly: 1.6, 3.2 and 5.1 times the Qwen base's time at 300, 1,000 and 3,000 tokens (80.7, 160.1 and 438.1 ms against 49.9, 50.0 and 85.2, one card at 585 W; `runs/2026-10-06_latency-585w/`).
- It is measured on a 96 GB card on vLLM (an 80 GB H100 also runs it, `docs/running.md`); on a Mac it runs from its 6-bit MLX conversion for states up to 16,383 tokens (`docs/running.md`).
- Its probabilities repeat exactly within a session, not across sessions: near-tied answers moved between two sessions in our measurements (`EVAL_CARD.md` 7.5).

### Keeping the previous behaviour

```bash
uv run python -m decisio.serve.vllm_engine --base qwen3.6-35b-a3b    # the Qwen base, as the container served it
DECISIO_BASE=qwen3.6-35b-a3b docker compose up                       # the same in the container
```
