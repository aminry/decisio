<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright contributors to the decisio project -->

# Teaching the server your question: task registration

This guide is for someone who has never used Decisio's tasks.
It explains what a task is, when registering one helps, and how to do it end to end.
The exact rules (formats, fields, how the head reads its hidden state) are in the reference, `docs/handoffs/tasks.md`.
A runnable walk-through, which works on a laptop without a GPU, is in `examples/tasks/`.

## What a task is

A task is one question you ask again and again, with the same list of options every time.
"Which support queue should handle this ticket?" with the same twelve queues on every ticket is a task.
"Which of these four answers is right?" on exam questions, where the four answers change with each question, is not.

## Why register one

The model behind Decisio is a frozen generalist: it reads your options' names and descriptions and answers from what it already knows.
It does not know that in your company "access" means login problems and not building badges, or that it tends to pick one queue too often for your tickets.
Registering a task teaches the server both from a handful of labelled examples of your own question, without training or changing the model:

- **Calibration** fits one correction per option to the model's answer probabilities: it removes a steady bias toward some options and makes the probabilities honest.
  It works on top of the temperature the server serves the question at: the correction is fitted, accepted or declined, and served on the tempered readout, softmax(log p / T - correction).
- **The intent head**, for questions with 10 or more options, fits a small linear layer on the model's internal representation of the text: it learns what your labels mean in your data.
- **The residual head**, on Gemma 4 12B only, for choice questions of 3 or more options that the intent head does not serve (and, on image tasks, yes/no questions too), fits a small linear layer on the mean of a middle layer's states over your text or your picture, on top of the calibrated answer ([The residual head](#the-residual-head)).

Each is fitted in seconds to minutes when you register, stored with the task, and applied automatically to every later question with the same option list.
Each is kept only if cross-validation on your own examples shows that it helps; otherwise the question is served exactly as before, and the server tells you why.

## What you need

- **Examples of the same question.** Each example is one real input (a ticket, an email, a record) with the option you would want chosen.
  Every example must use the same question with the same options, in the same order, as the questions you will ask later.
- **Enough of them.**
  - For calibration: at least 10 examples, below which the server declines to fit. The calibration results under "What you get" were measured with 20 examples per task; fewer were not measured here.
  - For the head: a question with 10 or more options, and at least 2 examples of every option. The measured gains below used 10 per option, which is what we recommend; see "A few options with few examples" under "When it helps, and when it does not" for what the floor of 2 gives.
  - For the residual head: more than 50 labelled examples in the request, and a server whose engine reads layer 36's state mean ([The residual head](#the-residual-head)).
- **Examples from your own traffic.** Past inputs your team has already routed or labelled are ideal. They should look like what the server will see: the same kind of text, the same mix of options where you can.
- **A few more to check the result.** Keep some labelled inputs out of registration; `examples/tasks/evaluate.py` measures accuracy on them before and after.

## Walk-through

The commands below use the example task in `examples/tasks/`, a synthetic ticket-routing question with 12 queues, and run from the repository root.
Install the package and start a server in one terminal:

```bash
uv sync --extra dev --frozen
uv run python -m decisio.serve.vllm_engine --backend hf --model Qwen/Qwen3-0.6B-Base
```

That is the CPU stand-in, which runs anywhere; on a GPU, install with `uv sync --extra serve --frozen` and start `uv run python -m decisio.serve.vllm_engine --model Qwen/Qwen3.6-35B-A3B-FP8`.
The server is ready when `curl -s http://127.0.0.1:8000/health` answers; run the steps below in a second terminal.

### 1. Build the examples file

Registration is one `POST /v1/tasks` whose body names the task and lists the examples.
Each example is an ordinary `/v1/systemone` request with exactly one question, plus the answer you want:

```json
{
  "id": "ticket-routing",
  "examples": [
    {
      "request": {
        "state": "My card keeps getting declined when I renew.",
        "questions": {
          "route": {
            "type": "choice",
            "instructions": "Which support queue should handle this ticket?",
            "criteria": {
              "billing": "Invoices, charges on the account, plan prices",
              "payment_failed": "A card or bank payment was declined or failed",
              "...": "..."
            }
          }
        }
      },
      "answer": "payment_failed"
    },
    ...
  ]
}
```

`examples/tasks/register.py` builds this body from a CSV with `text` and `label` columns and the question in `question.json`; `examples/tasks/examples.json` is the result for the example's 120 tickets.

### 2. Register

```bash
uv run python examples/tasks/register.py --id ticket-routing --data examples/tasks/train.csv
```

or, with the prepared body:

```bash
curl -s http://127.0.0.1:8000/v1/tasks -H 'Content-Type: application/json' -d @examples/tasks/examples.json
```

The server scores every example exactly as it would serve it, fits both corrections, and answers with the stored task.
Registering the same `id` again replaces the task.

### 3. Read the response

The response has one record per correction, `calibration` and `head`, each with:

- **`applied`**: whether the server will use it. `true` means later questions with this option list are answered with the correction.
- **`reason`**: why, in words. "cross-validated gain" when it was kept; otherwise, for example, that there were fewer than 10 examples, that some option had fewer than 2 examples (head), that the question has fewer than 10 options (head), or that cross-validation on your examples prefers the plain readout.
- **`short_options`** (head, when it was declined for short options): the options that have too few examples, in option order. The `reason` gives each with its count, so you can see which few more labels would let the head be fitted.
- **The cross-validation evidence**: the server split your examples into five parts and scored each part with a correction fitted on the other four.
  - For calibration: `cv_logloss_plain` and `cv_logloss_fitted` (lower is better), `cv_acc_plain` and `cv_acc_fitted`, and `cv_t`, the test statistic of the change in log loss (negative means the correction lowered it). Calibration is kept only if log loss falls by at least 0.005 per example, `cv_t` is at most -1.645 (a one-sided 95% test), and accuracy does not fall. Both arms are read at the question's temperature, which the record stores as `temperature`.
  - **From 50 labelled examples** (counted in the request, before a certificate's held-out split), calibration fits a temperature and a bias per option together for choice and yes/no questions on Gemma 4 12B (bf16, FP8 and tuned repositories) and on the stock Gemma 4 31B FP8 checkpoint served by `--base gemma-4-31b`.
    The 12B also uses this fit for score questions with 3 to 4 levels or 10 or more.
    The fit uses four spreads of the bias's prior (0 for the temperature alone, then 0.2, 0.4 and 0.85), each weighted by how well it explains your examples (its Laplace evidence).
    The task serves their weighted mixture of softmax(log p / T - b) (`method: "evidence_averaged_temperature_bias"`).
    The record stores each point's `sigma`, weight `w`, `T` and `bias`, the question's `temperature` and the prior's `tau`.
    A task with few examples per option gets most of its weight on the temperature alone or a small bias; a task with many gets the bias it can support.
    It is always applied: there is no keep-or-drop test.
    A task that serves its head is unchanged.
    Other questions and checkpoints use the gated bias described above.
    The 31B evaluation covered six English task sets and seven machine-translated PAWS-X languages through 1,000 labels, and MASSIVE intent tasks in ten locales through 100 labels.
    Label review runs on Gemma 4 12B only.
  - For the head: `cv_logloss`, the cross-validated log loss for each penalty strength tried and for no head (`"none"`); the head is kept with the best penalty (`lambda`) if that beats no head.
  - For a kept head, its **temperature**: `temperature`, and `temperature_cv`, the head's log loss (`log_loss`) and expected calibration error (`ece`, ten bins of equal size on the top probability) on the same out-of-fold examples, `without` the temperature and `with` it, and `n`, how many examples they cover. The head fits its examples tightly and is more confident than it is right; the temperature divides its scores before the softmax to correct that. It is fitted on the examples the head did not see (each of the five folds refitted at the chosen penalty), never on held-out examples. It does not change which option is the top one, so accuracy is the same; it changes the probabilities, and so which answers clear a certified threshold. A temperature near 1 says the head was already calibrated; above 1, it was too sure. What it did to the calibration of one task on both Gemma bases is in [What you get](#what-you-get).

- **`head_v2`**: the residual head's record ([The residual head](#the-residual-head)).
  It is present on every task, and says in its `reason` when the head is not used and why.

- **`inputs_sha256`**, on both records: a digest of what registration read from the engine for your examples (the calibration's label log-scores; for a head, also the hidden states). Registering the same examples twice gives the same digest exactly when the server read them identically; if two registrations have different digests, a difference between their heads or thresholds comes from the reading, not from the fit. The reading of a Gemma base depends on what the server's cache held and, on some boxes, differs between server starts (`EVAL_CARD.md` section 6.5). A task you want to reproduce exactly is registered once and kept: export it (`GET /v1/tasks?full=1`) and import it (`POST /v1/tasks/import`); an imported task is exactly the stored one.

- **`label_review`**: the examples whose label looks wrong ([Label review](#label-review)).

Where the head is kept, calibration is not stacked on top of it: the head already includes what calibration would correct.

**When a correction is declined**, nothing is lost: the question is answered as it was before registration.
Look at the reason:

- Too few examples: add examples, up to 20 for calibration or 10 per option for the head, and register again.
- Cross-validation prefers the plain readout: the model already answers this question as well as your examples can show. That is common for a clear yes/no question.
- Check that the labels are consistent. Two people labelling the same kind of input differently look like noise, and the server will decline.

### 4. Ask a question and see the task applied

Ask the question exactly as registered:

```bash
uv run python examples/tasks/ask.py "My card keeps getting declined when I renew."
```

The response header `x-decisio-tasks: ticket-routing` says the question matched the registered task, so the task's kept corrections answered it.
No header means the question matched no task: check that its question and options are exactly those you registered.
If the task kept neither correction, the header still names it and the answer is the plain one; `GET /v1/tasks` shows what each task kept.

### 5. List, export, reload, delete

```bash
curl -s http://127.0.0.1:8000/v1/tasks                        # registered tasks and each fit's summary
curl -s 'http://127.0.0.1:8000/v1/tasks?full=1' > tasks.json  # export, head parameters included
curl -s http://127.0.0.1:8000/v1/tasks/import -H 'Content-Type: application/json' -d @tasks.json
curl -s -X DELETE http://127.0.0.1:8000/v1/tasks/ticket-routing
```

**Without `--tasks-dir`, registration is per server instance, in memory.** A restart, or a second server behind a load balancer, does not see a task registered on another.
To keep a task, either start the server with `--tasks-dir` (below), or export it (`GET /v1/tasks?full=1`) and start each server with `--tasks-file tasks.json` or post the export to `POST /v1/tasks/import`.
### Saved to disk (`--tasks-dir`)

```bash
python -m decisio.serve.vllm_engine --tasks-dir /data/tasks --require-tasks 3 ...
```

With `--tasks-dir PATH` the server keeps every taught task in that directory, one JSON file per task, and loads all of them at start.
This covers both kinds: the calibration and head tasks (`POST /v1/tasks`) and the abstention tasks (`POST /v1/abstention/tasks`), which until now could not be loaded back except by hand-copying the listing.

- **Written through, before the response.** A registration, a certification or re-certification, an import and a removal are saved first (to a temporary file in the same directory, flushed and `fsync`ed, then renamed over the task's file, then the directory is `fsync`ed), and only then stored in memory and reported. A crash leaves the previous file or the new one, never half of one.
- **A task that takes another task's slot replaces it on disk too.** A slot is a question (its type and options), a layout and a context: registering or importing a task under another id in an occupied slot replaces the task in memory, and the replaced task's file is removed once the new one is written. If that removal fails, the server logs it and the next start still serves the new task, the more recently written.
- **A write that fails fails the request.** The response is a 500 saying the task was not saved and the change was not made; the task is not registered (a replaced task keeps its previous version, a certificate keeps the previous certificate, a removal leaves the task). A multi-task import is not atomic: tasks saved before the failure stay.
- **One server owns a directory.** The server takes an exclusive lock on `<dir>/.lock`; a second server on the same directory does not start. Replicas behind a load balancer each need their own directory (or, later, a shared store); do not mount one directory into several.
- **Two files of one slot** (a directory written by decisio 0.45.0 or earlier, which left a replaced task's file behind): the start serves the file written last (by its modification time; equal times fall back to the file name, a digest of the id, and a file whose time cannot be read counts as the oldest) and logs a warning naming both ids. The start report lists the other as `superseded` (`at_start.superseded`, `[{"id", "by"}]`); it is not served, and `DELETE /v1/tasks/{id}` removes its file.
- **A file that cannot be read stops the start**, naming it. Move the file away to start without it, or restore it; a damaged store must not turn into untaught answers silently.
- **`--require-tasks N`** refuses to start unless at least N tasks apply to this server: calibration tasks of this server's stack (model and rendering) and abstention tasks of its served name. Use it where an empty or lost store would be a mistake: a store volume that failed to mount gives a server that starts, answers, and has forgotten everything.
- **What the server says.** The start prints a `TASKS` line (the directory, how many tasks came from it and from the files, how many apply). `GET /v1/tasks`, `GET /v1/abstention/tasks` and `/health` (`systemone.task_store`) carry the same: `saved_to`, per kind `loaded`, `applied` and `other_stack` (or `other_model`), and `at_start`.
- **Another stack.** A task saved under another model or rendering loads and is kept, and is not applied (the same rule as for a task loaded from a file); an abstention task is applied only on the served name it was fitted for. A certificate made under another serving stack (engine, version, card, settings) is suspended (`serving_stack_changed`), exactly as after an import. Nothing is deleted from the directory because the stack changed, so a return to the old stack finds its tasks.
- **With `--tasks-file` or `--abstention-tasks`.** The directory is the store of record. A task of the file whose id the directory does not hold is saved into it at start (the file seeds the directory); a task whose id the directory holds stays as the directory has it, and the start says so (`file_tasks_left_as_saved`), because a restart must not undo a task taught since. To replace a task from a file, post it to `POST /v1/tasks/import` (or `POST /v1/abstention/tasks/import`) or delete it first.
- **Not saved:** the answer-mix monitors' running counts (they restart from the certificate's baseline at every start, and are per server anyway) and anything about requests. The monitor's baseline is part of the task.
- **Abstention tasks** now also have `POST /v1/abstention/tasks/import` and `DELETE /v1/abstention/tasks/{id}`; `GET /v1/abstention/tasks` is their export. They carry the served name they were fitted for.

### Replicas: a shared store (`--task-store`)

```bash
pip install 'decisio[task-store]'        # the image already has it
python -m decisio.serve.vllm_engine --task-store s3://my-bucket/decisio/prod --require-tasks 1 ...
python -m decisio.serve.vllm_engine --task-store s3://my-bucket/decisio/prod --task-store-readonly ...   # a replica that does not teach
```

Replicas behind a load balancer are separate servers; with `--task-store` they share their taught tasks through object storage (S3, and S3-compatible services with `--task-store-endpoint`; `gs://` and `az://` through the same client, `obstore`). Credentials come from the provider's usual chain or environment (`AWS_*`, instance or workload identity, `GOOGLE_APPLICATION_CREDENTIALS`), never from decisio's flags, and are not logged. It is an alternative to `--tasks-dir`, not an addition: a replica keeps its tasks in one of them.

- **What happens.** A task taught on any replica is fitted there exactly as on one server, then published as the exact fitted record (no re-fit anywhere). Every other replica checks the store's manifest every `--task-store-poll-seconds` (5 by default; an unchanged manifest costs one empty conditional GET), fetches what is newer, checks it against its digest, and applies it as an import does: nothing is scored again, so every replica serves identical numbers.
- **Each replica checks its own stack.** A task fitted under another model or rendering is kept and not applied; a certificate made under another serving stack (engine, version, card, settings) is suspended on that replica (`serving_stack_changed`). A fleet that wants certified answers everywhere runs one stack.
- **A write names the version it replaces.** Every task has a `store_version` (in its listing and in the registration response). A registration, certification, import or removal is checked against the store's version of that task, before the fit and again when it is published: by default against the version this replica serves, or the one the caller was shown (`x-decisio-replaces: N`). If the store holds another, the answer is **409** with `store_version` and `your_version`, and nothing changes: someone taught the task since. Read it again and send it again, or send `?replace=1` to replace whatever the store holds. Two replicas registering the same new task at once: one succeeds, the other gets 409. Different tasks never conflict.
- **A replaced task's entry is removed too.** A task that takes another task's slot under another id removes the replaced task's entry (a tombstone) once its own is published, and every replica applies the store's entries in the order they were written, so the task taught last serves everywhere, also when two replicas teach the slot at once under two ids. The removal does not depend on the write's `x-decisio-replaces`, which names the new task's version, and an entry written after the new one (another replica taught or re-certified the replaced task since) stays. A task of another stack (another model or rendering) is never removed this way: it stays in the store for the servers of its stack, and each server serves its own stack's task in the slot. Removing a task also removes the records it superseded, so a restart cannot serve one of them in its place. A store written by decisio 0.45.0 or earlier can hold two live entries of one slot: each replica serves the one written last and lists the other as `superseded`, as for a directory.
- **Removals propagate** as tombstones (kept 7 days, so a replica that was away learns of them; one away longer drops tasks that are no longer in the store).
- **`--task-store-readonly`** makes a replica apply the store's tasks and refuse to teach: registration, certification, import and removal answer 409 before any example is read. Use it on every replica but one to keep the fitting load on a designated replica, and route the task-writing paths (`/v1/tasks*`, `/v1/abstention/tasks*` with POST and DELETE) to it at the load balancer. Without it any replica may teach; the version check is what keeps them from overwriting each other.
- **Start and failure.** A replica refuses to start if it cannot read the store, or if the store does not enforce conditional writes (it writes, rewrites and removes a probe object under `probe/`; a replica with `--task-store-readonly` skips that, as its credentials may be read-only). Use `--require-tasks N` as for a directory. If the store goes away later the replica keeps serving what it has applied: registration and removal answer 503 and the change is not made, `/health` stays 200 and `systemone.task_store` says `ok: false` with the last error and the age of the last sync, and `/metrics` carries `decisio_task_store_ok` and `decisio_task_store_last_sync_age_seconds`.
- **Reads are eventually consistent.** After a registration the other replicas serve the new version within the poll interval plus the fetch, and the old one until then; a client that must read its own write asks the replica that took it. Replicas that start later load everything at once.
- **A fast table that learns from traffic learns across the replicas.** Every replica that writes to the store logs its rows there, one replica trains under a lease, and every replica serves the published versions after timing them itself ([below](#a-fast-table-that-learns-from-traffic)).
- **Monitors stay per replica.** The answer-mix counts of a certified task are not shared; `/metrics` is per replica, so sum `decisio_task_*` across replicas in Prometheus. There is no fleet monitoring.
- **Housekeeping.** Each fitted version of a task is an immutable object under `objects/`; the manifest points at the current ones. Superseded objects are not deleted automatically (a lifecycle rule by age would delete tasks nobody has changed): `python -m decisio.serve.task_store_shared gc s3://bucket/prefix --older-than-days 1 [--dry-run]` removes the ones no entry points to, and the learned rows and versions and the label logs of removed registrations.
- **Checked on** obstore's in-memory store (which enforces the same preconditions), and against a running RustFS and SeaweedFS (S3-compatible services) for the start-up probe, with two-replica runs of the task store and of a learning fast table on RustFS and, in CI on every pull request, on MinIO (Chainguard's build, `cgr.dev/chainguard/minio`) (`DECISIO_TEST_S3_ENDPOINT`, `tests/unit/test_task_store_shared.py`, `tests/unit/test_fast_table_replicas.py`). Not run against AWS S3, R2, GCS or Azure; the start-up probe is what tells you whether yours enforces conditional writes.

A task is valid only for the model and rendering it was fitted under (the served name, the checkpoint, padding and the rendering flags): a task fitted on another configuration is not applied, and the server says which.
The description rule (`--describe-options`, on by default) is part of the task's key instead, and only for questions it changes: a question whose options have descriptions has another key with the rule on than off, so a task fitted under the other setting is simply not matched; a question it leaves alone (index keys, bare labels, yes/no, score) keeps its tasks either way.

**Abstention tasks come after the readout task.** An abstention threshold (`POST /v1/abstention/tasks`, a threshold on a "can't tell" option) is fitted on the probabilities the question is actually served with, which include a registered task's correction.
Register the readout task first and the abstention task second; if you register the readout task again, register its abstention task again too.
With an option the server appends (`{"append": ...}`), each example is read twice, each read alone and as served: the question with the option at its type's temperature (as a request is served when the threshold applies), and the question without it (the plain behaviour the threshold must beat), in the server's rendering (a yes/no question in letters under `noul_rendering` `letters`) with its readout task.

### When an abstention threshold is kept

An abstention task keeps its threshold only when its labelled examples show it does better than the question served without it (the plain behaviour); otherwise it keeps the plain behaviour (`applied` false), and its record says why.
- At least 10 examples, with 2 or more unanswerable (`"answer": null`) and 2 or more answerable ones.
- Leave-one-out, the threshold gets at least one more example right than plain, with no more false abstentions (abstaining on an answerable example).
- And that gain is clear: among the examples where the two differ, the threshold's wins against its losses pass a one-sided exact sign test at 0.01 (`acceptance`, `loo_wins`, `loo_losses` and `sign_p` in the record's `config`).
  In practice the threshold needs at least 7 such wins with no loss, 10 with one loss, 12 with two, so a task with few unanswerable examples rarely keeps one.
  A threshold accepted on a margin of one or two examples abstained on more answerable requests of new traffic than it did on its examples, on text and on images.
- There is no error target: the threshold is the one that gets the most of your examples right, so it is as good as your examples are like your traffic, and what counts as unanswerable is whatever your null-labelled examples show.

**Measured** (`runs/2026-12-26_text-abstention`), on the tuned Gemma 4 12B on a Mac, three text questions from public intent sets, each with a quarter of its rows replaced by out-of-scope messages: CLINC150 with its declared "out of scope" option, BANKING77's 77 intents with an appended "can't tell", and a yes/no question on BANKING77 messages with an appended "can't tell".
There were 20, 100 or 200 labelled examples per task, 20 draws each, and every task was measured on 400 held-out rows.
- With the sign test, no task got significantly fewer held-out rows right or made significantly more false abstentions than the question served without it, in any draw.
  It kept a threshold only on the BANKING77 question (5 of 20 draws at 100 examples: 22.9 more rows right on average, out of 400; 1 of 20 at 200).
- Without it, thresholds kept on small margins added false abstentions: on the yes/no question at 100 and 200 examples, in one draw on CLINC150 at 20, and at 20 examples on BANKING77, where they also caught three quarters of the out-of-scope messages (72.7 more rows right, 2.5 more false abstentions out of 300 answerable rows).
  A task with few unanswerable examples now keeps the plain behaviour instead.
- Fitted as 0.69.0 fitted an appended option (the global temperature, the plain question in words), BANKING77 kept a threshold in 8 to 16 draws of 20 and added 2.0 to 3.7 false abstentions on average.

## The residual head

For a choice question of 3 or more options that the intent head does not serve, registration can fit one more correction: a linear layer on the mean, over your text's tokens, of the model's layer-36 states.
It corrects the answer the task serves without it (its calibration, or the temperature alone), so the head only moves what that answer got wrong on your examples.
An image task gets it too, on the mean over its picture's tokens, for choice questions of 3 or more options and for yes/no questions ([On image tasks](#on-image-tasks)).

- **Where it applies.**
  Gemma 4 12B only, in every form decisio serves it: bf16 and FP8 on vLLM, 6-bit and 8-bit MLX on a Mac ([Which 12B models get it](#which-12b-models-get-it)); choice questions with 3 or more options and options that have content of their own; a task whose intent head does not serve (the intent head serves 10 or more options with at least 2 examples of each and a passing cross-validation, and where it serves the task is exactly as before).
  Yes/no, score and two-option questions, tasks whose options change with every request, other bases and other model sizes are served as before and say so in `head_v2.reason`.
- **Letter-choice tasks keep the base answer.**
  When every option key is a single letter or digit and the options have no description of their own beyond it ("option A", "choice B", nothing), the options are in the question's text and the labels are slots.
  A head fitted on them learns which slot to trust, and made such tasks worse where it was measured, so these tasks get no residual head and serve exactly what they served before (`head_v2.reason` names the case).
  A single-letter or single-digit option that has a description of its own is not letter-choice.
- **Examples it needs.**
  No head at 50 labelled examples or fewer (counted in the request, before a certificate's held-out split): the task is served exactly as before.
  The head's weight is `clip((n - 50) / 150, 0, 1)`, so it counts for 1/150 at 51 examples, half at 125 and fully from 200.
  The weight multiplies the correction the cross-validation fitted (`head_v2.alpha_fitted`; `head_v2.alpha` is the weighted value that serves).
- **Kept only if it helps.**
  The same cross-validation as the intent head's (five folds, a penalty chosen among the same list or no head) decides; if it prefers the base answer, or the fitted correction's weight is 0, the head is off and the task is served exactly as before, bit for bit.
  There is no temperature on top of it: the probabilities are softmax(log p + alpha (W f(x) + b)), where p is what the task serves without the head.
- **What it reads.**
  The head reads the mean of layer 36 over the request's state tokens at registration and serving.
  The server keeps the mean and reuses it when questions use the same state tokens and prompt prefix.
  A repeat of the same prompt can take the kept mean without rebuilding the prompt or waiting for the engine.
  A new state mean needs a read that computes every token through the end of the state without the prefix cache.
  When the answer has already prepared the same standalone prompt, the new state read reuses that prompt.
  On a Mac, a question read alone (a certified task's question, or a request of one question) takes the mean in that read's own forward, bit for bit what a separate read computes, so it costs no second forward.
  So does a read of several questions under the plain layout: each question's prompt starts with the same tokens as its standalone prompt up to the state's end, so one forward gives the mean of every question about that state.
  A prefix-cache hit computes no state token, and the mean is then read on its own.
  Otherwise each state read runs in its own engine call.
  On vLLM the engine must be started with `--residual-head on`, which adds the two layer-36 keys (`decisio_tap_layers` and `decisio_tap_state_mean_layers`) to the engine setting in effect: the default one, or your own `--engine`, whose other keys are kept.
  The flag is refused on a base the head is not measured on.
  Setting the keys yourself in `--engine`'s `additional_config` works too, but a `--engine` replaces the default engine setting, so that route drops the default `compilation_config` unless you repeat it.
  On a Mac (`--backend mlx`) the Gemma 4 12B text engine reads the mean with no setting, and the flag changes nothing.
  Without it the task registers with `head_v2.applied` false and the reason says so, and a task registered on such a server and served on one with it is served as before until registered again.
  A request whose state cannot be found in its prompt is served without the head (`/health` counts them in `systemone.head_v2_skipped`).
- **What it does not do.**
  It is not applied to a request with two orders (`orders: 2`) or thinking, which serve the task as before; a text task is never applied to a request with images, and an image task's head is described below.
  The certificate from examples and the label review run on the distribution the task serves, so they include the head, and a task whose head, calibration or fit is edited is suspended as before.
  Certification from traffic labels does not read the head: it scores answers on the label-free readout (the plain readout at the server's temperature, with no task fit) and serves its certified answers with that readout, so the head is in no certified answer of that route; an answer it does not certify is served as the task serves it, with the head.
- **Measured.**
  Offline, on stored Gemma 4 12B reads of fixed-label tasks, against the same server without the head:
  English tasks gained about 2.0 accuracy points at 200 labelled examples (five tasks).
  Multilingual topic- and sentiment-classification tasks showed no loss in any language tested and small gains in most: a median of about 0.7 points at 200 labelled examples across 25 languages, with larger gains on three native-language sets (Polish, Korean, German).
  Below 50 examples the head does nothing by design.
  Two-option, yes/no, score and dynamic-option questions, other bases and untested languages were not measured and are not served by it.
- **Limits.**
  A small calibration worsening is possible on some topic- and sentiment-classification tasks, and a calibration offset of about one point was measured on one English task.
  The label review flags slightly more correct labels on some tasks with the head than without.
  Where the cross-validation keeps the head on a state that carries nothing, its weight is fitted small, but it can still be kept by chance.
  Not re-measured: the head's weight between 51 and 99 labelled examples (100, 200 and 1,000 were measured), and the label review's fold rule as shipped (its folds apply the head only where registration could fit it).
  The record is `head_v2`: `applied`, `reason`, `layer`, `weight`, `n_request`, `lambda`, `alpha_fitted`, `alpha`, `cv_logloss`, `inputs_sha256`, and, in the full export, `A` and `c` (float64).

### On image tasks

An image task ([Image tasks](#image-tasks)) fits and serves the residual head as a text task does, with these differences.

- **Where it applies.**
  Gemma 4 12B with `--images on`; choice questions of 3 or more options with options of their own (letter-choice options keep the base answer, as on text), and yes/no questions.
  A two-option choice question gets no head.
  A text yes/no task still gets none: yes/no was measured on images only.
- **What it reads.**
  The mean of layer 36's states over the state's pictures: each picture's block of tokens, from its begin-of-image token to its end-of-image token; the state's text is not part of it.
  An image task is fitted and served under the server's layout unless it is registered with `"layout": "plain"` ([A task under a layout](#a-task-under-a-layout)).
  Under the header (the 12B's layout), each question's instructions come before the pictures, so the mean is read from each question's own prompt: once per question on a new state.
  A task fitted state first puts the pictures before every question, so the mean is the same for each question about a state: it is read once per state, at registration and at serving, and kept.
- **On the order of the fits.**
  The head is fitted after the no-harm gate has decided, on what the task serves: the calibration where the gate applied it, else the model's own confidence at the image temperature.
- **What the server needs.**
  On vLLM, the same flag as for text tasks, `--residual-head on`; the state-mean read is one more engine call with the picture, once per state.
  On a Mac (`--backend mlx`), nothing: the image engine reads the mean in the state's own forward, so it costs no extra read.
  Without it the task registers with `head_v2.applied` false and the reason says so.
- **Measured.**
  Offline, with this code on stored reads of the tuned 12B on a Mac, four questions on three public image sets, 20 draws each, half of the labelled examples held out for a certificate (`runs/2026-12-25_image-residual-head/`):

  | Task | Labels | Accuracy without -> with the head | Log loss without -> with |
  |---|---:|---|---|
  | Land use (EuroSAT, 10 options) | 200 | 50.7% -> 86.1% | 1.397 -> 0.436 |
  | Land use | 100 | 47.1% -> 66.8% | 1.490 -> 0.955 |
  | Garment type (Fashion-MNIST, 10 options) | 200 | 71.3% -> 76.8% | 0.813 -> 0.673 |
  | Garment type | 100 | 70.9% -> 73.0% | 0.835 -> 0.769 |
  | Footwear or not (yes/no) | 200 | 96.2% -> 99.7% | 0.105 -> 0.008 |
  | Cat or not (Oxford-IIIT Pet, yes/no) | 200 | 100% -> 100% | 0.0141 -> 0.0001 |

  No task got worse in accuracy, log loss or calibration error, and every certified error stayed within the noise of its target; land use at 200 labels certified 27% of its answers at alpha 0.1, where it certified none without the head.
- **Limits.**
  Measured with one picture alone in the state, on Gemma 4 12B (offline on a Mac, and served on each form in [Which 12B models get it](#which-12b-models-get-it)); states that mix text and pictures, several pictures, and other bases were not measured.
  At 100 labelled examples the head serves at about a third of its weight (the ramp above), which is where it leaves the most on the table.

### Which 12B models get it

Every Gemma 4 12B that decisio serves gets the residual head on text and image tasks, in every form: bf16 and FP8 on vLLM, and 6-bit and 8-bit MLX on a Mac.
Each registration's five-fold cross-validation still decides per task whether the head is kept.
The rules above (options, examples, letter-choice) are the same on every form.

| Form | Server | Text tasks | Image tasks | What it needs |
|---|---|---|---|---|
| bf16 | vLLM | on, measured | on, measured | `--residual-head on` (and `--images on` for image tasks) |
| FP8 | vLLM | on, measured | on, measured (see below) | `--residual-head on` (and `--images on`) |
| MLX 6-bit | Mac (`--backend mlx`) | on, measured | on, measured | nothing (`--images on` for image tasks) |
| MLX 8-bit | Mac (`--backend mlx`) | on, measured | on, measured | nothing (`--images on` for image tasks) |

Which repository runs which form, by the base its `decision_config` declares.
"Measured" means that repository was served and checked as described below; "by rule" means it declares the same base and gets the head by the same rule, with each registration's cross-validation deciding.

| Repository | Form | Base | Head |
|---|---|---|---|
| `tachara-ai/Decisio-12b-tuned-v3-calibrated` | bf16 | `gemma-4-12b` | measured |
| `tachara-ai/Decisio-12b-tuned-v3-commit` | bf16 | `gemma-4-12b` | by rule |
| `tachara-ai/Decisio-12b-tuned-v3-fp8-calibrated` | FP8 | `gemma-4-12b-fp8` | measured |
| `tachara-ai/Decisio-12b-tuned-v3-fp8-commit` | FP8 | `gemma-4-12b-fp8` | by rule |
| `tachara-ai/Decisio-12b-tuned-v3-mlx-calibrated` | MLX 6-bit | `gemma-4-12b` | measured |
| `tachara-ai/Decisio-12b-tuned-v3-mlx-commit` | MLX 6-bit | `gemma-4-12b` | by rule |
| `tachara-ai/Decisio-12b-tuned-v3-mlx8-calibrated` | MLX 8-bit | `gemma-4-12b` | measured |
| `tachara-ai/Decisio-12b-tuned-v3-mlx8-commit` | MLX 8-bit | `gemma-4-12b` | by rule |
| `tachara-ai/Decisio-12b-tuned-v2-commit` | bf16 | `gemma-4-12b` | by rule |
| `tachara-ai/Decisio-12b-tuned-calibrated` | bf16 | `gemma-4-12b` | by rule |
| `tachara-ai/Decisio-12b-tuned-commit` | bf16 | `gemma-4-12b` | by rule |
| `tachara-ai/Decisio-12b-tuned-commit-think` | bf16 | `gemma-4-12b` | by rule |
| `tachara-ai/Decisio-12b-tuned-fp8-calibrated` | FP8 | `gemma-4-12b-fp8` | measured (image tasks) |
| `tachara-ai/Decisio-12b-tuned-fp8-commit` | FP8 | `gemma-4-12b-fp8` | by rule |
| `tachara-ai/Decisio-12b-tuned-mlx-calibrated` | MLX 6-bit | `gemma-4-12b` | by rule |
| `tachara-ai/Decisio-12b-tuned-mlx-commit` | MLX 6-bit | `gemma-4-12b` | by rule |
| `tachara-ai/Decisio-12b-tuned-mlx8-calibrated` | MLX 8-bit | `gemma-4-12b` | by rule |
| `tachara-ai/Decisio-12b-tuned-mlx8-commit` | MLX 8-bit | `gemma-4-12b` | by rule |
| `tachara-ai/decisio-gemma-4-12b` (`--base gemma-4-12b`) | bf16 | `gemma-4-12b` | by rule |
| `tachara-ai/decisio-gemma-4-12b-fp8` (`--base gemma-4-12b-fp8`) | FP8 | `gemma-4-12b-fp8` | measured (image tasks) |

`tachara-ai/decisio-gemma-4-12b-vision` is an add-on with no `decision_config` of its own, not a base: a server that uses it gets the head by the base it runs.

- **Starting a vLLM server with it.**
  `--residual-head on` adds the two layer-36 keys to the engine setting in effect and keeps every other key, the default `compilation_config` included; with your own `--engine`, your keys are kept too.
  For example: `uv run python -m decisio.serve.vllm_engine --model tachara-ai/Decisio-12b-tuned-v3-fp8-calibrated --residual-head on --images on`.
  On a base the head is not measured on, the flag is refused with the reason.
- **How it was measured.**
  Each form was served with this code and registered the same tasks: four image questions (`runs/2026-12-25_image-residual-head/`) and five English text tasks, each at 200 and 100 labelled examples, with a certificate at alpha 0.1, then answered held-out rows with the task and without any task (`runs/2026-12-25_head-all-12b/`).
  On every form every registration recorded its head decision and reason, every row the head serves had its state mean, and no certificate's errors were above the noise of its target.
  FP8 and the 6-bit and 8-bit MLX forms were compared with bf16 on the same tasks: their state means agree with bf16's at a median cosine of 0.9997 or more on FP8, and the head was kept on the same registrations as on bf16 in 8 of 8 image and 10 of 10 text registrations on FP8.
- **FP8, text tasks.**
  Every registered bar against bf16 on the same card passed: accuracy and log loss within the gap the two forms already have without a task.
- **FP8, image tasks.**
  The registered parity bar against bf16 failed on log loss in 3 of 8 registrations, by 0.0005 (garment type, 100 labels: 0.8444 against a bar of 0.8439), 0.0075 (land use, 200 labels: 0.4206 against 0.4131) and 0.031 (land use, 100 labels: 1.0732 against 1.0424); accuracy was within its bar in all 8.
  The head is on for FP8 image tasks by a decision taken after that result, on the no-harm bar: on all three FP8 servers measured, every registration with the head had a lower log loss than the same server without a task, by far on most.
  The FP8 figures below were measured on FP8 itself.

  | Image task, 200 labels | FP8 without a task | FP8 with the task | bf16 with the task |
  |---|---:|---:|---:|
  | Land use (10 options), v3 FP8 | 40.6% | 85.0% | 87.8% |
  | Land use, earlier FP8 | 46.3% | 85.3% | |
  | Land use, `--base gemma-4-12b-fp8` | 42.2% | 84.1% | |
  | Garment type (10 options), v3 FP8 | 69.8% | 73.5% | 76.3% |
  | Footwear or not (yes/no), v3 FP8 | 96.9% | 100% | 100% |

  "Without a task" is the question answered with no task at all; the task's gain over it includes its calibration as well as its head.
- **The Mac.**
  On a Mac the 12B text and image engines read the state mean themselves, with no setting, and the flag changes nothing there.
  The 8-bit conversion's image tasks served exactly what decisio's offline fit gives on that model's own reads (every answer within 1e-7, the same head decisions), and matched the 6-bit conversion within the registered bars.
  Text tasks on the 8-bit conversion, against bf16 on vLLM: the state means agree at a median cosine of 0.99996 or more, and the head was kept on the same registrations in 10 of 10.
  The registered parity bar failed on log loss in 1 of 10 registrations: CFPB complaint product at 200 labels, 2.2854 against a bar of 2.2840 (over by 0.0014), with accuracy within its bar.
  The head is on for 8-bit text tasks by a decision taken after that result, on the no-harm bar: every registration served a lower log loss than the same server without a task (on that task, 2.285 against 3.324).
  Text tasks on the 6-bit conversion, against bf16 on vLLM, passed every registered bar: state means at a median cosine of 0.9997 or more, the same head decisions in 10 of 10, accuracy and log loss within bars in 10 of 10.

## Label review

The registration response flags the labelled examples whose label looks wrong, so you can check them before you rely on the task.
A flag means: the model, fitted on your other examples, is at least 90% sure of another option and gives yours 2% or less.

```json
"label_review": {"reviewed": true, "examples": 200, "folds": 5,
                 "rule": {"p_label_max": 0.02, "p_suggested_min": 0.9},
                 "flags": [{"list": "examples", "index": 17, "label": "card_arrival", "suggested": "lost_or_stolen_card",
                            "p_label": 0.004, "p_suggested": 0.962}]}
```

- **How it is made:** all your labelled examples, `examples` and `certify.examples` together, are split into five parts, the same parts for the same task id.
  Each part is answered by the task fitted on the other four, exactly as the task serves: its intent head where one is fitted and kept, else its calibration where kept, else the question as it is answered without the task, and, where the task can have a residual head, the residual head fitted on the same four parts and applied on top of the last two.
- **Each flag** gives where the example is in your request (`list` and `index`), its `label`, the option the model `suggested`, and both probabilities.
- **It changes nothing:** decisio never drops or changes a label, and the task is fitted and certified on the labels as you gave them.
  To act on a flag, check the example, correct it if it is wrong, and register again.
- **It flags only clear cases.** On 200 examples with 10% of the labels wrong, about six in ten flags were wrong labels, and about one wrong label in five was flagged.
  About 1.5% of correct labels were flagged overall (3.6% on the worst English set), and no language measured was clearly above 4%.
  A flag is a reason to look, not proof; no flag does not mean every label is right.
- **Where it applies:** choice tasks of 3 or more options and yes/no tasks, with at least 20 labelled examples, on Gemma 4 12B and the tuned 12B repositories, in every format (bf16, FP8, and on a Mac), where it was checked.
  Below 20, for a choice question of two options (there more than 2% of correct labels were flagged), for a score question, and on the other bases (not yet checked there) the field says why there is no review.
  A task whose options change with every request has none.
- **What it costs:** five more fits of the task at registration, and, for certified tasks, one more read of the held-out examples; nothing per request.

## Find common errors

Call `GET /v1/tasks/{id}/report` to see which predicted labels differ most often from the labels you supplied.
Each confusion count gives the supplied `label`, the `predicted` label, and the number of matches for that pair.
Pairs with zero observations are omitted.
The `top_confusions` list shows up to five wrong pairs by count and up to five example references for each.

For each label, precision is the share of predictions of that label that were correct, and recall is the share of examples with that label that were predicted correctly.
Read `n` beside each measure as its sample size.
When n is under 20, `too_few` is true.
When n is zero, the value is null.

The `traffic` section uses retained requests that have a matching label and counts each request with its latest label.
These counts describe the labelled sample, which may differ from all traffic.
The references give the request id and question name so you can look up the text in your own system.
The report says `text not stored` because the traffic log keeps hashes of the text.
An empty traffic report has n = 0, including for a task with traffic logging turned off.
The `registration` section uses the reads made when the task was registered.
The `fit` counts use the model's top label before the task was fitted, and the `held_out` counts use the task's predictions on the examples used for its certificate.
The references give zero-based positions in your original `examples` or `certify.examples` list.
The section includes the result of [label review](#label-review) where it ran.
Registration counts apply when you supplied examples with the same set of labels.
Older tasks can get these counts by re-registering.
The report does not change answers, calibration, or certificates.

## Labels from traffic (opt-in)

A task can collect the right answers to some of the requests it served, so its accuracy can be measured and its certificate checked on real traffic.
The server picks which answers to ask about, by a probability draw that does not depend on the right answer, so the labels stand for the traffic.

**Nothing is logged per request unless the task opts in.**
A task registered without a `labels` block keeps no record of its requests, and its answers carry no request id.
To opt in, register with `"labels": true` (the defaults) or with settings:

```bash
curl -s localhost:8000/v1/tasks -H 'content-type: application/json' -d '{
  "id": "angry", "examples": [...], "certify": {},
  "labels": {"audit_pi": 0.05, "due_days": 7}
}'
```

**What opting in stores.**
The registration response's `labels.stores` lists it, and it is this:

- For every answered question of the task: a request id, the time, the answer, its confidence and the gap to the next option, the language tag the request gave and the script class of its text, two digests of the input, the certificate and serving stack it was answered under, and whether it was drawn to be labelled.
- With `features: "full"` (the default), also, for drawn questions, the served distribution, the plain readout's label log-probabilities (the scores before the task's calibration or head) and, for a task with an intent head, the hidden state at the answer position; and the served distribution of a uniform sample of the other questions, about `reservoir` (2,000) of them at `max_rows`.
  The hidden state is a model feature, not an anonymous number; it stays in this server's tasks directory.
  `features: "minimal"` keeps neither the distributions nor the hidden state.
- For a task whose options change with every request: its options and answers only as keyed digests, and one keyed digest of the request's option texts.
- Never the request's text or state.
- The labels you post, and whether the draw or you chose the item.

**The registration response.**

```json
"labels": {"enabled": true, "text_stored": false, "features": "full",
           "stored_fields": ["request_id", "question", "t", "...", "ps", "lp", "h"],
           "retention": {"max_rows": 50000, "due_days": 7, "deleted_with_task": true}, "location": "tasks_dir",
           "settings": {"features": "full", "audit_pi": 0.05, "cert_pi": 0.05, "...": "..."},
           "digest_key": "9f2c...", "digest": "hk1: then the hex HMAC-SHA256 ...",
           "stores": ["..."],
           "next_to_label": {"items": [], "pending": 0, "available": false, "reason": "no traffic yet"}}
```

`stored_fields` names the fields every logged row has under the mode in force, and `stores` says the same in words.
`location` is `tasks_dir` with `--tasks-dir`, else `memory`.

`digest_key` is shown only here: keep it if you want to label by digest.
`GET /v1/tasks/{id}` shows the settings and never the key.

**Answers.**
Each answered question of the task gets a `request_id` (`<replica>-<ULID>`), and `label_requested: true` when the draw chose it.
The first question's id is also in the `x-decisio-request-id` response header.
Give the request's language as `meta.lang` in the body or the `x-decisio-lang` header (a BCP 47 tag such as `de`); an untagged request is counted as `unknown`, and a body and header that disagree are refused (422).

**Posting labels.**
`POST /v1/tasks/{id}/labels` takes up to 1,000 labels, each with an `answer` (one of the task's options) and exactly one reference:

- `request_id` (and `question` when the request had several);
- `digest`: `hk1:` and the hex HMAC-SHA256, under `digest_key`, of the request's state as text, for a client that kept the input but not the id;
- `state`: the request's state, which the server hashes the same way and does not keep;
- `text`: the state as text, hashed the same way.

The state as text is the string itself, or for any other state `json.dumps(state, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`; it is then put in Unicode NFC, runs of whitespace become one space, and the ends are stripped.
A digest or state matching several logged answers labels the newest one not yet labelled.
Each label's `status` is `accepted`, `duplicate` (the same answer again), `revised` (a different answer; the latest wins), `not_joined` (on a shared store: kept, for an answer another replica served that this one has not read yet), `expired_ref` (the answer was served and then dropped past `max_rows`), `unknown_ref`, `invalid_answer` or `invalid`.
The response also gives the counts and, per alpha, the labels the region still needs (`need`).
A digest or state that matches nothing logged is kept as an `import`: usable for review, never for a certificate.
Labels are written to disk before the response returns.

**The queue.**
`GET /v1/tasks/{id}/labels/queue?limit=20` lists the drawn answers still to label, oldest first: `request_id`, `question`, `asked_at` and `due_by`.
The response also gives `pending` (the whole backlog), the settings' `epoch` and `as_of`, the server time of the view.
It does not show the served answer, its confidence, or why the item was drawn: a labeller who sees the answer tends to agree with it, and that would make the error estimate look better than it is.
Look the text up in your own system by request id.
`POST /v1/tasks/{id}/labels/decline` with `{"request_ids": [...]}` takes items you will not label out of the queue.

**Status and export.**
`GET /v1/tasks/{id}/labels/status` gives the counts by state (`pending`, `labelled`, `declined`, `expired`, `undrawn`) and by slice, the number of `revisions` (labels that replaced a different answer), and the label need for alpha 0.05, 0.10, 0.01 and 0.005 at delta 0.1: the labelled answers in the certificate's current region, the errors among them, the upper bound, and how many more labels it takes with no further error and with one more.
The region is the current one (confidence at or above its lowest threshold).
An answer drawn under earlier settings counts when its confidence is in the current region and the region then reached at least as low, whatever its chance of being drawn, so the bound is exact; when the region was higher then, that period drew nothing in between and its answers are left out.
Drawn answers still waiting for a label are shown as `region_pending` and not counted; the figure is for planning, and a certificate waits until they are due.
A drawn answer declined, or not labelled within `due_days`, counts as an error there: a missing label is never assumed right.
When the errors so far are already at or above alpha, that level's entry has a `reason`: it will not certify there unless the error falls.
Each level also gives `region_labels_per_day` (the region's labels over the last 7 days) and `days_if_no_error`, the time to the labels still needed at that rate.
`status` also gives the `response_rate` (drawn answers labelled, among those labelled, expired or declined), the audit slice's `accuracy` with a 90% Clopper-Pearson interval, on labelled answers and `strict` (every expired or declined answer counted wrong), the time of the last label (`last_label_at`, `since_last_label_s`), and per language tag the answers, drawn and labelled, and the labels each alpha still needs there (`languages`; untagged requests are `unknown`, never merged into a language).
These are counts only: no answer, text or chance of any one request.
`GET /v1/tasks/{id}/labels/export` returns every logged question with all its stored fields, its draw, state and label as JSON lines; `ps`, `lp` and `h` are base64 little-endian float32.

**Which labels may be used for what.**
A label's use depends on why its answer was drawn, and the export's views give each use its rows:

- `?view=eval`: the answers an evaluation slice (audit or cert) drew, whatever else drew them.
  Certificates, accuracy estimates, drift and challenger tests read these, and no fit may use them: an evaluation draw makes an answer evaluation-only.
- `?view=fit`: the labelled answers a fit may use.
  Those a fit slice (margin or typical) drew and no evaluation slice did carry `weight` `1 / (p_fit x (1 - p_eval))`, where `p_fit = 1 - (1 - pi_margin)(1 - pi_typical)` and `p_eval = 1 - (1 - audit_pi)(1 - cert_pi)` are the answer's chances of a fit and of an evaluation draw.
  Labels you gave for answers no slice drew are there too with `selection: "self"` and no weight: for a challenger or error analysis, never for calibration.
- `?view=cohort&cutoff=<seconds>`: what a certificate reads.
  The evaluation answers drawn at or before the cutoff (default now minus `due_days`), so every one is labelled, expired or declined; under the strict rule an expired or declined answer counts as an error (`strict_error`).
  A cutoff at which a drawn answer is still pending is refused: the certificate waits rather than leave it out, since how fast an answer is labelled can depend on whether it was right.

The label need in `status` is a planning figure: it counts the labels received so far and shows the pending ones apart.

**Changing the settings.**
`PUT /v1/tasks/{id}/labels/settings` with the settings to change (`{"cert_pi": 0.2}`) starts a new epoch: answers served from then on are drawn at the new chances, and every answer drawn before keeps its epoch and its chance, so estimates stay exact within an epoch.
Changing `region` sets the certificate region again from the answers held.
A change can widen or narrow what is stored (`features`), so the response carries the same disclosure as the registration (`labels`: `features`, `stored_fields`, `retention`, `location`, `stores`; never the digest key).
`status` and `GET /v1/tasks/{id}` show the settings in force and their `stored_fields`; the listing also names the registration's own as `registered_settings`.
On a shared store the new epoch reaches the other replicas at their next read.

**Erasure.**
`DELETE /v1/tasks/{id}/labels/{request_id}` erases one request's logged answers and labels, and `DELETE /v1/tasks/{id}/labels?before=<seconds since the epoch>` erases every answer served and every label received before that time (and the labels of the answers it erases).
They leave every view at once.
The answer says `erased`, with how many logged answers and labels it `matched`; an id that is not a request id is refused (422).
The bytes go at the labels thread's next turn (within 10 seconds on one server; on a shared store at the next merge, 30 seconds after the erasure or more), and `status.erasures` counts them as `purged` then; many erasures are purged in one rewrite.
What is kept of an erasure is a keyed digest of the request id it erased (HMAC-SHA256 under the task's draw salt, which is never shown), or the time it erased before, and when it was made; never the request id. An erase event written by an earlier version is read as before, and the labels thread's next turn merges the log to rewrite it as its digest, so the request id leaves the files then.
An erased answer that a slice drew also leaves a tombstone, so that certificates, the label monitor and the average-error calibration still count it. It keeps a keyed digest of its request id and question (under the task's draw salt, which is never shown), when it was served and when it was erased, its epoch, serving stack, language tag and option count, which slices drew it, whether it had a label-free score, the certificate it was answered under and whether the label monitor read it, and whether it aged out under `ttl_days`; nothing of the state, the options, the confidences or the labels. The registration response's `labels.stores` lists it.
A certificate from traffic labels (below, "Certification from traffic labels") counts an erased answer of its cohort as wrong at confidence 1, against every threshold, so erasing labels never makes a certificate better: erasing every wrong label of a cohort leaves it the certificate it had, or a stricter one, or none.
When an erasure removes an answer of the certificate in force's cohort, the labels thread makes that look's certificate again at its next turn, on the same cohort, floor and stack, under a new id that names the old one (`recompute_of`); the old one is withdrawn at once, and answers are certified under the new one from then on, whether it certifies or not.
A look made after an erasure counts the erased answers at their place in its cohort the same way.
The label monitor counts an erased answer it read as missing, never as labelled.
A certificate from examples, sent at registration or to `POST /v1/tasks/{id}/certify`, is not recomputed: an erasure leaves it as it was, and to leave erased labels out, make it again.
`ttl_days` (default none) erases, the same way, every answer and label older than that many days, at most once an hour; it is at least `due_days`.
Expiry depends on an answer's age alone, never on its label, so its answers are dropped rather than counted wrong: a certificate from traffic labels whose cohort answers age out is made again on the smaller cohort (as an erasure would, with `counts.aged`), which certifies less, or nothing once too few answers are left; the label monitor and the average-error calibration drop them too. A certificate therefore weakens as its labels age out: set `ttl_days` past the time a certificate should serve, or expect to certify again (the next look, or a new certify request). An erasure by request id or by time is counted wrong, as above.

**The draw.**
Each answered question is drawn independently into three slices, by a keyed hash of its request id, so every replica draws the same:

| Slice | Chance | Used for |
| --- | --- | --- |
| audit | `audit_pi` over all traffic | accuracy, calibration, certificates, drift checks; never a fit |
| cert | `cert_pi` where the confidence is at or above the region's lowest threshold, else 0 | the labels a certificate needs; never a fit |
| margin | between `margin_pi_min` and `margin_pi_max`, higher as the top two options get closer | refits only, never a certificate |
| typical | up to `typical_pi_max`, higher the more the input resembles earlier traffic; at cold start only | a first head or calibration only, never a certificate |

A chance is 0 or at least 0.02.

**The typical slice.**
At cold start, labels of ordinary requests teach a first head or calibration more than labels of odd ones.
The typical slice measures how much each input resembles earlier traffic, with the fast table's static student (a 512-input sample of earlier embeddings; the mean similarity to the 10 nearest, in 4 levels), and draws in proportion to the level.
It runs only on a server where the static student's files already are (`pip install 'decisio[table]'` and a fast table, or `DECISIO_STUDENTS_DIR`): a label setting never downloads a model.
It starts once 64 inputs have been seen, and ends once `typical_labels` (50) of its answers are labelled; in a budget its share then goes back to margin.
`status.typical` says whether it is on, waiting, ended or off and why.
Its labels are for fitting only.

**The budget.**
By default the chances follow a budget: `per_day` (20) labels a day, split by `shares` (audit 0.15, cert 0.45, margin 0.30, typical 0.10; the typical share goes to margin whenever the typical slice is not running).
Before the server has seen any traffic it assumes `tau_after` (200) answers a day, which at the default gives about 20 labels in the first 200 answers.
When the certificate region is set (after `tau_after` answers), the chances are set again from the measured rate (answers a day over the last 7 days).
After that a new budget starts at most once a day, and only when the rate has moved below half or above twice the rate the chances assumed.
Audit and cert chances never go below 0.02, because certificates and drift checks need audit labels, so a small budget on heavy traffic asks for more than `per_day`; a margin chance under 0.02 is off.
The registration response's `labels.budget_floor` says how much that is: `min_share`, the share of answers the floors label whatever the budget, and `above_answers_per_day`, the traffic above which that is more than `per_day` (556 answers a day at the default 20); it warns when the assumed first day already exceeds it, and `status` warns while `over_budget` is true.
Those labels matter: a drawn answer not labelled by its due date counts as an error, so a task that leaves its drawn answers unlabelled loses its certificate or never gets one.
Label them, raise `per_day`, or register the task without a certificate.
`expected_per_day` and `over_budget` only report; they change no chance.
`status.budget` gives the labels a day asked for, the measured rate, the chances in force, and `expected_per_day`, the labels a day the last 7 days' answers were drawn for at that rate; `over_budget` is true when that is more than a quarter above `per_day` (the 0.02 floor on heavy traffic). The queue gives `per_day` and the rate only.
Give the chances yourself (`audit_pi`, `cert_pi`, `margin_pi_min`, `margin_pi_max`) to turn the budget off; `PUT .../labels/settings` with `per_day` turns it on again.
A task certified at alpha 0.01 or 0.005 needs hundreds of labels in its region, so with the default shares its budget moves to audit 0.10, cert 0.80, margin 0.10 and no typical slice, which reaches those labels about 1.8 times sooner; the audit share still gives 100 labels in every 1,000. Shares you give at registration are kept.
Such a task also needs labels on at least 5% of its answers, or its drift checks catch a rising error too late.
With chances you give (`audit_pi`, `cert_pi`, `margin_pi_max`), a registration whose chances cannot reach that share is refused (422), with the `cert_pi` that would.
Registered without labels, it is registered as before and logs nothing, and the response says what it needs: `"labels": {"enabled": false, "warnings": [...]}`.
For such a task the registration response and `status` carry `detection`.
The detection claim was measured on two configurations at alpha 0.01 and 0.005: shares 10/80/10/0 with at least 5% of answers drawn for labels, and shares 15/45/30/10 with at least 10%.
For a task on one of them whose measured share of answers drawn (`label_share`) reaches that, `detection.claim` is: "In replays of concept-change drift (synthetic streams and recorded model outputs), the median number of wrong certified answers served before the label monitor suspended certification was at most 100 on every stream tested."
It holds when the drawn labels are returned: while `label_response` is under 1 - alpha it is withdrawn ("The label monitor", below).
At registration, before any share is measured, `detection.pending` says which share the claim waits for.
For any other split, or under its share, `detection.warning` is "Drift detection speed has not been validated for this split." (also in `labels.warnings` at registration), and `detection.needed` gives the `cert_pi`, or with a budget the `label_share` (and `per_day` at the measured rate), that would reach the labelling rate of 10/80/10/0 at 5%.
`detection.q` (the chance that an answer in the certified region is drawn by the audit or cert slice), `q_reference` and `region_share` are for diagnosis; they are not the claim's condition.
The certificate itself is unaffected: it needs only uniform labels in its region with their recorded chances, which any split gives.
With a budget, the registration response's `labels.warnings` says how many answers a day `per_day` covers at that share (`per_day` / 0.05), and `status` reports `label_share` (the share of the last 7 days' answers drawn for a label) with a warning while it is under 5%.
Every drawn answer keeps the chance it was drawn at, so a change of chances never invalidates what was drawn before.

The certificate region covers all traffic for the first `tau_after` (200) answers.
After that it is the top `region` (0.8) share by confidence, reaching at least down to the task's certified threshold when it has one, so that a certificate at a lenient alpha still has its labels drawn where it needs them.
`due_days` (14) is how long a drawn answer waits for its label, and `max_rows` (50,000) is the most answers kept: past it the oldest answers that were not drawn are dropped.
The answers that were not drawn are therefore the most recent ones, a sliding window, not a sample of all time; the ones that keep their served distribution are a uniform sample of that window.
The log's files are merged now and then (once there are 64, or an erasure waits), which also drops from disk what `max_rows` dropped from memory.

**Updating calibration from traffic.**
When you register a task that serves the temperature-and-bias calibration described above and collects full traffic labels, decisio can update its calibration in the background.
This applies to tasks that serve that calibration directly, without a head or a table that learns from traffic.
It tries a fit at 50 eligible traffic labels and each time that count doubles. It combines the registration's fitting examples with probability-sampled labels from the fit slices, weighted by their selection chances.
A separate set of uniformly drawn audit labels compares the new fit with the current one. The current calibration stays in use until the paired test passes.
The server stores the option probabilities and label indices of the registration's fitting examples with the task for these updates.

`GET /v1/tasks/{id}` shows the current fit in `calibration` and the time and label counts of the last completed fit in `status.calibration`.
If a new fit takes effect, the same status records when and how many traffic labels it used. With a task store, the fit is kept across restarts.
If the status says automatic refits need re-registration, register the task again to save the fitting examples' readouts.
Certification from traffic still uses the label-free scores described below.

**Certification from traffic labels.**
A task that takes labels and asks for a certificate certifies from its own traffic: the labels you post for the answers the cert slice drew make its certificate.
It is the default for such a task, and only for it: a task without a labels block keeps its certificate from examples, logs nothing, and its registration response says so (`traffic_certification.enabled: false`).
A task with a fast table keeps its certificate from examples too (the table and decisio together), labels or not: the table's answers have no label-free score, and its `traffic_certification` says so.
- **The score.** Each answer's label-free score is the top probability of the label-free readout, softmax(log p / T) at the server's temperature with no task fit; its top option is the answer it would certify. Logged answers keep it (`s0`, `s0_top`).
- **The floor.** Once `tau_after` answers are known, the cert region is set on that score: the floor `t_min` is the score above which the top `c_max` share of the traffic lies, with `c_max` = min(1, 1.5 x `certify.target_share`), or 0.45 when no target share is named. The cert slice then draws only at or above the floor, by score alone.
- **The looks.** `certify.looks` (default `[300]`) fixes in advance at how many drawn labels a certificate is made; with k looks each is made at delta / k. A look's certificate is made once, when every one of its first n drawn answers is labelled, expired or declined, and never in between, so labels are not added until something certifies.
- **The certificate.** decisio's fixed-sequence procedure at the look's delta, on the cohort's label-free scores; an answer is right when its label is the label-free readout's top option, and wrong when it is not or when no label came (the strict rule). Before it is made, each answer is scored again from its logged plain readout; answers below the current floor are audit-only and left out, and answers served under another stack are left out; both are counted (`counts`). At alpha 0.01 or 0.005, a cohort whose labels came for fewer than 1 - alpha of its answers certifies nothing (`reason: labels_missing`).
- **Serving.** The certificate from examples serves until the first look; the first look's certificate replaces it, whatever its certified share. From then on an answer whose label-free score reaches the threshold is `certified: true`, under the traffic certificate's id, and is served with the label-free readout; its `certificate_kind` is `"gold"`, as for the certificate from examples (the promise is the same; the certificate's `procedure` names the route). Other answers are served as before, the commit rule (`--noul-commit`) included: `certified: false` (`below_threshold`, or `no_label_free_score` for an answer read without a plain readout). The confidence monitor and the label monitor suspend it as they suspend any certificate, and the label monitor then watches it.
- **The record.** Each look's certificate carries `procedure: "decisio-certify/traffic-labels-fixed-sequence.v1"`, `look`, `looks`, `alpha`, `delta`, `delta_look`, `target_share`, `c_max`, `t_min`, `threshold`, `certified`, `counts` (`requested`, `received`, `missing`, `audit_only`, `other_stack`, `erased`, `aged`), the epochs it pooled, the stack, its `cohort` (the answers' keyed digests, in order) and, for a certificate made again after an erasure, `recompute_of` ("Erasure", above); it is an event of the label log, so every replica serves the same one. `status.traffic_certification` and the labels status show the looks, the next look's progress (`drawn`, `closed`) and the certificate in force (with `cohort_size` in place of its cohort).

**What it saves, and where it stops.**
In our tests on classification tasks where 30% of answers could be certified, drawing the certification labels from live traffic needed about a third as many labels as labelling at random at alpha 0.10, and under half as many at alpha 0.05. This is a measured saving, not a promise, and it applies to tasks whose most confident answers are almost always right.
That saving was measured on the Gemma 4 12B, against labelling at random under the same fixed-sequence procedure; it is not a forecast of how many labels your task needs.
On the hard multilingual tasks we tested (60-option intent sets and paraphrase detection), certified coverage stayed small: the largest share at alpha 0.05 was 4%, with up to 2,000 labels.
That largest share was one language's, at 600 labels, not a guarantee for a task across its languages.
At alpha 0.01 and 0.005, none of those multilingual tasks reached a certificate with up to 2,000 labels, so we make no saving or coverage claim at those levels.
The alpha you ask for is the alpha you get: decisio never certifies at a weaker one instead.
A certificate's figures (its share, counts and threshold) are for the task's traffic as a whole, not for each language in it.

**Average error (FDR), opt-in.**
A task that takes labels can ask, instead of a certificate, for marks on its logged answers with a promise about their average error: `"certify": {"mode": "average_error", "alpha": 0.05, "window": 250}`.
Its promise, as the registration response and the status give it (`promise`), reads at alpha 0.05: "On average over the labelled examples and over windows of answers like this one, at most 5% of the answers marked in a window are wrong. A particular window can have a higher share. Marks are given when the window closes."
It is not a certificate: the task has no certificate, and no answer is ever `certified: true` in this mode.
Its procedure is `decisio-certify/average-error-conformal-bh.v1`, and its `delta` is `null`: the promise is an average, not a bound that holds with a stated confidence.
- **Windows.** Logged answers are taken in serve order, in windows of `window` answers (default 250, at least 20). An answer without a label-free score (a fast table's) is in no window and is never marked. A window closes once its newest answer is 210 seconds old, so that every replica's answers are in; its marks are made then, once, and kept in the label log, so every replica gives the same marks.
- **Marks.** Each answer's label-free score (as above) gets a conformal p-value against the calibration answers of its bucket, and Benjamini-Hochberg at alpha over the whole window picks the marked answers. A marked answer's answer is the label-free readout's top option, which can differ from the answer the task served (that one carries the task's own correction): act on the marked answer, as the marks export gives it.
- **Calibration.** The calibration answers are the audit answers outside the window that were drawn more than `due_days` before it closes: the audit slice draws uniformly over the traffic, so they are like the window's answers, and by then every one of them is labelled, expired or declined, so none is left out for being slow to label. One that expired or was declined counts as wrong at its score: a missing label can only take marks away. Registration examples and cert-slice labels are not used, and marks start once the first audit answers are `due_days` old (a smaller `due_days` starts them sooner). Buckets are by option count (yes/no, 2, 3, 4-5, 6-9, 10-30, 30+), and by language too when a window mixes languages. A bucket with fewer than ceil(1/alpha) - 1 such audit answers (19 at alpha 0.05), or with none of them labelled, marks nothing. Window and calibration answers are scored again from their logged plain readout under the server's current stack and temperature, so both are read the same way: a calibration answer served under another serving stack (model, engine or temperature), or without a plain readout, is left out (`left_out`), and a window answer of either kind is never marked (`unmarkable`).
- **Where the marks are.** `GET /v1/tasks/{id}/labels/status` and the task's status carry `average_error`: `label` ("Average error (FDR)"), `procedure`, `promise`, `alpha`, `delta` (`null`), `window`, `waiting` (answers not yet in a closed window), `calibration` (`audit_labels`, per bucket as the next window will count them, `floor`, `below_floor`, the buckets of the waiting answers still under it or with no label, `reason`, which says so in words, `left_out`, and `audit_response`, the share of the calibration's audit answers that were labelled) and the last five `windows` (`index`, `size`, `marked`, `below_floor`, `unmarkable`, `closed_at`). `GET /v1/tasks/{id}/labels/export?view=marks` gives one JSON line per answer of the closed windows: `request_id`, `question`, `window`, `marked` and `answer`. An answer no longer held (erased, or past `max_rows` or `ttl_days`) leaves it at once, and a window's record names its answers only by a keyed digest (under the task's draw salt, which is never shown), so no request id of an erased answer is kept there.
Registered without labels, the mode is refused with a 422: it marks logged answers, and only a task that takes labels logs them.

**The marks callback (opt-in).**
With `"callback": {"url": "https://..."}` in the certify block, the server also POSTs each closed window's marks to that URL, once the window closes; it is off by default.
The registration response gives the callback's `secret` once (`average_error.callback`); the listing, the status and every later read never show it again.
It is kept in the task's record with the label secrets, so a full export of the task (`GET /v1/tasks?full=1`) holds it too.
- **The URL.** https only, on port 443 or 8443, with no user or password in it and no fragment. Its host must resolve only to public addresses: one loopback, private, link-local, unique-local, multicast, reserved or unspecified address refuses it (an address literal too, and an IPv4 address carried in an IPv6 one, NAT64, 6to4, Teredo or IPv4-mapped, by the same rule). It is checked at registration and again at every delivery, and the connection goes to the address just checked (the TLS certificate is still checked against the host name), so a name that is made to point inside between the check and the connection is refused. Redirects are not followed: a 3xx is a failed delivery.
- **The request.** `POST`, `Content-Type: application/json`, the body `{"event": "average_error.window", "task", "window", "label", "procedure", "promise", "alpha", "size", "closed_at", "marked", "unmarkable", "calibration", "marks"}`, `marks` being the window's lines of the marks export (`request_id`, `question`, `window`, `marked`, `answer`; an answer no longer held is left out). An answer erased after its window was marked is left out of the delivered marks too, and `marked` counts the window's marks as they were made: the promise is about the marks as made, not about what is left after an erasure. Headers: `X-Decisio-Signature`, `X-Decisio-Event: average_error.window`, `Idempotency-Key` (the same for every try of one window) and `User-Agent: decisio/<version>`.
- **The signature.** `X-Decisio-Signature: t=<seconds>,v1=<hex>`, the hex being HMAC-SHA256 under the secret of `<t>.` followed by the body's bytes. Check it on the raw body before parsing it, refuse a `t` more than 300 seconds old, and treat a repeated `Idempotency-Key` as a delivery you already have:

  ```python
  import hashlib, hmac, time


  def verified(secret: str, header: str, body: bytes) -> bool:
      parts = dict(p.split("=", 1) for p in header.split(","))
      t = int(parts["t"])
      mac = hmac.new(secret.encode(), f"{t}.".encode() + body, hashlib.sha256).hexdigest()
      return abs(time.time() - t) <= 300 and hmac.compare_digest(mac, parts["v1"])
  ```
- **Delivery.** A 2xx answer is a delivery; its body is not read. Each try has 30 seconds in all, from the name lookup to the answer's status line, however slowly the receiver answers. Anything else, or no status line in time, is tried again after 30 seconds, 2 minutes, 10 minutes, 1 hour and 6 hours; after the sixth try the window is given up. Both outcomes are recorded in the label log, so a window is delivered once whichever replica merges (a retry can repeat a delivery the receiver took but did not answer: the idempotency key says so). On a shared store the replica that merges the log sends the callbacks.
- **Its state.** The labels status's `average_error.callback` gives the `url`, how many windows were `delivered`, the ones `given_up`, the ones `retrying` (with `attempts`, `next_try` and `last_error`), and how many are `waiting` for their first try.
- **Changing it.** `PUT /v1/tasks/{id}/labels/callback` with `{"url": ...}` sets or changes the URL and makes a new secret; `POST /v1/tasks/{id}/labels/callback/rotate` makes a new secret for the same URL; both answer it once, and deliveries are signed with it from then on (other replicas read the change from the task store). `DELETE /v1/tasks/{id}/labels/callback` turns it off; the marks stay in the status and the export. A task not in the average-error mode answers these with a 409.

**The label monitor.**
A certified task that takes labels is watched by its labels too, beside the confidence monitor, with nothing to turn on.
It reads the audit and cert labels that came for the answers its current certificate certified (the audit labels alone when those answers were not all drawn at one chance), and runs an e-detector (a Shiryaev-Roberts sum of betting e-values, averaged over six betting fractions) on whether their error rate stays at or under the certificate's alpha.
When the statistic reaches `h` = 10 x 5,000 x q (q: the share of certified answers that get such a label), certification is suspended: answers carry `certified: false` with `certified_reason: "label_drift"`, and the task's status says `label_drift`.
It clears when the statistic falls under `h / 2`, without recertifying; a new certificate (a recertification) starts it again.
A task whose error sits exactly at its alpha is suspended now and then by design (about once per 78,000 certified answers at alpha 0.05), and clears the same way; after a long run of errors the statistic can grow past what a number holds, and then only a new certificate clears it.
Its reason comes last: an answer below the threshold, or one the confidence monitor suspends (`traffic_changed`), keeps that reason.
With `"suspend_on_alert": false` in the certify block it reports and never suspends.
It is computed from the label log, so every replica that has read the same files agrees, and it costs the answer path a flag read.
A drawn answer left unlabelled past `due_days`, or declined, does not move it; it is counted, and `label_response` is the share of drawn answers labelled among those labelled or past due, over the recent ones: the last 200, or those closed in the last 4 x `due_days`, whichever are more.
(A certificate still counts such an answer as an error.)
The measured statements below were made with the drawn labels returned: while `label_response` is under 1 - alpha, the monitor's status and `detection` say "Drift detection speed is reduced while labels are missing." and the detection statements are withdrawn for the task; nothing is suspended for it, and the monitor keeps running.
`GET /v1/tasks/{id}/labels/status` and the task's status carry `label_monitor`: `certificate`, `alpha`, `statistic`, `h`, `labels` (how many it has read), `pooling` (`pooled` or `audit`), `alerting`, `last_alert_at`, `label_share`, `missing`, `label_response`, `warning` (when labels are missing), and `claims`, the measured statements that hold for this task, with `claims_scope` ("when the drawn labels are returned"):
- "In replays without drift, on tasks whose certificate held, the monitors started fewer than one suspension per 5,000 certified answers at every level and budget tested." once at least 3% of answers are drawn for labels, when the drawn labels are returned;
- "In the same replays, the label monitor suspended certification after fewer wrong certified answers than the confidence monitor alone, on every concept-change stream tested." at alpha 0.05 and 0.10, with the default shares and at least 10% of answers drawn for labels, when the drawn labels are returned.

The numerical detection statement for alpha 0.01 and 0.005 is `detection.claim` (above).

**Where it is kept.**
With `--tasks-dir` the log is append-only files under `<tasks-dir>/labels/`, and it survives a restart.
Without it the log is in memory, is lost at restart, and the queue and status say `"durable": false`.
Deleting the task deletes its log.
On a shared store (`--task-store`) the log is on the store, under `labels/`: each replica writes its own files, once, and every replica reads the others' within about a minute (a replica writes its answers every `60` seconds and reads the store every `10`).
A label can be posted to any replica.
One for an answer another replica served, whose answers this replica has not read yet, is kept at once with the status `not_joined` and is counted once they are read; `status` gives how many are waiting as `not_joined`.
When two replicas take a label for the same answer, both are kept and the later one wins, by each replica's own clock: keep the replicas' clocks in sync (NTP), or a label taken on a replica whose clock runs behind can lose to an older one.
A label for a request id that no replica's answers ever hold (a mistyped or made-up id) waits as `not_joined` until the request's `due_days` have passed, and is then dropped and counted in `status` as `unjoined_expired`.
While the store cannot be reached, a label write is refused with a 503 (nothing is reported accepted that is not stored), the queue and status answer from what the replica holds with `"synced": false` (the export with an `x-decisio-warning` header), and answers keep being served and logged in memory, to be written when the store is back (past 50,000 waiting answers per task, newer ones are served but not written, and `status` counts them as `unsaved_rows`).
A replica started with `--task-store-readonly` reads the log and serves the queue and status, logs no answers (its answers carry no request id), and refuses label writes with a 409.
Removing the task on any replica deletes its log from the store; the store's gc (`python -m decisio.serve.task_store_shared gc`) removes what a replica that was down at the time wrote later.
A task whose options change with every request (`"options": "dynamic"`) can opt in too.
Its options and the answers you post are kept only as keyed digests, with one keyed digest of the request's option texts (`options_digest`), so no option text is stored; a label is checked against that request's own options, and the option list is not shown back when it is not one of them.

**What it costs.**
Per answered question of an opted-in task, on the serving threads (never the event loop), measured at the median on a busy laptop: about 40 microseconds for a 250-character state, 140 for 2,500 characters and 320 for 19,000.
While the typical slice runs (cold start, with the static student on the server), the student's embedding adds to that: about 125, 440 and 760 microseconds in all.
The cost is bounded whatever the length: the student reads the first 1,000 characters and the script class the first 500; the digests read the whole state.
The embedding stops when the typical slice ends (`typical_labels`) and costs nothing on a server without the student.
The files are written off the request path, and nothing is spent for tasks that do not opt in.

## What you get

Every number here is on the served model (Qwen3.6-35B-A3B-FP8 on one RTX PRO 6000 Blackwell, `EVAL_CARD.md`) and comes from the record named beside it.
In every intent measurement the test items are held out: none of them is among the registered examples.

| Measure | Without a task | With a task | Measured on | Record |
| --- | ---: | ---: | --- | --- |
| BANKING77 intent accuracy (77 options) | 0.747 | **0.840**; +9.3 points [+5.1, +14.0] | 150 test items; 10 labelled training examples per intent registered; mean of six draws; the default single-engine mode, the served prompt of 2026-10-03 (under the compact layout: 0.740 to 0.847, +10.7 [+5.8, +15.8], three draws) | `runs/2026-10-03_qiv-default/` (`heads6.json`, `intents_qiv.json.gz`) |
| CLINC150 intent accuracy (150 options) | 0.820 | **0.912**; +9.2 points [+3.5, +15.2] | 100 test items; as above (compact layout: 0.820 to 0.893, +7.3 [+2.3, +13.0]) | same |
| The same two, second-engine mode | 0.740, 0.820 | 0.849 (+10.9 [+6.0, +16.0]); 0.890 (+7.0 [+1.7, +12.7]) | the same items and three draws, the hidden state from a second engine; under the compact layout | `runs/2026-09-29_tasks-endpoint/manifest.json` |
| Decision Index BANKING77, macro-F1 | 0.729 | **0.841** | its 3,080 requests; heads registered from 10 training texts per intent; second-engine mode; the same server with and without; under the compact layout | `runs/2026-09-29_tasks-endpoint/decision_index/*/di_report.json` |
| Decision Index CLINC150+OOS, macro-F1 | 0.812 | **0.916** | its 5,500 requests; as above, plus 10 out-of-scope training texts | same |
| Per-task calibration, harm | | never hurts on six held-out tasks | 20 labelled examples, 100 draws; "never hurts": mean accuracy change at least -0.5 points, mean log-loss change at most +0.005, at most 5% of draws losing 2 points; measured change -0.14 to +0.28 points | `runs/2026-09-29_tasks-endpoint/evaluation.json` (`r10`) |
| Per-task calibration, gain | pooled ECE 0.058 | pooled ECE **0.037**; SciFact +6.6 points | six other held-out tasks, 20 labelled examples, 100 draws, 900 test items | same (`r9`) |
| Registration time | | about 230 s for 770 examples, 455 s for 1,500 (0.30 s per example) | the default single-engine mode | `runs/2026-09-30_plugin-verification/intent_heads/*.json.gz` (`register_s`) |
| | | about 160 s for 770 examples, 330 s for 1,500 (0.21 s per example) | second-engine mode | `runs/2026-09-29_tasks-endpoint/intent_heads/*.json.gz` |
| Server time per intent question | 46.5 ms | 126.8 ms | the default single-engine mode (three extra engine requests per head question) | `runs/2026-09-30_plugin-verification/manifest.json` (`latency.json.gz`) |
| | 82 ms | 82 ms on first sight; 42 ms when the identical question is asked again | second-engine mode, on that run's card: the median of each round, a question's first sight (82.35 ms with and without a task) and two repeat rounds (41.6, 41.8 ms), where the pooling engine reuses more of an identical prompt | `runs/2026-09-29_tasks-endpoint/evaluation.json` (`latency.head.server_ms_round_medians`) |

The intervals are 95% paired bootstrap intervals over test items (the gain averaged over the draws of examples).
Under the served prompt of 2026-10-03 they are computed the same way from that record's per-item rows (`heads6.json`), with the plain answer from the same server without the task.
The single-engine intervals are computed from the record's per-item rows by `benchmarks/intent_head_gain.py`, with the plain answer taken from the same forward pass as the head's, 10,000 paired resamples of the test items and numpy's `default_rng(0)`; the output is stored as `runs/2026-09-30_plugin-verification/derived/intent_head_gains.json`, and another seed moves the interval ends by a few tenths of a point.
The second-engine intervals are the ones that run recorded (a mode since removed: decisio no longer runs a second copy of the model for the head).
The Decision Index heads were fitted on the datasets' training texts and scored on the benchmark's test requests.
These numbers use labelled examples, so they compare the registered server with the unregistered one, not with systems that see no labels.

**The head's temperature, live, on the Gemma bases (decisio 0.12.0, 2026-10-15).**
On a 16-option task (which of 16 team rules covers a shell command; a synthetic set that is not published; 300 test items; one draw of the examples), a task registered with 200 or 1,000 labelled examples got a head served at a per-task temperature of 3.4 to 3.8 on Gemma 4 31B and 2.5 to 2.7 on Gemma 4 12B.
The tie-robust expected calibration error of its answers on the 300 held-out items was 0.040 to 0.061, against 0.143 to 0.168 for the same head served without the temperature, and the paired 95% interval of the difference excluded zero in all four cells (31B and 12B, 200 and 1,000 examples); accuracy changed by one point or less.
The record is `runs/2026-10-15_live-head-temperature/`.
Its caveats: one task, one draw and 300 test items, so the intervals cover the test items only and nothing here says the result holds for other tasks; "without" is an offline replica of the head decisio 0.11.1 served, close to it and not the same function (the live answers differ from the offline head at the server's own temperature by a median of 0.011 to 0.023 per item, with 2% to 7% of the top answers differing); and the same registrations certified little (the 31B nothing, the 12B at 1,000 examples and alpha 0.05 only), so a registration can honestly come back "not certified".

## When it helps, and when it does not

- **Large option lists gain most.** On the two intent sets above, 77 and 150 options, heads from 10 examples per intent added 7 to 11 points of accuracy and 10 to 11 points of macro-F1 on the Decision Index.
  A long list of fine-grained labels is exactly where a generalist's reading of the label names is weakest.
- **A clear, well-calibrated question gains nothing, and the server says so.** On ToxicChat, a yes/no question the model already answers well, calibration was switched on in 0 of 100 draws; on SciFact, where the plain probabilities were off, it was switched on in 88 and gained 6.6 points (`runs/2026-09-29_tasks-endpoint/evaluation.json`, `r9`).
  Registering such a question costs nothing but the registration time: the declined correction leaves answers unchanged.
- **A few options with few examples.** A head needs at least 2 examples of every option. With a higher floor, two or three rare options out of 77 switched the head off for the whole task.
  Measured offline, with the server's own fitting code, on the stored Gemma 4 readouts of ten decision sets (seven with 10 or more options, so 42 cells that can have a head: two model sizes, 12B and 31B, at 50, 200 and 1,000 labelled examples), the floor of 2 against a floor of 5 (`runs/2026-10-30_intent-head-floor`):
  - macro-F1 rose by 1.08 points on average; 10 cells rose, 30 did not change, 2 fell, by 0.39 point at most;
  - BANKING77 at 1,000 examples, macro-F1 73.4 to 81.2 on the 31B and 69.9 to 80.7 on the 12B (accuracy 73.8 to 81.5 and 71.0 to 81.2), and the share of answers that certify at `alpha` 0.05 went from 0 to 62.3% on the 31B (12B: 0 to 0);
  - a 27-intent customer-support set at 200 examples, macro-F1 78.2 to 89.7 on the 31B and 77.0 to 90.5 on the 12B;
  - in the other 38 cells the changes ran from -0.4 to +0.9 point, and no certificate was violated where a floor of 5 had kept its promise.
  The gain comes from a few cells, mostly two sets; a task with no rare options is unchanged. The head is still kept only if its cross-validation prefers it, and a task with an option that has no example still serves calibration.
- **Heads are only fitted for 10 or more options.** Fitted at 5 examples per option on questions with few options, heads broke the never-hurts criterion on four tasks where calibration alone held (among them CUAD clause, -0.73 points on average, and FiQA, -0.62; `evaluation.json`, `head_any`), so the server fits a head only on option lists of 10 or more.
- **Score questions get no head.** A head has not been tested on an ordinal answer (a score is served as the expected level), so a score task gets calibration alone, whatever its number of levels; its head record says why.

## What it costs

- **Registration**: every example is one scored request, about 0.30 s each in the default mode (0.21 s in the former second-engine mode), plus the fit; 120 examples take well under a minute on the served model.
- **Each later question**: with the engine in the server's process, the default, a question answered by a head reads its hidden state in its own request, with no extra request, on every base: on Gemma 4 12B about 55 ms of client time against 151 ms when the state was read through the reserved logit columns (300 BANKING77 questions on one RTX PRO 6000; a plain question took 76 ms on first sight and 55 ms repeated on the same server), and its answers to every other question are unchanged, bit for bit.
  With a separate engine process, or more than one tensor-parallel rank, the hidden state is read in extra requests through the reserved logit columns, as before: about 80 ms more server time per head question (126.8 against 46.5 ms).
  Calibration and questions without a task cost nothing extra.

## Certified answers

A calibrated probability says how sure the model is. It does not say how often the model is right when it is that sure, on your data.
A certified answer does: it is an answer the server has checked against your own labels, at a confidence level where, on examples it set aside, it was almost always right.

### What certified means

When you register a task with a `certify` block, the server does four things:

1. It **sets aside some of your labelled examples** (half by default) and fits the task's calibration and intent head on the rest. The held-out examples are never used to fit anything.
2. It reads those held-out examples through the task as the server will serve them (with the head's temperature, which is fitted first, on the fit part), and looks at how often the answer is wrong at each confidence level.
3. It picks the **lowest confidence threshold** at which it can say, with a stated confidence, that the wrong answers above it are at most `alpha` of them.
4. It stores the threshold, the numbers behind it and the split, and **from then on every answer for that task says `certified: true` or `certified: false`**: true when the answer's top probability is at or above the threshold, false otherwise, with the reason.

The promise, in full: **with probability at least 1 - `delta` over the draw of your examples (90% by default), at most `alpha` of the answers marked certified are wrong (5% by default), for traffic like your held-out examples, read through the serving stack the certificate was made on.**
Three things it is not.
It is a rate over many answers: a single certified answer can still be wrong.
It is not a statement about other traffic, another task or another server.
And it is not free: the guarantee is paid for in the share of answers that get certified, and with too few examples that share is zero.

If no threshold holds, the server says so plainly, `certificate.threshold` is `null`, and the task works exactly as before, with every answer marked `certified: false` and `certified_reason: "nothing_certified"`.

### A worked example

The run behind this example is `runs/2026-10-14_certified-answers/results/mac_mlx/`: the Gemma 4 12B (6-bit, MLX) on a Mac, on a three-queue ticket question (billing, shipping, access) with some tickets mentioning a second queue after the first (the label is the first), with 400 labelled tickets the script writes itself.
Register the task and ask for a certificate at `alpha` 0.15 and `delta` 0.1:

```json
POST /v1/tasks
{"id": "ticket-queue",
 "examples": [{"request": <a /v1/systemone request with one ticket and the three queues>, "answer": "billing"}, ... 400 of them],
 "certify": {"alpha": 0.15, "delta": 0.1}}
```

The server holds out half of the tickets, fits on the rest, reads the held-out ones as it would serve them, and answers with the certificate:

```json
{
 "certificate": {
  "id": "ticket-queue#c2e4cc6e431b",
  "alpha": 0.15,
  "delta": 0.1,
  "n": 200,
  "accuracy": 0.84,
  "threshold": 0.9863,
  "certified": true,
  "certified_share": 0.845,
  "certified_n": 169,
  "errors_at_threshold": 17,
  "split": {
   "method": "holdout",
   "holdout": 0.5,
   "fit_examples": 200,
   "certify_examples": 200,
   "disjoint": true
  },
  "summary": "Answers whose top probability is at least 0.9863 are certified: on the 200 held-out examples that is 84% of the answers, 17 of 169 wrong. With probability at least 90% over the draw of such examples, at most 15% of the certified answers are wrong, for traffic like them and on this serving stack."
 },
 "status": {
  "state": "ok",
  "text": "ok"
 }
}
```

On those 200 held-out tickets the threshold 0.986 keeps 169 of them (84%) with 17 wrong.
The promise is that, with probability at least 90%, at most 15% of the answers above the threshold are wrong.
From then on each answer for the task says whether it is certified:

```json
[
 {
  "ticket": "Urgent: the refund has not reached my bank account. Can you check toda...",
  "choice": "billing",
  "top_probability": 1.0,
  "certified": true,
  "certificate": "ticket-queue#c2e4cc6e431b"
 },
 {
  "ticket": "Hey, I need a copy of the invoice for my subscription. Also: the deliv...",
  "choice": "shipping",
  "top_probability": 0.9855,
  "certified": false,
  "certificate": "ticket-queue#c2e4cc6e431b",
  "certified_reason": "below_threshold"
 }
]
```

The script then asked 200 further tickets (none of them among the 400): 169 of the answers were certified and 19 of those were wrong (11.2%); 31 were not certified.
That is one draw of tickets, not a test of the promise: the promise is about a rate over many answers.


### How many examples it takes

The server refuses a certification, and registers nothing, below the fewest held-out examples at which the procedure could certify anything at all, which depends only on `alpha` and `delta`:

| `alpha` | `delta` 0.1 (the default) | `delta` 0.05 |
| ---: | ---: | ---: |
| 0.02 | 149 | 183 |
| 0.05 | 59 | 72 |
| 0.1 | 29 | 36 |
| 0.2 | 14 | 17 |

That is the floor, for a task whose every answer is right. The number you need is larger, and depends on how accurate the model already is on your question and on how well its confidence tells its right answers from its wrong ones.
The table below is decisio's own certification run on the recorded answers of the Gemma 4 31B on the 1,400-item suite, task by task, drawing the certification examples 1,000 times (`runs/2026-10-14_certified-answers/`; `delta` 0.1).
"Promise broken" is the share of draws in which the threshold's true error among that task's items was above `alpha`; "no bound" is the most lenient threshold whose error on the examples themselves is at most `alpha`, which is what a certificate without the statistical bound would give:

| Task (recorded 31B answers) | Items | Accuracy | Certification examples | `alpha` | Median share certified | Draws with nothing certified | Promise broken, with the bound | Promise broken, no bound |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| boolq | 150 | 0.887 | 75 | 0.05 | 0.00 | 100% | 0.0% | 47.0% |
| boolq | 150 | 0.887 | 75 | 0.1 | 0.00 | 97% | 0.1% | 41.5% |
| banking77 | 150 | 0.787 | 75 | 0.05 | 0.00 | 100% | 0.0% | 56.8% |
| banking77 | 150 | 0.787 | 75 | 0.1 | 0.00 | 100% | 0.0% | 48.8% |
| toxicchat | 150 | 0.973 | 75 | 0.05 | 0.00 | 94% | 0.0% | 0.0% |
| toxicchat | 150 | 0.973 | 75 | 0.1 | 0.99 | 26% | 0.0% | 0.0% |
| mmlu | 150 | 0.887 | 75 | 0.05 | 0.00 | 100% | 0.0% | 36.3% |
| mmlu | 150 | 0.887 | 75 | 0.1 | 0.00 | 97% | 0.0% | 35.1% |
| mmlu_pro_text_x350 | 350 | 0.700 | 75 | 0.05 | 0.00 | 100% | 0.0% | 78.8% |
| mmlu_pro_text_x350 | 350 | 0.700 | 75 | 0.1 | 0.00 | 100% | 0.0% | 59.0% |
| mmlu_pro_text_x350 | 350 | 0.700 | 175 | 0.05 | 0.00 | 100% | 0.0% | 69.0% |
| mmlu_pro_text_x350 | 350 | 0.700 | 175 | 0.1 | 0.00 | 98% | 0.8% | 49.4% |

Read it as a warning about small example sets.
With 75 examples the bounded procedure certified nothing on four of the five tasks at `alpha` 0.05 or 0.1, and on ToxicChat (answered 97% right) it certified nearly everything at 0.1 in three draws out of four, and nothing at 0.05 in 94% of the draws.
The rule without the bound would have certified more and broken its promise on 35 to 79% of the draws on every task but ToxicChat; the bounded procedure broke it at most once in a hundred draws, well inside `delta`.
With 175 examples the task answered 70% right still certified nothing at either `alpha`.
How many examples your task needs depends on how accurate the model is on it and on how well its confidence tells its right answers from its wrong ones; the stored `certified_share` tells you what yours gave, and more examples certify more.
Set `certify.min_examples` above the floor if you want the server to refuse a certification that thin.
For a task that takes labels, two more certify settings shape its certificate from traffic labels (above, "Certification from traffic labels"): `target_share`, the certified share aimed at (it sets the cert region to min(1, 1.5 x it); default region 0.45), and `looks`, the labelled-answer counts at which a certificate is made (default `[300]`).
`mode` is `"certificate"` (the default) or `"average_error"`, the opt-in marks with an average-error promise (above, "Average error (FDR), opt-in"), with `window`, the answers per window (default 250), and `callback`, the URL each closed window's marks are POSTed to (above, "The marks callback").

### Where it stops

- **Per task.** The certificate belongs to one task, its option list and its question. A threshold from one task means nothing on another.
- **Per serving stack.** The server stores a fingerprint of the stack it certified on: the decisio version, the base and checkpoint revision, the engine and its version, the card, the quantisation, the KV cache dtype, the context length served (`max_model_len`; on the 31B and the 12B it follows the card unless `--max-model-len` is given, [`running.md`](running.md#the-context-length)), the attention backend, a hash of the token rows the server builds for a fixed probe question (the tokenizer, chat template and rendering), the temperatures, the serving flags (multi-question mode, padding, `--noul-rendering`, `--noul-commit`), the number of orders certification reads (always one, whatever the server's `--orders`: "One order" below) and the task's own fit. **If any of it differs when an answer is served, every answer of the task is `certified: false` with the reason `serving_stack_changed`, and the task's status reads `suspended: serving stack changed`**, listing what differs. The calibration still applies; only the certification stops.
  Re-certify with an explicit call, `POST /v1/tasks/{id}/certify`, on new labelled examples that share no input with the fit.
  The server cannot know whether a changed stack kept the promise: a new version may leave a certificate as good as it was, and the only way to know is labels.
- **Same stack is not always the same answers.** A fingerprint cannot see the hardware's own variation. Two fresh servers on the same stack can give slightly different probabilities, which moves answers near the threshold across it; the Gemma 4 12B in particular does not repeat from one fresh server to the next (`EVAL_CARD.md` section 6.5). The stored Gemma 4 31B did not repeat in one measurement either: on a 776-item read every item moved between its two fresh starts (a median of 0.0098 in the largest option probability) and 24 changed their top answer, where in an earlier session the same pair was identical, and about 4 percent of the items near a 0.90 threshold were certified on one start and not the other, with no certified answer changing its option (`runs/2026-10-17_s18-f-restart/`, one pair on one box, cause not known). The rate promise is about the examples as read through one server. `runs/2026-10-14_certified-answers/` has a restart check: on the CPU stand-in and on a Mac, a fresh process certifies the same threshold and marks every answer the same way; the 12B on a card restarted with the same threshold, certificate id and stack digest and no certified flag changed, but it certified nothing at alpha 0.05 (no threshold), so no certified answer was exercised (`runs/2026-10-14_s11-session/K/`); the measurement of 2026-10-15 (the restart check) ran the same check on the 12B at `alpha` 0.15, where a threshold exists, and it held under its pass rule: the threshold, certificate id and stack digest were equal across the restarts and the re-imports, every import came back `ok`, and no certified answer differed (threshold 0.9912, 166 of 200 questions certified, 10.2% of the certified answers wrong; the threshold, certificate id and stack digest were equal in all five comparisons and no choice or flag differed; `runs/2026-10-15_s12-session/K2/`).
- **A repeated request can differ from its first read.**
  A request about a state the server has read before is computed on top of the blocks the prefix cache kept, and that arithmetic differs slightly from reading the same request cold.
  On the Gemma 4 12B in FP8, a second read of 300 hard choice questions in the same start (three or more options, a median prompt of 460 tokens) matched the first read bit for bit on 296; four differed, by up to 0.06 in a probability, and one top answer changed in one of two such second reads.
  A check of 500 questions on other sets, also on the 12B, found a largest difference of 0.088 and one top answer in 500.
  Only requests whose state is long enough to reach into the cache differ (about 100 to 130 tokens and more), consistent with the cache's 64-token blocks; a short request is bit-exact.
  It is a different effect from two fresh servers giving different probabilities, and it does not need a restart: it appears within one server, for a state the server has already read.
  It matters for a certificate in the same way: a certificate is made on first reads of new states, and a later request about a state already in the cache can come back slightly different from the confidence it was certified on, which moves answers near the threshold across it.
  It was measured on the 12B in FP8 on one card and one session; it was not measured on the 31B (a check on the 31B on a fresh server, with an empty cache, read bit for bit the same on 500 of 500 requests, which says nothing about cached reads).
  On the vLLM server the prefix cache is always on.
  vLLM's batch-invariant mode ([running.md](running.md#batch-invariance---batch-invariant)), `--batch-invariant on` (or a repository's `defaults.batch_invariant`; the default for the Gemma 4 12B from 0.39.0 to 0.44.0, off again since 0.45.0), removes it: on the merged tuned 12B and the plain 12B in bf16, the 12B in FP8 and an adapter applied at run time (vLLM 0.31.0, one RTX PRO 5000), requests read with the cache on gave the same bits as with the cache off (622 and 979 requests, and 214 with 69% of their tokens from the cache), where without the mode two reads of the 622 with the cache on differed on 145 by more than 0.01 and 4 top answers.
  It costs time (1.05 to 1.33 times a read on bf16, about 1.03 on FP8), and it changes every answer's last digits once.
  Without the mode (the default since 0.45.0) the difference stays.
- **Scored as it was certified.** A certificate is made on confidences scored one question at a time, and a question of a certified task is served the same way: by the function that scored the examples, alone, in request order, never batched with the other questions of its request, whatever the load (on a server with `--concurrency batched` too: below). So on one stack the confidence served for an example is the one the certificate was made on. This costs the request's certified questions the shared-prefix saving (each is a read of its own), and uncertified questions of the same request are scored as before. For a task with an intent head the confidence is the hidden-state read alone, at registration and in serving: registration used to read each example plain first and then hidden, and on vLLM that second read differs slightly from the same read made without the first (one measurement certified 153 answers where serving put 154 above the threshold, the same whether read one at a time or 16 in flight). At registration the server re-reads a tenth of the held-out examples (20 to 200) through the serving path, one request each, and the certificate records `served_check`: the largest and 99th-percentile difference in confidence, how many examples changed sides of the threshold and how many changed their top answer. On one stack it reads zero when the re-read finds the state as the registration did; a state the engine's prefix cache still holds is read warm, and on vLLM a warm read can differ slightly from a cold one, so a small nonzero value does not by itself mean that new traffic is served differently. A nonzero value is said in the certificate's summary. It is a check on the sample, not a proof for every request, and it does not cover a fresh start of the same stack (the previous point).
- **Thinking.** A question of a registered task is always answered at one read, whatever the server's or the request's `think`. The server's think setting is part of the serving-stack fingerprint (only when it is on): a certificate made one-pass is `certified: false` with the reason `think_mode_changed` on a server that thinks, and the other way round, until the task is certified again.
- **Concurrency.** On a server with `--concurrency batched` a certified task's questions, and its registration and certification reads, still take the serial path: one request at a time, never sharing an engine call with other traffic, so the promise above holds there too. The mode is part of the serving-stack fingerprint when it is `batched`: a certificate made on a serial server is `certified: false` with the reason `concurrency_changed` on a batching server, and the other way round, until the task is certified again ([running.md](running.md#concurrency)).
- **Whole inputs.** A request answered from a truncated state (`over_limit: "truncate"`, [api.md](api.md)) is never certified: every answer of a certified task in it is `certified: false` with the reason `state_truncated`, whatever its confidence, and the monitor below does not count it. Registration and certification never truncate: an example over the ceiling is refused.
- **One order.** A certification reads every example in one option order, on any server, so the certificate's serving stack records one order whatever the server's `--orders`.
  A request read in another number of orders (`"orders": 2`, or a request without `orders` on a server started with `--orders 2`) is answered as read, the two-order average included, with `certified: false` and the reason `orders_changed`, whatever its confidence.
  The monitor below does not count it, and it is a fact of that request only: the certificate is not suspended, and the task's other requests are certified as before.
  On a server started with `--orders 2`, send `"orders": 1` on the requests that should carry the promise.
  A certificate made by an earlier release on a server started with `--orders 2` recorded the server's 2, though its reads were one order; it is read as one, and the stored record is not rewritten.
- **Traffic like the examples.** The held-out examples must look like what the server will see: the same kind of text and the same mix of options. The monitor below says when the traffic moves away.
- **What is certified.** Choice and yes/no questions ([below](#yesno-questions)), on text requests and, through an image task, on requests with images ([Image tasks](#image-tasks)), in the single-order form the certificate was made on (a request read in two orders is `certified: false` with `orders_changed`, "One order" above).
  Score questions are not certified: an ordinal answer has no single wrong answer.
  A question that matches no task carries no certification fields; nor does a request with images whose question has no image task.

### Estimated labels needed

For supported 12B tasks, `GET /v1/tasks/{id}` reports `status.labels_needed`. The estimate gives the total number of labels needed to reach the target certified share (30% by default). The estimate includes its route, error level (`alpha`), and target share. It was within about 1.5 times either way in most evaluation cases.

- For certificates from examples, the estimate is available at alpha 0.10 or 0.05 with a half-and-half split of 50, 100 or 200 labelled examples. It needs at least 300 separate, representative answer scores. These can come from live requests or from up to 1,000 unlabelled text states sent as `coverage_examples` at registration. Use distinct states that do not appear in the labelled examples. When those states provide enough scores and an estimate is available, the registration response also includes `labels_needed`.
- For certificates from traffic labels, the estimate is available at alpha 0.05 for a single certification look. It uses scores from one sample of requests and labels from a separate sample in the certification region. It needs at least 50 labelled answers in that region, and its estimate counts labels in that region.

For either route, set `certify.target_share` to 0.10, 0.30 or 0.50. The estimate uses delta 0.1. If the estimate is unavailable, the status gives a reason and omits the count.
An image task has no estimate ([Image tasks](#image-tasks)).

### The monitor

A certified task is watched by three checks that need no labels.

- **The serving-stack fingerprint**, above: any change suspends the certificate. `GET /v1/tasks/{id}` shows the status and what changed.
- **The confidences.** After every answer of the task it counts (its scope, below) the server updates a CUSUM on how often the answer's top probability falls below the 5th percentile of the certification examples' (a count and a number, never the question, the state or the option names). It treats up to 1.3 times the examples' share as normal, a share of 2.5 times as worth an alarm, and its limit is the smallest at which a stream at the normal share alarms with probability at most 1 percent in 5,000 answers, simulated at certification with a fixed seed. When it crosses the limit the task's status reads `traffic_changed` with `confidence` among its signals, and it clears when the statistic has fallen to half the limit (about 300 normal answers after the traffic returns). **By default this suspends certification:** every answer of the task is `certified: false` with the reason `traffic_changed` while the alert is on, because the promise is for traffic like the examples and the monitor says it is not; the answers themselves do not change. A certify block with `"suspend_on_alert": false` only reports. A task certified before this signal existed has no confidence statistic and runs the answer mix alone until it is certified again; the certify call that makes the statistic takes the default, `suspend_on_alert` true, when the old certificate names none.
  On the replay of a CLINC150 task (the stored 31B, 10 examples per intent; 5,363 messages, out-of-scope messages rising from message 1,000 to 30%, which the task has no option for), on the card, under 0.14.0 the answer mix first alerted after message 5,200 with 1,027 wrong certified answers served before it, and under 0.16.0 the confidence signal first withheld an answer at message 1,570 after 40 wrong certified answers (the offline replay of the recorded reads, in `runs/2026-10-17_drift-monitor/`, alerted at message 1,697 after 55). On the 4,500 in-scope messages alone, and on the test split of three BANKING77 draws read through their tasks, it did not alert (`runs/2026-10-17_drift-monitor/`). The thresholds were chosen on the CLINC150 stream, so the first test on traffic it was not chosen on is the card cell that replays a second stream.
- **The answer mix.** The server counts, for each certified task, how often each option was chosen in the last 500 answers, as counts only, and compares the mix with the certification examples' every 100 answers once the window is full. When the distance is above a line fixed at certification, the task's status reads `traffic_changed` with `answer_mix` among its signals. This says the traffic is no longer like the examples (a new channel, more out-of-scope messages, a launch); **by itself it does not suspend the certificate or change any answer**. It is weak on a task with many options, where a shift spread over them barely moves the mix (the CLINC150 replay's distance sat at 0.19 to 0.28 against a line of 0.28 until message 5,200), and it alerted on normal traffic from another split at its first check on all three BANKING77 draws, whose examples' mix is the training split's and whose traffic was the test split's.
  The state is in `GET /v1/tasks` and `GET /v1/tasks/{id}` (`status`) and in `GET /metrics`, Prometheus text: `decisio_task_state{task,state}`, answers and certified answers, `decisio_task_mix_distance` and `decisio_task_mix_line`, `decisio_task_confidence_statistic`, `_limit` and `_alerts_total`. The counters are in memory and start again with the server.

**Its scope.** A task's `traffic_changed` is this replica's, about the answers this replica served:
- **Per task and per replica.** Each replica counts its own answers in memory; nothing of the monitor's state is written to `--tasks-dir`, a shared task store or an export, so replicas behind a load balancer each alert on their own traffic.
  The baseline and the limits are stored with the task, so every replica watches against the same ones.
- **What starts it again.** A restart, and any new version of the task in this replica's memory: registering it again, certifying it again, an import, or a version another replica wrote to a shared store (a fast table's suspension is one).
  The counts and the statistics start at zero, and an alert on at that moment is gone.
- **What it counts.** Every answer of the task from decisio's read or its fast table, certified or not; not a registration's re-read of its sample, not an answer scored in an engine call shared with other requests (`--concurrency batched`, counted as `shared_skipped`), not a truncated request or one whose header was limited, and not decisio's answers on requests a fast table was sure of and left to decisio to explore, or that a learning table deferred.
  A task with a fast table has two monitors, one for the combined answers and one for decisio's answers alone when the table is off; the status shows the one in use.
- **Which signals suspend.** The confidence signal, and a dynamic task's unseen-options signal, make every answer of the task `certified: false` with `traffic_changed` while they are on, unless the certify block said `"suspend_on_alert": false`.
  The answer mix only reports.
  The confidence alarm (and a table's agreement alarm) also switches a fast table off, and that is written to the task's record and shared ([A fast table](#a-fast-table-in-front-of-decisio-opt-in), "Suspension reaches the fleet through a shared store"); unlike the alert, it does not clear by itself.
- **What clears it.** The confidence and unseen-options alerts clear when their statistic falls under half its limit; the answer-mix alert clears at the next check (every 100 answers) whose distance is at or under its line.
  The state is `ok` when none is on.

**A task with no option for a message that fits none of its labels** (no "other", "none of the above" or "out of scope") gets a wrong answer for every such message, and that answer can be certified. Registration says so in the certificate (`warnings`, and its summary) when a choice task has no option whose key says it. Adding one is the remedy; the monitor only tells you after the fact.

The monitor cannot see a wrong answer, because it has no labels. The only direct check that the promise holds on live traffic is to label some of it and certify again.

### Yes/no questions

A yes/no task (`"type": "noul"`) is certified as a choice task with two options, `yes` and `no`.
Give each example's `answer` as `true` or `false` (or `"yes"` or `"no"`).
An answer reports `noul`, the probability of yes; the confidence the certificate is about is its top probability, the larger of `noul` and `1 - noul`, and the answer is `certified: true` when that is at or above `certificate.threshold`.

- **The commit rule.** With `--noul-commit` (or a tuned repository's `defaults.noul_commit`), an answer whose probability of yes is between 0.20 and 0.80 is reported at the band's edge on its own side: 0.80 for yes, 0.20 for no.
  The answer itself never changes, and the task's calibration or the temperatures apply first, as for every yes/no answer.
  **The certificate is made on the committed probabilities**, the ones the answers report, and each answer's flag is read on the probability it reports, after the rule.
  So the promise is about what the client receives: every answer reported at 0.80 is certified, or none is, and on the held-out examples they counted the same way.
  The price is resolution: the unsure answers all report 0.80, so no threshold falls inside the band, and the band is certified as a whole or not at all (equal confidences are served together).
  A certificate on the probabilities before the rule could certify some answers reported at 0.80 and not others, and the flag could no longer be read off the probability the answer shows.
  The rule is part of the serving-stack fingerprint: switching it on or off suspends the certificate (`serving_stack_changed`) until the task is certified again.
- **The monitor.** The answer mix counts yes and no.
  Under the commit rule the confidence signal reads each answer's top probability before the rule, at certification and in serving: the committed ones are never below 0.80, so the tail it watches would sit at 0.80 with nothing below it.
  The task's monitor record and its status say so (`"reads": "before_noul_commit"` in the confidence block).
  A yes/no task certified under the rule by an earlier release has no such key and reads the reported probabilities, which can stay quiet when unsure answers rise; certify it again to arm the signal.
- **The rendering.** `--noul-rendering` (`words`, `letters` or `letters-keys`) is part of the task's key and of the serving stack.
  A task registered under one rendering is not applied on a server with another: its answers carry `certified: false` with `serving_stack_changed`, and its status reads `suspended: serving stack changed` with `serving.noul_rendering` among the changes.
- **The fallback.** An answer that is not certified is still answered.
  Below the threshold, with nothing certified (`nothing_certified`) or on a changed stack, the task's calibration still applies; where the task is not applied at all (a request of the other layout, `layout_mismatch`; a task fitted under another model or rendering, `serving_stack_changed`) the answer is decisio's own read.
  Either way the commit rule, when on, applies last, and the answer carries `certified: false` and the reason.
- **Status, export and storage** are those of a choice task: `GET /v1/tasks/{id}` gives the state (`ok`, `traffic_changed` or `suspended`) and the monitor, and export, import, `--tasks-dir` and a shared store keep the certificate and the monitor's record.
- **A fast table.** A yes/no task can have one, labelled or learned from traffic: a two-class table that reports its own calibrated probability of yes ([A yes/no table](#a-yesno-table)).

## Tasks whose options change with every request

A fixed-option task is one question with one list of options. Some recurring questions are not: which brand a product title names, which entity a mention refers to, which of this request's tools to call, which catalogue product matches a search. Their options are different in every request, so there is no option list to calibrate and no intent head to fit.
What carries over from one request to the next is the question's instructions, and how the right option relates to the text and to what decisio already thinks of it.
Register such a task with `"options": "dynamic"`:

```json
{"id": "brand",
 "options": "dynamic",
 "examples": [{"request": {"state": "Apple iPhone 13 Pro 256GB graphite",
                           "questions": {"q": {"type": "choice",
                                                "instructions": "Which of these is the brand of the product in this listing?",
                                                "criteria": {"1": "Apple", "2": "Samsung", "3": "Google", "none": "none of these"}}}},
               "answer": "1"}, ...],
 "certify": {}}
```

- **Matched on the instructions.** Every later choice question with the same instructions is answered through the task, whatever its options, unless a fixed-option task registered for exactly that set of options matches it first.
- **Each example carries its own options.** Its `answer` is one of its option keys, or `null` for the request's none option (the option with the key `none`, or the key you name in `"none_option"`).
- **A certificate is part of it.** A dynamic task is always certified, with a `certify` block ([Certified answers](#certified-answers), 59 held-out examples at the defaults): the certificate is made on decisio's top probability, whatever the options in the examples were. Without it a dynamic task does nothing.
- **A re-ranker, where it helps.** The server also fits one weight vector over 13 features of an option, computed from the request itself: decisio's probability for it, whether it is decisio's top, how much of the option occurs in the text and where, its length, how often it was the answer in your examples, and whether it appeared in them at all. It is kept only when its 5-fold cross-validation beats decisio's own distribution, the way the intent head is (in the measurement below it was kept in 14 of 15 draws on the 12B and 10 of 15 on the 31B); the certificate is then made on its top probability. It needs no encoder and adds well under a millisecond. The registration response says whether it was kept (`dynamic.applied`) and why.
- **What is stored.** The 13 weights and the table the re-ranker uses of your examples' options: for each option text a hash and two counts. No request text and no option text is stored, and the registration response says so.
- **The monitor.** The traffic monitor of such a task has no answer mix, since the options differ. It watches the confidences as before. It also watches the share of requests none of whose options your examples ever contained, but only where options recur: when more than one in five of the examples' own requests has only never-seen options (a task whose options are new almost every time, such as entity linking or product matching), a rise cannot be told from normal and that signal is not armed. `status.monitor.unseen_options` says which: `armed: true` with its statistic and limit, or `armed: false` with the share and why. Where it is armed and moves, what the re-ranker learned from your options stops meaning what it meant, and certification is suspended while the alert lasts (`suspend_on_alert`, as for the confidences).

**What was measured.** Offline, with the server's own code, on five recurring questions (brand from a product title, entity linking, tool choice, product matching, intent routing; 1,200 teaching, 800 certification and 1,000 test requests each, 200 labels used for the fit, two to eight options and a none option, `alpha` 0.05, `delta` 0.1), on the Gemma 4 12B and 31B (`runs/2026-10-30_dynamic-options`):

| | 12B | 31B |
| --- | ---: | ---: |
| decisio alone: accuracy | 80.3 | 83.2 |
| decisio alone: certified share / error among them | 53.3 / 3.3 | 54.4 / 3.3 |
| with the re-ranker as shipped: accuracy | 84.1 | 85.0 |
| with the re-ranker as shipped: certified share / error among them | 55.2 / 3.9 | 54.9 / 3.2 |

All in percent, the mean over the five questions of the median over three draws of 200 labels. Where decisio is already strong (brand, tool and intent routing at 91 to 96% accuracy) most requests are certified with no teaching at all; where it is weaker (entity linking at 57 to 67%, product matching at 63 to 67%) the re-ranker adds 3 to 10 points of accuracy and nothing is certified, because 5% error is out of reach there. Using 1,000 labels instead of 200 added little accuracy.

**Limits.**
- Choice questions only; a yes/no or a score question is not a dynamic task.
- The text route, one order per request (`orders` 1); a request of two orders is answered as before and not certified (`orders_changed`).
- The features read the option text as the request shows it, so options that differ only in a description (a tool's name and its description) are read as written.
- The features are string overlaps with the request's text, so the re-ranker helps where the right option can be seen in the text, or has been the answer before; it does not help where neither is true, and the server then declines it.
- The gate is itself slightly optimistic: the features are standardised on all the labelled examples, and the cross-validation that picks the regularisation is the one the gate reads. It declines a re-ranker whose gain is below 0.005 in log loss per example, which on one question (intent routing on the 31B) gave up a small real gain.
- The gain rests on five question types and two model sizes; a task of another kind may gain more or nothing, and the cross-validation says which.


## A fast table in front of decisio (opt-in)

For a task of short texts that arrive in volume, a small classifier on the host CPU can answer most requests without asking the model.
It is off unless the registration asks for it, and it keeps itself only where it pays.
A task with no labels can learn one from its own traffic ([below](#a-fast-table-that-learns-from-traffic)).

**What it is.**
An embedding of the request's text, a multinomial logistic regression fitted on the task's own labelled examples, and a confidence threshold: a small learned classifier on the server's CPU, not a lookup of earlier answers.
A request whose table confidence reaches the threshold is answered by the table and the model is not asked.
Every other request goes to decisio as it would without the table.
The embedding is the table's student, and since 0.41.0 a task chooses it.

**Choose a kind.**
`"fast_table": true` asks for the default; an object chooses:

| `fast_table` | Student | Use it for |
| --- | --- | --- |
| `true` or `{"kind": "static"}` (the default) | `minishlab/potion-base-8M`: a static embedding, the mean of the text's token vectors (Model2Vec), computed by decisio itself | most tasks: it costs so little that a table of it was never slower than decisio alone on any task and load measured (one and 16 requests in flight, one and several questions per request, on an 8-vCPU host) |
| `{"kind": "static", "static_model": "multilingual"}` | `minishlab/potion-multilingual-128M` | traffic that is not English |
| `{"kind": "encoder"}` | `BAAI/bge-base-en-v1.5` through ONNX Runtime (the only student before 0.41.0) | many-class English tasks where its larger share pays for its time on your host (see the note below the table) |
| `{"kind": "auto"}` | fits the static student (and `static_model`) and the encoder, and keeps the one that saves more on this host | when you do not know |
| `{"kind": "hashed"}` | reserved; refused | not available in this version |

A table that uses the encoder student can make requests slower than the model alone when many requests run at once or a request carries several questions, on a host with few CPU cores; we observed this with 16 requests in flight on an 8-vCPU host.
The saving that registration estimates is measured one request at a time, so it may not hold under your traffic.

The static models are MIT licensed, as is bge-base.
Each student's files are pinned to a revision and checked against pinned sha256 hashes when they are fetched.

**What a student costs.**
The table path (the student and the classifier) for one request, p50 milliseconds, on an Apple M5 Pro:

| Student | A short text (median 22 tokens) | A long text (median 1,416 tokens) |
| --- | ---: | ---: |
| static, `base` | 0.05 | 1.0 |
| static, `multilingual` | 0.05 | 1.9 |
| encoder | 6.3 | 85 |

On an x86 server CPU the static students cost about the same (0.04 to 0.06 ms a short text, 1 to 4 ms at 1,400 tokens), while bge-base at one thread costs about 25 ms a short text and up to about 450 ms a long one.
A table runs on every request to find out whether it is sure, so its time is paid by every request; with a static student that time is close to nothing, so a request the table hands on costs about what it would without a table.

**Where it helps, and where it does not.**
It helps on texts with about a thousand labelled examples where decisio is reliable: an assistant's commands, spam, a fixed set of intents.
The static students read the whole text; the encoder reads at most 512 tokens (for a longer text, its first 256 and last 254 tokens).
It does not help where decisio is weak enough that nothing is certified, and it does not help on a task whose options differ from request to request.
On long or hard tasks a table usually certifies nothing; the registration then keeps no table, and the task is served exactly as without one.
The registration times every student it fits on your own examples and drops the table when it does not pay (below), so asking for it on the wrong task costs the registration, not the traffic.

**How to ask for it.**

```bash
pip install 'decisio[table]'     # scikit-learn (the fit) and onnxruntime (the encoder); the image does not carry them
```

```json
{"id": "assistant-commands", "examples": [...], "certify": {"alpha": 0.05, "delta": 0.1}, "fast_table": {"kind": "auto"}}
```

- A `certify` block is required: the table is part of the certificate.
- Choice and yes/no questions ([A yes/no table](#a-yesno-table)), with at least 100 fit examples.
- `min_saving` sets the share of the time per request the table must save ([The saving bar](#the-saving-bar-min_saving)); the default is 0.10.
- Without the extra the registration is refused with 422 and says what to install.
- `static_model` goes with the `static` and `auto` kinds only; with `encoder` it is refused.
- Each student's files are fetched from the Hugging Face Hub at the pinned revision on first use. The fast-table image (`ghcr.io/aminry/decisio:<version>-table`, [running.md](running.md#the-fast-table-image)) has both static students built in, so it needs no Hub access for them. Any other server with no route to the Hub needs them fetched first, or the registration is refused naming the command:

```bash
hf download minishlab/potion-base-8M model.safetensors tokenizer.json --revision bf8b056651a2c21b8d2565580b8569da283cab23            # static, base (31 MB)
hf download minishlab/potion-multilingual-128M model.safetensors tokenizer.json --revision 73908c3438cf03b6a01bcb9611d62b23d0726f08  # static, multilingual (531 MB)
hf download BAAI/bge-base-en-v1.5 onnx/model.onnx tokenizer.json --revision a5beb1e3e68b9ab74eb54cfd186867f64f240e1a                # encoder (436 MB)
```

**What the registration does.**

1. It fits each student it is asked for (both under `auto`) on the fit examples, and embeds the held-out examples one at a time.
2. It reads the held-out examples through decisio, one at a time, as the certificate does.
3. It makes the cascade's thresholds (below) for each student.
4. It times the paths on the held-out examples, on this host, one request at a time, with decisio's reads of texts it has not seen: the expected mean time per request is the table's time on every request plus decisio's time on the share the table defers.
5. It keeps a table only if the expected time falls by at least the task's `min_saving` (10% by default) and a table threshold holds. Under `auto` it keeps the student with the larger saving, but the static one unless the other saves more than 10 points more: the timing is one request at a time, and the encoder's time grows with requests in flight and questions per request while the static student's barely does. When neither qualifies there is no table.

The response says what it did.
`fast_table_report` has `kept`, the `reason` when it is false (for example "it would save 7% of the time per request, under the 10% required"), `required` (the task's `min_saving`), the `guard` (the table's and decisio's mean milliseconds, the table's share, the saving) and the cascade's thresholds.
`fast_table_report.kinds` lists every student tried, with its table share, its error at the threshold and the upper bound, its expected saving and its mean table time, which one was kept and why; a student that could not be loaded is listed under `unavailable`.
A table that is not kept leaves a task that is served, and certified, exactly as it would be without one.

**The table records its feature function.**
`fast_table.features` in the task's record names the student exactly: its kind, model, revision, the files' sha256 and the long-state rule (`whole` for a static student, `head256+tail254` for the encoder, `trunc512` for an encoder table registered before 0.41.0, read as its first 510 tokens).
A table is served only with that function.
A server that cannot compute it (another model, revision or rule) serves the task through decisio and says why in `status.fast_table` (`unavailable`, "register the task again"); the rest of the task (its calibration, its certificate for decisio alone) still applies.
A table registered before 0.41.0 has no `features` and is served, exported, imported, certified again and timed exactly as before.
A replica on a version before 0.41.0 checks only the record's `encoder` and `revision`: a new encoder table names its encoder with its rule (`BAAI/bge-base-en-v1.5#head256+tail254`), so such a replica finds an encoder it does not have and serves the task through decisio rather than read the table's features another way.

**The certificate is the cascade's.**
The table's threshold is the lowest at which at most `alpha` of its answers are wrong, with probability at least 1 - `delta`/2, on the held-out examples.
Decisio's threshold is made the same way on the requests the table defers.
An answer of either stage that reaches its threshold is certified, and the promise is the cascade's: at most `alpha` of the certified answers are wrong, for traffic like the examples and on this serving stack.
The table's stage keeps that promise by the procedure's proof, with probability at least 1 - `delta`/2.
That holds because the table's score is fixed before the held-out labels are read: a choice table's probabilities come from the fit examples alone, and a yes/no table's temperature ([below](#a-yesno-table)) is fitted on the fit examples by cross-fitting, never on the held-out ones.
Decisio's stage is certified on the requests the table's chosen threshold defers, from the same held-out examples, so which requests those are depends on the same labels that set the table's threshold.
Its promise is therefore supported by simulation and not proved: on simulated populations, including one where the table fails exactly where decisio finds requests easy, it broke its allowance in at most 1.3% of draws against the 5% allowed.
A stricter mode that certifies the two stages on disjoint examples is possible later.
The certificate lists both stages (`table_threshold`, `threshold` for decisio's, and per stage the answers, the errors and an upper bound), and `decisio_only` holds the certificate decisio alone would have had, which is what serves when the table is off.
Each answer says which stage answered it, `answered_by: "table"` or `"decisio"`.
The cascade as a whole broke its promise in about 2 to 3 of every 100 simulated draws of the held-out examples, against the 10 allowed (`tests/unit/test_fast_table.py`), because each stage is held to `delta`/2.
That costs examples: the held-out set needs to be larger than for decisio alone (about 600 or more, at the defaults).

**What was measured with the encoder.**
These figures are for the `encoder` kind (bge-base), measured before the static student existed.
With the torch encoder of 0.37.0 the table path was 21 to 30 ms for a short text and 134 to 183 ms for a text of 600 to 1,150 tokens (the table below), which is more than decisio's own read.
ONNX Runtime (0.38.0) gives the same embeddings to about 1.5e-6, and is 2.5 times faster on one short text (4.6 ms against 11.6 ms for the whole table path, median, on an Apple M5 Pro at 4 threads); the encoder is about 99% of that path.
A table made on 0.37.0 serves the same answers and confidences (to about 2e-6).
A table registered on 0.38.0 is fitted on embeddings that differ by about 1e-6; on the eight sets measured its threshold moved by at most 0.0015 and its certified share by at most 0.3 points, with accuracy unchanged.
That ratio was not measured on the x86 server CPUs, and the registration times the encoder it will serve on the host it runs on.
Offline, with the server's own code, on public sets at 1,000 labels (the 31B and the 12B; the table on a server CPU with four threads; decisio on one card; medians of two draws of the labelled examples):

**Across the ten sets tried, the table passed the 25% guard on 4: CLINC150, MASSIVE, Snips and SMS spam.**
These figures were read at the fixed 25% guard of the time.
**Without the three assistant-command sets (CLINC150, MASSIVE, Snips) it passed on 1 of 7: SMS spam.**
Six sets were dropped: CFPB and arXiv (long texts, where the table doubles the time per request), Civil comments (the table answers 70% but its time does not pay), SciCite (nothing certified), and the two sets whose options change per request (brand, entity linking; nothing certified).
MASSIVE passes only because decisio's own read there goes through the intent head's hidden-state read and is slow; timed as a plain read it saves 21% on the 31B, under the 25%.

| Set | Table answers | Of those, wrong | Time per request, decisio alone / with the table (31B) | Kept |
| --- | ---: | ---: | ---: | --- |
| CLINC150 (150 intents) | 92.3% | 3.1% | 384 / 71 ms (82%) | yes |
| MASSIVE (55 intents) | 45.2% | 2.2% | 310 / 190 ms (39%) | yes |
| CFPB complaints (long) | 0.0% | - | 154 / 315 ms (-104%) | no |
| arXiv abstracts (long) | 0.0% | - | 184 / 370 ms (-101%) | no |
| Civil comments (noisy labels) | 69.8% | 3.7% | 65 / 74 ms (-13%) | no |
| SMS spam | 99.8% | 1.4% | 62 / 32 ms (49%) | yes |
| Snips (7 intents) | 100.0% | 2.1% | 62 / 24 ms (62%) | yes |
| SciCite (citation intent) | 0.0% | - | 65 / 113 ms (-74%) | no |
| Brand from a product title (options change per request) | 0.0% | - | 63 / 95 ms (-53%) | no |
| Entity linking (options change per request) | 0.0% | - | 73 / 162 ms (-120%) | no |

The saving is largest where decisio's own read is expensive (CLINC150 and MASSIVE use the intent head, whose hidden-state read costs 190 to 380 ms) and where the table answers nearly everything.
On short texts with a plain read it needs the table to answer roughly 60 to 75% of requests to clear 25%.
These are offline figures on one card and one CPU; your hosts decide your own, which is why the registration measures them.

**What a request costs with the encoder.**
The table is a small learned classifier: an embedding of the text followed by a logistic regression, both run on the server's CPU, in front of the model.
It is not a lookup of earlier answers, and it uses no GPU.
It has to run on every request to find out whether it is sure, so its time is paid by every request, and the model's time is paid on top of it by the requests it hands on.
A request the table answers costs the table's own time; a request handed to the model costs the table's time plus the model's.
Per request, on a server CPU with four threads (an AMD EPYC 9755; 200 timed texts per set; milliseconds; the model's time is its mean per request on the same texts, 31B, one card):

| Set | Table's own time: median | mean | p95 | Model's time alone (mean) | A request handed to the model: table plus model |
| --- | ---: | ---: | ---: | ---: | ---: |
| CLINC150 (150 intents) | 20.7 | 21.1 | 26.0 | 384 | 405 |
| MASSIVE (55 intents) | 20.6 | 20.5 | 26.6 | 310 | 330 |
| CFPB complaints (long) | 134.1 | 160.3 | 356.7 | 154 | 314 |
| arXiv abstracts (long) | 182.5 | 185.5 | 291.7 | 184 | 370 |
| Civil comments (noisy labels) | 48.6 | 59.3 | 131.9 | 65 | 124 |
| SMS spam | 29.7 | 31.6 | 48.7 | 62 | 94 |
| Snips (7 intents) | 23.0 | 23.6 | 29.6 | 62 | 86 |
| SciCite (citation intent) | 44.4 | 47.8 | 72.5 | 65 | 113 |
| Brand from a product title (options change per request) | 31.5 | 32.9 | 50.2 | 63 | 96 |
| Entity linking (options change per request) | 91.2 | 88.2 | 103.6 | 73 | 161 |

On CLINC150 a request the table answers takes **21.1 ms** (median 20.7 ms), and a request handed to the model takes about **405 ms**: 21.1 for the table and 384 for the model's read (the intent head's hidden-state read).
The 71 ms in the table above is the mean over the 200 timed requests, of which 26 (13%) were handed to the model: 21.1 + 0.13 x 384 = 71.
Those 200 requests happened to hand on more than the whole test set did: on the 1,000 test items the table answered 92.3% (the median of two draws of the labelled examples; 90.4% in the draw that was timed), so at the whole set's share the same arithmetic gives about 51 to 58 ms.
The mean time per request is the number that decides whether the table pays; the registration computes it on your own held-out examples, request by request.

**Each replica decides for itself whether to use it.**
The timing is true for the stack it was made on: the host CPU, the engine and its card, and the student: for `static` its model and revision, for `encoder` the encoder with its revision, the ONNX file's hash, ONNX Runtime's version, its threads and its sessions (`fast_table.timing.stack` in the record).
`status.fast_table` on `GET /v1/tasks/{id}` says what this replica is doing:

| `state` | What it does |
| --- | --- |
| `active` | The table answers the requests it is sure of, except one block of questions in ten, which decisio answers alone to measure what the table saves (below). |
| `timing` | The table is not used and decisio answers everything, under the `decisio_only` certificate. The replica is on another stack than the one the table was timed on, or the table stopped saving the task's `min_saving` under this replica's load. The table's features are not computed, except in trials: a block of questions without the table, one with it, one without; the first comes soon on a new stack and 200 questions after the table went off for speed, and the interval doubles after each failed trial, up to 3,200. After three trials in a row each save `min_saving`, the table answers again (`retimed`). |
| `suspended` | The monitor's alarm fired here or on another replica that shares the task store (below). Decisio answers everything, under the `decisio_only` certificate. |
| `unavailable` | This server cannot compute the table's features exactly: another model, revision, file or long-state rule than the record's `fast_table.features` (register the task again), or the `table` extra is not installed; or a yes/no table's threshold was made under another `--noul-commit` setting than this server's (certify the task again). |

**Load.**
The table's time at registration cannot see contention on the host.
So while the table answers, the replica measures it on its own traffic: one block of 20 questions in every 10 blocks is answered by decisio alone, and each such block is compared with the blocks either side on the whole time of each question, the table's CPU work and what it costs the other requests on the host included.
After five such blocks, if the saving's 90% upper bound is under the task's `min_saving`, the replica falls back to decisio (`timing`); `status.fast_table.switchback` gives the number of blocks compared, the mean saving and its bound.
The table's own time is watched too: the median of its last 50 table-path times (judged from 20), with decisio's registered time on the share the table defers, must stay `min_saving` under decisio's, or the replica falls back at once.
A static student costs a fraction of a millisecond, so it is not what limits a replica's rate.
The encoder runs as two sessions of four threads each: at 16 requests in flight it sustained about 90 table requests a second on an Apple M5 Pro, against 68 when it ran one encode at a time (0.39.2 and earlier); above its rate, requests queue behind it, its median rises and the replica falls back.
Size the CPU for the encoder, or choose a static student.

**The monitor.**
The monitor of a table task watches the stream of answers the task serves, table and decisio together, with the same checks as any certified task (the answer mix and the confidences, [above](#the-monitor)).
Every 50th table answer is also read by decisio, to compare: decisio's answer is not served, and that request takes one more model read.
A CUSUM on how often decisio would have answered otherwise, against the held-out examples' rate, is the agreement alarm (`status.fast_table.agreement`; it is armed only when at least 20 held-out examples were answered by the table and their disagreement is under 20%).
When the confidence alarm or the agreement alarm fires and the task suspends on alerts (`suspend_on_alert`, the default), the table is suspended.

**Suspension reaches the fleet through a shared store.**
With `--task-store` the replica that sees the alarm writes the task again with the suspension in it (a new version of the task, `fast_table.suspended`, with the reason and who wrote it), and every other replica stops using the table when it next follows the store, within `--task-store-poll-seconds`.
A replica applying the new version starts that task's monitor afresh.
With `--tasks-dir`, with no store, on a `--task-store-readonly` replica, or when the write is refused, the suspension holds on the replica that saw the alarm and `suspended.shared` in the record is false.
Re-certify the task (`POST /v1/tasks/{id}/certify` with new labelled examples) to lift the suspension: the table is kept as fitted, its thresholds and its timing are made again, and the table is dropped if it no longer pays.

**What is stored.**
The student's feature function (`features`), the classifier (a matrix of options by the student's dimension, 256 floats for the static students and 768 for the encoder, with their intercepts), the cascade's thresholds and the timing record.
No request text, no embedding of a request and no example is stored.

**Limits.**
- Choice and yes/no questions on the text route, one order; a score question, an image request, an adapter and a task of options that change per request have no table.
- The table reads the state as text (a string as it is, an object as its JSON); two requests the table cannot tell apart get the same answer.
- The static students read the whole text; the encoder reads at most 512 tokens of it (the first 256 and the last 254 of a longer text).
- Each student's revision is fixed in the release; a task fitted under another revision or rule is `unavailable` until it is registered again.
- The table cannot answer with an option none of its examples carried; those requests go to decisio.
- The saving is a mean over requests: a request the table defers takes the table's time and then decisio's.

**Measure it on your own host.**
`python -m decisio.bench.table_latency --url http://127.0.0.1:8000 --examples train.jsonl --probe probe.jsonl --out table_latency.json` times a certified task with and without its table, end to end, through your running server.
It registers the task twice, one arm after the other: with `"fast_table": true` (arm `table`), then without it (arm `model`), each timed on its own held-out requests and deleted.
`--kinds static,encoder,auto` times a table arm for each student kind instead (`static:multilingual` names the static model), each registered on the same examples, and the cells name their kind; the probe file then needs requests for every arm.
The cells are each arm at two state lengths (`short`, the requests as they are; `long`, padded to `--long-chars`) and two concurrencies (`--concurrency 1,16`).
Each line of its output is a cell: the wall time's p50 and p95, the server's time (`x-decisio-server-ms`), the `task` stage (the certified question's read: the table's, or decisio's when the table deferred), the share the table answered and the errors.
Compare the `table` arm's wall time with the `model` arm's in the same cell: that difference is what the table saves your callers, under your load.

### The saving bar: `min_saving`

`"fast_table": {"min_saving": 0.2}` sets the share of the expected time per request a table must save, from 0.01 to 0.90 inclusive; a value outside that range, or not a number, is refused with 422.
The default is 0.10.
The same value decides at registration whether the table is kept, and at run time whether a replica keeps using it under load (**Load.**, above); every message that names the required saving names the task's own.
It is stored in the task's record (`fast_table.min_saving`, and for a task that learns from traffic in `learn.request.min_saving`), so export, import, `--tasks-dir` and a shared store keep it, and `GET /v1/tasks/{id}` shows it under `status.fast_table.min_saving`.
A table registered before the setting existed has no `min_saving` in its record and was kept under a fixed 25%: it is held to 25% at run time, and a re-certification keeps that bar (and then records it).
Register the task again to take the new default.
The saving counts the table's own time on every request, as before: a static student's fraction of a millisecond, an encoder's tens of milliseconds.
On a measured suite of ten sets the bar changed no kept table at 25, 15, 10 or 5%, because a table of the static student there either certified nothing or certified 30% of the requests and more.
The lower default matters for a task whose table certifies about 10 to 25% of its requests.

### A yes/no table

A yes/no task (`"type": "noul"`) gets a two-class table, under the same rules as a choice table: the certificate, the bar, the timing, the monitor and its alarms, replicas and suspension, and learning from traffic.
What differs is the probability it reports.
- **Its own P(yes), calibrated.** The table's answer carries `noul`, its own probability of yes, never decisio's, and `answered_by: "table"`.
  A logistic regression's probability is often too sure or not sure enough, so the registration calibrates it: one temperature `T` divides the table's logit for yes, `P(yes) = sigmoid(logit / T)`.
  `T` is fitted on the fit examples by cross-fitting: they are split into 5 deterministic folds (fewer when one answer has fewer than 5 examples), a classifier of the table's strength is fitted on four folds and gives its logit on the fifth, and `T` is the one that minimises the log loss of all those out-of-fold logits against their gold answers (with Platt's targets, `(N+ + 1) / (N+ + 2)` for a yes and `1 / (N- + 2)` for a no, which keep `T` finite when the logits separate the answers perfectly).
  The table that serves is still the one fitted on all the fit examples.
  The certification examples are never used, and neither is any traffic, so the table's score is fixed before a single certification label is read, and the table stage's guarantee holds as proved (above): changing only the certification examples' labels changes neither `T` nor any score of the table.
  A re-certification therefore keeps `T`, and serving never moves it.
  `fast_table.calibration` in the record (and `fast_table_report.calibration`) holds `T`, the method (`"cross_fit"`), the folds, the examples it was fitted on and the out-of-fold log loss before and after.
- **Its answer.** Yes when its calibrated P(yes) is above 0.5, no otherwise: exactly 0.5 is no, decisio's own tie-break.
  The temperature has one parameter and no bias, so it changes neither the table's answer nor the order of its confidences: the certificate certifies the same answers it would have certified on the table's uncalibrated probabilities, and only the number reported changes.
- **Its confidence and its certificate.** The confidence the table's threshold is made on is the one decisio's certified yes/no answers are read on: the top probability, the larger of `noul` and `1 - noul`.
- **The commit rule.** On a server with `--noul-commit`, a table answer is moved as decisio's answers are: a P(yes) between 0.20 and 0.80 is reported at the band's edge on its own side, and the answer never changes.
  The table's threshold, like decisio's, is made on the committed confidences, and the table answers a request when its committed confidence reaches it, so the band is answered by the table as a whole or not at all.
  The record says which way it was made (`fast_table.commit_band`: `[0.2, 0.8]`, or `null` without the rule).
  A server whose rule differs does not use the table: under the rule a P(yes) of 0.55 would score 0.80 against a threshold made without it, and the other way round.
  It serves the task through decisio, `status.fast_table` reads `unavailable` with the reason, and `POST /v1/tasks/{id}/certify` makes the table's threshold again under this server's rule.
  A learned version is bound the same way, through the serving stack it was certified on, which includes the rule.
- **The monitor** reads each answer's confidence before the rule (`"reads": "before_noul_commit"`, [Yes/no questions](#yesno-questions)): a table answer contributes its calibrated P(yes) before the rule, and decisio's answers (deferred, explored, with the table off, or logged while the task learns) their own before the rule.
  The baselines of the cascade's monitor and of the decisio-only monitor are made the same way, at registration and at every re-certification.
- **A table learned from traffic** calibrates each refit's P(yes) the same way, by cross-fitting on that version's fit rows, never on the held-out rows its certificate is made on: against decisio's answers, so its P(yes) is the chance that decisio says yes (and, for a labelled task that learns, the labelled examples' gold answers among them).
  Its threshold and its sureness read its confidence after the commit rule when the rule is on.
  Its low-confidence guard reads the table's confidence before the rule: an output counts as low when it is inside the band or under the threshold, against that share on the certificate's rows.
  The committed confidences are never under 0.80, so with a threshold at the band's edge a guard on them could never fire, and traffic that moved to P(yes) 0.4 to 0.6 would stay answered and certified.

### A fast table that learns from traffic

A task with no labelled examples can still get a fast table: decisio's own answers to the task's requests are the table's training data.

**How to ask for it.**
Register the task's question with `"learn": true` in its `fast_table`:

```bash
curl -s localhost:8000/v1/tasks -H 'content-type: application/json' -d '{
  "id": "queue",
  "question": {"type": "choice", "instructions": "Which team should handle this message?",
               "criteria": {"billing": "...", "tech": "...", "sales": "..."}},
  "fast_table": {"learn": true, "kind": "static"}
}'
```

The question can be a yes/no one too (`{"type": "noul", "instructions": "..."}`); its table reports its own P(yes), calibrated against decisio's answers ([A yes/no table](#a-yesno-table)).
`kind` is `static` (the default), `encoder` or `auto`, as for a labelled table, and `static_model` names the static model.
`explore` (default 0.02) and `max_rows` (default 200,000) are the two learning settings, and `min_saving` is the bar, as for a labelled table; `retain_text` is refused, because no request text is kept.
`"certify": {"alpha": 0.05, "delta": 0.1}` beside `fast_table` sets the certificate's bounds (these are the defaults).
Until a table certifies, decisio answers every request of the task, exactly as with no table.

**What is logged.**
Each request decisio reads for the task is logged as one row: the students' features (float16), decisio's distribution (float16) and its confidence, the row's kind, the serving-stack fingerprint and the time.
No request text is kept.
The kinds are `no_table` (no table was live, it was suspended, or the question fell in one of the blocks a live labelled table leaves to decisio to measure its saving, "Load" above), `deferred` (the live table was not sure), `explored` (see below) and `spot_check` (a table answer decisio also read).
With `--tasks-dir` the rows are append-only segment files under `<tasks-dir>/learn/`, and they survive a restart.
Without it they are kept in memory, are lost at restart, and `status.fast_table.rows.stored` says so.
The oldest rows are dropped past `max_rows`.

**Refits.**
One background thread at low priority refits a task every 2,000 new rows or every hour, once it has 100 rows, and never two tasks at once.
Rows are split once, by a keyed digest of their text: 30% of the digests are held out of every fit, for certificates.
A refit fits the classifier on the other rows logged on this serving stack.
A request the live table would have answered is logged only when it was explored or spot-checked, so each such row is weighted by one over its chance of being logged, and the fit stands for the traffic.

**The certificate is an agreement certificate.**
It is made only on held-out rows drawn independently of the table's confidence: the `no_table` rows and the `explored` rows.
Deferred rows are the hard requests the table chose to pass on, and spot checks are drawn only from the requests it answered, so neither stands for the traffic, and neither enters a certificate.
The table's threshold is the lowest at which its answers differ from decisio's on at most `alpha` (default 0.05) of the held-out rows it answers, with probability 1 - `delta` (default 0.1).
That bounds how often the table disagrees with decisio, not how often it is wrong: a learned table is as right as decisio is, at best.
Answers from a learned table carry `"certificate_kind": "agreement"`; a table certified on labelled examples carries `"gold"`.

**Promotion.**
A refit's version goes live only if its certificate holds and its expected saving, timed on this host from the logged times, is at least the task's `min_saving` (10% by default; 25% for a task registered before the setting) and more than the live version's.
A refit that fails leaves the live version live.
The last 5 versions are kept, and `POST /v1/tasks/{id}/fast_table/rollback` with `{"version": n}` serves one of them again.

**Exploration, and what it costs.**
While a table is live, each request it reads is explored with chance `explore`: decisio answers it, whatever the table's confidence, and the row is logged as `explored`.
These rows are a uniform sample of the traffic, so later certificates keep rows drawn like the traffic, and not only the hard ones the table defers.
An explored request the table would have answered costs one model read, at decisio's latency.
With a table answering a share `c` of requests, exploration adds about `explore` × `c` of the traffic to the model's load: at the default 0.02 and a table answering 80%, 1.6% of requests.
The spot checks add another 2% of the table's answers (every 50th), and a spot-checked request waits for decisio's read too.
`status.fast_table.explore.cost` gives the share for the live version.
`"explore": 0` turns exploration off; then the only rows drawn like the traffic are those logged before the first table, and later certificates rest on them.

**Two drift guards.**
Either alarm suspends the live table to decisio-only answers (`state: suspended`); logging and refits go on, and the next version that certifies goes live.
- The low-confidence share: over the last 200 requests the table read, the share under its threshold rising more than 15 points above the share at certification.
- A CUSUM on disagreement, fed by the spot checks and by the explored requests the table would have answered, against the certificate's `alpha`.

**A labelled task can learn too.**
`"learn": true` on a registration with `examples` adds the examples to every refit's fit, at twice a traffic row's weight.
Its certificate stays gold, made on its held-out labelled examples, as long as there are enough of them with the student's features; otherwise it is an agreement certificate.

**What the status says.**
`GET /v1/tasks/{id}` reports the learning under `status.fast_table`:

| Field | What it holds |
| --- | --- |
| `mode`, `state` | `learning` (a task with no labels) or `both`; `learning` (no version yet), `active`, `suspended` or `off` (this server cannot serve the live version: another feature function or serving stack), with the `reason` |
| `kind` | the kind asked for and the one chosen |
| `rows` | kept, since the last refit, bytes, logged by kind, `max_rows`, and where they are stored |
| `version` | the live version's number and the kept versions |
| `coverage`, `saving`, `certificate` | the live version's certified and observed table share, its expected saving, and its certificate (with `certificate_kind` and the rows it drew on) |
| `explore` | the fraction, the requests explored, and the cost |
| `guards` | both guards' statistics and whether they fired |
| `refit` | the last refit's outcome, the cadence, and the refits and promotions so far |

`/health` gives a short summary of every learning task under `systemone.fast_table_learning`.

**Limits of learning.**
- A choice or yes/no question on the text route, as for a labelled table.
- The table learns decisio's answers, including decisio's mistakes.
- The certificate's rows are weighted as they were logged: before the first table every request is a `no_table` row, and afterwards only the explored share is, so early traffic weighs more in a certificate until `max_rows` drops it. The drift guards watch the live traffic.
- A server on another serving stack does not serve a version certified elsewhere: decisio's answers there are another teacher's.

**On a shared store (`--task-store`), the replicas learn one table together.**
Every replica logs its rows to the store, as segment files of its own (`tasks/<digest>/log/<replica>/`), written from the task store's poll thread: a request never waits on the store.
One replica trains: the holder of a lease in the store (`learner/LEASE.json`, 120 s, renewed every 40 s), and when it stops another takes the lease.
It fits on every replica's rows and certifies on every replica's `no_table` and `explored` rows, in both cases only rows logged on its own serving stack (the engine, its version, the card and the settings); the certificate names the replicas and how many rows each gave.
Run one serving stack across the fleet if every replica's rows should count.
A published version carries the lease's generation, and a trainer that lost the lease while it fitted publishes nothing.
Every replica picks up a new version at its next poll and times it on its own requests before its table answers there: until then its status is `timing` and decisio answers (every tenth request is timed both ways, and the table answers once 30 pairs show the saving).
One replica's drift alarm suspends the table on every replica, and a rollback on any replica reaches all of them.
A replica that restarts, or a whole fleet, serves the promoted versions after its own timing; nothing is learned again.
While the store cannot be reached, serving goes on with what each replica has, rows wait in memory up to 256 MB per server and are then dropped and counted (`/health`, `systemone.fast_table_learning.shared`), and no version is promoted.
A `--task-store-readonly` replica serves the versions and writes nothing: it logs no rows, never trains, its alarm suspends only itself, and a rollback there answers 409; its traffic is not in the certificate.
`GET /v1/tasks/{id}` on any replica shows this replica's part (`replica`: its id, whether it trains, its timing) and the fleet's (`cluster`, from the trainer's last aggregate of the replicas' stats, every 5 minutes).
Lease expiry is judged on each replica's clock, so keep the clocks synchronised (NTP); a holder whose clock runs behind still cannot publish over its successor.

## A task under a layout

A server serves requests of both layouts of the user turn, the plain one and the header ([running.md](running.md#a-layout-per-request-layout)), and a task is fitted under one of them.

**Registering.** Every registration route takes an optional `"layout": "plain" | "header"`: `POST /v1/tasks` (with examples, `"options": "dynamic"`, or a task that learns from traffic) and `POST /v1/abstention/tasks`.
Absent, the task is fitted under the server's layout (`/health`, `systemone.layout`).
The examples are read under that layout, the task's fingerprint names it (a header task's carries `"layout": "header"` in its prompt format; a plain one's is what it always was), and an abstention task's record carries `"layout"` when it is not plain, as before.
An example whose request names another layout than the task's is refused with 422; one that names the same, or none, is read as the task's.
An image task, and an abstention task with image examples, takes `layout` as a text task does on a server that reads images itself (`--images on`): absent, it is fitted under the server's layout (the header on the 12B), as on 0.70.0; `"layout": "plain"` fits it state first ([Which layout a task reads](#which-layout-a-task-reads)).
On the `--image-model` route, which has no layout, an abstention task with image examples and a `layout` is refused with 422; that route takes no image task.
`POST /v1/tasks/{id}/certify` certifies a task again under the layout it was fitted under.

```bash
curl -s http://127.0.0.1:8000/v1/tasks -H 'Content-Type: application/json' \
  -d '{"id": "ticket-routing", "layout": "plain", "examples": [...], "certify": {}}'
```

**Serving.** A task fitted under the plain layout (state first) answers its question in every request, under the plain layout, as it was fitted and certified: a header request included ([Which layout a task reads](#which-layout-a-task-reads)).
A task fitted under the header applies only to header requests: a request that names the header, or names none on a header server.
- A question whose only task was fitted under the header, asked by a plain request, is answered as if the task did not exist: decisio's own read, under the request's layout.
  If the task is certified, the answer carries `certified: false`, the task's `certificate` and `certified_reason: "layout_mismatch"` (the pattern of `serving_stack_changed`); the traffic monitor does not count it.
- A fast table, labelled or learned from traffic, answers only the questions its task answers, read under its task's layout, and a task that learns from traffic logs no row read under another layout: such a row would be decisio's answer under another layout than the one its table is certified against.
  A learning task's rows, versions and certificates are on its own layout's serving stack.
- A certificate is checked against the serving stack of its task's layout, so a header task certified on a header server stays certified for header requests on a plain server whose stack is otherwise the same.

**At start, import and export.** Tasks of both layouts load from `--tasks-dir`, `--task-store` and `--tasks-file`, and both apply, each to its own layout's requests (`store.readout.applied` counts both).
`POST /v1/tasks/import` and `POST /v1/abstention/tasks/import` load a task of either layout; only a task of another model or rendering is refused.
An export (`GET /v1/tasks?full=1`) carries each task's fingerprint, and so its layout.

**One question, one task per layout.** A server holds one task per question and layout (and per context, [Task context](#task-context)): the same question registered under each layout is two tasks, and neither replaces the other, whichever was registered or loaded first.
The plain one answers every request; the header one answers none while the plain one is there.
Registering the question again under the same layout replaces the task the server serves for it, as for any task (Limits, below).
Removing the plain one leaves the header one serving header requests; a plain request then gets `layout_mismatch` if it is certified.

### Which layout a task reads

A task fitted state first (the plain layout: the state, then the question) answers its own questions state first in every request, header requests included.
The request's other questions, the ones no such task asks, keep the request's layout, so their answers do not change.
A task is fitted state first only when it is registered with `"layout": "plain"` (or on a plain server): on the 12B, state first is an opt-in for every task type, text and image, because it costs accuracy on some of them.

Why: under the header layout every prompt begins with the questions it lists, so a question read alone (as a certified one is, and as the residual head reads its state) shares no prefix with the request's other questions, and the state, a picture included, is read again for each.
State first, a task's questions share the state's prefix: the state is read once and each question adds its own tokens.
The residual head's state mean is taken before any question, so it is the same for every question about a state and is read once per state.

A request with questions of both kinds is read in two parts, one per layout, and answered as one response:
- the answers in the request's order, the tasks in `x-decisio-tasks`, the stages of both parts summed in `x-decisio-stages`;
- `x-decisio-layouts: header=N; plain=M` says how many questions each part read;
- the state is read once per part, which is what such a request costs over one read whole;
- the header part's header still lists every question the request's header listed when read whole, the state-first ones included, so its questions' prompts, and so their answers, are what they were.

The split is not made for a request that names a task (`"task"`) fitted under the header, carries an adapter, a Box question or `"calculator": false`, asks for two-order averaging (`"orders": 2`), or names `"layout": "plain"` (read whole state first); such a request is read whole, as before.

### A task's question list (`header_questions`)

Under the header layout a certified question is read alone, as it was certified, so its header lists only itself and it shares no prefix with the request's other questions: each certified question reads the state again.
A task registered with a question list keeps the header and shares the prefix.

**Registering.** `POST /v1/tasks` with examples takes `"header_questions": ["<instructions>", ...]` beside `"examples"`: every question the client asks about a state, as its instructions as it sends them.
Each example's question must be among the lines (else 422, naming the example); the rules are a request's ([running.md](running.md#a-question-list-for-the-header-header_questions)).
Every read of the task's question lists exactly those lines, in that order: its examples, its calibration and heads, its certificate, and every answer it serves.
The task keeps the list (`header_questions` in its record and export).
An example's own request may not carry `header_questions` (422): the list is the task's, given once.
Under the plain layout the list has no effect and is not kept, as on a request.
An abstention task, and a task that learns from traffic with no examples, refuse it (422).

**Serving.** A certified question of such a task is read on the same row whatever else its request asks, so its answer is the one its certificate was made on, bit for bit.
The rows of a request whose tasks share one list share the header and the state: the state is read once, and each certified question adds only its own tokens.
Register every task of a workload with the same list, and send the same list as the requests' `header_questions` on text requests, so their other questions share the prefix too.

**On the Mac only.** A task's list is served where a read from the prefix cache gives the same bits as the read computed: the Mac (`--backend mlx`).
On vLLM, without batch-invariant kernels ([running.md](running.md#batch-invariance---batch-invariant)), a read from the cache can move the last digits, so a certified question read on a shared prefix would not be served as it was certified (measured on the 12B: up to 0.058 on a text probability).
A registration with `header_questions` on vLLM is refused with 422, naming the Mac; register the task without it, or with `"layout": "plain"`.

## Make task requests fast

A task with calibration only costs nothing per request: its questions are read together, as without it.
Under the header layout (the Gemma 4 12B's default) two kinds of task make a request with several questions slower:
- **A certified question** is read alone, as it was certified, so its answer does not depend on what else the request asks.
  A question read alone lists only itself before the state, so it shares no prefix with the request's other questions, and the state, a picture included, is read again for each certified question.
- **A kept residual head** reads the state's hidden mean from each question's own prompt, which under the header starts with that question: once per question.

A request with one certified question costs what it costs without the task; a kept head adds its own read of the mean (on vLLM about half a request, on the Mac a few milliseconds); each such question after the first adds most of a state read.

### What a task costs, by route and question count

The median server time of one request with N questions about one state, every question with a task, as a multiple of the same request with no task.
Measured on the tuned 12B v3: on vLLM on one RTX PRO 6000 (bf16, prefix cache on), and on a Mac with MLX (6-bit, prefix cache on); one picture at the server's default image budget, or a short text state; 5 runs per cell.

| Engine, route | Task | N = 1 | N = 3 | N = 6 |
|---|---|---:|---:|---:|
| vLLM, image | certified, header (the default) | 1.00 | 2.39 | 3.74 |
| vLLM, image | certified, state first (`"layout": "plain"`) | 0.81 | 1.28 | 1.67 |
| vLLM, image | residual head, not certified, header | 1.60 | 2.71 | 3.90 |
| vLLM, image | residual head, not certified, state first | 1.42 | 1.46 | 1.45 |
| vLLM, text | certified, header (the default) | 1.00 | 1.47 | 1.65 |
| vLLM, text | certified, state first | 0.98 | 1.01 | 1.01 |
| vLLM, text | residual head, not certified, header | 1.53 | 1.82 | 1.92 |
| vLLM, text | residual head, not certified, state first | 1.51 | 1.29 | 1.18 |
| Mac, image | certified, header (the default) | 1.00 | 2.39 | 3.62 |
| Mac, image | certified, state first | 0.98 | 0.97 | 0.97 |
| Mac, image | certified, the task's question list | 1.06 | 1.05 | 1.03 |
| Mac, image | residual head, not certified, header | 0.97 | 3.04 | 4.23 |
| Mac, image | residual head, not certified, state first | 0.96 | 0.96 | 0.95 |
| Mac, text | certified, header (the default) | 0.99 | 1.42 | 1.69 |
| Mac, text | certified, state first | 0.94 | 0.91 | 0.90 |
| Mac, text | certified, the task's question list | 1.02 | 0.98 | 1.00 |
| Mac, text | residual head, not certified, header | 1.01 | 1.85 | 1.95 |
| Mac, text | residual head, not certified, state first | 0.94 | 0.89 | 0.92 |
| both | calibration only, not certified, header | 0.99 to 1.03 | 0.99 to 1.02 | 0.98 to 1.05 |

Why each row is what it is:
- **Header, certified:** each certified question reads the state again (above).
- **Header, residual head:** the head reads the state's hidden mean from each question's own prompt, which under the header starts with that question, so it is read once per question, certified or not.
- **State first:** the state comes first, so a task's questions share the state's prefix and the head's mean is read once per state.
  On the Mac that removes the cost.
  On vLLM a request's uncertified image questions are read in one engine call, and each certified image question in its own, as certified: each one past the first costs about one engine call (15 to 20 ms on this card); the head's read of the mean costs about 30 ms on text and 65 to 70 ms on a picture, once per state.
- **The task's question list** (Mac only, [above](#a-tasks-question-list-header_questions)): every read of the task's question lists the same header, so the rows share the header and the state.
  The text figures are against the same request declaring the same list (`header_questions`); a six-line header costs about 50 ms of its own over a one-question request on the Mac.
- **Calibration only, not certified:** the questions are read together, as without the task, and the calibration is applied to the answers.

A request that mixes questions of tasks fitted state first with questions no task asks, on a header server, is read in two parts, one per layout ([Which layout a task reads](#which-layout-a-task-reads)), so it reads the state twice: on the Mac, N such task questions and one more question cost 1.83 and 1.66 times on a picture (N = 3, 6), 1.41 and 1.20 on text.
Give the request's other questions tasks fitted state first too, or keep the state-first questions in their own request.

### What each way costs in answers

Every way round the cost changes something else; measured on the tuned 12B v3 on the Mac, against the same tasks certified under the header (the default), on the same labelled rows.

| Way | Image tasks | Text tasks |
|---|---|---|
| (a) The task's question list | worse: pooled accuracy 85.70% against 87.27%, log loss 0.425 against 0.378 (2,562 rows of four tasks; worst, a land-cover task, 5.6 to 7.8 points) | with calibration only, within half a point: 80.33% against 80.83%, log loss 0.491 against 0.481 (600 rows); with the residual head, worse: 72.04% against 72.88%, log loss 1.038 against 1.020 (2,400 rows of eight tasks; worst 4.3 points) |
| (b) State first (`"layout": "plain"`) | worse: pooled accuracy 85.66% against 87.07%, log loss 0.399 against 0.369; abstention tasks answer up to 15 fewer of 428 right, with up to 22 more false abstentions | worse: accuracy 1.2 points lower with the residual head, 1.5 points lower with calibration only; abstention tasks answer 335 against 341 and 217 against 224 of 400 right, and 222 against 219 on a yes/no set |
| (c) One question per request | the same answers | the same answers |
| (d) No certificate | the same calibrated answers, without the certified fields | the same calibrated answers, without the certified fields |

### Which to use

| Your requests | Use |
|---|---|
| One certified question per request | nothing: it costs what it costs without the task |
| Several certified questions about one picture, latency first | (b) state first, at its accuracy cost; or (c) one request per certified question, each costing what one question costs (the N = 1 column) |
| Several certified questions about one picture, accuracy first | the default (header), and the cost in the table |
| Several certified text questions on the Mac, calibration only | (a) the task's question list: as fast, within half a point |
| Several certified text questions on the Mac, residual head kept | (b) state first or (a) the list, each at its accuracy cost, or the default and its time |
| Several certified text questions on vLLM | (b) state first, at its accuracy cost, or the default and its cost |
| The residual head kept, no certificate | (b) state first: under the header the head reads the state once per question |
| Calibration only, no certificate | (d) register without `certify`: the questions are read together |

(c), one request per certified question:

```bash
for q in "Is the item damaged?" "Is the label readable?"; do
  curl -s http://127.0.0.1:8000/v1/systemone -H 'Content-Type: application/json' -d "{
    \"state\": \"[image 1]\", \"images\": [\"data:image/jpeg;base64,...\"],
    \"questions\": {\"q\": {\"type\": \"noul\", \"instructions\": \"$q\"}}}"
done
```

(b), state first, on the task's registration (the requests need nothing more):

```bash
curl -s http://127.0.0.1:8000/v1/tasks -H 'Content-Type: application/json' \
  -d '{"id": "damaged", "layout": "plain", "examples": [...], "certify": {}}'
```

(a), the task's question list, on the Mac, on the registration and on every text request about a state:

```bash
LIST='["Which queue?", "Is the customer angry?", "Is it urgent?"]'
curl -s http://127.0.0.1:8000/v1/tasks -H 'Content-Type: application/json' \
  -d "{\"id\": \"angry\", \"header_questions\": $LIST, \"examples\": [...], \"certify\": {}}"
curl -s http://127.0.0.1:8000/v1/systemone -H 'Content-Type: application/json' \
  -d "{\"state\": \"...\", \"header_questions\": $LIST, \"questions\": {...}}"
```

## Task context

A task can carry a context: a long, fixed text that the server reads before the state of every request of the task.
Requests then send only the part that changes, and the server puts the context in front of it.

**When to use it.** When every request of a task is read against the same text that does not change between requests: a policy, a rubric, a catalogue, a set of definitions, a long instruction.
- The requests get smaller: the context is sent once, at registration.
- What else it buys depends on the engine ([below](#what-a-context-buys-on-each-engine)).
  On MLX, whose prefix cache matches only whole prefixes, the context is read from the cache after the first request and each request computes only its changing part, which cuts latency several times.
  On vLLM, whose prefix cache already reuses a prefix that every request repeats, a policy at the start of every state is cached just as well: the context gives the same answers with smaller requests, not a speed-up.
- A fast table encodes the state alone, so it learns from the part that changes, not from a text every request shares.

Keep in the context only what is the same on every request; what changes belongs in the state.

**Registering.** `POST /v1/tasks` takes an optional `"context"`: a string, or an object or array, which is read as compact JSON (`json.dumps(value, separators=(",", ":"), ensure_ascii=False)`).
The text's leading and trailing whitespace is removed, and the text without it is what is read, stored and hashed: some chat templates trim the start of the content, and a context that started with whitespace would then never match its own tokens in the prompt.
The labelled registration, the dynamic-option one (`"options": "dynamic"`) and a task that learns from traffic take it.
The examples' states are the changing part only: the server reads each example with the context, so the task is fitted, certified and timed on exactly what it serves.

```bash
curl -s http://127.0.0.1:8000/v1/tasks -H 'Content-Type: application/json' \
  -d '{"id": "refund-eligible", "context": "Refund policy: ...", "examples": [...], "certify": {}}'
```

An empty context, or one that is not a string, an object or an array, is refused with 422.
Abstention tasks (`POST /v1/abstention/tasks`) take no context: that route does not read the field (Limits, below).

**The prompt.** The context is joined to the state by a blank line, as the state is joined to the question:
- plain layout: the context, a blank line, the state, a blank line, the question and its options;
- header layout: the header (`Questions that will be asked about the context:` and its lines), the context, a blank line, the state, a blank line, the question and its options.

A state that is an object is rendered as `key: value` lines after the context, as it is without one.
The text is that of the same request whose state is the context, a blank line and the rendered state, built by the row builder every text engine shares (vLLM, and the HF and MLX engines, which inherit it).
The tokens can differ in one place, the padding: a server that pads (the Qwen base on vLLM) sizes the pad so that the context's end, not the state's, falls on the cache block (below).
So a request of a task with a context is not always the same prompt as the request that sends the context in its state, and their answers can differ slightly; on a server that does not pad (the Gemma bases, and MLX by default) the two are the same tokens.
On MLX the same tokens are read in two steps, the context and then the rest of the prefix ([below](#the-context-in-the-prefix-cache)), and that arithmetic can make answers differ slightly from reading the same tokens in one step.
On the Gemma 4 12B on a Mac, probabilities moved by a median of 6e-5 and at most 0.03, and no answer changed.

### What a context buys on each engine

Measured with a 1,176-token moderation policy and short comments to judge, the tuned 12B, one question per request, requests one at a time, batch-invariant off:

| Engine | The policy at the start of every state | The policy as the task's context |
| --- | ---: | ---: |
| MLX (the 12B MLX conversion, an Apple M5 Pro; the mean of 600 reads) | 1,946 ms a read | 373 ms a read |
| vLLM 0.31.0 (the 12B in bf16, an RTX PRO 6000; 40 requests) | 61.4 ms p50, 1,216 tokens of each first read from the cache | 60.8 ms p50, 1,216 tokens of each first read from the cache |

- **On MLX** the prefix cache keeps a request's whole prefix and finds it only for exactly the same prefix, so a policy repeated at the start of every state is computed again on every request; as the task's context it is its own cache entry ([below](#the-context-in-the-prefix-cache)), 5.2 times faster here.
- **On vLLM** the prefix cache reuses any prefix of whole blocks that an earlier request computed, so the repeated policy is read from the cache in both layouts and the two run at the same speed (a ratio of 0.99).
  What the context adds there is the smaller request, and a boundary registered once (`--register-boundary`), so that the cache holds the context from the task's first request: with registration off, the shared prefix was found from the third request on.
- The answers are the same either way (the same rows on the Gemma bases, which do not pad); what a context changes is what each request sends and, on MLX, how much of it is computed.

### The context in the prefix cache

Every request of a task starts with the same tokens: the template's opening, the header under the header layout, the context and its blank line.
The server finds where they end in each request's rows (the context boundary) and keeps everything up to there in the prefix cache once per context, so a request computes only its state and its questions.
- **Padding (vLLM, a base that pads).** The pad before the prompt is sized from the context's end, so the context ends on the block (1,056 tokens on the Qwen base) and the pad is the same on every request of the task.
  The state's own end is then not on the block, since the state is the part that changes.
  This holds under `--pad-policy always` and also under `shared` and `row`, whose single questions are otherwise unpadded or padded to their whole row; `none` never pads.
  `--pad-where between` pads after the state, so the pad is sized as without a context and the context stays where it is.
- **Registration (vLLM).** vLLM keeps a finished request's latest checkpoint only, which lies inside its state or question, not at the context's end.
  So the server registers the context's boundary with a warm-up of the context's tokens and one more, once per context and adapter, as it registers a state's boundary ([running.md](running.md#a-later-question-about-the-same-state---register-boundary)), on the Gemma bases and on the Qwen base.
  `--register-boundary` sets when: `before`, ahead of the first request's questions, in an engine call of its own; `after`, once the first response is out; `off`, never.
  A request that finds the boundary evicted makes the next one register it again.
  The check reads the request's first read from the context's end: the state's warm-up when one goes ahead of the questions (several questions, or a new state under `before`), else its first question.
  The question is not enough there: it reads the context through the warm-up's own checkpoint whether the context was in the cache or not.
  A state's own boundary is registered as for a request without a context.
- **The intent head.** A task with an intent head reads its hidden state from the same rows, and on vLLM's default head mode, where the serving engine reads it, registers the context's boundary the same way, in the same registry, so the letters path and the head find each other's registration.
  On MLX the head reads the letters' own forward, context entry included.
- **MLX.** The context's tokens are their own entry in the prefix cache (`--prefix-cache-mb`), and each request's state continues from a copy of it.
  The prefix is always computed in these two steps, whether the context came from the cache or not, so an answer does not depend on it.
- **What a request computes once the context is cached:** its state, from the context's end (on the Gemma bases from the last 64-token step before it on the 12B, 32-token on the 31B), and its questions.
  With several questions on the Qwen base each question also reads the state's last partial block again (under 1,056 tokens), because the state's end is no longer on a block.
- **What the response says.** `x-decisio-stages` has `context=` on every request read with a context: the context's warm-up sent in this request (vLLM; 0 when the boundary was already registered) or the context's part of the prefix, read or computed (MLX).
  It is summed over every read of the request that read the context: its own engine call, a certified task's questions (`task`) and the intent head's read (`head`), so it lies within those stages.
  On vLLM, `x-decisio-prompt` counts the context in `cached` once it came from the cache.
  On MLX, `/health` counts the context entry's lookups in `prefix_cache.context_hits` and `context_misses`.
- **A state that starts with whitespace** can merge with the context's blank line in the tokenizer, so its tokens do not start with the context's own.
  Such a request is built as it would be without the context boundary (the pad sized from the state's end, as without a context) and reads the context again; the server logs it once per context, and the response's `context_boundary` counts it as `unaligned`.
  The same holds, with a log line that names the chat template, when the template changes the start of the content so that the prompt does not start with the context's own tokens.

**Identity.** The context's sha256 is part of the task's identity.
- The same question registered with another context is another task, kept beside the first (one per context, per layout).
- Registering an id again with another context moves that task to the new context, with a new certificate.
- The context enters the task's fit digest, which the certificate's serving stack names (`calibration.task_fit`): a certificate made under one context does not hold under another, and a record whose context was changed has its certificate suspended (`serving_stack_changed`).
- A task without a context is stored, found and fingerprinted exactly as before.

**Which task a request gets.** A question finds its task by its question (its type and options), as always.
When several tasks ask the same question, each with its own context, a request names the one it is for with `"task": "<id>"` on `/v1/systemone` ([api.md](api.md)).
A request that names none gets the one without a context, which is what such a request got before contexts existed; when every one has a context, it is answered 422 and asked to name one.
`"task"` is refused with 422 for an unknown id, for a task that asks none of the request's questions, for a task fitted under the other layout than the request's (the message names the layout to send), for a text task on a request with images and an image task on one without ([Image tasks](#image-tasks)), and on the `--image-model` route; `x-decisio-tasks` says which task answered.
The questions of one request share one read of the state, so they share one context: a request whose questions' tasks have different contexts, or that mixes a question of a task with a context and one read without, is refused with 422; send them as separate requests.
A request that names no task, whose question has a task with a context under the other layout only, is refused with 422 naming the task and the layout to send, as a request naming that task is: the context is the task's instruction, so a request is never read without it.
A request sent after the task was deleted finds no task, and its state is read as sent.

**Limits.**
- A registration whose context, with the question and the template, is over the context window before any state is refused with 422, as is one whose context fits but not beside an example's state.
  Every example is counted with its own question and its own state (a dynamic-option example's options are part of its question), the explicit `certify.examples` included, numbered after the fit examples; the first one over is named with its tokens.
  The same check runs before `POST /v1/tasks/{id}/certify` reads its examples, and on a registration with no context: a state over the window is refused before any example is read.
  The refusal gives the tokens of the context, of that example's state and the window, and never repeats a text.
  Counting is cheap: the context is tokenized once, an example whose bytes fit the room left is not tokenized, and a text of more than eight windows in characters is counted on its first eight windows only (the message says "more than").
  The same rule holds on the dynamic-option and learning registrations and on both builds: the MLX and HF builds answer within `--max-model-len` (32,768 by default), as the vLLM build does.
  `POST /v1/tasks/import` counts the context with the template only, since a task record keeps no question text: a context just under the window can load, and a request of the task whose row is over the window is then refused as any request is.
  The examples are read one at a time.
  On the MLX build the context is its own prefix cache entry, kept once, and the entries of the states read after it never push it out.
  A context of more than about half the prefix cache budget leaves no room beside it, so the states of that task are then not cached; they are read from the cached context each time, which is slower for a repeated state but never wrong.
- **Abstention reads no context.** An abstention task's threshold is fitted on the state read alone, so a question answered through one is always read without a context: it gets only a task without a context of its question, and a `"task"` that names one with a context is refused with 422.
  A request that mixes such a question with a question of a task with a context is refused as questions with different contexts are.
  Registering an abstention task for a question that a task with a context asks is refused with 422 naming those tasks; register it for a question no such task asks, or delete them first.
  A task with a context registered after an abstention task of its question does not change how the abstention question is read.
- A row over the window is refused with 422 and where its tokens are: the header, the task's context, the state, the question.
  Under the header layout the header limit lists fewer questions first, as it does without a context (the context counts in the row).
- `"over_limit": "truncate"` cuts the state only, never the context; a request whose context and questions alone are over the window is refused.

**The fast table.** A labelled table and one that learns from traffic, of every student kind, encode the request's state alone, never the context.
A learning task logs the features of the state alone.
The certificates, gold and agreement, are made on decisio's own reads, which have the context in the model's prompt, as served.

**Usage.** `usage.input_tokens` counts the context too, with the blank line after it: it is read.

**Storage.** A task's record holds the context's text, so `--tasks-dir` and `--task-store` keep it across restarts and replicas, as the export does.
An import needs the text: a record taken from the listing (no text) is refused, and so is one whose context's sha256 is not its text's.

**Status.** `GET /v1/tasks/{id}`, `GET /v1/tasks` and `/health` (`systemone.readout_tasks.<id>.context`) give the context's `sha256`, its length in characters (`chars`) and in tokens (`tokens`), never its text.
The export (`GET /v1/tasks?full=1`) holds the text, since an import needs it.

**A client that still sends the context in its state** gets it twice: the server cannot tell the context from a state that quotes it, so it reads both, which costs tokens and is not the prompt the task was fitted on.
A state that starts with the task's context (after the same serialisation, leading whitespace aside) is served as sent, with the response header `x-decisio-warning: state starts with the task's context; send only the varying part`, and the server logs it at warning level once per task.
A context repeated elsewhere in the state is not detected.
When you move a client to a task with a context, register the task first, then drop the context from the state the client sends.

## Image tasks

A recurring question about pictures, such as which land cover a satellite image shows or whether a receipt's total reaches an amount, is taught and certified as a text question is.
Register it from labelled examples whose requests carry their images, on a server whose base reads images itself (`--images on`: a Gemma 4 base, Qwen3.5-4B, Qwen3.5-9B or Qwen3.8-27B, on vLLM, and on a Mac every one of them but Qwen3.8-27B, which is served on vLLM only).
The task then answers the requests with images that ask its question: calibrated where that helps, corrected by the residual head on Gemma 4 12B where cross-validation keeps it ([On image tasks](#on-image-tasks)), with the certified fields where it is certified.

```bash
curl -s http://127.0.0.1:8000/v1/tasks -H 'Content-Type: application/json' -d '{
  "id": "land-cover",
  "examples": [
    {"request": {"state": "[image 1]", "images": ["data:image/jpeg;base64,..."],
                 "questions": {"q": {"type": "choice", "instructions": "Which land cover is shown?",
                                     "criteria": {"forest": null, "river": null, "pasture": null}}}},
     "answer": "forest"},
    ...
  ],
  "certify": {"alpha": 0.1}
}'
```

**What an image task is.**
- Its examples carry images in any encoding a request takes (`assets`, `images`, `data:image` URIs in the state, multipart is for `/v1/systemone` only), bound where they stand exactly as a served request's are, and each example is read alone with its images.
- Its images are in the state: an example whose question carries an image of its own (in its instructions or criteria) is refused with 422, and a served question with an image of its own finds no task.
- It asks a choice or a yes/no question; a score question is refused.
- A task is text or image, not both: a registration whose examples mix requests with and without images is refused with 422, and so is a `certify.examples` list or a re-certification of the other kind.
  The same question can have a text task and an image task side by side; neither replaces the other.
- It is fitted under the server's layout unless it names one (`"layout": "plain"` fits it state first, [A task under a layout](#a-task-under-a-layout)), as a text task is.
- Its fingerprint is the text fingerprint of that layout with the image setting added: the image budget, the image temperature scale and the vision weights (a Mac's add-on).
  A server with another budget or another vision add-on does not apply it, and refuses to import it.
- Its record carries `"route": "image"`, in the registration response, `GET /v1/tasks` and the export.

**Calibration, with a no-harm gate.**
The calibration is fitted as a text task's is (on the 12B, the temperature and a bias per option from 50 labelled examples, [When it helps](#when-it-helps-and-when-it-does-not)), at the temperature images are served at.
It is then kept only if it does no harm on the task's own labels.
The fit examples (the ones the certificate does not hold out) are dealt into 5 folds by a digest of each input; the same fit is made on four folds and applied to the fifth, in turn.
The calibration is applied if, on those out-of-fold answers, its mean log loss is lower than the model's own confidence and its ten-bin expected calibration error no higher.
Otherwise the task serves the model's confidence (the readout at the image temperature) and says so: `calibration.applied` is false, its `reason` starts with "no-harm gate", and `calibration.gate` holds the figures (`base` and `calibrated`, each with `log_loss` and `ece`, `folds`, `n`, `passed`, `reason`).
No extra labels are asked for.
The gate exists because the image tasks measured so far split: on weaker choice tasks the calibration improved both log loss and calibration error, and on near-perfect yes/no tasks it made both about twice as bad while accuracy stayed the same.
Text tasks keep their own rule, measured on text: the gate would change what existing text registrations fit, so it is not applied to them.

**Certified image answers.**
`certify` works as for a text task ([Certified answers](#certified-answers)): the held-out share, `alpha`, `delta` and `min_examples`, the threshold, the served check and the certified fields on each answer (`certified`, `certificate`, `certified_reason`).
A certified image question is read alone with the request's images, as a certified text question is read alone.
The certificate's serving stack includes the image setting as well as everything a text certificate's holds, so a change of the rest of the stack (a new decisio version, another engine) suspends it as it suspends a text task's (`serving_stack_changed`).
At the default half-and-half split, 100 labelled examples certify at `alpha` 0.1 (50 held out, 29 needed) but not at 0.05 (59 needed); 200 do both.
`status.labels_needed` is unavailable for an image task: the estimate of how many labels a task needs was measured on text tasks only.
`POST /v1/tasks/{id}/certify` certifies an image task again on new image examples.

**Serving.**
A request with images finds the image task of each of its questions by the question, as a text request finds its task.
`"task": "<id>"` names an image task on a request with images; naming a text task there is a 422 that says so, and so is naming an image task on a request without images.
A text task is never applied to a request with images, and an image task never to a request without.
`x-decisio-tasks` says which task answered.

**What an image task does not have.**
These are refused at registration with 422, or not served on a request with images:
- the intent head (the residual head applies, [On image tasks](#on-image-tasks));
- a fast table, labels from traffic and the `average_error` mode, a `context`, `"options": "dynamic"` and `coverage_examples`;
- thinking when unsure and `over_limit: "truncate"`, which are not served on a request with images;
- the label review, which was measured on text tasks.
An abstention threshold on a request with images is registered from image examples ([Abstention on image requests](#abstention-on-image-requests)).
The `--image-model` route, a second engine, applies no registered task.

### Abstention on image requests

An abstention threshold (`POST /v1/abstention/tasks`, [api.md](api.md#abstention)) applies to requests with images as it does to text requests: the server abstains when the abstain option's probability is above the threshold, and otherwise answers the best of the other options.
On a server whose base reads images itself (`--images on`), register it from examples whose requests carry their images, with the same body as a text abstention task:

```bash
curl -s http://127.0.0.1:8000/v1/abstention/tasks -H 'Content-Type: application/json' -d '{
  "id": "land-cover-unsure",
  "option": {"key": "cannot tell"},
  "match": "option_set",
  "examples": [
    {"request": {"state": "[image 1]", "images": ["data:image/jpeg;base64,..."],
                 "questions": {"q": {"type": "choice", "instructions": "Which land cover is shown?",
                                     "criteria": {"forest": null, "river": null, "pasture": null, "cannot tell": null}}}},
     "answer": "forest"},
    {"request": {...a picture the question cannot be answered on...}, "answer": null},
    ...
  ]
}'
```

- **What it is fitted on.**
  Each example is read as a request with images reads its question: alone, with the state's pictures at their places.
  A declared abstain option (one of the question's own keys) is fitted on what the question is served with before its threshold: the image task's calibration and residual head where an image task asks that question ([Image tasks](#image-tasks)), else the model's own confidence at the image temperature.
  Register the image task first and the abstention task second, as on text.
  An appended option (`{"append": "can't tell"}`, answered through imajev's extension, `match: "imajev_extension"`) is fitted on the question with the option, at the image temperature, against the question as it is served without the option (the plain behaviour, with its image task where one asks it).
- **The same rule as on text** ([When a threshold is kept](#when-an-abstention-threshold-is-kept)).
  At least 10 examples, with 2 or more unanswerable and 2 or more answerable ones; leave-one-out, at least one more example right than the question served without it, with no more false abstentions; and a one-sided exact sign test at 0.01 on that gain.
  There is no error target: the threshold is the one that gets the most of your examples right, so it is as good as your examples are like your traffic, and what counts as unanswerable is whatever your null-labelled examples show.
- **Which requests it decides.**
  The record carries `"route": "image"`: the task decides requests with images that ask its question, and no request without images.
  A text abstention task decides requests without images only; before this release a text task on an `--images on` server also decided requests with images that asked its question, with a threshold fitted on text.
  Text and image abstention tasks for the same question can be registered side by side.
- **Refused at registration (422):** a mix of examples with and without images.
- **Its layout.**
  The task takes `layout` as an image task does ([A task under a layout](#a-task-under-a-layout)): absent, it is fitted under the server's layout (the header on the 12B) and its record carries `"layout": "header"`; `"layout": "plain"` fits it state first.
- **The `--image-model` route is unchanged:** on a server that reads images with a second engine, an abstention task with image examples is read by that engine, as before, and a `layout` is refused with 422 (that route has none).

**Measured** (`runs/2026-12-26_image-abstention`), on the tuned Gemma 4 12B with its vision add-on on a Mac (`--backend mlx --images on`), four public image questions, each with about a quarter of its rows replaced by pictures of another set, on which the question cannot be answered.
There were 100 or 200 labelled examples per task, 20 draws each, and every task was measured on about 428 held-out rows.
- Cat or not (Oxford-IIIT Pet, satellite pictures as unanswerable), appended option: the threshold applied in all 40 draws and abstained on all 107 unanswerable rows, with no false abstention; without it the server answers every one of them.
- Footwear (Fashion-MNIST), garment type (10 options) and land use (EuroSAT, 10 options): the examples did not justify a threshold, so the tasks keep the plain behaviour.
  With a declared option, the plain behaviour already abstains when that option is on top (90.7% of the unanswerable garment rows, 89.7% of the land-use rows).
- In no draw did a task get significantly fewer rows right, or make significantly more false abstentions, than the question served without it.


**Monitoring.**
`decisio_teach_answers_total` and `decisio_teach_registrations_total` carry the route (`text` or `image`) and the calibration outcome (`applied`, `gate_kept_base`, `not_applied`); `decisio_teach_residual_head_answers_total` and `decisio_teach_residual_head_registrations_total` count the residual head by route ([monitoring.md](monitoring.md)).
`decisio_abstention_answers_total` and `decisio_abstention_registrations_total` count abstention by route ([monitoring.md](monitoring.md)).

## Limits

- **Option list identity.** A task is found by its question's type and its options, keys and descriptions, in order (plus the instructions for yes/no and score questions). Renaming, adding, removing or reordering an option makes a different task, which needs its own registration.
- **Order bound.** The head learns which answer position to trust, so it is bound to the option order it was fitted on, and it is not used with two-order averaging.
- **Options that change per input** are taught as a dynamic task (`"options": "dynamic"`, [Tasks whose options change with every request](#tasks-whose-options-change-with-every-request)): matched on the question's instructions, with a certificate on decisio's top probability and a re-ranker where it helps, for choice questions.
  A fixed-option registration still refuses examples whose option lists differ, and questions whose instructions also differ every time (exam-style items) match no task.
- **The prompt it was fitted under.** A task is fitted on the server's prompt and is applied only by a server with the same prompt and yes/no rendering. The served default changed on 2026-10-03 (the spaced layout, `--prompt-tail spaced`, with yes/no as named letters, `docs/handoffs/tasks.md`): a task registered or exported before then is not applied by the current default, and the server says so at start-up (`WARNING: tasks fitted under another model or rendering are not applied`). Register it again from the same examples; or, to keep using it unchanged, start the server with the compact layout (`--prompt-tail compact --noul-rendering words`).
- **One task per option list per server.** Registration is per server instance; keep it with `--tasks-dir` (or an export and `--tasks-file`), as above.
  Tasks of one question with different contexts are kept side by side, and a request names the one it is for ([Task context](#task-context)).
  It holds across layouts: a task applies to the requests of the layout it was fitted under ([A task under a layout](#a-task-under-a-layout)).
- **Where the head reads its hidden state.** From the serving engine, always: in the question's own request with the engine in the server's process and one tensor-parallel rank, on every base, through reserved logit columns otherwise (the latency above). Both readers declare the same choice on every stored evaluation item (`tests/unit/test_head_modes.py`).
- **The measured gains are on intent classification.** Your question's gain depends on how far the model's plain reading is from your labels; `examples/tasks/evaluate.py` measures it on your own held-out examples.
