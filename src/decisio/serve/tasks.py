# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""Per-task calibration and the per-intent head on `/v1/systemone`: one registration per task, fitted from the
customer's labelled examples exactly as served, applied at serving time with the reference implementations unchanged
(docs/handoffs/tasks.md).

A task is identified by its question's option list: the question type and its options (keys and descriptions) in the
served order, plus the instructions for yes/no and score questions, whose options do not identify a task. Any change
to the list is a new task, which is re-registered.

  calibration   `decisio.readout.calibration`: `fit_task_prior` on the examples' K label log-scores from the served
                readout at the question's temperature T; served as `apply_task_prior` (softmax(lp / T - bias)).
  intent head   `decisio.readout.intent_head`: `fit_intent_head` on the examples' (lp, h) from the hidden-state readout
                (decisio.serve.hidden_engine), for a question of at least 10 options (an intent set, not a yes/no or
                multiple-choice question) with at least `intent_head.MIN_PER_OPTION` (2) examples of every option;
                served as `apply_intent_head` (softmax(lp + h @ A + c)). Where a head applies, calibration is not
                stacked on it (its c covers what the prior does); the head is refused with two-order averaging (it is
                bound to one option order).

    store = TaskStore(fingerprint="...")
    task = store.register(task_id, examples, score_fn, hidden_fn)     # examples: [(question, state, gold key)]

A task whose options change with every request (`"options": "dynamic"`, decisio.serve.dynamic) is identified by its
question's instructions instead; it holds a re-ranker and an option prior in `dynamic`, and no calibration or head (the
two records are kept, not applied, so every reader of a task finds them).

A task may also carry a certificate (decisio.readout.certify, made by `SystemOne.register_readout_task` on examples held
out of the fit) and the baseline of its answer-mix monitor (decisio.serve.monitor); both are stored with the task and
travel with its export.

A task may carry a context (`context_record`): a long, fixed text read before every request's state, so requests send
only the part that changes. Its sha256 is part of the task's identity: the same question with another context is
another task, kept beside it (`TaskStore.slot_of`), and the context enters the fit digest, so a certificate made under
one context does not hold under another. A task without one is stored, keyed and digested exactly as before.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import threading

import numpy as np

from decisio.names import check_format, record_format, same_fingerprint
from decisio.readout import calibration, intent_head, residual_head
from decisio.readout.debias import log_probs
from decisio.serve import header_questions as hq
from decisio.serve import layout
from decisio.serve.monitor import MixMonitor
from decisio.serve.temperature import apply_temperature

log = logging.getLogger("decisio.tasks")

FORMAT = record_format("task")
# a task with a context: a server that does not know contexts refuses the record (its format check) rather than load it
# into the question's plain slot and serve it without its context; a task without one keeps FORMAT
CONTEXT_FORMAT = "decisio-task/2"
CERTIFICATE_FORMAT = record_format("certificate")
MIN_OPTIONS_FOR_HEAD = 10  # heads on intent sets only: smaller option lists get calibration alone
# the question types a head is fitted for: every type and size is tested before a head serves it, and score questions
# (an ordinal answer, served as the expected level) are not yet, so a score task gets calibration alone. "noul" is
# listed for heads already stored (0.54.0 reads a stored yes/no head in the served key order); a new registration fits
# none, because a yes/no question has two options and MIN_OPTIONS_FOR_HEAD is 10
HEAD_TYPES = frozenset({"choice", "noul"})
SCORE_HEAD_REASON = (
    "the head is not fitted for score questions: it has not been tested on an ordinal answer, so a score task gets "
    "calibration only"
)


def head_applies(task) -> bool:
    """Whether a stored task's intent head is served: fitted and kept (`applied`), for a question type heads are
    fitted for (`HEAD_TYPES`). A score task's head kept from an earlier registration is not applied."""
    return bool((task.get("head") or {}).get("applied")) and task.get("type") in HEAD_TYPES


def head_v2_applies(task) -> bool:
    """Whether a stored task carries a residual head (decisio.readout.residual_head) that is fitted and kept
    (`applied`), for a question type it is fitted for, and that the intent head does not replace. A record without one
    (a task stored before it existed) has none: it serves as it did."""
    rec = task.get("head_v2") or {}
    types = IMAGE_HEAD_V2_TYPES if route_of(task) == IMAGE_ROUTE else ("choice",)
    return bool(rec.get("applied")) and task.get("type") in types and not head_applies(task)


def check_table_settings(rec: dict, what: str) -> None:
    """A stored fast table's settings, checked where a record is loaded or imported: its `min_saving` (when it has one)
    in `fast_table.MIN_SAVING_RANGE`, a yes/no table's commit band, and its calibration temperature in
    `fast_table.TEMPERATURES`, so a bad record is refused at load and never fails every request of its task.
    ValueError says which."""
    from decisio.serve import fast_table as FT

    if rec.get("min_saving") is not None:
        try:
            FT.parse_min_saving(rec["min_saving"])
        except ValueError as e:
            raise ValueError(f"{what}: {e}") from None
    if rec.get("commit_band") is not None:  # a yes/no table's --noul-commit band: (lo, hi) inside (0, 1), or null
        b = rec["commit_band"]
        nums = (
            isinstance(b, list)
            and len(b) == 2
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in b)
        )
        if not nums or not 0 < b[0] < 0.5 < b[1] < 1:
            raise ValueError(f"{what}: commit_band is null or [lo, hi] with 0 < lo < 0.5 < hi < 1, not {b!r}")
    cal = rec.get("calibration")
    if cal is not None:
        t = cal.get("temperature") if isinstance(cal, dict) else None
        lo, hi = FT.TEMPERATURES
        ok = isinstance(t, (int, float)) and not isinstance(t, bool) and lo <= t <= hi
        if not ok:
            raise ValueError(f"{what}: a calibration temperature from {lo:g} to {hi:g}, not {t!r}")


def task_key(q, render_text, described: bool = False, noul_rendering: str | None = None) -> str:
    """The identity of a wire question's task: type and options in order, plus instructions for yes/no and score.
    `described`: the server's --describe-options rule changes how this question is shown (its options have
    descriptions), so a task fitted under the other rendering has another key and is not applied. A question the rule
    leaves alone keeps the same key under either setting. `noul_rendering`: a yes/no question asked as letters
    (--noul-rendering) has another key than in words."""
    if q.type == "choice":
        spec = {"type": "choice", "options": [[k, render_text(d)] for k, d in q.criteria.items()]}
    elif q.type == "score":
        spec = {
            "type": "score",
            "options": [render_text(c) for c in q.criteria],
            "instructions": render_text(q.instructions),
        }
    else:
        crit = None if q.criteria is None else [render_text(q.criteria.true), render_text(q.criteria.false)]
        spec = {"type": "noul", "criteria": crit, "instructions": render_text(q.instructions)}
    if described:
        spec["rendering"] = "describe_options"
    if noul_rendering:
        spec["rendering"] = noul_rendering
    return hashlib.sha256(json.dumps(spec, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


IMAGE_ROUTE = "image"
# the bases whose own engine reads images (`--images on`, `Family.image_route`), which register and serve image tasks;
# tests/unit/test_image_tasks.py checks this against decisio.families
IMAGE_TASK_BASE_KEYS = (
    "gemma-4-12b",
    "gemma-4-12b-fp8",
    "gemma-4-31b",
    "gemma-4-31b-bf16",
    "qwen3.5-4b",
    "qwen3.5-9b",
    "qwen3.8-27b",
)
IMAGE_TASK_BASES = "a Gemma 4 base, Qwen3.5-4B, Qwen3.5-9B or Qwen3.8-27B with --images on"
IMAGE_HEAD_REASON = "an image task has no intent head: it reads text requests (the residual head can apply)"
# the image tasks the residual head serves when it can be read: yes/no as well as the choice tasks a text task's head
# serves (measured on images, docs/tasks.md "The residual head"); a two-option choice and letter-choice options are out
IMAGE_HEAD_V2_TYPES = ("choice", "noul")
IMAGE_REVIEW_REASON = "label review is not available for image tasks: it was measured on text tasks"


def route_of(task) -> str:
    """The requests a task applies to: "image" for a task registered from examples with images, else "text"."""
    return IMAGE_ROUTE if isinstance(task, dict) and task.get("route") == IMAGE_ROUTE else "text"


def image_task_key(text_key: str) -> str:
    """An image task's key: its question's text key (`task_key`) under the image route, so the same question has one
    text task and one image task and neither replaces the other."""
    return hashlib.sha256(json.dumps({"route": IMAGE_ROUTE, "key": text_key}, sort_keys=True).encode()).hexdigest()


def image_fingerprint(fingerprint: str, facts: dict) -> str:
    """The fingerprint an image task is fitted under: the text fingerprint of the same layout with the image stack's
    facts (the budget, the image temperature scale, the vision weights) added, so a task fitted at one budget or with
    one vision add-on applies to no other."""
    try:
        d = json.loads(fingerprint)
    except (TypeError, ValueError):
        d = None
    if not isinstance(d, dict):
        d = {"text": fingerprint}
    return json.dumps({**d, "images": facts}, sort_keys=True, ensure_ascii=False, default=str)


class ImageInput:
    """An image example's or request's input: the state with each image's mark at its place, the decoded images and
    the tag of the marks. Its identity (`canonical`) is the state with the marks written as "[image N]" and the sha256
    of each image's pixels, so the same picture and text are the same input whatever the request's tag."""

    __slots__ = ("state", "images", "tag", "_digests")

    def __init__(self, state, images, tag: str):
        self.state, self.images, self.tag = state, tuple(images), tag
        self._digests = None

    @property
    def digests(self) -> tuple:
        if self._digests is None:
            self._digests = tuple(_pixels_digest(img) for img in self.images)
        return self._digests

    def text(self):
        """The state with its marks written as "[image N]"."""
        from decisio.serve import image_marks as marks

        def walk(x):
            if isinstance(x, str):
                return marks.marks_as_text(x, self.tag)
            if isinstance(x, list):
                return [walk(v) for v in x]
            if isinstance(x, dict):
                return {k: walk(v) for k, v in x.items()}
            return x

        return walk(self.state)

    def canonical(self) -> dict:
        return {"state": self.text(), "images": list(self.digests)}

    def __str__(self) -> str:
        return json.dumps(self.canonical(), sort_keys=True, ensure_ascii=False, default=str)


def _pixels_digest(img) -> str:
    h = hashlib.sha256(f"{img.mode}|{img.size[0]}x{img.size[1]}|".encode())
    h.update(img.tobytes())
    return h.hexdigest()


GATE_FOLDS = 5
GATE_BINS = 10
GATE_RULE = (
    "the fitted calibration is applied only if, cross-fitted in 5 folds on the fit examples, it has a lower mean log "
    "loss than the model's own confidence and a ten-bin expected calibration error no higher"
)


def top_label_ece(P, y, bins: int = GATE_BINS) -> float:
    """Ten-bin top-label expected calibration error: equal-width bins of the top probability, each bin's |accuracy
    - mean confidence| weighted by its share of the rows."""
    P = np.asarray(P, dtype=np.float64)
    y = np.asarray(y)
    conf = P.max(axis=1)
    ok = (P.argmax(axis=1) == y).astype(np.float64)
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return float(total)


def mean_log_loss(P, y) -> float:
    P = np.asarray(P, dtype=np.float64)
    return float(np.mean([-np.log(max(P[i, int(g)], 1e-12)) for i, g in enumerate(y)]))


def gate_folds(task_id: str, digests: list[str], folds: int = GATE_FOLDS) -> list[int]:
    """Each fit example's fold, deterministic and independent of the examples' order: the same input in one fold;
    the inputs ordered by the sha256 of the task id and the input, dealt round in that order."""
    order = sorted(set(digests), key=lambda d: hashlib.sha256((task_id + "|gate|" + d).encode()).hexdigest())
    fold_of = {d: i % folds for i, d in enumerate(order)}
    return [fold_of[d] for d in digests]


def no_harm_gate(prior: dict, lps, labels, fit, temperature: float, folds: list[int]) -> dict:
    """The calibration record of an image task after the no-harm gate (GATE_RULE). `prior`: the calibration fitted on
    every fit example; `fit(idx)`: the same fit on the examples `idx` only; `folds`: each example's fold
    (`gate_folds`). The out-of-fold calibrated probabilities are compared with the model's own (the readout at the
    question's temperature) on the same examples. When the gate does not pass, the record keeps the fit for the
    record and is not applied, and says why."""
    from decisio.readout.calibration import apply_task_prior

    y = np.asarray(labels)
    base = np.stack([apply_task_prior(lp, None, temperature) for lp in lps])
    folds = np.asarray(folds)
    k = int(folds.max()) + 1 if len(folds) else 0
    out = base.copy()
    for f in range(k):
        test, train = np.flatnonzero(folds == f), np.flatnonzero(folds != f)
        if len(test) == 0 or len(train) == 0:
            continue
        p = fit(train)
        for i in test:
            out[i] = apply_task_prior(lps[i], p, temperature)
    figures = {
        "base": {"log_loss": round(mean_log_loss(base, y), 6), "ece": round(top_label_ece(base, y), 6)},
        "calibrated": {"log_loss": round(mean_log_loss(out, y), 6), "ece": round(top_label_ece(out, y), 6)},
    }
    passed = (
        bool(prior.get("applied"))
        and k >= 2
        and mean_log_loss(out, y) < mean_log_loss(base, y)
        and top_label_ece(out, y) <= top_label_ece(base, y)
    )
    if not prior.get("applied"):
        reason = "the fit itself is not applied: " + str(prior.get("reason", ""))
    elif k < 2:
        reason = "too few fit examples to cross-fit"
    elif passed:
        reason = "the cross-fitted calibration beats the model's own confidence"
    else:
        reason = "the cross-fitted calibration does not beat the model's own confidence: the task serves the model's"
    gate = {"rule": GATE_RULE, "folds": k, "n": int(len(y)), **figures, "passed": passed, "reason": reason}
    rec = {**prior, "gate": gate}
    if prior.get("applied") and not passed:
        rec["applied"] = False
        rec["reason"] = "no-harm gate: " + reason
    return rec


class TaskSelectionError(ValueError):
    """A request's task cannot be found as asked (an unknown or inapplicable `"task"`, several tasks that ask the
    question with no selector, questions of one request with different contexts): a 422."""


def serialise_context(value) -> str:
    """A registration's `context` as the text read before the state: a string as given; an object or an array as
    compact JSON. Raises ValueError for anything else, and for an empty text."""
    if isinstance(value, str):
        text = value
    elif isinstance(value, (dict, list)):
        text = json.dumps(value, separators=(",", ":"), ensure_ascii=False)
    else:
        raise ValueError("context: a string, an object or an array (objects and arrays are read as compact JSON)")
    text = text.strip()  # the outer whitespace is not part of the context: a chat template may trim it
    if not text:
        raise ValueError("context: an empty text; register the task without one")
    return text


def context_record(text: str, tokens: int | None = None) -> dict:
    """A task's context as stored: its text, sha256 and length in characters and in tokens (None: not counted)."""
    return {
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "chars": len(text),
        "tokens": tokens,
        "text": text,
    }


def context_text(task) -> str | None:
    """The text read before the state for a task's requests, or None."""
    ctx = task.get("context") if isinstance(task, dict) else None
    return ctx["text"] if ctx else None


def context_sha(task) -> str | None:
    ctx = task.get("context") if isinstance(task, dict) else None
    return ctx["sha256"] if ctx else None


def answer_keys(q) -> list[str]:
    """The task's answers in served order, as a customer names them."""
    if q.type == "choice":
        return list(q.criteria)
    if q.type == "score":
        return [str(i) for i in range(len(q.criteria))]
    return ["yes", "no"]


def gold_index(q, gold) -> int:
    keys = answer_keys(q)
    g = {True: "yes", False: "no"}.get(gold, gold) if q.type == "noul" else gold
    g = str(g)
    if g not in keys:
        raise ValueError(f"answer {gold!r} is not one of the task's answers {keys[:8]}...")
    return keys.index(g)


def example_digest(state, q) -> str:
    """The identity of an example's input, whatever its label: its state and its question."""
    if isinstance(state, ImageInput):
        state = {"image_input": state.canonical()}
    body = {"state": state, "question": q.model_dump(mode="json")}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def split_holdout(task_id: str, examples, fraction: float):
    """(fit indices, held-out indices) of `examples` [(question, state, gold)], deterministic and independent
    of their order: examples with the same input go to the same side, groups are ordered by the sha256 of the task id
    and the input, and the first groups, up to `fraction` of the examples, are held out."""
    groups: dict[str, list[int]] = {}
    for i, (q, s, _) in enumerate(examples):
        groups.setdefault(example_digest(s, q), []).append(i)
    order = sorted(groups, key=lambda d: hashlib.sha256((task_id + d).encode()).hexdigest())
    target, held = round(fraction * len(examples)), []
    for d in order:
        if len(held) >= target:
            break
        held += groups[d]
    held_set = set(held)
    return [i for i in range(len(examples)) if i not in held_set], sorted(held)


def inputs_digest(*arrays) -> str:
    """A digest of what a registration read from the engine (the examples' label log-scores, and for a head their hidden
    states), as float64 bytes. Two registrations of the same examples have the same digest exactly when the engine read
    them identically, so a head or a threshold that differs between them can be told apart from a fit that differs."""
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(np.asarray(a, dtype=np.float64))
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def fit_digest(task) -> str:
    """A digest of what the task applies to an answer: the calibration prior's record and the head's, arrays
    included."""
    h = hashlib.sha256()
    for part in ("calibration", "head", "dynamic", "head_v2"):
        if part in ("dynamic", "head_v2") and not task.get(part):
            continue  # a task without the record has the digest it had
        for k, v in sorted(task[part].items()):
            h.update(k.encode())
            if isinstance(v, np.ndarray):
                h.update(np.ascontiguousarray(v, dtype=np.float32).tobytes())
            elif isinstance(v, dict) and "b64" in v:
                h.update(base64.b64decode(v["b64"]))
            else:
                h.update(json.dumps(v, sort_keys=True, default=float).encode())
    ctx = context_sha(task)
    if ctx:  # the context read before every state; absent for a task without one, whose digest is what it was
        h.update(b"context")
        h.update(ctx.encode())
    ft = task.get("fast_table")
    if ft:  # the table's fit and thresholds; not its timing, agreement baseline or suspension, which are not the fit
        h.update(b"fast_table")
        h.update(json.dumps({k: v for k, v in ft.items() if k not in FAST_TABLE_VOLATILE}, sort_keys=True).encode())
    return h.hexdigest()


def dynamic_placeholders(reason: str = "this task's options change with every request (dynamic options)"):
    """The calibration and head records of a dynamic task: present and not applied, so no reader needs a special case"""
    return (
        {"format": calibration.FORMAT, "applied": False, "reason": reason},
        {"format": intent_head.FORMAT, "applied": False, "reason": reason},
    )


# the parts of a task's fast-table record that are not its fit: where and how fast it was timed, what the monitor
# compares sampled answers with, and whether a replica suspended it
FAST_TABLE_VOLATILE = ("timing", "agreement", "suspended")


def _pack(a, dtype=np.float32):
    a = np.ascontiguousarray(np.asarray(a, dtype=dtype))
    return {"dtype": np.dtype(dtype).name, "shape": list(a.shape), "b64": base64.b64encode(a.tobytes()).decode()}


def _unpack(d):
    return (
        np.frombuffer(base64.b64decode(d["b64"]), dtype=np.dtype(d.get("dtype", "float32"))).reshape(d["shape"]).copy()
    )


def head_v2_reason(q, options, head) -> str | None:
    """Why a task of question `q` (options `options`, intent head record `head`) gets no residual head, or None when it
    can. The reasons name the tested scope, so a record outside it says so."""
    if q.type != "choice":
        return f"the residual head is tested on fixed-option choice questions ({residual_head.SCOPE}); not on {q.type}"
    if len(options) < residual_head.MIN_OPTIONS:
        return f"the residual head is fitted for questions of at least {residual_head.MIN_OPTIONS} options"
    if residual_head.positional_options(options, [q.criteria[k] for k in options]):
        return (
            "the options are positional letters or numbers with no content of their own (the question lists them): "
            "the task keeps the base answer, as a head fitted on answer slots made such tasks worse"
        )
    if (head or {}).get("applied"):
        return "the intent head serves this task"
    return None


def image_head_v2_reason(q, options, head) -> str | None:
    """`head_v2_reason` for an image task: a yes/no question is in scope as well (measured on images, not on text);
    a choice question follows the text rule (three or more options with contents of their own)."""
    if q.type == "noul":
        return None
    return head_v2_reason(q, options, head)


def head_v2_base(probs, prior, temperature) -> np.ndarray:
    """The distributions a task serves without the residual head, for its examples' plain readouts `probs`: its
    calibration where it is applied, else the question's temperature."""
    out = []
    for p in probs:
        if prior.get("applied"):
            out.append(calibration.apply_task_prior(log_probs(p), prior, temperature))
        else:
            out.append(apply_temperature(p, temperature))
    return np.asarray(out, dtype=np.float64)


def fit_head_v2(
    q0,
    options,
    labels,
    pairs,
    probs,
    prior,
    temperature,
    head,
    n_request,
    state_fn,
    scope,
    fingerprint="",
    task_id="",
    reason_fn=None,
):
    """(record, state means) of a registration's residual head: fitted for a choice question in scope, whose intent head
    does not serve, from more than `residual_head.WEIGHT_FLOOR` labelled examples; otherwise a record that is not
    applied and says why. The state means are the examples' (None when they were not read). `reason_fn`: the scope
    rule (`head_v2_reason`, or an image task's `image_head_v2_reason`)."""
    base = {"fingerprint": fingerprint, "task_id": task_id, "K": len(options)}
    why = scope or (reason_fn or head_v2_reason)(q0, options, head)
    if why is None and state_fn is None:
        why = "this server reads no state mean (the residual head's input)"
    if why is not None:
        return residual_head.off(why, **base), None
    if residual_head.weight(n_request) <= 0.0 or len(labels) < residual_head.MIN_EXAMPLES:
        rec = residual_head.fit_residual_head(
            np.zeros((len(labels), 1)), np.full((len(labels), len(options)), 1.0 / len(options)),
            labels, options, n_request, fingerprint, task_id,
        )  # fmt: skip
        return rec, None
    means = state_fn(pairs)
    if any(m is None for m in means):
        n = sum(m is None for m in means)
        return residual_head.off(
            f"the state of {n} labelled example(s) was not found in its prompt: the base answer serves", **base
        ), None
    X = np.asarray(means, dtype=np.float64)
    rec = residual_head.fit_residual_head(
        X, head_v2_base(probs, prior, temperature), labels, options, n_request, fingerprint, task_id
    )
    rec["inputs_sha256"] = residual_head.inputs_digest(X)
    return rec, X


class TaskStore:
    """Registered tasks keyed by `task_key`; each holds its calibration prior and its head record.

    `fingerprint`: the one a task is fitted under on this server, for its own layout. `layouts`: {layout: fingerprint}
    for every layout a request may ask for (decisio.serve.layout); inside `layout.using(L)` the store's fingerprint is
    L's, so a task is registered under the layout in effect and applies to the requests of that layout only. Without
    `layouts` the store has the one fingerprint (a library's or a test's store)."""

    def __init__(self, fingerprint: str, layouts: dict | None = None):
        self._fingerprint = fingerprint
        self.layouts = dict(layouts or {})
        self.by_key: dict[str, dict] = {}
        self.monitors: dict[str, MixMonitor] = {}  # the answer-mix window of each certified task, by task id
        # a task with a fast table also has the monitor of decisio's own answers, for the requests it answers without
        # the table (the table off): their mix and confidences are not the combined stream's
        self.monitors_alone: dict[str, MixMonitor] = {}
        # where tasks are kept across restarts (decisio.serve.task_backends); None: in memory only. A task is written
        # before it is stored in memory and removed from the backend before it is dropped, so a write that fails leaves
        # the store as it was and the caller learns it (TaskPersistError)
        self.backend = None
        # a task that took another id's slot in memory and is not written yet (`put(..., persist=False)`): the task
        # it replaced, whose record `persist_task` removes once the new one is written and `rollback` puts back
        self._displaced: dict[str, dict] = {}
        # saved records that a newer record of the same slot shadowed at load (a store written before a replaced
        # task's record was removed): id -> the id serving the slot; not served, and DELETE removes their records
        self.superseded: dict[str, str] = {}
        # one writer at a time: a registration's put and write, a removal, and a rewrite of a stored task's record
        # (`persist_if_current`), so a rewrite never brings back a record another write just replaced or removed
        self._write_lock = threading.RLock()
        self._recertifying: set[str] = set()
        # the image stack's facts (budget, image temperature scale, vision weights) on a server whose own engine reads
        # images; None: no image task is fitted or applied here
        self.image_facts: dict | None = None

    @property
    def fingerprint(self) -> str:
        """The fingerprint a task is fitted, and looked up, under: the layout in effect's, else the server's own."""
        return self.layouts.get(layout.current(), self._fingerprint)

    @fingerprint.setter
    def fingerprint(self, value: str) -> None:
        self._fingerprint = value

    @property
    def image_fingerprint(self) -> str | None:
        """The fingerprint an image task is fitted, and looked up, under: the layout in effect's with the image stack's
        facts (`image_fingerprint`); None on a server whose own engine reads no images."""
        return None if self.image_facts is None else image_fingerprint(self.fingerprint, self.image_facts)

    def set_image_facts(self, facts: dict | None) -> None:
        """Set the image stack's facts (a server whose own engine reads images), and keep every image task loaded
        before they were known in its slot under them."""
        with self._write_lock:
            self.image_facts = None if facts is None else dict(facts)
            moved = [(k, t) for k, t in self.by_key.items() if route_of(t) == IMAGE_ROUTE and self.slot(t) != k]
            for k, t in moved:
                del self.by_key[k]
            for _, t in moved:
                self.by_key.setdefault(self.slot(t), t)

    def fingerprint_of(self, route: str) -> str | None:
        """The fingerprint of the layout in effect for the requests of `route` ("text" or "image")."""
        return self.image_fingerprint if route == IMAGE_ROUTE else self.fingerprint

    def _route_fp(self, fp: str, task) -> str | None:
        if route_of(task) != IMAGE_ROUTE:
            return fp
        return None if self.image_facts is None else image_fingerprint(fp, self.image_facts)

    def layout_of(self, task) -> str | None:
        """The layout task was fitted under, among the ones this server serves; None for a task of another model or
        rendering, or for every task of a store without `layouts`. An image task's layout is the one whose fingerprint,
        with this server's image facts, is the task's."""
        fp = task.get("fingerprint") if isinstance(task, dict) else None
        return next((name for name, f in self.layouts.items() if same_fingerprint(fp, self._route_fp(f, task))), None)

    def applies(self, task) -> bool:
        """Whether the task applies to this server, to the requests of one of its layouts (an image task: to its
        image requests)."""
        fp = task.get("fingerprint") if isinstance(task, dict) else None
        own = self._route_fp(self._fingerprint, task)
        return (own is not None and same_fingerprint(fp, own)) or self.layout_of(task) is not None

    def _own_layout(self) -> str | None:
        return next((name for name, f in self.layouts.items() if same_fingerprint(self._fingerprint, f)), None)

    def slot_of(self, key, task_layout: str | None, context: str | None = None) -> str:
        """Where a task of question `key` fitted under `task_layout` with the context of sha256 `context` is kept in
        `by_key`: its key for the server's own layout (and for a task of no layout this server serves), `key@layout`
        for the other one; `key~<context sha256>` (and `key~<sha256>@layout`) for a task with a context. The same
        question fitted under each layout, or with each context, is two tasks, and neither replaces the other."""
        base = f"{key}~{context}" if context else key
        return base if task_layout is None or task_layout == self._own_layout() else f"{base}@{task_layout}"

    def slot(self, task) -> str:
        return self.slot_of(task["key"], self.layout_of(task), context_sha(task))

    def matches(self, key, route: str = "text") -> list:
        """Every task of question `key` that applies to the requests of the layout in effect (of `route`): one per
        context."""
        fp = self.fingerprint_of(route)
        if fp is None:
            return []
        return [t for t in self.of_question(key) if route_of(t) == route and same_fingerprint(t["fingerprint"], fp)]

    def lookup(self, key, route: str = "text"):
        """The task of question `key` that a request naming no task gets under the layout in effect, or None: the one
        task that asks it; of several (the question registered with different contexts), the one without a context,
        which is what such a request got before contexts existed. Several with a context and none without: no task can
        be chosen for the request (TaskSelectionError, a 422 that asks for `"task"`)."""
        found = self.matches(key, route)
        if len(found) <= 1:
            return found[0] if found else None
        plain = [t for t in found if not context_sha(t)]
        if plain:
            return plain[0]
        raise TaskSelectionError(
            f"the tasks {sorted(t['id'] for t in found)} all ask this question, each with its own context; name the "
            'one this request is for with "task": "<id>"'
        )

    def by_id(self, task_id):
        """The stored task of this id, or None."""
        return next((t for t in self.by_key.values() if t["id"] == task_id), None)

    def of_question(self, key) -> list:
        """Every task kept for the question `key`, whatever it was fitted under or with: the one at its key first."""
        return [t for k, t in self.by_key.items() if k == key or k.startswith((key + "@", key + "~"))]

    def register(
        self,
        task_id,
        examples,
        score_fn,
        hidden_fn=None,
        key_fn=None,
        commit=True,
        context=None,
        temperature=1.0,
        head_reader=None,
        n_request=None,
        large_types=(),
        label_settings=None,
        state_fn=None,
        head_v2_scope=None,
        fingerprint=None,
    ):
        """examples: [(wire question, state, gold)], all of one task; score_fn([(state, q)]) -> served label
        probabilities per example; hidden_fn([(state, q)]) -> [(lp, h)] from the hidden-state engine, or None when the
        server has none. Returns the stored task (`commit=False`: the fitted task, not yet stored: the caller adds a
        certificate and calls `put`, and a failure leaves the previous task in place). `context`: the task's
        `context_record`, stored with it; the two functions read each state with it (the caller's concern).
        `temperature`: the one the question is served at without a task; the calibration is fitted at it.
        `head_reader`: the hidden-state reader the head is fitted on ("tap" for decisio.vllm_plugin.tap), stored in the
        head record as `reader`; a tap server does not apply a head fitted on another reader's reads.
        `n_request`: how many labelled examples the registration request gave, before a certificate's held-out split
        (`len(examples)` when absent). `large_types`: the questions (the base's `large_calibration_types`,
        `calibration.in_large_scope`) whose calibration, from `calibration.min_examples_for_fit(K)` of them, is the
        temperature and bias fitted together (`calibration.fit_large_prior`); every other task keeps the gated bias.
        `label_settings`: the task's label settings and secrets ({"settings", "secret"}, decisio.serve.labels),
        stored with it, or None: the task logs nothing.
        `state_fn`: per [(state, q)], the layer-36 state means the residual head is fitted on (None for an example
        whose state span was not found), or None when this server reads none. `head_v2_scope`: why this server cannot
        serve the residual head (not the tested base, no state mean in its engine), or None when it can.
        `fingerprint`: the one the task is fitted under (an image task's, `image_fingerprint`); the layout in effect's
        when absent."""
        fingerprint = self.fingerprint if fingerprint is None else fingerprint
        if not examples:
            raise ValueError("no examples")
        key_fn = key_fn or (lambda q: task_key(q, _render))  # the server passes its rendering's key
        keys = {key_fn(q) for q, _, _ in examples}
        if len(keys) != 1:
            raise ValueError("the examples must share one question: the same type and option list in the same order")
        q0 = examples[0][0]
        options = answer_keys(q0)
        labels = [gold_index(q, g) for q, _, g in examples]
        pairs = [(s, q) for q, s, _ in examples]
        probs = [np.asarray(p, dtype=np.float64) for p in score_fn(pairs)]
        lps = [log_probs(p) for p in probs]
        n_request = len(examples) if n_request is None else int(n_request)
        args = {"fingerprint": fingerprint, "task_id": task_id, "K": len(options), "temperature": temperature}
        if calibration.in_large_scope(
            large_types, q0.type, len(options)
        ) and n_request >= calibration.min_examples_for_fit(len(options)):
            prior = calibration.fit_large_prior(lps, labels, n_request=n_request, **args)
        else:
            prior = calibration.fit_task_prior(lps, labels, **args)
        prior = {**prior, "inputs_sha256": inputs_digest(lps)}
        counts = np.bincount(labels, minlength=len(options))
        if hidden_fn is None:
            head = {
                "format": intent_head.FORMAT,
                "applied": False,
                "K": len(options),
                "options": options,
                "options_sha256": intent_head.options_digest(options),
                "reason": "this server reads no hidden state (--model-class text-only or view, or --one-engine)",
            }
            readout = None
        elif q0.type not in HEAD_TYPES:
            head = {
                "format": intent_head.FORMAT,
                "applied": False,
                "K": len(options),
                "options": options,
                "options_sha256": intent_head.options_digest(options),
                "reason": SCORE_HEAD_REASON,
            }
            readout = None
        elif len(options) < MIN_OPTIONS_FOR_HEAD:
            head = {
                "format": intent_head.FORMAT,
                "applied": False,
                "K": len(options),
                "options": options,
                "options_sha256": intent_head.options_digest(options),
                "reason": f"the head is fitted for questions of at least {MIN_OPTIONS_FOR_HEAD} options "
                f"(intent sets); this one has {len(options)}: calibration only",
            }
            readout = None
        elif counts.min() < intent_head.MIN_PER_OPTION:
            head = {
                "format": intent_head.FORMAT,
                "applied": False,
                "K": len(options),
                "options": options,
                "options_sha256": intent_head.options_digest(options),
                "min_per_option": int(counts.min()),
                "reason": intent_head.floor_reason(counts, options),
                "short_options": [n for n, _ in intent_head.short_options(counts, options)],
            }
            readout = None
        else:
            readout = hidden_fn(pairs)
            head = intent_head.fit_intent_head(
                [lp for lp, _ in readout],
                [h for _, h in readout],
                labels,
                options,
                fingerprint=fingerprint,
                task_id=task_id,
            )
            head = {
                **head,
                "inputs_sha256": inputs_digest([lp for lp, _ in readout], [h for _, h in readout]),
                **({"reader": head_reader} if head_reader else {}),
            }
        head_v2, state_means = fit_head_v2(
            q0,
            options,
            labels,
            pairs,
            probs,
            prior,
            temperature,
            head,
            n_request,
            state_fn,
            head_v2_scope,
            fingerprint=fingerprint,
            task_id=task_id,
        )
        task = {
            "format": FORMAT,
            "id": task_id,
            "key": keys.pop(),
            "type": q0.type,
            "options": options,
            "fingerprint": fingerprint,
            "calibration": prior,
            "head": head,
            "head_v2": head_v2,
            "n_examples": len(examples),
            "n_request": n_request,
            "per_option_min": int(counts.min()),
        }
        if context is not None:
            task["context"] = context
        # a task registered with "header_questions": its list, read by every read of its questions (`hq.for_task`)
        task.update(hq.task_record())
        if label_settings is not None:
            task["labels"] = label_settings
        if (
            label_settings is not None
            and prior.get("method") == calibration.C_METHOD
            and not (head_applies(task) or head_v2_applies(task))
        ):
            task["calibration_examples"] = {"probabilities": np.asarray(probs).tolist(), "answers": labels}
        if commit:
            self.put(task)
        return task, {"lps": lps, "labels": labels, "readout": readout, "state_means": state_means}

    def put(self, task, persist: bool = True) -> None:
        with self._write_lock:
            self._put(task, persist)

    def _put(self, task, persist: bool) -> None:
        """Store a task, replacing the task of the same id whatever its list; start its monitor when it has a
        baseline. With a backend the task is written first (`persist=False`: the caller writes it with `persist_task`
        once it has finished with the record, and rolls back with `rollback` if that fails)."""
        if task.get("certificate"):  # the certificate names the fit it was made for; recomputed here, never trusted
            task["fit_sha256"] = fit_digest(task)
        if task.get("context") is not None:
            task["format"] = CONTEXT_FORMAT
        slot = self.slot(task)
        # another id in this slot (the same question, layout and context) is replaced: its saved record goes too, after
        # the new one is written, so a restart cannot bring it back in place of the task registered last
        displaced = self.by_key.get(slot)
        if displaced is not None and displaced["id"] == task["id"]:
            displaced = None
        # a task of another stack (another model or rendering) maps to this slot too, and is kept for the servers of
        # that stack (a shared store of several stacks): it leaves memory here, its record stays
        if displaced is not None and not self.applies(displaced):
            displaced = None
        if persist:
            self.persist_task(task, displaced=displaced)
        elif displaced is not None:
            self._displaced[task["id"]] = displaced
        # the new record goes in before the old one goes out, so a reader never finds the task missing (a replica
        # applying another replica's version while it serves)
        old = [k for k, t in self.by_key.items() if t["id"] == task["id"] and k != slot]
        self.by_key[slot] = task
        for k in old:
            self.by_key.pop(k, None)
        if displaced is not None:
            self.monitors.pop(displaced["id"], None)
            self.monitors_alone.pop(displaced["id"], None)
        self.superseded.pop(task["id"], None)
        self.monitors.pop(task["id"], None)
        self.monitors_alone.pop(task["id"], None)
        if task.get("monitor"):
            self.monitors[task["id"]] = MixMonitor(task["monitor"])
        if task.get("monitor_alone"):
            self.monitors_alone[task["id"]] = MixMonitor(task["monitor_alone"])

    def persist_task(self, task, displaced=None) -> None:
        """Write the task's record to the backend, if there is one, then remove the record of the task it replaced in
        its slot (`displaced`, or the one `put(..., persist=False)` noted). Raises TaskPersistError when the task's own
        record cannot be written; a replaced record that cannot be removed is logged and left, and the next start
        serves the most recently written record of the slot all the same."""
        with self._write_lock:
            if displaced is None:
                displaced = self._displaced.get(task["id"])
            if self.backend is not None:
                self.backend.save("readout", self.public(task, full=True))
            self._displaced.pop(task["id"], None)
            if self.backend is not None and displaced is not None:
                self._remove_replaced(task, displaced)

    def persist_if_current(self, task) -> bool:
        """Write a stored task's record again (a fast table's suspension), only if `task` is still the object the store
        holds for its id: a write that replaced or removed it since must not be undone by this one. False when it was
        not written for that reason."""
        with self._write_lock:
            if self.snapshot(task["id"]) is not task:
                return False
            self.persist_task(task)
            return True

    def stage_recertification(self, previous, new) -> None:
        """Stage a certificate for its serving check, if its source fit is still current."""
        with self._write_lock:
            if self.by_key.get(self.slot(previous)) is not previous:
                raise ValueError("the task changed while it was being certified; try again")
            self._put(new, persist=False)
            self._recertifying.add(new["id"])

    def finish_recertification(self, task_id: str) -> None:
        with self._write_lock:
            self._recertifying.discard(task_id)

    def replace_calibration(self, task, state: dict, calibration: dict | None, record_inputs) -> bool:
        """Publish one background fit while the task is still current, with durability before activation."""
        with self._write_lock:
            slot = self.slot(task)
            if self.by_key.get(slot) is not task or task["id"] in self._recertifying:
                return False
            if not record_inputs():
                return False
            new = {**task, "calibration_learning": state}
            if calibration is not None:
                new["calibration"] = calibration
                if new.get("certificate"):
                    new["fit_sha256"] = fit_digest(new)
            save_background = getattr(self.backend, "save_background", None)
            if save_background is None:
                self.persist_task(new)
            elif not save_background("readout", self.public(new, full=True)):
                return False
            self.by_key[slot] = new
            return True

    def _remove_replaced(self, task, displaced) -> None:
        """Remove the saved record of the task `task` replaced in its slot. A shared store removes it only if it is
        not newer than `task`'s own record (`delete_replaced`), without the caller's write intent, which names `task`'s
        version and not the replaced task's. A removal that fails is logged, and the record is noted as superseded, so
        that removing `task` later removes it too (and a restart serves `task`, the more recently written)."""
        try:
            remove = getattr(self.backend, "delete_replaced", None)
            if remove is not None:
                remove("readout", displaced["id"], task["id"])
            else:
                self.backend.delete("readout", displaced["id"])
        except Exception as e:  # noqa: BLE001  (the new task is saved; a leftover record loses to it at load)
            self.superseded[displaced["id"]] = task["id"]
            log.warning(
                "task %r replaced task %r in its slot, and %r's saved record could not be removed (%s); the next "
                "start serves %r, the more recently written",
                task["id"],
                displaced["id"],
                displaced["id"],
                e,
                task["id"],
            )

    def snapshot(self, task_id):
        """The stored task of this id (or None), for `rollback`."""
        return next((t for t in self.by_key.values() if t["id"] == task_id), None)

    def rollback(self, task_id, previous) -> None:
        """Put memory back as it was before a `put(..., persist=False)` whose write failed, the task it replaced in
        its slot included."""
        with self._write_lock:
            self._rollback(task_id, previous)

    def _rollback(self, task_id, previous) -> None:
        displaced = self._displaced.pop(task_id, None)
        self._drop(task_id)
        if displaced is not None:
            self.by_key[self.slot(displaced)] = displaced
            if displaced.get("monitor"):
                self.monitors[displaced["id"]] = MixMonitor(displaced["monitor"])
            if displaced.get("monitor_alone"):
                self.monitors_alone[displaced["id"]] = MixMonitor(displaced["monitor_alone"])
        if previous is not None:
            self.by_key[self.slot(previous)] = previous
            if previous.get("monitor"):
                self.monitors[task_id] = MixMonitor(previous["monitor"])
            if previous.get("monitor_alone"):
                self.monitors_alone[task_id] = MixMonitor(previous["monitor_alone"])

    def _drop(self, task_id) -> bool:
        keys = [k for k, t in self.by_key.items() if t["id"] == task_id]
        for k in keys:
            del self.by_key[k]
        self.monitors.pop(task_id, None)
        self.monitors_alone.pop(task_id, None)
        return bool(keys)

    def remove(self, task_id, persist: bool = True) -> bool:
        """Remove the task (and its saved record, first). False when there is no such task. A record shadowed at load
        (`superseded`) is not served, and removing it removes its saved record. Removing the task that serves a slot
        removes the records it superseded too, first: otherwise a restart would serve one of them in its place."""
        with self._write_lock:
            return self._remove(task_id, persist)

    def _remove(self, task_id, persist: bool) -> bool:
        if task_id in self.superseded and not any(t["id"] == task_id for t in self.by_key.values()):
            if persist and self.backend is not None:
                self.backend.delete("readout", task_id)
            del self.superseded[task_id]
            return True
        if not any(t["id"] == task_id for t in self.by_key.values()):
            return False
        for shadowed in [s for s, by in self.superseded.items() if by == task_id]:
            if persist and self.backend is not None:
                self.backend.delete("readout", shadowed)
            del self.superseded[shadowed]
        if persist and self.backend is not None:
            self.backend.delete("readout", task_id)
        return self._drop(task_id)

    # ---- persistence: JSON with the head's arrays as base64 float32 ---------------------------------------------

    @staticmethod
    def public(task, full=False):
        head = dict(task["head"])
        if head.get("applied") and not head_applies(task):  # a score task's head from before: shown as not served
            head = {**head, "applied": False, "reason": SCORE_HEAD_REASON + " (a head kept from before is not applied)"}
        for k in ("A", "c"):
            if k in head:
                head[k] = _pack(head[k]) if full else {"shape": list(np.asarray(head[k]).shape)}
        out = {**task, "head": head}
        if task.get("head_v2"):
            head_v2 = dict(task["head_v2"])
            for k in ("A", "c"):
                if k in head_v2:
                    head_v2[k] = (
                        _pack(head_v2[k], np.float64) if full else {"shape": list(np.asarray(head_v2[k]).shape)}
                    )
            out["head_v2"] = head_v2
        dyn = task.get("dynamic")
        if dyn and not full and "prior" in dyn:  # the listing says how big the prior is; the export holds the table
            out["dynamic"] = {**dyn, "prior": {"options": len(dyn["prior"])}}
        if task.get("fast_table") and not full:
            ft = dict(task["fast_table"])
            for k in ("coef", "intercept"):
                if isinstance(ft.get(k), dict) and "b64" in ft[k]:
                    ft[k] = {"shape": ft[k]["shape"]}
            out["fast_table"] = ft
        if task.get("context") and not full:  # the listing says how long the context is and its digest, never its text
            out["context"] = {k: v for k, v in task["context"].items() if k != "text"}
        if not full:
            out.pop("calibration_examples", None)
            out.pop("calibration_learning", None)
            out.pop("registration_report", None)
        if task.get("labels") and not full:  # the listing names the settings, never the label secrets
            out["labels"] = {"settings": task["labels"]["settings"]}
        private = ("labels_needed_sample", "traffic_forecast_excluded")
        if not full and (monitor := task.get("monitor")) and any(key in monitor for key in private):
            out["monitor"] = {k: value for k, value in monitor.items() if k not in private}
        cert = task.get("certificate")
        if cert and not full:  # the held-in digests are for re-certification; the listing says how many there are
            split = dict(cert["split"])
            split["fit_digests"] = len(split.get("fit_digests", []))
            out["certificate"] = {**cert, "split": split}
        return out

    def load(self, tasks, persist: bool = True):
        """Load task records as `public(task, full=True)` writes them; records written before the rename (the `rlcd-*/1`
        formats) load unchanged; a task with a context has CONTEXT_FORMAT, and only it. A record of another kind is
        refused before anything is stored. With a backend they are saved as they load (`persist=False`: they came from
        it); one that cannot be saved stops the load, the ones before it stay loaded and saved."""
        for t in tasks:
            what = f"task {t.get('id')!r}" if isinstance(t, dict) else "task"
            has_context = isinstance(t, dict) and t.get("context") is not None
            got = t.get("format") if isinstance(t, dict) else None
            if has_context and got != CONTEXT_FORMAT:
                raise ValueError(f"{what}: a task with a context has the format {CONTEXT_FORMAT!r}, not {got!r}")
            if not has_context and got == CONTEXT_FORMAT:
                raise ValueError(f"{what}: the format {CONTEXT_FORMAT!r} is a task with a context, and it has none")
            if not has_context:
                check_format(t, "task", what)
            check_format(t.get("calibration"), "task-prior", f"{what}, calibration")
            check_format(t.get("head"), "intent-head", f"{what}, head")
            if t.get("head_v2") is not None:
                check_format(t["head_v2"], "residual-head", f"{what}, head_v2")
            if t.get("dynamic") is not None:
                check_format(t["dynamic"], "dynamic", f"{what}, dynamic")
                if t["dynamic"].get("applied") and not isinstance(t["dynamic"].get("prior"), dict):
                    raise ValueError(f"task {t['id']!r}: a re-ranker without its prior table (export with ?full=1)")
            if t.get("certificate") is not None:
                check_format(t["certificate"], "certificate", f"{what}, certificate")
            if t.get("fast_table") is not None:
                check_format(t["fast_table"], "fast-table", f"{what}, fast_table")
                if not isinstance(t["fast_table"].get("coef"), dict):
                    raise ValueError(f"task {t['id']!r}: a fast table without its arrays (export with ?full=1)")
                check_table_settings(t["fast_table"], f"task {t['id']!r}, fast_table")
            learn_req = (t.get("learn") or {}).get("request") if isinstance(t.get("learn"), dict) else None
            if isinstance(learn_req, dict) and learn_req.get("min_saving") is not None:
                check_table_settings({"min_saving": learn_req["min_saving"]}, f"task {t['id']!r}, learn.request")
            if t.get("context") is not None:
                ctx = t["context"]
                if not isinstance(ctx, dict) or not isinstance(ctx.get("text"), str):
                    raise ValueError(f"task {t['id']!r}: a context without its text (export with ?full=1)")
                if context_record(ctx["text"])["sha256"] != ctx.get("sha256"):
                    raise ValueError(f"task {t['id']!r}: the context's sha256 is not its text's")
        for t in tasks:
            head = dict(t["head"])
            for k in ("A", "c"):
                if isinstance(head.get(k), dict) and "b64" in head[k]:
                    head[k] = _unpack(head[k])
            if head.get("applied") and not all(isinstance(head.get(k), np.ndarray) for k in ("A", "c")):
                raise ValueError(f"task {t['id']!r}: an applied head without its arrays (export with ?full=1)")
            task = {**t, "head": head}
            if t.get("head_v2") is not None:
                head_v2 = dict(t["head_v2"])
                for k in ("A", "c"):
                    if isinstance(head_v2.get(k), dict) and "b64" in head_v2[k]:
                        head_v2[k] = _unpack(head_v2[k])
                if head_v2.get("applied") and not all(isinstance(head_v2.get(k), np.ndarray) for k in ("A", "c")):
                    raise ValueError(f"task {t['id']!r}: an applied head_v2 without its arrays (export with ?full=1)")
                task["head_v2"] = head_v2
            task.pop("fit_sha256", None)  # recomputed in `put` from what was loaded
            self.put(task, persist=persist)
            if not persist:  # loaded from where it is saved: nothing to remove later, nothing to roll back to
                self._displaced.pop(task["id"], None)


def _render(x):
    from decisio.serve.systemone import render_text

    return render_text(x)
