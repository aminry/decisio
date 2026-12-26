# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""The residual head: a linear correction to what a task serves, fitted per task on the mean of a middle layer's states
over the state's tokens (the tap's `state_mean`, decisio.vllm_plugin.tap), for fixed-option choice questions that the
intent head (decisio.readout.intent_head) does not serve.

Where the intent head applies (at least 10 options, 2 or more labelled examples of each, its cross-validation passing)
the task serves it, unchanged. Everywhere else a task serves its calibration (or the temperature alone) and, when this
head is fitted and kept, a correction on top of that:

    base = log of the distribution the task serves without the head      (n x K, the head's offset)
    logits = base + alpha * (W f(x) + b)                                  f: standardise, project on the top directions
    p = softmax(logits), no temperature

x is the layer-36 state mean of the examples' states. The linear fit is the intent head's (`intent_head.fit_linear`,
the same cross-validated penalty among LAMS and "no head"); alpha, in [0, 2], is fitted on that fit's out-of-fold
residuals, then multiplied by a ramp of the number of labelled examples the request gave,

    weight(n) = clip((n - 50) / 150, 0, 1)

so the head is off up to 50 examples, partly on from 51, and at full weight from 200.

The head is off (the task serves exactly what it served before, bit for bit) when it is out of its tested scope, when n
is at most 50, when the cross-validation prefers no head, and when alpha times the weight is 0. Tested scope: Gemma 4
12B, fixed-option choice questions of three or more options whose options have contents of their own. Options that are
positional letters or numbers with nothing else (the question text lists the options, the labels are A, B, C, D) keep
the base answer: `positional_options` is the one definition of that case, and a head learns only the answer slots there.

    rec = fit_residual_head(X, base_p, labels, options, n_request=n, ...)      # at registration
    p = apply_residual_head(p_base, x, rec, options)                           # at serving
"""

from __future__ import annotations

import hashlib
import re

import numpy as np

from decisio.names import record_format
from decisio.readout import intent_head

FORMAT = record_format("residual-head")
LAYER = 36  # the tapped layer whose state mean is the head's input
BASES = frozenset({"gemma-4-12b", "gemma-4-12b-fp8"})  # the bases the head is measured on (docs/tasks.md)
MIN_OPTIONS = 3  # a two-option choice question is not served by this head
MIN_EXAMPLES = 2  # labelled examples in the fit
WEIGHT_FLOOR = 50  # no head at this many labelled examples or fewer
WEIGHT_RAMP = 150  # full weight from WEIGHT_FLOOR + WEIGHT_RAMP examples
ALPHA_RANGE = (0.0, 2.0)
EPS = 1e-12  # the probability floor of the offset's log
FILLER_WORDS = frozenset({"option", "choice", "answer", "letter"})
SCOPE = (
    "Gemma 4 12B, fixed-option choice questions of three or more options with options that have contents of their own"
)


def weight(n_request: int) -> float:
    """The ramp of the number of labelled examples the task's request gave: 0 up to 50, 1 from 200."""
    return float(np.clip((n_request - WEIGHT_FLOOR) / WEIGHT_RAMP, 0.0, 1.0))


def positional_options(keys, descriptions=None) -> bool:
    """Whether a question's options are positional: every option's key is a single letter or digit, and every option's
    description, once lower-cased and without the key, the words option, choice, answer and letter, and punctuation, is
    empty (a missing description is empty). The options are then in the question's text and the labels are slots, A to
    D; a head fitted on them learns which slot to trust (it cost log loss on every such task measured), so such a task
    keeps the base answer."""
    keys = [str(k) for k in keys]
    descriptions = [None] * len(keys) if descriptions is None else list(descriptions)
    if not keys or len(descriptions) != len(keys):
        return False
    for key, desc in zip(keys, descriptions):
        if len(key) != 1 or not key.isalnum():
            return False
        words = re.findall(r"[^\W_]+", str(desc or "").lower())
        if any(w != key.lower() and w not in FILLER_WORDS for w in words):
            return False
    return True


def _softmax(S):
    S = S - S.max(axis=-1, keepdims=True)
    e = np.exp(S)
    return e / e.sum(axis=-1, keepdims=True)


def _log_loss(S, y):
    S = S - S.max(1, keepdims=True)
    return float(np.mean(np.log(np.exp(S).sum(1)) - S[np.arange(len(y)), y]))


def offset(P):
    """The head's offset: the log of the served distribution(s) P, floored at EPS."""
    return np.log(np.clip(np.asarray(P, dtype=np.float64), EPS, 1.0))


def off(reason: str, **fields) -> dict:
    """A record that says the head is not applied, and why."""
    return {"format": FORMAT, "applied": False, "layer": LAYER, **fields, "reason": reason}


def fit_residual_head(X, base_p, labels, options, n_request, fingerprint="", task_id="", seed=0) -> dict:
    """The stored head for one task. `X`: per fit example, the layer-36 state mean; `base_p`: per fit example, the
    distribution the task serves without the head (its calibration or the temperature alone), K columns in option
    order; `labels`: the gold option index; `n_request`: the labelled examples the request gave (before any held-out
    split), which sets the ramp. Returns a record whose `applied` says whether serving uses it; A (d x K) and c (K) are
    float64 arrays when it does, with the logits' correction `alpha * (x @ A + c)` and `alpha` already ramped."""
    from scipy.optimize import minimize

    y = np.asarray(labels)
    K = len(options)
    X = np.asarray(X, dtype=np.float64)
    base = offset(base_p)
    w = weight(n_request)
    rec = {
        "format": FORMAT,
        "task_id": task_id,
        "fingerprint": fingerprint,
        "layer": LAYER,
        "reader": "tap",
        "K": K,
        "options": list(options),
        "options_sha256": intent_head.options_digest(options),
        "n_examples": int(len(y)),
        "n_request": int(n_request),
        "weight": w,
        "applied": False,
    }
    if w <= 0.0:
        return {
            **rec,
            "reason": f"{n_request} labelled examples: the head needs more than {WEIGHT_FLOOR} (full weight from "
            f"{WEIGHT_FLOOR + WEIGHT_RAMP})",
        }
    if len(y) < MIN_EXAMPLES:
        return {**rec, "reason": f"{len(y)} labelled examples in the fit: the head needs at least {MIN_EXAMPLES}"}
    _, meta = intent_head.fit_linear(X, base, y, K, offset=True, seed=seed)
    rec["cv_logloss"] = {str(k): round(v, 5) for k, v in meta["cv"].items()}
    if meta["lambda"] is None:
        return {**rec, "reason": "cross-validation on the labelled examples prefers the base answer"}
    oof, oy = meta["oof"], meta["oof_y"]
    if len(oy) != len(y):  # a fold with no example: the out-of-fold scores do not cover the fit
        return {**rec, "reason": "the cross-validation left an example out of every fold: the base answer serves"}
    res = oof - base
    r = minimize(lambda a: _log_loss(base + a[0] * res, oy), [1.0], method="L-BFGS-B", bounds=[ALPHA_RANGE])
    alpha = float(r.x[0])
    rec["lambda"] = meta["lambda"]
    rec["alpha_fitted"] = alpha
    if alpha * w <= 0.0:
        return {**rec, "reason": "the fitted correction's weight is 0: the base answer serves"}
    (mu, sd, V), W, b = meta["params"]
    VW = V @ W.T  # d x K
    return {
        **rec,
        "alpha": alpha * w,
        "applied": True,
        "reason": "cross-validated gain",
        "A": (VW / sd[:, None]).astype(np.float64),
        "c": (b - (mu / sd) @ VW).astype(np.float64),
    }


def apply_residual_head(p, x, rec, options):
    """Serving: the distribution over the options for one question, from the distribution the task serves without the
    head (`p`) and the question's state mean `x`: softmax(log p + alpha * (x @ A + c)). `p` itself when the head is off,
    was fitted on another option list, or has no state mean to read (`x` None)."""
    p = np.asarray(p, dtype=np.float64)
    if (
        x is None
        or not rec
        or not rec.get("applied")
        or rec["options_sha256"] != intent_head.options_digest(options)
        or len(p) != rec["K"]
    ):
        return p
    s = offset(p) + float(rec["alpha"]) * (np.asarray(x, dtype=np.float64) @ rec["A"] + rec["c"])
    return _softmax(s)


def inputs_digest(X) -> str:
    """A digest of the state means a registration read, as float64 bytes."""
    a = np.ascontiguousarray(np.asarray(X, dtype=np.float64))
    h = hashlib.sha256()
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()
