# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""The residual head (`decisio.readout.residual_head`): a correction on the layer-36 state mean for fixed-option choice
tasks that the intent head does not serve, on Gemma 4 12B, with the base answer kept where it is off.

R1  the ramp: 0 up to 50 labelled examples, 0.5 at 125, 1 from 200; the served alpha is the fitted one times it
R2  off (n at most 50, or too few examples): the served distribution is the base's, bit for bit
R3  the head is the offline experiment's arm: softmax(base + alpha * (f(X, base) - base)), f the intent head's fit
R4  the cross-validation declines a state mean that carries nothing: the record says so and the base serves
R5  the positional predicate: letters and digits with no content of their own, and nothing else
R6  registration: the scope is in the record's reason (type, options, positional, intent head, base, no state mean)
R7  where the intent head serves, the task serves it unchanged; the residual head is off
R8  the record: its own format, JSON round trip with exact arrays, a task stored without it loads and serves as before
R9  the certificate rests on the fit with the head in it; the label review's folds follow the served pipeline
R10 serving (a fake engine and a fake tap): certified and uncertified paths, the scope of a server, the positional
    fallback, order 2 and a missing state span serve the base

  uv run pytest -q tests/unit/test_residual_head.py
"""

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_certified_answers import CRIT, FakeEngine, make, post_task, wire  # noqa: E402
from test_tasks import fake_examples  # noqa: E402

from decisio.names import record_format  # noqa: E402
from decisio.readout import calibration, intent_head, label_review  # noqa: E402
from decisio.readout import residual_head as RH  # noqa: E402
from decisio.readout.debias import log_probs  # noqa: E402
from decisio.serve.tasks import TaskStore, fit_digest, head_v2_applies  # noqa: E402


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def data(n=120, K=4, d=32, seed=0, signal=1.0):
    """Labelled examples: a weakly informative base distribution and a state mean that carries the label."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, K, n)
    proto = np.random.default_rng(1234).normal(size=(K, d))  # the same classes whatever the draw
    X = signal * proto[y] + rng.normal(size=(n, d))
    base = softmax(rng.normal(size=(n, K)) + 0.6 * np.eye(K)[y])
    return X, base, y, [f"opt{k}" for k in range(K)]


def reference_arm(X, base_p, y, K, n_request):
    """The offline experiment's arm, written out: the intent head's linear fit on the offset log(base), alpha fitted on
    its out-of-fold residuals within [0, 2], then multiplied by the ramp; served softmax(base + alpha (f - base))."""
    from scipy.optimize import minimize

    base = np.log(np.clip(base_p, 1e-12, 1))
    f, info = intent_head.fit_linear(X.astype(np.float64), base, y, K, offset=True)
    if info["lambda"] is None:
        return None
    oof, oy = info["oof"], info["oof_y"]
    res = oof - base

    def ll(S):
        S = S - S.max(1, keepdims=True)
        return float(np.mean(np.log(np.exp(S).sum(1)) - S[np.arange(len(oy)), oy]))

    alpha = float(minimize(lambda w: ll(base + w[0] * res), [1.0], method="L-BFGS-B", bounds=[(0.0, 2.0)]).x[0])
    alpha *= float(np.clip((n_request - 50) / 150.0, 0, 1))
    return lambda X2, base2: softmax(base2 + alpha * (f(X2.astype(np.float64), base2) - base2)), alpha


# ---- R1 / R2 ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n,want", [(0, 0.0), (20, 0.0), (50, 0.0), (51, 1 / 150), (100, 1 / 3), (125, 0.5), (200, 1.0), (1000, 1.0)]
)
def test_r1_the_ramp(n, want):
    assert RH.weight(n) == pytest.approx(want, abs=1e-15)


def test_r1_the_served_alpha_is_the_fitted_one_times_the_ramp():
    X, base, y, opts = data()
    full = RH.fit_residual_head(X, base, y, opts, n_request=200)
    assert full["applied"] and full["weight"] == 1.0 and full["alpha"] == pytest.approx(full["alpha_fitted"])
    for n in (51, 125, 199):
        rec = RH.fit_residual_head(X, base, y, opts, n_request=n)
        assert rec["alpha"] == pytest.approx(full["alpha_fitted"] * RH.weight(n)) and rec["n_request"] == n
    assert np.array_equal(rec["A"], full["A"]) and np.array_equal(rec["c"], full["c"])  # one fit, only the ramp moves


@pytest.mark.parametrize("n", [1, 20, 50])
def test_r2_up_to_fifty_examples_the_base_serves_bit_for_bit(n):
    X, base, y, opts = data()
    rec = RH.fit_residual_head(X, base, y, opts, n_request=n)
    assert rec["applied"] is False and "A" not in rec and rec["weight"] == 0.0 and str(RH.WEIGHT_FLOOR) in rec["reason"]
    for p, x in zip(base[:5], X[:5]):
        assert np.array_equal(RH.apply_residual_head(p, x, rec, opts), p)


def test_r2_too_few_examples_and_a_missing_state_mean_serve_the_base():
    X, base, y, opts = data()
    rec = RH.fit_residual_head(X[:1], base[:1], y[:1], opts, n_request=300)
    assert not rec["applied"] and "at least 2" in rec["reason"]
    full = RH.fit_residual_head(X, base, y, opts, n_request=300)
    assert full["applied"]
    assert np.array_equal(RH.apply_residual_head(base[0], None, full, opts), base[0])  # no state mean read
    other = list(reversed(opts))  # bound to the option list it was fitted on
    assert np.array_equal(RH.apply_residual_head(base[0], X[0], full, other), base[0])


# ---- R3 ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("n_request", [51, 125, 200, 1000])
def test_r3_the_head_is_the_experiments_arm(n_request):
    X, base, y, opts = data(n=100, seed=3)
    rec = RH.fit_residual_head(X, base, y, opts, n_request=n_request)
    serve, alpha = reference_arm(X, base, y, len(opts), n_request)
    assert rec["applied"] and rec["alpha"] == pytest.approx(alpha, rel=1e-12)
    Xt, bt, _, _ = data(n=40, seed=9)
    got = np.array([RH.apply_residual_head(bt[i], Xt[i], rec, opts) for i in range(len(Xt))])
    assert np.abs(got - serve(Xt, np.log(np.clip(bt, 1e-12, 1)))).max() < 1e-9  # the folded form, in float64
    assert (got.argmax(1) != bt.argmax(1)).any() and np.allclose(got.sum(1), 1)


def test_r3_the_head_helps_where_the_state_carries_the_label():
    X, base, y, opts = data(n=200, seed=1)
    Xt, bt, yt, _ = data(n=400, seed=2)
    rec = RH.fit_residual_head(X, base, y, opts, n_request=200)
    got = np.array([RH.apply_residual_head(bt[i], Xt[i], rec, opts) for i in range(len(Xt))])
    nll = lambda P: -np.log(P[np.arange(len(yt)), yt]).mean()  # noqa: E731
    assert nll(got) < nll(bt) - 0.05 and (got.argmax(1) == yt).mean() > (bt.argmax(1) == yt).mean()


# ---- R4 ---------------------------------------------------------------------------------------------------------


def calibrated(n, K=4, d=32, seed=0):
    """A base whose labels are drawn from it (nothing left to learn) and a state mean that is noise."""
    rng = np.random.default_rng(seed)
    base = softmax(rng.normal(size=(n, K)) * 1.5)
    y = np.array([rng.choice(K, p=p) for p in base])
    return rng.normal(size=(n, d)), base, y, [f"opt{k}" for k in range(K)]


def test_r4_a_state_mean_that_carries_nothing_is_declined():
    X, base, y, opts = calibrated(100, seed=5)
    rec = RH.fit_residual_head(X, base, y, opts, n_request=300)
    assert rec["applied"] is False and "prefers the base" in rec["reason"] and rec["cv_logloss"]["none"] > 0
    assert "A" not in rec and np.array_equal(RH.apply_residual_head(base[0], X[0], rec, opts), base[0])


# ---- R5 ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "keys,descriptions,want",
    [
        (list("ABCD"), ["option A", "option B", "option C", "option D"], True),
        (list("ABCD"), ["Option A.", "(B)", "choice c", "Answer: D"], True),
        (list("ABCD"), None, True),
        (list("ABCD"), ["", "", "", ""], True),
        (list("1234"), ["option 1", "option 2", "option 3", "option 4"], True),
        (list("abc"), ["Letter A", "letter b", "answer c"], True),
        (list("ABCD"), ["option A", "option B", "the capital", "option D"], False),
        (list("ABCD"), ["Paris", "Lyon", "Nice", "Lille"], False),
        (list("ABCD"), ["option A", "option B", "option C: tall", "option D"], False),
        (["yes", "no"], ["yes", "no"], False),
        (["AA", "B"], ["", ""], False),
        (["A", "-"], ["", ""], False),
        (["entertainment", "geography", "sports"], ["entertainment", "geography", "sports"], False),
        (["billing", "shipping"], None, False),
        ([], None, False),
    ],
)
def test_r5_the_positional_predicate(keys, descriptions, want):
    assert RH.positional_options(keys, descriptions) is want


def test_r5_the_experiments_question_shapes():
    """The shapes of the measured cells: exam questions keyed A to D with `option X` descriptions are positional; topic,
    sentiment, news, intent and complaint sets, whose keys are their labels, are not."""
    exam = {"keys": list("ABCD"), "descriptions": {k: f"option {k}" for k in "ABCD"}}
    topics = {
        "keys": ["entertainment", "geography", "health", "politics", "science/technology", "sports", "travel"],
        "descriptions": {k: k for k in ["entertainment", "geography", "science/technology", "travel"]},
    }
    sentiment = {"keys": ["negative", "neutral", "positive"], "descriptions": {}}
    complaints = {"keys": ["Closing an account", "Closing on a mortgage"], "descriptions": {}}
    intents = {"keys": ["AddToPlaylist", "BookRestaurant", "GetWeather"], "descriptions": {}}
    for shape, want in ((exam, True), (topics, False), (sentiment, False), (complaints, False), (intents, False)):
        descriptions = [shape["descriptions"].get(k) for k in shape["keys"]]
        assert RH.positional_options(shape["keys"], descriptions) is want, shape["keys"]


# ---- R6 / R7 / R8: the store ---------------------------------------------------------------------------------


def q_of(options, qtype="choice", descriptions=None, instructions="Which?"):
    crit = {k: (descriptions or {}).get(k, k) for k in options} if qtype == "choice" else None
    q = types.SimpleNamespace(type=qtype, criteria=crit, instructions=instructions)
    q.model_dump = lambda mode="json": {"type": qtype, "criteria": crit, "instructions": instructions}
    return q


def registration(n=120, K=4, seed=0, qtype="choice", options=None, descriptions=None, **kw):
    X, base, y, opts = data(n=n, K=K, seed=seed)
    opts = options or opts
    q = q_of(opts, qtype, descriptions)
    ex = [(q, {"i": i}, opts[int(y[i])]) for i in range(n)]
    reads = {"states": 0}

    def state_fn(pairs):
        reads["states"] += len(pairs)
        return [X[s["i"]] for s, _ in pairs]

    store = TaskStore("fp")
    kw = {"state_fn": state_fn, "head_v2_scope": None, **kw}
    task, fitted = store.register(
        "t",
        ex,
        lambda pairs: [base[s["i"]] for s, _ in pairs],
        lambda pairs: [(np.log(base[s["i"]]), np.zeros(4, np.float32) + float(y[s["i"]])) for s, _ in pairs],
        key_fn=lambda q: "k",
        temperature=1.0,
        n_request=n,
        large_types=("choice", "noul"),
        commit=False,
        **kw,
    )
    return store, task, fitted, reads, (X, base, y, opts)


def test_r6_a_choice_task_in_scope_gets_the_head_on_its_calibrated_base():
    store, task, fitted, reads, (X, base, y, opts) = registration(n=120)
    rec = task["head_v2"]
    assert rec["applied"] and rec["format"] == record_format("residual-head") == "decisio-residual-head/1"
    assert rec["layer"] == 36 and rec["reader"] == "tap" and rec["n_request"] == 120 and rec["K"] == 4
    assert reads["states"] == 120 and fitted["state_means"].shape == (120, 32) and rec["inputs_sha256"]
    # its offset is what the task serves without it: the calibration, here the large prior (n >= 50)
    assert task["calibration"]["method"] == calibration.C_METHOD
    served = np.array([calibration.apply_task_prior(log_probs(p), task["calibration"], 1.0) for p in base])
    ref, alpha = reference_arm(X, served, y, 4, 120)
    assert rec["alpha"] == pytest.approx(alpha, rel=1e-9)
    assert head_v2_applies(task) and not task["head"]["applied"]


def test_r6_not_above_fifty_examples_no_state_is_read_and_the_record_says_so():
    _, task, fitted, reads, _ = registration(n=50)
    assert not task["head_v2"]["applied"] and reads["states"] == 0 and fitted["state_means"] is None
    assert "more than 50" in task["head_v2"]["reason"] and not head_v2_applies(task)


@pytest.mark.parametrize(
    "kw,why",
    [
        (
            {"head_v2_scope": "the residual head is tested on Gemma 4 12B only; this server runs qwen3.6-35b"},
            "12B only",
        ),
        ({"state_fn": None}, "reads no state mean"),
        ({"K": 2}, "at least 3 options"),
        (
            {"options": list("ABCD"), "descriptions": {k: f"option {k}" for k in "ABCD"}},
            "positional letters or numbers",
        ),
    ],
)
def test_r6_outside_the_tested_scope_the_record_says_why_and_reads_no_state(kw, why):
    _, task, fitted, reads, _ = registration(**kw)
    rec = task["head_v2"]
    assert rec["applied"] is False and why in rec["reason"] and rec["format"] == RH.FORMAT
    assert reads["states"] == 0 and fitted["state_means"] is None and not head_v2_applies(task)


def test_r6_a_state_span_that_was_not_found_leaves_the_base():
    X, *_ = data()
    _, task, fitted, _, _ = registration(state_fn=lambda pairs: [None if s["i"] == 3 else X[s["i"]] for s, _ in pairs])
    assert not task["head_v2"]["applied"] and "1 labelled example(s)" in task["head_v2"]["reason"]
    assert fitted["state_means"] is None


def test_r6_a_task_whose_state_mean_carries_nothing_is_declined_by_its_cross_validation():
    X, base, y, opts = calibrated(120, seed=5)
    q = q_of(opts)
    ex = [(q, {"i": i}, opts[int(y[i])]) for i in range(120)]
    task, _ = TaskStore("fp").register(
        "t", ex, lambda pairs: [base[s["i"]] for s, _ in pairs], None, key_fn=lambda q: "k", commit=False,
        n_request=120, state_fn=lambda pairs: [X[s["i"]] for s, _ in pairs], head_v2_scope=None,
    )  # fmt: skip
    assert not task["head_v2"]["applied"] and "prefers the base" in task["head_v2"]["reason"]
    assert not head_v2_applies(task)


def test_r7_where_the_intent_head_serves_the_task_serves_it_unchanged():
    ex, P, R = fake_examples(6)  # 10 options, 6 examples of each: the intent head applies
    reads = []
    task, fitted = TaskStore("fp").register(
        "t", ex, lambda pairs: P, lambda pairs: R, key_fn=lambda q: "k", commit=False,
        large_types=("choice",), state_fn=lambda pairs: reads.append(1) or [np.zeros(3)] * len(pairs),
        head_v2_scope=None, n_request=300,
    )  # fmt: skip
    assert task["head"]["applied"] and task["head_v2"]["applied"] is False and not reads
    assert "intent head serves" in task["head_v2"]["reason"] and not head_v2_applies(task)
    # and a head declined by its cross-validation at 10 options leaves the residual head in play
    from decisio.serve import tasks as T

    assert T.head_v2_reason(ex[0][0], list(ex[0][0].criteria), {"applied": False}) is None


def test_r8_the_record_round_trips_exactly_and_a_task_without_one_loads_as_before():
    store, task, *_ = registration(n=120)
    assert task["head_v2"]["applied"]
    store.put(task, persist=False)
    full = json.loads(json.dumps(TaskStore.public(task, full=True)))
    assert full["head_v2"]["A"]["dtype"] == "float64" and "format" in full["head_v2"]
    listing = TaskStore.public(task)["head_v2"]
    assert listing["A"] == {"shape": [32, 4]} and listing["c"] == {"shape": [4]}  # the listing says only the shapes
    other = TaskStore("fp")
    other.load([full], persist=False)
    back = next(iter(other.by_key.values()))
    assert np.array_equal(back["head_v2"]["A"], task["head_v2"]["A"]) and np.array_equal(
        back["head_v2"]["c"], task["head_v2"]["c"]
    )
    assert back["head_v2"]["alpha"] == task["head_v2"]["alpha"] and head_v2_applies(back)
    # a record of another kind in the slot is refused, and an applied head without its arrays too
    bad = json.loads(json.dumps(full))
    bad["head_v2"]["format"] = record_format("intent-head")
    with pytest.raises(ValueError, match="head_v2"):
        TaskStore("fp").load([bad], persist=False)
    bad = json.loads(json.dumps(TaskStore.public(task)))  # not the full export
    with pytest.raises(ValueError, match="without its arrays"):
        TaskStore("fp").load([bad], persist=False)
    # a task stored before the record existed: no head_v2 key, serves as it did
    old = {k: v for k, v in full.items() if k != "head_v2"}
    legacy = TaskStore("fp")
    legacy.load([old], persist=False)
    t = next(iter(legacy.by_key.values()))
    assert "head_v2" not in t and not head_v2_applies(t) and "head_v2" not in TaskStore.public(t)


# ---- R9 ---------------------------------------------------------------------------------------------------------


def test_r9_the_certificate_rests_on_the_fit_with_the_head_in_it():
    store, task, *_ = registration(n=120)
    plain = {k: v for k, v in task.items() if k != "head_v2"}
    d_with, d_without = fit_digest(task), fit_digest(plain)
    assert d_with != d_without
    again = dict(task, head_v2={**task["head_v2"], "c": task["head_v2"]["c"] + 1e-3})
    assert fit_digest(again) != d_with  # an edited head suspends the certificate (the store recomputes the digest)
    certified = {**task, "certificate": {"id": "c#1"}}
    store.put(certified, persist=False)
    assert certified["fit_sha256"] == d_with
    store2 = TaskStore("fp")
    store2.put({**plain, "certificate": {"id": "c#1"}}, persist=False)
    assert next(iter(store2.by_key.values()))["fit_sha256"] == d_without  # a task without the record: its old digest


def test_r9_the_label_reviews_folds_serve_the_pipeline_with_the_head():
    X, base, y, opts = data(n=100, seed=6)
    lps = [np.log(p) for p in base]
    parts = label_review.folds(100, np.random.default_rng(0))
    plain = label_review.out_of_fold(lps, y, opts, 1.0, None, parts, 10, large=True)
    with_head = label_review.out_of_fold(lps, y, opts, 1.0, None, parts, 10, large=True, states=list(X), n_request=200)
    assert not np.array_equal(plain, with_head) and np.allclose(with_head.sum(1), 1)
    # each fold: the calibration fitted on the other folds, the head on top of it, as the task serves
    k, test = 2, parts[2]
    train = np.concatenate([p for j, p in enumerate(parts) if j != k])
    cal = calibration.fit_large_prior([lps[i] for i in train], y[train].tolist(), K=4, temperature=1.0)
    served = lambda idx: np.array([calibration.apply_task_prior(lps[i], cal, 1.0) for i in idx])  # noqa: E731
    rec = RH.fit_residual_head(X[train], served(train), y[train], opts, n_request=200)
    want = np.array([RH.apply_residual_head(p, X[i], rec, opts) for p, i in zip(served(test), test)])
    assert np.array_equal(with_head[test], want)
    # without a head's inputs, or with a state that was not read, the review is what it was
    assert np.array_equal(
        label_review.out_of_fold(lps, y, opts, 1.0, None, parts, 10, large=True, states=[None] * 100, n_request=200),
        plain,
    )
    full = label_review.review(lps, y, opts, 1.0, None, "t", large=True, states=list(X), n_request=200)
    assert full["reviewed"]


# ---- R10: serving --------------------------------------------------------------------------------------------


class Tap:
    """A tap reader for the fake engine: the state mean is a vector that carries the gold (the message's last field)
    where the state has one (a registration's example) and the engine's top option otherwise."""

    reader = "tap"
    state_mean_layers = (36,)

    def __init__(self, layers=(36,), found=True):
        self.state_mean_layers, self.found, self.reads = layers, found, []

    @staticmethod
    def vec(message):
        f = str(message).split(":")
        label = int(f[3]) if len(f) > 3 else int(f[0])
        v = np.random.default_rng(int(f[2]) if f[2].isdigit() else 0).normal(size=24)
        v[label] += 2.5
        return v

    def state_mean_read(self, state, questions):
        self.reads.append(state["message"])
        return {36: self.vec(state["message"]).astype(np.float32)} if self.found else {"error": "no span"}

    def readout(self, state, questions):
        raise AssertionError("a choice task of K < 10 reads no hidden state for a head")


def fleet(engine_key="gemma-4-12b", tap=None, **make_kw):
    class Engine(FakeEngine):
        family = types.SimpleNamespace(key=engine_key, large_calibration_types=("choice", "noul", ("score", 3, 4)))

    client, so = make(engine=Engine(), **make_kw)
    so.hidden_engine = tap if tap is not None else Tap()
    return client, so


def labelled(n, seed=0, crit_keys=("option_0", "option_1", "option_2"), accuracy=0.7):
    """n examples whose engine top is the gold `accuracy` of the time, and whose state mean carries the gold."""

    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        gold = int(rng.integers(0, 3))
        top = gold if rng.random() < accuracy else (gold + 1) % 3
        conf = float(np.clip(rng.normal(0.9 if top == gold else 0.7, 0.04), 0.4, 0.99))
        out.append({"request": wire(f"{top}:{conf:.4f}:{i + 1}:{gold}"), "answer": crit_keys[gold]})
    return out


def served_base(so, task, state, q):
    """What the task serves without the head, from the fake engine's readout."""

    p, _ = FakeEngine().answer(state, [{"options": [1, 2, 3], "kind": "choice"}])
    p = p[0]
    cal = task["calibration"]
    if cal.get("applied"):
        return calibration.apply_task_prior(log_probs(p), cal, so.temperature_of("choice", None, 3))
    from decisio.serve.temperature import apply_temperature

    return apply_temperature(p, so.temperature_of("choice", None, 3))


def question3():
    from decisio.serve.systemone import ChoiceQuestion

    return ChoiceQuestion(type="choice", instructions="Which queue?", criteria=CRIT)


def test_r10_a_certified_task_is_certified_and_served_with_the_head():
    client, so = fleet()
    r = post_task(client, {"id": "routing", "examples": labelled(400), "certify": {}})
    assert r.status_code == 200, r.text
    task = so.task_store.by_id("routing")
    rec = task["head_v2"]
    assert rec["applied"] and rec["n_request"] == 400 and rec["weight"] == 1.0
    assert r.json()["head_v2"]["A"] == {"shape": [24, 3]}
    # the certificate's fit digest names the head
    assert task["fit_sha256"] == fit_digest(task)
    # what a certification and a check of served answers read (`served_rows`) is the head on the task's base
    q, state = question3(), {"message": "1:0.9:777"}
    got = so.served_rows(task, [(state, q)])[0]
    x = Tap.vec(state["message"]).astype(np.float32).astype(np.float64)
    want = RH.apply_residual_head(served_base(so, task, state, q), x, rec, task["options"])
    assert np.array_equal(got, want) and not np.allclose(got, served_base(so, task, state, q))
    body = client.post("/v1/systemone", json=wire("1:0.9:777")).json()["answers"]["q1"]
    assert body["certified"] is not None
    assert np.allclose([body["probabilities"][k] for k in task["options"]], want, atol=1e-6)
    # the label review ran on the folds with the head in them: it read the state mean of every one of the 400 examples
    assert r.json()["label_review"]["reviewed"] and r.json()["label_review"]["examples"] == 400
    assert len(set(so.hidden_engine.reads)) >= 400


def test_r10_an_uncertified_task_is_served_with_the_head_and_the_debug_path_names_it():
    client, so = fleet()
    assert post_task(client, {"id": "plain", "examples": labelled(120)}).status_code == 200
    task = so.task_store.by_id("plain")
    assert task["head_v2"]["applied"] and not task.get("certificate")
    state = {"message": "2:0.8:900"}
    out = client.post("/v1/systemone", json=wire("2:0.8:900")).json()["answers"]["q1"]
    x = Tap.vec(state["message"]).astype(np.float32).astype(np.float64)
    want = RH.apply_residual_head(served_base(so, task, state, question3()), x, task["head_v2"], task["options"])
    assert np.allclose([out["probabilities"][k] for k in task["options"]], want, atol=1e-6)


@pytest.mark.parametrize("certify", [False, True])
def test_r10_repeated_questions_share_one_state_read_per_request(certify):
    client, so = fleet()
    body = {"id": "routing", "examples": labelled(400)}
    if certify:
        body["certify"] = {}
    assert post_task(client, body).status_code == 200
    assert so.task_store.by_id("routing")["head_v2"]["applied"]

    request = wire("2:0.8:900")
    question = request["questions"]["q1"]
    request["questions"]["q2"] = question
    so.hidden_engine.reads.clear()
    response = client.post("/v1/systemone", json=request)
    assert response.status_code == 200, response.text
    a, b = response.json()["answers"].values()
    assert a["probabilities"] == b["probabilities"]
    assert so.hidden_engine.reads == ["2:0.8:900"]


def test_r10_request_reuse_distinguishes_layout_and_serial_reads():
    from decisio.serve import layout
    from decisio.serve.combine import reads_serial, serial_reads

    class ModeTap(Tap):
        def state_mean_read(self, state, questions):
            return {36: np.array([float(reads_serial()), float(layout.current() == "header")])}

    _, so = fleet(tap=ModeTap())
    so._reads.state_means = {}
    state, q = {"message": "2:0.8:900"}, question3()
    with layout.using("plain"):
        np.testing.assert_array_equal(so.state_mean_read(state, q), [0, 0])
        with serial_reads():
            np.testing.assert_array_equal(so.state_mean_read(state, q), [1, 0])
        np.testing.assert_array_equal(so.state_mean_read(state, q), [0, 0])
    with layout.using("header"):
        np.testing.assert_array_equal(so.state_mean_read(state, q), [0, 1])


def test_r10_prepared_row_reuse_requires_the_same_standalone_prompt():
    prepared = object()

    class Reader(Tap):
        def state_mean_read(self, state, questions, *, prepared=None):
            self.prepared = prepared
            return super().state_mean_read(state, questions)

    reader = Reader()
    client, so = fleet(tap=reader)
    assert post_task(client, {"id": "routing", "examples": labelled(120)}).status_code == 200
    assert so.task_store.by_id("routing")["head_v2"]["applied"]

    def answer_with_prepared(state, question, adapter):
        probs, info = so.engine.answer(state, [question], adapter)
        return probs, info, prepared

    so.engine.answer_with_prepared = answer_with_prepared
    single = wire("2:0.8:900")
    assert client.post("/v1/systemone", json=single).status_code == 200
    assert reader.prepared is prepared
    multiple = {**single, "questions": {**single["questions"], "q2": single["questions"]["q1"]}}
    assert client.post("/v1/systemone", json=multiple).status_code == 200
    assert reader.prepared is None


def test_r10_a_server_outside_the_scope_serves_the_base_whatever_the_record_says():
    client, so = fleet()
    assert post_task(client, {"id": "plain", "examples": labelled(120)}).status_code == 200
    task, q = so.task_store.by_id("plain"), question3()
    assert so.head_v2_on(task, q) and so.head_v2_scope() is None
    base = np.array(served_base(so, task, {"message": "2:0.8:900"}, q))
    for why, mutate in (
        ("layer 36", lambda: setattr(so.hidden_engine, "state_mean_layers", ())),
        ("Gemma 4 12B only", lambda: setattr(so.engine, "family", types.SimpleNamespace(key="qwen3.6-35b"))),
        ("reads no hidden state", lambda: setattr(so, "hidden_engine", None)),
    ):
        mutate()
        assert not so.head_v2_on(task, q) and why in so.head_v2_scope()
        out = client.post("/v1/systemone", json=wire("2:0.8:900")).json()["answers"]["q1"]
        assert np.allclose([out["probabilities"][k] for k in task["options"]], base, atol=1e-9)
        assert so.state_mean_read({"message": "2:0.8:900"}, q) is None


@pytest.mark.parametrize("key", sorted(RH.BASES))
def test_r10_every_measured_12b_base_fits_and_serves_the_head(key):
    # the bf16 12B and the FP8 12B (and the MLX conversions, family gemma-4-12b): docs/tasks.md "Which servers"
    client, so = fleet(engine_key=key)
    assert so.head_v2_scope() is None
    assert post_task(client, {"id": "routing", "examples": labelled(120)}).status_code == 200
    task, state = so.task_store.by_id("routing"), {"message": "2:0.8:900"}
    assert task["head_v2"]["applied"] and so.head_v2_on(task, question3())
    x = Tap.vec(state["message"]).astype(np.float32).astype(np.float64)
    want = RH.apply_residual_head(served_base(so, task, state, question3()), x, task["head_v2"], task["options"])
    out = client.post("/v1/systemone", json=wire("2:0.8:900")).json()["answers"]["q1"]
    assert np.allclose([out["probabilities"][k] for k in task["options"]], want, atol=1e-6)


def test_r10_the_measured_bases_are_the_12b_in_bf16_and_fp8():
    assert RH.BASES == {"gemma-4-12b", "gemma-4-12b-fp8"}
    for key in ("gemma-4-31b", "gemma-4-31b-bf16", "qwen3.6-35b-a3b", "qwen3.5-4b"):
        client, so = fleet(engine_key=key)
        assert "Gemma 4 12B only" in so.head_v2_scope()
        assert post_task(client, {"id": "routing", "examples": labelled(120)}).status_code == 200
        assert not so.task_store.by_id("routing")["head_v2"]["applied"]


def test_r10_a_state_span_that_is_not_found_serves_the_base_and_is_counted():
    client, so = fleet()
    assert post_task(client, {"id": "plain", "examples": labelled(120)}).status_code == 200
    task, q, state = so.task_store.by_id("plain"), question3(), {"message": "2:0.8:900"}
    so.hidden_engine.found = False
    base = served_base(so, task, state, q)
    assert np.array_equal(so.served_rows(task, [(state, q)])[0], base)
    assert so.head_v2_skipped == 1


def test_r10_order_two_and_a_stale_calibration_serve_the_base():
    client, so = fleet()
    assert post_task(client, {"id": "plain", "examples": labelled(120)}).status_code == 200
    task, q = so.task_store.by_id("plain"), question3()
    reads = len(so.hidden_engine.reads)
    body = {**wire("2:0.8:900"), "orders": 2}
    r = client.post("/v1/systemone", json=body)
    assert r.status_code == 200 and len(so.hidden_engine.reads) == reads  # no head, no state read
    so.temperatures = {**so.temperatures, "choice": 3.3}  # the question is served at another temperature: stale
    assert so.calibration_stale(task, "choice", 3) and not so.head_v2_on(task, q)


def test_r10_positional_letter_tasks_keep_the_base_answer_bit_for_bit():
    letters = {k: f"option {k}" for k in "ABC"}
    client, so = fleet()
    ex = labelled(120, crit_keys=("A", "B", "C"))
    for e in ex:
        e["request"]["questions"]["q1"]["criteria"] = letters
    assert post_task(client, {"id": "exam", "examples": ex}).status_code == 200
    task = so.task_store.by_id("exam")
    assert task["head_v2"]["applied"] is False and "positional" in task["head_v2"]["reason"]
    assert not head_v2_applies(task) and not so.hidden_engine.reads and CRIT
    from decisio.serve.systemone import ChoiceQuestion

    q = ChoiceQuestion(type="choice", instructions="Which queue?", criteria=letters)
    state = {"message": "1:0.9:777"}
    assert np.array_equal(so.served_rows(task, [(state, q)])[0], served_base(so, task, state, q))
    assert task["calibration"]["applied"]  # the base is the task's calibration, as today


def test_r11_certification_from_traffic_labels_never_reads_the_head():
    """R11 a task that certifies from its traffic labels is certified on the label-free readout (softmax(log p / T) of
    the plain readout, no task fit) and its certified answers are served with it: the head's distribution is neither
    the certificate's score nor a certified answer. An answer that is not certified is served as the task serves it,
    with the head, and the label log keeps the plain readout's score."""
    from decisio.serve import labels as LB

    client, so = fleet()
    body = {
        "id": "routing",
        "examples": labelled(400, accuracy=0.95),
        "certify": {"looks": [80]},
        "labels": {"audit_pi": 0, "cert_pi": 1.0, "margin_pi_max": 0, "tau_after": 20},
    }
    r = post_task(client, body)
    assert r.status_code == 200, r.text
    task = so.task_store.by_id("routing")
    assert task["head_v2"]["applied"] and r.json()["traffic_certification"]["enabled"] is True

    def ask(msg):
        out = client.post("/v1/systemone", json=wire(msg))
        assert out.status_code == 200, out.text
        return out.json()["answers"]["q1"]

    for i in range(20):
        ask(f"0:{0.6 + 0.02 * i:.2f}:{i}")
    so.flush_labels(force=True)
    log = so.labels_logs["routing"]
    rids = [ask(f"0:0.97:{1000 + i}")["request_id"] for i in range(200)]
    drawn = [x for x in rids if log.rows[(x, "q1")]["draws"]["cert"]["in"]]
    assert len(drawn) >= 80
    client.post(
        "/v1/tasks/routing/labels", json={"labels": [{"request_id": x, "answer": "option_0"} for x in drawn[:80]]}
    )
    so.flush_labels(force=True)
    tc = log.traffic_in_force()
    assert tc is not None and tc["certified"] is True
    T = so.temperature_of("choice", None, 3)
    plain = np.log(np.array([0.97, 0.015, 0.015]))
    # the row's label-free score is the plain readout's, whatever the head does to the served distribution
    row = log.rows[(drawn[0], "q1")]
    assert row["s0"] == pytest.approx(float(LB.label_free(plain, T).max()), abs=1e-6)
    # a certified answer is the label-free readout, not the head's distribution
    sure = ask("0:0.97:certified")
    assert sure["certified"] is True and sure["certificate"] == tc["id"]
    free = LB.label_free(plain, T)
    assert np.allclose([sure["probabilities"][k] for k in task["options"]], free, atol=1e-6)
    # an answer below the threshold is not certified and is served with the head, as an uncertified answer is
    state = {"message": "1:0.5:2000"}
    low = ask("1:0.5:2000")
    assert low["certified"] is False and low["certified_reason"] == "below_threshold"
    x = Tap.vec(state["message"]).astype(np.float32).astype(np.float64)
    want = RH.apply_residual_head(served_base(so, task, state, question3()), x, task["head_v2"], task["options"])
    assert np.allclose([low["probabilities"][k] for k in task["options"]], want, atol=1e-6)


class CapturingTap(Tap):
    """A tap that, like the Mac's reader, can take the state mean in the question's own read (`capturing`)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.armed = []

    def capturing(self, state):
        import contextlib

        self.armed.append(state["message"])
        return contextlib.nullcontext()


@pytest.mark.parametrize("certify", [False, True])
def test_r10_a_question_read_alone_asks_its_reader_for_the_mean_in_the_same_read(certify):
    client, so = fleet(tap=CapturingTap())
    body = {"id": "routing", "examples": labelled(400)}
    if certify:
        body["certify"] = {}
    assert post_task(client, body).status_code == 200
    so.hidden_engine.armed.clear()
    one = client.post("/v1/systemone", json=wire("2:0.8:901"))
    assert one.status_code == 200, one.text
    # a certified question is read alone by served_rows, an uncertified request of one question by its own read
    assert so.hidden_engine.armed == ["2:0.8:901"]
    stages = dict(kv.split("=") for kv in one.headers["x-decisio-stages"].split(";"))
    assert ("task" in stages) if certify else ("state_mean" in stages)


def test_r10_an_uncertified_header_request_of_several_questions_times_its_state_mean_reads(monkeypatch):
    from decisio.serve.systemone import SystemOne

    # a server whose layout is the header one (the fake engine records none), its task fitted under it
    monkeypatch.setattr(SystemOne, "request_layout", property(lambda self: "header"))
    client, so = fleet(tap=CapturingTap())
    assert post_task(client, {"id": "routing", "examples": labelled(400)}).status_code == 200
    so.hidden_engine.armed.clear()
    request = wire("2:0.8:902")
    other = dict(request["questions"]["q1"], instructions="Which queue does it go to?")
    request["questions"]["q2"] = other
    r = client.post("/v1/systemone", json=request)
    assert r.status_code == 200, r.text
    # a task fitted under the header layout reads both questions before the state: its forward is not a question's
    # standalone prompt, so nothing is armed, and the state-mean reads are their own stage
    assert so.hidden_engine.armed == []
    assert "state_mean" in dict(kv.split("=") for kv in r.headers["x-decisio-stages"].split(";"))


def test_r10_a_state_first_request_of_several_questions_takes_its_state_mean_in_its_own_read():
    client, so = fleet(tap=CapturingTap())
    assert post_task(client, {"id": "routing", "examples": labelled(400)}).status_code == 200
    so.hidden_engine.armed.clear()
    request = wire("2:0.8:903")
    request["questions"]["q2"] = dict(request["questions"]["q1"], instructions="Which queue does it go to?")
    request["layout"] = "plain"
    r = client.post("/v1/systemone", json=request)
    assert r.status_code == 200, r.text
    # state first, the request's read starts with each question's standalone prompt up to the state's end: armed once
    assert so.hidden_engine.armed == ["2:0.8:903"]
