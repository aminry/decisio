# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""Background calibration fits on disjoint probability-sampled traffic labels."""

from __future__ import annotations

import hashlib

import numpy as np

from decisio.readout import calibration
from decisio.serve import labels

FIRST_LOOK = 50
WINDOW = 1000
NI_MARGIN = -0.01
NI_LEVEL = 0.05


def promotion_wealth(differences) -> float:
    """Mixture of paired non-inferiority bets on champion error minus challenger error."""
    bets = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 0.95]) / (1.0 - NI_MARGIN)
    with np.errstate(over="ignore"):
        return float(np.exp(np.log1p(np.outer(np.asarray(differences) - NI_MARGIN, bets)).sum(0)).mean())


def select_challenger(differences):
    """The passing challenger with the greatest wealth, using the name to break a tie."""
    return max(
        (
            (wealth, name)
            for name, paired in differences.items()
            if (wealth := promotion_wealth(paired)) >= 1.0 / NI_LEVEL
        ),
        default=(0.0, None),
    )[1]


def refit(task, log, stack, temperature):
    """Return the next completed look, its winning fit if any, and the inputs that must still be current."""
    previous = task.get("calibration_learning", {})
    look = previous.get("last_look", 0) * 2 or FIRST_LOOK
    rows = log.calibration_rows(look)
    if not rows:
        return None
    keys = task["options"]
    fit, audit = [], []
    for key, row, event in rows:
        if row.get("stack") != stack or row.get("keys") != keys or event["answer"] not in keys:
            continue
        scores = labels.unarr(row.get("lp"))
        if scores is None or scores.shape != (len(keys),) or np.isnan(scores).any() or np.isposinf(scores).any():
            continue
        draws = row["draws"]
        if draws["audit"]["in"] and draws["audit"]["pi"] > 0:
            audit.append((key, event, scores))
        elif not (draws["audit"]["in"] or draws["cert"]["in"]):
            p_fit = labels.calibration_fit_probability(row)
            if p_fit > 0:
                fit.append((key, event, scores, 1.0 / p_fit))
    if len(fit) < look:
        return None
    fit.sort(key=lambda r: (r[1]["received"], r[0]))
    cutoff = fit[look - 1][1]["received"]
    fit = [r for r in fit if r[1]["received"] <= cutoff]
    audit = [r for r in audit if r[1]["received"] <= cutoff]
    state = {**previous, "last_look": look}
    if not audit:
        return state, None, (), fit
    audit_lp = np.asarray([r[2] for r in audit], dtype=np.float64)
    gold = np.asarray([keys.index(r[1]["answer"]) for r in audit])
    assert not {r[0] for r in audit}.intersection(r[0] for r in fit)
    audit_p = np.exp(audit_lp)
    champion_top = calibration.apply_c(audit_p, task["calibration"]).argmax(1)
    champion_wrong = (champion_top != gold).astype(int)

    seed = int.from_bytes(hashlib.sha256(f"{log.secret['salt']}:{look}".encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    registration = task["calibration_examples"]
    registration_lp = np.log(np.clip(registration["probabilities"], calibration.TB_EPS, 1.0))
    candidates, differences = {}, {}
    cohorts = {"cal": fit, "window": fit[-WINDOW:]}
    for name, cohort in cohorts.items():
        weights = np.asarray([r[3] for r in cohort])
        take = rng.choice(len(cohort), min(len(cohort) * 2, 3000), replace=True, p=weights / weights.sum())
        lp = np.concatenate([registration_lp, [cohort[i][2] for i in take]])
        gold_fit = [*registration["answers"], *(keys.index(cohort[i][1]["answer"]) for i in take)]
        candidates[name] = calibration.fit_c_prior(
            lp, gold_fit, fingerprint=task["fingerprint"], task_id=task["id"], temperature=temperature
        )

        top = calibration.apply_c(audit_p, candidates[name]).argmax(1)
        differences[name] = champion_wrong - (top != gold)
    now = log.clock()
    state.update(last_refitted_at=now, fit_labels=len(fit), audit_labels=len(audit))
    winner = select_challenger(differences)
    if winner is None:
        return state, None, (), [*fit, *audit]
    cohort = cohorts[winner]
    state.update(last_promoted_at=now, promoted_fit_labels=len(cohort))
    return state, candidates[winner], [r[0] for r in cohort], [*fit, *audit]
