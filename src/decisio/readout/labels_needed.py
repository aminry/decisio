# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""Bootstrap the total label count needed to reach a target certified share."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from scipy.stats import beta

from decisio.readout import certify

Route = Literal["examples", "traffic"]
TARGET_SHARES = (0.10, 0.30, 0.50)
CURRENT_COUNTS = (50, 100, 200)
GRID = (
    20,
    30,
    40,
    50,
    60,
    75,
    90,
    100,
    120,
    150,
    180,
    200,
    250,
    300,
    400,
    500,
    600,
    750,
    900,
    1000,
    1200,
    1500,
    1800,
    2000,
    2500,
    3000,
    4000,
    5000,
)
SIMULATIONS = 200
COVERAGE_MIN = 300
SUPPORTED_ALPHA = {"examples": (0.10, 0.05), "traffic": (0.05,)}


def _thresholds(scores, wrong, route: Route, alpha: float, delta: float) -> np.ndarray:
    """Vectorized certificate cuts across independent bootstrap draws."""
    draws, n = scores.shape
    if route == "examples" and n < certify.minimum_examples(alpha, delta):
        return np.full(draws, np.inf)
    order = np.argsort(-scores, axis=1, kind="stable")
    scores = np.take_along_axis(scores, order, axis=1)
    errors = np.cumsum(np.take_along_axis(wrong, order, axis=1), axis=1)
    # A cut includes every answer tied at the threshold.
    end = np.concatenate((scores[:, :-1] != scores[:, 1:], np.ones((draws, 1), bool)), axis=1)
    ends = np.minimum.accumulate(np.where(end, np.arange(n), n)[:, ::-1], axis=1)[:, ::-1]

    def passes(cuts, budget):
        served = ends[:, cuts - 1] + 1
        count = np.take_along_axis(errors, served - 1, axis=1)
        bounds = np.ones_like(served, dtype=float)
        ok = count < served
        bounds[ok] = beta.ppf(1 - budget, count[ok] + 1, served[ok] - count[ok])
        return bounds <= alpha

    budget = delta / 2 if route == "examples" else delta
    start = max(
        math.ceil(math.log(budget) / math.log(1 - alpha)),
        math.ceil(0.05 * n),
        min(50, n),
        certify._tolerant_start(alpha, budget, n),
    )
    cuts = np.unique(np.linspace(min(start, n), n, certify.GRID).astype(int))
    passed = np.logical_and.accumulate(passes(cuts, budget), axis=1)
    threshold = np.where(passed, scores[:, cuts - 1], np.inf).min(axis=1)
    if route == "examples":
        cuts = np.array(sorted({max(1, round(level * n)) for level in certify.LEVELS}))
        passed = passes(cuts, budget / len(cuts))
        threshold = np.minimum(threshold, np.where(passed, scores[:, cuts - 1], np.inf).min(axis=1))
    return threshold


def estimate(
    scores: np.ndarray,
    correct: np.ndarray,
    coverage_scores: np.ndarray,
    *,
    n_now: int,
    route: Route,
    alpha: float,
    target_share: float,
    rng: np.random.Generator,
) -> int | None:
    """Return the first total count reaching the target in half of the draws.

    Examples scores are from the held-out half of the current labels. Traffic scores
    are from the current certification-region labels. Coverage scores in both cases
    are from a separate representative sample of all answers.
    """
    if alpha not in SUPPORTED_ALPHA[route] or target_share not in TARGET_SHARES:
        return None
    if n_now not in CURRENT_COUNTS or not len(coverage_scores):
        return None
    if len(scores) != (n_now // 2 if route == "examples" else n_now) or len(correct) != len(scores):
        return None
    wrong = ~np.asarray(correct, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    coverage = np.sort(coverage_scores)
    for total in GRID:
        if total < n_now:
            continue
        if route == "traffic" and total > 2000:
            break
        n = total // 2 if route == "examples" else total
        draw = rng.integers(0, len(scores), (SIMULATIONS, n))
        threshold = _thresholds(scores[draw], wrong[draw], route, alpha, 0.10)
        share = 1.0 - np.searchsorted(coverage, threshold, side="left") / len(coverage)
        if (share >= target_share).mean() >= 0.5:
            return total
    return None
