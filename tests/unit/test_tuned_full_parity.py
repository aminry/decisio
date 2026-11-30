# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""Parity of a full fine-tune served from its repository file with the answers recorded from an earlier serving setup
of the same weights (docs/running.md, "Shipping a tuned model").

P1  the comparison: by position, the same status, the same answer names, every non-numeric field equal (the type, the
    choice) and every number (yes/no probability, confidence, each option's probability) within the bound; the
    calculator header equal where the reference recorded it; any difference is named
P2  opt-in: replays a recorded slice against a running server and requires parity. Set DECISIO_PARITY_URL (the server
    of the repository, e.g. `--base <directory>`), DECISIO_PARITY_REFERENCE (JSON lines: position, request, status,
    answers and, optionally, calculator: the x-decisio-calculator header) and, optionally, DECISIO_PARITY_TOL (default
    1e-6). Skipped otherwise, as in CI, which has no model.

  DECISIO_PARITY_URL=http://127.0.0.1:18000 DECISIO_PARITY_REFERENCE=ref.jsonl \
    uv run pytest -q tests/unit/test_tuned_full_parity.py
"""

import http.client
import json
import math
import os
from pathlib import Path
from urllib.parse import urlparse

import pytest

TOL = 1e-6


def differences(ref, got, path="answers"):
    """(the differences between two answers as strings, the largest |dp| over their numbers). Numbers are compared
    by their absolute difference, everything else exactly; a key on one side only is a difference."""
    if isinstance(ref, bool) or isinstance(got, bool) or not isinstance(ref, (int, float, dict)):
        return ([] if ref == got else [f"{path}: {ref!r} != {got!r}"]), 0.0
    if isinstance(ref, dict):
        if not isinstance(got, dict):
            return [f"{path}: an object against {got!r}"], 0.0
        out, worst = [f"{path}.{k}: missing on one side" for k in sorted(set(ref) ^ set(got))], 0.0
        for k in sorted(set(ref) & set(got)):
            d, w = differences(ref[k], got[k], f"{path}.{k}")
            out += d
            worst = max(worst, w)
        return out, worst
    if isinstance(got, bool) or not isinstance(got, (int, float)) or not math.isfinite(got):
        return [f"{path}: {ref!r} != {got!r}"], 0.0
    return [], abs(float(ref) - float(got))


def compare(reference: list[dict], replay: list[dict], tol: float = TOL) -> dict:
    """The parity of `replay` with `reference`, joined by position. `ok`: every row has the same status, answers equal
    but for numbers within `tol` and, where the reference has it, the same calculator header."""
    by_pos = {r["position"]: r for r in replay}
    faults, worst, statuses = [], 0.0, {}
    for ref in reference:
        pos = ref["position"]
        got = by_pos.get(pos)
        if got is None:
            faults.append(f"position {pos}: not replayed")
            continue
        statuses[ref["status"]] = statuses.get(ref["status"], 0) + 1
        if got["status"] != ref["status"]:
            faults.append(f"position {pos}: status {ref['status']} != {got['status']}")
            continue
        if "calculator" in ref and got.get("calculator") != ref["calculator"]:
            faults.append(f"position {pos}: calculator {ref['calculator']!r} != {got.get('calculator')!r}")
        diff, w = differences(ref.get("answers"), got.get("answers"))
        worst = max(worst, w)
        faults += [f"position {pos}: {d}" for d in diff]
        if w > tol:
            faults.append(f"position {pos}: |dp| {w:.3g} over {tol:g}")
    extra = sorted(set(by_pos) - {r["position"] for r in reference})
    faults += [f"position {p}: not in the reference" for p in extra]
    return {
        "rows": len(reference),
        "statuses": statuses,
        "max_dp": worst,
        "tol": tol,
        "faults": faults,
        "ok": not faults,
    }


def post(url: str, body: dict, timeout: float = 600.0) -> dict:
    u = urlparse(url)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=timeout)
    try:
        c.request("POST", "/v1/systemone", json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        raw, status, calc = r.read(), r.status, r.getheader("x-decisio-calculator")
    finally:
        c.close()
    data = json.loads(raw) if raw else {}
    return {"status": status, "answers": data.get("answers") if status == 200 else None, "calculator": calc}


# ---- P1 -------------------------------------------------------------------------------------------------------------

CHOICE = {"q": {"type": "choice", "choice": "2", "confidence": 0.3, "probabilities": {"1": 0.4, "2": 0.6}}}
NOUL = {"q": {"type": "noul", "noul": 0.25}}


def rows(*answers, status=200, calculator="calc-v1+time-v1"):
    return [{"position": i, "status": status, "answers": a, "calculator": calculator} for i, a in enumerate(answers)]


def test_p1_identical_answers_are_parity():
    r = compare(rows(CHOICE, NOUL), rows(CHOICE, NOUL))
    assert r["ok"] and r["max_dp"] == 0.0 and r["statuses"] == {200: 2}


def test_p1_a_number_inside_the_bound_is_parity_and_outside_it_is_not():
    near = {"q": {**NOUL["q"], "noul": 0.25 + 5e-7}}
    assert compare(rows(NOUL), rows(near))["ok"]
    far = {"q": {**NOUL["q"], "noul": 0.25 + 2e-6}}
    r = compare(rows(NOUL), rows(far))
    assert not r["ok"] and r["max_dp"] == pytest.approx(2e-6) and "over 1e-06" in r["faults"][0]
    assert compare(rows(NOUL), rows(far), tol=1e-5)["ok"]


@pytest.mark.parametrize(
    ("got", "fault"),
    [
        ({"q": {**CHOICE["q"], "choice": "1"}}, "answers.q.choice: '2' != '1'"),
        ({"q": {**CHOICE["q"], "probabilities": {"1": 0.4}}}, "answers.q.probabilities.2: missing on one side"),
        ({"q": {**CHOICE["q"], "type": "score"}}, "answers.q.type"),
        ({"q": {**CHOICE["q"], "confidence": None}}, "answers.q.confidence: 0.3 != None"),
        ({"q": {**CHOICE["q"], "confidence": float("nan")}}, "answers.q.confidence"),
        ({}, "answers.q: missing on one side"),
    ],
)
def test_p1_any_other_difference_is_named(got, fault):
    r = compare(rows(CHOICE), rows(got))
    assert not r["ok"] and any(fault in f for f in r["faults"])


def test_p1_status_calculator_and_rows_must_agree():
    assert "status 200 != 422" in compare(rows(NOUL), rows(None, status=422))["faults"][0]
    assert "calculator" in compare(rows(NOUL), rows(NOUL, calculator=None))["faults"][0]
    no_header = [{k: v for k, v in r.items() if k != "calculator"} for r in rows(NOUL)]
    assert compare(no_header, rows(NOUL, calculator=None))["ok"]  # a reference without the header does not judge it
    assert "not replayed" in compare(rows(NOUL, NOUL), rows(NOUL))["faults"][0]
    assert "not in the reference" in compare(rows(NOUL), rows(NOUL, NOUL))["faults"][0]


# ---- P2 -------------------------------------------------------------------------------------------------------------


@pytest.mark.skipif(
    not (os.environ.get("DECISIO_PARITY_URL") and os.environ.get("DECISIO_PARITY_REFERENCE")),
    reason="opt-in: DECISIO_PARITY_URL and DECISIO_PARITY_REFERENCE (a running server and a recorded slice)",
)
def test_p2_the_repository_replays_the_recorded_slice():
    url = os.environ["DECISIO_PARITY_URL"]
    tol = float(os.environ.get("DECISIO_PARITY_TOL", TOL))
    reference = [json.loads(line) for line in Path(os.environ["DECISIO_PARITY_REFERENCE"]).read_text().splitlines()]
    assert reference, "the reference is empty"
    replay = [{"position": r["position"], **post(url, r["request"])} for r in reference]
    report = compare(reference, replay, tol)
    out = os.environ.get("DECISIO_PARITY_REPORT")
    if out:
        Path(out).write_text(json.dumps(report, indent=2) + "\n")
    assert report["ok"], "\n".join(report["faults"][:20])
