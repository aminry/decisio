# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""Parity receipt for the residual head (decisio.readout.residual_head): this implementation against the offline
experiment arm it ships, on stored reads, draw by draw.

Not a CI test: it needs the stored reads (the tapped engine's plain readouts, hidden states and layer-36 state means)
and the offline experiment's code, which are not in this repository. Run it from an environment with numpy and scipy
and this repository's `src` on the path (the script puts it there):

    python scripts/parity_residual_head.py --study-code DIR --read-root DIR --data-root DIR --tag TAG \\
        --cells snips,cfpb --ns 100,200 --draws 20 --out DIR

For each cell, each n and each draw (the experiment's own seeds and half-out split), the experiment's two arms are
fitted on the draw's fit half: `base`, the release as shipped, and `head`, the residual head on top of it (the
experiment's `make_arms`). The same examples are registered through `decisio.serve.tasks.TaskStore.register`, with the
stored plain readouts and state means as the engine's reads, and served with the arithmetic of `SystemOne`: the intent
head where it applies, else the calibration (or the temperature) and the residual head on it. It reports per cell and n

  max |dp|       the largest absolute difference of any probability of any test item, over the draws, between the two
                 implementations' head arm; the receipt's bar is 1e-6
  head_agrees    both on or both off, on every draw
  fallback_exact where this implementation's head is off, whether its served probabilities equal its own base's bit for
                 bit (the identity fallback), and the largest difference to the experiment's base arm

A cell whose options are positional letters is also checked: the predicate matches, no head is fitted, and the cell
serves its base bit for bit.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))


def load_cell(R, CL, cell, read_root, tag, data_root):
    CL.AML_DATA = Path(data_root)
    d = R.load(cell, Path(read_root), tag)
    q = json.loads((Path(data_root) / cell / "question.json").read_text(encoding="utf-8"))
    d["descriptions"] = q.get("descriptions") or {}
    return d


def question(d):
    from decisio.readout import residual_head  # noqa: F401  (imported for its side effect on sys.path only)

    keys = list(d["keys"])
    criteria = {k: d["descriptions"].get(k, k) for k in keys}
    q = SimpleNamespace(type="choice", criteria=criteria, instructions=d.get("instructions"))
    q.model_dump = lambda mode="json": {"type": "choice", "criteria": criteria, "instructions": d.get("instructions")}
    return q


def register(d, q, fit, n, row_of, store):
    """The task decisio registers from the draw's fit examples, with the stored reads as the engine's."""
    from decisio import families

    a, keys = d["all"], list(d["keys"])
    ex = [(q, a["ids"][i], keys[int(a["y"][i])]) for i in fit]

    def score(pairs):
        return [a["p"][row_of[s]].astype(np.float64) for s, _ in pairs]

    def hidden(pairs):
        return [(a["hlp"][row_of[s]].astype(np.float64), a["h"][row_of[s]].astype(np.float32)) for s, _ in pairs]

    def states(pairs):
        return [a["M75"][row_of[s]].astype(np.float64) for s, _ in pairs]

    task, _ = store.register(
        f"parity|{d['stem']}|{n}",
        ex,
        score,
        hidden,
        key_fn=lambda q: "k",
        commit=False,
        temperature=float(d["T0"]),
        n_request=n,
        large_types=families.GEMMA4.large_calibration_types,
        state_fn=states,
        head_v2_scope=None,
    )
    return task


def serve(task, d, idx, with_head_v2=True):
    """What SystemOne serves for the stored reads of rows `idx`: the intent head where it applies, else the calibration
    or the temperature, then the residual head."""
    from decisio.readout import calibration, intent_head, residual_head
    from decisio.readout.debias import log_probs
    from decisio.serve.tasks import head_applies, head_v2_applies
    from decisio.serve.temperature import apply_temperature

    a, T, keys = d["all"], float(d["T0"]), list(d["keys"])
    out = []
    for i in idx:
        p = a["p"][i].astype(np.float64)
        if head_applies(task):
            out.append(
                intent_head.apply_intent_head(
                    a["hlp"][i].astype(np.float64), a["h"][i].astype(np.float32), task["head"], keys
                )
            )
            continue
        if task["calibration"].get("applied"):
            p = calibration.apply_task_prior(log_probs(p), task["calibration"], T)
        else:
            p = apply_temperature(p, T)
        if with_head_v2 and head_v2_applies(task):
            p = residual_head.apply_residual_head(p, a["M75"][i].astype(np.float64), task["head_v2"], keys)
        out.append(p)
    return np.asarray(out)


def run_cell(R, tc, cell, d, ns, draws, store):
    from decisio.readout import residual_head

    q = question(d)
    a = d["all"]
    row_of = {s: i for i, s in enumerate(a["ids"])}
    keys, descr = list(d["keys"]), [q.criteria[k] for k in d["keys"]]
    rows = []
    for n in ns:
        if not R.supported(d, n):
            continue
        for r in range(draws):
            lab = np.sort(R.rng(d["stem"], n, r).choice(d["L_idx"], size=min(n, len(d["L_idx"])), replace=False))
            fit, _ = tc.holdout_split(d, lab, f"h2a|{d['stem']}|{n}|{r}")
            test = d["test_idx"]
            Ship, _, H2a = R.make_arms(d, n)
            base, arm = Ship(d).fit_idx(fit), H2a(d).fit_idx(fit)
            P_study, P_study_base = arm.serve(test), base.serve(test)
            t0 = time.time()
            task = register(d, q, fit, n, row_of, store)
            P_here = serve(task, d, test)
            P_here_base = serve(task, d, test, with_head_v2=False)
            on_here = bool(task["head_v2"].get("applied"))
            on_study = getattr(arm, "_h", None) is not None
            row = {
                "cell": cell,
                "n": n,
                "draw": r,
                "K": d["K"],
                "positional": residual_head.positional_options(keys, descr),
                "intent_head": bool(task["head"].get("applied")),
                "intent_head_study": bool(arm.shipped_head),
                "head_on": on_here,
                "head_on_study": on_study,
                "max_dp": float(np.abs(P_here - P_study).max()),
                "max_dp_base": float(np.abs(P_here_base - P_study_base).max()),
                "alpha": float(task["head_v2"].get("alpha", 0.0)),
                "alpha_study": float(arm._h.alpha) if on_study else 0.0,
                "reason": task["head_v2"].get("reason"),
                "sec": round(time.time() - t0, 2),
            }
            if not on_here:
                row["fallback_exact"] = bool(np.array_equal(P_here, P_here_base))
            rows.append(row)
    return rows


def predicate_table(roots):
    """Which stored question files the positional predicate matches: {path: matches}, from each `*/question.json`."""
    from decisio.readout import residual_head

    out = {}
    for root in roots:
        for f in sorted(Path(root).glob("*/question.json")):
            q = json.loads(f.read_text(encoding="utf-8"))
            keys = list(q["keys"])
            descriptions = [(q.get("descriptions") or {}).get(k) for k in keys]
            out[f"{Path(root).name}/{f.parent.name}"] = residual_head.positional_options(keys, descriptions)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study-code", type=Path, help="the offline experiment's code directory (run_h2a.py)")
    ap.add_argument("--read-root", type=Path)
    ap.add_argument("--data-root", type=Path)
    ap.add_argument("--tag")
    ap.add_argument("--cells")
    ap.add_argument("--predicate-roots", nargs="*", help="print which `<root>/*/question.json` the predicate matches")
    ap.add_argument("--ns", default="100,200")
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.predicate_roots:
        for name, hit in predicate_table(a.predicate_roots).items():
            print(f"{name:40s} {'positional' if hit else 'not positional'}")
        return
    if not (a.study_code and a.read_root and a.data_root and a.tag and a.cells and a.out):
        ap.error("--study-code, --read-root, --data-root, --tag, --cells and --out are needed for the parity run")
    os.environ["DECISIO_SRC"] = str(SRC)
    sys.path.insert(0, str(a.study_code))
    # the experiment's modules: run_h2a puts its own helpers (conf_load, tc) on the path when it is imported
    R = importlib.import_module("run_h2a")
    CL, tc = importlib.import_module("conf_load"), importlib.import_module("tc")

    from decisio.serve.tasks import TaskStore

    store = TaskStore(fingerprint="parity")
    a.out.mkdir(parents=True, exist_ok=True)
    ns = tuple(int(x) for x in a.ns.split(","))
    for cell in a.cells.split(","):
        f = a.out / f"{cell}.json"
        if f.exists():
            continue
        d = load_cell(R, CL, cell, a.read_root, a.tag, a.data_root)
        rows = run_cell(R, tc, cell, d, ns, a.draws, store)
        f.write_text(json.dumps(rows))
        for n in ns:
            sub = [x for x in rows if x["n"] == n]
            if sub:
                print(
                    f"{cell:16s} n {n:4d} draws {len(sub):2d} max|dp| {max(x['max_dp'] for x in sub):.3g} "
                    f"on {sum(x['head_on'] for x in sub)}/{sum(x['head_on_study'] for x in sub)} "
                    f"fallback_exact {all(x.get('fallback_exact', True) for x in sub)}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
