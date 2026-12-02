"""Accuracy and calibration error of the tuned 4B by question type on the 800 held-out questions.

python per_type.py KEYS.json TUNED_READS.jsonl.gz BASE_READS.jsonl.gz

The reads hold each item's option log-probabilities at temperature 1; the key file holds each item's question type.
The temperatures of a flavor are applied to the log-probabilities (divided by the temperature, renormalised).
ECE: 15 equal-width bins on the top probability.
"""

import collections
import gzip
import json
import math
import sys

KEYS, TUNED, BASE = sys.argv[1:4]
keys = json.load(open(KEYS))


def load(path):
    return {r["id"]: r for r in map(json.loads, gzip.open(path, "rt"))}


tuned, base = load(TUNED), load(BASE)
held = [i for i, v in keys.items() if v["tier"].startswith("HELD800") and i in tuned and i in base]


def probs(lab, t):
    z = [x / t for x in lab]
    m = max(z)
    e = [math.exp(x - m) for x in z]
    s = sum(e)
    return [x / s for x in e]


def ece(rows, bins=15):
    total = 0.0
    for b in range(bins):
        sel = [(c, a) for c, a in rows if b / bins <= c and (c < (b + 1) / bins or b == bins - 1)]
        if sel:
            gap = sum(c for c, _ in sel) / len(sel) - sum(a for _, a in sel) / len(sel)
            total += len(sel) / len(rows) * abs(gap)
    return total


def run(model, temps):
    out = collections.defaultdict(list)
    for i in held:
        r = model[i]
        kind = keys[i]["type"]
        p = probs(r["lab"], temps["choice"] if kind == "choice" else temps["other"])
        top = r["top"]
        out[kind].append((p[top], int(top == r["gold"])))
        out["all"].append((p[top], int(top == r["gold"])))
    return out


def summary(rows):
    return {
        kind: {"n": len(v), "acc": round(100 * sum(a for _, a in v) / len(v), 1), "ece": round(100 * ece(v), 1)}
        for kind, v in rows.items()
    }


FLAVORS = {"calibrated": {"choice": 1.337, "other": 1.861}, "commit": {"choice": 1.623, "other": 2.216}}
result = {"n": len(held), "types": dict(collections.Counter(keys[i]["type"] for i in held))}
for name, temps in FLAVORS.items():
    result[name] = summary(run(tuned, temps))
result["base_at_its_own_temperature_1"] = summary(run(base, {"choice": 1.0, "other": 1.0}))
print(json.dumps(result, indent=1))
