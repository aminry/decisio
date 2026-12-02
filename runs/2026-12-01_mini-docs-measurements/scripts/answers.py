"""Answers to the same 100 texts (decisio's docs, fixed seed, at most 3,500 words)
with the three card questions, to compare servers.
python answers.py PORT OUT.json [--model NAME] [--docs DIR]"""

import argparse
import json
import random
import urllib.request
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("port")
ap.add_argument("out")
ap.add_argument("--model")
ap.add_argument("--docs", default="docs")
ap.add_argument("--n", type=int, default=100)
a = ap.parse_args()
Q = {
    "urgent": {"type": "noul", "instructions": "Needs an answer within the hour?"},
    "category": {
        "type": "choice",
        "instructions": "Which team should handle it?",
        "criteria": {
            "billing": "Invoices, payments, refunds",
            "access": "Login, passwords, permissions",
            "bug": "The product behaves wrongly",
            "other": None,
        },
    },
    "severity": {
        "type": "score",
        "instructions": "How severe is it?",
        "criteria": ["none", "minor", "major", "critical"],
    },
}
words = []
for p in sorted(Path(a.docs).rglob("*.md")):
    words += [w for w in p.read_text(errors="ignore").split() if not w.startswith(("|", "```", "<"))]
rng = random.Random(7)
texts = []
while len(texts) < a.n:
    u = rng.random()
    lo, hi = (100, 400) if u < 0.6 else (400, 1500) if u < 0.9 else (1500, 3500)
    n = rng.randint(lo, hi)
    s = rng.randint(0, len(words) - n - 1)
    texts.append(" ".join(words[s : s + n]))
out = []
for t in texts:
    body = {"state": t, "questions": Q}
    if a.model:
        body["model"] = a.model
    req = urllib.request.Request(
        f"http://127.0.0.1:{a.port}/v1/systemone",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    r = json.load(urllib.request.urlopen(req, timeout=900))
    out.append(r.get("answers", r))
json.dump(out, open(a.out, "w"))
