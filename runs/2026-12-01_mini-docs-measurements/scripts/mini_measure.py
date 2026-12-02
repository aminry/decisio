"""Measurements of a decisio server for Decisio-mini-4b-v1: texts of mixed length, pictures, and /health.

    python mini_measure.py PORT OUT.json [--docs DIR] [--texts N] [--served NAME]

One request at a time. The 500 texts are paragraphs of decisio's own English documentation (the docs/ folder of the
checkout), cut to lengths drawn with a fixed seed: 60% of 100 to 400 words, 30% of 400 to 1,500, 10% of 1,500 to 4,500.
Each text is asked the three questions of the model card (a yes/no, a choice among four, a score on four levels).
The pictures are generated 512 by 512 scenes, new to the server each time; a request holds 1, 4 or 16 of them.
"""

import argparse
import base64
import io
import json
import random
import statistics
import time
import urllib.request
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("port")
ap.add_argument("out")
ap.add_argument("--docs", default=str(Path(__file__).resolve().parent / "docs"))
ap.add_argument("--texts", type=int, default=500)
ap.add_argument("--pictures", type=int, default=10, help="requests per picture count (0: none)")
ap.add_argument("--counts", default="1,4,16", help="pictures per request")
ap.add_argument("--maxlen", type=int, default=0, help="skip texts of more words than this (0: none)")
a = ap.parse_args()
BASE = f"http://127.0.0.1:{a.port}"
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


def post(body):
    req = urllib.request.Request(
        BASE + "/v1/systemone", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    t = time.perf_counter()
    r = json.load(urllib.request.urlopen(req, timeout=600))
    return (time.perf_counter() - t) * 1000, r


def get(path):
    return json.load(urllib.request.urlopen(BASE + path, timeout=60))


def pct(xs, q):
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


out = {"health_before": get("/health")}
words = []
for p in sorted(Path(a.docs).rglob("*.md")):
    words += [w for w in p.read_text(errors="ignore").split() if not w.startswith(("|", "```", "<"))]
rng = random.Random(0)
texts = []
for i in range(a.texts):
    u = rng.random()
    lo, hi = (100, 400) if u < 0.6 else (400, 1500) if u < 0.9 else (1500, 4500)
    n = rng.randint(lo, hi)
    s = rng.randint(0, len(words) - n - 1)
    texts.append(" ".join(words[s : s + n]))
if a.maxlen:
    texts = [t for t in texts if len(t.split()) <= a.maxlen]
post({"state": texts[0], "questions": Q})  # one warm-up
ms, lens = [], []
for t in texts:
    d, r = post({"state": t, "questions": Q})
    ms.append(d)
    lens.append(len(t.split()))
out["text"] = {
    "n": len(ms),
    "median_ms": statistics.median(ms),
    "p95_ms": pct(ms, 0.95),
    "p99_ms": pct(ms, 0.99),
    "words_median": statistics.median(lens),
    "words_max": max(lens),
}
if a.pictures:
    from PIL import Image, ImageDraw

    prng = random.Random(1)

    def pic():
        im = Image.new("RGB", (512, 512), tuple(prng.randint(180, 250) for _ in range(3)))
        d = ImageDraw.Draw(im)
        for _ in range(6):
            x, y = prng.randint(0, 400), prng.randint(0, 400)
            c = tuple(prng.randint(0, 200) for _ in range(3))
            (d.ellipse if prng.random() < 0.5 else d.rectangle)(
                (x, y, x + prng.randint(40, 110), y + prng.randint(40, 110)), fill=c
            )
        b = io.BytesIO()
        im.save(b, "PNG")
        return base64.b64encode(b.getvalue()).decode()

    out["pictures"] = {}
    for n in [int(c) for c in a.counts.split(",")]:
        ds = []
        for _ in range(a.pictures):
            assets = {f"P{i}": {"type": "image", "format": "png", "data_base64": pic()} for i in range(n)}
            state = "The pictures: " + " ".join(f"P{i}" for i in range(n))
            d, r = post(
                {
                    "state": state,
                    "questions": {
                        "shape": {"type": "noul", "instructions": "Is there a red shape in the first picture?"}
                    },
                    "assets": assets,
                }
            )
            ds.append(d)
        out["pictures"][str(n)] = {"median_ms": statistics.median(ds), "runs": a.pictures}
out["health_after"] = get("/health")
json.dump(out, open(a.out, "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if not k.startswith("health")}, indent=1))
