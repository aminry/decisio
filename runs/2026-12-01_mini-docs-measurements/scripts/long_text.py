"""The longest text a server reads: grows a text of decisio's docs until the prompt
is near a target, then one over the limit.
python long_text.py PORT OUT.json [--target 32700] [--docs DIR]"""

import argparse
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("port")
ap.add_argument("out")
ap.add_argument("--target", type=int, default=32700)
ap.add_argument("--over", type=int, default=33600)
ap.add_argument("--docs", default="docs")
a = ap.parse_args()
B = f"http://127.0.0.1:{a.port}"
words = []
for p in sorted(Path(a.docs).rglob("*.md")):
    words += [w for w in p.read_text(errors="ignore").split() if not w.startswith(("|", "```", "<"))]
Q = {"urgent": {"type": "noul", "instructions": "Needs an answer within the hour?"}}


def ask(n):
    body = json.dumps({"state": " ".join(words[:n]), "questions": Q}).encode()
    req = urllib.request.Request(B + "/v1/systemone", data=body, headers={"Content-Type": "application/json"})
    t = time.perf_counter()
    try:
        r = json.load(urllib.request.urlopen(req, timeout=900))
        return {"status": 200, "ms": (time.perf_counter() - t) * 1000, "tokens": r["usage"]["input_tokens"], "words": n}
    except urllib.error.HTTPError as e:
        return {"status": e.code, "detail": e.read().decode()[:300], "words": n}


def mem():
    return json.load(urllib.request.urlopen(B + "/health")).get("memory", {})


res = {}
n = int(a.target / 1.35)
for _ in range(8):
    r = ask(n)
    tok = (
        r.get("tokens") or int(m.group(1).replace(",", ""))
        if (m := re.search(r"is ([\d,]+) tokens", r.get("detail", ""))) or r.get("tokens")
        else None
    )
    if tok is None:
        n = int(n * 0.9)
        continue
    if r["status"] == 200 and abs(tok - a.target) < 0.01 * a.target:
        break
    n = int(n * a.target / tok)
res["near_target"] = ask(n)
res["memory_after"] = mem()
tok = res["near_target"].get("tokens", a.target)
res["over"] = ask(int(n * a.over / tok))
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "memory_after"}, indent=1))
