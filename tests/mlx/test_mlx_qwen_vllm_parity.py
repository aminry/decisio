# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""Qwen3.5-4B on a Mac against decisio on vLLM, through the served request path (`/v1/systemone`), at an image budget.

Two reads, each against the vLLM reads of the same requests (JSON lines, as the card session writes them):

  budget  the image decision questions (`{"id", "answers": {"q": ...}}` per request, the bodies from the image set's
          `images.jsonl`, `request` plus its asset files): the same top answer on at least 97% and the mean |dp| at most
          0.03 over the first N questions
  box     Box questions (`{"id", "answer": {"type": "box", ...}}` per request, bodies from the eval set's `wire/`):
          the two boxes agree (IoU between them) at 0.5 or more on at least 80%, the mean absolute difference of the
          four edges is at most 0.05, and the Mac's boxes are right (IoU >= 0.5 with the truth) on at most 3 items
          fewer than vLLM's out of the first N

The server is started here, under the machine's memory guard (run it on its own; the server holds the model):

  DECISIO_QWEN_PARITY_MODEL=tachara-ai/Decisio-mini-4b-v1-mlx8 DECISIO_QWEN_PARITY_BUDGET=560 \\
  DECISIO_QWEN_PARITY_SET=<images.jsonl> DECISIO_QWEN_PARITY_ROOT=<its evalset folder> \\
  DECISIO_QWEN_PARITY_VLLM=<vLLM images.jsonl> [DECISIO_QWEN_PARITY_N=120] \\
  uv run pytest -q -m mlx_model tests/mlx/test_mlx_qwen_vllm_parity.py -k budget

  DECISIO_QWEN_PARITY_MODEL=... DECISIO_QWEN_PARITY_BUDGET=1120 DECISIO_QWEN_PARITY_EVALSET=<eval set folder> \\
  DECISIO_QWEN_PARITY_VLLM_BOX=<vLLM answers.jsonl> [DECISIO_QWEN_PARITY_N=40] \\
  uv run pytest -q -m mlx_model tests/mlx/test_mlx_qwen_vllm_parity.py -k box

The tuned repository's yes/no commit rule is switched off (`--no-noul-commit`), as in
tests/mlx/test_mlx_images_vllm_parity.py: it would turn a near-tie into a 0.60 gap, so the vLLM reads are taken the
same way.
"""

import base64
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request

import numpy as np
import pytest

pytestmark = [pytest.mark.mlx_model]
MODEL = os.environ.get("DECISIO_QWEN_PARITY_MODEL")
BUDGET = os.environ.get("DECISIO_QWEN_PARITY_BUDGET", "560")
N = int(os.environ.get("DECISIO_QWEN_PARITY_N", "0"))
needs = lambda *keys: pytest.mark.skipif(  # noqa: E731
    not (MODEL and all(os.environ.get(k) for k in keys)), reason=f"{', '.join(('DECISIO_QWEN_PARITY_MODEL',) + keys)}"
)


@pytest.fixture(scope="module")
def server():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    cmd = [
        sys.executable,
        "-m",
        "decisio.serve.vllm_engine",
        "--backend",
        "mlx",
        "--base",
        MODEL,
        "--images",
        "on",
        "--image-budget",
        BUDGET,
        "--no-noul-commit",
        "--port",
        str(port),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(240):
            if proc.poll() is not None:
                pytest.fail(f"the server exited with {proc.returncode}")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
                break
            except OSError:
                time.sleep(2)
        yield port
    finally:
        proc.terminate()
        proc.wait(timeout=60)


def post(port, body):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/systemone",
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json", "x-decisio-client": "test"},
    )
    return json.loads(urllib.request.urlopen(req, timeout=900).read())


def jsonl(path):
    return [json.loads(line) for line in open(path)]


def probs(answer):
    if answer["type"] == "noul":
        return np.array([answer["noul"], 1 - answer["noul"]])
    return np.array([answer["probabilities"][k] for k in sorted(answer["probabilities"])])


def body_of(item, root):
    r = item["request"]
    assets = {}
    for k, a in (r.get("assets") or {}).items():
        data = open(os.path.join(root, a["file"]), "rb").read()
        assets[k] = {"type": "image", "format": a.get("format", "png"), "data_base64": base64.b64encode(data).decode()}
    return {"state": r["state"], "questions": r["questions"], **({"assets": assets} if assets else {})}


@needs("DECISIO_QWEN_PARITY_SET", "DECISIO_QWEN_PARITY_ROOT", "DECISIO_QWEN_PARITY_VLLM")
def test_budget_the_mac_reads_what_vllm_reads_at_the_same_budget(server):
    items = jsonl(os.environ["DECISIO_QWEN_PARITY_SET"])
    ref = {r["id"]: r["answers"]["q"] for r in jsonl(os.environ["DECISIO_QWEN_PARITY_VLLM"])}
    items = [i for i in items if i["id"] in ref][: N or len(items)]
    rows = []
    for it in items:
        mine = probs(post(server, body_of(it, os.environ["DECISIO_QWEN_PARITY_ROOT"]))["answers"]["q"])
        theirs = probs(ref[it["id"]])
        rows.append((it["id"], float(np.abs(mine - theirs).max()), int(np.argmax(mine) == np.argmax(theirs))))
    same = sum(r[2] for r in rows) / len(rows)
    dp = [r[1] for r in rows]
    print(
        "PARITY",
        json.dumps({"budget": BUDGET, "n": len(rows), "same_top": same, "mean": float(np.mean(dp)), "max": max(dp)}),
    )
    assert same >= 0.97 and float(np.mean(dp)) <= 0.03, rows


def iou(a, b):
    x0, x1 = max(a["left"], b["left"]), min(a["right"], b["right"])
    y0, y1 = max(a["top"], b["top"]), min(a["bottom"], b["bottom"])
    i = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    u = (a["right"] - a["left"]) * (a["bottom"] - a["top"]) + (b["right"] - b["left"]) * (b["bottom"] - b["top"]) - i
    return i / u if u > 0 else 0.0


@needs("DECISIO_QWEN_PARITY_EVALSET", "DECISIO_QWEN_PARITY_VLLM_BOX")
def test_box_the_mac_writes_the_box_vllm_writes(server):
    evalset = os.environ["DECISIO_QWEN_PARITY_EVALSET"]
    ref = {r["id"]: r["answer"] for r in jsonl(os.environ["DECISIO_QWEN_PARITY_VLLM_BOX"])}
    truth = {}
    for part in "SR":
        for it in jsonl(f"{evalset}/{part}/items.jsonl"):
            if it["id"] in ref:
                truth[it["id"]] = it["truth"]["q"]["box"]
    ids = sorted(truth)[:: max(1, len(truth) // (N or len(truth)))][: N or len(truth)]
    agree, diff, mac_right, vllm_right, n = [], [], 0, 0, 0
    for i in ids:
        body = {**json.load(open(f"{evalset}/wire/{i}.json")), "layout": "plain"}
        mine = post(server, body)["answers"]["q"]["box"]
        theirs = ref[i]["box"]
        agree.append(iou(mine, theirs))
        diff.append(np.mean([abs(mine[k] - theirs[k]) for k in ("top", "bottom", "left", "right")]))
        if truth[i] is not None:
            n += 1
            mac_right += iou(mine, truth[i]) >= 0.5
            vllm_right += iou(theirs, truth[i]) >= 0.5
    report = {
        "budget": BUDGET,
        "items": len(ids),
        "agree_iou_05": float(np.mean([a >= 0.5 for a in agree])),
        "mean_iou_between": float(np.mean(agree)),
        "mean_edge_diff": float(np.mean(diff)),
        "present": n,
        "mac_right": int(mac_right),
        "vllm_right": int(vllm_right),
    }
    print("PARITY", json.dumps(report))
    assert report["agree_iou_05"] >= 0.8 and report["mean_edge_diff"] <= 0.05, report
    assert mac_right >= vllm_right - 3, report
