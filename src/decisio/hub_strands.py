# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""A Strands Decider checkpoint as a folder vLLM serves under `--base strands-decider-12b`.

    python -m decisio.hub_strands convert --source DIR --out DIR [--window N]

A Strands Decider v2 checkpoint holds Gemma 4's own decoder (`model.safetensors`, the fine-tuned weights merged in) and
a readout of 255 rows, one per answer code (`readout.safetensors`, `weight` [255, hidden], bf16), that takes the place
of the LM head; its `decision_config.json` names the codes' token ids. The conversion writes:

- `model.safetensors`, unchanged (a hard link where the file system allows one, else a copy);
- `lm_head.safetensors`: an untied LM head, `lm_head.weight` [vocab, hidden] in bf16: the input embeddings, with the
  rows of the 255 code token ids replaced by the readout's rows, bit for bit. decisio reads only the code tokens, so
  the other rows never enter an answer;
- `config.json` with `tie_word_embeddings` false (so the input embeddings stay the model's own) and every layer's
  window opened to `--window` tokens (the checkpoint was trained with no window: its sliding layers keep their shapes
  and positions and see the whole prompt);
- the tokenizer and processor files, and `STRANDS_CONVERT.json` (what was read and written, with sha256s).

The checkpoint's own `decision_config.json` and `readout.safetensors` are not copied: decisio reads a
`decision_config.json` of its own format in a model folder. Standard library, numpy and safetensors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

COPIED = ("tokenizer.json", "tokenizer_config.json", "processor_config.json", "LICENSE", "NOTICE")
EMBED = "model.language_model.embed_tokens.weight"
HEAD = "lm_head.weight"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def bf16_rows(data: bytes, shape) -> "np.ndarray":  # noqa: F821
    """A BF16 tensor's raw bytes as uint16 words [rows, cols]: the conversion copies bits, it never rounds."""
    import numpy as np

    return np.frombuffer(data, dtype="<u2").reshape(shape)


def read_tensor(path: Path, name: str):
    """(dtype, shape, raw bytes) of one tensor of a safetensors file, read from its header and offsets alone."""
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
        if name not in header:
            raise ValueError(f"{path.name} has no tensor {name!r}")
        t = header[name]
        start, end = t["data_offsets"]
        f.seek(8 + n + start)
        return t["dtype"], t["shape"], f.read(end - start)


def head_rows(source: Path) -> tuple[list[int], "np.ndarray", "np.ndarray"]:  # noqa: F821
    """(code token ids, the readout [255, hidden] and the LM head [vocab, hidden] as bf16 words)."""
    import numpy as np

    dc = json.loads((source / "decision_config.json").read_text())
    if dc.get("interface") != "strands-decider" or dc.get("prompt") != "strands-chat":
        raise ValueError(f"{source}: not a strands-chat Strands Decider checkpoint")
    ids = [int(t) for t in dc["token_ids"]]
    if len(ids) != len(set(ids)) or len(ids) != len(dc["codes"]):
        raise ValueError("decision_config.json: the codes' token ids are not one distinct id per code")
    dt, shape, raw = read_tensor(source / "readout.safetensors", "weight")
    if dt != "BF16" or shape[0] != len(ids):
        raise ValueError(f"readout.safetensors weight: {dt} {shape}, expected BF16 [{len(ids)}, hidden]")
    readout = bf16_rows(raw, shape)
    dt, eshape, raw = read_tensor(source / "model.safetensors", EMBED)
    if dt != "BF16" or eshape[1] != shape[1]:
        raise ValueError(f"{EMBED}: {dt} {eshape} against the readout's {shape}")
    head = np.array(bf16_rows(raw, eshape))  # a writable copy
    if max(ids) >= eshape[0]:
        raise ValueError("a code token id is outside the vocabulary")
    head[ids] = readout
    return ids, readout, head


def write_head(path: Path, head) -> None:
    """`lm_head.weight` as one BF16 tensor, written as raw words (no rounding)."""
    meta = {HEAD: {"dtype": "BF16", "shape": list(head.shape), "data_offsets": [0, head.nbytes]}}
    header = json.dumps(meta, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    with path.open("wb") as f:
        f.write(len(header).to_bytes(8, "little"))
        f.write(header)
        f.write(head.astype("<u2").tobytes())


def convert(source: Path, out: Path, window: int) -> dict:
    import numpy as np

    out.mkdir(parents=True, exist_ok=True)
    for stray in ("decision_config.json", "readout.safetensors", "model.safetensors.index.json"):
        if (out / stray).exists():
            raise ValueError(f"{out} already holds {stray}; convert into an empty folder")
    ids, readout, head = head_rows(source)
    dst = out / "model.safetensors"
    if not dst.exists():
        real = (source / "model.safetensors").resolve()  # a Hub snapshot entry is a relative symlink into blobs/
        try:
            os.link(real, dst)
        except OSError:
            shutil.copyfile(real, dst)
    write_head(out / "lm_head.safetensors", head)
    # the head as written, read back: the code rows are the readout's, every other row the embeddings'
    _, _, raw = read_tensor(out / "lm_head.safetensors", HEAD)
    back = bf16_rows(raw, head.shape)
    _, eshape, eraw = read_tensor(source / "model.safetensors", EMBED)
    embed = bf16_rows(eraw, eshape)
    others = np.ones(eshape[0], dtype=bool)
    others[ids] = False
    if not (np.array_equal(back[ids], readout) and np.array_equal(back[others], embed[others])):
        raise AssertionError("the written LM head is not the readout at the codes and the embeddings elsewhere")
    cfg = json.loads((source / "config.json").read_text())
    text = cfg.get("text_config") or cfg
    windows = {"from": text.get("sliding_window"), "to": window}
    cfg["tie_word_embeddings"] = False
    text["tie_word_embeddings"] = False
    text["sliding_window"] = window
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    for name in COPIED:
        if (source / name).exists():
            shutil.copyfile(source / name, out / name)
    record = {
        "source": str(source),
        "codes": len(ids),
        "replaced_rows": len(ids),
        "rows_equal_readout": True,
        "other_rows_equal_embeddings": True,
        "window": windows,
        "tie_word_embeddings": False,
        "sha256": {
            "source_model": sha256(source / "model.safetensors"),
            "source_readout": sha256(source / "readout.safetensors"),
            "source_decision_config": sha256(source / "decision_config.json"),
            "lm_head": sha256(out / "lm_head.safetensors"),
            "config": sha256(out / "config.json"),
        },
    }
    (out / "STRANDS_CONVERT.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m decisio.hub_strands")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="a Strands Decider checkpoint as a folder vLLM serves")
    c.add_argument("--source", required=True, type=Path, help="the checkpoint folder (a hub snapshot)")
    c.add_argument("--out", required=True, type=Path)
    c.add_argument("--window", type=int, default=32768, help="every layer's window, at least the served context")
    a = ap.parse_args(argv)
    print(json.dumps(convert(a.source, a.out, a.window), indent=2))


if __name__ == "__main__":
    main()
