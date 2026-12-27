# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""The unit tests' fake tokenizers give the same tokens in every process (issue #655).

F1  the shared FakeTok (tests/unit/fake_tok.py) gives distinct single-token letter labels up to the wire format's
    cap, the same in a process with another hash salt
F2  no `encode` of a test tokenizer calls Python's `hash()`, which is salted per process
"""

import ast
import json
import subprocess
import sys
from pathlib import Path

from fake_tok import FakeTok

from decisio.readout.letters import MAX_LABELS, letter_labels

HERE = Path(__file__).parent
PROBE = (
    "import json, sys; sys.path.insert(0, {here!r}); from fake_tok import FakeTok; "
    "from decisio.readout.letters import letter_labels; t = FakeTok(); "
    "print(json.dumps([t.encode(' ' + c) for c in letter_labels(t, {k})]))"
)


def test_f1_letter_labels_are_distinct_single_tokens_in_every_process():
    tok = FakeTok()
    labels = letter_labels(tok, MAX_LABELS)
    ids = [tok.encode(" " + c) for c in labels]
    assert all(len(i) == 1 for i in ids) and len({i[0] for i in ids}) == MAX_LABELS
    for salt in ("0", "648"):  # 648: a salt under which the old hash()-based tokenizer gave E and C one token
        out = subprocess.run(
            [sys.executable, "-c", PROBE.format(here=str(HERE), k=MAX_LABELS)],
            env={"PYTHONHASHSEED": salt, "PATH": ""},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert json.loads(out) == ids


def test_f2_no_test_tokenizer_encodes_with_the_salted_hash():
    found = []
    for path in sorted(HERE.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.FunctionDef) and node.name == "encode":
                for call in ast.walk(node):
                    if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "hash":
                        found.append(f"{path.name}:{call.lineno}")
    assert not found, found
