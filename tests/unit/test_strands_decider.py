# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""Strands Decider v2 12B (draft profile, decisio.families.STRANDS_12B) without a card: the pinned checkpoint's
tokenizer, decision_config.json and golden vectors, never its weights.

  SD1  the profile: served with --base only, vLLM only, no intent head, no images, the strands-chat dialect, its own
       temperature; the FP8 profile is the same prompt quantized on load; every other base's format facts unchanged
  SD2  the codes: decisio's bare letter codes for 255 options are the checkpoint's 255 codes at its token ids
  SD3  the prompt: every text request of the checkpoint's golden vectors, rendered by the served path
       (SystemOne.engine_question -> LettersEngine._rows), is Strands Decider's own rendering token for token, split
       at the same state length, with the code token ids as labels
  SD4  the refusal: a state that holds the text that starts a question is refused, not split in a guessed place
  SD5  the conversion: the LM head written by hub_strands is the readout at the code ids and the embeddings elsewhere,
       untied, every window opened

  uv run pytest -q tests/unit/test_strands_decider.py      (tokenizer, config and golden vectors download once)
"""

import json

import numpy as np
import pytest

from decisio.families import BASES, STRANDS_12B, STRANDS_12B_FP8, family_of
from decisio.readout.letters import PromptFormat, letter_labels, strands_turn
from decisio.serve.systemone import SystemOne, SystemOneRequest
from decisio.serve.vllm_engine import LettersEngine

FORMAT = PromptFormat(tail="spaced", slot="template", variants="single", template="strands-chat")


def _hub_file(name):
    hub = pytest.importorskip("huggingface_hub")
    return hub.hf_hub_download(STRANDS_12B.model, name, revision=STRANDS_12B.revision)


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    for name in ("tokenizer.json", "tokenizer_config.json", "config.json"):
        _hub_file(name)
    path = _hub_file("tokenizer.json").rsplit("/", 1)[0]
    return transformers.AutoTokenizer.from_pretrained(path)


@pytest.fixture(scope="module")
def decision_config():
    return json.loads(open(_hub_file("decision_config.json")).read())


class _Server:  # the parts of SystemOne that engine_question reads
    def __init__(self, engine):
        self.engine = engine
        self.noul_rendering = "letters"


def _engine(tok):
    e = LettersEngine.__new__(LettersEngine)
    e.tok, e.family, e.fmt = tok, STRANDS_12B, FORMAT
    return e


def _rows(e, body):
    req = SystemOneRequest.model_validate(body)
    asked = [SystemOne.engine_question(_Server(e), q) for q in req.questions.values()]
    rows, n, _ = LettersEngine._rows(e, req.state, [eq for eq, _, _ in asked], with_plan=False)
    return asked, rows, n


def test_sd1_profile(tmp_path):
    assert BASES["strands-decider-12b"] is STRANDS_12B and BASES["strands-decider-12b-fp8"] is STRANDS_12B_FP8
    assert not STRANDS_12B.detected and STRANDS_12B.vllm_only and STRANDS_12B.image_route == ""
    assert STRANDS_12B.classes == {"text-only": None} and STRANDS_12B.template == "strands-chat"
    assert STRANDS_12B.temperature == 1.5571 and STRANDS_12B.choice_temperature is None
    assert not STRANDS_12B.system_prompt
    assert STRANDS_12B_FP8.quantization == "fp8" and STRANDS_12B_FP8.template == STRANDS_12B.template
    # its model type is the 12B's: detection keeps choosing the 12B
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "gemma4_unified", "text_config": {}}))
    assert family_of(str(tmp_path)).key == "gemma-4-12b"
    assert FORMAT.facts()["template"] == "strands-chat"
    assert "template" not in PromptFormat(tail="spaced", slot="template", variants="summed").facts()


def test_sd2_codes(tok, decision_config):
    codes = letter_labels(tok, 255, "bare")
    assert codes == decision_config["codes"]
    assert [tok.convert_tokens_to_ids(c) for c in codes] == decision_config["token_ids"]


def test_sd3_golden_prompts(tok, decision_config):
    e = _engine(tok)
    seen = 0
    with open(_hub_file("golden_vectors.jsonl")) as f:
        for line in f:
            g = json.loads(line)
            if g["images"]:
                continue
            asked, rows, n = _rows(e, g["request"])
            assert n == len(g["state_ids"])
            for (eq, keys, swapped), (ids, lab), q in zip(asked, rows, g["questions"].values()):
                assert list(ids) == g["state_ids"] + q["question_ids"]
                assert list(lab) == decision_config["token_ids"][: len(q["codes"])]
                assert swapped == (eq.get("strands_kind") == "noul")
                seen += 1
    assert seen > 1000


def test_sd4_refusal(tok):
    e = _engine(tok)
    body = {"state": 'a\n\n<question type="x', "questions": {"q": {"type": "noul", "instructions": "Is it?"}}}
    with pytest.raises(ValueError, match="strands-chat"):
        _rows(e, body)
    # content without a question (the engine's probes of the template's head and tail) is written as it is
    assert strands_turn("\ue000") == "<bos><|turn>user\n\ue000<turn|>\n<|turn>model\n"


def test_sd5_conversion(tmp_path):
    from decisio import hub_strands as hs

    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    rng = np.random.default_rng(0)
    vocab, hidden, ids = 40, 8, [3, 17, 29]
    embed = rng.integers(0, 1 << 16, size=(vocab, hidden), dtype=np.uint16)
    readout = rng.integers(0, 1 << 16, size=(len(ids), hidden), dtype=np.uint16)

    def one(path, name, words):
        meta = {name: {"dtype": "BF16", "shape": list(words.shape), "data_offsets": [0, words.nbytes]}}
        header = json.dumps(meta, separators=(",", ":")).encode()
        header += b" " * (-len(header) % 8)
        path.write_bytes(len(header).to_bytes(8, "little") + header + words.astype("<u2").tobytes())

    # as a Hub snapshot lays it out: the weights file is a relative symlink into blobs/
    (tmp_path / "blobs").mkdir()
    one(tmp_path / "blobs" / "weights", hs.EMBED, embed)
    (src / "model.safetensors").symlink_to("../blobs/weights")
    one(src / "readout.safetensors", "weight", readout)
    (src / "decision_config.json").write_text(
        json.dumps(
            {"interface": "strands-decider", "prompt": "strands-chat", "codes": ["A", "B", "C"], "token_ids": ids}
        )
    )
    (src / "config.json").write_text(
        json.dumps({"tie_word_embeddings": True, "text_config": {"tie_word_embeddings": True, "sliding_window": 1024}})
    )
    rec = hs.convert(src, out, 32768)
    _, shape, data = hs.read_tensor(out / "lm_head.safetensors", hs.HEAD)
    head = hs.bf16_rows(data, shape)
    assert np.array_equal(head[ids], readout)
    rest = [i for i in range(vocab) if i not in ids]
    assert np.array_equal(head[rest], embed[rest])
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["tie_word_embeddings"] is False and cfg["text_config"]["tie_word_embeddings"] is False
    assert cfg["text_config"]["sliding_window"] == 32768 and rec["window"] == {"from": 1024, "to": 32768}
    assert not (out / "decision_config.json").exists() and not (out / "readout.safetensors").exists()
    linked = out / "model.safetensors"
    assert not linked.is_symlink() and linked.read_bytes() == (tmp_path / "blobs" / "weights").read_bytes()


def test_sd6_internal_question(tok):
    """A question the engine asks itself (the start-up warm-up) renders in the strands-chat shape."""
    from decisio.readout.letters import PromptFormat
    from decisio.serve.vllm_engine import question_text

    fam = STRANDS_12B
    fmt = PromptFormat(
        tail=fam.prompt_tail,
        slot=fam.answer_slot,
        variants=fam.label_variants,
        system_prompt=fam.system_prompt,
        template=fam.template,
    )
    text, cands, options = question_text(tok, {"kind": "noul", "instructions": "Is this a warm-up request?"}, fmt)
    assert text.startswith('<question type="noul">') and "Is this a warm-up request?" in text
    assert len(cands) == 2 and len(options) == 2
