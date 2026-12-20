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
  SD7  the 31B profile (decisio.families.STRANDS_31B): the 12B's prompt and codes on the 31B's text-only class, its own
       temperature, served with --base only; detection keeps choosing the 31B; SD2 and SD3 hold on its checkpoint
  SD8  the conversion of a sharded checkpoint: every shard linked, the LM head's file added to the index

  uv run pytest -q tests/unit/test_strands_decider.py      (tokenizer, config and golden vectors download once)
"""

import json

import numpy as np
import pytest

from decisio.families import BASES, GEMMA4_31B, STRANDS_12B, STRANDS_12B_FP8, STRANDS_31B, STRANDS_31B_FP8, family_of
from decisio.readout.letters import PromptFormat, letter_labels, strands_turn
from decisio.serve.systemone import SystemOne, SystemOneRequest
from decisio.serve.vllm_engine import LettersEngine

FORMAT = PromptFormat(tail="spaced", slot="template", variants="single", template="strands-chat")


def _hub_file(name, fam=STRANDS_12B):
    hub = pytest.importorskip("huggingface_hub")
    return hub.hf_hub_download(fam.model, name, revision=fam.revision)


@pytest.fixture(scope="module", params=[STRANDS_12B, STRANDS_31B], ids=["12b", "31b"])
def fam(request):
    return request.param


@pytest.fixture(scope="module")
def tok(fam):
    transformers = pytest.importorskip("transformers")
    for name in ("tokenizer.json", "tokenizer_config.json", "config.json"):
        _hub_file(name, fam)
    path = _hub_file("tokenizer.json", fam).rsplit("/", 1)[0]
    return transformers.AutoTokenizer.from_pretrained(path)


@pytest.fixture(scope="module")
def decision_config(fam):
    return json.loads(open(_hub_file("decision_config.json", fam)).read())


class _Server:  # the parts of SystemOne that engine_question reads
    def __init__(self, engine):
        self.engine = engine
        self.noul_rendering = "letters"


def _engine(tok, fam=STRANDS_12B):
    e = LettersEngine.__new__(LettersEngine)
    e.tok, e.family, e.fmt = tok, fam, FORMAT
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


def test_sd3_golden_prompts(fam, tok, decision_config):
    assert decision_config["temperature"] == fam.temperature
    e = _engine(tok, fam)
    seen = 0
    with open(_hub_file("golden_vectors.jsonl", fam)) as f:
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


def test_sd7_31b_profile(tmp_path):
    assert BASES["strands-decider-31b"] is STRANDS_31B and BASES["strands-decider-31b-fp8"] is STRANDS_31B_FP8
    assert not STRANDS_31B.detected and STRANDS_31B.vllm_only and STRANDS_31B.image_route == ""
    assert STRANDS_31B.classes == {"text-only": "DecisioGemma4TextOnly"} and STRANDS_31B.model_types == ("gemma4",)
    assert STRANDS_31B.temperature == 1.6186 and STRANDS_31B.hidden_start == GEMMA4_31B.hidden_start
    assert STRANDS_31B.quantization is None and STRANDS_31B.precision == "bf16"
    assert STRANDS_31B_FP8.quantization == "fp8" and STRANDS_31B_FP8.precision == "fp8"
    for f in (STRANDS_31B, STRANDS_31B_FP8):
        assert f.template == "strands-chat" and not f.system_prompt and f.layout == "plain"
    # its model type is the 31B's: detection keeps choosing the 31B
    cfg = {"model_type": "gemma4", "text_config": {"hidden_size": 5376, "hidden_size_per_layer_input": 0}}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    assert family_of(str(tmp_path)).key == GEMMA4_31B.key


def _bf16_file(path, tensors):
    meta, off = {}, 0
    for name, words in tensors.items():
        meta[name] = {"dtype": "BF16", "shape": list(words.shape), "data_offsets": [off, off + words.nbytes]}
        off += words.nbytes
    header = json.dumps(meta, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    path.write_bytes(
        len(header).to_bytes(8, "little") + header + b"".join(w.astype("<u2").tobytes() for w in tensors.values())
    )


def test_sd8_sharded_conversion(tmp_path):
    from decisio import hub_strands as hs

    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    rng = np.random.default_rng(1)
    vocab, hidden, ids = 40, 8, [5, 11, 30]
    embed = rng.integers(0, 1 << 16, size=(vocab, hidden), dtype=np.uint16)
    layer = rng.integers(0, 1 << 16, size=(hidden, hidden), dtype=np.uint16)
    readout = rng.integers(0, 1 << 16, size=(len(ids), hidden), dtype=np.uint16)
    (tmp_path / "blobs").mkdir()
    _bf16_file(tmp_path / "blobs" / "one", {"model.language_model.layers.0.w": layer})
    _bf16_file(tmp_path / "blobs" / "two", {hs.EMBED: embed})
    (src / "model-00001-of-00002.safetensors").symlink_to("../blobs/one")
    (src / "model-00002-of-00002.safetensors").symlink_to("../blobs/two")
    index = {
        "metadata": {"total_size": embed.nbytes + layer.nbytes},
        "weight_map": {
            "model.language_model.layers.0.w": "model-00001-of-00002.safetensors",
            hs.EMBED: "model-00002-of-00002.safetensors",
        },
    }
    (src / hs.INDEX).write_text(json.dumps(index))
    _bf16_file(src / "readout.safetensors", {"weight": readout})
    (src / "decision_config.json").write_text(
        json.dumps(
            {"interface": "strands-decider", "prompt": "strands-chat", "codes": ["A", "B", "C"], "token_ids": ids}
        )
    )
    (src / "config.json").write_text(
        json.dumps({"tie_word_embeddings": True, "text_config": {"tie_word_embeddings": True, "sliding_window": 1024}})
    )
    rec = hs.convert(src, out, 16384)
    _, shape, data = hs.read_tensor(out / "lm_head.safetensors", hs.HEAD)
    head = hs.bf16_rows(data, shape)
    rest = [i for i in range(vocab) if i not in ids]
    assert np.array_equal(head[ids], readout) and np.array_equal(head[rest], embed[rest])
    for name, blob in (("model-00001-of-00002.safetensors", "one"), ("model-00002-of-00002.safetensors", "two")):
        assert not (out / name).is_symlink() and (out / name).read_bytes() == (tmp_path / "blobs" / blob).read_bytes()
    written = json.loads((out / hs.INDEX).read_text())
    assert written["weight_map"] == {**index["weight_map"], hs.HEAD: "lm_head.safetensors"}
    assert written["metadata"]["total_size"] == index["metadata"]["total_size"] + head.nbytes
    assert sorted(rec["sha256"]["source_model"]) == sorted(set(index["weight_map"].values()))
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["text_config"]["sliding_window"] == 16384 and cfg["text_config"]["tie_word_embeddings"] is False
    with pytest.raises(ValueError, match="convert into an empty folder"):
        hs.convert(src, out, 16384)
