# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""The Qwen4-35B-A3B base (model type qwen4_moe), read on vLLM's own class: no model, no network, no vLLM.

Q1  detection: the checkpoint's config.json (the bf16 one and the block-FP8 one) names this base; a Qwen3.5 or Qwen3.6
    checkpoint, and another hidden size, do not
Q2  `--base qwen4-35b-a3b` resolves: the family, the header layout, no padding, the small base's prompt format, the FP8
    checkpoint loaded as stored, tuned repositories refused (there is none)
Q3  no model class of its own: the default is vLLM's own (`view`) with no intent head, any other class is refused, and
    a base with a class keeps its default
Q4  the server never turns on running the checkpoint's own tokenizer code
Q5  `--images on` is refused for it (the route is not wired), and the vLLM plugin knows no architecture of it

  uv run pytest -q tests/unit/test_qwen4_base.py
"""

import json
from types import SimpleNamespace

import pytest

from decisio import hub
from decisio.families import BASES, QWEN4_35B, declares_fp8, family_of, matches
from decisio.serve import vllm_engine as ve

CONFIG = {
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "model_type": "qwen4_moe",
    "language_model_only": False,
    "text_config": {"model_type": "qwen4_moe_text", "hidden_size": 2048, "num_hidden_layers": 40, "num_experts": 256},
    "vision_config": {"model_type": "qwen4_moe_vision", "out_hidden_size": 2048},
}
FP8_QUANT = {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128]}


def directory(tmp_path, config=CONFIG, name="q4"):
    d = tmp_path / name
    d.mkdir()
    (d / "config.json").write_text(json.dumps(config))
    return d


def args_for(model=None, **kw):
    a = dict(
        backend="vllm", base="qwen4-35b-a3b", model=model, revision=None, prompt_tail=None, answer_slot=None,
        label_variants=None, system_prompt=None, pad_to=None, served_name=None, noul_rendering=None, temperature=None,
        temperature_choice=None,
    )  # fmt: skip
    return SimpleNamespace(**{**a, **kw})


def test_q1_detection(tmp_path):
    assert matches(QWEN4_35B, CONFIG) and family_of(str(directory(tmp_path))) is QWEN4_35B
    fp8 = {**CONFIG, "quantization_config": FP8_QUANT}
    assert declares_fp8(fp8) and family_of(str(directory(tmp_path, fp8, "fp8"))) is QWEN4_35B
    assert not matches(QWEN4_35B, {**CONFIG, "model_type": "qwen3_5_moe"})
    assert not matches(QWEN4_35B, {**CONFIG, "text_config": {**CONFIG["text_config"], "hidden_size": 4096}})
    for other in BASES.values():
        assert other is QWEN4_35B or not matches(other, CONFIG)


def test_q2_resolution(tmp_path):
    a = args_for(str(directory(tmp_path)))
    fam, fmt = ve.resolve_base(a)
    assert fam is QWEN4_35B and fam.key == "qwen4-35b-a3b" and a.revision == QWEN4_35B.revision or a.revision is None
    assert (fmt.tail, fmt.slot, fmt.variants, bool(fmt.system_prompt)) == ("spaced", "template", "summed", True)
    assert a.pad_to == "none" and a.served_name == "decisio-qwen4-35b-a3b-letters" and not a.fp8_weights
    fp8 = args_for(str(directory(tmp_path, {**CONFIG, "quantization_config": FP8_QUANT}, "fp8")))
    ve.resolve_base(fp8)
    assert fp8.fp8_weights is True  # loaded as the checkpoint stores it: vLLM reads its block-FP8 config
    assert fam.quantization is None and QWEN4_35B.layout == "header" and QWEN4_35B.vllm_only


def test_q2_no_repository_and_no_tuned_base():
    assert "qwen4-35b-a3b" not in hub.TUNED_BASES and QWEN4_35B.model not in hub.PINNED_REVISIONS
    assert QWEN4_35B.model not in hub.REPOSITORIES.values()


def test_q3_the_default_is_vllms_own_class():
    assert QWEN4_35B.classes == {}
    assert ve.resolve_head_mode(None, False, QWEN4_35B) == ("view", None)
    assert ve.resolve_head_mode("view", False, QWEN4_35B) == ("view", None)
    assert ve.resolve_head_mode(None, True, QWEN4_35B) == ("view", None)
    for refused in ("hidden-readout", "text-only"):
        with pytest.raises(ValueError, match="no decisio model class"):
            ve.resolve_head_mode(refused, False, QWEN4_35B)
    # the other bases are as they were
    assert ve.resolve_head_mode(None, False, BASES["qwen3.5-4b"]) == ("hidden-readout", "single-engine")
    assert ve.resolve_head_mode(None, False) == ("hidden-readout", "single-engine")
    assert ve.resolve_head_mode(None, True, BASES["gemma-4-12b"]) == (None, None)


def test_q3_view_needs_no_plugin():
    """`view` returns the engine's own keyword arguments before the plugin is looked at (a vLLM other than 0.31.0
    registers nothing)."""
    a = SimpleNamespace(engine='{"kv_cache_dtype": "nvfp4"}', model_class="view")
    assert ve.engine_kwargs(a) == {"kv_cache_dtype": "nvfp4"}


def test_q4_the_server_never_runs_checkpoint_code_itself():
    """The checkpoint's tokenizer is code in its repository; running it is the operator's choice in `--engine`
    (test_vllm_exposure X3 holds the source free of it), so the family sets nothing."""
    assert not hasattr(QWEN4_35B, "trust_remote_code")


def test_q5_images_are_refused(tmp_path):
    a = args_for(str(directory(tmp_path)), images="on", image_budget=None)
    a.family, _ = ve.resolve_base(a)
    assert not a.family.image_route and not a.family.image_classes
    with pytest.raises(ValueError, match="--images on is for"):
        ve.resolve_images(a)
