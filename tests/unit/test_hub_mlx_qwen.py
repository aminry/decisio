# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""An MLX conversion of the tuned qwen3.5-4b (a full fine-tune) as a tuned repository, served by `--backend mlx`:

X1  `tuned_config` writes the MLX weights section and the conversion record beside the blend: the file passes the
    checks, the weights method names the trained weights and the blend (there is no adapter or merge), and the adapter
    bases' published wording is unchanged
X2  the command: `tuned-config --base qwen3.5-4b --trained-weights --blend-lambda --mlx-conversion` writes a file
    `check` accepts
X3  served from a directory: a server for vLLM refuses the repository, and `--backend mlx` takes it with the
    repository's temperatures, commit setting, layout, calculator format and cascade reader, as the bf16 repository
    gives them on vLLM
X4  the base on the MLX engine: not refused for `--backend mlx`, its official tokenizer's sha256 known, its measured
    working set given

  uv run pytest -q tests/unit/test_hub_mlx_qwen.py
"""

import json

import pytest
from test_hub_tuned_qwen import BLEND, FORMAT, TAGGER, TEMPS, THRESHOLDS, at_start, build_qwen, safetensors

from decisio import hub
from decisio.families import BASES
from decisio.serve import vllm_engine as ve

FAM = BASES["qwen3.5-4b"]
CONVERSION = {"tool": "mlx-lm", "tool_version": "0.32.2", "format": "mlx", "bits": 8, "group_size": 64}
AS_STORED = {**BLEND, "lambda": 1.0, "precision": "bf16", "output": "bf16", "rounding": "none"}


def build_mlx(**over):
    return build_qwen(**{"blend": dict(AS_STORED), "conversion": dict(CONVERSION), **over})


def write_mlx_dir(tmp_path, bits=8, group=64, name="mlx"):
    d = tmp_path / name
    d.mkdir()
    (d / "model.safetensors").write_bytes(b"w")
    (d / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "quantization": {"bits": bits, "group_size": group, "mode": "affine"}})
    )
    return d


# ---- X1 -------------------------------------------------------------------------------------------------------------


def test_x1_the_conversion_record_beside_the_blend():
    c = build_mlx()
    w = c["weights"]
    assert (w["dtype"], w["quantization"], w["bits"], w["group_size"]) == ("mlx_affine", "mlx-8bit", 8, 64)
    assert w["method"].startswith("the tuned model's weights converted to MLX (8-bit affine quantization")
    assert "the trained weights' sha256, the blend and the converted files are listed in `tuned`" in w["method"]
    assert "adapter" not in w["method"] and "merge" not in w["method"]
    assert c["tuned"]["conversion"] == CONVERSION and c["tuned"]["blend"] == AS_STORED
    assert "adapter" not in c["tuned"] and "merge" not in c["tuned"]
    assert hub.check_profile(c, FAM) == []
    hub.check_sections(c)
    plain = build_qwen(blend=dict(AS_STORED))
    assert plain["weights"]["dtype"] == "bfloat16" and hub.defaults_sha256(plain) != hub.defaults_sha256(c)
    assert hub.defaults_sha256(build_mlx(conversion={**CONVERSION, "bits": 6})) != hub.defaults_sha256(c)


def test_x1_the_adapter_bases_keep_their_published_wording():
    method = hub.weights_of_tuned("gemma-4-12b", conversion={**CONVERSION, "bits": 6})["method"]
    assert method == (
        "the tuned model's merged weights converted to MLX (6-bit affine quantization, group size 64) by mlx-lm "
        "0.32.2, not by decisio; decisio's `--backend mlx` serves it; the adapter, its revision, the merge and the "
        "converted files are listed in `tuned`"
    )


def test_x1_a_weights_section_that_is_not_the_conversions_is_refused():
    c = build_mlx()
    c["weights"]["bits"] = 4
    with pytest.raises(ValueError, match="differs at weights.bits"):
        hub.check_sections(c)


# ---- X2 -------------------------------------------------------------------------------------------------------------


def test_x2_the_command_writes_a_file_check_accepts(tmp_path):
    trained = safetensors(tmp_path / "trained.safetensors", [f"model.layers.{i}.mlp.up_proj.weight" for i in range(3)])
    d = write_mlx_dir(tmp_path)
    temps = tmp_path / "temps.json"
    temps.write_text(json.dumps({"schema": "decisio.adapter/1", "temperatures": TEMPS, "layout": "header"}))
    thresholds = tmp_path / "thresholds.json"
    thresholds.write_text(json.dumps(THRESHOLDS))
    out = tmp_path / "decision_config.json"
    argv = [
        "tuned-config", "--base", "qwen3.5-4b", "--temperatures", str(temps), "--noul-commit",
        "--noul-commit-basis", "with the commit rule", "--calculator", FORMAT, "--calculator-reader", "cascade",
        "--calculator-tagger", TAGGER, "--calculator-thresholds", str(thresholds),
        "--trained-weights", str(trained), "--blend-lambda", "1", "--weights-dir", str(d), "--out", str(out),
        "--mlx-conversion", "mlx-lm@0.32.2", "--mlx-bits", "8", "--mlx-group-size", "64",
    ]  # fmt: skip
    assert hub.main(argv) == 0
    c = json.loads(out.read_text())
    assert c["weights"]["dtype"] == "mlx_affine" and c["tuned"]["conversion"] == CONVERSION
    assert c["tuned"]["blend"]["trained_tensors"] == 3
    assert set(c["tuned"]["files"]) == {"model.safetensors", "config.json"}
    (d / hub.FILE).write_text(out.read_text())
    assert hub.main(["check", str(d / hub.FILE), "--weights-dir", str(d)]) == 0


# ---- X3 -------------------------------------------------------------------------------------------------------------


def test_x3_vllm_refuses_the_mlx_repository_and_mlx_serves_its_defaults(tmp_path):
    d = write_mlx_dir(tmp_path, name="repo")
    (d / hub.FILE).write_text(json.dumps(build_mlx()))
    assert hub.open_repository(str(d)).mlx is True
    with pytest.raises(ValueError, match="MLX conversion.*--backend mlx"):
        ve.resolve_base(ve.build_parser().parse_args(["--base", str(d)]))
    args = ve.build_parser().parse_args(["--backend", "mlx", "--base", str(d)])
    fam, fmt = at_start(args)
    assert fam is FAM and args.model == str(d) and fmt.layout == "header"
    assert (args.temperature_choice, args.temperature_noul, args.temperature_score) == (1.623, 2.216, 2.216)
    assert args.noul_commit is True and args.calculator_version == FORMAT and args.calculator_reader == "cascade"
    assert args.calculator_tagger == TAGGER and args.calculator_reader_source == "repository"
    assert args.repository["tuned"]["conversion"] == CONVERSION


# ---- X4 -------------------------------------------------------------------------------------------------------------


def test_x4_the_base_on_the_mlx_engine():
    from decisio.serve.mlx_engine import TOKENIZER_SHA256

    assert not FAM.vllm_only and FAM.mlx_working_gb > 0
    assert TOKENIZER_SHA256["qwen3.5-4b"] == TOKENIZER_SHA256["qwen3.6-35b-a3b"]
    assert "qwen3.5-4b" in hub.MLX_BASES
    hub.check_conversion(CONVERSION, "qwen3.5-4b")
