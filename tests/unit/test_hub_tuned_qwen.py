# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""A tuned qwen3.5-4b repository: a full fine-tune, recorded by `tuned.blend` in place of an adapter and a merge, with
the defaults of any tuned model (the calculator's among them).

Q1  the file: bf16 weights, the blend's facts (the trained file's sha256 and tensor count, lambda, and the arithmetic:
    the trained tensors as stored at lambda 1, an fp32 blend rounded once to bf16 below it), the base's profile
    unchanged; a malformed blend, an adapter record on the full fine-tune and a blend record on an adapter base are
    refused
Q2  `tuned-config --base qwen3.5-4b --trained-weights --blend-lambda` writes a file `check` accepts; the adapter flags
    are refused for it and needed for the other bases
Q3  served from a directory: the family is qwen3.5-4b, and the repository's temperatures, commit setting, layout,
    calculator format and cascade reader reach the arguments with no flag; a flag still beats them
Q4  the repository serves exactly the settings of the earlier start command, which gave each of them as a flag (the
    calculator format through a flag decisio does not have: the reason for the record)
Q5  an older decisio refuses it by its base; the defaults digest follows the blend
Q6  it can be a flavor (commit, calibrated) as a tuned 12B can, and the published tuned 4B is pinned

  uv run pytest -q tests/unit/test_hub_tuned_qwen.py
"""

import hashlib
import json
import struct

import pytest
from test_hub_tuned import ADAPTER_SHA, BASIS, CONFIG_SHA

from decisio import hub
from decisio.families import BASES
from decisio.serve import vllm_engine as ve

FAM = BASES["qwen3.5-4b"]
TRAINED_SHA = hashlib.sha256(b"trained tensors").hexdigest()
FORMAT = "calc-v1+time-v1"
TAGGER = "owner/tagger@0123456789abcdef0123456789abcdef01234567"
THRESHOLDS = {"role": 0.512, "link": 0.512, "flag": 0.7911, "band": 0.02}
TEMPS = {"choice": 1.623, "noul": 2.216, "score": 2.216}
BLEND = {
    "trained_weights_sha256": TRAINED_SHA,
    "trained_tensors": 426,
    "lambda": 0.85,
    "precision": "fp32",
    "output": "bf16",
    "rounding": "nearest",
}
# the earlier start command of such a model, every setting a flag (the calculator format through a start flag that
# a patched build added and decisio does not have)
EARLIER_FLAGS = {
    "layout": "header",
    "temperature_choice": 1.623,
    "temperature_noul": 2.216,
    "temperature_score": 2.216,
    "noul_commit": True,
    "calculator": FORMAT,
    "calculator_reader": "cascade",
    "calculator_tagger": TAGGER,
    "calculator_thresholds": THRESHOLDS,
}


def build_qwen(**over):
    kw = {
        "temperatures": dict(TEMPS),
        "choice_bands": None,
        "noul_commit": True,
        "noul_commit_basis": BASIS,
        "fit": {"method": "fixed temperatures, not refitted on this checkpoint"},
        "blend": dict(BLEND),
        "files": {"model.safetensors": hashlib.sha256(b"w").hexdigest()},
        "decisio_version": "0.57.0",
        "layout": "header",
        "calculator": FORMAT,
        "calculator_reader": {"reader": "cascade", "tagger": TAGGER, "thresholds": dict(THRESHOLDS)},
    }
    kw.update(over)
    return hub.tuned_config(FAM, **kw)


def write_qwen(tmp_path, config=None, name="q4"):
    d = tmp_path / name
    d.mkdir()
    (d / hub.FILE).write_text(json.dumps(config or build_qwen()))
    (d / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    return d


def serve(tmp_path, argv=(), name="q4", config=None):
    """The server's arguments for `--base <the repository directory>` and `argv`, resolved as at start."""
    d = write_qwen(tmp_path, config, name)
    args = ve.build_parser().parse_args(["--base", str(d), *argv])
    return (args, *at_start(args))


def at_start(args):
    """(family, prompt format) as the server resolves them at start, the layout decided with no stored tasks."""
    args.family, fmt = ve.resolve_base(args)
    args.pad_policy = ve.resolve_pad_policy(args.backend, args.pad_policy)
    fmt, _ = ve.resolve_layout(args, fmt, {"saved": None, "file_tasks": None, "file_abstention": None}, {})
    return args.family, fmt


def safetensors(path, names):
    """A minimal .safetensors file: a header naming `names` (one bf16 value each) and their bytes."""
    header = {n: {"dtype": "BF16", "shape": [1], "data_offsets": [2 * i, 2 * i + 2]} for i, n in enumerate(names)}
    header["__metadata__"] = {"format": "pt"}
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0\0" * len(names))
    return path


# ---- Q1 -------------------------------------------------------------------------------------------------------------


def test_q1_the_file_is_the_profile_plus_the_blend():
    c = build_qwen()
    assert c["schema"] == hub.SCHEMA_TUNED and c["base"] == "qwen3.5-4b"
    assert hub.check_profile(c, FAM) == []
    assert c["weights"] == {**c["weights"], "modified": True, "dtype": "bfloat16", "quantization": None}
    assert "full fine-tune" in c["weights"]["method"] and "fp32" in c["weights"]["method"]
    assert c["tuned"]["base"] == {"repository": "Qwen/Qwen3.5-4B", "revision": FAM.revision}
    assert c["tuned"]["blend"] == BLEND and "adapter" not in c["tuned"] and "merge" not in c["tuned"]
    assert c["defaults"]["calculator"] == FORMAT and c["defaults"]["layout"] == "header"
    assert "qwen3.5-4b" in hub.TUNED_BASES and hub.FULL_TUNE_BASES == ("qwen3.5-4b",)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda b: b.pop("lambda"), "lambda must be a number above 0"),
        (lambda b: b.update({"lambda": 0}), "lambda must be a number above 0"),
        (lambda b: b.update({"lambda": 1.5}), "at most 1"),
        (lambda b: b.update({"lambda": True}), "lambda must be a number"),
        (lambda b: b.update(trained_tensors=0), "trained_tensors must be the number"),
        (lambda b: b.update(trained_tensors=True), "trained_tensors must be the number"),
        (lambda b: b.update(trained_weights_sha256="abc"), "trained_weights_sha256"),
        (lambda b: b.update(precision="bf16"), "precision 'fp32'"),
        (lambda b: b.update(rounding="stochastic"), "rounding 'nearest'"),
        (lambda b: b.update(data="the training mix"), "unknown keys"),
    ],
)
def test_q1_a_malformed_blend_is_refused(mutate, message):
    c = build_qwen()
    blend = dict(c["tuned"]["blend"])
    mutate(blend)
    c["tuned"]["blend"] = blend
    with pytest.raises(ValueError, match=message):
        hub.check_sections(c)


def test_q1_a_full_fine_tune_has_no_adapter_and_an_adapter_base_no_blend():
    c = build_qwen()
    c["tuned"]["adapter"] = {"revision": "abc", "weights_sha256": ADAPTER_SHA, "config_sha256": CONFIG_SHA}
    with pytest.raises(ValueError, match="full fine-tune: tuned.blend records it, not tuned.adapter"):
        hub.check_sections(c)
    del c["tuned"]["blend"], c["tuned"]["adapter"]
    with pytest.raises(ValueError, match="tuned.blend must be an object"):
        hub.check_sections(c)
    from test_hub_tuned import build

    g = build()
    g["tuned"]["blend"] = dict(BLEND)
    with pytest.raises(ValueError, match="a tuned gemma-4-31b is an adapter merged into the base"):
        hub.check_sections(g)


def test_q1_the_weights_must_be_bf16():
    c = build_qwen()
    c["weights"] = {**c["weights"], "dtype": "fp8_e4m3"}
    with pytest.raises(ValueError, match="a tuned qwen3.5-4b is stored as bfloat16"):
        hub.check_sections(c)


# ---- Q2 -------------------------------------------------------------------------------------------------------------


def test_q2_the_command_writes_the_blend_from_the_trained_file(tmp_path, capsys):
    trained = safetensors(tmp_path / "trained.safetensors", [f"model.layers.{i}.mlp.up_proj.weight" for i in range(3)])
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "model.safetensors").write_bytes(b"w")
    (weights / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    temps = tmp_path / "temps.json"
    temps.write_text(json.dumps({"schema": "decisio.adapter/1", "temperatures": TEMPS, "layout": "header"}))
    thresholds = tmp_path / "thresholds.json"
    thresholds.write_text(json.dumps(THRESHOLDS))
    out = tmp_path / "out.json"
    argv = [
        "tuned-config", "--base", "qwen3.5-4b", "--temperatures", str(temps), "--noul-commit",
        "--noul-commit-basis", "with the commit rule", "--calculator", FORMAT, "--calculator-reader", "cascade",
        "--calculator-tagger", TAGGER, "--calculator-thresholds", str(thresholds),
        "--weights-dir", str(weights), "--out", str(out),
    ]  # fmt: skip
    with pytest.raises(SystemExit):  # the blend's facts are needed
        hub.main(argv)
    assert "--trained-weights and --blend-lambda" in capsys.readouterr().err
    with pytest.raises(SystemExit):  # an adapter's are refused
        hub.main([*argv, "--trained-weights", str(trained), "--blend-lambda", "1", "--adapter-revision", "abc"])
    assert "not --adapter-revision" in capsys.readouterr().err
    assert hub.main([*argv, "--trained-weights", str(trained), "--blend-lambda", "1"]) == 0
    written = json.loads(out.read_text())
    assert written["tuned"]["blend"] == {
        "trained_weights_sha256": hashlib.sha256(trained.read_bytes()).hexdigest(),
        "trained_tensors": 3,
        "lambda": 1.0,
        "precision": "bf16",  # at lambda 1 the trained tensors are the weights as stored
        "output": "bf16",
        "rounding": "none",
    }
    assert set(written["tuned"]["files"]) == {"model.safetensors", "config.json"}
    d = written["defaults"]
    assert (d["layout"], d["calculator"], d["noul_commit"], d["temperatures"]) == ("header", FORMAT, True, TEMPS)
    assert d["calculator_reader"] == {"reader": "cascade", "tagger": TAGGER, "thresholds": THRESHOLDS}
    capsys.readouterr()
    assert hub.main(["check", str(out), "--weights-dir", str(weights)]) == 0
    assert "agrees" in capsys.readouterr().out
    assert hub.main([*argv, "--trained-weights", str(trained), "--blend-lambda", "0"]) == 1
    assert "lambda must be a number above 0" in capsys.readouterr().out
    (tmp_path / "bad.safetensors").write_bytes(b"\xff" * 16)
    assert hub.main([*argv, "--trained-weights", str(tmp_path / "bad.safetensors"), "--blend-lambda", "1"]) == 1
    assert "not a safetensors file" in capsys.readouterr().out


def test_q2_the_adapter_bases_still_need_the_adapter_and_take_no_blend(tmp_path, capsys):
    temps = tmp_path / "temps.json"
    temps.write_text(json.dumps({"schema": "decisio.adapter/1", "temperatures": TEMPS}))
    base = ["tuned-config", "--base", "gemma-4-12b", "--temperatures", str(temps), "--no-noul-commit"]
    base += ["--weights-dir", str(tmp_path), "--out", str(tmp_path / "o.json")]
    with pytest.raises(SystemExit):
        hub.main(base)
    assert "give --adapter-dir, --adapter-revision and --merge-report" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        hub.main([*base, "--trained-weights", str(temps), "--blend-lambda", "1"])
    assert "a tuned gemma-4-12b is an adapter merged into the base" in capsys.readouterr().err


def test_q1_at_lambda_1_the_trained_tensors_are_the_weights_as_stored():
    """base + 1 x (trained - base) in fp32 does not round back to every trained value, so lambda 1 is recorded as the
    trained tensors as stored, and each record must say the arithmetic its lambda had."""
    as_stored = {**BLEND, "lambda": 1.0, "precision": "bf16", "output": "bf16", "rounding": "none"}
    c = build_qwen(blend=as_stored)
    assert (
        c["tuned"]["blend"]["rounding"] == "none"
        and "at lambda 1 the trained tensors as stored" in (c["weights"]["method"])
    )
    with pytest.raises(ValueError, match="at lambda 1.0 must say the trained tensors as stored"):
        build_qwen(blend={**BLEND, "lambda": 1.0})
    with pytest.raises(ValueError, match="at lambda 0.85 must say blended in fp32"):
        build_qwen(blend={**as_stored, "lambda": 0.85})
    assert hub.blend_arithmetic(1) == {"precision": "bf16", "output": "bf16", "rounding": "none"}
    assert hub.blend_arithmetic(0.5)["precision"] == "fp32"


def test_q2_the_tensor_count_is_read_from_the_header_only(tmp_path):
    f = safetensors(tmp_path / "t.safetensors", ["a", "b"])
    assert hub.safetensors_tensor_count(f) == 2
    facts = hub.blend_facts(f, 0.5)
    assert facts["trained_tensors"] == 2 and facts["lambda"] == 0.5 and facts["rounding"] == "nearest"
    assert hub.blend_facts(f, 1)["rounding"] == "none"


# ---- Q3 -------------------------------------------------------------------------------------------------------------


def test_q3_served_from_a_directory_at_the_repositorys_defaults(tmp_path):
    args, fam, fmt = serve(tmp_path)
    assert fam.key == "qwen3.5-4b" and args.repository["tuned"]["blend"] == BLEND
    assert (args.temperature_choice, args.temperature_noul, args.temperature_score) == tuple(TEMPS.values())
    assert args.noul_commit is True and fmt.layout == "header"
    assert args.calculator_version == FORMAT and args.calculator_reader == "cascade"
    assert args.calculator_tagger == TAGGER and args.calculator_thresholds == THRESHOLDS
    assert args.calculator_reader_source == "repository"
    assert args.model_identity.startswith("q4@")


def test_q3_a_flag_beats_the_repository(tmp_path):
    args, _, fmt = serve(tmp_path, ["--calculator", "off", "--no-noul-commit", "--temperature-noul", "1.5"])
    assert args.calculator_version is None and args.noul_commit is False and args.temperature_noul == 1.5
    args, _, fmt = serve(tmp_path, ["--layout", "plain", "--calculator-reader", "rules"], name="q4b")
    assert fmt.layout == "plain" and args.calculator_version == FORMAT and args.calculator_reader == "rules"


# ---- Q4 -------------------------------------------------------------------------------------------------------------


def test_q4_the_repository_serves_the_earlier_start_commands_settings(tmp_path):
    """Every setting the earlier start command gave as a flag is what the repository gives with none."""
    args, _, fmt = serve(tmp_path)
    served = {
        "layout": fmt.layout,
        "temperature_choice": args.temperature_choice,
        "temperature_noul": args.temperature_noul,
        "temperature_score": args.temperature_score,
        "noul_commit": args.noul_commit,
        "calculator": args.calculator_version,
        "calculator_reader": args.calculator_reader,
        "calculator_tagger": args.calculator_tagger,
        "calculator_thresholds": args.calculator_thresholds,
    }
    assert served == EARLIER_FLAGS
    assert args.choice_bands == {} and args.think is False and args.over_limit == "refuse"
    # and, but for the calculator, the same flags on the base give the same prompt format
    flags = ["--base", "qwen3.5-4b", "--model", str(tmp_path / "q4"), "--layout", "header", "--noul-commit"]
    for t in ("choice", "noul", "score"):
        flags += [f"--temperature-{t}", str(TEMPS[t])]
    plain = ve.build_parser().parse_args(flags)
    _, pfmt = at_start(plain)
    assert pfmt == fmt
    assert plain.calculator_version is None  # no flag shows the block: only a repository that records the format


# ---- Q5 -------------------------------------------------------------------------------------------------------------


def test_q5_the_digest_follows_the_blend_and_an_older_decisio_refuses_the_base(tmp_path, monkeypatch):
    c = build_qwen()
    other = build_qwen(blend={**BLEND, "lambda": 0.7})
    assert hub.defaults_sha256(c) != hub.defaults_sha256(other)
    d = write_qwen(tmp_path, c)
    monkeypatch.setattr(hub, "TUNED_BASES", ("gemma-4-31b", "gemma-4-12b", "gemma-4-12b-fp8"))
    with pytest.raises(ValueError, match="tuned repositories are made for"):
        hub.open_repository(str(d))


# ---- Q6 -------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("name", "commit"), [("commit", True), ("calibrated", False)])
def test_q6_a_full_fine_tune_can_be_a_flavor(tmp_path, name, commit):
    """A tuned qwen3.5-4b repository can carry a flavor block like a tuned 12B's: named and served by it, with the
    calculator still on."""
    served = f"Decisio-4b-tuned-{name}"
    c = build_qwen(
        noul_commit=commit,
        noul_commit_basis=BASIS if commit else None,
        flavor={"name": name, "served_name": served},
    )
    args, _, fmt = serve(tmp_path, config=c)
    assert (args.served_name, args.noul_commit, fmt.layout) == (served, commit, "header")
    assert args.flavor_report["name"] == name and args.calculator_version == FORMAT


def test_q6_the_published_tuned_4b_is_pinned():
    rev = hub.TUNED_REVISIONS[hub.TUNED_4B]
    assert hub.TUNED_4B not in hub.PINNED_REVISIONS  # that table is the bases' repositories
    assert hub.TUNED_4B == "tachara-ai/Decisio-mini-4b-v1" and len(rev) == 40 and int(rev, 16) >= 0
    assert hub.is_repository(hub.TUNED_4B)
    mlx8 = hub.TUNED_REVISIONS[hub.TUNED_4B_MLX8]
    assert hub.TUNED_4B_MLX8 == "tachara-ai/Decisio-mini-4b-v1-mlx8" and len(mlx8) == 40 and int(mlx8, 16) >= 0
    assert hub.TUNED_4B_MLX8 not in hub.PINNED_REVISIONS
    cal = hub.TUNED_REVISIONS[hub.TUNED_4B_MLX8_CALIBRATED]
    assert hub.TUNED_4B_MLX8_CALIBRATED == "tachara-ai/Decisio-mini-4b-v1-mlx8-calibrated" and len(cal) == 40
    assert int(cal, 16) >= 0 and cal != mlx8 and hub.TUNED_4B_MLX8_CALIBRATED not in hub.PINNED_REVISIONS
    assert hub.is_repository(hub.TUNED_4B_MLX8_CALIBRATED)
    # the commit build keeps its own pin, and the Mac's vision add-on is served from the calibrated repository
    from decisio.families import BASES

    fam = BASES["qwen3.5-4b"]
    assert fam.vision_addon_repo == hub.TUNED_4B_MLX8_CALIBRATED and fam.vision_addon_revision == cal


def test_q6_the_published_tuned_31b_repositories_are_pinned():
    pins = {
        hub.TUNED_31B_FP8_CALIBRATED: "-fp8-calibrated",
        hub.TUNED_31B_FP8_COMMIT: "-fp8-commit",
        hub.TUNED_31B_MLX_CALIBRATED: "-mlx-calibrated",
        hub.TUNED_31B_MLX_COMMIT: "-mlx-commit",
    }
    for name, tail in pins.items():
        rev = hub.TUNED_REVISIONS[name]
        assert name == "tachara-ai/Decisio-31b-tuned-v1" + tail and len(rev) == 40 and int(rev, 16) >= 0
        assert name not in hub.PINNED_REVISIONS and hub.is_repository(name)
    assert len(set(hub.TUNED_REVISIONS[n] for n in pins)) == len(pins)


def test_q6_the_pinned_revision_is_what_a_bare_name_serves(monkeypatch, tmp_path):
    """`--base tachara-ai/Decisio-mini-4b-v1` with no revision downloads the file at the pinned revision."""
    import huggingface_hub

    asked = {}

    def download(name, filename, revision=None):
        asked.update(name=name, filename=filename, revision=revision)
        path = tmp_path / filename
        path.write_text(json.dumps(build_qwen()))
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    repo = hub.open_repository(hub.TUNED_4B)
    assert asked == {"name": hub.TUNED_4B, "filename": hub.FILE, "revision": hub.TUNED_REVISIONS[hub.TUNED_4B]}
    assert repo.revision == hub.TUNED_REVISIONS[hub.TUNED_4B] and repo.base == "qwen3.5-4b"


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("tachara-ai/Decisio-4b-tuned-v1-commit", "tachara-ai/Decisio-mini-4b-v1"),
        ("tachara-ai/Decisio-4b-tuned-v1-mlx8-commit", "tachara-ai/Decisio-mini-4b-v1-mlx8"),
    ],
)
def test_q6_the_first_names_serve_the_renamed_repository(monkeypatch, tmp_path, old, new):
    """A server given a first name (0.57.0's, 0.58.0's) reads the repository under its new name at the new pin; an
    explicit revision is kept."""
    import huggingface_hub

    asked = []

    def download(name, filename, revision=None):
        asked.append((name, revision))
        path = tmp_path / filename
        path.write_text(json.dumps(build_qwen()))
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    assert hub.RENAMED[old] == new
    repo = hub.open_repository(old)
    assert asked[-1] == (new, hub.TUNED_REVISIONS[new]) and repo.revision == hub.TUNED_REVISIONS[new]
    hub.open_repository(f"{old}@fb267bffad408e8c9af6f4d6231fcd6e41d7e862")
    assert asked[-1] == (new, "fb267bffad408e8c9af6f4d6231fcd6e41d7e862")
