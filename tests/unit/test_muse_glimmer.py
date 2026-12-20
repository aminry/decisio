# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""Muse Glimmer 1.5 (draft profile, decisio.families.MUSE15) without a card: the tokenizer, template and processor of
the pinned checkpoint, never its weights.

  M1  detection: the checkpoint's config.json selects the profile; it is FP8 on load, vLLM only, images on its own
      route, and an --image-model of it is refused
  M2  the one-pass prompt: the model's own template at the lowest effort, the date pinned, the assistant turn opened
      in the answer channel (" to=user<|message|>"), so the prompt is the exact prefix of a finished answer turn and
      no reasoning channel is opened; the format's facts name the dialect, every earlier format's facts are unchanged
  M3  the labels: each letter and yes/no form is one token, read at the template's slot
  M4  the image arithmetic: `grid` is the processor's own, at the checkpoint's cap and at every budget; a picture
      resized to its budget's grid is read by the processor at the checkpoint's cap on the same grid

  uv run pytest -q tests/unit/test_muse_glimmer.py      (tokenizer and processor files download once)
"""

import json
import random

import pytest

from decisio.families import BASES, MUSE15, family_of
from decisio.readout.letters import (
    MUSE_ANSWER_CHANNEL,
    PromptFormat,
    chat_turn,
    label_token_ids,
    letter_labels,
)
from decisio.serve import image_marks as marks
from decisio.serve.muse_images import BLOCK, CHECKPOINT_BUDGET, check_budget, fit_to_budget, grid

FORMAT = PromptFormat(tail="spaced", slot="template", variants="summed", system_prompt=True, template="muse")


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    return transformers.AutoTokenizer.from_pretrained(MUSE15.model, revision=MUSE15.revision)


@pytest.fixture(scope="module")
def config_dir(tmp_path_factory):
    hub = pytest.importorskip("huggingface_hub")
    path = hub.hf_hub_download(MUSE15.model, "config.json", revision=MUSE15.revision)
    d = tmp_path_factory.mktemp("muse")
    (d / "config.json").write_text(open(path).read())
    return d


def test_m1_detection(config_dir):
    fam = family_of(str(config_dir))
    assert fam.key == "muse-glimmer-1.5-30b" and BASES[fam.key] is MUSE15
    assert fam.quantization == "fp8" and fam.vllm_only and fam.image_route == "muse"
    assert fam.template == "muse" and fam.image_budget == CHECKPOINT_BUDGET
    assert json.loads((config_dir / "config.json").read_text())["vision_config"]["use_ij_pos_encoding"] is True


def test_m2_prompt(tok):
    out = chat_turn(tok, "STATE\n\nIs it?", FORMAT)
    assert out.endswith("<|start|>assistant" + MUSE_ANSWER_CHANNEL)
    assert "Reasoning strength: 8." in out and "Current date: 2026-12-19." in out
    assert "to=self" not in out
    from decisio.readout.system_prompt import SYSTEM_PROMPT

    finished = tok.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "STATE\n\nIs it?"},
            {"role": "assistant", "content": "A"},
        ],
        tokenize=False,
        reasoning_effort="low",
        current_date="2026-12-19",
    )
    assert finished == out + "A<|eot|>"
    ids = tok.encode(out, add_special_tokens=False)
    assert tok.convert_ids_to_tokens(ids[-3:]) == ["Ġto", "=user", "<|message|>"]
    assert FORMAT.facts()["template"] == "muse"
    assert "template" not in PromptFormat(tail="spaced", slot="template", variants="summed").facts()


def test_m3_labels(tok):
    labs = letter_labels(tok, 26, "spaced")
    assert len(set(label_token_ids(tok, [" " + x for x in labs]))) == 26
    assert len(set(label_token_ids(tok, labs))) == 26
    label_token_ids(tok, [" yes", " no", "yes", "no", " Yes", " No", "Yes", "No"])


def test_m4_image_arithmetic():
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("torchvision")
    from PIL import Image

    ip = transformers.AutoImageProcessor.from_pretrained(MUSE15.model, revision=MUSE15.revision)
    rng = random.Random(0)
    sizes = [(1, 1), (27, 29), (100, 3000), (3000, 100), (640, 480), (1700, 2200)]
    sizes += [(rng.randint(1, 4000), rng.randint(1, 4000)) for _ in range(200)]
    for budget in (*marks.BUDGETS, CHECKPOINT_BUDGET):
        check_budget(budget)
        for h, w in sizes:
            rows, cols = grid(h, w, budget)
            n = ip.get_number_of_image_patches(h, w, {"max_image_tokens": budget}) // 4
            # equal to the processor's count; like the processor, a shape too extreme for any grid under the cap
            # (5 by 2,507 pixels at 70) takes the nearest grid and a few tokens more
            assert rows * cols == n, (h, w, budget)
    for h, w in sizes[:40]:
        img = Image.new("RGB", (w, h), (10, 20, 30))
        for budget in (560, 1120):
            fitted = fit_to_budget(img, budget)
            rows, cols = grid(h, w, budget)
            assert fitted.size == (cols * BLOCK, rows * BLOCK)
            n = ip.get_number_of_image_patches(fitted.height, fitted.width, {}) // 4
            assert n == rows * cols
    with pytest.raises(ValueError):
        check_budget(300)
