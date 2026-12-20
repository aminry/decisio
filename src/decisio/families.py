# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""The bases decisio serves, chosen with `--base`, and what differs between them.

  qwen3.6-35b-a3b  Qwen/Qwen3.6-35B-A3B-FP8 at a pinned revision, the default: a hybrid MoE (Gated DeltaNet plus
                   attention). Its defaults are the served defaults as they were before bases existed, so a Qwen
                   server is unchanged.
  gemma-4-12b      google/gemma-4-12B-it at a pinned revision: dense attention (sliding plus full layers), read
                   through vLLM's encoder-free multimodal class with every multimodal input off. No front padding (an
                   attention model's prefix cache needs none); tied embeddings and a final-logit soft cap of 30, which
                   the intent head follows; a system turn, the spaced layout read at the template's own answer slot,
                   every single-token form of a label summed, yes/no as a two-option letter choice, and its own
                   temperature, all measured as one configuration (EVAL_CARD.md).

  gemma-4-12b-fp8  the 12B in FP8, a second precision beside the bf16 one (which stays the 12B's default and the one
                   every 12B record was measured on): the same checkpoint and prompt, its linear layers quantized to
                   FP8 on load (per-tensor weight scales, per-token activations, as the 31B), or a stored FP8
                   conversion of it (`python -m decisio.hub_fp8 convert`), which loads to the same tensors. Its own key
                   and served name, so its tasks, certificates and stack are its own; its temperatures are the bf16
                   12B's until they are refitted on FP8 reads.

  gemma-4-31b      google/gemma-4-31B-it at a pinned revision: dense attention, read through vLLM's text class of the
                   multimodal checkpoint with the vision tower left out at load, quantized to FP8 on load; the 12B's
                   prompt (system turn, spaced layout at the template's answer slot, summed label forms, yes/no as
                   letters) with its own temperatures (EVAL_CARD.md).

  qwen3.5-4b       Qwen/Qwen3.5-4B at a pinned revision: a small dense hybrid (Gated DeltaNet plus attention), read
                   through a text-only class with the vision tower left out at load; the 12B's prompt (system turn,
                   header layout, the model's own template with thinking off, every single-token label form summed,
                   yes/no as letters). Its temperatures are not fitted yet (1.0). With `--images on` it is read through
                   its multimodal class instead, vision tower included (decisio.serve.qwen_images; on a Mac,
                   decisio.serve.mlx_qwen_images).

Without `--base`, the base is detected from the checkpoint's config.json (`model_type`, and for `gemma4` checkpoints the
mixture-of-experts flag and the per-layer input embeddings: the 31B is dense and has no per-layer input embeddings).
Where two bases share a checkpoint in two precisions (the
12B), the one whose precision the checkpoint declares: FP8 only for a checkpoint whose config.json declares FP8 weights,
bf16 otherwise. Anything unknown is refused (the CPU stand-in keeps the Qwen base for its small models).

Standard library only.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path

from decisio.names import SERVED_NAME


@dataclass(frozen=True)
class Family:
    key: str
    model_types: tuple[str, ...]
    # the checkpoint --base serves when --model is not given, and its pinned revision (every base pins one, so a run
    # record names the bytes it was measured on; it applies whenever the checkpoint is this one, however it was named,
    # and --revision overrides it: see pinned_revision)
    model: str
    revision: str
    served_name: str
    # --pad-to's default: "block" (front padding to vLLM's block) or "none"
    pad_to: str
    # LLM(limit_mm_per_prompt=...): every multimodal input off on the text route
    limit_mm: dict = field(default_factory=dict)
    # the longest `--max-model-len` the documents state for this base (vLLM server only): the server refuses a longer
    # one. 32,768 is the length every record was measured at; a longer ceiling is an opt-in whose card record is
    # runs/ (docs/running.md, "The context length")
    context_ceiling: int = 32768
    # --model-class -> the architecture the engine is built under (None: the checkpoint's own class, unmodified)
    classes: dict = field(default_factory=dict)
    # where the output layer's rows are in the checkpoint, for the head (tied embeddings name the input embedding)
    head_rows: tuple[str, ...] = ("lm_head.weight",)
    # tanh soft cap on the final logits (vLLM's LogitsProcessor soft_cap), or None
    softcap: float | None = None
    # where the intent head takes the label log-probabilities from: "recompute" (from the hidden state and the output
    # layer's rows, the engine's arithmetic reproduced) or "engine" (the engine's own readout of the same prompt, one
    # more request; for a base whose logits the recomputation cannot reproduce exactly, Gemma's soft cap)
    head_label_logprobs: str = "recompute"
    # the first reserved token id of the hidden-state readout (decisio.vllm_plugin.hidden): d + 1 ordinary tokens that
    # are no label form in any prompt format (checked at start-up and per base in tests)
    hidden_start: int = 100_000
    # the served temperatures: global, and for choice questions (None: the global one)
    temperature: float = 1.0
    choice_temperature: float | None = None
    # a factor on the temperature of a request with images (`--images on`): a question with images is
    # read at `image_temperature_scale` times the temperature its type has for text. None reads images at the text
    # temperatures. The text temperatures were fitted on text; this is the correction fitted on images
    # (docs/running.md, "Images on Gemma 4")
    image_temperature_scale: float | None = None
    # the soft-token budget an image is read at when `--image-budget` is not given (None: image_marks.DEFAULT_BUDGET,
    # 280, the model's own)
    image_budget: int | None = None
    # which image path `--images on` serves for this base: "gemma" (decisio.serve.gemma_images: the soft-token budget,
    # Box), "qwen" (decisio.serve.qwen_images: the budget as the processor's upper pixel bound, Box) or "" (no
    # `--images on`; the Qwen MoE reads images with `--image-model`)
    image_route: str = ""
    # with `--images on`: the architecture each `--model-class` is built under instead of `classes` (None: the
    # checkpoint's own multimodal class). Empty: `classes`, and a text-only class falls back to the checkpoint's own
    image_classes: dict = field(default_factory=dict)
    # --backend mlx --images on: the base's vision add-on, a small repository (one `vision.safetensors`) with the
    # vision tensors an MLX conversion made for text dropped, copied bit for bit from the base's own checkpoint and
    # shared by the base and its tuned models. The pin is the file's sha256 (the content is the integrity anchor; the
    # repository's revision is pinned once it is published). Empty: the base has no add-on (decisio.serve.mlx_vision)
    vision_addon_repo: str = ""
    vision_addon_sha256: str = ""
    # the sha256 of the add-on's `vision_config.json` (the base's vision settings, so a start needs no copy of the
    # base's checkpoint) and the repository's revision, a commit sha: empty until the repository is published, and a
    # download from the hub is refused while it is empty (an unpinned head is never read)
    vision_addon_config_sha256: str = ""
    vision_addon_revision: str = ""
    # beyond those two: a temperature for yes/no ("noul") and for score questions of their own (the global one when
    # absent), and a choice temperature per band of option count ("lo-hi": T, 2 to 255, not overlapping). Both are
    # the profile's last word: a flag, a temperatures file and a tuned repository's defaults come first, and the bands
    # apply only where none of them gave a choice temperature (`apply_profile_temperatures`). No base sets either yet.
    temperatures: dict = field(default_factory=dict)
    choice_bands: dict = field(default_factory=dict)
    # the prompt's defaults (decisio.readout.letters.PromptFormat) and the yes/no rendering
    system_prompt: bool = False
    prompt_tail: str = "spaced"
    answer_slot: str = "prefill"
    label_variants: str = "single"
    noul_rendering: str = "letters-keys"
    # the layout of the user turn served when nothing else is said (letters.PromptFormat.layout): "header"
    # for the Gemma bases (measured: docs/running.md, "The header layout"), "plain" for the Qwen base. Not part of the
    # exported profile, which describes how the base is read; a server may hold it at plain (vllm_engine.decide_layout)
    layout: str = "plain"
    # LLM(quantization=...): the precision the checkpoint is quantized to on load (None: as the checkpoint stores it)
    quantization: str | None = None
    # --multi-question's default when the engine runs in the server's process (vllm_engine.resolve_multi_question)
    multi_question: str = "sequential"
    # register a state's boundary in the prefix cache for a request with one question too, with the warm-up the
    # multi-question path sends (vllm_engine.LettersEngine._answer_separate): vLLM keeps only the latest sliding-window
    # checkpoint of a finished request, so without it a later, different question about the state reads it again
    register_state_boundary: bool = False
    # --register-boundary's default where register_state_boundary is set (vllm_engine.resolve_register_boundary):
    # before, ahead of the question, or after, once the response is out (decisio.serve.boundary). The 12B's was after
    # from 0.9.0 to 0.11.0: a request that follows another then waits behind the previous state's registration (about
    # one extra read of the state at 3,000 and 6,000 tokens; docs/running.md), so both Gemma bases default to before
    register_boundary: str = "before"
    # --backend mlx: the prefix cache's budget in MiB when --prefix-cache-mb is not given (vllm_engine.main). Per base,
    # because an entry holds a state's whole cache and the sliding-window layers keep 1.05 to 1.25 GB of it at long
    # states; the figure is what stays under two thirds of a 32 GiB Mac's memory beside the base's peak at 32k tokens
    mlx_prefix_cache_mb: int = 2048
    # --backend mlx: the base's peak memory above its weights at a 32k-token state, in GB (1e9 bytes), as measured
    # (docs/running.md: Qwen 4-bit 19.5 -> 22.7 GB, Gemma 4 12B 9.7 -> 15.1, Gemma 4 31B 24.9 -> 33.7), rounded up;
    # decisio.serve.mlx_memory sizes MLX's memory limit from it (0: the default, 6)
    mlx_working_gb: float = 0
    # --backend mlx --images on: the same figure for a server that also reads images (0: the text figure). The 12B's is
    # the text figure plus what the vision path adds at the largest budget (1,120), measured on one Apple M5 Pro with
    # 64 GB: the MLX peak went from 23.3 to 24.6 GB between budgets 280 and 1,120 on a 1.4k-token prompt, so +1.3 GB,
    # rounded up with the text figure's 6 GB (docs/running.md, "Images on a Mac")
    mlx_working_images_gb: float = 0
    # detection without --base where two checkpoints share a model type: the config's mixture-of-experts flag must
    # equal this (None: either)
    moe: bool | None = None
    # detection without --base where two checkpoints share a model type: whether the config declares per-layer input
    # embeddings (`hidden_size_per_layer_input` above 0, the small Gemma 4 models) must equal this (None: either)
    per_layer_inputs: bool | None = None
    # detection without --base where one model type covers several sizes (Qwen3.5, the small Gemma 4 models): the
    # config's hidden size must equal this (None: any), so another size is refused rather than read with this profile
    hidden_size: int | None = None
    # where one checkpoint is served in two precisions (the 12B: "bf16" and "fp8"), which this base is; detection
    # without --base takes "fp8" only for a checkpoint that declares FP8 weights (declares_fp8), "bf16" otherwise.
    # None: the base's only precision (as `quantization` and the checkpoint say)
    precision: str | None = None
    # whether a checkpoint's config.json can select this base without --base (family_of). False for a base that shares
    # its checkpoint's model type with another base the detection must keep choosing (the 31B in bf16, beside the 31B
    # quantized to FP8 on load): it is served with --base only
    detected: bool = True
    # served on the vLLM server only (no --backend mlx: the 31B's MLX build is a conversion of the default 31B)
    vllm_only: bool = False
    # the questions whose task calibration, from `calibration.min_examples_for_fit(K)` labelled examples, is the
    # temperature and bias fitted together (`calibration.fit_large_prior`): a question type (every option count), or a
    # (type, lowest, highest) range of option counts, highest None for no upper end (`calibration.in_large_scope`).
    # Every other question, and every task below that count, keeps the gated bias. Measured cell by cell on the 12B;
    # empty for the bases not measured yet
    large_calibration_types: tuple = ()
    # the prompt dialect (decisio.readout.letters.PromptFormat.template): "" for the bases read through their own chat
    # template, "strands-chat" for a Strands Decider checkpoint
    template: str = ""


QWEN = Family(
    key="qwen3.6-35b-a3b",
    model_types=("qwen3_5_moe",),
    model="Qwen/Qwen3.6-35B-A3B-FP8",
    # the revision behind every Qwen record (runs/); the repository's head was the same commit when it was pinned
    revision="95a723d08a9490559dae23d0cff1d9466213d989",
    served_name=SERVED_NAME,
    pad_to="block",
    limit_mm={"image": 0, "video": 0},
    classes={
        "text-only": "DecisioQwen3_5MoeTextOnly",
        "hidden-readout": "DecisioQwen3_5MoeHiddenReadout",
    },
    temperature=1.506,
    choice_temperature=1.370,
    # the `--image-model` route reads images at temperature 1.0, not at the text temperatures above, so this is the
    # image temperature itself: 0.80, fitted on the placed layout (held-out log loss 0.189 before, 0.173 after);
    # the legacy layout keeps 1.0
    image_temperature_scale=0.80,
    # not needed: the state is padded to end on the 1,056-token block, also the cache's hit unit, and a question is
    # shorter than a block, so the state's end is already the latest checkpoint of a request with one question
    register_state_boundary=False,
    mlx_working_gb=4,
)

GEMMA4 = Family(
    key="gemma-4-12b",
    model_types=("gemma4_unified",),
    model="google/gemma-4-12B-it",
    revision="707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7",
    served_name="decisio-gemma-4-12b-it-letters",
    pad_to="none",
    limit_mm={"image": 0, "video": 0, "audio": 0},
    context_ceiling=65536,
    # images are read at 560 soft tokens unless --image-budget says otherwise: about 1.8 times the tokens of 280, and
    # a Box read with a mean IoU of 0.925 against 0.862 at 280, with decisions within about 2 points
    image_budget=560,
    image_route="gemma",
    # text-only is vLLM's own class with every multimodal input off: Gemma has no M-RoPE, so a text prompt gets the
    # language model's own positions
    classes={"text-only": None, "hidden-readout": "DecisioGemma4UnifiedHiddenReadout"},
    head_rows=(
        "lm_head.weight",
        "model.language_model.embed_tokens.weight",
        "language_model.model.embed_tokens.weight",
        "model.embed_tokens.weight",
    ),
    softcap=30.0,
    head_label_logprobs="engine",
    # 100,000 to 103,840 holds three of Gemma's two-letter label tokens
    hidden_start=170_000,
    temperature=3.592,
    choice_temperature=None,
    system_prompt=True,
    prompt_tail="spaced",
    answer_slot="template",
    label_variants="summed",
    noul_rendering="letters",
    layout="header",
    # a request's latest checkpoint lies inside its question (hit unit 64), so a second, different question about a
    # state read it again (on the 31B: 531 ms instead of 47 at 3,000
    # tokens); vLLM's retention interval would keep it too, but evicts states sooner (the same record)
    register_state_boundary=True,
    # the default 2,048 MiB kept 5 states of 1,000 tokens (Qwen's 25); 7,400 MiB keeps 20 of 1,000, 10 of 3,000 and 7 of
    # 8,000: two thirds of a 32 GiB Mac (22.906 GB) less the 15.125 GB peak at 32k tokens leaves 7.781 GB = 7,421 MiB
    mlx_prefix_cache_mb=7400,
    mlx_working_gb=6,
    mlx_working_images_gb=7.5,
    vision_addon_repo="tachara-ai/decisio-gemma-4-12b-vision",
    vision_addon_revision="d70d5e5cd76c115adbdde282d8958fbdeb73046d",  # the published commit of the add-on repository
    # google/gemma-4-12B-it at 707f0a3b: 10 tensors, 99,845,840 bytes, bf16
    vision_addon_sha256="112725a204111dfdc5d29d2c4456818e4b6de33109991edfaa7120c731fb06a8",
    vision_addon_config_sha256="77f6b61591676bd7440bcd5633a8dbce3e87bd952c348ece524004d8e2a994cb",
    precision="bf16",
    # the 12B and its FP8 and tuned profiles (replace keeps it): choice at every option count and yes/no; score
    # questions of 3 to 4 levels and of 10 or more (score 5 to 6 failed its check, 7 to 9 was not measured)
    large_calibration_types=("choice", "noul", ("score", 3, 4), ("score", 10, None)),
)

GEMMA4_FP8 = replace(
    GEMMA4,
    key="gemma-4-12b-fp8",
    served_name="decisio-gemma-4-12b-it-fp8-letters",
    # FP8 on load, as the 31B (vLLM 0.31.0's online per-tensor FP8); a stored conversion that declares FP8 is loaded
    # as stored (as_loaded) and holds the same tensors (the conversion
    # has 192 fused groups, the loader changes 0 weights)
    quantization="fp8",
    precision="fp8",
)

GEMMA4_31B = Family(
    key="gemma-4-31b",
    model_types=("gemma4",),
    model="google/gemma-4-31B-it",
    revision="842da3794eaa0b77d5f08bae87a17459d91ff475",
    served_name="decisio-gemma-4-31b-it-letters",
    pad_to="none",
    limit_mm={"image": 0, "video": 0},
    context_ceiling=98304,
    # vLLM's text class of the Gemma4ForConditionalGeneration checkpoint, the vision tower left out at load
    classes={"text-only": "DecisioGemma4TextOnly", "hidden-readout": "DecisioGemma4HiddenReadout"},
    head_rows=GEMMA4.head_rows,
    softcap=30.0,
    head_label_logprobs="engine",
    # images: read at 280 soft tokens (image_budget stays None: the model's own default). The scale is a temperature
    # fitted on images that softens the probabilities served at the text temperatures by a further factor of
    # 1.3761675778532716, fitted at budget 280 on 377 calibration items (held-out log loss 0.362 before, 0.333 after)
    image_temperature_scale=1.376,
    image_route="gemma",
    vision_addon_repo="tachara-ai/decisio-gemma-4-31b-vision",
    vision_addon_revision="1bea5641eb206dce72ee514c0e56f0e54c9dc025",  # the published commit of the add-on repository
    # google/gemma-4-31B-it at 842da379: 356 tensors (the vision tower and its projection), 1,151,536,584 bytes, bf16
    vision_addon_sha256="f2265e6a0456cea6587d3d214ce48447e6390f5a4e2749c45143aede4ee6c3fc",
    vision_addon_config_sha256="6c8343fd04ef9f9eceb2f45fd43a351a7ba2302beedfb50deb4e238ae047930f",
    mlx_working_images_gb=10.5,
    # 210,000 to 215,376: the 12B's 170,000 would put a label form (174,960) inside 5,376 dimensions
    hidden_start=210_000,
    temperature=5.252,
    choice_temperature=4.672,
    system_prompt=True,
    prompt_tail="spaced",
    answer_slot="template",
    label_variants="summed",
    noul_rendering="letters",
    layout="header",
    # FP8 on load (vLLM 0.30.0's online FP8): at bf16 the weights leave too little of one 96 GB card for a 32,768-token
    # context; a pinned FP8 checkpoint replaces this when one exists
    quantization="fp8",
    moe=False,
    # the small Gemma 4 checkpoints share the model type `gemma4`; they declare per-layer input embeddings, the 31B none
    per_layer_inputs=False,
    # as the 12B (hit unit 32)
    register_state_boundary=True,
    # before: registering after the response cost the 31B 39% and 26% of its throughput at 32 and 64 clients on new
    # 1,000-token states (p95 1.69 and 1.62 times), past the rule's 95% and 110%; on the 12B it held (0.99 and 0.98)
    # (runs/2026-10-06_latency-585w)
    register_boundary="before",
    # warm: four questions in one batch after the state's prefill, repeating exactly in-process; gated against
    # sequential (runs/2026-10-05_engine-death-gates: no choice changed, the largest probability difference 0.0073)
    multi_question="warm",
    mlx_working_gb=9,
)

# The 31B in bf16: Google's weights as published, no quantization (about 62 GB of weights; the default 31B is quantized
# to FP8 on load or served from its stored FP8 repository). The profile, temperatures and layout are the 31B's, so the
# precision is the only difference; the temperatures were fitted on the FP8 31B's reads and are not refitted on bf16.
# The context ceiling is 65,536, the 12B's, and the server serves the largest length that fits the card up to it (never
# below 32,768). Not measured at bf16 on this vLLM: on one 96 GB card with vLLM 0.30.0 the weights (57.91 GiB) left
# 20.24 GiB of KV cache at the 0.90 share, one 32,768-token request needed 27.51 GiB and vLLM put the most that fits at
# 24,096 tokens (EVAL_CARD.md 7.5), so a 96 GB card does not start at the default share; a larger card does, by that
# record's arithmetic (0.86 MiB of KV cache per token), and 0.31.0's cache manager may need less.
GEMMA4_31B_BF16 = replace(
    GEMMA4_31B,
    key="gemma-4-31b-bf16",
    served_name="decisio-gemma-4-31b-it-bf16-letters",
    quantization=None,
    precision="bf16",
    context_ceiling=65536,
    detected=False,
    vllm_only=True,
)

# The small base takes the 12B's prompt through its own chat template, in bf16 on the vLLM server, or on a Mac from an
# MLX conversion of a tuned model (`--backend mlx`; its Gated DeltaNet layers' state is MLX's ArraysCache, as the
# MoE's).
QWEN35_4B = Family(
    key="qwen3.5-4b",
    model_types=("qwen3_5",),
    model="Qwen/Qwen3.5-4B",
    revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    served_name="decisio-qwen3.5-4b-letters",
    # no front padding: the prompt is the one the model is read with elsewhere, token for token
    pad_to="none",
    limit_mm={"image": 0, "video": 0},
    # the text class of the checkpoint (plain RoPE; the multimodal class builds M-RoPE positions for every token), the
    # vision tower left out at load, as the Qwen MoE base
    classes={"text-only": "DecisioQwen3_5TextOnly", "hidden-readout": "DecisioQwen3_5HiddenReadout"},
    # tied embeddings: the output layer's rows are the input embedding
    head_rows=("lm_head.weight", "model.language_model.embed_tokens.weight", "model.embed_tokens.weight"),
    temperature=1.0,
    system_prompt=True,
    prompt_tail="spaced",
    answer_slot="template",
    label_variants="summed",
    noul_rendering="letters",
    layout="header",
    hidden_size=2560,
    # images (`--images on`): the checkpoint's multimodal class (Qwen3_5ForConditionalGeneration) reads text and
    # pictures as one engine, each picture at the processor's own pixel bounds; the head-capable class has a multimodal
    # form, so a server with images on keeps the intent head for its text requests. A picture is read at no more than
    # `image_budget` tokens (the processor's upper pixel bound, budget x 32 x 32), unless --image-budget says otherwise
    image_budget=1120,
    image_route="qwen",
    image_classes={"text-only": None, "hidden-readout": "DecisioQwen3_5ImageHiddenReadout"},
    # --backend mlx --images on: the vision tower for an MLX conversion made for text, kept beside the 8-bit
    # conversion's weights in the tuned model's MLX repository (the add-on's two files; Qwen/Qwen3.5-4B at 851bf6e8:
    # 297 tensors, 667,061,480 bytes, bf16, byte for byte the base's, shared by the base and every model tuned from it)
    vision_addon_repo="tachara-ai/Decisio-mini-4b-v1-mlx8-calibrated",
    vision_addon_revision="6f5443784ffb4d0d315761cffe6b5652523c58fb",  # the commit that added the files
    vision_addon_sha256="3e56d7dd6330b3ee325b7a593776d97bbe9398f194cf187ee31f9589a65a6075",
    vision_addon_config_sha256="771662d7fb35ac3e3896c8198ef65d747cd7e2428377427833690b36690e3c95",
    # an MLX conversion of the tuned 4B peaks 5.0 GB above its weights at 33.7k tokens of state, at 8 and at 6 bits
    # (8-bit: 4.47 -> 9.47 GB; 6-bit: 3.42 -> 8.42 GB, one Apple M5 Pro, 64 GB), rounded up with a margin, as the others
    mlx_working_gb=6,
    # --backend mlx --images on: the largest picture the processor allows (16,304 tokens, 5,000 by 4,000 pixels) peaked
    # at 15.0 GB in MLX on the 8-bit conversion with the bf16 tower (about 4.8 GB of weights), so 10.2 GB above the
    # weights, rounded up (one Apple M5 Pro, 64 GB; a 1,920 by 1,080 picture peaked at 7.0 GB)
    mlx_working_images_gb=11,
)

# These bases read images through their own multimodal class, without the intent head.
# The temperature scales and 16,384-token budgets were selected on the calibration half of the image study.
QWEN35_9B = Family(
    key="qwen3.5-9b",
    model_types=("qwen3_5",),
    model="Qwen/Qwen3.5-9B",
    revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    served_name="decisio-qwen3.5-9b-letters",
    pad_to="none",
    limit_mm={"image": 0, "video": 0},
    image_temperature_scale=1.20136293325129,
    system_prompt=True,
    prompt_tail="spaced",
    answer_slot="template",
    label_variants="summed",
    noul_rendering="letters",
    layout="header",
    hidden_size=4096,
    image_budget=16384,
    image_route="qwen",
    # Conservative working-set allowances pending a full 32k-token MLX server measurement.
    # The 6-bit conversion's 100-image diagnostic peaked at 11.4 GB in MLX.
    mlx_working_gb=10,
    mlx_working_images_gb=18,
)

QWEN38_27B = replace(
    QWEN35_9B,
    key="qwen3.8-27b",
    model="Qwen/Qwen3.8-27B-FP8",
    revision="c3a462cc3d38cf351f3b26cbd763469eeb74ef81",
    served_name="decisio-qwen3.8-27b-letters",
    image_temperature_scale=1.0753299664088496,
    hidden_size=5120,
    vllm_only=True,
    mlx_working_gb=0,
    mlx_working_images_gb=0,
)

# Strands Decider v2 12B (StrandsAgents/strands-decider-12B-gemma4-v2-2611), a draft profile for a serving comparison:
# Gemma 4 12B with its decoder fine-tuned and a 255-row answer-code readout in place of the LM head. decisio reads it
# causally on vLLM from a conversion (`python -m decisio.hub_strands convert`) that writes the readout rows into an
# untied LM head at the 255 code token ids and opens every layer's window to the context (the checkpoint was trained
# with no window), and serves it with the Strands prompt (PromptFormat.template "strands-chat"): no system turn, the
# codes read bare in the model's turn, one form per code, yes/no as its two sides false first. Its own temperature
# (decision_config.json), after vLLM's soft cap of 30 as Strands Decider applies it. No intent head, no images. Served
# with --base only (its model type is the 12B's).
STRANDS_12B = Family(
    key="strands-decider-12b",
    model_types=("gemma4_unified",),
    model="StrandsAgents/strands-decider-12B-gemma4-v2-2611",
    revision="41d5dc0d20a4deb2835690eb7529ee92463f6c9f",
    served_name="decisio-strands-decider-12b-letters",
    pad_to="none",
    limit_mm={"image": 0, "video": 0, "audio": 0},
    classes={"text-only": None},
    head_rows=("lm_head.weight",),
    softcap=30.0,
    head_label_logprobs="engine",
    hidden_start=170_000,
    temperature=1.5571,
    system_prompt=False,
    prompt_tail="spaced",
    answer_slot="template",
    label_variants="single",
    noul_rendering="letters",
    layout="plain",
    register_state_boundary=True,
    precision="bf16",
    detected=False,
    vllm_only=True,
    template="strands-chat",
)

STRANDS_12B_FP8 = replace(
    STRANDS_12B,
    key="strands-decider-12b-fp8",
    served_name="decisio-strands-decider-12b-fp8-letters",
    quantization="fp8",
    precision="fp8",
)

# Strands Decider v2 31B (StrandsAgents/strands-decider-31B-gemma4-v2-2611), the same draft profile on Gemma 4 31B: the
# prompt, the codes and their token ids are the 12B's (the same tokenizer), its own temperature from its
# decision_config.json. The checkpoint is sharded (two files and an index), and its layout is the 31B's
# (Gemma4ForConditionalGeneration), so the text model loads through decisio's text-only class of that layout. Served
# with --base only (its model type is the 31B's). In bf16 the weights (about 58 GiB) leave room for a context of about
# 16,384 tokens on one 96 GB card with every window opened; the FP8 profile quantizes on load, as the 31B does.
STRANDS_31B = replace(
    STRANDS_12B,
    key="strands-decider-31b",
    model_types=("gemma4",),
    model="StrandsAgents/strands-decider-31B-gemma4-v2-2611",
    revision="ddaf9e068f5277e17a3e1d7ae7ffdecbd67fbebb",
    served_name="decisio-strands-decider-31b-letters",
    limit_mm={"image": 0, "video": 0},
    classes={"text-only": "DecisioGemma4TextOnly"},
    head_rows=GEMMA4_31B.head_rows,
    # as the 31B: the 12B's 170,000 would put a label form inside 5,376 dimensions
    hidden_start=210_000,
    temperature=1.6186,
    moe=False,
    per_layer_inputs=False,
)

STRANDS_31B_FP8 = replace(
    STRANDS_31B,
    key="strands-decider-31b-fp8",
    served_name="decisio-strands-decider-31b-fp8-letters",
    quantization="fp8",
    precision="fp8",
)

FAMILIES = (
    QWEN,
    GEMMA4,
    GEMMA4_FP8,
    GEMMA4_31B,
    GEMMA4_31B_BF16,
    QWEN35_4B,
    QWEN35_9B,
    QWEN38_27B,
    STRANDS_12B,
    STRANDS_12B_FP8,
    STRANDS_31B,
    STRANDS_31B_FP8,
)
BASES = {f.key: f for f in FAMILIES}
# the base a vLLM server serves when neither --base nor --model is given (0.10.0; before, the server refused to start
# and the container served the Qwen base); a --model alone still brings the base its checkpoint declares
DEFAULT_BASE = "gemma-4-31b"


def pinned_revision(model: str, revision: str | None = None) -> str | None:
    """The revision to load `model` at: the one given, else the pin of the base whose checkpoint `model` is (however it
    was named: --base, --model, the container's entrypoint), else None. A local directory that happens to be called
    like a base's repository is not that repository and gets no pin."""
    if revision is not None:
        return revision
    if Path(model).exists():
        return None
    return next((f.revision for f in FAMILIES if f.model == model), None)


def read_config(model: str, revision: str | None = None) -> dict:
    """The checkpoint's config.json: from a local directory, else from the Hugging Face hub (that file alone)."""
    p = Path(model)
    if (p / "config.json").is_file():
        return json.loads((p / "config.json").read_text())
    if p.exists():
        return {}
    try:
        from huggingface_hub import hf_hub_download

        return json.loads(Path(hf_hub_download(model, "config.json", revision=revision)).read_text())
    except Exception:
        return {}


def declares_fp8(config: dict) -> bool:
    """Whether a checkpoint's config.json declares FP8 weights: a `quantization_config` (at the top or in `text_config`)
    whose method is an FP8 one, or compressed-tensors with an 8-bit float scheme. An MLX conversion declares its own
    `quantization` (bits, group size) instead."""
    for c in (config, config.get("text_config") or {}):
        q = c.get("quantization_config") or {}
        method = str(q.get("quant_method", "")).lower()
        if "fp8" in method:
            return True
        if method == "compressed-tensors":
            for group in (q.get("config_groups") or {}).values():
                w = group.get("weights") or {}
                if w.get("type") == "float" and w.get("num_bits") == 8:
                    return True
    return False


def matches(fam: Family, config: dict) -> bool:
    """Whether a checkpoint's config.json is of this base's kind: its model type, and where bases share one, the
    mixture-of-experts flag, the per-layer input embeddings (the small Gemma 4 models against the 31B) and the hidden
    size (one size of a model type served, the others refused)."""
    text = config.get("text_config") or config
    return (
        config.get("model_type") in fam.model_types
        and (fam.moe is None or fam.moe == bool(text.get("enable_moe_block")))
        and (fam.per_layer_inputs is None or fam.per_layer_inputs == bool(text.get("hidden_size_per_layer_input")))
        and (fam.hidden_size is None or fam.hidden_size == text.get("hidden_size"))
    )


def refuse_e4b(name: str | None, config: dict | None = None) -> None:
    """Refuse the removed small base by name or from the checkpoint's architecture."""
    named = isinstance(name, str) and name.lower() in ("gemma-4-e4b", "google/gemma-4-e4b-it")
    config = config or {}
    text = config.get("text_config") or config
    detected = (
        config.get("model_type") == "gemma4"
        and text.get("hidden_size") == 2560
        and text.get("hidden_size_per_layer_input")
        and not text.get("enable_moe_block")
    )
    if named or detected:
        raise ValueError(
            "Gemma 4 E4B support was removed in decisio 0.56.0. Use --base qwen3.5-4b for the small model."
        )


def family_of(model: str | None, revision: str | None = None, lenient: bool = False) -> Family:
    """The base a checkpoint (a local directory or a hub id) belongs to. No checkpoint named is the default base
    (Qwen). A checkpoint whose config.json names a model type no base serves, or has no readable config.json, is
    refused with the supported bases named: it used to be given the Qwen profile silently, whose classes, token
    ranges and temperatures were fitted for another model. `--base <key>` with `--model` is the explicit way to serve a
    checkpoint as a base's profile. `lenient` (the CPU stand-in, which serves a small Qwen3 model to develop the routes
    and is not a measured system) keeps the old answer for them, the Qwen profile. DECISIO_BASE, when set to a base's
    key, overrides the detection (tokenizer-only tests)."""
    forced = os.environ.get("DECISIO_BASE")
    refuse_e4b(model)
    if forced:
        refuse_e4b(forced)
        if forced not in BASES:
            raise ValueError(f"DECISIO_BASE={forced!r} is not one of {sorted(BASES)}")
        return BASES[forced]
    if model is None:
        return QWEN
    cfg = read_config(model, revision)
    refuse_e4b(model, cfg)
    # a checkpoint named by the hub id of a base served with --base only, whose model type is another base's (Strands
    # Decider's is the 12B's), is that base, where no detected base has the same checkpoint (the 31B in bf16 and FP8)
    named = [f for f in FAMILIES if f.model == model and not f.detected]
    if named and not any(f.detected and f.model == model for f in FAMILIES) and matches(named[0], cfg):
        return as_loaded(named[0], cfg)
    mt = cfg.get("model_type")
    found = [f for f in FAMILIES if f.detected and matches(f, cfg)]
    if len(found) > 1:  # one checkpoint in two precisions (the 12B): the one the checkpoint declares, bf16 unless FP8
        precision = "fp8" if declares_fp8(cfg) else "bf16"
        found = [f for f in found if f.precision == precision]
    found = found[0] if found else None
    if found is None and lenient:
        return QWEN
    if found is None:
        if not mt:
            what = "its config.json could not be read"
        elif any(mt in f.model_types for f in FAMILIES):  # a served model type in another size or variant
            what = f"its config.json names the model type {mt!r} in a size or variant"
        else:
            what = f"its config.json names the model type {mt!r}"
        raise ValueError(
            f"--model {model}: {what}, which no supported base serves (the bases: {', '.join(sorted(BASES))}). "
            "Give --base <key> with --model to serve a checkpoint as that base's profile, if it is one."
        )
    return as_loaded(found, cfg)


def as_loaded(fam: Family, config: dict) -> Family:
    """The profile a checkpoint is loaded under: a base that quantizes to FP8 on load does not quantize a checkpoint
    whose config.json already declares FP8 weights (a stored conversion, `python -m decisio.hub_fp8 convert`); vLLM
    loads it as stored. Everything else is the base's."""
    if fam.quantization == "fp8" and declares_fp8(config):
        return replace(fam, quantization=None)
    return fam


def check_profile_temperatures(fam: Family) -> None:
    """Refuse a base profile whose per-type temperatures or choice bands are malformed: `temperatures` names noul or
    score only (choice has `choice_temperature` and the bands), every value a positive finite number, the bands
    within 2 to 255 and not overlapping."""
    import math

    for k, v in fam.temperatures.items():
        if k not in ("noul", "score"):
            raise ValueError(f"{fam.key}: temperatures names {k!r}; only noul and score (choice has its own field)")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
            raise ValueError(f"{fam.key}: the {k} temperature must be a positive number, got {v!r}")
    it = fam.image_temperature_scale
    if it is not None and (
        isinstance(it, bool) or not isinstance(it, (int, float)) or not math.isfinite(it) or it <= 0
    ):
        raise ValueError(f"{fam.key}: the image temperature scale must be a positive number, got {it!r}")
    if fam.choice_bands:
        from decisio.serve.adapter_temperatures import AdapterFileError, validate_temperatures

        try:
            validate_temperatures({}, dict(fam.choice_bands), f"{fam.key} profile")
        except AdapterFileError as e:
            raise ValueError(str(e)) from e
