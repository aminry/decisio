<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright contributors to the decisio project -->

# Strands Decider 12B on the vLLM path (draft)

This draft lets decisio serve StrandsAgents/strands-decider-12B-gemma4-v2-2611 on its own vLLM engine, so the two serving stacks can be compared on the same weights.
It is a measurement aid, not a supported base yet.

## What the profile does

The bases `strands-decider-12b` (bf16) and `strands-decider-12b-fp8` (FP8 on load) render the model's own chat format (`strands-chat`).
The state goes in a `<state>` block and each question in a `<question type="...">` block with lettered options and the model's fixed header lines.
For every golden request without images that ships with the pinned checkpoint, the rendered token ids equal the checkpoint's own.
Yes/no questions are asked as a two-option choice with "false" first, then read back as yes/no.
Labels are read from the model's 255 single-token answer codes with the checkpoint's temperature 1.5571 and logit softcap 30.

## Converting the checkpoint

Strands Decider reads its answers from a separate readout matrix, not from the language model head.
`python -m decisio.hub_strands convert --source DIR --out DIR` writes a checkpoint vLLM can load:

- the weights file is linked unchanged;
- a new untied `lm_head.weight` is the input embeddings with the 255 answer-code rows replaced by the readout rows;
- the sliding window is opened to the full context (32,768 by default), because the model was trained with no window.

Only the answer-code rows are ever read, so the other head rows do not matter.

## What stays different

Strands' own engine reads the state with bidirectional attention, and each question attends to the whole state and to itself in both directions.
decisio's vLLM path is causal throughout.
Any accuracy gap between the two engines on the same weights comes from that difference.
The profile has no image route, no hidden-state heads and no fast-table students.
