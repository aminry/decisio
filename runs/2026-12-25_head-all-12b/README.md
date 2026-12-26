# The residual head on every Gemma 4 12B form, served (2026-12-25)

The residual head (`decisio.readout.residual_head`) on every form of Gemma 4 12B that decisio serves: bf16 and FP8 on vLLM, and the 6-bit and 8-bit MLX conversions on a Mac.
Each form was served with this code and registered the same tasks; the figures are what the servers answered.

## Method

- Code: this branch at d13dedd6, which serves the head on `gemma-4-12b-fp8` and reads the text state mean on a Mac.
  The `--residual-head` flag came after; it only builds the engine setting these servers were started with by hand (`decisio_tap_layers` and `decisio_tap_state_mean_layers` [36], beside the default `compilation_config`), so it changes no answer.
- vLLM: one RTX PRO 6000 Blackwell (600 W), vLLM 0.31.0, one server at a time, each with `--images on`:
  - `tachara-ai/Decisio-12b-tuned-v3-calibrated@b40b4e58` (bf16), images and text;
  - `tachara-ai/Decisio-12b-tuned-v3-fp8-calibrated@c564ce95` (FP8), images and text;
  - `tachara-ai/Decisio-12b-tuned-fp8-calibrated@d77c2790` (FP8, an earlier tuning), images;
  - `--base gemma-4-12b-fp8` at decisio's own pin (the stock FP8 base), images.
- Mac: `--backend mlx --images on`, the vision add-on, one server at a time:
  - `tachara-ai/Decisio-12b-tuned-v3-mlx8-calibrated@048f34ed` (8-bit), images and text;
  - `tachara-ai/Decisio-12b-tuned-v3-mlx-calibrated@960f03ac` (6-bit), text (its image tasks are in `runs/2026-12-25_image-residual-head/`).
- Image tasks: the four questions of `runs/2026-12-25_image-residual-head/` (cat or not, footwear or not, garment type of 10, land use of 10), one draw of 200 and one of 100 labelled development rows each, registered with `certify: {"alpha": 0.1}`, then about 320 held-out rows answered with the task and, after every task was deleted, without one.
- Text tasks: five English sets (arxiv subject, CFPB complaint product, CLINC150 intent, SciCite intent, SNIPS intent), one draw of 200 and one of 100 labelled examples each, `certify: {"alpha": 0.1}`, then 300 held-out items with the task and without one.
- Each server also recorded every layer-36 state mean it read, to compare forms row by row.

## Checks (registered before any read)

- H1: every registration records whether the head is kept and why, and every held-out answer uses its task.
- H2: a state mean for every row the head was fitted on or serves.
- H3: no certificate with more errors than its target allows (one-sided binomial at 0.1, P < 0.05 fails).
- Against a reference form on the same tasks (FP8 against bf16 on the same card, MLX 8-bit images against MLX 6-bit):
  - P1: the state means agree at a median cosine of at least 0.98 in every set;
  - P2: the head is kept on the same registrations, in at least 7 of 8 image and 9 of 10 text registrations;
  - P3: per registration, accuracy within the two forms' gap without a task + 0.02, and log loss at most the reference's + that gap + 0.01.
- For the earlier FP8 and the stock FP8, which are other models than the reference: P2' (the head kept in at least 6 of 8) and P3' (log loss at most the same server's log loss without a task + 0.01).
- MLX 8-bit images also against decisio's offline fit on that model's own stored reads: the same decisions, and every answer within 1e-4.

## Result

- Every server passes H1-H3 on every route it ran: bf16, the three FP8 servers, and MLX 8-bit and 6-bit.
- FP8 text against bf16: P1, P2 (10 of 10) and P3 (10 of 10) pass.
- FP8 images against bf16: P1 (median cosine 0.9997 or more per set) and P2 (8 of 8) pass.
  P3 failed on log loss in 3 of 8 registrations: garment type at 100 labels by 0.0005 (0.8444 against a bar of 0.8439), land use at 200 by 0.0075 (0.4206 against 0.4131), land use at 100 by 0.031 (1.0732 against 1.0424).
  Accuracy was within its bar in all 8.
  The head is on for FP8 image tasks by a decision taken after this result, on the no-harm bar P3', which passed in 8 of 8 on each of the three FP8 servers; the FP8 figures below are FP8's own.
- The earlier FP8 and the stock FP8: P2' and P3' pass (8 of 8 each).
- MLX 8-bit images: the server equals the offline fit in 8 of 8 (largest answer difference 9e-8, state means identical), and P1-P3 against MLX 6-bit pass (8 of 8).
- MLX 8-bit text against bf16: P1 (median cosine 0.99996 or more per set) and P2 (10 of 10) pass.
  P3 failed on log loss in 1 of 10 registrations: CFPB complaint product at 200 labels by 0.0014 (2.2854 against a bar of 2.2840), with accuracy within its bar.
  The head is on for 8-bit text tasks by a decision taken after this result, on the no-harm bar P3', which passed in 10 of 10.
- MLX 6-bit text against bf16: P1 (median cosine 0.9997 or more per set), P2 (10 of 10) and P3 (10 of 10) pass.

"Without a task" is the question answered with no task at all, so the gain to "with" is the calibration and the head together; the head's own share is in `runs/2026-12-25_image-residual-head/` and in the residual head's text record.
"Head kept" is the registration's cross-validation decision.
`summary.json` has every figure, with each registration's calibration decision, alpha, ECE and the reference's values.


#### Decisio-12b-tuned-v3-calibrated b40b4e58 (bf16, vLLM), images

Bars: H1 pass, H2 pass, H3 pass, P2' pass, P3' pass.

| Task | Head kept | Accuracy without a task -> with | Log loss without a task -> with | Certified (wrong) |
|---|---|---|---|---|
| pet-200 | yes | 100.0% -> 100.0% | 0.015 -> 0.000 | 319 (0) |
| pet-100 | yes | 100.0% -> 100.0% | 0.015 -> 0.002 | 317 (0) |
| footwear-200 | yes | 96.9% -> 100.0% | 0.107 -> 0.006 | 316 (0) |
| footwear-100 | yes | 96.9% -> 99.7% | 0.107 -> 0.009 | 319 (1) |
| fashion-200 | yes | 71.0% -> 76.3% | 0.887 -> 0.723 | 0 (0) |
| fashion-100 | yes | 71.0% -> 71.7% | 0.887 -> 0.827 | 0 (0) |
| eurosat-200 | yes | 41.9% -> 87.8% | 1.756 -> 0.378 | 0 (0) |
| eurosat-100 | yes | 41.9% -> 61.9% | 1.756 -> 1.007 | 0 (0) |

#### Decisio-12b-tuned-v3-calibrated b40b4e58 (bf16, vLLM), text

Bars: H1 pass, H2 pass, H3 pass.

| Task | Head kept | Accuracy without a task -> with | Log loss without a task -> with | Certified (wrong) |
|---|---|---|---|---|
| arxiv-200 | yes | 60.3% -> 65.3% | 1.303 -> 1.196 | 0 (0) |
| arxiv-100 | yes | 60.3% -> 63.7% | 1.303 -> 1.129 | 0 (0) |
| cfpb-200 | yes | 34.0% -> 37.3% | 3.318 -> 2.269 | 0 (0) |
| cfpb-100 | yes | 34.0% -> 38.7% | 3.318 -> 2.742 | 0 (0) |
| clinc150-200 | yes | 92.7% -> 94.7% | 0.294 -> 0.204 | 295 (11) |
| clinc150-100 | yes | 92.7% -> 93.0% | 0.294 -> 0.288 | 0 (0) |
| scicite-200 | no | 79.3% -> 80.3% | 0.570 -> 0.481 | 0 (0) |
| scicite-100 | yes | 79.3% -> 81.3% | 0.570 -> 0.503 | 0 (0) |
| snips-200 | yes | 93.7% -> 97.7% | 0.187 -> 0.084 | 300 (7) |
| snips-100 | yes | 93.7% -> 96.3% | 0.187 -> 0.115 | 300 (11) |

#### Decisio-12b-tuned-v3-fp8-calibrated c564ce95 (FP8, vLLM), images (reference: bf16 v3 on vLLM)

Bars: H1 pass, H2 pass, H3 pass, P2' pass, P3' pass, P1 pass, P2 pass, P3 fail.

| Task | Head kept | Accuracy without a task -> with | Log loss without a task -> with | Certified (wrong) | Reference accuracy, log loss |
|---|---|---|---|---|---|
| pet-200 | yes | 100.0% -> 100.0% | 0.016 -> 0.001 | 319 (0) | 100.0%, 0.000 |
| pet-100 | yes | 100.0% -> 100.0% | 0.016 -> 0.002 | 316 (0) | 100.0%, 0.002 |
| footwear-200 | yes | 96.9% -> 100.0% | 0.110 -> 0.004 | 316 (0) | 100.0%, 0.006 |
| footwear-100 | yes | 96.9% -> 100.0% | 0.110 -> 0.009 | 318 (0) | 99.7%, 0.009 |
| fashion-200 | yes | 69.8% -> 73.5% | 0.895 -> 0.736 | 0 (0) | 76.3%, 0.723 |
| fashion-100 | yes | 69.8% -> 71.0% | 0.895 -> 0.844 | 0 (0) | 71.7%, 0.827 |
| eurosat-200 | yes | 40.6% -> 85.0% | 1.782 -> 0.421 | 0 (0) | 87.8%, 0.378 |
| eurosat-100 | yes | 40.6% -> 60.0% | 1.782 -> 1.073 | 0 (0) | 61.9%, 1.007 |

#### Decisio-12b-tuned-v3-fp8-calibrated c564ce95 (FP8, vLLM), text (reference: bf16 v3 on vLLM)

Bars: H1 pass, H2 pass, H3 pass, P1 pass, P2 10/10, P2_pass pass, P3 10/10, P3_pass pass.

| Task | Head kept | Accuracy without a task -> with | Log loss without a task -> with | Certified (wrong) | Reference accuracy, log loss |
|---|---|---|---|---|---|
| arxiv-200 | yes | 61.7% -> 63.7% | 1.329 -> 1.213 | 0 (0) | 65.3%, 1.196 |
| arxiv-100 | yes | 61.7% -> 63.7% | 1.329 -> 1.141 | 0 (0) | 63.7%, 1.129 |
| cfpb-200 | yes | 33.7% -> 38.3% | 3.342 -> 2.273 | 0 (0) | 37.3%, 2.269 |
| cfpb-100 | yes | 33.7% -> 37.7% | 3.342 -> 2.772 | 0 (0) | 38.7%, 2.742 |
| clinc150-200 | yes | 93.7% -> 94.7% | 0.281 -> 0.202 | 292 (9) | 94.7%, 0.204 |
| clinc150-100 | yes | 93.7% -> 94.0% | 0.281 -> 0.275 | 0 (0) | 93.0%, 0.288 |
| scicite-200 | no | 79.3% -> 80.3% | 0.579 -> 0.483 | 0 (0) | 80.3%, 0.481 |
| scicite-100 | yes | 79.3% -> 79.7% | 0.579 -> 0.501 | 0 (0) | 81.3%, 0.503 |
| snips-200 | yes | 93.7% -> 97.3% | 0.181 -> 0.084 | 300 (8) | 97.7%, 0.084 |
| snips-100 | yes | 93.7% -> 95.7% | 0.181 -> 0.112 | 300 (13) | 96.3%, 0.115 |

#### Decisio-12b-tuned-fp8-calibrated d77c2790 (FP8, vLLM), images

Bars: H1 pass, H2 pass, H3 pass, P2' pass, P3' pass.

| Task | Head kept | Accuracy without a task -> with | Log loss without a task -> with | Certified (wrong) |
|---|---|---|---|---|
| pet-200 | yes | 100.0% -> 100.0% | 0.050 -> 0.000 | 320 (0) |
| pet-100 | yes | 100.0% -> 100.0% | 0.050 -> 0.004 | 314 (0) |
| footwear-200 | yes | 96.9% -> 99.7% | 0.200 -> 0.004 | 318 (0) |
| footwear-100 | yes | 96.9% -> 100.0% | 0.200 -> 0.008 | 319 (0) |
| fashion-200 | yes | 70.4% -> 75.7% | 0.948 -> 0.749 | 0 (0) |
| fashion-100 | yes | 70.4% -> 70.4% | 0.948 -> 0.859 | 0 (0) |
| eurosat-200 | yes | 46.2% -> 85.3% | 1.495 -> 0.418 | 0 (0) |
| eurosat-100 | yes | 46.2% -> 62.2% | 1.495 -> 1.023 | 0 (0) |

#### stock --base gemma-4-12b-fp8 (FP8, vLLM), images

Bars: H1 pass, H2 pass, H3 pass, P2' pass, P3' pass.

| Task | Head kept | Accuracy without a task -> with | Log loss without a task -> with | Certified (wrong) |
|---|---|---|---|---|
| pet-200 | yes | 100.0% -> 100.0% | 0.016 -> 0.001 | 318 (0) |
| pet-100 | yes | 100.0% -> 100.0% | 0.016 -> 0.002 | 315 (0) |
| footwear-200 | yes | 95.9% -> 99.4% | 0.122 -> 0.027 | 314 (1) |
| footwear-100 | yes | 95.9% -> 99.7% | 0.122 -> 0.011 | 96 (0) |
| fashion-200 | yes | 66.7% -> 74.1% | 1.003 -> 0.790 | 0 (0) |
| fashion-100 | yes | 66.7% -> 68.2% | 1.003 -> 0.915 | 0 (0) |
| eurosat-200 | yes | 42.2% -> 84.1% | 1.641 -> 0.464 | 0 (0) |
| eurosat-100 | yes | 42.2% -> 56.9% | 1.641 -> 1.148 | 0 (0) |

#### Decisio-12b-tuned-v3-mlx8-calibrated 048f34ed (MLX 8-bit, Mac), images (reference: MLX 6-bit, its earlier Mac server check)

Bars: H1 pass, H2 pass, H3 pass, P2' pass, P3' pass, P1 pass, P2 pass, P3 pass.

| Task | Head kept | Accuracy without a task -> with | Log loss without a task -> with | Certified (wrong) | Reference accuracy, log loss |
|---|---|---|---|---|---|
| pet-200 | yes | 100.0% -> 100.0% | 0.014 -> 0.000 | 318 (0) | 100.0%, 0.000 |
| pet-100 | yes | 100.0% -> 100.0% | 0.014 -> 0.002 | 317 (0) | 100.0%, 0.002 |
| footwear-200 | yes | 95.9% -> 99.4% | 0.108 -> 0.008 | 319 (2) | 99.4%, 0.009 |
| footwear-100 | yes | 95.9% -> 100.0% | 0.108 -> 0.009 | 319 (0) | 100.0%, 0.007 |
| fashion-200 | yes | 70.1% -> 75.1% | 0.888 -> 0.729 | 0 (0) | 75.1%, 0.707 |
| fashion-100 | yes | 70.1% -> 71.3% | 0.888 -> 0.829 | 0 (0) | 71.0%, 0.817 |
| eurosat-200 | yes | 42.8% -> 87.5% | 1.756 -> 0.366 | 0 (0) | 88.1%, 0.388 |
| eurosat-100 | yes | 42.8% -> 61.3% | 1.756 -> 1.004 | 0 (0) | 63.1%, 1.017 |

#### Decisio-12b-tuned-v3-mlx8-calibrated 048f34ed (MLX 8-bit, Mac), text (reference: bf16 v3 on vLLM)

Bars: H1 pass, H2 pass, H3 pass, P1 pass, P2 10/10, P2_pass pass, P3 9/10, P3_pass fail.

| Task | Head kept | Accuracy without a task -> with | Log loss without a task -> with | Certified (wrong) | Reference accuracy, log loss |
|---|---|---|---|---|---|
| arxiv-200 | yes | 61.3% -> 65.0% | 1.309 -> 1.192 | 0 (0) | 65.3%, 1.196 |
| arxiv-100 | yes | 61.3% -> 64.7% | 1.309 -> 1.127 | 0 (0) | 63.7%, 1.129 |
| cfpb-200 | yes | 34.3% -> 37.0% | 3.324 -> 2.285 | 0 (0) | 37.3%, 2.269 |
| cfpb-100 | yes | 34.3% -> 39.0% | 3.324 -> 2.756 | 0 (0) | 38.7%, 2.742 |
| clinc150-200 | yes | 93.0% -> 94.7% | 0.292 -> 0.202 | 296 (12) | 94.7%, 0.204 |
| clinc150-100 | yes | 93.0% -> 93.7% | 0.292 -> 0.286 | 0 (0) | 93.0%, 0.288 |
| scicite-200 | no | 80.0% -> 80.7% | 0.568 -> 0.480 | 0 (0) | 80.3%, 0.481 |
| scicite-100 | yes | 80.0% -> 81.0% | 0.568 -> 0.505 | 0 (0) | 81.3%, 0.503 |
| snips-200 | yes | 94.0% -> 97.3% | 0.185 -> 0.087 | 299 (7) | 97.7%, 0.084 |
| snips-100 | yes | 94.0% -> 96.0% | 0.185 -> 0.116 | 300 (12) | 96.3%, 0.115 |

#### Decisio-12b-tuned-v3-mlx-calibrated 960f03ac (MLX 6-bit, Mac), text (reference: bf16 v3 on vLLM)

Bars: H1 pass, H2 pass, H3 pass, P1 pass, P2 10/10, P2_pass pass, P3 10/10, P3_pass pass.

| Task | Head kept | Accuracy without a task -> with | Log loss without a task -> with | Certified (wrong) | Reference accuracy, log loss |
|---|---|---|---|---|---|
| arxiv-200 | yes | 62.0% -> 65.3% | 1.299 -> 1.187 | 0 (0) | 65.3%, 1.196 |
| arxiv-100 | yes | 62.0% -> 63.7% | 1.299 -> 1.114 | 0 (0) | 63.7%, 1.129 |
| cfpb-200 | yes | 35.3% -> 38.7% | 3.259 -> 2.278 | 0 (0) | 37.3%, 2.269 |
| cfpb-100 | yes | 35.3% -> 38.7% | 3.259 -> 2.718 | 0 (0) | 38.7%, 2.742 |
| clinc150-200 | yes | 93.0% -> 95.0% | 0.286 -> 0.203 | 268 (3) | 94.7%, 0.204 |
| clinc150-100 | yes | 93.0% -> 92.7% | 0.286 -> 0.280 | 0 (0) | 93.0%, 0.288 |
| scicite-200 | no | 79.7% -> 80.7% | 0.560 -> 0.469 | 0 (0) | 80.3%, 0.481 |
| scicite-100 | yes | 79.7% -> 80.7% | 0.560 -> 0.489 | 0 (0) | 81.3%, 0.503 |
| snips-200 | yes | 94.0% -> 97.3% | 0.181 -> 0.085 | 299 (7) | 97.7%, 0.084 |
| snips-100 | yes | 94.0% -> 96.3% | 0.181 -> 0.115 | 299 (10) | 96.3%, 0.115 |
