# The residual head on image tasks, measured offline (2026-12-25)

What the residual head (`decisio.readout.residual_head`) adds to an image task, on top of the task's gated calibration, on four public image sets.
The figures are decisio's own fitting and serving code applied to stored reads of a real server; the head's code is unchanged from the text tasks', except that image yes/no questions are in scope.

## Method

- Server: the tuned Gemma 4 12B (six-bit MLX conversion, calibrated) with its vision add-on, `--backend mlx --images on`, image budget 560, prefix cache off.
- Sets, each split into about 320 development and 320 held-out rows (near-duplicate pictures kept on one side, labels balanced):
  - Oxford-IIIT Pet, test labels: "Is the animal shown a cat?" (yes/no).
  - Fashion-MNIST test: "Is the item shown footwear (a sandal, a sneaker or an ankle boot)?" (yes/no), and "What kind of clothing or accessory is shown?" (choice of 10).
  - EuroSAT RGB: "Which land use or land cover best describes this satellite image?" (choice of 10).
- Each request: the picture alone in the state, one question.
- Reads: every row's plain readout and its state mean, the mean of decoder layer 36's output over the state's image block (the begin-of-image token, the picture's soft tokens, the end-of-image token), as the server's own forward computes it.
  The served probabilities of that read equal the server's ordinary read of the same rows exactly.
- Registrations: 100 and 200 labelled development rows, 20 seeded draws each, with `certify: {"alpha": 0.1}` (half held out for the certificate), through `POST /v1/tasks` in process over the stored readouts, as 0.67.0 registers an image task (its no-harm gate included).
- Without the head: the task as 0.67.0 serves it (its calibration where the gate applied it, else the readout at the image temperature).
- With the head: `fit_residual_head` on the fit half's state means, with the offset `head_v2_base` of the fit half (its five-fold cross-validation, penalty list and weight ramp as for text), applied with `apply_residual_head`; the certificate made on the held-out half's served answers with the head.
- Measured on the held-out rows: accuracy, log loss, ten-bin top-label calibration error (ECE), and the share of answers certified at alpha 0.1; differences are with-head minus without, paired by draw, with a 95% interval over the 20 draws (t, 19 degrees of freedom).
  The interval is over the draws of the labelled examples; the held-out rows are the same in every draw.
- The checks were registered before any score was read: no harm in any cell (interval of the log-loss and ECE differences not above 0, accuracy not below, no certified error beyond binomial noise at alpha 0.1, one-sided P < 0.05), and a log-loss gain on at least one weaker task.

## Result

Means over 20 draws; d is with-head minus without, with its 95% interval.

| Task | Labels | Head kept | Accuracy without -> with | Log loss without -> with | d log loss | ECE without -> with | Certified share at alpha 0.1 |
|---|---:|---:|---|---|---|---|---|
| Land use (EuroSAT, 10 options) | 200 | 20 of 20 | 50.7% -> 86.1% | 1.397 -> 0.436 | -0.961 [-0.978, -0.944] | 0.071 -> 0.043 | 0% -> 27.3% |
| Land use | 100 | 20 of 20 | 47.1% -> 66.8% | 1.490 -> 0.955 | -0.534 [-0.589, -0.480] | 0.112 -> 0.108 | 0% -> 0% |
| Garment type (Fashion-MNIST, 10 options) | 200 | 20 of 20 | 71.3% -> 76.8% | 0.813 -> 0.673 | -0.140 [-0.165, -0.115] | 0.053 -> 0.047 | 0% -> 3.5% |
| Garment type | 100 | 19 of 20 | 70.9% -> 73.0% | 0.835 -> 0.769 | -0.066 [-0.084, -0.048] | 0.053 -> 0.051 | 0% -> 0% |
| Footwear (yes/no) | 200 | 20 of 20 | 96.2% -> 99.7% | 0.105 -> 0.008 | -0.097 [-0.104, -0.090] | 0.035 -> 0.003 | 99.0% -> 99.2% |
| Footwear | 100 | 20 of 20 | 96.2% -> 98.8% | 0.106 -> 0.032 | -0.074 [-0.082, -0.065] | 0.035 -> 0.013 | 68.4% -> 93.4% |
| Cat or not (Oxford-IIIT Pet, yes/no) | 200 | 20 of 20 | 100% -> 100% | 0.0141 -> 0.0001 | -0.0140 [-0.0141, -0.0140] | 0.014 -> 0.0001 | 99.4% -> 99.6% |
| Cat or not | 100 | 20 of 20 | 100% -> 100% | 0.0156 -> 0.0023 | -0.0133 [-0.0137, -0.0128] | 0.015 -> 0.002 | 97.4% -> 97.4% |

Every certified error was within binomial noise of alpha 0.1; the largest was 25 wrong of 227 certified answers (11.0%, P = 0.34) in one garment-type draw at 200 labels.
`summary.json` has every figure, with the intervals of the accuracy and ECE differences.

What else was measured, for the record:
- The layer matters little: the head on layers 12 to 30 was a little better than on 36, and on 42 and 48 a little worse (land use at 200 labels: 84.6% to 86.6% across those layers).
- At 100 labelled examples the head serves at about a third of its weight (the ramp `clip((n - 50) / 150, 0, 1)`); on land use a plain classifier on the state means alone was better there (76.8%), while at 200 labelled examples the head was better than it (86.1% against 84.7%).

## Server checks

The same arithmetic, registered by a server running this change, at draw 0 of each cell (100 and 200 labels, `certify: {"alpha": 0.1}`), with every held-out row answered with the task.

On a Mac (`--backend mlx --images on`, the same checkpoint and flags as above, prefix cache off):
- all 8 registrations made the same calibration and head decisions as the offline fit, with the same head weight and certificate threshold;
- every served probability equals the offline one within 2.7e-7 (most within 1e-14), and so do accuracy, log loss and ECE;
- the state means the server read equal the stored reads' bit for bit (2,241 states, max abs difference 0).

On vLLM (one RTX PRO 6000, vLLM 0.31.0, `tachara-ai/Decisio-12b-tuned-v3-calibrated` at b40b4e58 in bf16, `--images on` with `--engine '{"additional_config": {"decisio_tap_layers": [36], "decisio_tap_state_mean_layers": [36]}}'`), against the Mac:
- the weights differ (bf16 against six-bit), so agreement is judged against the two engines' gap without any task, measured on plain reads of the same held-out rows;
- layer 36's state means of the same state and question: cosine median 0.9996, minimum 0.9966;
- the calibration and head decisions were the same in all 8 registrations, and no certified answer was wrong on either engine;
- per registration, accuracy differed by at most 1.6 points and log loss by at most 0.022, each within the plain reads' gap in that set plus 0.02 (accuracy) or 0.01 (log loss).

| Registration | Accuracy vLLM / Mac | Log loss vLLM / Mac | Plain reads' log loss vLLM / Mac |
|---|---|---|---|
| Cat or not, 200 | 100% / 100% | 0.0001 / 0.0001 | 0.0146 / 0.0175 |
| Cat or not, 100 | 100% / 100% | 0.0018 / 0.0019 | 0.0146 / 0.0175 |
| Footwear, 200 | 99.7% / 99.4% | 0.0054 / 0.0086 | 0.108 / 0.109 |
| Footwear, 100 | 100% / 100% | 0.0080 / 0.0069 | 0.108 / 0.109 |
| Garment type, 200 | 73.5% / 75.1% | 0.729 / 0.707 | 0.886 / 0.863 |
| Garment type, 100 | 71.7% / 71.0% | 0.823 / 0.817 | 0.886 / 0.863 |
| Land use, 200 | 87.5% / 88.1% | 0.375 / 0.388 | 1.763 / 1.798 |
| Land use, 100 | 61.6% / 63.1% | 1.015 / 1.017 | 1.763 / 1.798 |

## Limits

- One base (the tuned 12B on a Mac) and four questions on three public sets, each picture alone in the state; states that mix text and pictures, several pictures, and other bases were not measured.
- The table's figures are offline (decisio's fitting code on stored reads of the server); the server checks below cover one draw per cell, not all 20.
- Two-option choice questions and letter-choice options on images were not measured and get no head; text yes/no tasks keep the text rule (no head).
- The held-out rows are the same 320 per set in every draw, so the intervals say how much the draw of labelled examples moves the result, not how another sample of pictures would.
