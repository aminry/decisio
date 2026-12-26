# Text abstention tasks, fitted on what is served, measured on a Mac (2026-12-26)

What an abstention task (`POST /v1/abstention/tasks`) does for text requests, under the fit that reads examples as they are served and the acceptance rule with the sign test, against the fit and rule of 0.69.0.
The figures are decisio's own fitting and deciding code (`decisio.serve.abstention.fit` and `decide`) applied to stored reads of a real server, each read exactly as registration scores an example; two server checks register and serve draws of every cell.

## Method

- Server: the tuned Gemma 4 12B (`tachara-ai/Decisio-12b-tuned-v3-mlx-calibrated`, six-bit MLX), `--backend mlx`, its repository defaults (yes/no questions in letters; temperatures 1.0835 for choice and 1.4339 for yes/no, global 3.592), prefix cache off.
- Questions, from the public CLINC150 (with its out-of-scope messages) and BANKING77 test sets, each on 400 development and 400 held-out rows (300 answerable, 100 out-of-scope messages, labelled `null`):
  - CLINC150, 150 intents and a declared "out of scope" option (`match: option_set`);
  - BANKING77, 77 intents, an appended "can't tell" (`match: imajev_extension`), the out-of-scope messages in its question;
  - "Is this user request about a payment card?" (yes/no) on BANKING77 messages (yes for the 27 card intents), an appended "can't tell".
- Registrations: 20, 100 and 200 labelled development rows (three quarters answerable), 20 seeded draws each.
- Measured on every held-out row against the plain behaviour (the question served without a threshold): rows right, false abstentions (abstaining on an answerable row), answered shares.
- The checks were registered before any score was read: in every draw where a threshold is applied, no significantly fewer rows right and no significantly more false abstentions (exact one-sided McNemar, Bonferroni over the applied draws of a cell); and the mean changes over 20 draws, with 95% intervals, not on the wrong side of 0.
- The acceptance rule was chosen on development rows alone, by fitting each draw and scoring the development rows outside it, among five candidates in a fixed order (the rule as it was, sign tests at 0.05 and 0.01, a minimum gain scaled to the number of examples, no added false abstention): the rule as it was failed; the sign test at 0.01 was the first that passed every cell.

## Result

Means over 20 draws of the held-out change against plain (the question served without a threshold), out of 400 held-out rows (300 answerable).

**This change** (the fit on what is served, and the sign test at 0.01):

| Task | Labels | Threshold applied | Right, change [95%] | False abstentions, change [95%] | Answered, answerable / unanswerable rows (plain) | Accuracy on answered answerable rows (plain) |
|---|---:|---:|---|---|---|---|
| CLINC150 (declared option) | 200 | 0 of 20 | 0 | 0 | 99.3% / 26% (99.3% / 26%) | 89.6% (89.6%) |
| CLINC150 (declared option) | 100 | 0 of 20 | 0 | 0 | 99.3% / 26% (99.3% / 26%) | 89.6% (89.6%) |
| CLINC150 (declared option) | 20 | 0 of 20 | 0 | 0 | 99.3% / 26% (99.3% / 26%) | 89.6% (89.6%) |
| BANKING77 (appended option) | 200 | 1 of 20 | +4.7 [-5.1, +14.4] | +0.15 [-0.16, +0.46] | 100% / 95.2% (100% / 100%) | 74.6% (74.7%) |
| BANKING77 (appended option) | 100 | 5 of 20 | +22.9 [+3.9, +42.0] | +0.55 [-0.05, +1.15] | 99.8% / 76% (100% / 100%) | 74.5% (74.7%) |
| BANKING77 (appended option) | 20 | 0 of 20 | 0 | 0 | 100% / 100% (100% / 100%) | 74.7% (74.7%) |
| Card or not, yes/no (appended option) | 200 | 0 of 20 | 0 | 0 | 100% / 100% (100% / 100%) | 73% (73%) |
| Card or not, yes/no (appended option) | 100 | 0 of 20 | 0 | 0 | 100% / 100% (100% / 100%) | 73% (73%) |
| Card or not, yes/no (appended option) | 20 | 0 of 20 | 0 | 0 | 100% / 100% (100% / 100%) | 73% (73%) |

- Both checks hold in every cell: no applied draw got significantly fewer rows right or made significantly more false abstentions, and no interval of the mean change is on the wrong side of 0.
- Where no threshold applied, the task served exactly the plain answers.
- On CLINC150 the declared "out of scope" option is already on top for about three quarters of the out-of-scope messages, which leaves little for a threshold to add.
  On the yes/no question the model answers "no" with confidence on the out-of-scope messages, and the thresholds the rule without the test kept there never abstained on one of them.

**Without the sign test** (this fit, the rule as it was for text):

| Task | Labels | Threshold applied | Right, change [95%] | False abstentions, change [95%] |
|---|---:|---:|---|---|
| CLINC150 (declared option) | 200 | 2 of 20 | +0.1 [-0.1, +0.2] | +0.10 [-0.04, +0.24] |
| CLINC150 (declared option) | 100 | 3 of 20 | +0.7 [-0.4, +1.8] | +0.25 [-0.23, +0.73] |
| CLINC150 (declared option) | 20 | 1 of 20 | +0.2 [-0.2, +0.6] | +0.85 [-0.93, +2.63] |
| BANKING77 (appended option) | 200 | 1 of 20 | +4.7 [-5.1, +14.4] | +0.15 [-0.16, +0.46] |
| BANKING77 (appended option) | 100 | 5 of 20 | +22.9 [+3.9, +42.0] | +0.55 [-0.05, +1.15] |
| BANKING77 (appended option) | 20 | 16 of 20 | +72.7 [+55.2, +90.2] | +2.50 [+1.38, +3.62] |
| Card or not, yes/no (appended option) | 200 | 18 of 20 | +4.2 [+3.5, +5.0] | +1.20 [+0.64, +1.76] |
| Card or not, yes/no (appended option) | 100 | 13 of 20 | +3.1 [+2.0, +4.2] | +0.55 [+0.04, +1.06] |
| Card or not, yes/no (appended option) | 20 | 5 of 20 | +1.2 [+0.2, +2.3] | 0 |

- The mean false abstentions rise above 0 at BANKING77 with 20 examples and on the yes/no question with 100 and 200, and the one applied draw on CLINC150 with 20 examples abstained on significantly more answerable rows than plain.
- The price of the test is the BANKING77 task with 20 examples: without it, 16 draws caught about three quarters of the out-of-scope messages (72.7 more rows right) at 2.5 more false abstentions; with it, such a task keeps the plain behaviour until it has more unanswerable examples.

**As 0.69.0 fitted an appended option** (the global temperature, the plain question in words with no readout task), with the rule without the test, scored on what the server serves:

| Task | Labels | Threshold applied | Right, change [95%] | False abstentions, change [95%] |
|---|---:|---:|---|---|
| BANKING77 (appended option) | 200 | 8 of 20 | +36.8 [+15.2, +58.4] | +2.00 [+0.82, +3.18] |
| BANKING77 (appended option) | 100 | 14 of 20 | +64.6 [+44.3, +84.9] | +3.10 [+2.06, +4.14] |
| BANKING77 (appended option) | 20 | 16 of 20 | +73.8 [+56.0, +91.5] | +3.65 [+2.71, +4.59] |
| Card or not, yes/no (appended option) | 200 | 3 of 20 | +0.2 [-0.3, +0.7] | +0.85 [-0.38, +2.08] |
| Card or not, yes/no (appended option) | 100 | 4 of 20 | +0.7 [-0.3, +1.6] | +0.50 [-0.55, +1.55] |
| Card or not, yes/no (appended option) | 20 | 2 of 20 | -1.1 [-3.2, +1.0] | +2.00 [-1.26, +5.26] |

- CLINC150 (declared option) is unchanged by the fit.
- On BANKING77 the mean false abstentions are above 0 at every size; on the yes/no question one or two applied draws per size abstained on significantly more answerable rows than plain.

**Which thresholds change.**
Of the 20 draws per cell, the fit changed the decision or threshold of 8, 14 and 17 BANKING77 draws (200, 100, 20 labels) and 17, 10 and 7 yes/no draws, and none on CLINC150.
The sign test then changed 2, 3 and 1 CLINC150 draws, 16 BANKING77 draws at 20 labels, and 18, 13 and 5 yes/no draws, all to the plain behaviour.
`summary.json` has every figure, the applied draws one by one, and the counts.

## Server checks

- A server running the fit (before the sign test) registered draw 0 of six cells (20 and 200 labels) and served every held-out row with the task (2,400 answers): every registration made the same decision and threshold as the offline fit, every served decision equals `decide` on the registration's read, and every served probability equals that read exactly (largest difference 0), with thresholds applied at BANKING77 with 20 labels and the yes/no question with 20 and 200.
- A server running this change registered draw 0 of all nine cells: every registration made the same decision and threshold as the offline fit with the sign test (a threshold only at BANKING77 with 100 labels), and every one of its 960 example reads equals the stored read exactly.

## Limits

- One base (the tuned 12B on a Mac) and three questions on two public sets; unanswerable rows are out-of-scope messages, which is one kind of unanswerable request among many.
- The vLLM path was covered by CPU tests of the same registration and serving code, not measured on a GPU.
- The held-out rows are the same in every draw, so the intervals say how much the draw of labelled examples moves the result, not how another sample of messages would.
- Each request is one message and one question, in the layout the server uses today.
