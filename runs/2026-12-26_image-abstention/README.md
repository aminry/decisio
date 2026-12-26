# Abstention thresholds on image requests, measured on a Mac (2026-12-26)

What an abstention task (`POST /v1/abstention/tasks`) does for requests with images on a base that reads them itself, on four public image questions.
The figures are decisio's own fitting and deciding code (`decisio.serve.abstention.fit` and `decide`) applied to stored reads of a real server, each read exactly as registration scores an example; a server check registers and serves one draw per cell.

## Method

- Server: the tuned Gemma 4 12B (six-bit MLX conversion, calibrated) with its vision add-on, `--backend mlx --images on`, prefix cache off.
- Questions, each on about 320 development and 320 held-out rows of a public set (near-duplicate pictures kept on one side):
  - Oxford-IIIT Pet: "Is the animal shown a cat?" (yes/no);
  - Fashion-MNIST: "Is the item shown footwear (a sandal, a sneaker or an ankle boot)?" (yes/no), and "What kind of clothing or accessory is shown?" (10 options);
  - EuroSAT RGB: "Which land use or land cover best describes this satellite image?" (10 options).
- Unanswerable rows: 107 pictures per split from another set, on which the question cannot be answered (EuroSAT pictures for the pet and Fashion-MNIST questions, Oxford-IIIT Pet pictures for the land-use question), labelled `null`.
- Abstain option: on the 10-option questions a declared key `cannot tell` added to the options (`match: option_set`); on the yes/no questions an appended `can't tell` (`match: imajev_extension`, requests in imajev's form).
- Each request: the picture alone in the state, one question.
- Registrations: 100 and 200 labelled development rows (three quarters answerable, one quarter unanswerable), 20 seeded draws each.
- Measured on every held-out row (about 321 answerable and 107 unanswerable per question), against the plain behaviour (the question served without a threshold): rows right (an abstention is right on an unanswerable row, an answer when it is the gold one), false abstentions (abstaining on an answerable row), answered shares, and accuracy on the answered rows.
- The checks were registered before any score was read:
  - in every draw where a threshold is applied, it gets no significantly fewer held-out rows right than plain and makes no significantly more false abstentions (exact one-sided McNemar, Bonferroni over the applied draws of a cell);
  - the mean differences over the 20 draws, with a 95% interval (t, 19 degrees of freedom): the right count's not wholly below 0, the false abstentions' not wholly above 0.

## Result

The acceptance rule for image tasks: the text rule (leave-one-out, at least one more example right than plain and no more false abstentions), and a one-sided exact sign test at 0.01 on the leave-one-out wins and losses against plain.
Means over 20 draws; "plain" is the question served without a threshold.

| Task | Labels | Threshold applied | Right, change [95%] | False abstentions, change | Answered, answerable / unanswerable rows | Abstained on unanswerable rows (plain) | Accuracy on answered answerable rows |
|---|---:|---:|---|---|---|---|---|
| Cat or not (appended option) | 200 | 20 of 20 | +107 [+107, +107] | 0 | 100% / 0% | 100% (0%) | 100% |
| Cat or not | 100 | 20 of 20 | +107 [+107, +107] | 0 | 100% / 0% | 100% (0%) | 100% |
| Footwear (appended option) | 200 | 0 of 20 | 0 | 0 | 100% / 100% | 0% (0%) | 96.2% |
| Footwear | 100 | 0 of 20 | 0 | 0 | 100% / 100% | 0% (0%) | 96.2% |
| Garment type (declared option) | 200 | 0 of 20 | 0 | 0 | 95.6% / 9.3% | 90.7% (90.7%) | 73.3% |
| Garment type | 100 | 0 of 20 | 0 | 0 | 95.6% / 9.3% | 90.7% (90.7%) | 73.3% |
| Land use (declared option) | 200 | 0 of 20 | 0 | 0 | 100% / 10.3% | 89.7% (89.7%) | 38.8% |
| Land use | 100 | 0 of 20 | 0 | 0 | 100% / 10.3% | 89.7% (89.7%) | 38.8% |

- Both checks hold in every cell: no applied draw got significantly fewer rows right or made significantly more false abstentions, and no interval of the mean change is on the wrong side of 0.
- Where no threshold applied, the task served exactly the plain answers.
- On the footwear question the model answers "no" on satellite pictures with confidence, so the examples never showed a threshold that helped.
  On the two 10-option questions the declared `cannot tell` option is already on top for about 90% of the unanswerable pictures, which leaves little for a threshold to add.

**Why image tasks need the sign test.**
With the text rule alone, the same draws applied a threshold in 47 of 160 cases.
On garment type, all 3 applied draws (1 at 200 labels, 2 at 100) were accepted on a leave-one-out margin of one example, and on the held-out rows each abstained on 7 to 14 more answerable pictures than plain (one-sided exact McNemar P 0.0001 to 0.008), with the right count unchanged within noise.
The sign test was chosen on development rows alone, by fitting each draw and scoring the development rows outside it; among four candidates taken in a fixed order (sign tests at 0.05 and 0.01, a minimum gain scaled to the number of examples, and no added false abstention), it was the first that passed both checks in every cell there.
Text abstention tasks keep the text rule.
`summary.json` has every figure, the applied draws one by one, and the text-rule comparison.

## Server check

A server running this change registered draw 0 of each cell (100 and 200 labels) and served every held-out row with the task (8 registrations, about 3,400 answers):
- every registration made the same decision (applied or not) and the same threshold as the offline fit;
- every served decision equals `decide` on the registration's read of the row;
- every served probability equals the registration's read exactly (largest difference 0), with and without a threshold applied.

## Limits

- One base (the tuned 12B on a Mac) and four questions on three public sets, each picture alone in the state; unanswerable rows are pictures of another set, which is one kind of unanswerable request among many.
- The vLLM path was covered by CPU tests of the same registration and serving code, not measured on a GPU.
- The held-out rows are the same in every draw, so the intervals say how much the draw of labelled examples moves the result, not how another sample of pictures would.
