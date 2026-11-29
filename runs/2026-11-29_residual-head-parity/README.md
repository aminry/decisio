# Residual head: parity with the offline experiment's arm, on stored reads (2026-11-29)

`decisio.readout.residual_head` is the head an offline experiment measured on Gemma 4 12B (a linear correction on the layer-36 state mean, over what the task serves, ramped by the number of labelled examples).
This record checks that decisio's implementation serves the same probabilities as the experiment's own arm, draw by draw, and that the identity fallback for positional-letter questions changes nothing.
It is a receipt, not a measurement of the head's effect: the effect is the experiment's.

## Method

`scripts/parity_residual_head.py` (run with numpy and scipy, this repository's `src`, and the experiment's code directory; the stored reads are not in this repository).

- Reads: the tapped engine's stored reads of the experiment's cells, per item the plain readout `p`, the hidden-state readout (`hlp`, `h`) and the layer-36 state mean.
  English cells: five (sets of 7, 3, 60, 150 and 78 options).
  Multilingual cells: eight of the 25 topic- and sentiment-classification languages, two native-language sets, and the eight exam-question cells whose options are letters.
- Draws: the experiment's own seeds and half-out split, n = 100 and 200 (and n = 1,000 on four English cells, 5 draws), 20 draws per cell and n.
- Experiment side: its `make_arms`, the arm `base` (the release as shipped) and the arm with the head, fitted on the draw's fit half and served on the test pool.
- decisio side: the same fit examples registered through `TaskStore.register` (`n_request` = n, the 12B's large-calibration types, the stored reads as the engine's), and served with the arithmetic `SystemOne` uses: the intent head where it applies, else the calibration (or the temperature) and then `apply_residual_head`.
- Compared: the largest absolute difference of any probability of any test item (bar 1e-6); whether the head is on in both on every draw; the fitted alpha; and, where decisio's head is off, whether its served probabilities equal its own base's bit for bit.

## Result

Cells whose options are not positional (15 cells, n = 100, 200 and 1,000, 620 draws, 568 with the head on):

| | |
| --- | --- |
| largest probability difference to the experiment's head arm | 4.4e-15 |
| head on in both, or off in both, on every draw | yes |
| largest difference of the fitted alpha | 0 |
| draws with the head off (cross-validation declined it), served bit for bit as the base | 52 of 52 |
| largest probability difference of the base arm to the experiment's base arm | 0 (bit equal) |

Positional-letter cells (the eight exam-question cells, n = 100 and 200, 220 draws):

| | |
| --- | --- |
| the predicate matches every cell | yes |
| draws where decisio fits a head | 0 (the experiment's arm had it on in 121 of the 220) |
| served bit for bit equal to decisio's own base (the identity fallback) | 220 of 220 |
| largest probability difference of that base to the experiment's base arm | 0 (bit equal) |

`predicate.json` lists the positional predicate on every question file of the experiment's cells: the eight exam-question cells match, and the 35 others (the five English sets, the 25 topic- and sentiment-classification languages, and the five native-language sets) do not.
`summary.json` has the table per cell and n.

## Limits

- The shipped intent head never applied on these draws (its cross-validation declined it on every draw, including the 60- and 150-option sets at n = 1,000), so identity where it serves is not exercised by the stored reads here; `tests/unit/test_residual_head.py` (R7) covers it with a synthetic 10-option task.
- The stored reads are the experiment's; the parity says decisio's code is the experiment's arm given the same reads, not that a live server reads the same states.
- n between 51 and 99 is served with the ramp's partial weight, which the experiment did not measure (it measured 100, 200 and 1,000).
