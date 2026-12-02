# Qwen3.5-4B: the image budget and Box (2026-12-01)

`--image-budget` (70, 140, 280, 560, 1120; default 1120) and Box questions on Qwen3.5-4B and Decisio-mini-4b-v1, on vLLM and on a Mac.
The tables are in `EVAL_CARD.md` section 10.12; the docs are `docs/api.md` ("Images on Qwen3.5-4B"), `docs/box.md` ("Box on Qwen3.5-4B") and `docs/running.md`.

- `gpu.json`: per arm (tuned model at 70, 140, 280, 560 and 1,120; the base and the calibrated repository at 560) the 257 image questions, the 200 DecisionIndex vision rows (kit 25c6ec7b, edition 0.3), the Box reporting split (S, R) by the Lab 6 scorer, start-up seconds and GPU memory. One RTX PRO 6000 (96 GB), vLLM 0.31.0, one request at a time, the wheel of this branch at 8e9c2a3d plus later commits that changed no engine code (the Qwen dialect, tests and docs).
- `mac.json`: the same reads of the 257 questions on one Apple M5 Pro (64 GB), the 8-bit conversion with the bf16 tower.
- `box_parity_mac_vs_vllm_560.json`: the Mac's 358 Box answers against the card's.
- `box_confidence_{280,560,1120}.json`: the confidence map fitted on the calibration split and its ECE on the reporting split.
- `box_tree_560.json`: the exact digit tree check (tree mass 0.34 at the 64-decode cap).
