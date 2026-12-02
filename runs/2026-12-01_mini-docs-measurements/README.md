# Decisio-mini-4b-v1: text speed, pictures, the longest text and the Mac build (2026-12-01)

The figures in `docs/running.md` for the calibrated Mac build and the vLLM server's speed and memory.
The protocol is in the scripts:

- `scripts/mini_measure.py`: 500 texts (100 on the Mac) cut from decisio's own documentation at fixed lengths, each with the three questions of the model card, one request at a time; then 1, 4 and 16 generated 512 by 512 pictures per request, 10 requests each, with the picture new to the server every time.
- `scripts/long_text.py`: grows a text until its prompt is near a target, then one over the limit.
- `scripts/answers.py` and `scripts/compare.py`: the same 100 texts through two servers, and the share of answers with the same top option.
- `scripts/gpu_session.sh`: the GPU session, from `pip install` to the pictures.

## GPU (`gpu/`)

One RTX PRO 6000 Blackwell (600 W), vLLM 0.31.0, decisio 0.59.0 from PyPI, `tachara-ai/Decisio-mini-4b-v1-calibrated`: text (`text.json`), pictures with `--images on` (`images.json`), the restart's `/health` and the timings.

## Mac (`mac/`)

One Apple M5 Pro (64 GB), other jobs running (5-minute load about 10), `tachara-ai/Decisio-mini-4b-v1-mlx8-calibrated`.
`out_mac_text.json` (100 texts), `out_mac_images.json` (1, 4 and 16 pictures), `out_mac2_one.json` (one picture, memory), `out_mac3_long.json` (the longest state), `first_start_timing.txt`, and the Ollama listing's comparison (`out_ollama_compare.json`, `ollama_ps.txt`, `ollama_serve_ps.txt`).
The first start was timed in a fresh Python 3.12 environment with an empty Hugging Face cache.

## The calibrated build against the commit build

28 answers (6 texts, 5 pictures; 3 and 2 questions each) read by the commit build and the calibrated build one after the other under `--backend mlx --images on`: the same top answer on all 28; the calibrated choice and score probabilities equal the commit build's raised to the ratio of the temperatures (1.623/1.337 and 2.216/1.861) and renormalised, with no difference above 1e-4, and the yes/no answers are the same except where the commit rule moved a probability to 0.20 or 0.80.

## Accuracy by question type (`accuracy/`)

`scripts/per_type.py` reads the per-item option log-probabilities of the tuned weights and of `Qwen/Qwen3.5-4B` on the 800 held-out questions (types from the set's key file), applies the flavor's temperatures and computes accuracy and ECE (15 bins) by type; `accuracy/per_type.json` holds the output, the set's hashes and the reads' date.
