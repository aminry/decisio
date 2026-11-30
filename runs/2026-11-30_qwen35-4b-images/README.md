# Images on Qwen3.5-4B and Decisio-mini-4b-v1 (2026-11-30)

`--images on` for qwen3.5-4b: the engine that reads text reads the pictures, on the vLLM server (the multimodal class in its head-capable form, `decisio.serve.qwen_images`) and on a Mac (`decisio.serve.mlx_qwen_images`).
This record holds the measurements behind `docs/running.md` ("Images on Qwen3.5-4B" and "Qwen3.5-4B on a Mac").

## Images (`images.json`)

257 questions about synthetic scenes and real photos, one picture each, one request at a time, scored by top answer against the key; log loss and ECE over 15 bins; paired bootstrap 90% intervals (10,000 draws).

| Build | Accuracy | Log loss | ECE | Same top answer as the vLLM build of the same model |
| --- | ---: | ---: | ---: | ---: |
| Qwen/Qwen3.5-4B, vLLM bf16 | 88.33% | 0.307 | 0.029 | |
| Decisio-mini-4b-v1, vLLM bf16 | 90.27% | 0.303 | 0.040 | |
| Decisio-mini-4b-v1-mlx8, bf16 tower (Mac) | 90.27% | 0.306 | 0.031 | 99.2% (mean abs. difference 0.014) |
| Decisio-mini-4b-v1, Ollama `q8_0` with its projector | 89.49% | 0.315 | 0.029 | 99.2% (0.021) |
| Qwen3.5-4B, Ollama `q8_0` with the same projector | 88.72% | 0.321 | 0.039 | 97.3% against the base on vLLM (0.035) |

- The tuned model against the base on vLLM: +1.95 points [0.00, +3.89]. It was tuned on text; its vision tower is the base's, byte for byte.
- No image temperature scale: the best scale on the tuned model's reads (0.88) raised the log loss of the half it was not fitted on, both ways (`scale_fit.two_fold`); the base's best is 1.00.
- The Mac's tower quantised to 8 and 4 bits (measured, not shipped): 89.88% and 90.27%, the same top answer as vLLM on 98.8% and 100%, mean abs. difference 0.016 and 0.015 against the bf16 tower's 0.014; 0.31 and 0.47 GB smaller, no faster.

## Text (`text.json`)

300 held-out text questions of a private decision suite.

- vLLM, `tachara-ai/Decisio-mini-4b-v1` with and without `--images on`: identical probabilities on all 300.
- Mac, the 8-bit conversion with and without `--images on`: the same top answer on 99.3%, mean abs. difference 0.003 (the image engine reads text with mlx-vlm's language model, the text engine with mlx-lm's); against vLLM, 98.7% either way.

## vLLM (`gpu.json`)

One RTX PRO 6000 (96 GB), vLLM 0.31.0, torch 2.13.0, transformers 5.17.0, compile caches cleared per server.
- The head's same-forward gate (`tests/gpu/same_forward.py`), 60 questions: under the image class max abs. difference 2.5e-8, under the text class 2.6e-8, the same option on 60 of 60 both.
- Weights 8.61 GiB with the tower (7.94 without), KV cache 72.8 GiB at the 0.90 share (73.8).
- Time per image question, median: 87 ms for a new picture, 31 ms for the same request again (answers identical).

## Mac (`mac.json`)

One Apple M5 Pro, 64 GB: large pictures' time and MLX peak memory, and the prefix-cache entry of an image state (about 65 MB).
