<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright contributors to the decisio project -->

# Design: an MLX engine for the text route on a Mac

`--backend mlx` serves decisio's text route on Apple silicon from an MLX conversion of the served checkpoint.
Every route and feature of the text route works unchanged:
- the letters readout;
- the state prefix shared across a request's questions;
- the global temperature;
- task registration with calibration and the intent head;
- abstention;
- the rendering rules and the tie-break.

The image route, packed mode and LoRA adapters are refused with this backend.

    uv sync --extra mlx
    uv run python -m decisio.serve.vllm_engine --backend mlx --model mlx-community/Qwen3.6-35B-A3B-6bit

The Mac default is the 6-bit conversion; the 4-bit one is documented for Macs with more than 32 GB, or 32 GB with the GPU memory limit raised; the 8-bit one is not shipped (Gates below).

**Two prompt eras.** The Qwen figures in the sections on padding, the prefix cache and the gates were measured under the earlier served prompt (the compact layout, yes/no as words, T 1.307; `runs/2026-10-02_mlx-backend`).
The served prompt changed in #54 (the spaced layout, yes/no as named letters, T 1.506 with choice T 1.370), and the 6-bit gates were run again under it (`runs/2026-10-03_mlx-regate`).
Those are the current figures, in [Under the current served default](#under-the-current-served-default), and the ones `docs/running.md` quotes.

## What is replaced, and what is not

`MLXLettersEngine` (`decisio.serve.mlx_engine`) subclasses `vllm_engine.LettersEngine`, as the CPU stand-in does, and replaces only model loading and the forward pass.
The request path before that is the served code: state tokenization, the split into state and question, the padding, the label tokens, derived questions, both routes, the temperature, tasks and abstention.

The prompts are the vLLM path's without the padding (below):
- **Tokenizer:** the official one (`--tokenizer`, default `Qwen/Qwen3.6-35B-A3B-FP8`). The mlx-community conversions ship a different `tokenizer.json` and `tokenizer_config.json`; the chat template and the vocabulary are the same. `GET /health` reports the tokenizer file's sha256 and whether it is the official one.
- **Padding:** none (`--pad-policy none`, the MLX default, `resolve_pad_policy`). MLX's cache does not need the served front padding to vLLM's 1,056-token block, which was about 70% of a single question's time (926 of 1,056 prefix tokens at the median).
  - The prompts are the vLLM path's without the padding, and a question asked alone and inside a request is one prompt.
  - `--pad-policy always` restores the served prompts byte for byte.

## The forward pass

For each request, the state prefix (the tokens every question shares, padding included) is prefilled once into a fresh prompt cache, in chunks of 2,048 tokens, and evaluated.
Each question then continues from a copy of that cache, one question at a time.

Copying the cache depends on the layer type:
- **Gated DeltaNet layers:** their cache entries (the convolution and recurrent states) are replaced by each forward, never written into, so a copy shares them.
- **Attention layers:** they write their keys and values into a buffer in place, so a copy slices the buffer to the prefix, and its first write allocates a new one.

Every question goes through the prefix, single-question requests included:
- **Isolation:** a question's answer does not depend on what else is in its request. Each question alone, the same question beside 16 others, and a repeat all agree bit for bit (`tests/mlx/serving_gates.py`, G2).
- **No batch effect:** the vLLM engine scores a request's questions in one batch and cannot make that promise (EVAL_CARD.md, the batch-forward finding).

The letters are read at the last position: the softmax over the label logits (bf16 out of the output layer, then float64).
The final-norm hidden state at the same position comes out of the same forward, so the intent head (`MLXHiddenReadout`) fits and serves on exactly the served readout, with no extra request and no second weight copy.

With the vLLM engine's newer flags:
- **`--multi-question`:** has no effect here, because the MLX engine always scores questions one at a time from the shared prefix, which is what `sequential` does on vLLM.
- **`--pad-policy`:** the row builder is shared with vLLM; the MLX default is `none` (below), vLLM's `always`.

## The MLX default: no padding (`--pad-policy none`)

Gated at 6 bits against the FP8 records with the backend's full gate set, under the earlier served prompt (`runs/2026-10-02_mlx-backend`: `6bit`, `6bit_shared`, `6bit_none`; pre-registered).

| | Padded (`always`) | `shared` | `none` (the default) |
| --- | --- | --- | --- |
| Prompts vs the vLLM path | identical | the padding of single-question requests removed | the padding of every request removed |
| A question alone vs inside a request | bit for bit | differs (max 0.021, no flip) | bit for bit |
| Suite accuracy vs FP8 0.762 (points) | +0.4 [-0.5, +1.2] | -0.1 [-1.4, +1.1] | -0.1 [-1.4, +1.1] |
| Top-answer flips vs FP8 | 56 of 1,400 | 98 | 98 |
| Pooled ECE vs FP8 0.020 (gate: within 0.01) | 0.025 | 0.030 (+0.0097) | 0.030 (+0.0097) |
| Brier vs FP8 0.329 | -0.004 [-0.009, +0.001] | +0.011 [+0.005, +0.018] | +0.011 [+0.005, +0.018] |
| Intent heads BANKING77 / CLINC150 (points) | -1.3 / +2.0 | 0.0 / +3.3 | 0.0 / +3.3 |
| A head question inside a two-question request | - | no answer changed | bit for bit (250 of 250) |
| Conformance C2-C4; head arithmetic | pass; exact | pass; exact | pass; exact |
| One question, server time p50 / p95 | 482 / 490 ms | 231 / 306 ms | 232 / 307 ms |

**How the policies compare:**
- **Single-question requests:** `shared` and `none` send the same prompt, so their suite and head results are identical.
- **Isolation:** `none` keeps a question's answer the same whether it is asked alone or with others, which `shared` gives up.
- **Against padded:** both cost more flips and a Brier score worse by 0.011, and halve a single question's time.
- **Multi-question requests:** without padding, the state prefill is about 130 tokens instead of 1,056. Re-measured on `main` with the cache off (`6bit_none/latency_quiet`; the passes agreed within 5%), a request costs, server p50:

  | Questions | Padded | `none` |
  | --- | --- | --- |
  | 10 | 1,148 ms | 892 ms |
  | 100 | 9,747 ms | 9,484 ms |
  | 100, 8,000-token state | 14,489 ms | 14,288 ms |

  That is 200-260 ms less per request, the padding's prefill.

## The cross-request prefix cache

The evaluated cache of each state prefix is kept across requests (`PrefixCache`): least recently used first out, `--prefix-cache-mb` in MiB, the base's default (2,048 for the Qwen base and Gemma 4 31B, 7,400 for Gemma 4 12B), 0 is off.

**Exact by construction:**
- an entry is returned only for exactly the token ids it was computed for (compared in full, not by hash alone);
- it is never written into, since every question continues from a copy;
- the forward is deterministic.

**Measured** on 6 bits with the defaults, under the earlier served prompt (no padding; `runs/2026-10-02_mlx-backend`, `6bit_prefix_cache`):
- the 1,400 suite answers with the cache on are bit-identical to those without it;
- on 30 repeated states every hit's answers equal its miss's.

| Questions per request | First request (miss), server p50 | Repeated state (hit), server p50 |
| --- | --- | --- |
| 1 | 264 ms | 85 ms |
| 10 | 939 ms | 734 ms |
| 100 | 10.70 s | 10.56 s |

**What the cache saves:**
- An entry holds the state's recurrent and attention caches, about 67 MB at 6 bits (2,048 MB kept 30 states).
- Without padding, a request with any number of questions on the same state hits the same entry.
- A hit saves the state's prefill and nothing else, so it matters for a few questions on a repeated state, and little at 100 questions, where the questions' own forwards dominate.

## The prefix path against the whole prompt

Scoring a question from the prefix cache is not bit-identical to running its whole prompt in one pass.
The bf16 arithmetic is chunked differently, which is the same effect vLLM's cached-against-cold gate (G1) bounds.
The MLX engine always serves the prefix path, so it never serves the other one; the difference is recorded, not gated (numbers below).

## Gates

Measured on an Apple M5 Pro (64 GB) under the earlier served prompt, against that default's FP8 records (`runs/2026-09-30_plugin-verification`), pre-registered before any measurement.
The record is `runs/2026-10-02_mlx-backend` (`manifest.json`, `summary.md`).
FP8 reference: `runs/2026-09-30_plugin-verification`.
Intervals are paired 95% bootstrap intervals over items.

| Gate | 8-bit | 6-bit | 4-bit |
| --- | --- | --- | --- |
| Prompts identical to the served path (1,400 suite items) | 1,400 | 1,400 | 1,400 |
| Isolation (G2): alone, beside 16 others, repeated | bit for bit | bit for bit | bit for bit |
| Prefix path vs whole prompt (G1, reported) | max 4.8e-3 | max 1.1e-2 | max 4.1e-2 |
| Conformance C2-C4 | pass | pass | pass |
| Suite accuracy vs FP8 0.762 (points) | +0.3 [-0.6, +1.2] | +0.4 [-0.5, +1.2] | -1.0 [-2.3, +0.3] |
| Top-answer flips vs FP8 | 56 of 1,400 | 56 | 128 |
| Pooled ECE vs FP8 0.020 (gate: within 0.01) | 0.030 (fails, by 0.00006) | 0.025 | 0.021 |
| Intent head BANKING77, 3 draws (FP8 0.847) | 0.842, -0.4 [-2.7, +1.6] | 0.833, -1.3 [-4.0, +1.3] | 0.831, -1.6 [-4.2, +0.7] |
| Intent head CLINC150, 3 draws (FP8 0.893) | 0.920, +2.7 [-1.0, +6.7] | 0.913, +2.0 [-1.3, +5.7] | 0.927, +3.3 [0.0, +7.3] |
| Head arithmetic (stored fits; served answers) | exact | exact | exact |
| Peak memory at 32k tokens | 39.4 GB | 30.7 GB | 22.0 GB |
| One question, server time p50 (padded; 232 ms at 6 bits with the default `none`) | 485 ms | 482 ms | 430 ms |
| 100 questions sharing a state, per question p50 | 98 ms | 97 ms | 74 ms |

- **Shipped:**
  - 6-bit, the Mac default: it passes every gate.
  - 4-bit, documented then as the option for 32 GB machines: twice the flips and a Brier score worse by 0.009 [+0.001, +0.017]. Under the current default it is documented for Macs above 32 GB (below).
- **Not shipped:** 8-bit, which misses the pre-registered ECE rule (reported as measured) and is no faster or more accurate than 6-bit.
- **Calibration:** the FP8 ECE is in-sample for the served temperature (fitted on the FP8 readouts of this suite), and nothing was refitted for MLX.
- **Speed:** the per-question time does not track the weight size, so it is not bandwidth. Batching a request's questions over the shared prefix and reading only the label rows of the output layer are the next steps (not done here).
- **Registration** of an intent task (770 to 1,500 examples) takes 18 to 50 minutes on the M5 Pro.

## Under the current served default

The 6-bit gates run again on the same Mac under #54's served prompt, against the FP8 record of that default (`runs/2026-10-03_mlx-regate`, pre-registered; its `summary.md` has the intervals and the files).

| Gate | MLX 6-bit | FP8 | Verdict |
| --- | --- | --- | --- |
| Suite accuracy (1,400) | 0.7721 | 0.7700 | pass: +0.2 [-1.0, +1.4] points |
| Top-answer flips | 102 of 1,400 | | counted |
| Pooled ECE (gate: within 0.01) | 0.0451 | 0.0327 | fails: +0.0125 |
| Intent heads, six draws, BANKING77 / CLINC150 | 0.841 / 0.912 | 0.840 / 0.912 | pass / pass |
| Conformance C2 to C4 | pass | | pass |

- **The ECE fail changes no setting.** The FP8 figure is in-sample for the served temperatures. An MLX-specific refit, judged on JevBench's 231 held-out items, made log loss worse, and at the served temperatures MLX is as well calibrated as FP8 there.
- **Server time, median,** with no other job running (`runs/2026-10-07_mlx-quiet-latency`): 258 ms for one question on a new state, 108 ms on a state seen before, and 123 ms per question when 100 share a state. macOS's indexing services ran during the passes, so the driver's idle rule did not hold; the passes agree within 3%.

The 4-bit conversion was gated the same way (`runs/2026-10-06_mlx-qwen-4bit-regate`):

| Gate | MLX 4-bit | FP8 | Verdict |
| --- | --- | --- | --- |
| Suite accuracy (1,400) | 0.7643 | 0.7700 | pass: -0.6 [-1.9, +0.8] points |
| Top-answer flips | 135 of 1,400 | | counted |
| Pooled ECE (gate: within 0.01) | 0.0297 | 0.0327 | pass |
| Intent heads, six draws, BANKING77 / CLINC150 | 0.834 / 0.928 | 0.840 / 0.912 | pass / pass |
| Conformance C2 to C4 | pass | | pass |

- **Memory:** GB are 1e9 bytes (the driver divides MLX's bytes by 1e9). The weights take 19.5 GB, and a request peaks at 21.6, 22.0 and 22.7 GB at about 8k, 16k and 32k tokens of state. Two thirds of a 32 GB Mac's memory (32 GiB, 34.4 GB) is 22.9 GB, a conservative stand-in for its default GPU limit, which was not measured on a 32 GB Mac; every peak is under it, by 1.3, 0.9 and 0.2 GB. At 32k that is 0.9% of the line, almost nothing for the system and other apps, so the conversion is documented for Macs with more than 32 GB, or 32 GB with the GPU memory limit raised; a 32 GB Mac runs the Gemma base (15.1 GB at 32k, 7.8 GB under the line).

## The Gemma base

The engine serves the Gemma base from an MLX conversion of `google/gemma-4-12B-it` with three additions; nothing in the Qwen path changes (50 suite answers bit-identical, `runs/2026-10-05_mlx-gemma/`).

- **Sliding-window layers.** Forty of Gemma 4's 48 layers keep a ring buffer of the last 1,024 tokens (mlx-lm's `RotatingKVCache`). `copy_cache` copies it whole with its write position into new array objects. A question's one-token steps write into the copy in place and longer ones concatenate; either way the prefix stays as it was.
- **The final-logit softcap.** Gemma 4 caps its logits at 30 (`tanh(z / 30) * 30`). The label logits pass through the same cap, in the logits' dtype, as mlx-lm applies it, and the intent head's base readout is that capped readout.
  - The readout takes the output layer at the last position alone. On quantised weights that matrix-vector product rounds differently from the model's own matrix-matrix product, by at most two bf16 steps at the label tokens; the tests bound it there.
- **The base's tokenizer.** The prompts are built with `google/gemma-4-12B-it` at the base's pinned revision. The conversions' tokenizer is the same file, but their chat template predates Google's 2026-07-15 fix.

The base and its settings (the system turn, the template's answer slot, summed label forms, the temperature, the yes/no rendering) come from `decisio.families`, as on vLLM.
The 6-bit conversion is the default; the 4-bit one fails the suite-accuracy gate, and the 8-bit one adds nothing over 6-bit on the suite.

## The Gemma 31B base

The engine serves `--base gemma-4-31b` from `mlx-community/gemma-4-31b-it-6bit` (`7d13b58`) with no change to the Gemma 12B's additions (the sliding-window cache, the softcap, the base's tokenizer); mlx-lm 0.32.0 already implements this model's attention.
- **Layers:** 50 of the 60 layers are sliding-window (1,024-token ring buffers) and 10 are full attention with keys equal to values and 4 KV heads of 512; the hidden size is 5,376. The mlx_model tests check the layer counts and the head's hidden size (`tests/mlx/test_gemma_conversions.py`).
- **Tokenizer:** the 31B's `tokenizer.json` is the 12B's file (the same sha256), built at the base's pin `google/gemma-4-31B-it@842da37`, not the conversion's.
- **Multi-question mode:** the base's vLLM default is `warm`; the MLX engine continues every question from a copy of the shared prefix, so `--multi-question` resolves to `sequential` on MLX and an explicit `warm` or `batch` is refused there.
- **Prefix cache:** it keeps the default budget (`mlx_prefix_cache_mb` 2,048 MiB). Its entries are large (935 MiB at 1,000 tokens, 1,869 at 3,000, 2,954 at 8,000, 4,386 at 32,000), so the default keeps two 1,000-token states or one 3,000-token state and never stores a state of 8,000 tokens or more; a budget for the 31B is not set (`runs/2026-10-07_mlx-gemma-31b/`).

Gated on the Mac against the base's vLLM FP8 record (`runs/2026-10-04_gemma-4-31b`), pre-registered with four dated amendments; the record is `runs/2026-10-07_mlx-gemma-31b` (Apple M5 Pro, 64 GB):

| Gate | MLX 6-bit | MLX 4-bit | FP8 | Verdict (6-bit; 4-bit) |
| --- | --- | --- | --- | --- |
| Suite accuracy (1,400) | 0.8064 | 0.7957 | 0.7993 | pass: +0.7 [0.0, +1.5] points; level: -0.4 [-1.4, +0.7] |
| Top-answer flips | 42 of 1,400 (largest probability difference 0.572) | 80 of 1,400 (largest 0.777) | | counted |
| Pooled ECE (gate: within 0.01) | 0.0535 | 0.0550 | 0.0540 | pass; pass |
| JevBench 231, ECE at the served temperatures (reported) | 0.0442 | 0.0379 | 0.0349 | +0.0093; +0.0030 |
| Conformance C2 to C4 | pass; 0 of 1,400 prompts differ; largest and mean probability difference 0.0 | pass | | pass; pass |
| Intent heads, three draws, BANKING77 / CLINC150 | 0.849 / 0.970 | 0.833 / 0.967 | 0.844 / 0.970 | pass / pass (+0.4 [-2.2, +3.3], 0.0 [0.0, 0.0] points); level / level (-1.1 [-3.6, +1.1], -0.3 [-2.3, +1.7]) |
| MMLU-Pro (12,032), the Decision Index | not measured | 0.6785 | 0.6939 | 4-bit below: -1.5 [-2.0, -1.1] points |
| Answers on a second fresh start (200 items) | | 200 of 200 equal | | repeats exactly |

The 6-bit column is `runs/2026-10-07_mlx-gemma-31b`, the 4-bit one `runs/2026-10-16_mlx-gemma-31b-4bit` (`mlx_lm.convert -q --q-bits 4 --q-group-size 32`, 19.2 GB of weights; the suite, ECE and JevBench rows were read on an earlier build of the same recipe whose answers this build's equal on 200 of 200 items).
The 4-bit conversion's MMLU-Pro loss is in the quantitative subjects (engineering -3.6, math -3.5, chemistry -3.4, physics -2.9 points) and history (-2.6); psychology, biology and economics are level or slightly up.

**Memory, per length.** A length fits if its cells completed, every peak was at most 90% of the Mac's GPU memory limit (55.7 GB here), and macOS memory pressure (`kern.memorystatus_vm_pressure_level`) stayed normal in every sample from before the model loaded through the length's last cell. Swap growth is recorded, not gated, because it measures the other applications on the Mac. The build is documented for states up to the longest fitting length. GB are 1e9 bytes.

| State tokens | Peak | GPU limit free | Reading a (quiet): samples not normal in the cells; swap growth, 1 and 10 questions | Reading b (working-day): samples not normal; swap growth | Verdict |
| ---: | ---: | ---: | --- | --- | --- |
| 8,056 | 29.6 GB | 46.8% | 0 of 13; 0, -8 MB | 0 of 12; 0, 0 MB | fits |
| 16,383 | 31.1 GB | 44.2% | 0 of 25; -8, -48 MB | 0 of 25; 0, 0 MB | fits |
| 32,687 | 33.7 GB | 39.4% | 1 of 54 (warning level); +78, -8 MB | 9 of 61 (warning level, none critical); +3,688, +1,905 MB | runs, with memory pressure |

The weights take 24.9 GB. Reading a is the quiet reading, taken at night with nothing else large running (the eight largest resident processes at its start and end are in the record); it governs the verdict. Reading b, the pre-registered working-day reading, was taken after the head draws with the Mac's usual desktop applications open (the largest resident process was 0.5 GB); it is recorded and not gated. Both readings are of a cache that was empty: at the default budget no entry of 8,000 tokens or more is stored.

**The 4-bit conversion's memory** was read under a 27 GiB MLX memory limit on the same 64 GB Mac (a length fits if it completes, peaks at most 90% of the limit and pressure stays normal; pressure was normal in all 93 samples and swap stayed flat). It is documented for states up to 16,383 tokens, as the 6-bit one is.

| State tokens | Questions | Peak | Share of the 27 GiB limit | Time | Verdict |
| ---: | ---: | ---: | ---: | ---: | --- |
| 8,056 | 1, 10 | 23.86 GB | 82.3% | 25.6 s, 29.3 s | fits |
| 16,383 | 1, 10 | 25.33 GB, 25.34 GB | 87.4% | 58.5 s, 61.7 s | fits |
| 32,687 | 1, 10 | 27.97 GB | 96.5% | 137.7 s, 133.7 s | completes, over 90% |

The weights take 19.2 GB, and the peaks are 5.7 GB lower than the 6-bit conversion's at the same lengths.
decisio's memory planner starts it on a 48 GB Mac (a 32 GiB limit and a 1,789 MiB prefix cache) and refuses 32 and 36 GB; the 48 GB minimum is derived from the measured 32k peak, the cache limit and 2 GiB of headroom, and was not measured on a 48 GB Mac.

## Images

`--backend mlx --images on` serves the Gemma bases' pictures with the engine that reads their text (`decisio.serve.mlx_images`); Qwen3.5-4B's are below ([Qwen3.5-4B](#qwen35-4b)).
The request path is the vLLM server's (`decisio.serve.gemma_images`): placement, scope, the usage arithmetic and the budget are the same code; the engine replaces the vision embedder and the forward pass.

- **Loading.** The model is loaded with mlx-vlm (the `mlx-images` extra, pinned): `gemma4_unified` for the 12B (its encoder-free embedder) and `gemma4` for the 31B (its vision tower, kept in bf16). The conversion must carry the vision tensors, or the base's vision add-on supplies them (`decisio.serve.mlx_vision`).
- **The vision add-on.** An MLX conversion made for text drops the vision tensors. Each base has one small versioned repository (`Family.vision_addon_repo`) with a single `vision.safetensors` copied bit for bit from the base's own bf16 checkpoint, shared by the base and its tuned models (tuning leaves those tensors as they are; the tuned 12B's merge has the same 10 tensors byte for byte). The server takes the file from `--vision-weights` or the Hugging Face cache, and checks its sha256 against the one the family carries on every start: the content is the integrity anchor, so the repository's revision is not pinned, and nothing is added to a model repository's `decision_config.json` (hub verification refuses a published config that differs from the profile). Offline with no cache, it refuses to start and names `--vision-weights`.
- **The merge.** The names need no renaming: the add-on keeps Google's names (`model.vision_embedder.*`, `model.embed_vision.*`; `model.vision_tower.*` and `model.embed_vision.*` for the 31B), mlx-vlm's `sanitize` strips the leading `model.`, and the 10 tensors of the 12B and the 356 of the 31B match the architectures' parameter names and shapes exactly (checked against both). mlx-vlm's loader reads the files an index names and ignores any other, so the server builds a small directory under the Hugging Face home: links to the conversion's files and to the add-on, an index that lists the add-on's tensors too, and the conversion's `config.json` with the base's `vision_config` added and audio off. No weight is copied; the quantised language weights stay quantised and mlx-vlm leaves the vision modules bf16, since it quantises only modules that have scales in the weights.
- **The pictures.** transformers' image processor (the one the token counts are tested against) makes the patches; each `<|image|>` placeholder is expanded to the begin token, the image's soft tokens and the end token, and the embedder's output replaces the soft tokens' embeddings. The processor's token count must equal the arithmetic's, or the request fails with a message that says so.
- **The token types.** Gemma 4 reads the tokens of one picture in both directions on its sliding-window layers (`use_bidirectional_attention = "vision"`). mlx-vlm 0.7.12's `Model.__call__` does not pass the token types to the language model, so called as it is, every picture stays causal: a square in a top corner is read as "bottom" and the model loses the vertical axis. And the language model builds the bidirectional overlay only when the keys are the call's own tokens, so a picture that follows a cached prefix (a question's picture after the state) would stay causal even with the types passed. The engine therefore calls the language model's backbone itself, with the embeddings built here, and for that call each cache entry makes the mask it always makes and on the sliding-window layers the engine adds "same picture block" to it within the window (`_vision_masks`: window AND (causal OR same block), the reference's rule, so a picture longer than the window is bidirectional inside the window only; the full-attention layers stay causal). Only the cache entries of one call are changed, for the call, and nothing in mlx-vlm is replaced. A test pins it: the overlay equals mlx-vlm's own for the same token types, and it changes the answer.
- **Chunks.** A prompt is fed in chunks of at most `prefill_step` tokens that never end inside a picture block, so the overlay never needs keys from an earlier call.
- **The prefix cache.** A state and its pictures are one entry, keyed by the expanded token ids and the pictures' content (two pictures of one size have the same ids). The prefix is the shared part of the rows and ends where the first question's own tokens begin, which is after the state's last picture's end token; no entry ends inside a picture. A question's own pictures follow the cached prefix, in that question's suffix alone. `copy_cache` copies mlx-vlm's cache entries (which have mlx-lm's layout) into entries of their own class.
- **Memory.** The memory limit uses the base's `mlx_working_images_gb` (7.5 GB for the 12B: the text working set plus what the vision path adds at the largest budget). The engine clears MLX's buffer cache after every request with pictures, and the cache limit (2 GiB) bounds what it keeps.
- **What is refused.** A conversion that is not the base's architecture, a conversion that lacks the vision weights when there is no add-on to supply them or its hash is not the pinned one, `--vision-weights` for a conversion that has them, an image budget whose block is longer than the 12B's sliding window (as on vLLM), a checkpoint with per-layer inputs, adapters, and Box, which has no Mac route yet (`MLXGemmaImageLettersEngine.box_blocked`, a 400; `/health` reports `images.box` false). `generate` is what Box will use: a greedy decode on the image prompt that returns the top-k log-probabilities at every step.

### Qwen3.5-4B

`decisio.serve.mlx_qwen_images` serves Qwen3.5-4B's pictures (the tuned model's 8-bit conversion, or any conversion of the base) with the engine that reads its text.
The request path is the vLLM route's (`decisio.serve.qwen_images`): placement, scope and the usage arithmetic are the same code.

- **Loading.** mlx-vlm's `qwen3_5` model: the vision tower (24 blocks, kept in bf16) and the language model. A conversion made for text drops the tower; the add-on supplies it, as for the Gemma bases, with one difference in where it lives: its two files (`vision.safetensors`, the 297 tensors of `model.visual.*` copied byte for byte from the bf16 checkpoint, and `vision_config.json`) sit beside the weights in the tuned model's 8-bit repository, `tachara-ai/Decisio-mini-4b-v1-mlx8-calibrated`, at a revision decisio pins. mlx-lm's text loader and its downloads take `model*.safetensors` only, so a text server neither downloads nor loads them. The server finds the add-on at `--vision-weights`, else in the conversion's own folder, else in that repository at the pinned revision, and checks both files' sha256 on every start.
- **The merge.** mlx-vlm's `sanitize` maps `model.visual.*` to `vision_tower.*` and reorders the patch embedding's 3-D convolution for MLX; the conversion's names (`language_model.model.*`) are already MLX's and are left as they are, so no RMSNorm weight is shifted twice.
- **The pictures.** The base's image processor (transformers', at the base's pinned revision, as the tokenizer is) makes the patches and the (t, h, w) grid; each `<|image_pad|>` is repeated for the picture's tokens (one per 2 x 2 patches), and the tower's output replaces their embeddings. The processor's count must equal the arithmetic's.
- **M-RoPE over the prefix cache.** Qwen3.5's attention layers rotate a token by three positions (time, height, width). A text token has its index on all three; a picture's tokens share the picture's start on the first and take their row and column on the others; the text after a picture continues from the largest of them plus one. So after a picture a token's position is no longer the cache's length, which is what mlx-vlm assumes for a continuation. The engine computes the positions of each whole row once (`mrope_positions`, the reference's `get_rope_index` rule for pictures, tested equal to it) and feeds each part of the row with its own slice: the shared prefix (read once, or taken from the prefix cache) with the first part, a question's suffix with the rest. A read continued from the cache, or fed in chunks, therefore equals a cold one-piece read at mlx-vlm's own positions (tested on a random model, and on the 8-bit model the cached reads of the image set were identical to the cold ones). Chunks never end inside a picture.
- **Text requests** go through the text route of the same model, whose positions are the cache's length (the same thing for text). The language model is mlx-vlm's, not mlx-lm's, so a text answer with `--images on` can differ in the last digits from the same server without it (measured in `docs/running.md`).
- **The budget.** `--image-budget` sets the processor's upper pixel bound (`budget * 32 * 32`; the lower bound stays under three quarters of it), on the image processor the engine holds (mlx-vlm's own keeps the two bounds as attributes, transformers' as `size`); the token arithmetic, the engine's expansion and the usage figures all read it.
- **Box.** `generate_rows` is the vLLM engine's greedy text, on the same prompt: the shared prefix is read once or taken from the prefix cache, each row's suffix is fed with the positions of the whole row, and each generated token is a text token at the largest position of the prompt plus one, so a decode from a cached prefix equals a cold one-piece forward of the prompt and the tokens so far (`tests/unit/test_mlx_qwen_images.py`, X8). The reply is read by the same estimator as on vLLM (`decisio.serve.box_images`, the Qwen dialect).
- **What is refused.** As for the Gemma bases; Box is answered.
