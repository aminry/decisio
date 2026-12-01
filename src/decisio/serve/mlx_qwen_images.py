# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""Images on a Mac for Qwen3.5-4B (`--backend mlx --images on`): the engine that reads text reads the pictures.

The request path is the vLLM server's (`decisio.serve.qwen_images`): an image stands where its reference stands, in the
state or in one question's own text, written as the chat template writes one
(`<|vision_start|><|image_pad|><|vision_end|>`); a state's images sit in the shared prefix, which every question reads
from the prefix cache, and a question's images in that question's suffix alone; the token counts come from the
processor's arithmetic (`ImageRequests.pad_tokens`). This engine replaces the part that needs vLLM: the vision tower and
the forward pass.

The model is loaded with mlx-vlm (the `mlx-images` extra), whose `qwen3_5` model holds the vision tower and the
language model. The pictures are prepared by transformers' own image processor (the base's, at its pinned revision, as
the tokenizer is), and each `<|image_pad|>` is expanded here to the picture's tokens, whose embeddings are the vision
tower's output.

M-RoPE. Qwen3.5's attention layers rotate each token by three positions (time, height, width). A text token has its
own index on all three; the tokens of a picture share the index of the picture's start on the first and take their row
and column on the other two, and the text after a picture continues from the largest of them plus one, not from the
token count. So once a prompt holds a picture, a token's position is not the cache's length, and mlx-vlm's own call
works it out only for a prompt read in one piece. This engine computes the positions of each whole row once
(`mrope_positions`, the reference's rule) and feeds every part of the row with its own slice of them: the shared prefix
(read once, or taken from the prefix cache) with the first part, each question's suffix with the rest. A question that
continues from a cached prefix therefore gets the positions a cold read of the whole row gets
(`tests/unit/test_mlx_qwen_images.py` pins it). A request without pictures is read by the text route, whose positions
are the cache's length, the same thing for text.

The vision weights: an MLX conversion made for text drops the vision tower. The base's vision add-on supplies it
(`decisio.serve.mlx_vision`): `vision.safetensors`, the 297 tensors of the tower copied bit for bit from the bf16
checkpoint, and `vision_config.json`, kept in the 8-bit repository of the tuned model and shared by the base and every
model tuned from it (tuning leaves the tower as it is). The tower stays bf16; the language weights stay as converted.

Memory. MLX's cache limit bounds the buffers it keeps for reuse, and the engine clears them after every request that
carried images; the family's `mlx_working_images_gb` sizes the memory limit.

Box (`decisio.serve.box_images`): `generate_rows` is a greedy decode on the same prompt, the shared prefix read once or
taken from the prefix cache, each generated token at the next text position (the largest position of the prompt plus
one, as `get_rope_index` continues text), with the top log-probabilities at every step.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from decisio.readout.letters import allowed_ids, is_grouped, label_log_softmax
from decisio.serve import mlx_vision
from decisio.serve.engine_health import guarded
from decisio.serve.mlx_engine import MLXLettersEngine, _cache_arrays, copy_cache
from decisio.serve.placed_images import image_id
from decisio.serve.qwen_images import DEFAULT_MAX_IMAGES, QwenImageRequests


def mrope_positions(ids, image_token_id, grids, merge):
    """The M-RoPE positions of a prompt whose pictures are expanded, as a (3, len(ids)) int32 array (time, height,
    width). `grids`: each picture's (t, h, w) patch grid, in the order the pictures appear; `merge`: the merge size
    (2: a token is 2 x 2 patches). A text token is at the next index on all three axes; a picture's tokens are at the
    picture's start plus their (frame, row, column), and the text after it continues from the largest index plus one.
    The rule of transformers' and mlx-vlm's `get_rope_index` for pictures."""
    n = len(ids)
    out = np.zeros((3, n), dtype=np.int32)
    i, cur, k = 0, 0, 0
    while i < n:
        if ids[i] != image_token_id:
            out[:, i] = cur
            cur += 1
            i += 1
            continue
        if k >= len(grids):
            raise ValueError("the prompt has more image blocks than pictures")
        t, h, w = (int(x) for x in grids[k])
        gh, gw = h // merge, w // merge
        count = t * gh * gw
        if ids[i : i + count] != [image_token_id] * count or (i + count < n and ids[i + count] == image_token_id):
            raise ValueError("an image block's length does not match its picture's grid")
        tt, hh, ww = np.meshgrid(np.arange(t), np.arange(gh), np.arange(gw), indexing="ij")
        out[0, i : i + count] = cur + tt.reshape(-1)
        out[1, i : i + count] = cur + hh.reshape(-1)
        out[2, i : i + count] = cur + ww.reshape(-1)
        cur += max(t, gh, gw)
        i += count
        k += 1
    if k != len(grids):
        raise ValueError("the prompt's image blocks and its pictures differ")
    return out


class MLXQwenImageLettersEngine(QwenImageRequests, MLXLettersEngine):
    """The MLX letters engine of Qwen3.5-4B with image input on.

    `model`: a directory or Hub repository of an MLX conversion. It carries the vision weights, or the base's vision
    add-on supplies them (`decisio.serve.mlx_vision`; `vision_weights`: the add-on's file or folder, else the add-on's
    repository at its pinned revision). `random`: a small config (`{"text": {...}, "vision": {...}, "seed": N}`) to
    build a model of the same architecture with random weights instead of loading `model`, for tests (no weights)."""

    score_takes_prefix = True

    def __init__(self, model, max_images=DEFAULT_MAX_IMAGES, image_budget=None, random=None, vision_weights=None, **kw):
        if int(max_images) < 1:
            raise ValueError("--max-images must be at least 1")
        self._random, self._vision_weights, self.vision = random, vision_weights, {"source": "random"}
        self.max_images = int(max_images)
        MLXLettersEngine.__init__(self, model, **kw)
        self._image_setup(self.tokenizer_name, self.tokenizer_revision)
        self._apply_budget(image_budget if image_budget is not None else self.family.image_budget)
        # the match unit is the vLLM cache's block; this cache hits at any token, so the block rule (a prefix that
        # ends inside an image is padded to a block boundary) has nothing to do here
        self.match_unit = 1
        lm = self.model.language_model
        self._embed = lm.model.embed_tokens
        self._vision_dtype = self.model.vision_tower.patch_embed.proj.weight.dtype
        self.warm_images(rounds=1)  # the first picture compiles the vision path: before the first request

    # ---- loading -------------------------------------------------------------------------------

    def _check_model_dir(self, model_dir):
        if self._random is not None:
            return None
        model_dir, self.vision = mlx_vision.prepare(model_dir, self.family, self._vision_weights)
        return model_dir

    def _working_gb(self):
        return getattr(self.family, "mlx_working_images_gb", 0) or None

    def _load_model(self, model_dir):
        if self._random is not None:
            model = random_model(self._random)
        else:
            from mlx_vlm.utils import load_model

            model = load_model(Path(model_dir))  # the model alone: the engine builds its own prompts and pictures
        if not hasattr(model, "make_cache"):  # mlx-vlm's qwen3_5 has it on the language model only
            model.make_cache = model.language_model.make_cache
        return model

    def facts(self):
        from importlib.metadata import version

        return {**super().facts(), "mlx_vlm": version("mlx-vlm"), "images": self.image_facts(), "vision": self.vision}

    # ---- the forward pass with images --------------------------------------------------------------

    def _processed(self, img):
        """(pixel values, the (t, h, w) grid, the picture's token count) by the base's image processor."""
        enc = self.processor.image_processor(images=[img], return_tensors="np")
        grid = [int(x) for x in np.asarray(enc["image_grid_thw"])[0]]
        return np.asarray(enc["pixel_values"]), grid, grid[0] * grid[1] * grid[2] // self.merge**2

    def _planned(self, img):
        """(the picture, its (t, h, w) grid, its token count) by the processor's arithmetic (`pad_tokens`), without
        running the processor: a picture in a cached prefix is never processed again."""
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

        ip = self.processor.image_processor
        unit = ip.patch_size * ip.merge_size
        h, w = smart_resize(
            img.height, img.width, factor=unit, min_pixels=ip.size["shortest_edge"], max_pixels=ip.size["longest_edge"]
        )
        grid = [1, h // ip.patch_size, w // ip.patch_size]
        return img, grid, grid[1] * grid[2] // self.merge**2

    def _features(self, px, grid):
        mx = self._mx
        hidden, _ = self.model.vision_tower(mx.array(px).astype(self._vision_dtype), mx.array([grid]))
        return hidden

    def _chunks(self, ids):
        """[(start, end)] of the prompt's chunks: at most `prefill_step` tokens, never ending inside an image block."""
        out, a, n, tid = [], 0, len(ids), self.image_token_id
        while a < n:
            b = min(a + self.prefill_step, n)
            while b < n and ids[b - 1] == tid and ids[b] == tid:
                b += 1
            out.append((a, b))
            a = b
        return out

    def _feed_images(self, ids, cache, prepared, positions):
        """Feed the expanded `ids` into `cache` at `positions` (3 x len(ids)); the final-norm hidden state at the last
        position. `prepared`: (picture, grid, count) of the image blocks in `ids`, in order (`_planned`); each picture
        is processed here, when it is read."""
        mx = self._mx
        tid, h, used = self.image_token_id, None, 0
        for a, b in self._chunks(ids):
            part = ids[a:b]
            runs, i = [], 0
            while i < len(part):
                if part[i] == tid:
                    j = i
                    while j < len(part) and part[j] == tid:
                        j += 1
                    runs.append((i, j))
                    i = j
                else:
                    i += 1
            emb = self._embed(mx.array([part]))
            pieces, at = [], 0
            for r, (i, j) in enumerate(runs):
                img, planned, _ = prepared[used + r]
                px, grid, n = self._processed(img)
                if n != j - i or grid != planned:
                    raise RuntimeError(
                        f"the processor made {n} tokens (grid {grid}) for an image the prompt has {j - i} for (grid "
                        f"{planned}): the image token counts do not match this checkpoint's processor"
                    )
                feats = self._features(px, grid).astype(emb.dtype)
                pieces += [emb[:, at:i], feats[None]]
                at = j
            used += len(runs)
            pieces.append(emb[:, at:])
            x = mx.concatenate(pieces, axis=1) if runs else emb
            pos = mx.array(positions[:, None, a:b])
            out = self._backbone(mx.array([part]), inputs_embeds=x, cache=cache, position_ids=pos)
            h = out[0, -1]
            mx.eval(h, *_cache_arrays(cache))
        if used != len(prepared):
            raise ValueError("the prompt's image blocks and its pictures differ")
        return h

    def _expand(self, ids, counts):
        """`ids` with each `<|image_pad|>` repeated for its picture's tokens (the vision tokens around it stay)."""
        out, k = [], 0
        for t in ids:
            if t == self.image_token_id:
                out += [t] * counts[k]
                k += 1
            else:
                out.append(t)
        if k != len(counts):
            raise ValueError("a row's placeholders and its images differ")
        return out

    def _plan_rows(self, rows, row_images):
        """Per row: its expanded ids, its pictures (picture, grid, count) and the M-RoPE positions of the whole row."""
        prepared = {}

        def prep(img):
            key = id(img)
            if key not in prepared:
                prepared[key] = self._planned(img)
            return prepared[key]

        expanded, plans = [], []
        for (ids, _), imgs in zip(rows, row_images):
            pp = [prep(i) for i in imgs]
            e = self._expand(ids, [p[2] for p in pp])
            expanded.append(e)
            plans.append((pp, mrope_positions(e, self.image_token_id, [p[1] for p in pp], self.merge)))
        self.refuse_over_window([(e, lab) for e, (_, lab) in zip(expanded, rows)])
        return expanded, plans

    def _prefix_state(self, rows, prefix, row_images, plans, state_n, state_ids=None):
        """(the shared prefix's cache, its expanded ids, whether it came from the prefix cache, the time it took): the
        state's pictures and text, read once or taken from the cache by the expanded ids and the pictures' content."""
        if any(ids[:prefix] != rows[0][0][:prefix] for ids, _ in rows):
            raise ValueError("the rows do not share their first `prefix` tokens")
        t0 = time.perf_counter()
        state_pp = plans[0][0][:state_n] if rows else []
        pre = self._expand(rows[0][0][:prefix], [p[2] for p in state_pp])
        salt = "|".join(state_ids if state_ids is not None else [image_id(i) for i in row_images[0][:state_n]])
        cache = self.prefix_cache
        base = cache.get(pre, 0, salt=salt) if (pre and cache is not None) else None
        hit = base is not None
        if not hit:
            base = self.model.make_cache()
            if pre:
                self._feed_images(pre, base, state_pp, plans[0][1][:, : len(pre)])
                if cache is not None:
                    cache.put(pre, base, 0, salt=salt)
        return base, pre, hit, (time.perf_counter() - t0) * 1000

    def _score_images(self, rows, prefix, row_images, state_n, state_ids=None):
        """[(label log-probabilities float64, hidden state float32)] per row, the prompts' expanded lengths, the
        prefix's time, whether it came from the cache, the expanded prefix's length. `row_images[i]`: row i's pictures,
        the state's first."""
        mx = self._mx
        expanded, plans = self._plan_rows(rows, row_images)
        lens = [len(e) for e in expanded]
        base, pre, hit, prefix_ms = self._prefix_state(rows, prefix, row_images, plans, state_n, state_ids)
        out = []
        for e, (ids, lab), (pp, pos) in zip(expanded, rows, plans):
            if e[: len(pre)] != pre:
                raise ValueError("a row's expanded prefix differs from the shared one")
            h = self._feed_images(e[len(pre) :], copy_cache(base), pp[state_n:], pos[:, len(pre) :])
            z = self._head(h[None])[0][mx.array(allowed_ids(lab))]
            z = np.array(z.astype(mx.float32), dtype=np.float64)
            if is_grouped(lab):
                lp = label_log_softmax(z, lab)
            else:
                lp = z - z.max()
                lp -= np.log(np.exp(lp).sum())
            out.append((lp, np.array(h.astype(mx.float32))))
        return out, lens, prefix_ms, hit, len(pre)

    def _generate_images(self, rows, prefix, row_images, state_n, state_ids, max_tokens, top):
        """Greedy text for each row: [(chosen token, [(token, log-probability), ...]), ...] per row, the tokens as the
        tokenizer names them and `top` candidates at every step (the log-softmax over the whole vocabulary). Each row
        continues from the shared prefix's cache; its generated tokens are text, at the position after the largest of
        the prompt's (M-RoPE), one more at every step. Stops at the end-of-turn token."""
        mx = self._mx
        expanded, plans = self._plan_rows(rows, row_images)
        base, pre, hit, _ = self._prefix_state(rows, prefix, row_images, plans, state_n, state_ids)
        stops = {i for i in (self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|im_end|>")) if i is not None}
        name = self.tok.convert_ids_to_tokens
        gens = []
        for e, (pp, pos) in zip(expanded, plans):
            if e[: len(pre)] != pre:
                raise ValueError("a row's expanded prefix differs from the shared one")
            cache = copy_cache(base)
            h = self._feed_images(e[len(pre) :], cache, pp[state_n:], pos[:, len(pre) :])
            at = int(pos[:, -1].max()) + 1
            steps = []
            for k in range(max_tokens):
                z = self._head(h[None])[0].astype(mx.float32)
                lp = np.array(z - mx.logsumexp(z), dtype=np.float64)
                best = np.argsort(-lp, kind="stable")[:top]
                steps.append((name(int(best[0])), [(name(int(i)), float(lp[i])) for i in best]))
                if int(best[0]) in stops or k == max_tokens - 1:
                    break
                h = self._feed_images([int(best[0])], cache, [], np.full((3, 1), at, dtype=np.int32))
                at += 1
            gens.append(steps)
        return gens, [len(e) for e in expanded], [len(pre)] * len(rows)

    def generate_rows(
        self, rows, adapter=None, row_mm=None, row_mm_uuids=None, max_tokens=32, top=20, prefix=None, **_
    ):
        """Greedy text for each token row (the vLLM engine's `generate_rows`, for Box): at most `max_tokens` new tokens
        with the `top` highest log-probabilities at every step. `row_mm`: per row {"image": [PIL images]} (the state's
        first); `prefix`: the sent length of the prefix the rows share, whose cache entry is kept and reused."""
        if adapter:
            raise ValueError("the MLX engine serves no adapters")
        t0 = time.perf_counter()
        rows = [(list(ids), ()) for ids in rows]  # (ids, labels) as the scoring path has them; no labels here
        row_images = [list((m or {}).get("image") or []) for m in (row_mm or [None] * len(rows))]
        prefix = prefix or 0
        state_n = rows[0][0][:prefix].count(self.image_token_id)
        state_ids = list((row_mm_uuids[0] or {}).get("image") or [])[:state_n] if row_mm_uuids else None
        gens, lens, cached = guarded(
            self, self._generate_images, rows, prefix, row_images, state_n, state_ids, max_tokens, top
        )
        self._mx.clear_cache()
        return gens, {
            "generate_ms": (time.perf_counter() - t0) * 1000,
            "generated_tokens": [len(g) for g in gens],
            "cached_tokens": cached,
            "engine_prompt_tokens": lens,
        }

    # ---- the engine interface ---------------------------------------------------------------------

    def score_prompts(
        self,
        rows,
        adapter=None,
        warm=(),
        skip_cache=False,
        mm=None,
        mm_uuids=None,
        row_mm=None,
        row_mm_uuids=None,
        prefix=None,
        context=None,
    ):
        """As the MLX engine's, plus `row_mm`: per row {"image": [PIL images]} (the state's images first), whose
        placeholders in the rows' ids the engine expands. `prefix` (the sent prefix length) is the request's."""
        if adapter:
            raise ValueError("the MLX engine serves no adapters")
        if row_mm is None:
            return MLXLettersEngine.score_prompts(
                self, rows, adapter, warm, skip_cache, mm, mm_uuids, prefix=prefix, context=context
            )
        if prefix is None:
            raise ValueError("a request with images gives its shared prefix length")
        t0 = time.perf_counter()
        row_images = [list((m or {}).get("image") or []) for m in row_mm]
        state_n = rows[0][0][:prefix].count(self.image_token_id)
        state_ids = list((row_mm_uuids[0] or {}).get("image") or [])[:state_n] if row_mm_uuids else None
        scored, lens, prefix_ms, hit, p_exp = guarded(
            self, self._score_images, rows, prefix, row_images, state_n, state_ids
        )
        self._mx.clear_cache()  # the buffers of the vision path: the cache limit keeps what is reused, no more
        probs = [np.exp(lp) / np.exp(lp).sum() for lp, _ in scored]
        return probs, {
            "warm_ms": 0.0,
            "prefix_ms": prefix_ms,
            "prefix_cache_hit": hit,
            "cached_tokens_mean": float(p_exp),
            "engine_timing": [],
            "prompt_tokens_mean": float(np.mean(lens)),
            "prompt_tokens": sum(lens),
            "engine_prompt_tokens": lens,
            "cached_tokens": [p_exp] * len(rows),
            "forward_ms": (time.perf_counter() - t0) * 1000,
        }


def random_model(config):
    """A small mlx-vlm `qwen3_5` model with random weights, for the tests: `config` = {"text": {...}, "vision": {...},
    "seed": N}, overriding the small defaults below (the real tokenizer's ids for the image and vision tokens)."""
    import mlx.core as mx
    from mlx.utils import tree_map
    from mlx_vlm.models.qwen3_5 import Model, ModelConfig
    from mlx_vlm.models.qwen3_5.config import TextConfig, VisionConfig

    text = {
        "model_type": "qwen3_5_text",
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_conv_kernel_dim": 4,
        "full_attention_interval": 4,
        "vocab_size": 248320,
        "max_position_embeddings": 262144,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": True,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": True,
            "mrope_section": [1, 1, 0],
        },
        **config.get("text", {}),
    }
    vision = {
        "model_type": "qwen3_5",
        "depth": 2,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_heads": 2,
        "out_hidden_size": text["hidden_size"],
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
        "in_channels": 3,
        "num_position_embeddings": 2304,
        "deepstack_visual_indexes": [],
        **config.get("vision", {}),
    }
    cfg = ModelConfig.from_dict(
        {
            "model_type": "qwen3_5",
            "text_config": text,
            "vision_config": vision,
            "image_token_id": 248056,
            "video_token_id": 248057,
            "vision_start_token_id": 248053,
            "vision_end_token_id": 248054,
        }
    )
    cfg.text_config = TextConfig.from_dict(text)
    cfg.vision_config = VisionConfig.from_dict(vision)
    mx.random.seed(int(config.get("seed", 0)))
    model = Model(cfg)
    # random.normal weights: the default initialisation is zeros for some tensors, which would hide every effect
    model.update(tree_map(lambda p: mx.random.normal(p.shape) * 0.2 if p.ndim else p, model.parameters()))
    mx.eval(model.parameters())
    return model
