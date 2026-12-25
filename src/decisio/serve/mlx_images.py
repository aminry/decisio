# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""Images on a Mac (`--backend mlx --images on`): the Gemma 4 12B reads pictures with the engine that reads text.

The request path is the vLLM server's (`decisio.serve.gemma_images`): an image stands where its reference stands, in
the state or in one question's own text; a state's images sit in the shared prefix, which every question reads from the
prefix cache, and a question's images in that question's suffix alone; the usage counts come from the processor's
arithmetic (`decisio.serve.image_marks`). This engine replaces the part that needs vLLM: the vision embedder and the
forward pass.

The model is loaded with mlx-vlm (the `mlx-images` extra), which holds the vision embedder of the 12B's encoder-free
`gemma4_unified` architecture. The pictures are prepared by transformers' own image processor, the one the vLLM path's
token counts are checked against; each `<|image|>` placeholder is expanded here to the begin-of-image token, the image's
soft tokens and the end-of-image token, and the soft tokens' embeddings come from the embedder.

Bidirectional image blocks. On the sliding-window layers the tokens of one image attend to each other, not only to the
tokens before them (`use_bidirectional_attention = "vision"`, from the token types the processor returns beside the
ids). mlx-vlm 0.7.12's `Model.__call__` does not pass the token types to the language model, so called as it is, every
image stays causal and the model loses the vertical axis (a square in the top corners is read as "bottom"). And its
language model builds the bidirectional overlay only where the keys are the query's own tokens, so an image that
follows a cached prefix (a question's image after the state) would stay causal even with the token types passed.
This engine therefore calls the language model's backbone itself: the embeddings are built here, and for the call the
layers' cache entries make their attention masks with the image blocks' overlay (`_vision_masks`: the mask the cache
makes, or-ed with "same image block" over the call's own tokens). It is the cache entries of one call that are changed,
for the call only; nothing in mlx-vlm is replaced. A prompt is fed in chunks that never cut an image block, so the
overlay never needs keys from an earlier call. `tests/unit/test_mlx_images.py` pins it: the token types make a
difference, and a cached read equals a cold read.

The prefix cache keeps a state with its images (`PrefixCache`, keyed by the expanded token ids and the images'
content); a second question about the same state continues from a copy, as for text. The cache boundary is after the
state's last image's end token by construction: the prefix ends where the first question's own tokens begin.

Memory. MLX's cache limit (`--mlx-cache-limit-gb`, 2 GiB) bounds the buffers it keeps for reuse, and the engine clears
them after every request that carried images; the family's `mlx_working_images_gb` sizes the memory limit.

Box (a bounding box read) is not served on the Mac yet. `generate` is what a Mac Box will build on: a greedy decode
on the image prompt that returns the top-k log-probabilities at every step.
"""

from __future__ import annotations

import contextlib
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

from decisio.readout.letters import allowed_ids, is_grouped, label_log_softmax
from decisio.serve import image_marks as marks
from decisio.serve import mlx_vision
from decisio.serve.engine_health import guarded
from decisio.serve.gemma_images import DEFAULT_MAX_IMAGES, GemmaImageRequests, state_key
from decisio.serve.mlx_engine import MLXLettersEngine, _cache_arrays, copy_cache
from decisio.serve.mlx_vision import ImagesRefused  # noqa: F401  (the refusal, re-exported)
from decisio.serve.placed_images import image_id

BEGIN_IMAGE, END_IMAGE = "<|image>", "<image|>"
BOX_REFUSED = (
    "Box is not served with --backend mlx yet: the Mac reads images for noul, choice and score questions only. "
    "Serve the base with the vLLM server for Box"
)


class MLXGemmaImageLettersEngine(GemmaImageRequests, MLXLettersEngine):
    """The MLX letters engine of a Gemma 4 base with image input on.

    `model`: a directory or Hub repository of an MLX conversion. It carries the vision weights, or the base's vision
    add-on supplies them (`decisio.serve.mlx_vision`; `vision_weights`: the add-on's file or folder, else the Hugging
    Face cache). `random`: a small config (`{"kind": "unified" or "tower", "text": {...}, "vision": {...}}`) to build a
    model of the same architecture with random weights instead of loading `model`, for the tests (no weights)."""

    score_takes_prefix = True
    box_enabled = False  # Box is not served on a Mac yet (`box_blocked`)

    def __init__(
        self,
        model,
        image_budget=marks.DEFAULT_BUDGET,
        max_images=DEFAULT_MAX_IMAGES,
        random=None,
        vision_weights=None,
        state_mean_layers=(),
        **kw,
    ):
        if image_budget not in marks.BUDGETS:
            raise ValueError(f"--image-budget: one of {', '.join(map(str, marks.BUDGETS))}, not {image_budget}")
        self._random, self._vision_weights, self.vision = random, vision_weights, {"source": "random"}
        MLXLettersEngine.__init__(self, model, **kw)
        self._image_setup(image_budget, max_images)
        self.boi = self.tok.convert_tokens_to_ids(BEGIN_IMAGE)
        self.eoi = self.tok.convert_tokens_to_ids(END_IMAGE)
        # the match unit is the vLLM cache's block; this cache hits at any token, so the block rule (a prefix that
        # ends inside an image block is padded to a block boundary) has nothing to do here
        self.match_unit = 1
        self._processor = None
        # the 12B reads pixels with an encoder-free embedder (gemma4_unified), the 31B with a vision tower (gemma4)
        self.unified = "gemma4_unified" in type(self.model).__module__
        lm = self.model.language_model.model
        if getattr(lm, "hidden_size_per_layer_input", 0):
            raise ValueError("--images on: a checkpoint with per-layer inputs (the small Gemma 4 models) is not served")
        self._embed = lm.embed_tokens
        self._hidden = self.model.config.text_config.hidden_size
        # only the encoder-free 12B is limited to budgets whose image block fits the sliding window (image_marks)
        self.image_window = marks.image_window_limit(
            {"text_config": {"sliding_window": self.model.config.text_config.sliding_window}}
            if self.unified
            else {"vision_config": {"num_hidden_layers": 1}}
        )
        if self._random is None:  # a tiny test model has a window of its own
            marks.check_budget_fits_window(image_budget, self.image_window)
        self._embed_scale = lm.embed_scale
        n_layers = len(lm.layers)
        self.state_mean_layers = tuple(sorted({int(x) for x in state_mean_layers}))
        if any(not 1 <= x <= n_layers for x in self.state_mean_layers):
            raise ValueError(f"state-mean layers {list(self.state_mean_layers)}: this model has layers 1 to {n_layers}")
        self._state_means = OrderedDict()  # an image state's key (gemma_images.state_key) -> {layer: mean}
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
            return self._random_model(self._random)

        from mlx_vlm.utils import load_model

        return load_model(Path(model_dir))  # the model alone: the engine builds its own prompts and pictures

    @staticmethod
    def _random_model(config, random_config=None):
        """A small model, random weights, of the 12B's architecture (`"kind": "unified"`) or the 31B's (`"tower"`)."""
        import mlx.core as mx
        from mlx.utils import tree_map

        random_config = {} if random_config is None else random_config
        tower = config.get("kind") == "tower"
        if tower:
            from mlx_vlm.models.gemma4 import Model, ModelConfig
        else:
            from mlx_vlm.models.gemma4_unified import Model, ModelConfig

        text = {
            "model_type": "gemma4_text",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "global_head_dim": 16,
            "sliding_window": 64,
            "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
            "vocab_size": 262144,
            "vocab_size_per_layer_input": 262144,
            "hidden_size_per_layer_input": 0,
            "num_kv_shared_layers": 0,
            "final_logit_softcapping": 30.0,
            "use_bidirectional_attention": "vision",
            **config.get("text", {}),
        }
        vision = {
            "model_type": "gemma4_unified_vision",
            "mm_embed_dim": 32,
            "output_proj_dims": 32,
            "mm_posemb_size": 128,
            "model_patch_size": 48,
            "patch_size": 16,
            "pooling_kernel_size": 3,
            **config.get("vision", {}),
        }
        if tower:
            vision = {
                "model_type": "gemma4_vision",
                "hidden_size": 24,
                "intermediate_size": 48,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 12,
                "global_head_dim": 12,
                "patch_size": 16,
                "pooling_kernel_size": 3,
                "position_embedding_size": 64,
                "standardize": True,
                **config.get("vision", {}),
            }
        cfg = ModelConfig.from_dict(
            {
                "model_type": "gemma4" if tower else "gemma4_unified",
                "text_config": text,
                "vision_config": vision,
                "image_token_id": 258880,
                "boi_token_id": 255999,
                "eoi_token_id": 258882,
            }
        )
        if tower:  # as mlx-vlm's loader does: the sub-configs are the architecture's own classes
            from mlx_vlm.models.gemma4 import TextConfig, VisionConfig

            cfg.text_config = TextConfig.from_dict(text)
            cfg.vision_config = VisionConfig.from_dict(vision)
        random_config.update(
            {"model_type": cfg.model_type, "text_config": text, "vision_config": vision, "image_token_id": 258880}
        )
        mx.random.seed(int(config.get("seed", 0)))
        model = Model(cfg)
        # random.normal weights: the default initialisation is zeros for some tensors, which would hide every effect
        model.update(tree_map(lambda p: mx.random.normal(p.shape) * 0.4 if p.ndim else p, model.parameters()))
        mx.eval(model.parameters())
        return model

    def _image_processor(self):
        if self._processor is None:
            if self.unified:
                from transformers.models.gemma4_unified.image_processing_gemma4_unified import (
                    Gemma4UnifiedImageProcessor as Processor,
                )
            else:
                from transformers.models.gemma4.image_processing_gemma4 import Gemma4ImageProcessor as Processor

            self._processor = Processor()
        return self._processor

    def _image_features(self, px, pos, n):
        """The `n` soft tokens' embeddings of one picture: the embedder (12B) or the vision tower (31B), then the
        projection into the text model."""
        return self.model.encode_image(px, pos).reshape(-1, self._hidden)[:n]

    def facts(self):
        from importlib.metadata import version

        return {**super().facts(), "mlx_vlm": version("mlx-vlm"), "images": self.image_facts(), "vision": self.vision}

    def box_blocked(self):
        return BOX_REFUSED

    # ---- the forward pass with images --------------------------------------------------------------

    @contextlib.contextmanager
    def _vision_masks(self, cache, block):
        """For one call: every cache entry makes its attention mask with the image blocks of the call's own tokens
        attending to each other (`block`: one id per token, the image's number or -1). The entries' `make_mask` is the
        library's; on a sliding-window layer (the call gives a `window_size`) the overlay is the reference's rule,
        window AND (causal OR same block): a block's tokens see each other in both directions but never further back
        than the window, so a block longer than the window is not bidirectional beyond it (transformers' gemma4_unified;
        vLLM clamps the image range to the window as well). A full-attention layer stays causal. The key columns are the
        cache's kept keys, then the call's own tokens, so the block's columns are the last N."""
        import mlx.core as mx

        b = mx.array(block)
        n = len(block)
        same = (b[:, None] == b[None, :]) & (b[:, None] >= 0)
        behind = mx.arange(n)[:, None] - mx.arange(n)[None, :]  # how far back the key is (negative: ahead)

        def overlaying(make):
            def make_mask(N, *args, **kw):
                kw["return_array"] = True
                m = make(N, *args, **kw)
                window = kw.get("window_size")
                if m is None or N != n or not window:
                    return m
                extra = same & (behind < window)
                k = m.shape[-1]
                return m | mx.pad(extra.astype(mx.uint8), [(0, 0), (k - n, 0)]).astype(mx.bool_)

            return make_mask

        entries = [c for c in cache if hasattr(c, "make_mask")]
        for c in entries:
            c.make_mask = overlaying(c.make_mask)
        try:
            yield
        finally:
            for c in entries:
                del c.make_mask  # back to the class's own

    def _processed(self, img):
        """(pixel values, position ids, token count) of one picture by the Gemma 4 image processor."""
        import mlx.core as mx

        enc = self._image_processor()(images=[img], max_soft_tokens=self.image_budget, return_tensors="np")
        return (
            mx.array(enc["pixel_values"]),
            mx.array(enc["image_position_ids"]),
            int(enc["num_soft_tokens_per_image"][0]),
        )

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

    def _feed_images(self, ids, cache, images, sink=None):
        """Feed the expanded `ids` into `cache`; the final-norm hidden state at the last position. `images`: the PIL
        pictures of the image blocks in `ids`, in order. `sink`: a list that gets, per chunk, the outputs of the
        `state_mean_layers` (tap numbering: layer L is decoder layer L's output, mlx-vlm's `capture_layer_ids` L - 1),
        in that order, or None."""
        import mlx.core as mx

        capture = {"capture_layer_ids": [x - 1 for x in self.state_mean_layers]} if sink is not None else {}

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
            emb = self._embed(mx.array([part])) * self._embed_scale
            pieces, at, block = [], 0, np.full(len(part), -1, dtype=np.int32)
            for r, (i, j) in enumerate(runs):
                px, pos, n = self._processed(images[used + r])
                if n != j - i:
                    raise RuntimeError(
                        f"the processor made {n} tokens for an image the prompt has {j - i} for: the image token "
                        "counts do not match this checkpoint's processor"
                    )
                feats = self._image_features(px, pos, n).astype(emb.dtype)
                pieces += [emb[:, at:i], feats[None]]
                block[i:j] = r
                at = j
            used += len(runs)
            pieces.append(emb[:, at:])
            x = mx.concatenate(pieces, axis=1) if runs else emb
            got = [] if sink is not None else None
            with self._vision_masks(cache, block) if runs else contextlib.nullcontext():
                out = self._backbone(
                    None, inputs_embeds=x, cache=cache, **capture, **({"hidden_sink": got} if got is not None else {})
                )
            h = out[0, -1]
            if got is not None:
                if len(got) != len(self.state_mean_layers):
                    raise RuntimeError(f"the model returned {len(got)} of {len(self.state_mean_layers)} layers")
                sink.append(got)
            mx.eval(h, *_cache_arrays(cache), *(got or ()))
        if used != len(images):
            raise ValueError("the prompt's image blocks and its pictures differ")
        return h

    def _expand(self, ids, counts):
        """`ids` with each `<|image|>` placeholder expanded to the begin token, the image's soft tokens and the end
        token."""
        out, k = [], 0
        for t in ids:
            if t == self.image_token_id:
                out += [self.boi] + [t] * counts[k] + [self.eoi]
                k += 1
            else:
                out.append(t)
        if k != len(counts):
            raise ValueError("a row's placeholders and its images differ")
        return out

    def _count(self, img):
        return marks.soft_tokens(img.height, img.width, self.image_budget)

    def _logits(self, h, ids=None):
        z = self._head(h[None])[0]
        if ids is not None:
            z = z[self._mx.array(ids)]
        if self.softcap is not None:
            z = self._mx.tanh(z / self.softcap) * self.softcap
        return z

    def _prefix_of(self, rows, prefix, state_images, state_ids=None):
        """(the prefix's cache, its time in ms, whether it came from the prefix cache, the expanded prefix)."""
        t0 = time.perf_counter()
        pre = self._expand(rows[0][0][:prefix], [self._count(i) for i in state_images])
        salt = "|".join(state_ids if state_ids is not None else [marks_id(i) for i in state_images])
        cache = self.prefix_cache
        base = cache.get(pre, 0, salt=salt) if cache is not None else None
        hit = base is not None
        if not hit:
            base = self.model.make_cache()
            sink = [] if self.state_mean_layers and state_images else None
            self._feed_images(pre, base, state_images, sink=sink)
            if sink is not None:  # the state's mean comes out of the prefix's own forward: kept for the residual head
                self._keep_state_mean(
                    state_key(rows[0][0][:prefix], [image_id(i) for i in state_images]),
                    self._block_means(sink, pre, self.state_image_blocks(rows[0][0], prefix, state_images)),
                )
            if cache is not None:
                cache.put(pre, base, 0, salt=salt)
        return base, (time.perf_counter() - t0) * 1000, hit, pre

    # ---- the residual head's state mean ----------------------------------------------------------------------------

    STATE_MEANS_KEPT = 4096

    def _keep_state_mean(self, key, means):
        self._state_means[key] = means
        self._state_means.move_to_end(key)
        while len(self._state_means) > self.STATE_MEANS_KEPT:
            self._state_means.popitem(last=False)

    def _block_means(self, sink, pre, blocks):
        """{layer: mean over the image blocks' positions} (float32 numpy) from a cold feed's captured outputs."""
        mx = self._mx
        for a, b in blocks:
            if pre[a] != self.boi or pre[b - 1] != self.eoi:
                raise RuntimeError(f"the image block [{a}, {b}) is not a begin-to-end image block of the prompt")
        at = mx.array(np.concatenate([np.arange(a, b) for a, b in blocks]))
        out = {}
        for j, layer in enumerate(self.state_mean_layers):
            h = mx.concatenate([chunk[j] for chunk in sink], axis=1)[0]
            if h.shape[0] != len(pre):
                raise RuntimeError(f"layer {layer} returned {h.shape[0]} positions of a {len(pre)}-token prefix")
            m = h[at].astype(mx.float32).mean(axis=0)
            mx.eval(m)
            out[layer] = np.array(m, dtype=np.float32)
        return out

    def image_state_mean_read(self, state, questions, images, tag):
        """{layer: mean state over the state's image blocks} (float32) for an image state asked about by `questions`
        (the residual head's standalone prompt): kept when the request's own read fed the same prefix cold, else read
        by feeding the prefix from an empty cache, with the layers captured. As `TapHidden.image_state_mean_read` on
        the vLLM path; {"error": why} when it cannot be read."""
        if not self.state_mean_layers:
            return {"error": "this engine reads no state-mean layers"}
        with self._lock:
            try:
                got = self.image_state_row(state, images, questions, tag)
            except ValueError as e:
                return {"error": str(e)}
            kept = self._state_means.get(got["key"])
            if kept is not None:
                self._state_means.move_to_end(got["key"])
                return kept
            pictures = got["pictures"]
            pre = self._expand(got["row"][0][: got["prefix"]], [self._count(i) for i in pictures])
            sink = []

            def read():
                self._feed_images(pre, self.model.make_cache(), pictures, sink=sink)
                return self._block_means(sink, pre, got["blocks"])

            means = guarded(self, read)
            self._mx.clear_cache()
            self._keep_state_mean(got["key"], means)
            return means

    def _score_images(self, rows, prefix, row_images, state_n, state_ids=None):
        """[(label log-probabilities float64, hidden state float32)] per row, the prompts' expanded lengths, the
        prefix's time, whether it came from the cache. `row_images[i]`: row i's pictures, the state's first."""
        mx = self._mx
        state_images = list(row_images[0][:state_n]) if rows else []
        if any(ids[:prefix] != rows[0][0][:prefix] for ids, _ in rows):
            raise ValueError("the rows do not share their first `prefix` tokens")
        lens, expanded = [], []
        for (ids, _), imgs in zip(rows, row_images):
            e = self._expand(ids, [self._count(i) for i in imgs])
            expanded.append(e)
            lens.append(len(e))
        self.refuse_over_window([(e, lab) for e, (_, lab) in zip(expanded, rows)])
        base, prefix_ms, hit, pre = self._prefix_of(rows, prefix, state_images, state_ids)
        out = []
        for e, (ids, lab), imgs in zip(expanded, rows, row_images):
            h = self._feed_images(e[len(pre) :], copy_cache(base), imgs[state_n:])
            z = np.array(self._logits(h, allowed_ids(lab)).astype(mx.float32), dtype=np.float64)
            if is_grouped(lab):
                lp = label_log_softmax(z, lab)
            else:
                lp = z - z.max()
                lp -= np.log(np.exp(lp).sum())
            out.append((lp, np.array(h.astype(mx.float32))))
        return out, lens, prefix_ms, hit, len(pre)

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

    def generate(self, ids, images=(), max_new_tokens=32, top_k=20, prefix=None, stop_ids=()):
        """A greedy decode on a prompt with images, for a reader that needs the model's own words (Box): the steps as
        [{"token": id, "top": [(id, log-probability), ...]}], `top_k` candidates at every step with the softcap applied
        and the log-softmax over the whole vocabulary. `ids`: the sent ids (one placeholder per image) and `images`
        their pictures; `prefix`: the shared prefix length, whose cache entry is kept and reused."""
        mx = self._mx
        with self._lock:
            e = self._expand(ids, [self._count(i) for i in images])
            cache = self.model.make_cache()
            k = ids[:prefix].count(self.image_token_id) if prefix else 0
            if prefix:
                base, _, _, pre = self._prefix_of([(ids, None)], prefix, list(images[:k]))
                cache = copy_cache(base)
            else:
                pre = []
            h = self._feed_images(e[len(pre) :], cache, list(images[k:]))
            steps = []
            for _ in range(max_new_tokens):
                z = self._logits(h).astype(mx.float32)
                lp = z - mx.logsumexp(z)
                top = mx.argsort(-lp)[:top_k]
                tl = np.array(lp[top])
                ti = [int(t) for t in np.array(top)]
                steps.append({"token": ti[0], "top": list(zip(ti, [float(x) for x in tl]))})
                if ti[0] in stop_ids:
                    break
                h = self._feed(ti[:1], cache)
            mx.clear_cache()
        return steps


def marks_id(img) -> str:
    """A content id of a picture, for the prefix cache's key: the decoded pixels."""
    from decisio.serve.image_engine import ImageRequests

    return ImageRequests.image_id(img)
