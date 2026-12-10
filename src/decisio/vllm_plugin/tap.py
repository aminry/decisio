# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""The hidden-state tap (vLLM 0.31.0; every base's head reader in an in-process engine): a question's hidden
states at its answer position, the final-norm state and a configured set of middle layers, read in the same engine
request as its letter probabilities, with no extra request and no second engine.

How:
  - every base's hidden-readout class (`TapReadout` first in its bases: the Gemma 4 12B's, the Gemma 4 text class of
    the 31B, and both Qwen classes) asks vLLM's model for the residual stream after the tapped layers
    (`engine_config`, below; vLLM's EAGLE-3 auxiliary-state mechanism:
    layer L is the output of decoder layer L, before the final norm; 0 is the embeddings) and returns
    [final | layer a | layer b | ...] for every token;
  - vLLM's runner takes the answer-position rows of that tensor and hands them to the class's `compute_logits`, which
    computes the logits from the final part alone (contiguous, as before) and keeps the rows for this step (`stash`);
  - a logits processor (`HiddenTap`, vLLM's Model Runner V2 interface) runs right after, in the same step: it knows
    each row's request slot, and for the requests that asked (`SamplingParams.extra_args["decisio_tap"]` = a key) it
    puts the row into the store under that key, without touching the logits;
  - the caller pops the rows by key once the request has finished (`pop`). A prompt read in several chunks stores a
    row at each chunk's step; the last, at the answer position, is what remains.

The store is a module-level dict, so the caller must be in the engine's process (decisio's in-process engine,
`--engine-process in`).

The tapped layers are set in the engine's `additional_config` (`engine_config(layers)`, read by `layers_of`), never
in the environment: vLLM keys its compiled graph on that config (VllmConfig.compute_hash), not on the model class, so
a layer set set anywhere else would load a graph compiled for another set (seen on a card: the graph compiled without
the layers was loaded for a start that asked for five, and served none of them).

  DECISIO_TAP_LAYERS="12,24,30,36,48"   (tap_layers) the launcher's way to write that config: layers tapped beside the
                                         final-norm state (empty: the final state only)
"""

from __future__ import annotations

import os
import threading

TAP_KEY = "decisio_tap"
SPAN_KEY = "decisio_span"
PROCESSOR = "decisio.vllm_plugin.tap:HiddenTap"  # the logits processor's name, as vLLM's logits_processors take it
_lock = threading.Lock()
_store: dict = {}
# this step's answer-position rows: written by the model's compute_logits and read by the processor in the same engine
# step (one engine core per process; a module variable, not thread-local, as vLLM may sample on another thread)
_rows = None


def tap_layers(env=None) -> tuple[int, ...]:
    """The tapped middle layers, sorted and unique, from DECISIO_TAP_LAYERS (e.g. "12,24,30,36,48")."""
    raw = (os.environ if env is None else env).get("DECISIO_TAP_LAYERS", "")
    layers = sorted({int(x) for x in raw.replace(" ", "").split(",") if x})
    if any(x < 0 for x in layers):
        raise ValueError(f"DECISIO_TAP_LAYERS: layer indices are 0 or more, got {raw!r}")
    return tuple(layers)


CONFIG_KEY = "decisio_tap_layers"
# the tapped layers whose mean over the request's state tokens the head reader also reads (TapHidden.state_means); a
# subset of CONFIG_KEY's. The model class ignores it (it computes the same graph); the reader reads it
STATE_MEAN_KEY = "decisio_tap_state_mean_layers"
# where the state-span read's own prefix-cache blocks go: "isolated" (the default), under a cache salt of their own,
# so a served request never reads a block the state-span read wrote; "shared", the plain prefix cache (as first built)
STATE_MEAN_CACHE_KEY = "decisio_tap_state_mean_cache"
STATE_MEAN_CACHES = ("isolated", "shared")
STATE_MEAN_SALT = "decisio-tap-state-mean"


def engine_config(layers) -> dict:
    """`LLM(...)` keyword arguments that give the tap class its layers, inside the compiled graph's cache key."""
    return {"additional_config": {CONFIG_KEY: [int(x) for x in sorted(set(layers))]}}


def layers_of(vllm_config) -> tuple[int, ...]:
    """The tapped layers an engine was built with (`engine_config`), or () when none were given."""
    extra = getattr(vllm_config, "additional_config", None) or {}
    layers = extra.get(CONFIG_KEY, ()) if isinstance(extra, dict) else ()
    return tuple(sorted({int(x) for x in layers}))


# the state-span mean (`span_begin` .. `span_end`): one job at a time, run by the reader under the engine's lock as an
# engine call of one request that reads its whole prompt (no prefix cache), so every token of the span is computed and
# each step's tokens are that request's
_span = None
_span_batch = None


class SpanError(RuntimeError):
    """A state-span read that did not see its span: computed in part, or batched with another request."""


def span_cancel() -> None:
    global _span
    _span = None


def span_begin(start: int, end: int, slots: dict[int, int]) -> None:
    """Start a state-span job: the mean over token positions [start, end) of each tapped layer in `slots` ({layer:
    its index among the tapped layers}), summed by the model's forward (`span_add`) until `span_end`."""
    global _span
    if _span is not None or _span_batch is not None:
        raise SpanError("a state-span read is already running")
    if not 0 <= start < end:
        raise ValueError(f"a state span [{start}, {end}) is empty")
    _span = {"start": int(start), "end": int(end), "slots": dict(slots), "sum": {}, "seen": 0, "error": None}


def span_end() -> dict[int, "object"]:
    """The finished job's {layer: mean state} (float32 numpy). Raises SpanError when the forward did not see every
    position of the span exactly once, or saw another request's tokens in a step."""
    import numpy as np

    global _span
    job, _span = _span, None
    if job is None:
        raise SpanError("no state-span read is running")
    if job["error"]:
        raise SpanError(job["error"])
    n = job["end"] - job["start"]
    if job["seen"] != n:
        raise SpanError(
            f"the state span [{job['start']}, {job['end']}) was computed for {job['seen']} of its {n} tokens: the "
            "read must compute its whole prompt (skip_cache) in an engine call of its own"
        )
    return {layer: (v / n).float().cpu().numpy().astype(np.float32) for layer, v in job["sum"].items()}


def span_add(wide, positions, d: int) -> None:
    """The model's forward, during a state-span job: add this step's rows at the span's positions ([final | layers],
    tokens x (1 + k) * d) to the job's sums. Padding rows (the forward context's mask) are left out; the step's real
    tokens must be one request's, positions consecutive."""
    job = _span
    if job is None or job["error"]:
        return
    import torch

    # M-RoPE (a multimodal Qwen class) gives three rows of positions; the first is the token's own position in a text
    # prompt, and a state-span read is a text prompt (a request with images reads no registered task)
    pos = positions[0] if positions.dim() == 2 and positions.shape[0] == 3 else positions.reshape(-1)
    real = torch.ones_like(pos, dtype=torch.bool)
    try:
        from vllm.forward_context import get_forward_context

        pad = getattr(get_forward_context(), "is_padding", None)
        if pad is not None:
            real = ~pad[: pos.shape[0]].to(torch.bool)
    except (ImportError, AssertionError, AttributeError):  # no vLLM, or no forward context (the tests)
        pass
    p = pos[real]
    if p.numel() == 0:
        return
    if p.numel() > 1 and not bool(torch.all(p[1:] - p[:-1] == 1)):
        job["error"] = "a state-span read shared an engine step with another request"
        return
    inside = (p >= job["start"]) & (p < job["end"])
    k = int(inside.sum())
    if not k:
        return
    rows = wide[: pos.shape[0]][real][inside].float()
    for layer, slot in job["slots"].items():
        part = rows[:, d * (1 + slot) : d * (2 + slot)].sum(0)
        job["sum"][layer] = part if layer not in job["sum"] else job["sum"][layer] + part
    job["seen"] += k


class SpanBatch:
    """State-span reads sharing a vLLM call. The sampler gives each step's row order and cumulative prompt lengths,
    so requests can move within the batch or be split into chunks while their state spans stay separate.
    The engine lock covers the call. A reader retries requests alone if the sampler cannot account for every token."""

    def __init__(self, spans, slots):
        self.spans = spans
        self.slots = slots
        self.ends = dict.fromkeys(spans, 0)
        self.sums = {key: {} for key in spans}
        self.forward = None
        self.error = None

    def __enter__(self):
        global _span_batch
        if _span is not None or _span_batch is not None:
            raise SpanError("a state-span read is already running")
        _span_batch = self
        return self

    def __exit__(self, *exc):
        global _span_batch
        _span_batch = None
        self.forward = None

    def add(self, ctx, keys):
        """Route the forward's packed token rows using the sampler's persistent request slots."""
        if self.error:
            return
        if self.forward is None:
            self.error = "the state-span batch has no forward for this engine step"
            return
        wide, positions, input_ids, d = self.forward
        self.forward = None
        # M-RoPE puts the text position in the first row, as in a single state-span read.
        pos = positions[0] if positions.dim() == 2 and positions.shape[0] == 3 else positions.reshape(-1)
        ranges, indices, expected_positions, expected_tokens = [], [], [], []
        cursor = 0
        for slot, end in zip(ctx.idx_mapping_np, ctx.seq_lens_upper_bound_np):
            key = keys.get(int(slot))
            end = int(end)
            if key not in self.spans or not self.ends[key] < end <= len(self.spans[key][1]):
                self.error = "the state-span batch changed request slots or recomputed its prefix"
                return
            previous = self.ends[key]
            length = end - previous
            indices.extend((cursor, cursor + length - 1))
            expected_positions.extend((previous, end - 1))
            span_start, prompt = self.spans[key]
            expected_tokens.extend(prompt[previous:end])
            start = cursor + max(0, span_start - previous)
            ranges.append((key, start, cursor + length))
            cursor += length
            self.ends[key] = end
        if len(ranges) != len(ctx.idx_mapping_np) or cursor > min(len(pos), len(wide)):
            self.error = "the state-span batch has incomplete forward rows"
            return
        if pos[indices].tolist() != expected_positions:
            self.error = "the state-span batch positions do not match its sampler rows"
            return
        if input_ids is None or input_ids[:cursor].tolist() != expected_tokens:
            self.error = "the state-span batch could not verify the token rows for every request"
            return
        for key, start, end in ranges:
            if start < end:
                for layer, slot in self.slots.items():
                    part = wide[start:end, d * (1 + slot) : d * (2 + slot)].float().sum(0)
                    sums = self.sums[key]
                    sums[layer] = part if layer not in sums else sums[layer] + part

    def means(self):
        if self.error:
            raise SpanError(self.error)
        if any(self.ends[key] != len(prompt) for key, (_, prompt) in self.spans.items()):
            raise SpanError("a state-span batch did not read every token of every state")
        return {
            key: {layer: (v / (len(prompt) - start)).float().cpu().numpy() for layer, v in self.sums[key].items()}
            for key, (start, prompt) in self.spans.items()
        }


def span_batch_capture(wide, positions, input_ids, d):
    if _span_batch is not None:
        _span_batch.forward = (wide, positions, input_ids, d)


def stash(rows) -> None:
    """Keep this step's answer-position rows (rows x (1 + k) * d), for the processor that runs after the logits."""
    global _rows
    _rows = rows


def take():
    global _rows
    rows, _rows = _rows, None
    return rows


def put(key, row) -> None:
    with _lock:
        _store[key] = row


def pop(key):
    """The row stored under `key` (a torch tensor on the engine's device), or None; removed from the store."""
    with _lock:
        return _store.pop(key, None)


def pending() -> int:
    with _lock:
        return len(_store)


def split(row, d: int, layers: tuple[int, ...]):
    """A stored row as (final-norm state, {layer: state}), float32 numpy."""
    import numpy as np

    v = row.float().cpu().numpy() if hasattr(row, "cpu") else np.asarray(row, dtype=np.float32)
    if v.shape[-1] != d * (1 + len(layers)):
        raise ValueError(f"a tapped row of {v.shape[-1]} values is not {1 + len(layers)} states of {d}")
    return v[:d], {layer: v[d * (1 + i) : d * (2 + i)] for i, layer in enumerate(layers)}


def route(rows, row_slots, keys) -> int:
    """Put the rows whose request asked into the store: `row_slots[i]` is row i's request slot, `keys` slot -> key.
    Returns how many were stored."""
    n = 0
    for i, slot in enumerate(row_slots):
        key = keys.get(int(slot))
        if key is not None:
            put(key, rows[i].detach().clone())
            n += 1
    return n


def _processor_base():
    try:
        from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsProcessor
    except ImportError:  # no vLLM (the tests give the interface)
        return object
    return LogitsProcessor


class HiddenTap(_processor_base()):
    """vLLM Model Runner V2 logits processor: stores the tapped rows of the requests that asked, by their key.

    It never changes the logits. It accepts a request (`add_request` True) only when the request carries a key, so a
    request without one is processed exactly as before; decisio's readout requests already pass through the logits
    stage (their allowed-token mask is one), so accepting them adds no copy."""

    def __init__(self, vllm_config=None, req_states=None):
        self.keys: dict[int, str] = {}
        self.span_keys: dict[int, str] = {}

    @classmethod
    def validate_params(cls, sampling_params) -> None:
        extra = getattr(sampling_params, "extra_args", None) or {}
        for name in (TAP_KEY, SPAN_KEY):
            if extra.get(name) is not None and not isinstance(extra[name], str):
                raise ValueError(f"extra_args[{name!r}] must be a string key")

    def add_request(self, req_idx: int, sampling_params) -> bool:
        extra = getattr(sampling_params, "extra_args", None) or {}
        slot = int(req_idx)
        for name, dest in ((TAP_KEY, self.keys), (SPAN_KEY, self.span_keys)):
            key = extra.get(name)
            if key is None:
                dest.pop(slot, None)
            else:
                dest[slot] = key
        return slot in self.keys or slot in self.span_keys

    def apply(self, logits, ctx):
        rows = take()
        if rows is not None and self.keys:
            # one logits row per request without speculative decoding: row i is batch position i
            route(rows, ctx.idx_mapping_np[: rows.shape[0]], self.keys)
        if _span_batch is not None:
            _span_batch.add(ctx, self.span_keys)
        return logits


class TapReadout:
    """The tap's part of decisio's hidden-readout classes, first in their bases (every base: decisio.vllm_plugin.gemma,
    decisio.vllm_plugin.models). With no layers asked for (`layers_of`), forward is the base class's, as it is; with
    some, it returns [final | layers] (vLLM's EAGLE-3 auxiliary states), concatenated after the compiled region.
    compute_logits keeps the answer-position rows for `HiddenTap`, computes the logits from the contiguous final state
    and writes [0, h] into the reserved columns, so a server reads the head's state either way."""

    def __init__(self, *, vllm_config=None, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        cfg = getattr(self.config, "text_config", self.config)
        self.tap_d = int(cfg.hidden_size)
        self.tap_layers = layers_of(vllm_config)  # in the compiled graph's cache key (engine_config)
        n = getattr(cfg, "num_hidden_layers", None)
        if n is not None and any(layer > n for layer in self.tap_layers):
            raise ValueError(f"the tapped layers {self.tap_layers}: this model has {n} layers")
        if self.tap_layers:
            self.set_aux_hidden_state_layers(self.tap_layers)

    def forward(self, *args, **kwargs):
        out = super().forward(*args, **kwargs)
        if isinstance(out, tuple):  # (final-norm state, [layer states]) once auxiliary layers are set
            import torch

            final, layers = out
            out = torch.cat([final, *layers], dim=-1)
        if _span is not None or _span_batch is not None:
            positions = kwargs.get("positions", args[1] if len(args) > 1 else None)
            if positions is not None:
                if _span_batch is not None:
                    input_ids = kwargs.get("input_ids", args[0] if args else None)
                    span_batch_capture(out, positions, input_ids, self.tap_d)
                else:
                    span_add(out, positions, self.tap_d)
        return out

    def compute_logits(self, hidden_states):
        from decisio.vllm_plugin.hidden import write_hidden_columns

        stash(hidden_states)  # the answer-position rows, for the tap's logits processor when it runs
        final = hidden_states
        if hidden_states.shape[-1] != self.tap_d:
            final = hidden_states[..., : self.tap_d].contiguous()
        logits = super().compute_logits(final)
        return logits if logits is None else write_hidden_columns(logits, final)
