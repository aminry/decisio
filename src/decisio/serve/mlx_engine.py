# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""Letters-readout serving on MLX (Apple silicon): the served default's text route on a Mac.

`MLXLettersEngine` subclasses `vllm_engine.LettersEngine`, as the CPU stand-in (`hf_letters`) does, and replaces only
what needs vLLM: model loading and the forward pass. Everything a request goes through before that is the served code:
state tokenization, the split into state and question, the padding where the policy asks for it, the label tokens,
derived questions, `/v1/answer` and `/v1/systemone`, the temperature, tasks, the intent head and abstention.

The prompts are byte for byte the vLLM path's:

- the tokenizer is the base's official one (its checkpoint at its revision, `decisio.families`, found from the
  conversion's `model_type`; Qwen: `Qwen/Qwen3.6-35B-A3B-FP8`, Gemma 4: `google/gemma-4-12B-it` at `707f0a3b`), not a
  conversion's: the mlx-community
  conversions of Qwen3.6-35B-A3B ship a different `tokenizer.json` and `tokenizer_config.json`, and those of
  gemma-4-12B-it the chat template from before Google's 2026-07-15 fix; `--tokenizer` overrides it (`repo@revision`
  pins a revision);
- no padding by default (`--pad-policy none`, the MLX default: its cache needs none), so the prompts are the vLLM
  path's without its padding; another `--pad-policy` pads as the vLLM path does on a base that pads.

Separate mode only: one forward per question. For each request the state prefix (the tokens every question shares,
padding included) is prefilled once into a fresh prompt cache and evaluated; each question then continues from a copy
of that cache, one question at a time. The Gated DeltaNet layers' cache entries are replaced, never written into, so a
copy shares them; the attention layers' key and value buffers are written in place, so a copy slices them to the prefix
and its first write allocates new ones; a sliding-window layer's ring buffer (Gemma 4) is copied whole, with its write
position, into new array objects, so writes into the copy leave the original as it was. Every question, single-question
requests included, goes through the prefix:
a question's answer does not depend on what else is in its request, bit for bit, and repeats bit for bit.

Across requests, the evaluated cache of each state prefix is kept (`PrefixCache`, least recently used first out,
bounded by `prefix_cache_mb` in MiB, the base's (decisio.families, mlx_prefix_cache_mb); 0 turns it off). A request
whose prefix tokens equal a kept entry's continues from that entry instead of prefilling it again. Exact by
construction: an entry is the cache the engine computed for exactly those tokens (compared in full, not by hash
alone), and it is never written into, since every question continues from a copy; the forward is deterministic, so a
hit gives the arrays a miss would compute.

A request read with its task's context (docs/tasks.md, "Task context") shares the context's tokens with every request
of the task, but not its state prefix. Its prefix is computed in two steps at the context's end, always, cached or not:
the context's tokens are their own entry, and the rest of the prefix continues from a copy of it, kept as an entry with
that split (`MLXLettersEngine._score`). So after the first request of a task, a request computes only its own state,
and the split being fixed keeps the promise above: a hit gives exactly the arrays a miss computes.

The letters are read at the last position: the softmax over the label logits (bf16 out of the output layer, through
the model's final-logit softcap when it has one, as mlx-lm applies it: Gemma 4's 30; then float64). The final-norm
hidden state at the same position comes out of the same forward, so the intent head
(`MLXHiddenReadout`) fits and serves on exactly the served readout, with no second weight copy and no extra request.

    from decisio.serve.mlx_engine import MLXLettersEngine
    eng = MLXLettersEngine("mlx-community/Qwen3.6-35B-A3B-4bit")
    out, info = eng.answer(state, [{"kind": "noul", "instructions": "Is this urgent?"}])

    python -m decisio.serve.vllm_engine --backend mlx --model mlx-community/Qwen3.6-35B-A3B-4bit --port 8000
"""

from __future__ import annotations

import contextlib
import hashlib
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

from decisio.families import QWEN, family_of
from decisio.readout.letters import allowed_ids, is_grouped, label_log_softmax
from decisio.serve.engine_health import guarded
from decisio.serve.vllm_engine import PAD_PLACES, PAD_TOKEN, LettersEngine, context_boundary_of

# sha256 of each base's official tokenizer.json (the base's checkpoint at its revision, decisio.families). Qwen:
# Qwen/Qwen3.6-35B-A3B-FP8 and Qwen/Qwen3.6-35B-A3B have identical files. Gemma 4: unchanged since the first upload, and
# the same file for the 12B and the 31B; the revision pins the chat template (the mlx-community conversions ship the one
# from before Google's 2026-07-15 fix).
TOKENIZER_SHA256 = {
    "qwen3.6-35b-a3b": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    # Qwen/Qwen3.5-4B at 851bf6e8 ships the same tokenizer.json as the MoE base
    "qwen3.5-4b": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "qwen3.5-9b": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "gemma-4-12b": "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f",
    "gemma-4-31b": "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f",
}
OFFICIAL_TOKENIZER, OFFICIAL_TOKENIZER_SHA256 = QWEN.model, TOKENIZER_SHA256[QWEN.key]
SERVED_BLOCK = 1056  # vLLM's block on the served default: --pad-to block pads to it, so the prompts are the same
PREFILL_STEP = 2048  # tokens per prefill chunk (bounds the attention layers' memory at long states)
# the cross-request prefix cache's budget in MiB when a caller gives none (the server uses the base's)
PREFIX_CACHE_MB = 2048


def fetch_model(model, revision=None, download=None):
    """The directory of the MLX conversion `model` (a local directory, or a Hugging Face repository id) at `revision`.
    A repository id downloads that revision (the repository's main when it is None); a local directory has no
    revisions and is refused when one is given. `download` stands in for mlx_lm's, for tests."""
    if Path(str(model)).is_dir():
        if revision:
            raise ValueError(f"--revision {revision} names a Hub revision, but --model {model} is a directory")
        return Path(str(model))
    if download is None:
        from mlx_lm.utils import _download as download
    return Path(download(str(model), revision=revision))


def split_revision(tokenizer):
    """`repo@revision` -> (repo, revision); a local directory or a bare repository -> (it, None)."""
    t = str(tokenizer)
    if "@" in t and not Path(t).exists():
        name, rev = t.rsplit("@", 1)
        return name, rev
    return t, None


def _is(c, name):
    """Whether `c` is of the prompt-cache class `name` of mlx-lm or of mlx-vlm (its own, of the same layout)."""
    return any(k.__name__ == name for k in type(c).__mro__)


def copy_cache(cache):
    """A prompt cache that continues from `cache` without changing it (see the module docstring). The entries are
    those of mlx-lm or of mlx-vlm (the image route's model), copied into entries of their own class."""
    out = []
    for c in cache:
        if _is(c, "ArraysCache"):
            n = type(c)(len(c.cache))
            n.cache = list(c.cache)
        elif _is(c, "RotatingKVCache"):
            # the ring buffer whole, with its write position: a one-token step writes into the copy's arrays in place
            # and a longer one concatenates; either way the copy's arrays are new objects, and a write into a slice of
            # an MLX array does not reach the array it was sliced from, so the original keeps its values
            n = type(c)(max_size=c.max_size, keep=c.keep)
            if c.keys is not None:
                n.keys, n.values = c.keys[...], c.values[...]
            n.offset, n._idx = c.offset, c._idx
        elif _is(c, "KVCache"):
            n = type(c)()
            if c.keys is not None:
                n.keys, n.values, n.offset = c.keys[..., : c.offset, :], c.values[..., : c.offset, :], c.offset
        else:
            raise TypeError(f"no copy rule for prompt cache entries of type {type(c).__name__}")
        out.append(n)
    return out


def _cache_arrays(cache):
    arrays = []
    for c in cache:
        parts = c.cache if _is(c, "ArraysCache") else (c.keys, c.values)
        arrays += [a for a in parts if a is not None]
    return arrays


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tokenizer_file(tokenizer, name="tokenizer.json", revision=None):
    """The local path of a tokenizer's file: in its directory, or from the Hugging Face cache (fetched if missing)."""
    if Path(tokenizer).is_dir():
        p = Path(tokenizer) / name
        return p if p.exists() else None
    from huggingface_hub import hf_hub_download

    try:
        return Path(hf_hub_download(tokenizer, name, revision=revision))
    except Exception:  # noqa: BLE001  (a repo without the file, or offline: reported as unknown in facts)
        return None


class PrefixCache:
    """Evaluated prompt caches of state prefixes, kept across requests: least recently used first out, bounded in bytes.
    Exact by construction (see the module docstring): an entry is returned only for exactly the token ids it was
    computed for, computed the same way (`split`: the tokens fed first, before the rest was fed into a copy, 0 for
    one feed from the start; a task context's prefix is fed first, `MLXLettersEngine._score`), and callers never write
    into it (`copy_cache`). The lookups of a context's own entry are counted apart (`context_hits`,
    `context_misses`). `salt`: what the token ids do not say about the prefix (the content of the images the engine
    expanded into it, `decisio.serve.mlx_images`); an entry is returned for the same ids and the same salt only."""

    def __init__(self, max_bytes):
        self.max_bytes, self.entries, self.bytes, self.hits, self.misses = int(max_bytes), OrderedDict(), 0, 0, 0
        self.context_hits = self.context_misses = 0

    @staticmethod
    def _key(ids):
        return hashlib.sha256(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest()

    @classmethod
    def _entry_key(cls, ids, split, salt=""):
        key = cls._key(ids) if not split else f"{cls._key(ids)}@{int(split)}"
        return key if not salt else f"{key}#{hashlib.sha256(salt.encode()).hexdigest()}"

    def get(self, ids, split=0, context=False, salt=""):
        key = self._entry_key(ids, split, salt)
        e = self.entries.get(key)
        if e is None or not np.array_equal(e[0], np.asarray(ids, dtype=np.int64)) or e[3] != int(split) or e[4] != salt:
            if context:
                self.context_misses += 1
            else:
                self.misses += 1
            return None
        self.entries.move_to_end(key)
        if context:
            self.context_hits += 1
        else:
            self.hits += 1
        return e[1]

    def put(self, ids, cache, split=0, keep=None, salt=""):
        """Keep `cache` for `ids`, least recently used out first. `keep`: the token ids of an entry that stays (a task
        context's own entry, which every request of the task starts from): where `cache` would not fit beside it, it
        is not stored, so one context entry is kept once and the entries of states read after it never push it out."""
        n = sum(a.nbytes for a in _cache_arrays(cache))
        if n > self.max_bytes:
            return
        key = self._entry_key(ids, split, salt)
        pinned = self._entry_key(keep, 0) if keep is not None else None
        held = self.entries.get(pinned) if pinned is not None and pinned != key else None
        if held is not None and held[2] + n > self.max_bytes:
            return
        if key in self.entries:
            self.bytes -= self.entries.pop(key)[2]
        while self.bytes + n > self.max_bytes:
            old = next((k for k in self.entries if k != pinned), None)
            if old is None:
                break
            self.bytes -= self.entries.pop(old)[2]
        self.entries[key] = (np.asarray(ids, dtype=np.int64), cache, n, int(split), salt)
        self.bytes += n

    def facts(self):
        return {
            "max_mb": self.max_bytes / 2**20,
            "entries": len(self.entries),
            "mb": round(self.bytes / 2**20, 1),
            "hits": self.hits,
            "misses": self.misses,
            **(
                {"context_hits": self.context_hits, "context_misses": self.context_misses}
                if self.context_hits or self.context_misses
                else {}
            ),
        }


class MLXLettersEngine(LettersEngine):
    cache_hit_exact = True  # the prefix cache keeps whole prefixes and continues from them: a hit is the miss's bits

    def __init__(
        self,
        model,
        tokenizer=None,
        family=None,
        pad_to="block",
        pad_token=PAD_TOKEN,
        pad_where="front",
        block_size=SERVED_BLOCK,
        prefill_step=PREFILL_STEP,
        prefix_cache_mb=PREFIX_CACHE_MB,
        warm_up=True,
        memory_limit_gb=None,
        cache_limit_gb=None,
        prefix_cache_explicit=False,
        revision=None,
    ):
        import mlx.core as mx
        from transformers import AutoTokenizer

        if pad_where not in PAD_PLACES:
            raise ValueError(f"pad_where must be one of {PAD_PLACES}")
        self.mode, self.pad_token, self.pad_where = "separate", pad_token, pad_where
        self.adapters = {}
        self.model_name = str(model)
        self.revision = revision  # the conversion's Hub revision (None: the repository's main, or a local directory)
        # the base (decisio.families), from the conversion's config.json model_type unless given; Qwen for any other
        self.family = family or family_of(str(model), revision)
        self.official_tokenizer_sha256 = TOKENIZER_SHA256.get(self.family.key)
        if tokenizer is None:
            self.tokenizer_name, self.tokenizer_revision = self.family.model, self.family.revision
        else:
            self.tokenizer_name, self.tokenizer_revision = split_revision(tokenizer)
        # MLX's memory and cache limits, set before the model is loaded (decisio.serve.mlx_memory); the conversion is
        # fetched first, as `load` would, so that its size is known
        from decisio.serve import mlx_memory

        model_dir = fetch_model(model, revision)
        model_dir = self._check_model_dir(model_dir) or model_dir
        self.memory = mlx_memory.setup(
            mx,
            model_dir,
            self.family,
            prefix_cache_mb,
            prefix_cache_explicit,
            memory_limit_gb,
            cache_limit_gb,
            working_gb=self._working_gb(),
        )
        prefix_cache_mb = self.memory.prefix_cache_mb  # the budget that fits under the limit
        print("MLX MEMORY", mlx_memory.describe(self.memory), flush=True)
        self.model = self._load_model(model_dir)
        mlx_memory.check_after_load(self.memory, mlx_memory.physical_footprint_bytes())
        lm = getattr(self.model, "language_model", self.model)
        self._backbone = lm.model  # returns the final-norm hidden states
        self._head = lm.lm_head if hasattr(lm, "lm_head") else lm.model.embed_tokens.as_linear
        # the model's final-logit softcap where it has one (Gemma 4: 30), applied as mlx-lm applies it
        self.softcap = getattr(lm, "final_logit_softcapping", None)
        self.tok = AutoTokenizer.from_pretrained(self.tokenizer_name, revision=self.tokenizer_revision)
        self.block_size = self.match_unit = int(block_size)
        self.pad_unit = None if not pad_to else (self.block_size if pad_to == "block" else int(pad_to))
        self.prefill_step = int(prefill_step)
        self.prefix_cache = PrefixCache(prefix_cache_mb * 2**20) if prefix_cache_mb else None
        from decisio.serve.combine import FairLock

        self._lock = FairLock()
        # a one-shot tap on the calling thread's next cold prefix feed (`MLXHiddenReadout.capturing`), or none
        self._prefix_tap = threading.local()
        self._mx = mx
        if warm_up:
            self._warm_up()

    # ---- what a subclass changes: the checkpoint's checks, its working set and its loader --------

    def _check_model_dir(self, model_dir):
        """Refuse a conversion this engine cannot serve before anything is loaded (nothing for the text route); the
        directory to load and size the memory limit from, when it is another than `model_dir` (the image route's, with
        the vision weights merged in)."""

    def _working_gb(self):
        """The base's working set above its weights in GB for the memory limit (None: the base's measured one)."""
        return None

    def _load_model(self, model_dir):
        """The loaded model; its own tokenizer is not used (see the module docstring)."""
        from mlx_lm import load

        return load(str(model_dir))[0]

    # ---- the forward pass ------------------------------------------------------------------------

    def _feed(self, ids, cache):
        """Feed `ids` into `cache` in chunks; the final-norm hidden state at the last position."""
        mx = self._mx
        h = None
        for a in range(0, len(ids), self.prefill_step):
            out = self._backbone(mx.array([ids[a : a + self.prefill_step]]), cache=cache)
            h = out[0, -1]
            mx.eval(h, *_cache_arrays(cache))
        return h

    def _score(self, rows, prefix, context=None):
        """[(label log-probabilities float64, hidden state float32)] per row, every row continuing from its first
        `prefix` tokens, which all rows share and which are prefilled once (or taken from the prefix cache); also the
        prefix's time, whether it came from the cache, and the context's read (below).

        `context`: the request's task context boundary (`_prepare_separate`, `ContextBoundary.tokens`), inside the
        prefix. The prefix is then computed in two steps at that fixed split, cached or not: the context's tokens into a
        new cache (its own prefix cache entry, the same for every request of the task), then the rest of the prefix
        into a copy of it; the prefix's entry is kept with its split. So a request of the task computes only its own
        part once the context is cached, and a hit gives exactly the arrays a miss computes. The context's read is
        (whether its entry was cached, ms); (None, 0.0) for a request without a context, or one answered from the
        prefix's entry."""
        mx = self._mx
        self.refuse_over_window(rows)
        if any(ids[:prefix] != rows[0][0][:prefix] for ids, _ in rows):
            raise ValueError("the rows do not share their first `prefix` tokens")
        if any(len(ids) <= prefix for ids, _ in rows):
            raise ValueError("every row needs at least one token after the shared prefix")
        split = int(context) if context and 0 < int(context) < prefix else 0
        context_read = (None, 0.0)
        t0 = time.perf_counter()
        pre = rows[0][0][:prefix]
        cache = self.prefix_cache
        base = cache.get(pre, split) if (prefix and cache is not None) else None
        hit = base is not None
        if not hit:
            if split:
                t1 = time.perf_counter()
                head = cache.get(pre[:split], context=True) if cache is not None else None
                context_hit = head is not None
                if not context_hit:
                    head = self.model.make_cache()
                    self._feed(pre[:split], head)
                    if cache is not None:
                        cache.put(pre[:split], head)
                context_read = (context_hit, (time.perf_counter() - t1) * 1000)
                base = copy_cache(head)
                self._feed(pre[split:], base)
            else:
                base = self.model.make_cache()
                tap = getattr(getattr(self, "_prefix_tap", None), "fn", None)
                if prefix and tap is not None:
                    # the prefix's own forward from an empty cache: the tap keeps what it reads in it (the residual
                    # head's state mean), then feeds it as below
                    self._prefix_tap.fn = None
                    tap(rows[0][0], prefix, lambda: self._feed(pre, base))
                elif prefix:
                    self._feed(pre, base)
            if prefix and cache is not None:
                cache.put(pre, base, split, keep=pre[:split] if split else None)
        prefix_ms = (time.perf_counter() - t0) * 1000
        out = []
        for ids, lab in rows:
            h = self._feed(ids[prefix:], copy_cache(base))
            z = self._head(h[None])[0][mx.array(allowed_ids(lab))]
            if self.softcap is not None:  # elementwise in the logits' dtype, so the labels' values of the capped vector
                z = mx.tanh(z / self.softcap) * self.softcap
            z = np.array(z.astype(mx.float32), dtype=np.float64)
            if is_grouped(lab):  # several forms per label: their probabilities summed
                lp = label_log_softmax(z, lab)
            else:
                lp = z - z.max()
                lp -= np.log(np.exp(lp).sum())
            out.append((lp, np.array(h.astype(mx.float32))))
        return out, prefix_ms, hit, context_read

    # ---- LettersEngine's engine interface --------------------------------------------------------

    def score_prompts(
        self, rows, adapter=None, warm=(), skip_cache=False, mm=None, mm_uuids=None, prefix=None, context=None
    ):
        """Label distributions for fully-built prompts [(token ids, label ids)], as `LettersEngine.score_prompts`.

        `prefix`: the shared prefix length (the request's padded state prefix, as `_prepare_separate` returns it);
        None takes the rows' longest common prefix (none for one row). `context`: the request's task context boundary
        inside the prefix (`_score`), None without one. `warm` and `skip_cache` are accepted for the interface and
        have no effect: the prefix is always prefilled once, per call."""
        if mm:
            raise ValueError("the MLX engine serves the text route only (no image route in this phase)")
        if adapter:
            raise ValueError("the MLX engine serves no adapters")
        t0 = time.perf_counter()
        if prefix is None:
            prefix = 0
            if len(rows) > 1:
                first = rows[0][0]
                while all(len(ids) > prefix + 1 and ids[prefix] == first[prefix] for ids, _ in rows):
                    prefix += 1
        scored, prefix_ms, hit, (context_hit, context_ms) = guarded(self, self._score, rows, prefix, context)
        probs = [np.exp(lp) / np.exp(lp).sum() for lp, _ in scored]
        ctx = {}
        if context:  # the context's own entry: hit, or computed (None: the prefix's entry answered, the context unread)
            ctx = {"context_tokens": int(context), "context_prefix_hit": context_hit, "context_prefix_ms": context_ms}
        return probs, {
            **ctx,
            "warm_ms": 0.0,
            "prefix_ms": prefix_ms,
            "prefix_cache_hit": hit,
            "cached_tokens_mean": float(prefix),
            "engine_timing": [],
            "prompt_tokens_mean": float(np.mean([len(r[0]) for r in rows])) if rows else 0.0,
            "prompt_tokens": prefix + sum(len(r[0]) - prefix for r in rows),
            "engine_prompt_tokens": [len(r[0]) for r in rows],
            "cached_tokens": [prefix] * len(rows),
            "forward_ms": (time.perf_counter() - t0) * 1000,
        }

    def _answer_separate(self, requests, adapter):
        if adapter:
            raise ValueError("the MLX engine serves no adapters")
        results, infos = [], []
        contexts = []  # per request with a task context: its boundary as `_prepare_separate` found it
        for state, questions in requests:
            prepared = self._prepare_separate(state, questions)
            rows, P = prepared
            cb = getattr(prepared, "context", None)
            if cb is not None:
                contexts.append(cb)
            probs, info = self.score_prompts(rows, prefix=P, context=cb.tokens if cb is not None else None)
            results.append(probs)
            infos.append((P, info))
        info = {
            "warm_ms": 0.0,
            "prefix_ms": sum(i["prefix_ms"] for _, i in infos),
            "prefix_cache_hits": sum(bool(i["prefix_cache_hit"]) for _, i in infos),
            "cached_tokens_mean": float(np.mean([c for _, i in infos for c in i["cached_tokens"]])),
            "prompt_tokens": sum(i["prompt_tokens"] for _, i in infos),
            "engine_prompt_tokens": [n for _, i in infos for n in i["engine_prompt_tokens"]],
            "cached_tokens": [c for _, i in infos for c in i["cached_tokens"]],
            "shared_prefix_tokens": infos[0][0] if len(infos) == 1 else [p for p, _ in infos],
            "questions": sum(len(r) for r in results),
        }
        if contexts:  # requests read with a task context: the context's entry, hit or computed, and its time
            read = [i for _, i in infos if "context_tokens" in i]
            info["context_boundary"] = {"unaligned": sum(cb.tokens is None for cb in contexts)}
            if len(contexts) == 1:
                info["context_boundary"]["tokens"] = contexts[0].tokens
                info["context_prefix_hit"] = read[0]["context_prefix_hit"] if read else None
            info["context_prefix_hits"] = sum(i["context_prefix_hit"] is True for i in read)
            info["context_ms"] = sum(i["context_prefix_ms"] for i in read)  # x-decisio-stages
        return results, info

    def _answer_packed(self, requests):
        raise ValueError("the MLX engine serves separate mode only")

    def probe(self):
        """The backbone over a one-token prompt into a new cache (engine_health)."""
        self._feed(self.tok.encode("ok", add_special_tokens=False)[:1], self.model.make_cache())

    def facts(self):
        import json
        import platform
        from importlib.metadata import version

        mx = self._mx
        from decisio.serve import mlx_memory

        config = Path(self.model_name) / "config.json"
        quant = None
        if config.exists():
            q = json.loads(config.read_text()).get("quantization") or {}
            quant = {k: v for k, v in q.items() if not isinstance(v, dict)} or None
        tj = tokenizer_file(self.tokenizer_name, revision=self.tokenizer_revision)
        tok_sha = _sha256(tj) if tj else None
        return {
            "engine": "mlx",
            "base": self.family.key,
            "mlx": version("mlx"),
            "mlx_lm": version("mlx-lm"),
            "device": str(mx.default_device()),
            "machine": platform.machine(),
            "model": self.model_name,
            **({"model_revision": self.revision} if self.revision else {}),
            "quantization": quant,
            "tokenizer": self.tokenizer_name,
            "tokenizer_revision": self.tokenizer_revision,
            "tokenizer_json_sha256": tok_sha,
            "official_tokenizer": tok_sha == self.official_tokenizer_sha256,
            "final_logit_softcap": self.softcap,
            "mode": self.mode,
            "block_size": self.block_size,
            "pad_unit": self.pad_unit,
            "pad_where": self.pad_where if self.pad_unit else None,
            "prefill_step": self.prefill_step,
            "prefix_cache": self.prefix_cache.facts() if self.prefix_cache is not None else None,
            "memory": mlx_memory.facts(mx, self.memory),
            "adapters": [],
        }


class MLXHiddenReadout:
    """The intent head's hidden state on the MLX engine: the final-norm hidden state at the answer position, from the
    same forward that gives the letters (`MLXLettersEngine._score`), so a head is fitted and served on exactly the
    served readout. No second weight copy, no extra request; the engine's lock serialises it with the text route."""

    # the state-span means kept, one per (state's tokens, span start): a question about a state read before costs
    # no extra forward
    STATE_MEANS_KEPT = 4096

    def __init__(self, engine, state_mean_layers=()):
        self.engine, self.tok, self._lock = engine, engine.tok, engine._lock
        self.family = getattr(engine, "family", None)
        self.mode = "hidden (MLX engine, same forward as the letters)"
        self._read = threading.local()  # the calling thread's last read (read_info)
        # `state_mean_layers` (tap numbering: layer L is decoder layer L's output, 0 the embeddings): the layers whose
        # mean over a state's tokens `state_mean_read` gives, as the vLLM tap's state-span read does (the residual
        # head's input). Each is captured in the engine's own forward while a state-mean read runs, and only then.
        self.state_mean_layers = tuple(sorted({int(x) for x in state_mean_layers}))
        layers = engine._backbone.layers
        if any(not 1 <= x <= len(layers) for x in self.state_mean_layers):
            got = list(self.state_mean_layers)
            raise ValueError(f"state-mean layers {got}: this model has layers 1 to {len(layers)}")
        self._sink = None  # {layer: [chunk outputs]} while a state-mean read runs, else None
        self._state_means = OrderedDict()
        for layer in self.state_mean_layers:
            _capture_output(layers[layer - 1], layer, self)

    def _prepare_separate(self, state, questions):
        return self.engine._prepare_separate(state, questions)

    def readout(self, state, questions):
        with self._lock:
            t0 = time.perf_counter()
            prepared = self._prepare_separate(state, questions)
            rows, P = prepared
            # the letters' own split at the task context's boundary, so the hidden state is the same forward's
            C = context_boundary_of(prepared)
            scored, _, _, (_, context_ms) = guarded(self.engine, self.engine._score, rows, P, C)
            self._read.info = {"context_ms": context_ms} if C is not None else None
            self.last_ms = (time.perf_counter() - t0) * 1000
        return scored

    def read_info(self) -> dict | None:
        """The calling thread's last `readout`: `context_ms`, the context's part of the prefix, read or computed, for a
        state read with a task's context (x-decisio-stages); None for one without."""
        return getattr(self._read, "info", None)

    def probe(self):
        """The serving engine's probe: this reader is that engine (engine_health)."""
        self.engine.probe()

    def facts(self):
        return {
            "mode": self.mode,
            "requests_per_question": 0,
            **({"state_mean_layers": list(self.state_mean_layers)} if self.state_mean_layers else {}),
        }

    def state_mean_read(self, state, questions, *, prepared=None):
        """{layer: mean state over the state's tokens} (float32) of the standalone prompt of `questions` about
        `state`, the same span the vLLM tap reads (`TapHidden.state_mean_read`): the state's text inside the row's
        shared prefix (decisio.readout.state_span, its last occurrence), in a forward of the prompt from an empty
        cache up to the span's end (no prefix cache, so every state token is computed). Kept per state's tokens.
        {"error": why} when the engine reads no state-span layers or the span is not found. `prepared`: the
        standalone prompt's rows and shared prefix, when the caller built them."""
        from decisio.readout.state_span import StateSpanError, state_span, state_text_of

        if not self.state_mean_layers:
            return {"error": "the engine was built without state-span layers"}
        with self._lock:
            rows, shared = prepared if prepared is not None else self._prepare_separate(state, questions)
            ids = list(rows[0][0])
            try:
                start, end = state_span(self.tok, ids, state_text_of(state), within=shared, occurrence="last")
            except StateSpanError as e:
                return {"error": str(e)}
            key = (hashlib.sha256(np.asarray(ids[:end], dtype="<i8").tobytes()).digest(), start)
            got = self._state_means.get(key)
            if got is not None:
                self._state_means.move_to_end(key)
                return got
            got = guarded(self.engine, self._span_means, ids[:end], start)
            self._state_means[key] = got
            while len(self._state_means) > self.STATE_MEANS_KEPT:
                self._state_means.popitem(last=False)
            return got

    @contextlib.contextmanager
    def capturing(self, state):
        """Within the block, the calling thread's next engine read of a prompt whose shared prefix is fed from an
        empty cache (a prefix-cache miss of a request without a task context, `MLXLettersEngine._score`) also keeps
        `state`'s layer means, read in that same forward, under the key `state_mean_read` looks them up by. So the
        residual head of a question read alone (a certified task's question, or a request of one question) costs no
        second forward. Nothing is kept when the read is a cache hit, has a context, or the span is not found:
        `state_mean_read` then reads the mean on its own, as before."""
        tap = getattr(self.engine, "_prefix_tap", None)
        if not self.state_mean_layers or tap is None:
            yield
            return
        tap.fn = lambda ids, shared, feed: self._tap_prefix(state, ids, shared, feed)
        try:
            yield
        finally:
            tap.fn = None

    def _tap_prefix(self, state, ids, shared, feed):
        """Feed the prefix (`feed`) with the layers captured, and keep the state span's means from it."""
        from decisio.readout.state_span import StateSpanError, state_span, state_text_of

        ids = list(ids)
        try:
            start, end = state_span(self.tok, ids, state_text_of(state), within=shared, occurrence="last")
        except StateSpanError:
            return feed()
        key = (hashlib.sha256(np.asarray(ids[:end], dtype="<i8").tobytes()).digest(), start)
        if key in self._state_means:
            return feed()
        self._sink = {}
        try:
            out = feed()
            got = self._sink
        finally:
            self._sink = None
        means = self._means_of(got, start, end, shared)
        self._state_means[key] = means
        while len(self._state_means) > self.STATE_MEANS_KEPT:
            self._state_means.popitem(last=False)
        return out

    def _means_of(self, got, start, end, n):
        """{layer: float32 mean of positions start..end} from the captured outputs of an `n`-token forward."""
        mx = self.engine._mx
        means = {}
        for layer in self.state_mean_layers:
            h = mx.concatenate(got[layer], axis=1)[0]
            if h.shape[0] != n:
                raise RuntimeError(f"layer {layer} saw {h.shape[0]} positions of a {n}-token prompt")
            m = h[start:end].astype(mx.float32).mean(axis=0)
            mx.eval(m)
            means[layer] = np.array(m, dtype=np.float32)
        return means

    def _span_means(self, ids, start):
        """{layer: float32 mean of positions start..len(ids)} from one forward of `ids` into an empty cache."""
        mx = self.engine._mx
        self._sink = {}
        try:
            self.engine._feed(ids, self.engine.model.make_cache())
            got = self._sink
        finally:
            self._sink = None
        means = self._means_of(got, start, len(ids), len(ids))
        mx.clear_cache()
        return means


def _capture_output(module, layer, owner):
    """Make the decoder layer `module` hand its output (the hidden state, its first return value when it returns
    several) to `owner._sink[layer]` while `owner._sink` is set; it computes and returns exactly as before. The
    instance's class is swapped for a subclass, so the model's parameter tree is unchanged."""
    base = type(module)

    def __call__(self, *args, **kwargs):
        out = base.__call__(self, *args, **kwargs)
        sink = owner._sink
        if sink is not None:
            sink.setdefault(layer, []).append(out[0] if isinstance(out, tuple) else out)
        return out

    module.__class__ = type(base.__name__, (base,), {"__call__": __call__, "__module__": base.__module__})
