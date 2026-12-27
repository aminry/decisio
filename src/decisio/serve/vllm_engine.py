# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""Letters-readout serving on vLLM: one state, many typed questions, a probability distribution per
question, on vLLM's kernels.

Prompts are byte-identical to evaluation: each question is `readout.letters_prompt` in chat format
(`readout.chat_wrap(..., "chat")`), and the answer is the softmax over the question's label tokens at the
prompt's last position.

Two modes.

separate (default): one engine request per question, the state shared through vLLM's prefix cache.
    The shared prefix is found in token space from the state alone (state_prefix: text-space splits
    change the tokens at the boundary, and a split taken from the questions would move with them). On this
    hybrid, vLLM stores the Gated DeltaNet state only at block boundaries (or, with
    `prefix_match_unit`, at unit boundaries), so a prefix that ends mid-block is re-prefilled by every
    question. `pad_to` inserts pad tokens at the split so the shared prefix ends on a boundary; that
    changes the prompt, and what it does to accuracy is measured, not assumed. For a
    request with more than one question the prefix is prefilled once by a warm-up request of P+1
    tokens, which registers the state at P, before the questions are submitted. A state read with its task's
    context aligns the context's end instead, the same on every request of the task, and registers that boundary once
    per context (`_prepare_separate`, `_answer_separate`). Labels are read by
    restricting the single generated token to the label tokens (`allowed_token_ids`) with
    `logprobs_mode="processed_logprobs"`: the K returned log-probabilities are then exactly the
    log-softmax over the label logits. Isolation is structural: every question is its own sequence.
    LoRA adapters are served here (vLLM LoRA; decisio.serve.adapters maps an adapter's tensor names to the layout the
    served class needs).

packed: questions are packed into one prompt as consecutive chat turns, each turn's assistant reply
    left at "Answer:", and the label logits are read at every turn's last position in one prefill,
    through vLLM's pooling runner with a classifier built from the output layer's label rows
    (`convert="classify"`, `classifier_from_token`, token-level pooling). The first question of a pack
    is byte-identical to its separate prompt; later ones see the earlier questions (not their
    answers), so isolation is not structural and must be measured. Packs are capped in questions and
    tokens; the state is repeated in each pack (the pooling runner has no prefix cache on hybrids).

    from decisio.serve.vllm_engine import LettersEngine
    eng = LettersEngine(os.environ["DECISIO_MODEL"], mode="separate", pad_to="block", engine_kw=...)
    out = eng.answer(state, [{"kind": "noul", "instructions": "Is this urgent?"}, ...])

    python -m decisio.serve.vllm_engine --model $DECISIO_MODEL --port 8000
    (the served default: the official checkpoint under decisio's hidden-readout class, front padding to the block,
    detokenize=False, DeepGEMM off, CUDA graphs captured up to 4,096 tokens; on vLLM 0.30.0, optionally with the
    suffix-staging patch series of patches/ and VLLM_SUFFIX_STAGING=1)
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import sys
import threading
import time
from collections import OrderedDict
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np

from decisio.readout.letters import (  # noqa: E402
    CONTEXT_SEP,
    DECLARED_KEY,
    DEFAULT_FORMAT,
    LETTERS_INSTRUCTION,
    QUESTIONS_HEAD,
    READ_AGAIN,
    PromptFormat,
    allowed_ids,
    chat_turn,
    fmt_state,
    header_instructions,
    is_grouped,
    label_groups,
    label_logprobs,
    label_token_ids,
    layout_header,
    letter_labels,
    question_body,
)


def options_listing(tok, options):
    """The listing a state carries when its questions use `options_in_state`."""
    labs = letter_labels(tok, len(options))
    return "Options:\n" + "\n".join(f"{lab}. {o}" for lab, o in zip(labs, options))


from decisio import flavors  # noqa: E402
from decisio.names import SERVED_NAME, task_fingerprint  # noqa: E402
from decisio.serve import (  # noqa: E402
    adapter_temperatures,
    batch_invariant,
    compile_pin,
    engine_stream,
    header_limit,
    header_questions,
    layout,
    precision_casts,
    task_backends,
)
from decisio.serve import calculator_serving as calcs  # noqa: E402
from decisio.serve import over_limit as over  # noqa: E402
from decisio.serve.adapters import identity as adapter_identity  # noqa: E402
from decisio.serve.adapters import prepare as prepare_adapters  # noqa: E402
from decisio.serve.boundary import AfterResponse, Registrar, close_ticket, current_ticket, open_ticket  # noqa: E402
from decisio.serve.combine import MAX_REQUESTS, Combiner, FairLock, Waiting, reads_serial  # noqa: E402
from decisio.serve.combine import MODES as CONCURRENCY_MODES  # noqa: E402
from decisio.serve.context import FLOOR, AutoContext  # noqa: E402
from decisio.serve.engine_health import EngineDead, EngineHealth, InFlight, client_error, guarded  # noqa: E402
from decisio.serve.temperature import SERVED_CHOICE_TEMPERATURE  # noqa: E402
from decisio.serve.tokenizer_lock import SerialTokenizer  # noqa: E402
from decisio.vllm_plugin.worker import QUALNAME as WORKER_EXTENSION  # noqa: E402

SERVED_ENGINE = {"compilation_config": {"max_cudagraph_capture_size": 4096}}


def reap_children(grace_s: float = 10.0) -> int:
    """Stop every process this one started (vLLM's engine cores, compile workers) and wait for them: SIGTERM, then
    SIGKILL for those still running after `grace_s` (0: SIGKILL at once). Returns how many there were."""
    try:
        import psutil

        kids = psutil.Process().children(recursive=True)
        for k in kids:
            (k.terminate if grace_s > 0 else k.kill)()
        _, alive = psutil.wait_procs(kids, timeout=grace_s if grace_s > 0 else 10)
        for k in alive:
            k.kill()
        psutil.wait_procs(alive, timeout=10)
        return len(kids)
    except Exception:
        return 0


def run_or_die(main):
    """Run main(); on an exception print it and exit hard. A raised exception otherwise leaves the
    process waiting on vLLM's engine subprocess with the GPU held (seen: a crashed gate hung for
    ten minutes at 88 GB until killed by PID). On a normal return (a server stopped by SIGTERM or SIGINT) the
    processes it started are stopped too: an engine in a process of its own (--engine-process separate, the
    default with --image-model and --one-engine) otherwise outlives the server, with its share of the
    card and the --tasks-dir lock (seen: two engine cores holding 89 GB after the server had exited)."""
    import os
    import traceback

    from decisio.serve.mlx_memory import MemoryRefused

    try:
        out = main()
    except BaseException as e:
        if isinstance(e, MemoryRefused):  # a refusal to start, with its numbers: no traceback to read through
            print(f"decisio: {e}", file=sys.stderr)
        else:
            traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        # os._exit alone orphans vLLM's engine-core child with the GPU held (seen: 88 GB after a crash)
        reap_children(0)
        os._exit(1)
    reap_children()
    return out


PAD_PLACES = ("between", "front", "user")
USER_HEAD = "<|im_start|>user\n"


def pad_prompt(ids, n, k, token, where, head_len):
    """Insert k pad tokens so a prompt whose shared prefix is ids[:n] gets a prefix of n + k tokens.

    between: after the state's blank line, before the question (the first placement; it moved 9.4% of
             top answers against the unpadded prompt).
    front:   at position 0, before the chat template: a fixed-length preamble sized so the state ends
             on a block boundary.
    user:    at the start of the user turn, just before the state.
    The prefix length (and so the cache hit) is the same in all three; only what the model reads differs.
    """
    if not k:
        return ids
    at = {"between": n, "front": 0, "user": head_len}[where]
    return ids[:at] + [token] * k + ids[at:]


TURN_SEP = "<|im_end|>\n"  # closes an assistant turn left at "Answer:" (packed mode)
PAD_TOKEN = 198  # "\n"


@dataclass(frozen=True)
class ContextBoundary:
    """Where a request's task context ends in its rows (`LettersEngine._prepare_separate`).

    `tokens`: the rows' first tokens up to and including the context's blank line, pad tokens before it included; the
    same on every request of the task under one layout, so an engine keeps them in its prefix cache once (None: not
    found). `fallback`: why it was not found, and the request was built as one without the boundary would be:
    "merge", the state's first characters merged with the context's blank line (a state that starts with whitespace);
    "template", the row does not start with the template's head and the context's own tokens (a chat template that
    trims or rewrites the start of the content)."""

    tokens: int | None
    fallback: str | None = None


class PreparedRows(tuple):
    """`_prepare_separate`'s (rows, shared prefix length), unpacked as a pair, and the request's `context` boundary
    (`ContextBoundary`; None for a request without a task context)."""

    def __new__(cls, rows, shared, context: ContextBoundary | None = None):
        out = super().__new__(cls, (rows, shared))
        out.context = context
        return out

    def __reduce__(self):  # copied and pickled with its boundary
        return (PreparedRows, (self[0], self[1], self.context))


def context_boundary_facts(entries) -> dict:
    """The context boundaries of an engine call's requests that had a context (per request: `tokens`, None where it was
    not found, and its `registered`, `found`, `deferred` and `unaligned` counts): the counts summed, and the boundary's
    tokens when there is one request."""
    out = {k: sum(e[k] for e in entries) for k in ("registered", "found", "deferred", "unaligned")}
    if len(entries) == 1:
        out["tokens"] = entries[0]["tokens"]
    return out


def context_boundary_of(prepared) -> int | None:
    """The context boundary's token count of a `_prepare_separate` result, or None (no context, not found, or an engine
    whose builder says nothing of it)."""
    cb = getattr(prepared, "context", None)
    return cb.tokens if cb is not None else None


class ContextRegistrations:
    """The task-context boundaries of one engine call's requests (docs/tasks.md, "The context in the prefix cache"): a
    context's boundary is registered once per context and adapter, with a warm-up of its tokens and one more, sent in an
    engine call of its own ahead of the call's reads (`--register-boundary before`, or a registration pending but not
    yet due) or kept pending until the response is out (`after`), through the engine's registry and registrar as a
    state's boundary. Used by `LettersEngine._answer_separate` and by the intent head's read on the serving engine
    (decisio.serve.hidden_engine.SingleEngineHidden), so both read the context from the cache the same way.

    That is on a base that registers a state's boundary (the Gemma bases: vLLM keeps only a finished request's latest
    checkpoint, inside its question) and on one that pads to the block (the Qwen base: a request's latest checkpoint is
    the last block boundary of its row, inside the state once the state and question pass a block, so the context's
    aligned end is kept only by its own warm-up); elsewhere vLLM's prefix cache keeps the context's blocks as it keeps
    any. An engine without a cache hit unit or a prefix cache (the CPU stand-in, a test double) registers nothing."""

    def __init__(self, engine, adapter):
        self.engine, self.adapter = engine, adapter
        family = getattr(engine, "family", None)
        self.hit = getattr(engine, "cache_hit_unit", None)
        mode = getattr(engine, "register_boundary", "after")
        self.after = mode == "after"
        self.on = bool(
            self.hit
            and mode != "off"
            and getattr(engine, "prefix_caching", True)
            and (getattr(family, "register_state_boundary", False) or getattr(engine, "pad_unit", None))
        )
        self.warm = []  # the warm-ups sent ahead of the call's reads
        self.registering = []  # (key) of the boundaries those warm-ups register
        self.checking = []  # (key, request, whole hit units) of the boundaries found registered
        self.deferring = []  # (key, warm-up, request) of the boundaries registered after the response
        self.each = []  # per request: its boundary and counts, None for a request without a context
        self._warmed = set()  # the keys of this call's warm-ups (two requests of one context send one)

    def add(self, prepared, k):
        """Request `k`'s context boundary (`prepared`: its `_prepare_separate` result, `PreparedRows`): its facts
        (`tokens`, and its `registered`, `found`, `deferred` and `unaligned` counts), or None without a context."""
        cb = getattr(prepared, "context", None)
        if cb is None:
            self.each.append(None)
            return None
        ce = {"tokens": cb.tokens, "registered": 0, "found": 0, "deferred": 0, "unaligned": 0}
        if cb.tokens is None:  # built as without a context (`ContextBoundary.fallback`)
            ce["unaligned"] = 1
        elif self.on and cb.tokens >= self.hit:
            C, eng = cb.tokens, self.engine
            row = prepared[0][0][0]
            key = eng._boundary_key(row[:C], self.adapter)
            if key in self._warmed:  # another request of this call sends the context's warm-up first
                self.registering.append(key)
                ce["registered"] += 1
            elif key in eng._boundaries:
                eng._boundaries.move_to_end(key)
                self.checking.append((key, k, (C // self.hit) * self.hit))
                ce["found"] += 1
            elif self.after and not eng.registrar.take(key):
                self.deferring.append((key, row[: C + 1], k))
                ce["deferred"] += 1
            else:
                self.warm.append(row[: C + 1])
                self._warmed.add(key)
                self.registering.append(key)
                ce["registered"] += 1
        self.each.append(ce)
        return ce

    def send(self) -> float:
        """The warm-ups, in an engine call of their own, so the call's reads find their contexts cached; ms."""
        return self.engine.send_warm(self.warm, self.adapter) if self.warm else 0.0

    def settle(self, first_cached, tickets=None) -> None:
        """After the call's reads (the engine's lock held). A context found registered is checked on the first engine
        read of its request that starts from the context's boundary, `first_cached(k)`: the tokens that read took from
        the prefix cache (None when the engine did not say). That is the state's warm-up when the request sent one, not
        its question, which reads the context through the warm-up's own checkpoint whether the context was cached or
        not. Fewer than the context's whole hit units means it was evicted, and the next request of the task registers
        it again. The warm-ups sent are remembered; the deferred ones are kept pending, due when request k's ticket is
        released (`tickets[k]`; None: the calling thread's)."""
        eng = self.engine
        for key, k, whole in self.checking:
            c = first_cached(k)
            if c is not None and c < whole:
                eng._boundaries.pop(key, None)
        if self.registering:
            eng.boundaries_registered(self.registering)
        for key, w, k in self.deferring:
            eng.registrar.defer(key, w, self.adapter, ticket=None if tickets is None else tickets[k])

    def facts(self) -> dict | None:
        """The call's context facts (`context_boundary_facts` over its requests with a context), None without one."""
        entries = [ce for ce in self.each if ce is not None]
        return context_boundary_facts(entries) if entries else None


def counted_tokens(tok, fmt, state, questions, header_lines=None) -> dict:
    """The request read once in counted input tokens, the unit of usage.input_tokens: the header (under the header
    layout), the state, and each question's own text, each tokenized alone (no chat template, no system turn).
    `header_lines`: how many of the questions' instruction lines the header lists (None: all; 0: no header, the plain
    layout's row; header_limit). {"header": n, "state": n, "asked": [n per question], "total": n}."""
    enc = lambda text: len(tok.encode(text, add_special_tokens=False))  # noqa: E731
    head = 0
    if fmt.layout == "header" and header_lines != 0:
        head = enc(layout_header(header_instructions(questions)[:header_lines]))
    state_n = enc(fmt_state(state))
    asked = [enc(question_text(tok, q, fmt)[0]) for q in questions]
    return {"header": head, "state": state_n, "asked": asked, "total": head + state_n + sum(asked)}


def state_prefix(tok, body, fmt=DEFAULT_FORMAT):
    """The tokens every question about this state starts with, found from the state alone.

    Qwen's pre-tokenizer merges trailing punctuation with the blank line after it (".\n\n" is one
    token), so the state's end is not a token boundary. Two prompts that differ only in the first
    letter of the question share exactly the tokens up to the question; a question's own first
    character never merges back into them unless it is whitespace, which _prepare_separate checks.
    Depending on the state alone matters: a split computed from the request's questions (their longest
    common prefix) would move with the question mix, and so would any padding inserted there.
    """
    a = tok.encode(user_turn(tok, f"{body}\n\nA", fmt), add_special_tokens=False)
    b = tok.encode(user_turn(tok, f"{body}\n\nB", fmt), add_special_tokens=False)
    n = 0
    while a[n] == b[n]:
        n += 1
    return n, a[:n]


def question_text(tok, q, fmt=DEFAULT_FORMAT):
    """A question's own text (no state), as the prompt format renders it after the state (question_body; under the
    default format exactly what letters_prompt writes), and its labels.

    `options_in_state`: the option listing ("Options:\nA. ...", options_listing) is already in the state,
    so the question is its instruction alone; the labels are the same letters (the shared option
    listing layout)."""
    kind = q.get("kind", "choice")
    if q.get("options_in_state"):
        labs = letter_labels(tok, len(q["options"]))
        return f"{q['instructions']}\n{LETTERS_INSTRUCTION}", [" " + x for x in labs], list(q["options"])
    options = ["yes", "no"] if kind == "noul" else list(q["options"])
    text, cands = question_body(tok, kind, q["instructions"], options, fmt)
    if kind == "noul" and q.get("noul_order") == "no_yes":
        # two-order mode's second yes/no branch (systemone.py, after Reflex): the answers named the other way round;
        # the labels and their order are unchanged, so the distribution stays [P(yes), P(no)]
        for said, swapped in NOUL_SWAPS:
            if text.endswith(said):
                text = text[: -len(said)] + swapped
                break
        else:
            raise AssertionError("the yes/no prompt changed; update the second branch")
    return text, cands, options


# the yes/no answer line of each prompt tail, and the same line with the answers named the other way round
NOUL_SWAPS = (
    ("\nAnswer yes or no.", "\nAnswer no or yes."),
    ("\n\nAnswer with yes or no, and nothing else:", "\n\nAnswer with no or yes, and nothing else:"),
)


def user_turn(tok, content, fmt=DEFAULT_FORMAT):
    """One question's chat prompt (decisio.readout.letters.chat_turn); under the default format exactly as evaluation
    renders a letters prompt (thinking disabled, "Answer:")."""
    return chat_turn(tok, content, fmt)


_COMBINER_LOCK = threading.Lock()
_PREPARED_ANSWER = ContextVar("_PREPARED_ANSWER", default=None)


class LettersEngine:
    # whether a read from the prefix cache gives the bits of the same read computed (a task's question list,
    # `"header_questions"`, is served only where it does: its certified questions must be served as certified); on
    # vLLM, without batch-invariant kernels, a cache hit can move the last digits (docs/running.md, "Batch invariance")
    cache_hit_exact = False
    # the served defaults (--pad-policy, --multi-question); the server sets both from its flags
    pad_policy = "always"
    multi_question = "sequential"
    # where a single question's state boundary is registered on a base that registers it (--register-boundary):
    # after, once the response is out (decisio.serve.boundary); before, ahead of the question, as 0.8.1 did; off, never
    # (a later question about the state reads it again, as before 0.8.1)
    register_boundary = "after"
    # the server's EngineHealth (decisio.serve.engine_health), shared with the other engines; None in library use
    health = None
    context_window = None  # the window an engine without vLLM's configuration answers within (MLX, HF): --max-model-len
    over_limit_tokens = (
        None  # --over-limit-tokens: the prompt ceiling a truncating server cuts to, where it is not the context
    )
    # --header-limit as (mode, cap): the header lists only the questions that fit the context (serve.header_limit)
    header_limit_setting = (header_limit.AUTO, None)

    @property
    def fmt(self):
        """The prompt format (decisio.readout.letters.PromptFormat) every row is built with: the server's, set from its
        flags, under the layout a request or a registration asked for (decisio.serve.layout.using)."""
        return layout.applied(self.__dict__.get("_fmt", DEFAULT_FORMAT))

    @fmt.setter
    def fmt(self, value):
        self.__dict__["_fmt"] = value

    def __init__(
        self,
        model,
        mode="separate",
        pad_to=None,
        pad_token=PAD_TOKEN,
        pad_where="between",
        adapters=None,
        max_labels=77,
        pack=16,
        max_pack_tokens=16384,
        max_model_len=32768,
        max_num_seqs=256,
        gpu_memory_utilization=0.90,
        engine_kw=None,
        fmt=None,
        family=None,
        revision=None,
        kv_cache_dtype=None,
        context_source=None,
    ):
        from vllm import LLM

        # an AutoContext as the length is the largest that fits this card, up to the base's ceiling
        # (decisio.serve.context); a length in --engine's JSON takes precedence, as every keyword there does
        auto = max_model_len if isinstance(max_model_len, AutoContext) else None
        if auto is not None and "max_model_len" in (engine_kw or {}):
            max_model_len, auto, context_source = int(engine_kw["max_model_len"]), None, "set by --engine"
        self.context_source = None if auto is not None else (context_source or f"{int(max_model_len):,}")

        from decisio.families import family_of, read_config

        # where the engine runs (--engine-process), as vLLM will read it when the LLM below is built
        self.engine_process = "in" if os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0" else "separate"
        self.family = family or family_of(model, revision)
        self.register_boundary = resolve_register_boundary(self.family, None)
        self.model_name, self.revision = model, revision
        self.fmt = fmt or DEFAULT_FORMAT
        if mode == "packed" and not self.fmt.is_default():
            raise ValueError("packed mode reads the compact layout only (PromptFormat())")
        self.mode, self.pad_token, self.pack, self.max_pack_tokens = mode, pad_token, pack, max_pack_tokens
        if pad_where not in PAD_PLACES:
            raise ValueError(f"pad_where must be one of {PAD_PLACES}")
        self.pad_where = pad_where
        self.adapters = {}
        kw = dict(
            model=model,
            max_model_len=-1 if auto is not None else max_model_len,  # -1: vLLM fits the longest single request
            max_num_seqs=max_num_seqs,
            gpu_memory_utilization=gpu_memory_utilization,
            limit_mm_per_prompt=dict(self.family.limit_mm),
            worker_extension_cls=WORKER_EXTENSION,
            # the base's precision on load (the 31B: FP8); --engine's own "quantization" overrides it
            **({"quantization": self.family.quantization} if self.family.quantization else {}),
            **({"kv_cache_dtype": kv_cache_dtype} if kv_cache_dtype else {}),  # --kv-cache-dtype fp8
            **({"revision": revision, "tokenizer_revision": revision} if revision else {}),
        )
        if mode == "separate":
            # several forms per label (--label-variants summed) read up to 4 x 255 ids per question
            max_lp = 256 if self.fmt.variants == "single" else 1024
            kw.update(enable_prefix_caching=True, max_logprobs=max_lp, logprobs_mode="processed_logprobs")
            if adapters:
                kw.update(enable_lora=True, max_loras=len(adapters), max_lora_rank=64)
        elif mode == "packed":
            from transformers import AutoTokenizer
            from vllm.config import PoolerConfig

            t = AutoTokenizer.from_pretrained(model, revision=revision)
            self.label_ids = sorted(
                set(label_token_ids(t, [" yes", " no"] + [" " + c for c in letter_labels(t, max_labels)]))
            )
            kw.update(
                runner="pooling",
                convert="classify",
                hf_overrides={
                    "text_config": {
                        "classifier_from_token": t.convert_ids_to_tokens(self.label_ids),
                        "method": "no_post_processing",
                    }
                },
                pooler_config=PoolerConfig(
                    task="token_classify", seq_pooling_type="LAST", tok_pooling_type="ALL", use_activation=False
                ),
            )
            self.column = {tid: c for c, tid in enumerate(self.label_ids)}
        else:
            raise ValueError(f"unknown mode {mode!r}")
        kw.update(engine_kw or {})
        if self.family.key == "qwen3.8-27b" and kw["gpu_memory_utilization"] <= 0.49:
            # At the measured shared-card allocation (0.47 text, 0.49 image), vLLM had only 245 Mamba
            # cache blocks. 128 sequences fitted, with exact cold repeats and raw-read parity.
            if "max_num_seqs" in (engine_kw or {}) and kw["max_num_seqs"] > 128:
                raise ValueError(
                    'qwen3.8-27b at this GPU share needs --engine JSON with "max_num_seqs": 128 or less '
                    "(Mamba cache blocks)"
                )
            kw["max_num_seqs"] = min(kw["max_num_seqs"], 128)
        # the adapters' names are checked, and mapped to the served class's layout, before the engine is built: a
        # refusal costs seconds, not the minutes of loading the weights
        self.adapter_paths, self.adapter_names, self.adapter_identity = {}, {}, {}
        if adapters:
            self.adapter_identity = {name: adapter_identity(folder) for name, folder in adapters.items()}
            overrides = (engine_kw or {}).get("hf_overrides") or {}
            arch = overrides.get("architectures")
            arch = "ForCausalLM" if arch else (read_config(model, revision).get("architectures") or [""])[0]
            self.adapter_paths, self.adapter_names = prepare_adapters(adapters, arch)
        # decisio's hidden-readout class writes the hidden state into reserved logit columns on every row; a request
        # that may sample any token must not see them (think(), `hidden.columns_off`): the engine runs in this process
        archs = ((kw.get("hf_overrides") or {}).get("architectures")) or []
        self.hidden_class = any("HiddenReadout" in str(a) for a in archs)
        self.llm = LLM(**kw)
        if auto is not None:
            self._settle_context(auto)
        self._stream = (
            engine_stream.capture()
        )  # the stream the engine was built and warmed up on (decisio.serve.engine_stream)
        # one caller at a time: vLLM's tokenizer pool deep-copies the whole tokenizer for a concurrent caller
        self.tok = SerialTokenizer(self.llm.get_tokenizer())
        cfg = self.llm.llm_engine.vllm_config.cache_config
        self.block_size = cfg.block_size
        # whether vLLM keeps a prefix cache (decisio turns it on in separate mode; `--engine` may turn it off): a
        # warm-up registers a state only in that cache, so without it send_warm sends nothing
        self.prefix_caching = bool(getattr(cfg, "enable_prefix_caching", True))
        self.match_unit = getattr(cfg, "prefix_match_unit", None) or self.block_size
        # what /health reports of the prefix cache (padding keeps match_unit): vLLM's hit unit, the least common
        # multiple of its KV cache groups' block sizes (64 on Gemma 4, whose groups are 16 and 64), and its hash step
        sizes = self.llm.collective_rpc("decisio_kv_block_sizes")[0]
        self.cache_hit_unit, self.hash_unit = sizes or (None, None)
        self.pad_unit = None if not pad_to else (self.block_size if pad_to == "block" else int(pad_to))
        if adapters:
            from vllm.lora.request import LoRARequest

            for i, (name, path) in enumerate(self.adapter_paths.items(), start=1):
                self.adapters[name] = LoRARequest(name, i, str(path))
        self._lock = FairLock()  # one request at a time through the engine, first come first served
        self._warm_up()

    def _settle_context(self, auto):
        """The length vLLM fitted (its profile of this card, the KV memory it reports, the longest single request that
        fits, up to the model's own maximum) becomes the largest clean step of it, up to the base's ceiling. A length
        below the fit is enforced by lowering the engine's own limit, so a longer prompt is refused (422) as at any
        other length. Raises ContextDoesNotFit when 32,768 does not fit, which is a failed start as before."""
        model_config = self.llm.llm_engine.vllm_config.model_config
        fit = int(model_config.max_model_len)
        chosen = auto.choose(fit)
        if chosen < fit:
            model_config.max_model_len = chosen
        self.context_source = auto.describe(chosen, fit)
        print(f"CONTEXT {chosen:,} tokens ({self.context_source}; vLLM's fit {fit:,})", flush=True)

    def _warm_up(self):
        """Serve two throwaway requests before any real one. On the H200 the first requests after start-up
        ran on kernels still being JIT-compiled and answered differently from later identical requests
        (answers moved by 5.7e-2 between the first and a later identical request; bit-exact once warm), so no
        caller should ever get a first-request answer. Every loaded adapter too: its LoRA MoE kernel is
        JIT-compiled on the adapter's own first request (`_fused_moe_lora_one_shot_kernel`)."""
        q = [{"kind": "noul", "instructions": "Is this a warm-up request?"}]
        state = "Warm-up. " * 40
        for _ in range(2):
            if self.mode == "separate":
                for adapter in [None, *self.adapters]:
                    self.score_prompts(self._prepare_separate(state, q)[0], adapter)
            else:
                self.score_packed(
                    [[(f"{state}\n\n{question_text(self.tok, q[0])[0]}", label_token_ids(self.tok, [" yes", " no"]))]]
                )

    def probe_ids(self):
        """The probe's prompt (decisio.serve.engine_health): one token."""
        return self.tok.encode("ok", add_special_tokens=False)[:1]

    def bind_stream(self):
        """Put the calling thread on the stream the engine was built on (engine_stream); `engine_health.guarded` and the
        probe call it, so that no thread asks vLLM for a resource under a stream the warm-up never used."""
        engine_stream.bind(getattr(self, "_stream", None))

    def probe(self):
        """The smallest call this engine serves, to tell a failed request from a dead engine (engine_health): one
        forward pass over a one-token prompt, as the warm-up's call (a pooling request in packed mode). Prompts shorter
        than a cache block leave the prefix cache as it was."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        self.bind_stream()

        prompt = [TokensPrompt(prompt_token_ids=self.probe_ids())]
        if self.mode == "packed":
            self.llm.encode(prompt, pooling_task="token_classify", use_tqdm=False)
        else:
            self.llm.generate(prompt, SamplingParams(max_tokens=1, temperature=0.0, detokenize=False), use_tqdm=False)

    def prompt_limit(self) -> int | None:
        """The longest prompt in tokens the engine answers (decisio.serve.over_limit): `--over-limit-tokens` where
        given, else the served context less the one generated token. An engine without vLLM's configuration (the MLX
        and HF builds) answers within `context_window` (`--max-model-len`, 32,768 by default), so that a prompt far
        over the window is refused before any model work instead of being fed until memory runs out; None only where
        no window is set."""
        if self.over_limit_tokens:
            return int(self.over_limit_tokens)
        llm = getattr(self, "llm", None)
        config = getattr(getattr(llm, "llm_engine", None), "vllm_config", None)
        if config is not None:
            return int(config.model_config.max_model_len) - 1
        return int(self.context_window) - 1 if self.context_window else None

    def refuse_over_window(self, rows) -> None:
        """The catch-all of the engines that have no ceiling of their own (the MLX and HF builds, `context_window`):
        refused (`over_limit.OverLimit`, a 422) before any forward pass when a row of `rows` [(token ids, labels)] is
        over `prompt_limit()`, with the tokens of the longest row and the ceiling. Every path that scores rows calls
        it (`/v1/systemone`, `/v1/answer`, a registration's reads, the hidden readout), so no route reaches the model
        with a prompt far over the window. vLLM refuses by itself (`engine_health.client_error`)."""
        if self.over_limit_tokens is None and self.context_window is None:
            return
        llm = getattr(self, "llm", None)
        if getattr(getattr(llm, "llm_engine", None), "vllm_config", None) is not None:
            return
        limit = self.prompt_limit()
        longest = max((len(ids) for ids, _ in rows), default=0)
        if limit is not None and longest > limit:
            raise over.OverLimit(
                f"the rendered prompt is {longest:,} tokens, over the {limit:,} the server answers; shorten the state "
                'or the question, send "over_limit": "truncate", or start the server with a longer --max-model-len '
                "or --over-limit-tokens"
            )

    def facts(self):
        import torch
        import vllm

        c = self.llm.llm_engine.vllm_config
        return {
            "vllm": vllm.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "dtype": str(c.model_config.dtype),
            "engine_process": self.engine_process,
            "mode": self.mode,
            "block_size": self.block_size,
            "match_unit": self.match_unit,
            "cache_hit_unit": self.cache_hit_unit,
            "hash_unit": self.hash_unit,
            # a single question registers its state's boundary for the next question (decisio.families)
            "registers_state_boundary": facts_register_boundary(self) in ("after", "before"),
            "register_boundary": facts_register_boundary(self),
            **({"repository": self.repository} if getattr(self, "repository", None) else {}),
            "pad_unit": self.pad_unit,
            "pad_where": self.pad_where if self.pad_unit else None,
            "quantization": str(c.model_config.quantization),
            "kv_cache_dtype": str(c.cache_config.cache_dtype),
            "max_model_len": int(c.model_config.max_model_len),
            "max_model_len_source": self.context_source,
            "max_model_len_ceiling": getattr(self.family, "context_ceiling", None),
            "mamba_ssm_cache_dtype": str(c.cache_config.mamba_ssm_cache_dtype),
            "adapters": sorted(self.adapters),
            **({"adapter_identity": self.adapter_identity} if self.adapter_identity else {}),
            **({"adapter_names": self.adapter_names} if self.adapter_names else {}),
            "VLLM_USE_DEEP_GEMM": os.environ.get("VLLM_USE_DEEP_GEMM", "unset"),
            "prompt_format": self.fmt.facts(),
            "base": self.family.key,
            "attention_backend": str(getattr(getattr(c, "attention_config", None), "backend", None)),
        }

    # ---- the request API ------------------------------------------------------------------------

    def answer(self, state, questions, adapter=None):
        """One distribution per question (numpy arrays, in option order), plus timing and cache facts.

        A yes/no question may carry `"derive": {"from": i, "option": o}` to be answered from Choice
        question i's distribution (P(yes) = P(o)): exact agreement by construction.
        """
        probs, info = self.answer_many([(state, questions)], adapter)
        return probs[0], info

    def answer_with_prepared(self, state, question, adapter=None):
        """Answer a single question and return its prepared row when built on the calling thread."""
        rows = []
        token = _PREPARED_ANSWER.set(rows)
        try:
            probs, info = self.answer(state, [question], adapter)
        finally:
            _PREPARED_ANSWER.reset(token)
        return probs, info, rows[0] if rows else None

    def answer_many(self, requests, adapter=None):
        """Several independent requests [(state, questions)] through the engine together: every
        request's state is prefilled in one batch, then every question. What a loaded server does with
        concurrent requests, so its throughput is what the cost per token is computed from."""
        if getattr(self, "mode", "separate") == "packed" and self.fmt.layout != "plain":
            raise layout.LayoutRefused(
                'packed mode reads the plain layout only: send the request without "layout": "header", or serve it '
                "from a server in separate mode"
            )
        todo, derived = [], []
        for _, questions in requests:
            derived.append({i: q["derive"] for i, q in enumerate(questions) if q.get("derive")})
            todo.append([i for i in range(len(questions)) if i not in derived[-1]])
        if self.health is not None:
            self.health.check()  # refused at once when the engine is dead, before any work or the lock
        # the boundary registrations this call defers become due when the server has sent its response, or, without a
        # server, when this call returns (decisio.serve.boundary)
        own = current_ticket() is None
        if own:
            ticket, token = open_ticket()
        registrar = self.__dict__.get("_registrar")
        # how long this request waits to take the engine, and whether a boundary registration was running when it
        # arrived: under `after` a request that follows another waits behind the previous state's registration
        # (decisio #132); ran_before counts only a registration this request sends itself
        behind = bool(registrar is not None and registrar.running)
        reqs = [(st, [qs[i] for i in td]) for (st, qs), td in zip(requests, todo)]
        try:
            if self.concurrency == "batched" and not reads_serial():
                # the engine thread scores this call together with every other one waiting (decisio.serve.combine)
                # the requests of one layout only in an engine call: the call builds every row under one layout
                probs, info = self.combiner.submit(reqs, adapter, current_ticket(), behind, self.fmt.layout)
            else:
                waiting = Waiting(reqs, adapter, None, behind)  # None: deferred to this thread's own ticket
                with self._lock:
                    ((probs, info),) = self._engine_call([waiting])
        finally:
            if own:
                close_ticket(ticket, token)
        results = []
        for (_, questions), td, der, pr in zip(requests, todo, derived, probs):
            out = dict(zip(td, pr))
            for i, d in der.items():
                src = questions[d["from"]]
                p = float(out[d["from"]][list(src["options"]).index(d["option"])])
                out[i] = np.array([p, 1.0 - p])
            results.append([out[i] for i in range(len(questions))])
        return results, info

    # the requests in one engine call, and where they came from (--concurrency: decisio.serve.combine); the server
    # sets both from its flags
    concurrency = "serial"
    batch_max_requests = MAX_REQUESTS

    @property
    def combiner(self) -> Combiner:
        with _COMBINER_LOCK:  # two first requests at once must not make two engine threads
            if "_combiner" not in self.__dict__:
                self._combiner = Combiner(self, self.batch_max_requests)
        return self._combiner

    def concurrency_facts(self) -> dict:
        """What /health says of --concurrency: the mode, and in batched mode the batches seen."""
        if self.concurrency != "batched":
            return {"mode": "serial"}
        return self.combiner.facts()

    def _combined_call(self, batch):
        """The engine thread's call (the engine's lock held): every waiting call of `batch` in one engine call, built
        under their layout (the combiner takes calls of one layout together)."""
        with layout.using(batch[0].layout):
            return self._engine_call(batch)

    def _engine_call(self, batch):
        """One engine call for the `answer_many` calls in `batch` (decisio.serve.combine.Waiting), the engine's lock
        held: the due boundary registrations first, then every request's rows. A batch of one is what a serial server
        does for its request; several are scored together, every row in one call whatever --multi-question says, and
        each call gets its own probabilities and the facts of its own rows. [(probs, info)] in `batch`'s order."""
        t0 = time.perf_counter()
        registrar = self.__dict__.get("_registrar")
        # registrations already due go before this call's questions, so a question sent after an answer about the
        # same state reads the state from the cache
        ran, ran_ms = registrar.run_due() if registrar is not None else (0, 0.0)
        reqs = [r for w in batch for r in w.requests]
        together = len(batch) > 1
        if self.mode == "separate":
            # each request's deferred registrations go to its own ticket (None: the calling thread's, serially)
            tickets = None if batch[0].ticket is None else [w.ticket for w in batch for _ in w.requests]
            # the serial call exactly as before (an engine may override _answer_separate: the MLX build)
            kw = {"together": together, "tickets": tickets} if together or tickets is not None else {}
            probs, info = self._answer_separate(reqs, batch[0].adapter, **kw)
        else:
            if batch[0].adapter:
                raise ValueError("adapters are served in separate mode")
            probs, info = self._answer_packed(reqs)
        if ran:
            info.setdefault("state_boundary", {}).update(ran_before=ran, ran_before_ms=ran_ms)
        info["server_ms"] = (time.perf_counter() - t0) * 1000
        if not together:
            info.pop("_row_spans", None)
            info.pop("_state_boundary_each", None)
            info.pop("_context_boundary_each", None)
            info["waited_ms"] = (t0 - batch[0].arrived) * 1000
            info["waited_behind_registration"] = batch[0].behind
            return [(probs, info)]
        out, at = [], 0
        for i, w in enumerate(batch):
            n = len(w.requests)
            mine = split_info(info, at, at + n, rows_total=sum(len(p) for p in probs))
            mine.update(
                waited_ms=(t0 - w.arrived) * 1000,
                waited_behind_registration=w.behind,
                batch={"calls": len(batch), "requests": len(reqs), "rows": info.get("questions"), "position": i},
            )
            out.append((probs[at : at + n], mine))
            at += n
        return out

    # ---- separate mode --------------------------------------------------------------------------

    def _template_tail(self):
        """The chat-template text after a user turn's content (constant), rendered once."""
        # the template does not depend on the request-level layouts (`PromptFormat.core`): one entry serves both
        cache = self.__dict__.setdefault("_tails", {})
        core = self.fmt.core()
        if core not in cache:
            mark = "\ue000"
            cache[core] = user_turn(self.tok, mark, core).split(mark)[1]
        return cache[core]

    def _labels(self, cands):
        cache = self.__dict__.setdefault("_label_cache", {})
        core = self.fmt.core()  # the labels do not depend on the request-level layouts either
        key = (tuple(cands), core)
        if key not in cache:
            cache[key] = label_groups(self.tok, cands, core)
        return cache[key]

    def _prepare_separate(self, state, questions):
        """Token rows for one request. The state is tokenized once per request, not once per question:
        each row is the state prefix (up to and including the blank line after it, state_prefix) plus
        the question's own text and the template tail, tokenized alone. Full-prompt tokenization per
        question cost 0.6 ms (500-token state) to 5.7 ms (8,000) of CPU per question.
        The first row of every request is checked against tokenizing its whole prompt; a mismatch falls
        back to full tokenization for that request, so the rows are always what evaluation scores.

        The context boundary: a state read with its task's context (decisio.readout.letters.ContextState) starts with
        the same tokens on every request of the task, the template's head, the header under the header layout, the
        context and its blank line (`_context_boundary`). The padding then aligns the end of those tokens, not the
        state's: the pad is sized from them, so it is the same on every request of the task, and the context's blocks
        are the same cache blocks on every request (on a base that pads, to the block; the state's own end is then
        not aligned, as it is the part that changes). That holds under every pad policy that pads (`always`, and
        `shared` and `row`, whose single questions would otherwise be unpadded or padded to their own row), with the
        pad before the context (`front`, `user`); `between` pads after the state, which leaves the context where it
        is. Rows whose tokens do not start with the context's own tokens are built as without a context, and the
        boundary says why (`ContextBoundary.fallback`).

        Returns `PreparedRows`: (rows, the padded shared prefix's length), with the context boundary as `.context`."""
        rows, n, _ = self._build_rows(state, questions)
        k = (-n % self.pad_unit) if self.pad_unit else 0
        if self.pad_policy == "none" or (self.pad_policy == "shared" and len(questions) == 1):
            k = 0  # none: never pad; shared: no second question can reuse the padded boundary
        elif self.pad_policy == "row" and len(questions) == 1 and self.pad_unit:
            # --pad-policy row: the whole row, state and question, ends on a block boundary, so a cold prefill is
            # one engine step (align mode stops a prefill at the last boundary, and a row just past one costs a
            # second step); the state's boundary is then not aligned, which no second question would use anyway
            k = -len(rows[0][0]) % self.pad_unit
        enc = lambda s: self.tok.encode(s, add_special_tokens=False)  # noqa: E731
        head = len(enc(USER_HEAD))
        cb = LettersEngine._context_boundary(self, state, questions, rows, n)
        if cb is not None and cb.tokens is not None:
            c = cb.tokens
            before = {"between": n, "front": 0, "user": head}[self.pad_where] <= c  # the pad goes before its end
            if before and self.pad_unit and self.pad_policy != "none":
                k = -c % self.pad_unit  # every request of the task: the same pad, the context ending on the block
            cb = ContextBoundary(c + k if before else c)
        rows = [(pad_prompt(ids, n, k, self.pad_token, self.pad_where, head), lab) for ids, lab in rows]
        return PreparedRows(rows, n + k, cb)

    def _context_boundary(self, state, questions, rows, n) -> ContextBoundary | None:
        """Where the task context of a state read with one ends in the request's unpadded `rows` (shared prefix `n`):
        the tokens of the template's head, the header (as `_rows` writes it, the lines the header limit lists), the
        context and its blank line, checked against the first row's own tokens. None for a state without a context."""
        context = getattr(state, "context", None)
        if not context:
            return None
        hp = LettersEngine.header_plan(self, state, questions)
        listed = hp["listed"] if hp and hp["limited"] else None
        header = ""
        if self.fmt.layout == "header" and listed != 0:
            header = layout_header(header_instructions(questions)[:listed])
        head = LettersEngine._template_head(self) + header + context
        ids = LettersEngine._prefix_ids(self, head + CONTEXT_SEP)
        if len(ids) > n or rows[0][0][: len(ids)] != ids:
            # why: the row does not even start with the template's head and the context's own tokens (the chat
            # template or the tokenizer changed them: a template that trims the content), or it does and the state's
            # first characters merged with the blank line after them (a state that starts with whitespace)
            own = LettersEngine._prefix_ids(self, head)
            cause = "merge" if rows[0][0][: len(own)] == own else "template"
            why = {
                "merge": "starts its state with characters the tokenizer merges with the context's blank line (a state "
                "that starts with whitespace)",
                "template": "has rows that do not start with the context's own tokens: the chat template or the "
                "tokenizer changes the start of the content (a template that trims it, or a context that merges "
                "with the text before it)",
            }[cause]
            warned = self.__dict__.setdefault("_context_unaligned", set())
            digest = hashlib.sha256(context.encode()).hexdigest()[:12]
            if (digest, cause) not in warned:  # once per context and cause in this process; each request counts it
                warned.add((digest, cause))
                print(
                    f"decisio: a request of the task context sha256 {digest}... {why}; such a request is built as "
                    "without the context boundary, and its context is not read from the cache",
                    flush=True,
                )
            return ContextBoundary(None, cause)
        return ContextBoundary(len(ids))

    def _template_head(self):
        """The chat-template text before a user turn's content (constant), rendered once."""
        cache = self.__dict__.setdefault("_heads", {})
        core = self.fmt.core()
        if core not in cache:
            mark = "\ue000"
            cache[core] = user_turn(self.tok, mark, core).split(mark)[0]
        return cache[core]

    CONTEXT_PREFIXES_KEPT = 64  # the contexts' prefix tokens kept (one per task and layout in use)

    def _prefix_ids(self, text):
        """`text` tokenized, from a small cache: a context's prefix is the same text on every request of its task."""
        cache = self.__dict__.setdefault("_context_prefixes", OrderedDict())
        lock = self.__dict__.setdefault("_context_prefixes_lock", threading.Lock())
        with lock:
            if text in cache:
                cache.move_to_end(text)
                return cache[text]
        ids = self.tok.encode(text, add_special_tokens=False)
        with lock:
            cache[text] = ids
            while len(cache) > LettersEngine.CONTEXT_PREFIXES_KEPT:
                cache.popitem(last=False)
        return ids

    def read_plan(self, state, questions) -> dict:
        """What the layout flags do to this request, for the usage count and the record: `twice` (every question's
        user turn is written twice), `once_tokens` (the request read once, in counted input tokens: the header, the
        state and each question's own text, what usage.input_tokens reports for it), `questions`, `header` (the
        questions are listed first)."""
        _, _, plan = self._build_rows(state, questions)
        return plan

    def _build_rows(self, state, questions):
        """(rows, n, plan): the request's token rows before padding, the shared prefix length `n` (the header, if the
        layout has one, and the state, up to the question), and the layout's plan (`read_plan`). Under the header
        layout the header lists as many of the questions as fit the context (`header_plan`); a request that fits is
        built exactly as it always was."""
        hp = LettersEngine.header_plan(self, state, questions)
        if hp and not hp["fits"]:
            raise over.OverLimit(header_limit.refusal(hp["limit"], hp["pieces"], bool(hp.get("off"))))
        rows, n, plan = LettersEngine._rows(self, state, questions, hp["listed"] if hp and hp["limited"] else None)
        if hp and hp["limited"]:
            plan["header"] = hp["listed"] > 0
            plan["header_limited"] = hp["report"]
        return rows, n, plan

    def header_plan(self, state, questions) -> dict | None:
        """`_header_plan` for the request; a request that declared its header (`"header_questions"`) is never given a
        cut one: the header it declared is read whole or the request is refused (an `OverLimit`, a 422), because every
        request about the state must read the same header for the cache to serve the state."""
        hp = LettersEngine._header_plan(self, state, questions)
        # An over-budget plain row has no header-trimming report. The caller handles that context refusal.
        if hp is not None and hp["fits"] and hp["limited"] and any(q.get(DECLARED_KEY) is not None for q in questions):
            what = f"{hp['of']} lines and {hp['pieces']['header']:,} tokens"
            raise over.OverLimit(
                f'"header_questions": the declared header ({what}) does not fit the {hp["limit"]:,} tokens the server '
                f"answers beside this state and question ({hp['report']['reason']}); a declared header is never cut. "
                "Declare fewer or shorter lines, send a shorter state, or send the requests without "
                '"header_questions"'
            )
        return hp

    def _header_plan(self, state, questions) -> dict | None:
        """What the header limit does to this request, or None where it does not apply (not the header layout, the
        limit off with nothing over, an engine with no prompt ceiling): {"limited": bool, "listed": k lines of the
        questions' instructions, "of": n, "report": the header_limit report (None unless limited), "fits": whether the
        row fits at all, "pieces": the longest row's tokens by piece, for the refusal}.
        Decided from the request alone, once (a small cache keyed by the request), and by exact rows: the lines are
        chosen from their token counts and checked against the rows built, one line fewer until they fit."""
        fmt = getattr(self, "fmt", DEFAULT_FORMAT)
        limit = self.prompt_limit() if hasattr(self, "prompt_limit") else None
        if fmt.layout != "header" or limit is None:
            return None
        mode, cap = getattr(self, "header_limit_setting", (header_limit.AUTO, None))
        instructions = header_instructions(questions)
        body = fmt_state(state)
        texts = [question_text(self.tok, q, fmt)[0] for q in questions]
        reserve = int(getattr(self, "pad_unit", 0) or 0)
        # a token is at least one byte: a request whose bytes fit without being tokenized needs no limit
        raw = (
            len(layout_header(instructions).encode("utf-8"))
            + len(body.encode("utf-8"))
            + max(len(t.encode("utf-8")) for t in texts)
            + 2048  # the template, the system turn, the closing line
        )
        if raw + reserve <= limit and (cap is None or len(layout_header(instructions).encode("utf-8")) <= cap):
            return None
        key = hashlib.blake2b(
            json.dumps([body, instructions, texts, limit, reserve, mode, cap]).encode("utf-8"), digest_size=16
        ).digest()
        cache = self.__dict__.setdefault("_header_plans", OrderedDict())
        lock = self.__dict__.setdefault("_header_plans_lock", threading.Lock())
        with lock:
            if key in cache:
                cache.move_to_end(key)
                return cache[key]
        plan = LettersEngine._header_plan_exact(self, state, questions, instructions, limit, reserve, mode, cap)
        with lock:
            cache[key] = plan
            while len(cache) > 32:
                cache.popitem(last=False)
        return plan

    def _header_plan_exact(self, state, questions, instructions, limit, reserve, mode, cap) -> dict:
        enc = lambda s: self.tok.encode(s, add_special_tokens=False)  # noqa: E731
        n = len(instructions)

        def longest(k):
            rows, _, _ = LettersEngine._rows(self, state, questions, k, with_plan=False)
            return max(len(ids) for ids, _ in rows)

        full_rows = longest(None)
        full_header = len(enc(layout_header(instructions)))
        plain = longest(0)
        pieces = {
            "header": full_header,
            "state": len(enc(fmt_state(state))),
            "question": max(len(enc(question_text(self.tok, q, self.fmt)[0])) for q in questions),
            "template": len(enc(user_turn(self.tok, "", self.fmt))),
            "row": full_rows,
        }
        over_context = full_rows + reserve > limit
        over_cap = cap is not None and full_header > cap
        base = {"limited": False, "listed": n, "of": n, "report": None, "fits": True, "pieces": pieces, "limit": limit}
        if not over_context and not over_cap:
            return base
        if mode == header_limit.OFF:
            if over_context:  # refused as before, with the pieces named
                return {**base, "fits": False, "off": True}
            return base
        if plain + reserve > limit:  # not even the plain layout fits: the header limit cannot help
            return {
                **base,
                "limited": True,
                "listed": 0,
                "fits": False,
                "pieces": {**pieces, "row": plain, "header": 0},
            }
        allowed = limit - reserve - plain
        if cap is not None:
            allowed = min(allowed, cap)
        head = len(enc(QUESTIONS_HEAD)) + len(enc("\n"))
        lines = [len(enc(f"- {text}\n")) for text in instructions]
        k = header_limit.choose_lines(lines, head, allowed)

        def header_tokens(j):
            return len(enc(layout_header(instructions[:j]))) if j else 0

        # the lines' own counts are within a token or two of the header's (a newline can merge with the next dash):
        # settle on the header's exact count, then check the rows themselves, one line fewer until they fit
        while k < n and header_tokens(k + 1) <= allowed:
            k += 1
        while k > 0 and header_tokens(k) > allowed:
            k -= 1
        while k > 0 and longest(k) + reserve > limit:
            k -= 1
        listed_tokens = len(enc(layout_header(instructions[:k]))) if k else 0
        rep = header_limit.report(
            listed=k,
            of=n,
            header_tokens=listed_tokens,
            full_header_tokens=full_header,
            limit=limit,
            allowed=allowed,
            reason="context" if over_context else "cap",
        )
        return {"limited": True, "listed": k, "of": n, "report": rep, "fits": True, "pieces": pieces, "limit": limit}

    def _rows(self, state, questions, header_lines=None, with_plan=True):
        """The rows `_build_rows` builds, for a header that lists `header_lines` of the questions' instruction lines
        (None: all of them; 0: none, the plain layout's row)."""
        enc = lambda s: self.tok.encode(s, add_special_tokens=False)  # noqa: E731
        body = fmt_state(state)
        if self.fmt.layout == "header" and header_lines != 0:
            body = layout_header(header_instructions(questions)[:header_lines]) + body
        tail = self._template_tail()
        texts = [question_text(self.tok, q, self.fmt) for q in questions]
        suffixes = [enc(text + tail) for text, _, _ in texts]
        # one tokenization of the state (three cost 87 ms at 8,000 tokens): the first question's
        # whole prompt, split where its own tokens begin. That boundary is the state's (the state_prefix
        # argument: a question's first character never merges back unless it is whitespace); if the whole
        # prompt does not end with the question's own tokens, fall back to the dummy-question split
        full0 = enc(user_turn(self.tok, f"{body}\n\n{texts[0][0]}", self.fmt))
        n = len(full0) - len(suffixes[0])
        if n > 0 and full0[n:] == suffixes[0]:
            prefix = full0[:n]
        else:
            n, prefix = state_prefix(self.tok, body, self.fmt)
        rows = [(prefix + sfx, self._labels(cands)) for sfx, (_, cands, _) in zip(suffixes, texts)]
        if rows[0][0] != full0:
            rows = [
                (enc(user_turn(self.tok, f"{body}\n\n{text}", self.fmt)), self._labels(cands))
                for text, cands, _ in texts
            ]
        for ids, _ in rows:
            if ids[:n] != prefix:
                raise ValueError(
                    "a question's text merges with the state's last token; questions must not start with whitespace"
                )
        plan = {"header": self.fmt.layout == "header" and header_lines != 0, "twice": False, "once_tokens": None}
        if self.fmt.read_twice_under and with_plan:
            # a short request is read twice: each question's user turn again after READ_AGAIN. "Short" is the request
            # read once in counted input tokens (`counted_tokens`, the unit usage.input_tokens reports and the
            # threshold was measured in), and a request with more questions than --read-twice-max-questions is read
            # once, whatever its size: a doubled request costs more with every question, which the token count misses
            once = counted_tokens(self.tok, self.fmt, state, questions, header_lines)["total"]
            cap = self.fmt.read_twice_max_questions
            plan.update(
                once_tokens=once,
                questions=len(questions),
                twice=once <= self.fmt.read_twice_under and (not cap or len(questions) <= cap),
            )
            if plan["twice"]:
                rows = [
                    (enc(user_turn(self.tok, f"{t}{READ_AGAIN}{t}", self.fmt)), lab)
                    for t, (_, lab) in zip((f"{body}\n\n{text}" for text, _, _ in texts), rows)
                ]
                for ids, _ in rows:
                    if ids[:n] != prefix:
                        raise ValueError("read twice moved the state's tokens; the first copy must be the prompt")
        return rows, n, plan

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
        extra_args=None,
        cache_salt=None,
    ):
        """Label distributions for fully-built prompts [(token ids, label ids)], one engine request each.

        `mm`: multimodal data shared by every row and warm-up ({"image": [PIL images]}), for the image engine
        (decisio.serve.image_engine); each image appears once in the token ids as one `<|image_pad|>`, which the
        engine expands to the image's token count. None for text (the default, unchanged). `mm_uuids`: a content id per
        image ({"image": [str]}), so the engine hashes no image itself (every row carries the same images).
        `row_mm`, `row_mm_uuids`: the same per row (a list with one entry or None per row), for a request whose rows
        carry different images (the Gemma image route: the state's images and each question's own,
        decisio.serve.gemma_images); `mm` is then the warm-ups' own data, the state's images.

        `warm`: token lists prefilled first, in one batch, so their recurrent states are registered
        before any question is scheduled (a warm-up of P+1 tokens registers the state at P).
        `skip_cache`: the requests do not read the prefix cache (each computes its whole prompt), which is
        how a cold batch is made in an engine that has cached blocks: a cache reset is not enough, as
        vLLM runs one request first and the others then hit its freshly cached prefix.
        `extra_args`: per row, a dict for the request's `SamplingParams.extra_args` (the hidden-state tap's key,
        decisio.vllm_plugin.tap), or None. `cache_salt`: the rows' prefix-cache salt (vLLM's `cache_salt`): their blocks
        are cached apart from every other request's, so no other request reads them (None: the shared cache)."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        lora = self.adapters[adapter] if adapter else None

        def extra_of(data, mm_uuids):
            return {"multi_modal_data": data, **({"multi_modal_uuids": mm_uuids} if mm_uuids else {})} if data else {}

        extra = extra_of(mm, mm_uuids)
        warm_ms, warm_cached = self._prefill(warm, adapter, mm, mm_uuids) if warm else (0.0, [])
        # SamplingParams defaults leave top-k/top-p/min-p off, so "processed" is the masked logits alone.
        # detokenize=False: labels are read by token id and no text is used; the per-request detokenizer
        # was 73% of the frontend's CPU at an 8,000-token state (profiled)
        sps = [
            SamplingParams(
                max_tokens=1,
                temperature=0.0,
                logprobs=len(allowed_ids(lab)),
                allowed_token_ids=allowed_ids(lab),
                skip_reading_prefix_cache=skip_cache or None,
                detokenize=False,
                **({"extra_args": extra_args[i]} if extra_args and extra_args[i] else {}),
            )
            for i, (_, lab) in enumerate(rows)
        ]
        t = time.perf_counter()
        outs = guarded(
            self,
            self.llm.generate,
            [
                TokensPrompt(
                    prompt_token_ids=ids,
                    **(extra if row_mm is None else extra_of(row_mm[i], row_mm_uuids[i] if row_mm_uuids else None)),
                    **({"cache_salt": cache_salt} if cache_salt else {}),
                )
                for i, (ids, _) in enumerate(rows)
            ],
            sps,
            lora_request=lora,
            use_tqdm=False,
        )
        questions_ms = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        probs, token_lps = [], []
        for (_, lab), o in zip(rows, outs):
            d = o.outputs[0].logprobs[0]
            lp = label_logprobs(lab, lambda t: d[t].logprob)  # KeyError = a label went missing
            if is_grouped(lab):  # each form's own log-probability, for the debug readout (verification)
                token_lps.append([[d[t].logprob for t in g] for g in lab])
            p = np.exp(lp - lp.max())
            probs.append(p / p.sum())
        cached = [o.num_cached_tokens or 0 for o in outs]
        engine_len = [len(o.prompt_token_ids or []) for o in outs]
        # per-request engine-core timestamps (monotonic), present when the engine keeps stats
        # (disable_log_stats=False): queue wait and schedule-to-first-token, for latency attribution
        timing = [
            {
                "queue_ms": (m.scheduled_ts - m.queued_ts) * 1000,
                "sched_to_token_ms": (m.first_token_ts - m.scheduled_ts) * 1000,
            }
            for m in (getattr(o, "metrics", None) for o in outs)
            if m is not None and m.scheduled_ts
        ]
        return probs, {
            "warm_ms": warm_ms,
            "questions_ms": questions_ms,
            "readout_ms": (time.perf_counter() - t) * 1000,
            "cached_tokens_mean": float(np.mean(cached)),
            "engine_timing": timing,
            "prompt_tokens_mean": float(np.mean([len(r[0]) for r in rows])),
            "prompt_tokens": sum(len(r[0]) for r in rows) + sum(len(w) for w in warm),
            "engine_prompt_tokens": engine_len,
            "cached_tokens": cached,
            # what each warm-up took from the cache: the first read of its state, which a context's eviction check reads
            # (ContextRegistrations.settle)
            **({"warm_cached_tokens": warm_cached} if warm_cached else {}),
            **({"label_token_logprobs": token_lps} if token_lps else {}),
        }

    def generate_rows(self, rows, adapter=None, row_mm=None, row_mm_uuids=None, max_tokens=32, top=20):
        """Greedy text for each token row (`rows`: lists of ids; `row_mm`, `row_mm_uuids` as `score_prompts` takes
        them): at most `max_tokens` new tokens, temperature 0, with the `top` highest log-probabilities at every
        step. Returns (per row [(chosen token, [(token, logprob), ...]), ...] with the tokens as the tokenizer
        writes them, and the call's figures: tokens per row, milliseconds, cached tokens). One call for all rows."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        from decisio.vllm_plugin import hidden

        if self.health is not None:
            self.health.check()
        reason = self.think_blocked()
        if reason is not None:
            raise ValueError(f"writing text: {reason}")
        lora = self.adapters[adapter] if adapter else None
        sp = SamplingParams(max_tokens=max_tokens, temperature=0.0, logprobs=top, detokenize=False)

        def prompt(i, ids):
            mm = None if row_mm is None else row_mm[i]
            mm_uuids = row_mm_uuids[i] if row_mm_uuids else None
            return TokensPrompt(
                prompt_token_ids=ids,
                **({"multi_modal_data": mm, **({"multi_modal_uuids": mm_uuids} if mm_uuids else {})} if mm else {}),
            )

        t = time.perf_counter()
        with hidden.columns_off():  # the reserved columns hold the hidden state: greedy writing must not sample them
            outs = guarded(
                self,
                self.llm.generate,
                [prompt(i, ids) for i, ids in enumerate(rows)],
                sp,
                lora_request=lora,
                use_tqdm=False,
            )
        generate_ms = (time.perf_counter() - t) * 1000
        name = lambda i: self.tok.convert_ids_to_tokens(int(i))  # noqa: E731
        gens = []
        for o in outs:
            c = o.outputs[0]
            steps = []
            for tid, lps in zip(c.token_ids, c.logprobs or []):
                ranked = sorted(lps.items(), key=lambda kv: -kv[1].logprob)[:top]
                steps.append((name(tid), [(name(k), float(v.logprob)) for k, v in ranked]))
            gens.append(steps)
        return gens, {
            "generate_ms": generate_ms,
            "generated_tokens": [len(g) for g in gens],
            "cached_tokens": [o.num_cached_tokens or 0 for o in outs],
            "engine_prompt_tokens": [len(o.prompt_token_ids or []) for o in outs],
        }

    def can_think(self) -> bool:
        """Whether this engine can write reasoning (decisio.serve.think): the vLLM engine, not the MLX build."""
        return self.think_blocked() is None

    def think_blocked(self) -> str | None:
        """Why this engine cannot write reasoning, or None. The hidden-readout class puts the hidden state in reserved
        logit columns, which greedy writing would sample; they are switched off for the call
        (`decisio.vllm_plugin.hidden.columns_off`), possible only when the engine runs in this process."""
        if getattr(self, "llm", None) is None or getattr(self, "mode", "separate") != "separate":
            return "think needs the vLLM engine"
        if getattr(self, "hidden_class", False) and getattr(self, "engine_process", "in") != "in":
            return (
                "think with decisio's hidden-readout class needs the engine in the server's process (--engine-process "
                "in): the reserved logit columns cannot be switched off in another process; or serve the text-only "
                "class without a head (--model-class text-only)"
            )
        return None

    def think(self, state, questions, adapter=None, budget=512, subset=None):
        """The second read of each question after reasoning (decisio.serve.think): for each question the served model
        (the named adapter, or the weights as loaded) writes up to `budget` tokens greedily after PREFIX, SUFFIX
        follows, and the options are read from the next token. One generation call for all the questions, the
        engine's lock held once. `questions` are the request's questions as the first read had them, so that the rows
        are the first read's own (the same state prefix and padding); `subset` the positions of those to think about
        (all by default). Returns (log-probabilities over the subset's options in the engine's label order,
        normalised; tokens generated per question; {"generate_ms", "read_ms"})."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        from decisio.serve import think as T
        from decisio.vllm_plugin import hidden

        if self.health is not None:
            self.health.check()
        enc = lambda s: self.tok.encode(s, add_special_tokens=False)  # noqa: E731
        with self._lock:
            rows, _ = self._prepare_separate(state, questions)
            rows = rows if subset is None else [rows[i] for i in subset]
            pre, suf = enc(T.PREFIX), enc(T.SUFFIX)
            lora = self.adapters[adapter] if adapter else None
            sp = SamplingParams(
                max_tokens=budget, temperature=0.0, detokenize=False, stop_token_ids=T.stop_ids(self.tok)
            )
            t = time.perf_counter()
            reason = self.think_blocked()
            if reason is not None:
                raise ValueError(reason)
            with (
                hidden.columns_off()
            ):  # the reserved columns hold the hidden state: greedy writing must not sample them
                outs = guarded(
                    self,
                    self.llm.generate,
                    [TokensPrompt(prompt_token_ids=ids + pre) for ids, _ in rows],
                    sp,
                    lora_request=lora,
                    use_tqdm=False,
                )
            generate_ms = (time.perf_counter() - t) * 1000
            gens = [list(o.outputs[0].token_ids) for o in outs]
            # a regression tripwire, per question: the hidden-state columns hold ids that are ordinary words of the
            # vocabulary too (a rare "Torque" may be written legitimately), so one such id proves nothing; reasoning
            # that is mostly reserved ids is the old bug (every step took one). Such a question gets no second read.
            unavailable = {}
            if getattr(self, "hidden_class", False):
                start = hidden.readout_start()
                for k, g in enumerate(gens):
                    n = sum(1 for x in g if start <= x < start + HIDDEN_SIZE_MAX)
                    if n >= RESERVED_MIN and n * 2 >= len(g):
                        unavailable[k] = (
                            f"the reasoning was {n} of {len(g)} reserved readout token ids (the hidden-state columns "
                            "reached sampling), not text"
                        )
            good = [k for k in range(len(gens)) if k not in unavailable]
            t = time.perf_counter()
            probs = (
                self.score_prompts(
                    [(rows[k][0] + pre + gens[k] + suf, rows[k][1]) for k in good],
                    adapter,
                )[0]
                if good
                else []
            )
            read_ms = (time.perf_counter() - t) * 1000
        by = dict(zip(good, probs))
        lps = [
            np.log(np.maximum(np.asarray(by[k], dtype=np.float64), 1e-300)) if k in by else None
            for k in range(len(gens))
        ]
        parts = {"generate_ms": generate_ms, "read_ms": read_ms}
        if unavailable:
            parts["unavailable"] = unavailable
        return lps, [len(g) for g in gens], parts

    def send_warm(self, warm, adapter=None, mm=None, mm_uuids=None):
        """Prefill token lists in one batch, one generated token each, so their states are registered in the prefix
        cache (a warm-up of P+1 tokens registers the state at P); the milliseconds it took. With vLLM's prefix cache
        off nothing is sent: the prefill could not be reused, and it would cost about one more read of the state
        (about 0.8 times a question's own read on the 12B, 214 rows of a median 361 tokens)."""
        return self._prefill(warm, adapter, mm, mm_uuids)[0]

    def _prefill(self, warm, adapter=None, mm=None, mm_uuids=None) -> tuple[float, list[int]]:
        """`send_warm`'s engine call: (ms, the tokens each warm-up took from the prefix cache); (0.0, []) with the
        prefix cache off, where nothing is sent."""
        if not getattr(self, "prefix_caching", True):
            return 0.0, []
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        lora = self.adapters[adapter] if adapter else None
        extra = {"multi_modal_data": mm, **({"multi_modal_uuids": mm_uuids} if mm_uuids else {})} if mm else {}
        t = time.perf_counter()
        outs = guarded(
            self,
            self.llm.generate,
            [TokensPrompt(prompt_token_ids=w, **extra) for w in warm],
            SamplingParams(max_tokens=1, temperature=0.0),
            lora_request=lora,
            use_tqdm=False,
        )
        ms = (time.perf_counter() - t) * 1000
        return ms, [getattr(o, "num_cached_tokens", None) or 0 for o in outs or []]

    # the states whose boundary this engine registered with a warm-up (register_state_boundary), most recent last
    BOUNDARIES_KEPT = 4096

    def boundaries_registered(self, keys):
        """Remember states whose boundary a warm-up registered (the engine's lock held)."""
        for key in keys:
            self._boundaries[key] = True
            self._boundaries.move_to_end(key)
        while len(self._boundaries) > self.BOUNDARIES_KEPT:
            self._boundaries.popitem(last=False)

    @property
    def registrar(self):
        """The boundary registrations deferred until after their responses (decisio.serve.boundary)."""
        if "_registrar" not in self.__dict__:
            self._registrar = Registrar(self)
        return self._registrar

    def _boundary_key(self, ids, adapter):
        data = np.asarray(ids, dtype=np.int64).tobytes() + str(adapter).encode()
        return hashlib.blake2b(data, digest_size=16).digest()

    def _answer_separate(self, requests, adapter, together=False, tickets=None):
        """`together`: several callers' requests in one engine call (--concurrency batched), every row scored at once
        even under --multi-question sequential. `tickets`: per request, the ticket its deferred boundary registrations
        go to (None: the calling thread's).

        A request read with its task's context (`_prepare_separate`, the context boundary) registers the context's
        boundary once per context and adapter (`ContextRegistrations`): a warm-up of its tokens and one more, sent on
        its own ahead of the request's other warm-ups and questions (so they read the context from the cache), or after
        the response under --register-boundary after. A context found registered is checked for eviction on the
        request's first read from its boundary: the state's warm-up when one goes ahead of the questions, else the
        first question. The state's own boundary is handled as for a request without a context."""
        rows, warm, spans, shared = [], [], [], []
        each = []  # per request: its boundary counts, so each caller of a batched call gets its own
        unit = min(self.match_unit, self.pad_unit or self.match_unit)
        # a single question registers its state's boundary too, on a base whose requests would not keep it otherwise
        # (decisio.families, register_state_boundary); the hit unit tells whether a later request found it
        family = getattr(self, "family", None)
        hit = getattr(self, "cache_hit_unit", None)
        mode = getattr(self, "register_boundary", "after")
        register = bool(getattr(family, "register_state_boundary", False) and hit and mode != "off")
        after = mode == "after"
        # (key) for the warm-ups sent; (key, row, whole hit units) for the others; (key, warm-up) for those deferred
        registering, checking, deferring = [], [], []
        warmed = {}  # the warm-ups already in this call, by state key, at their place in `warm` (one per new state)
        # the contexts' boundaries, whose warm-ups go in an engine call of their own before the rows
        ctx = ContextRegistrations(self, adapter)
        # per request: its first engine read from the context's boundary, ("warm", i) for a state warm-up sent ahead of
        # its questions, else ("row", i), its first question (the context's eviction check reads it)
        first = []
        capture = _PREPARED_ANSWER.get()
        t = time.perf_counter()
        for k, (state, questions) in enumerate(requests):
            each.append({"registered": 0, "found": 0, "deferred": 0})
            prepared = self._prepare_separate(state, questions)
            if capture is not None:
                capture.append(prepared)
            r, P = prepared
            ctx.add(prepared, k)
            first.append(("row", len(rows)))
            # a warm-up pays only when several questions can reuse a registered boundary; --multi-question batch
            # sends the questions without it, each prefilling the state itself, in one engine call
            if len(r) > 1 and P >= unit and self.multi_question != "batch":
                first[k] = ("warm", len(warm))
                warm.append(r[0][0][: P + 1])
            elif register and len(r) == 1 and P >= unit and self.multi_question != "batch":
                # one question: the warm-up only when this engine has not registered the state's boundary, or a
                # request since found it gone (evicted), so a repeated question costs no extra engine call
                key = self._boundary_key(r[0][0][:P], adapter)
                if together and key in warmed:  # another request of this call sends the state's warm-up first
                    first[k] = ("warm", warmed[key])
                    registering.append(key)
                    each[k]["registered"] += 1
                elif key in self._boundaries:
                    self._boundaries.move_to_end(key)
                    checking.append((key, len(rows), (P // hit) * hit))
                    each[k]["found"] += 1
                elif after and not self.registrar.take(key):
                    # --register-boundary after: answered without the warm-up, which is sent once the response is out
                    deferring.append((key, r[0][0][: P + 1], k))
                    each[k]["deferred"] += 1
                else:
                    # before (0.8.1), or this state's warm-up is still pending behind a response not yet sent (two
                    # questions about a new state sent together): sent ahead of the question
                    if not (together and key in warmed):  # a serial call of several requests sends each its own
                        first[k] = ("warm", len(warm))
                        warmed[key] = len(warm)
                        warm.append(r[0][0][: P + 1])
                    registering.append(key)
                    each[k]["registered"] += 1
            spans.append((len(rows), len(rows) + len(r)))
            rows += r
            shared.append(P)
        prepare_ms = (time.perf_counter() - t) * 1000
        # the contexts' warm-ups first, in their own engine call: the rows and their warm-ups then read them cached
        ctx_ms = ctx.send()
        if self.multi_question == "sequential" and len(rows) > 1 and not together:
            probs, info = self._score_one_at_a_time(rows, adapter, warm)
        else:
            probs, info = self.score_prompts(rows, adapter, warm)
        cached = info.get("cached_tokens") or []
        warm_cached = info.get("warm_cached_tokens") or []

        def first_cached(k):
            """What request k's first read from its context's boundary took from the cache. An engine that does not
            say what its warm-ups took (a test double) is read on the request's first question instead."""
            kind, i = first[k]
            if kind == "warm" and i < len(warm_cached):
                return warm_cached[i]
            row = spans[k][0]
            return cached[row] if row < len(cached) else None

        if register:
            for key, row, whole in checking:
                if row < len(cached) and cached[row] < whole:
                    self._boundaries.pop(key, None)  # evicted: the next request on this state registers it again
            self.boundaries_registered(registering)
            for key, w, k in deferring:
                self.registrar.defer(key, w, adapter, ticket=None if tickets is None else tickets[k])
        ctx.settle(first_cached, tickets)
        if register:
            info["state_boundary"] = {
                "registered": len(registering),
                "found": len(checking),
                "deferred": len(deferring),
            }
            info["_state_boundary_each"] = each
        if ctx.facts() is not None:
            info["context_boundary"] = ctx.facts()
            info["context_ms"] = ctx_ms  # the contexts' warm-ups sent ahead of the rows (x-decisio-stages)
            info["prompt_tokens"] = info.get("prompt_tokens", 0) + sum(len(w) for w in ctx.warm)
            info["_context_boundary_each"] = ctx.each
        info.update(shared_prefix_tokens=shared[0] if len(shared) == 1 else shared, questions=len(rows))
        info["prepare_ms"] = prepare_ms
        info["_row_spans"] = spans
        return [probs[a:b] for a, b in spans], info

    @property
    def _boundaries(self):
        if not hasattr(self, "_boundary_lru"):
            self._boundary_lru = OrderedDict()
        return self._boundary_lru

    def _score_one_at_a_time(self, rows, adapter, warm):
        """--multi-question sequential: the warm-up, then each question in its own engine call, so no question shares
        a forward pass with another and its answer cannot depend on what else the request asked."""
        probs, infos = [], []
        for i, row in enumerate(rows):
            p, info = self.score_prompts([row], adapter, warm if i == 0 else ())
            probs += p
            infos.append(info)
        merged = dict(infos[0])
        merged["questions_ms"] = sum(x.get("questions_ms", 0.0) for x in infos)
        merged["readout_ms"] = sum(x.get("readout_ms", 0.0) for x in infos)
        for k in ("engine_timing", "engine_prompt_tokens", "cached_tokens", "label_token_logprobs"):
            merged[k] = [v for x in infos for v in x.get(k, [])]
        merged["prompt_tokens"] = sum(x.get("prompt_tokens", 0) for x in infos)
        merged["cached_tokens_mean"] = float(np.mean(merged["cached_tokens"])) if merged["cached_tokens"] else 0.0
        return probs, merged

    # ---- packed mode ----------------------------------------------------------------------------

    def score_packed(self, packs):
        """packs: list of packs, each a list of turns (user content, label ids). Returns, per pack,
        one distribution per turn, read at the turn's final "Answer:" token, in one prefill per pack."""
        from vllm.inputs import TokensPrompt

        enc = lambda s: self.tok.encode(s, add_special_tokens=False)  # noqa: E731
        prompts, reads = [], []
        for turns in packs:
            ids, pos = [], []
            for j, (content, _) in enumerate(turns):
                # every piece after the first starts with a special token, so encoding piecewise is
                # identical to encoding the whole pack, and the first turn is exactly its separate prompt
                ids += enc((TURN_SEP if j else "") + user_turn(self.tok, content))
                pos.append(len(ids) - 1)
            prompts.append(TokensPrompt(prompt_token_ids=ids))
            reads.append(pos)
        outs = guarded(self, self.llm.encode, prompts, pooling_task="token_classify", use_tqdm=False)
        result = []
        for turns, pos, o in zip(packs, reads, outs):
            logits = o.outputs.data  # [prompt length, K classifier tokens]
            pack_probs = []
            for (_, lab), p in zip(turns, pos):
                z = logits[p, [self.column[t] for t in lab]].double().cpu().numpy()
                e = np.exp(z - z.max())
                pack_probs.append(e / e.sum())
            result.append(pack_probs)
        tokens = [len(p["prompt_token_ids"]) for p in prompts]
        return result, {"pack_tokens": tokens, "prompt_tokens": sum(tokens)}

    def _packs_for(self, state, questions):
        body = fmt_state(state)
        state_tokens = len(self.tok.encode(body, add_special_tokens=False))
        packs, cur, cur_tok = [], [], 0
        for q in questions:
            text, cands, _ = question_text(self.tok, q)
            n = len(self.tok.encode(text, add_special_tokens=False)) + 24  # + chat framing
            if cur and (len(cur) >= self.pack or state_tokens + cur_tok + n > self.max_pack_tokens):
                packs.append(cur)
                cur, cur_tok = [], 0
            cur.append((text, label_token_ids(self.tok, cands)))
            cur_tok += n
        if cur:
            packs.append(cur)
        # the state opens each pack's first turn
        return [[(f"{body}\n\n{p[0][0]}", p[0][1])] + p[1:] for p in packs]

    def _answer_packed(self, requests):
        packs, spans = [], []
        for state, questions in requests:
            pk = self._packs_for(state, questions)
            spans.append((len(packs), len(packs) + len(pk)))
            packs += pk
        res, info = self.score_packed(packs)
        info.update(packs=len(packs), questions=sum(len(q) for _, q in requests))
        return [[p for pack in res[a:b] for p in pack] for a, b in spans], info


# the facts of an engine call that are per row (each request of a batched call gets its own rows' values)
ROW_KEYS = ("engine_timing", "engine_prompt_tokens", "cached_tokens", "label_token_logprobs")


def split_info(info, first, last, rows_total):
    """The facts of requests `first` to `last` (exclusive) of a batched engine call: their own rows' per-row values,
    their own prefix and boundary counts; the call's timings and totals as they are (they are the call's)."""
    spans = info.get("_row_spans") or []
    a, b = spans[first][0], spans[last - 1][1]
    mine = {k: v for k, v in info.items() if not k.startswith("_")}
    for k in ROW_KEYS:
        v = info.get(k)
        if isinstance(v, list) and len(v) == rows_total:  # engine_timing can be shorter: then it is the call's
            mine[k] = v[a:b]
    if isinstance(mine.get("cached_tokens"), list):
        mine["cached_tokens_mean"] = float(np.mean(mine["cached_tokens"])) if mine["cached_tokens"] else 0.0
    if isinstance(mine.get("engine_prompt_tokens"), list):
        mine["prompt_tokens"] = int(sum(mine["engine_prompt_tokens"]))
    shared = info.get("shared_prefix_tokens")
    if isinstance(shared, list):
        mine["shared_prefix_tokens"] = shared[first] if last - first == 1 else shared[first:last]
    mine["questions"] = b - a
    each = info.get("_state_boundary_each")
    if each is not None:
        sb = {k: sum(e[k] for e in each[first:last]) for k in ("registered", "found", "deferred")}
        if first == 0 and "ran_before" in (info.get("state_boundary") or {}):  # the call's, said once
            sb.update({k: info["state_boundary"][k] for k in ("ran_before", "ran_before_ms")})
        mine["state_boundary"] = sb
    ctx = [e for e in (info.get("_context_boundary_each") or [])[first:last] if e is not None]
    if ctx:  # the context boundaries of its own requests; the contexts' warm-up time is the call's
        mine["context_boundary"] = context_boundary_facts(ctx)
    else:
        mine.pop("context_boundary", None)
        mine.pop("context_ms", None)
    return mine


# ---- HTTP endpoint ------------------------------------------------------------------------------


def make_app(engine, systemone=None, health=None, *, monitoring=None, metrics_port=None):
    """`/health` and `/v1/answer`; with `systemone` (decisio.serve.systemone.SystemOne) also TypeSafe's wire format,
    `POST /v1/systemone` and `GET /v1/models`, on the same engine. With `health` (decisio.serve.engine_health; by
    default the engine's own), a dead engine makes `/health` answer 503 and every request 503 with the reason."""
    from fastapi import FastAPI, HTTPException
    from fastapi import Request as HttpRequest
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel

    health = health if health is not None else getattr(engine, "health", None)

    class Request(BaseModel):
        state: str | dict
        questions: list[dict]
        adapter: str | None = None
        # the layout of the user turn (decisio.serve.layout); None: the server's
        layout: Literal["plain", "header"] | None = None
        # refused when given: this route reads the engine's own rows and applies no registered task (/v1/systemone does)
        task: str | None = None
        # the questions the client will ask about this state, listed whole in the header under the header layout
        # (decisio.serve.header_questions); no effect under the plain layout
        header_questions: list | None = None

    app = FastAPI(title="letters readout")
    from decisio.serve.body_limit import BodyLimit
    from decisio.serve.content_type import JsonOnly

    # boundary registrations deferred by a request wait for its response (decisio.serve.boundary)
    app.add_middleware(AfterResponse)
    if health is not None:  # the exit after a death waits for the answers in flight (decisio.serve.engine_health)
        app.add_middleware(InFlight, health=health)
    # a System One body over 32 MiB is a 413 before it is parsed (decisio.serve.body_limit)
    app.add_middleware(BodyLimit)
    # the outermost layer: a POST that is not JSON is refused before anything else sees it (decisio.serve.content_type)
    app.add_middleware(JsonOnly)

    @app.exception_handler(EngineDead)
    def engine_dead(request, exc):
        code = health.exit_code if health is not None else None
        return JSONResponse(
            status_code=503,
            content={
                "detail": f"the engine is dead ({exc}); this server is exiting"
                + (f" with code {code}" if code is not None else "")
                + " so that its restart policy starts a new one"
            },
        )

    @app.get("/health")
    def health_route():
        from decisio.serve.tasks import head_applies, head_v2_applies

        if health is not None and health.dead:
            return JSONResponse(
                status_code=503,
                content={"ok": False, "engine": "dead", "reason": health.reason, "exit_code": health.exit_code},
            )
        image = getattr(systemone, "image_engine", None) if systemone is not None else None
        so = (
            {
                "systemone": {
                    "hide_index_keys": systemone.hide_index_keys,
                    "desnake_labels": systemone.desnake_labels,
                    "describe_options": systemone.describe_options,
                    "noul_rendering": systemone.noul_rendering,
                    "noul_commit": systemone.noul_commit,
                    "think": {
                        "default": systemone.think,
                        "factor": systemone.think_factor,
                        "budget": systemone.think_budget,
                        **({"types": systemone.think_types} if systemone.think_types is not None else {}),
                        **systemone.thought,
                    },
                    "over_limit": {
                        "mode": systemone.over_limit,
                        "prompt_limit": getattr(engine, "prompt_limit", lambda: None)(),
                        **systemone.truncated,
                    },
                    "header_limit": {
                        "setting": header_limit.describe(*getattr(engine, "header_limit_setting", ("auto", None))),
                        **systemone.header_limited,
                    },
                    "abstention": systemone.abstention,
                    "abstention_tasks": {
                        t["id"]: (t.get("config") or {}).get("threshold") for t in systemone.tasks.values()
                    },
                    "orders": systemone.orders,
                    "abstain_option": systemone.abstain_option,
                    "tasks": systemone.tasks_enabled,
                    "debug_readout": systemone.debug_readout,
                    **({"debug_box_tree": True} if systemone.debug_box_tree else {}),
                    "temperature": systemone.temperature,
                    "temperatures": systemone.temperatures,
                    "choice_bands": systemone.choice_bands,
                    **(
                        {"image_temperature_scale": systemone.image_temperature_scale}
                        if systemone.image_temperature_scale is not None
                        else {}
                    ),
                    **({"think_temperatures": systemone.think_temperatures} if systemone.think_temperatures else {}),
                    "repository_defaults": getattr(engine, "repository_defaults", None),
                    **({"layout": engine.layout_decision} if getattr(engine, "layout_decision", None) else {}),
                    **(
                        {"header_layout": systemone.header_layout_facts()}
                        if hasattr(systemone, "header_layout_facts")
                        else {}
                    ),
                    **({"calculator": systemone.calc_counts.facts()} if getattr(systemone, "calculator", None) else {}),
                    **({"flavor": systemone.flavor} if systemone.flavor else {}),
                    **({"default_adapter": systemone.default_adapter} if systemone.default_adapter else {}),
                    **({"batch_invariant": systemone.batch_invariant} if systemone.batch_invariant else {}),
                    **({"emulate_precision_casts": systemone.precision_casts} if systemone.precision_casts else {}),
                    **({"deterministic_compile": systemone.compile_pin} if systemone.compile_pin else {}),
                    **(
                        {"temperatures_file": engine.temperatures_file}
                        if getattr(engine, "temperatures_file", None)
                        else {}
                    ),
                    "adapter_temperatures": systemone.adapter_temperatures,
                    "task_store": systemone.task_store_report(),
                    **(
                        {"head_v2_skipped": systemone.head_v2_skipped}
                        if getattr(systemone, "head_v2_skipped", 0)
                        else {}
                    ),
                    # fast tables that learn from traffic: tasks, rows logged, the refit worker
                    **(
                        {"fast_table_learning": systemone.learning.health()}
                        if getattr(systemone, "learning", None) is not None and systemone.learning.learners
                        else {}
                    ),
                    "readout_tasks": {
                        t["id"]: {
                            "calibration": bool(t["calibration"].get("applied")),
                            "head": head_applies(t),
                            "head_v2": head_v2_applies(t),
                            # a task's context: its length and digest, never its text
                            **(
                                {"context": {k: v for k, v in t["context"].items() if k != "text"}}
                                if t.get("context")
                                else {}
                            ),
                        }
                        for t in (systemone.task_store.by_key.values() if systemone.task_store else [])
                    },
                }
            }
            if systemone is not None
            else {}
        )
        hidden = getattr(systemone, "hidden_engine", None) if systemone is not None else None
        so.update({"head_engine": hidden.facts()} if hidden is not None else {})
        # registrations deferred until after their responses: pending, and counted (decisio.serve.boundary)
        if facts_register_boundary(engine) == "after" and getattr(engine, "cache_hit_unit", None):
            so["state_boundary"] = engine.registrar.facts()
        # one request at a time through the engine, or the waiting ones together (decisio.serve.combine)
        if hasattr(engine, "concurrency_facts"):
            so["concurrency"] = engine.concurrency_facts()
        return {
            "ok": True,
            **engine.facts(),
            "prompt_format": getattr(engine, "fmt", DEFAULT_FORMAT).facts(),
            **({"base": engine.family.key} if getattr(engine, "family", None) is not None else {}),
            # what this server serves, in one block a run record can quote: the base profile, the temperature each
            # question type gets, and the prompt (decisio.families)
            **({"profile": served_profile(engine, systemone)} if systemone is not None else {}),
            **({"image_engine": image.facts()} if image is not None else {}),
            "images": images_facts(engine, image, systemone),
            **so,
        }

    def answer(req: Request, http_request: HttpRequest):  # FastAPI runs this in a thread
        if req.task is not None:
            raise HTTPException(
                422,
                '"task": /v1/answer reads the engine\'s own rows and applies no registered task; send the request '
                "to /v1/systemone",
            )
        if req.adapter and req.adapter not in engine.adapters:
            raise HTTPException(404, f"unknown adapter {req.adapter!r}; loaded: {sorted(engine.adapters)}")
        try:
            declared = header_questions.parse(req.header_questions)
            questions = req.questions
            if declared is not None:
                asked = [(f"questions[{i}]", [str(q["instructions"]).strip()]) for i, q in enumerate(questions)]
                header_questions.check(declared, asked)
            with layout.using(req.layout):
                if declared is not None and getattr(engine, "fmt", DEFAULT_FORMAT).layout == "header":
                    questions = header_questions.stamp(questions, declared)
                probs, info = engine.answer(req.state, questions, req.adapter)
                used = getattr(engine, "fmt", DEFAULT_FORMAT).layout
        except over.OverLimit as e:
            http_request.scope["decisio_observation"] = {"error": "over_limit"}
            raise HTTPException(422, str(e))
        except layout.LayoutRefused as e:
            raise HTTPException(422, str(e))
        except (KeyError, ValueError, AssertionError) as e:
            raise HTTPException(400, str(e))
        except Exception as e:  # an error vLLM says the request caused (a prompt over the context): a 4xx
            hit = client_error(e)
            if hit is None:
                raise
            raise HTTPException(*hit) from e
        answers = []
        for q, p in zip(req.questions, probs):
            opts = ["yes", "no"] if q.get("kind", "choice") == "noul" else list(q["options"])
            answers.append({"options": opts, "probs": [float(x) for x in p]})
        timing = {**info, "layout": used}  # the layout the rows were built under
        if app.state.observe_requests:
            from decisio.serve.metrics import answer_metadata
            from decisio.serve.systemone import prompt_figures

            stage_names = {
                "server_ms": "engine",
                "waited_ms": "wait",
                "prepare_ms": "prepare",
                "warm_ms": "warm",
                "questions_ms": "questions",
                "readout_ms": "readout",
                "context_ms": "context",
            }
            metadata = {
                "route": "text",
                "stages": {v: info[k] for k, v in stage_names.items() if k in info},
                **info,
                **prompt_figures([info], totals=True),
            }
            http_request.scope["decisio_observation"] = answer_metadata(
                metadata,
                {"answers": {}, "adapter": req.adapter},
                [q.get("kind", "choice") for q in req.questions],
                0,
                0,
            )
        return {"answers": answers, "timing": timing, **({"adapter": req.adapter} if req.adapter else {})}

    # this module has `from __future__ import annotations`, so `req: Request` is the string "Request", which FastAPI
    # cannot resolve for a class local to make_app and reads as a missing query parameter: every POST /v1/answer got
    # a 422 (found by the CPU smoke test; the benches call the engine in-process). Give it the class.
    answer.__annotations__["req"] = Request
    answer.__annotations__["http_request"] = HttpRequest
    app.post("/v1/answer")(answer)

    if systemone is not None:
        from decisio.serve.systemone import add_routes

        add_routes(app, systemone, legacy_metrics=False)
    from decisio.serve.metrics import Monitoring, ObserveRequests, add_monitoring_routes

    if monitoring is None and systemone is not None:
        monitoring = getattr(systemone, "monitoring", None)
        metrics_port = getattr(systemone, "metrics_port", metrics_port)
    monitor = monitoring if monitoring is not None else Monitoring(engine, systemone, health)
    app.state.observe_requests = monitor.enabled or monitor.log_json
    if systemone is not None:
        systemone.observe_requests = app.state.observe_requests
    if app.state.observe_requests:
        app.add_middleware(ObserveRequests, monitoring=monitor)
    if monitor.enabled and metrics_port is None:
        add_monitoring_routes(app, monitor)
    return app


def deep_gemm_guard(backend, environ, allow=False):
    """The served default runs the FP8 MoE on Triton: vLLM's DeepGEMM path gave wrong FP8 results on a Blackwell card
    (RTX PRO 6000). Before vLLM is imported: set VLLM_USE_DEEP_GEMM=0 when it is unset, and refuse to start when it is
    set to anything else, unless the operator allows it (a card where DeepGEMM was verified)."""
    if backend != "vllm":
        return
    value = environ.get("VLLM_USE_DEEP_GEMM")
    if value is None:
        environ["VLLM_USE_DEEP_GEMM"] = "0"
    elif value != "0" and not allow:
        raise SystemExit(
            f"VLLM_USE_DEEP_GEMM={value}: the served default needs 0 (the FP8 MoE on Triton; DeepGEMM is "
            "wrong on Blackwell cards). Unset it, or pass --allow-deep-gemm on a card where it was "
            "verified."
        )


ENGINE_PROCESSES = ("in", "separate")


def engine_process_guard(backend, choice, environ, second_engines=()):
    """--engine-process: where vLLM's engine runs, resolved once. `in` runs it in the server's process
    (VLLM_ENABLE_V1_MULTIPROCESSING=0), where every question of a request is added before the first engine step, so
    --multi-question warm repeats exactly (vllm-project/vllm#59764; EVAL_CARD.md section 4); `separate` is vLLM's own
    arrangement, a process of its own, which starts a step with whatever has arrived, so a batched request's questions
    do not always share a step and warm can move between repeats.

    The default (choice None) resolves to `in` for a single-engine server and to `separate` when a second engine is
    configured (`second_engines`: two vLLM engines in one process failed every request on the card, so `in` is refused
    with one), or when the environment already asks vLLM for its engine process (VLLM_ENABLE_V1_MULTIPROCESSING=1).
    Gates for the default: runs/2026-10-05_engine-death-gates. Before vLLM reads it, sets the variable for `in`;
    refuses an explicit `separate` when the variable already says 0, so /health never misreports.
    Returns (the arrangement, why), the arrangement None off vLLM (the CPU stand-in and MLX run in the server's
    process anyway)."""
    if backend != "vllm":
        if choice == "in":
            raise SystemExit("--engine-process in is for --backend vllm (the other backends run in the server process)")
        return None, f"--backend {backend} runs in the server's process"
    if choice is None:
        if second_engines:
            choice, why = "separate", f"the default with a second engine ({', '.join(second_engines)})"
        elif environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "1":
            choice, why = "separate", "the default with VLLM_ENABLE_V1_MULTIPROCESSING=1"
        else:
            choice, why = "in", "the default for a single-engine server"
    else:
        why = f"--engine-process {choice}"
    if choice == "in":
        if second_engines:
            raise SystemExit(
                f"--engine-process in runs one vLLM engine in the server's process; {', '.join(second_engines)} would "
                "start a second one there, which fails on the card: use --engine-process separate (the default with "
                "a second engine)"
            )
        environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        return "in", why
    if environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0":
        raise SystemExit(
            "VLLM_ENABLE_V1_MULTIPROCESSING=0 runs the engine in the server's process: pass --engine-process in, or "
            "unset it"
        )
    return "separate", why


def resolve_multi_question(family, choice, engine_process, backend=None):
    """--multi-question's default: the base profile's (gemma-4-31b: warm), when the engine runs in the server's process
    (engine_process `in`, or None off vLLM), where a warm request repeats exactly; sequential otherwise and on the
    other bases. The 31B's warm default passed its gate: no choice changed against sequential on the suite, JevBench
    and travel, the largest probability difference 0.0073 (runs/2026-10-05_engine-death-gates)."""
    if backend == "mlx":  # the MLX engine continues each question from a copy of the shared prefix (mlx_engine)
        return "sequential"
    if choice is not None:
        return choice
    profile = getattr(family, "multi_question", "sequential")
    return profile if engine_process in ("in", None) else "sequential"


def resolve_register_boundary(family, choice, prefix_caching=True):
    """--register-boundary's default: the base profile's (before on both Gemma bases: on the 31B registering after the
    response cost a third of its throughput under load, runs/2026-10-06_latency-585w; on the 12B, after from 0.9.0 to
    0.11.0, a request that follows another waited behind the previous state's registration); off when vLLM's
    prefix cache is off (`--engine '{"enable_prefix_caching": false}'`), where a registration has nowhere to go.
    Asking for after or before with the cache off is refused (boundary_needs_cache, before the weights load)."""
    if choice is not None:
        return choice
    if not prefix_caching:
        return "off"
    return getattr(family, "register_boundary", "after")


def boundary_needs_cache(choice, engine_json) -> str | None:
    """Why --register-boundary `choice` cannot be served with `--engine` `engine_json`, or None: a registration
    lives in vLLM's prefix cache, so after or before with the cache turned off is refused at start."""
    if choice in ("after", "before") and json.loads(engine_json or "{}").get("enable_prefix_caching") is False:
        return (
            f"--register-boundary {choice} registers a state in vLLM's prefix cache, which --engine turns off "
            '("enable_prefix_caching": false); use --register-boundary off, or leave the cache on'
        )
    return None


MODEL_CLASSES = ("hidden-readout", "text-only", "view")


TEXT_SHARE = 0.90  # the text engine's share of the card when it is the only engine
IMAGE_PAIR = (0.47, 0.49)  # the shares of the text and image engines that were measured side by side on one card
IMAGE_PAIR_LIMIT = 0.96  # the largest total of the two that is vouched for: the measured pair (EVAL_CARD section 1)


def resolve_image_model(args):
    """The revision the `--image-model` engine loads at, checked before any engine is built: `--image-model-revision`,
    else the pin of the base whose checkpoint the image model is, else None (the hub's head). The checkpoint's
    config.json is read at that revision and its base resolved here, so a checkpoint no base serves, or one whose
    config cannot be read (offline, and the revision not in the cache), stops the start in seconds instead of after the
    text engine's compile. Returns the revision."""
    from decisio.families import family_of, pinned_revision

    if not args.image_model:
        return None
    revision = pinned_revision(args.image_model, getattr(args, "image_model_revision", None))
    family = family_of(args.image_model, revision, lenient=args.backend == "hf")
    if family.key in ("qwen3.5-9b", "qwen3.8-27b"):
        raise ValueError(
            f"--image-model: {family.key} uses its own prompt and image temperature; "
            f"start a separate server with --base {family.key} --images on"
        )
    return revision


def resolve_memory_shares(text, image, image_model, one_engine=False, backend="vllm"):
    """(the text engine's share of the card, the image engine's) from the flags (None where not given).

    Alone, the text engine takes 0.90. With `--image-model` as a second engine the two share the card: the defaults
    are the measured pair, 0.47 and 0.49. A pair whose total is over 1.0 cannot fit and is refused; so is a pair with
    a default in it that is over the measured pair's 0.96 (the text engine given at 0.90 beside the image engine's
    default 0.49), since the default is not the operator's choice. A pair the operator gave in full is theirs up to 1.0,
    and vLLM tells whether it fits. A refusal comes before either engine is built, with both shares and where each came
    from. With `--one-engine` the image engine is the only one and takes the text share. Raises ValueError."""
    if not image_model or one_engine or backend != "vllm":
        return (TEXT_SHARE if text is None else text), (IMAGE_PAIR[1] if image is None else image)
    t, i = (IMAGE_PAIR[0] if text is None else text), (IMAGE_PAIR[1] if image is None else image)
    total = round(t + i, 6)
    defaulted = text is None or image is None
    if total > 1.0 or (defaulted and total > IMAGE_PAIR_LIMIT):
        raise ValueError(
            f"--image-model: the text engine ({t:.2f}, {'given' if text is not None else 'default'}) and the image "
            f"engine ({i:.2f}, {'given' if image is not None else 'default'}) share the card and need {total:.2f} of "
            f"it together; the measured pair is {IMAGE_PAIR[0]} and {IMAGE_PAIR[1]} ({IMAGE_PAIR_LIMIT:.2f}). "
            "Set --gpu-memory-utilization and --image-gpu-memory-utilization to fit, or --one-engine to serve both "
            "routes from the image engine"
        )
    return t, i


def resolve_head_mode(model_class, one_engine=False, family=None):
    """The text engine's model class and whether the intent head reads its hidden state from it, from the command line.
    Returns (model_class, head_mode), head_mode one of:

      "single-engine"   the default: the text engine runs decisio's hidden-readout class and the head's hidden state is
                        read from it (`single_engine_reader`: in the question's own request with an in-process
                        engine and one tensor-parallel rank, through reserved logit columns otherwise)
      None              no head: --model-class view or text-only, --one-engine or a base without a head-capable
                        class; a registered task then gets calibration only"""
    if one_engine:
        return None, None
    if family is not None and not family.classes:
        if model_class not in (None, "view"):
            raise ValueError(f"{family.key} serves its own class (--model-class view), without the intent head")
        return "view", None
    if model_class is None:
        model_class = "hidden-readout"
    if model_class not in MODEL_CLASSES:
        raise ValueError(f"--model-class must be one of {MODEL_CLASSES}")
    return model_class, "single-engine" if model_class == "hidden-readout" else None


def resolve_pad_policy(backend, pad_policy=None):
    """--pad-policy's default by backend. vLLM: always, the served prompts (its hybrid prefix cache needs the block
    boundary). MLX: none, gated at 6 bits against the FP8 records (runs/2026-10-02_mlx-backend, 6bit_none): MLX's cache
    needs no padding, so its prompts differ from the vLLM path's by the padding only, a question asked alone and inside
    a request is one prompt, and a single question costs about half the time."""
    if pad_policy is not None:
        return pad_policy
    return "none" if backend == "mlx" else "always"


def resolve_images(args) -> int | None:
    """`--images` and `--image-budget`: the soft-token budget the engine reads images at (None with images off; on
    Qwen3.5-4B the most tokens a picture may take, the processor's upper pixel bound), or ValueError for a server that
    cannot read images. Images are read by the engine that reads text on the bases with an image route
    (`Family.image_route`): the Gemma and dense Qwen image bases, on the vLLM server and (except Qwen3.8-27B)
    on a Mac (`--backend mlx`, decisio.serve.mlx_images and decisio.serve.mlx_qwen_images), from a conversion
    that keeps the vision weights or
    with the base's vision add-on.
    The Qwen MoE base keeps `--image-model`, and a head-capable class of the 31B has no multimodal form yet on vLLM."""
    from decisio.families import read_config
    from decisio.serve import image_marks

    images = getattr(args, "images", "off")
    budget = getattr(args, "image_budget", None)
    if getattr(args, "vision_weights", None) and not (images == "on" and args.backend == "mlx"):
        raise ValueError("--vision-weights is for --backend mlx with --images on")
    if images != "on":
        if budget is not None:
            raise ValueError("--image-budget needs --images on")
        return None
    fam = args.family
    if args.backend not in ("vllm", "mlx"):
        raise ValueError(f"--images on is for the vLLM server and --backend mlx, not --backend {args.backend}")
    route = getattr(fam, "image_route", "")
    if not route:
        raise ValueError(
            f"--images on is for the Gemma bases and Qwen3.5-4B/9B or Qwen3.8-27B (this is {fam.key}); "
            "the Qwen MoE base reads images "
            "with --image-model"
        )
    for flag, given in (
        ("--image-model", args.image_model),
        ("--one-engine", args.one_engine),
        ("--mode packed", args.mode == "packed"),
    ):
        if given:
            raise ValueError(f"--images on does not combine with {flag}: one engine reads text and images")
    if budget is None and route == "qwen":
        budget = fam.image_budget  # Qwen's processor sizes a picture by its pixels: the budget is its upper bound
    if budget is None:
        budget = fam.image_budget or image_marks.DEFAULT_BUDGET
    budgets = image_marks.BUDGETS
    if route == "qwen" and fam.image_budget not in budgets:
        budgets = (*budgets, fam.image_budget)
    if budget not in budgets:
        raise ValueError(f"--image-budget {budget}: one of {', '.join(map(str, budgets))}")
    image_marks.check_budget_fits_window(
        budget,
        image_marks.image_window_limit(
            read_config(args.model, getattr(args, "revision", None)) if getattr(args, "model", None) else {}
        ),
    )
    if fam.classes.get("hidden-readout") == "DecisioGemma4HiddenReadout":
        # the 31B's head-capable class is text-only (no vision tower): an explicit request for it is refused, and
        # with no --model-class the server takes the checkpoint's own multimodal class instead of that default
        # (engine_kwargs, text-only with images on), so --images on starts as documented, without the head
        if args.model_class == "hidden-readout":
            raise ValueError(
                "--images on: the 31B's head-capable class has no image form yet; serve images without the head "
                "(leave out --model-class, or give --model-class text-only)"
            )
        if args.model_class is None:
            args.model_class = "text-only"
    return budget


def with_residual_head(engine_json: str, setting: str, base: str, backend: str = "vllm") -> str:
    """--engine's JSON with what `--residual-head on` adds: on vLLM, layer 36 in `additional_config`'s tap layers and
    state-mean layers, merged into the setting in effect (the default, or a user's --engine), each layer once, every
    other key kept. `off` returns the setting unchanged; a base the head is not measured on is refused (ValueError);
    on another backend nothing is added (a Mac reads the state mean without an engine setting)."""
    from decisio.readout import residual_head
    from decisio.vllm_plugin import tap

    if setting != "on":
        return engine_json
    if base not in residual_head.BASES:
        raise ValueError(
            f"--residual-head on: the residual head is measured on Gemma 4 12B only (bases "
            f"{', '.join(sorted(residual_head.BASES))}); this server runs {base}"
        )
    if backend != "vllm":
        return engine_json
    kw = json.loads(engine_json)
    extra = dict(kw.get("additional_config") or {})
    for key in (tap.CONFIG_KEY, tap.STATE_MEAN_KEY):
        layers = [int(x) for x in extra.get(key) or ()]
        extra[key] = layers if residual_head.LAYER in layers else [*layers, residual_head.LAYER]
    kw["additional_config"] = extra
    return json.dumps(kw)


def metrics_engine_kwargs(args, primary=True):
    kw = json.loads(args.engine)
    if hasattr(args, "vllm_metrics"):
        # A second LLM's Prometheus logger unregisters the first LLM's metrics in this process.
        kw["disable_log_stats"] = not (primary and args.metrics == "on" and args.vllm_metrics == "on")
    return kw


def engine_kwargs(args) -> dict:
    """`LLM(...)` keyword arguments of the text engine: --engine's JSON, plus decisio's model class when one is chosen
    (registered here for this process; vLLM's engine processes load the plugin through its entry point)."""
    kw = metrics_engine_kwargs(args)
    if args.model_class == "view":
        return kw
    import decisio.vllm_plugin as plugin

    if not plugin.installed_entry_point():
        raise SystemExit(
            "--model-class needs decisio's vLLM plugin installed (pip install -e .): vLLM's engine "
            "processes find it through the package's entry point, not through PYTHONPATH"
        )
    if not plugin.register():
        raise SystemExit(f"--model-class needs vllm=={plugin.SUPPORTED_VLLM}; found {plugin.vllm_version()}")
    from decisio.families import family_of

    # the server's own arguments carry the resolved family; a caller that builds its own (the GPU tests, the benchmarks)
    # gives the checkpoint (`model`, `revision`), and the family is read from its config.json (Qwen when none is given)
    family = getattr(args, "family", None)
    if family is None:
        family = family_of(getattr(args, "model", None), getattr(args, "revision", None))
    if args.model_class == "hidden-readout":
        from decisio.vllm_plugin.hidden import ENV_START

        # the base's reserved range, inherited by vLLM's engine processes (an explicit environment value wins)
        os.environ.setdefault(ENV_START, str(family.hidden_start))
        kw = {**kw, "max_logprobs": 1024}  # a head question reads up to 1,024 columns per request
    arch = model_arch(family, args.model_class, getattr(args, "images", "off"))
    if arch is None:  # the base's own class, unmodified (Gemma's text path; with images on, the multimodal class)
        return kw
    if tap_enabled(args, arch):
        kw = tap_engine_kwargs(kw)
    return {**kw, **plugin.engine_kwargs(arch)}


def model_arch(family, model_class, images="off"):
    """The architecture an engine of `family` is built under for `--model-class model_class`: the base's class, or with
    `--images on` its multimodal form (`Family.image_classes`). None is the checkpoint's own class, unmodified: with
    images on, a text-only class stands for the checkpoint's multimodal class (the 31B), as does a base without image
    classes of its own."""
    if images == "on" and getattr(family, "image_classes", None):
        return family.image_classes.get(model_class)
    if images == "on" and model_class == "text-only":
        return None  # the checkpoint's own multimodal class, with its vision tower (the 31B), as one engine
    return family.classes[model_class]


def tap_enabled(args, arch=None) -> bool:
    """Whether the head reads its hidden state in the question's own request (decisio.vllm_plugin.tap): the vLLM
    server, a base whose hidden-readout class carries the tap (every base's: `tap.TapReadout`), the engine in this
    process, where the tap's store is, and one tensor-parallel rank (the sharded sampler reorders the rows). Otherwise
    the head reads the reserved logit columns, which the class writes as well."""
    import decisio.vllm_plugin as plugin

    if arch is None:
        family, model_class = getattr(args, "family", None), getattr(args, "model_class", None)
        if family is not None and model_class in (getattr(family, "classes", None) or {}):
            arch = model_arch(family, model_class, getattr(args, "images", "off"))
    tapped = {
        plugin.GEMMA4_HIDDEN_READOUT,
        plugin.GEMMA4_MM_HIDDEN_READOUT,
        plugin.HIDDEN_READOUT,
        plugin.QWEN_DENSE_HIDDEN_READOUT,
        plugin.QWEN_DENSE_IMAGE_HIDDEN_READOUT,
    }
    try:
        tp = int((json.loads(getattr(args, "engine", None) or "{}") or {}).get("tensor_parallel_size") or 1)
    except (TypeError, ValueError):
        tp = 1
    return (
        arch in tapped
        and getattr(args, "backend", "vllm") == "vllm"
        and getattr(args, "engine_process", None) == "in"
        and tp == 1
    )


def single_engine_reader(engine, args):
    """The vLLM single-engine head reader: the tap (one request per head question) where `tap_enabled`, the reserved
    logit columns otherwise."""
    from decisio.serve import hidden_engine as he

    if tap_enabled(args):
        from decisio.vllm_plugin import tap

        # the layers the engine was built with (--engine's additional_config, as the class reads them) and those of
        # them averaged over the state's tokens
        extra = tap_engine_kwargs(json.loads(getattr(args, "engine", None) or "{}"))["additional_config"]
        return he.TapHidden(
            engine,
            layers=tuple(sorted({int(x) for x in extra[tap.CONFIG_KEY]})),
            state_mean_layers=tuple(extra.get(tap.STATE_MEAN_KEY, ())),
            state_mean_cache=extra.get(tap.STATE_MEAN_CACHE_KEY, "isolated"),
        )
    return he.SingleEngineHidden(engine, args.model, revision=args.revision)


def tap_engine_kwargs(kw: dict) -> dict:
    """The hidden-state tap's engine arguments added to `kw` (decisio.vllm_plugin.tap): its logits processor beside any
    the caller names, and its layer set in additional_config, which vLLM's compiled graph is keyed on (the final state
    alone unless the caller's additional_config names layers)."""
    from decisio.vllm_plugin import tap

    procs = list(kw.get("logits_processors") or [])
    if tap.PROCESSOR not in procs:
        procs.append(tap.PROCESSOR)
    extra = dict(kw.get("additional_config") or {})
    extra.setdefault(tap.CONFIG_KEY, [])
    return {**kw, "logits_processors": procs, "additional_config": extra}


KV_CACHE_DTYPES = ("auto", "fp8")


def resolve_context(family, max_model_len, kv_cache_dtype, backend="vllm", image_model=None):
    """(max_model_len, kv_cache_dtype) for the text engine from `--max-model-len` and `--kv-cache-dtype`, or ValueError.
    Given `--max-model-len`, that length (above 32,768 up to the base's ceiling, `Family.context_ceiling`: the 12B
    65,536, the 31B 98,304, the Qwen base 32,768; the vLLM server only, and not with the image engine, which is built
    for 32,768). Not given, on the vLLM server without `--image-model`, on a base whose ceiling is above 32,768: an
    `AutoContext`, the largest length that fits this card up to the ceiling (decisio.serve.context); everywhere else
    32,768 tokens, the length every record was measured at (docs/running.md, "The context length").
    `kv_cache_dtype` is None for vLLM's own choice (the model's dtype) or "fp8", which halves the KV cache and changes
    the numerics."""
    ceiling = getattr(family, "context_ceiling", 32768)
    if max_model_len is None and backend == "vllm" and not image_model and ceiling > FLOOR:
        if kv_cache_dtype not in (None, *KV_CACHE_DTYPES):
            raise ValueError(f"--kv-cache-dtype: one of {', '.join(KV_CACHE_DTYPES)}")
        return AutoContext(ceiling), (None if kv_cache_dtype in (None, "auto") else kv_cache_dtype)
    n = 32768 if max_model_len is None else int(max_model_len)
    if n < 1024:
        raise ValueError(f"--max-model-len {n}: a context of at least 1,024 tokens")
    if n > 32768:
        if backend != "vllm":
            raise ValueError(f"--max-model-len above 32,768 is for the vLLM server, not --backend {backend}")
        if image_model:
            raise ValueError(
                "--max-model-len above 32,768 does not combine with --image-model: the image engine serves 32,768"
            )
        ceiling = getattr(family, "context_ceiling", 32768)
        if n > ceiling:
            raise ValueError(
                f"--max-model-len {n:,}: the {family.key} base is documented to {ceiling:,} tokens "
                "(a longer context is not measured; docs/running.md, 'The context length')"
            )
    if kv_cache_dtype not in (None, *KV_CACHE_DTYPES):
        raise ValueError(f"--kv-cache-dtype: one of {', '.join(KV_CACHE_DTYPES)}")
    if kv_cache_dtype and kv_cache_dtype != "auto" and backend != "vllm":
        raise ValueError(f"--kv-cache-dtype {kv_cache_dtype} is for the vLLM server, not --backend {backend}")
    return n, (None if kv_cache_dtype in (None, "auto") else kv_cache_dtype)


def facts_register_boundary(engine):
    """Where a single question registers its state's boundary (--register-boundary), or None on a base that does not."""
    fam = getattr(engine, "family", None)
    return getattr(engine, "register_boundary", None) if getattr(fam, "register_state_boundary", False) else None


RESERVED_MIN = 8  # reserved ids a question's reasoning must hold, and be half of it, to count as the readout bug
HIDDEN_SIZE_MAX = 8192  # wider than any served base's hidden size: the tripwire's window above `hidden_start`


def images_facts(engine, image_engine=None, systemone=None) -> dict:
    """What /health says of image input: on or off, and how; `box`, whether this server answers a Box question
    (`"type": "box"`): true on a base that answers Box (`Family.box`) with `--images on` whose engine writes boxes
    (false on a Mac with a Gemma base), serving no second image engine. With `--images on` the engine that reads text
    reads the pictures too (its budget and the most images a request may carry); with `--image-model` a second engine
    does, and `box` is false."""
    box = bool(
        systemone is not None
        and systemone.reads_images_itself()
        and getattr(engine, "images_enabled", False)
        and getattr(engine, "box_enabled", True)
        and getattr(getattr(engine, "family", None), "box", True)
    )
    if getattr(engine, "images_enabled", False):
        return {**engine.image_facts(), "box": box}
    if image_engine is not None:
        return {
            "enabled": True,
            "route": "second engine (--image-model)",
            "max_images": getattr(image_engine, "max_images", None),
            "prompt": getattr(image_engine, "image_prompt", "placed"),
            "box": False,
        }
    return {"enabled": False, "box": False}


def served_profile(engine, systemone) -> dict:
    """The base profile in effect and the settings it resolved to: the base, the temperature each question type is
    served at (the global one where a type has none of its own), and the prompt, yes/no rendering, option rendering and
    multi-question scoring."""
    fam = getattr(engine, "family", None)
    fmt = getattr(engine, "fmt", DEFAULT_FORMAT)
    return {
        "base": fam.key if fam is not None else None,
        "checkpoint": getattr(engine, "model_name", None),
        "revision": getattr(engine, "revision", None),
        "quantization_on_load": getattr(fam, "quantization", None),
        "engine_process": getattr(engine, "engine_process", None),
        "temperatures": {q: systemone.temperature_of(q) for q in ("choice", "noul", "score")},
        **({"choice_bands": systemone.choice_bands} if systemone.choice_bands else {}),
        **({"think_temperatures": systemone.think_temperatures} if systemone.think_temperatures else {}),
        "prompt": {
            **fmt.facts(),
            "system_prompt": bool(getattr(fmt, "system_prompt", False)),
            "noul_rendering": systemone.noul_rendering,
            "describe_options": systemone.describe_options,
            "multi_question": getattr(engine, "multi_question", None),
            "register_boundary": facts_register_boundary(engine),
            "pad_policy": getattr(engine, "pad_policy", None),
            "pad_unit": getattr(engine, "pad_unit", None),
        },
    }


def base_line(fam, model, backend="vllm", tuned=False) -> str:
    """The start-up line that says which base, and in which precision, the server serves: where one checkpoint has two
    precisions (the 12B), a wrong pick would otherwise serve the other one without a word."""
    if backend != "vllm":
        how = f"as {backend} loads it"
    elif fam.quantization:
        how = f"quantized to {fam.quantization.upper()} on load"
    elif fam.precision == "fp8":
        how = "stored FP8, loaded as stored"
    else:
        how = "as the checkpoint stores it"
    precision = f"{fam.precision}, " if fam.precision else ""
    line = f"BASE {fam.key} ({precision}{how}) from {model}"
    # served at the base's own temperatures (a tuned repository brings its own, fitted on its reads): nobody should
    # read these answers as calibrated on FP8
    if fam.precision == "fp8" and not tuned:
        line += f"; temperatures {fam.temperature} fitted on the bf16 12B's reads, not refitted on FP8"
    return line


def resolve_base(args):
    """(family, PromptFormat) from the command line (decisio.families): --base, else the base --model's config.json
    names; the base's checkpoint when --model is not given; its pinned revision whenever the checkpoint is the base's
    own and no --revision was given, however the checkpoint was named; and the base's value for every setting left
    unset (--pad-to, --served-name, --noul-rendering, the prompt format, the temperatures)."""
    from decisio import hub
    from decisio.families import (
        BASES,
        DEFAULT_BASE,
        FAMILIES,
        as_loaded,
        declares_fp8,
        family_of,
        matches,
        pinned_revision,
        read_config,
        refuse_e4b,
    )

    refuse_e4b(args.base)
    repo = None
    if args.base is not None and args.base not in BASES:
        # a decisio repository (decisio.hub): its weights are the checkpoint, its file names the base
        if not hub.is_repository(args.base):
            raise ValueError(
                f"--base {args.base!r} is neither a base ({', '.join(sorted(BASES))}) nor a repository "
                "(owner/name[@revision], or a directory holding decision_config.json)"
            )
        if args.model is not None:
            raise ValueError("--base <repository> serves that repository's weights; do not combine it with --model")
        repo = hub.open_repository(args.base, args.revision)
        if repo.mlx and args.backend != "mlx":
            raise ValueError(
                f"{repo.name}: its weights are an MLX conversion, Apple silicon's format; serve it with --backend mlx "
                "(docs/running.md)"
            )
        if args.backend == "mlx" and repo.config.get("weights", {}).get("dtype") == "fp8_e4m3":
            raise ValueError(
                f"--backend mlx cannot load {repo.name}: its weights are FP8, vLLM's format; "
                f"give --model an MLX conversion of {repo.base} (docs/running.md)"
            )
        args.base, args.model, args.revision = repo.base, repo.model, repo.revision
    elif args.base is None and args.model is None and args.backend == "vllm":
        args.base = DEFAULT_BASE  # neither given: the default base (the CPU stand-in and MLX always name a checkpoint)
    if repo is None and args.backend == "vllm" and args.base in BASES and args.model is None and args.revision is None:
        source = hub.default_source(args.base)  # the base's own key, no checkpoint named: its repository, if it has one
        if source:
            repo = hub.open_repository(source)
            args.base, args.model, args.revision = repo.base, repo.model, repo.revision
    if args.backend == "mlx" and args.model is None:
        raise ValueError("--backend mlx needs --model, an MLX conversion of the base (docs/design/mlx-backend.md)")
    if args.base is not None:
        fam = BASES[args.base]
        fp8_weights = (
            fam.quantization == "fp8" or fam.precision == "fp8"
        )  # the base's own checkpoint, stored or on load
        given = args.model is not None
        if not given:
            args.model = fam.model
        args.revision = pinned_revision(args.model, args.revision)
        if given:  # a checkpoint that declares another base's model type is refused; an unknown one is taken as given
            refuse_e4b(args.model)
            cfg = read_config(args.model, args.revision)
            refuse_e4b(args.model, cfg)
            fp8_weights = fp8_weights or declares_fp8(cfg)
            mt = cfg.get("model_type")
            # the same checkpoint in another precision (the 12B's two) is not another base's
            other = None
            if not matches(fam, cfg):
                other = next((f for f in FAMILIES if matches(f, cfg) and f.model != fam.model), None)
            if other is not None:
                raise ValueError(f"--base {args.base}, but --model {args.model} is a {other.key} checkpoint ({mt})")
            fp8 = next((f for f in FAMILIES if f.model == fam.model and f.precision == "fp8"), None)
            if fam.precision == "bf16" and fp8 is None and declares_fp8(cfg):
                # the 31B in bf16 has no FP8 sibling with a precision label: the default 31B is the one that loads FP8
                other = next(f for f in FAMILIES if f.model == fam.model and f is not fam)
                raise ValueError(
                    f"--base {args.base}, but --model {args.model} declares FP8 weights: "
                    f"serve it with --base {other.key}"
                )
            if fam.precision == "bf16" and fp8 is not None and declares_fp8(cfg):
                # served under the bf16 profile, its FP8 weights would be reported, keyed and certified as bf16
                raise ValueError(
                    f"--base {args.base}, but --model {args.model} declares FP8 weights: serve it with --base {fp8.key}"
                )
            if repo is not None and fam.precision == "fp8" and not declares_fp8(cfg):
                # its file says FP8 weights stored, so the repository path would not quantize them on load: bf16
                # weights would then be served, keyed and certified as the FP8 base
                bf16 = next(f.key for f in FAMILIES if f.model == fam.model and f.precision == "bf16")
                raise ValueError(
                    f"{repo.name}: its {hub.FILE} is a {fam.key} repository, but its config.json declares no FP8 "
                    f"weights: a bf16 checkpoint is served as {bf16}"
                )
            fam = as_loaded(fam, cfg)  # a stored FP8 checkpoint is not quantized again on load
    else:
        if args.model is None:
            raise ValueError("give --model or --base")
        args.revision = pinned_revision(args.model, args.revision)
        fam = family_of(args.model, args.revision, lenient=args.backend == "hf")  # the stand-in takes any small model
        fp8_weights = (
            fam.quantization == "fp8" or fam.precision == "fp8" or declares_fp8(read_config(args.model, args.revision))
        )
    if args.backend == "mlx" and fam.vllm_only:
        if fam.key == "qwen3.8-27b":
            raise ValueError(
                "--backend mlx does not serve qwen3.8-27b: its 6-bit conversion exceeded the Mac memory guard; "
                "serve it with --backend vllm (docs/running.md)"
            )
        raise ValueError(
            f"--backend mlx does not serve {fam.key}: bf16 weights of that size are vLLM's; serve an MLX conversion of "
            "the 31B with --base gemma-4-31b (docs/running.md)"
        )
    if args.backend == "mlx" and fam.precision == "fp8":
        raise ValueError(
            f"--backend mlx does not serve {fam.key}: FP8 is vLLM's format; serve an MLX conversion of the 12B with "
            "--base gemma-4-12b (docs/running.md)"
        )
    if args.backend == "mlx" and repo is None and declares_fp8(read_config(args.model, args.revision)):
        # a repository was checked by its decision_config.json above; any other checkpoint, by its own config.json
        raise ValueError(
            f"--backend mlx cannot load {args.model}: its config.json declares FP8 quantization, vLLM's format; "
            f"give --model an MLX conversion of {fam.key} (docs/running.md)"
        )
    args.fp8_weights = fp8_weights  # the weights are served in FP8 (stored or quantized on load): precision_casts
    args.repository = None
    if (getattr(args, "read_twice_under", None) or 0) < 0:
        raise SystemExit("--read-twice-under must be 0 (off) or a token count")
    if (getattr(args, "read_twice_max_questions", None) or 0) < 0:
        raise SystemExit("--read-twice-max-questions must be 0 (no cap) or a number of questions")
    if (getattr(args, "read_twice_max_questions", None) or 0) and not (getattr(args, "read_twice_under", None) or 0):
        raise SystemExit("--read-twice-max-questions limits --read-twice-under, which is off")
    if repo is not None:
        hub.verify(repo, fam)
        fam = hub.serve_family(fam, repo)
        if (
            fam.key == "gemma-4-31b"
            and args.backend == "vllm"
            and not repo.tuned
            and repo.name == hub.REPOSITORIES[fam.key]
            and repo.revision == hub.GEMMA4_31B_STOCK_FP8_REVISION
        ):
            # This calibration was measured on the stock stored FP8 checkpoint.
            fam = replace(fam, large_calibration_types=("choice", "noul"))
        if repo.tuned:
            # a tuned model reads differently from the checkpoint it came from: its tasks are its own, named for the
            # repository and its defaults, so a task fitted on the base is not applied to it and the other way round
            args.model_identity = f"{os.path.basename(os.path.normpath(repo.name))}@{repo.defaults_sha256[:12]}"
        else:
            # tasks are named for the checkpoint a repository copies, so those fitted on either serve on both
            args.model_identity = os.path.basename(os.path.normpath(repo.config["source"]["repository"]))
        args.repository = repo.facts()
    args.layout_default = fam.layout
    args.layout_tuned = bool(repo is not None and repo.tuned)
    args.layout_recorded = (repo.defaults or {}).get("layout") if args.layout_tuned else None
    args.flavor_report = None
    flavor = None
    if getattr(args, "flavor", None):
        if repo is not None and repo.tuned:
            raise ValueError(
                f"--flavor {args.flavor} with the tuned repository {repo.name}: the flavors of a tuned model are named "
                "after its training shows where it helps; serve it with its own defaults"
            )
        flavor = flavors.flavor_of(fam.key, args.flavor)
        given = flavors.snapshot(args)
        flavors.apply_settings(args, flavor)
    elif repo is not None and repo.tuned and repo.flavor:
        # a tuned repository that is a flavor: the repository's own values (decisio.hub), named and reported like one
        flavor = flavors.from_repository(repo)
        given = flavors.snapshot(args)
        for k in ("read_twice_under", "read_twice_max_questions"):
            if getattr(args, k, None) is None and getattr(flavor, k):
                setattr(args, k, getattr(flavor, k))
        if args.served_name is None:
            args.served_name = flavor.served_name
    fmt = PromptFormat(
        tail=args.prompt_tail or fam.prompt_tail,
        slot=args.answer_slot or fam.answer_slot,
        variants=args.label_variants or fam.label_variants,
        system_prompt=fam.system_prompt if args.system_prompt is None else args.system_prompt,
        layout=getattr(args, "layout", None) or "plain",
        read_twice_under=getattr(args, "read_twice_under", None) or 0,
        read_twice_max_questions=getattr(args, "read_twice_max_questions", None) or 0,
    )
    if args.pad_to is None:
        args.pad_to = fam.pad_to
    if args.served_name is None:
        args.served_name = fam.served_name
    if args.noul_rendering is None:
        args.noul_rendering = fam.noul_rendering
    if args.temperature is None:
        args.temperature = fam.temperature
    given_temperatures = {t: getattr(args, f"temperature_{t}", None) is not None for t in ("choice", "noul", "score")}
    apply_repository_defaults(args, repo)
    apply_temperatures_file(args, given_temperatures)
    if flavor is not None:
        if repo is None or not repo.tuned:  # a tuned repository's temperatures were applied from its defaults above
            flavors.apply_temperatures(args, flavor)
        args.flavor_report = flavors.flavor_report(flavor, given)
    apply_profile_temperatures(args, fam)
    if args.temperature_choice is None:
        args.temperature_choice = fam.choice_temperature
    return fam, fmt


def apply_profile_temperatures(args, fam) -> None:
    """The base profile's per-type temperatures (yes/no, score) and choice bands, the last word of the precedence
    (a flag, `--temperatures-file`, a tuned repository's defaults, then this): a type is filled only where nothing
    gave one, and the bands only where nothing gave a choice temperature or bands, so a tuned model keeps what it
    was fitted with. Sets `args.profile_temperatures` (what the profile contributed, None when nothing) for the
    start-up line."""
    from decisio.families import check_profile_temperatures

    check_profile_temperatures(fam)
    applied: dict = {}
    for qtype in ("noul", "score"):
        if getattr(args, f"temperature_{qtype}", None) is None and qtype in fam.temperatures:
            setattr(args, f"temperature_{qtype}", float(fam.temperatures[qtype]))
            applied[qtype] = float(fam.temperatures[qtype])
    if fam.choice_bands and getattr(args, "temperature_choice", None) is None and not args.choice_bands:
        args.choice_bands = {b: float(t) for b, t in fam.choice_bands.items()}
        applied["choice_bands"] = dict(args.choice_bands)
    args.profile_temperatures = applied or None


def apply_temperatures_file(args, given: dict) -> None:
    """`--temperatures-file FILE` (a decisio.adapter/1 file, as `python -m decisio.serve.adapter_temperatures fit`
    writes it, fitted on this layout's reads): its temperatures per question type and its choice bands for the base.
    Precedence: a flag (`given`: the --temperature-<type> flags the command line gave), then the file, then the
    repository's defaults, then the base's profile. `--temperature-choice X` is one number for every choice question,
    so it drops the file's bands. Sets `args.temperatures_file_facts` (the file and its sha256) for the start-up
    line and /health."""
    args.temperatures_file_facts = None
    path = getattr(args, "temperatures_file", None)
    if not path:
        return
    import hashlib

    try:
        doc = adapter_temperatures.read(path)
    except adapter_temperatures.AdapterFileError as e:
        raise SystemExit(f"--temperatures-file: {e}")
    applied = {}
    for qtype in ("choice", "noul", "score"):
        if given[qtype]:
            continue
        if qtype in doc["temperatures"]:
            setattr(args, f"temperature_{qtype}", float(doc["temperatures"][qtype]))
            applied[qtype] = float(doc["temperatures"][qtype])
    if doc["choice_bands"] and not given["choice"]:
        args.choice_bands = {b: float(t) for b, t in doc["choice_bands"].items()}
        applied["choice_bands"] = dict(args.choice_bands)
    elif doc["choice_bands"]:
        applied["choice_bands_dropped_by"] = "--temperature-choice"
    args.temperatures_file_facts = {
        "file": str(path),
        "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "applied": applied,
        **({"layout": doc["layout"]} if doc.get("layout") else {}),
    }


def _box_confidence(args):
    """The Box confidence map the server loads: `--box-confidence`, else `box_confidence.json` in the model's folder,
    else the identity (the confidence then says it is not calibrated)."""
    from decisio.readout.box import load_confidence_map

    path = getattr(args, "box_confidence", None)
    if path and not Path(path).is_file():
        raise SystemExit(f"--box-confidence: {path} is not a file")
    try:
        return load_confidence_map(path or (args.model if Path(str(args.model)).is_dir() else None))
    except (ValueError, KeyError) as e:
        raise SystemExit(f"--box-confidence: {e}")


def apply_repository_defaults(args, repo) -> None:
    """What a tuned repository (`/2`) gives a plain request: its temperatures, choice bands and commit setting, where
    the command line gave none. Precedence: a flag, then the repository's `defaults`, then the base's profile. Sets
    `args.choice_bands` ({} when none), `args.noul_commit` (a bool) and `args.repository_defaults` (what was applied,
    for the start-up line and /health). `--temperature-choice X` is one number for every choice question, so it drops
    the repository's bands. The calculator's reader: `apply_calculator_reader`."""
    args.choice_bands = {}
    args.repository_defaults = None
    defaults = repo.defaults if repo is not None else None
    for qtype in ("choice", "noul", "score"):  # --think-temperature-<type> is read as None when absent
        if not hasattr(args, f"think_temperature_{qtype}"):
            setattr(args, f"think_temperature_{qtype}", None)
    choice_given = getattr(args, "temperature_choice", None) is not None
    applied: dict = {}
    if defaults is not None:
        applied = {"repository": repo.name, "revision": repo.revision, "defaults_sha256": repo.defaults_sha256}
        for qtype, flag in (
            ("choice", "temperature_choice"),
            ("noul", "temperature_noul"),
            ("score", "temperature_score"),
        ):
            given = getattr(args, flag, None)
            if given is None and qtype in defaults["temperatures"]:
                setattr(args, flag, float(defaults["temperatures"][qtype]))
                applied.setdefault("temperatures", {})[qtype] = float(defaults["temperatures"][qtype])
        bands = defaults.get("choice_bands") or {}
        if bands and not choice_given:
            args.choice_bands = {b: float(t) for b, t in bands.items()}
            applied["choice_bands"] = dict(args.choice_bands)
        elif bands:
            applied["choice_bands_dropped_by"] = "--temperature-choice"
        if getattr(args, "noul_commit", None) is None:
            args.noul_commit = bool(defaults["noul_commit"])
            applied["noul_commit"] = args.noul_commit
        else:
            applied["noul_commit_set_by"] = "--noul-commit" if args.noul_commit else "--no-noul-commit"
        if "over_limit" in defaults:
            if getattr(args, "over_limit", None) is None:
                args.over_limit = defaults["over_limit"]
                applied["over_limit"] = args.over_limit
            else:
                applied["over_limit_set_by"] = f"--over-limit {args.over_limit}"
        if "over_limit_tokens" in defaults:
            if getattr(args, "over_limit_tokens", None) is None:
                args.over_limit_tokens = defaults["over_limit_tokens"]
                applied["over_limit_tokens"] = args.over_limit_tokens
            else:
                applied["over_limit_tokens_set_by"] = f"--over-limit-tokens {args.over_limit_tokens}"
        for qtype, t in (defaults.get("think_temperatures") or {}).items():  # the answers that thought, per type
            if getattr(args, f"think_temperature_{qtype}") is None:
                setattr(args, f"think_temperature_{qtype}", float(t))
                applied.setdefault("think_temperatures", {})[qtype] = float(t)
        if "think" in defaults:  # on, with the repository's factor, unless a flag says otherwise
            if getattr(args, "think", None) is None:
                args.think = True
                applied["think"] = dict(defaults["think"])
            else:
                applied["think_set_by"] = "--think" if args.think else "--no-think"
            if getattr(args, "think_factor", None) is None:
                args.think_factor = defaults["think"]["factor"]
            if getattr(args, "think_budget", None) is None and "budget" in defaults["think"]:
                args.think_budget = defaults["think"]["budget"]
            if getattr(args, "think_types", None) is None and "types" in defaults["think"]:
                args.think_types = defaults["think"]["types"]
        if "calculator" in defaults:  # the block format the model was trained with; --calculator off turns it off
            if getattr(args, "calculator", "auto") == "off":
                applied["calculator_set_by"] = "--calculator off"
            else:
                applied["calculator"] = defaults["calculator"]
        from decisio.hub import unknown_defaults

        ignored = unknown_defaults(defaults)
        if ignored:  # a newer decisio's fields: ignored, so the model still loads (hub.check_defaults warns too)
            applied["ignored_keys"] = ignored
        args.repository_defaults = applied
    # the calculator format this server shows: only what the model records (never a format it was not trained with),
    # and never in packed mode, which reads no block (requests, registrations and fingerprints then all go without it)
    args.calculator_version = (
        defaults.get("calculator") if defaults is not None and getattr(args, "calculator", "auto") != "off" else None
    )
    if args.calculator_version:
        from decisio.calculator import VERSIONS

        if args.calculator_version not in VERSIONS:  # a newer decisio's format: never a block it cannot write
            applied.pop("calculator", None)
            applied["calculator_unknown"] = args.calculator_version
            args.calculator_version = None
    if args.calculator_version and getattr(args, "mode", "separate") == "packed":
        applied.pop("calculator", None)
        applied["calculator_set_by"] = "--mode packed (it reads no calculator block)"
        args.calculator_version = None
    apply_calculator_reader(args, defaults, applied)
    if getattr(args, "noul_commit", None) is None:
        args.noul_commit = False
    if getattr(args, "over_limit", None) is None:
        args.over_limit = "refuse"
    if getattr(args, "think", None) is None:
        args.think = False
    if getattr(args, "think_factor", None) is None:
        args.think_factor = 1.0
    if getattr(args, "think_budget", None) is None:
        args.think_budget = 512
    if isinstance(getattr(args, "think_types", None), str):  # --think-types choice,score
        from decisio.serve import think as think_module

        try:
            args.think_types = think_module.check_types(
                [x.strip() for x in args.think_types.split(",")], "--think-types"
            )
        except ValueError as e:
            raise SystemExit(str(e)) from e


def prepare_calculator_reader(args):
    """The calculator reader's first step at start, before the tasks are loaded: a cascade's tagger files are made
    ready (`calcs.prepare_tagger`), so a tagger that cannot be used (torch or transformers missing, a download refused,
    files that do not match their SHA256SUMS, no such device) is known while the task fingerprint can still name the
    reader in use. Such a tagger never stops the start: the server reads with the rule reader, says so, and the
    fallback reader is returned (None otherwise). Sets `args.calculator_tagger_dir` and `args.calculator_reader_id`."""
    args.calculator_tagger_dir, fallback = None, None
    if args.calculator_reader == "cascade" and getattr(args, "calculator_version", None):
        try:
            args.calculator_tagger_dir = calcs.prepare_tagger(
                args.calculator_tagger, getattr(args, "calculator_device", "auto"), args.backend
            )
        except Exception as e:  # noqa: BLE001  (whatever stops the tagger, the server serves with the rule reader)
            fallback = calcs.fallback_reader(args.calculator_tagger, e)
            args.calculator_reader = "rules"
            print(fallback.start_line(), flush=True)
    # the cascade reader names its tagger and thresholds in the task fingerprint, where the calculator is on
    args.calculator_reader_id = (
        calcs.reader_identity(args.calculator_reader, args.calculator_tagger, args.calculator_thresholds)
        if getattr(args, "calculator_version", None)
        else None
    )
    return fallback


def load_calculator_reader(args, fallback, store=None, fmt=None, loader=None):
    """The calculator reader's second step, after the engine (on CUDA the tagger then takes its memory from the
    headroom vLLM leaves): the cascade loaded from the files `prepare_calculator_reader` made ready, else `fallback`
    (None: the rule reader). A tagger that fails to load here too leaves the server on the rule reader, and the task
    `store` is matched under the rule reader's fingerprint from then on. Prints the reader's start line (a fallback of
    the first step was printed there)."""
    reader = fallback
    if args.calculator_reader == "cascade" and getattr(args, "calculator_version", None):
        try:
            reader = calcs.load_reader(
                args.calculator_reader,
                args.calculator_tagger,
                args.calculator_thresholds,
                getattr(args, "calculator_device", "auto"),
                args.backend,
                loader=loader,
                dtype=getattr(args, "calculator_dtype", "float32"),
                directory=args.calculator_tagger_dir,
            )
        except Exception as e:  # noqa: BLE001  (a tagger that fails to load leaves the server on the rule reader)
            reader = calcs.fallback_reader(args.calculator_tagger, e)
            args.calculator_reader, args.calculator_reader_id = "rules", None
            if store is not None:  # tasks were matched under the cascade's fingerprint: now under the rule reader's
                from dataclasses import replace

                store.fingerprint = task_store_fingerprint(args, fmt)
                store.layouts = {v: task_store_fingerprint(args, replace(fmt, layout=v)) for v in layout.LAYOUT_VALUES}
    if reader is not None and reader is not fallback:  # the first step printed its own fallback already
        print(reader.start_line(), flush=True)
    return reader


READER_FLAGS = (
    ("--calculator-reader", "calculator_reader"),
    ("--calculator-tagger", "calculator_tagger"),
    ("--calculator-thresholds", "calculator_thresholds"),
)


def apply_calculator_reader(args, defaults, applied: dict) -> None:
    """The calculator's reader (after `args.calculator_version` is set): the reader flags, else a tuned repository's
    `defaults.calculator_reader` where the calculator block is shown, else the rule reader. The flags are taken
    together: any of --calculator-reader, --calculator-tagger and --calculator-thresholds keeps the repository's reader
    out entirely, so a tagger is never paired with thresholds fitted for another. Sets `args.calculator_reader`,
    `args.calculator_tagger`, `args.calculator_thresholds` (a dict from the repository) and
    `args.calculator_reader_source` ("flags", "repository" or None), and records the outcome in `applied`."""
    given = [flag for flag, attr in READER_FLAGS if getattr(args, attr, None) is not None]
    args.calculator_reader_source = "flags" if given else None
    config = (defaults or {}).get("calculator_reader")
    if config is not None and getattr(args, "calculator_version", None):
        if given:
            applied["calculator_reader_set_by"] = ", ".join(given)
        else:
            args.calculator_reader = config["reader"]
            args.calculator_tagger = config.get("tagger")
            args.calculator_thresholds = dict(config["thresholds"]) if config.get("thresholds") else None
            args.calculator_reader_source = "repository"
            applied["calculator_reader"] = {k: config[k] for k in ("reader", "tagger", "thresholds") if k in config}
    if getattr(args, "calculator_reader", None) is None:
        args.calculator_reader = "rules"
    for attr in ("calculator_tagger", "calculator_thresholds"):
        if not hasattr(args, attr):
            setattr(args, attr, None)


def build_parser():
    """The server's command line (`python -m decisio.serve.vllm_engine`): `main` parses it, and the flags table of
    `decisio.serve.reference_docs` is written from it."""
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", choices=("on", "off"), default="on", help="serve Prometheus metrics and summary")
    ap.add_argument("--metrics-port", type=int, help="serve monitoring on a separate HTTP port")
    ap.add_argument("--metrics-task-labels", choices=("on", "off"), default="on", help="export per-task metrics")
    ap.add_argument(
        "--vllm-metrics", choices=("on", "off"), default="on", help="export vLLM metrics and enable its stats"
    )
    ap.add_argument("--log-format", choices=("text", "json"), default="text", help="request log format")
    ap.add_argument(
        "--base",
        default=None,
        help="the base model and its served settings (decisio.families; README, 'Choosing a base'): gemma-4-31b "
        "(the default; served from its FP8 repository, tachara-ai/decisio-gemma-4-31b), qwen3.6-35b-a3b "
        "(Qwen/Qwen3.6-35B-A3B-FP8), gemma-4-12b (google/gemma-4-12B-it, bf16) or gemma-4-12b-fp8 (the same "
        "checkpoint quantized to FP8 on load, the 12B's second precision) or gemma-4-31b-bf16 (google/gemma-4-31B-it "
        "as published, not quantized, the 31B's second precision; it needs a card with room for 58 GiB of weights and "
        "a KV cache), qwen3.5-4b, qwen3.5-9b (Qwen/Qwen3.5-9B), or qwen3.8-27b (served from "
        "tachara-ai/decisio-qwen3.8-27b, a byte-for-byte copy of Qwen/Qwen3.8-27B-FP8), each at a pinned revision; "
        "or a decisio repository, owner/name[@revision] or a directory holding decision_config.json (docs/running.md). "
        "Every setting below that says 'the base's' takes the base's value unless given. Without --base, the base is "
        "detected from --model's config.json",
    )
    ap.add_argument(
        "--model",
        default=None,
        help="the checkpoint: a local directory or a Hugging Face repository id (default: the base's own checkpoint; "
        "for gemma-4-31b that is tachara-ai/decisio-gemma-4-31b, and --model google/gemma-4-31B-it serves "
        "Google's weights instead, quantized to FP8 on load)",
    )
    ap.add_argument(
        "--revision",
        default=None,
        help="the checkpoint's revision on the Hugging Face hub (default: the base's pinned revision when --model is "
        "the base's own checkpoint)",
    )
    ap.add_argument("--mode", default="separate", choices=["separate", "packed"])
    # served default: the official checkpoint under decisio's hidden-readout class, front padding to the block,
    # detokenize=False (always, in score_prompts), DeepGEMM off (VLLM_USE_DEEP_GEMM=0, deep_gemm_guard)
    ap.add_argument(
        "--pad-to",
        default=None,
        help="'block', a token count, or 'none' (separate mode); default: the base's (Qwen: block; Gemma: none)",
    )
    ap.add_argument("--pad-where", default="front", choices=PAD_PLACES)
    ap.add_argument("--adapter", action="append", default=[], help="name=path of a vLLM-format LoRA adapter")
    ap.add_argument(
        "--default-adapter",
        default=None,
        metavar="NAME",
        help="answer a request that names no adapter with this loaded adapter (one of the --adapter names), with its "
        "own temperatures, as when it is named. A request that names another loaded adapter gets that one, and "
        '"adapter": "none" gets the base. Shown in /health and the serving-stack fingerprint; registering and '
        "certifying tasks still read the base",
    )
    ap.add_argument(
        "--adapter-temperatures",
        action="append",
        default=[],
        help="name=file of a decisio.adapter/1 file of that adapter's temperatures per question type (choice, noul, "
        "score) and, for choice, optionally per band of option count (choice_bands), served for a request that names "
        "it; replaces the decisio_adapter.json in its folder; repeatable",
    )
    ap.add_argument("--pack", type=int, default=16)
    ap.add_argument(
        "--pad-policy",
        default=None,
        choices=["always", "shared", "row", "none"],
        help="always (the default with vLLM): front-pad every state to the block; shared: pad only when the request "
        "has more than one question to share the padded boundary (a single-question request then reads its state "
        "unpadded, a different prompt); row: a single-question request is front-padded so its whole row, state and "
        "question, ends on the block boundary and is prefilled in one engine step (multi-question requests as "
        "always); none (the default with --backend mlx, whose cache needs no padding): never pad, so a question "
        "asked alone and inside a request is one prompt (resolve_pad_policy)",
    )
    ap.add_argument(
        "--multi-question",
        default=None,
        choices=["sequential", "warm", "batch"],
        help="sequential (the served default; gemma-4-31b's is warm with the engine in the server's process): a "
        "request with several questions first prefills the state in a "
        "warm-up request, then sends each question in its own engine call, reading the state from the prefix cache, "
        "so every answer equals the question sent alone; warm (for bulk scoring): the warm-up, then every question "
        "in one batch, faster but each answer depends on the batch; batch: one engine call with every question, "
        "each prefilling the state itself, no warm-up",
    )
    ap.add_argument(
        "--concurrency",
        default="serial",
        choices=list(CONCURRENCY_MODES),
        help="serial (the default): one request at a time through the engine, so a request's answer is a function of "
        "the request alone, whatever else the server is sent; batched: the requests waiting for the engine are scored "
        "together in one engine call (up to --batch-max-requests), more throughput under concurrent load (measured on "
        "the FP8 12B, new 1,000-token states, 8 and 16 clients; measure on your own traffic), but an "
        "answer can differ slightly with the traffic it arrived with (docs/running.md, 'Concurrency'). A lone request "
        "is scored as a serial server scores it. The mode is in /health and in the serving-stack fingerprint: a "
        "certificate made under one mode is not served as certified under the other",
    )
    ap.add_argument(
        "--batch-max-requests",
        type=int,
        default=MAX_REQUESTS,
        help=f"--concurrency batched: the most requests in one engine call (default {MAX_REQUESTS}); it counts "
        "requests, not rows, and the oldest waiting request is always taken, however many questions it has",
    )
    ap.add_argument(
        "--register-boundary",
        default=None,
        choices=["after", "before", "off"],
        help="on a base that registers a state's boundary for the next question (the Gemma bases; /health "
        "registers_state_boundary), where a single question on a new state registers it: after, once the response is "
        "out, so the caller does not wait for it and a question sent after the answer reads the state from the "
        "cache; before (the default of both Gemma bases), ahead of the question; off, never, so a later question "
        "about the state reads it again; off by default where --engine turns vLLM's prefix cache off, and after or "
        "before are refused there (docs/running.md)",
    )
    ap.add_argument(
        "--engine-process",
        default=None,
        choices=ENGINE_PROCESSES,
        help="where vLLM's engine runs: in (the server's process, VLLM_ENABLE_V1_MULTIPROCESSING=0), where a request's "
        "questions always share one engine step, so --multi-question warm repeats exactly; separate (vLLM's own "
        "arrangement, a process of its own). The default resolves to in for a single-engine server and to separate "
        "with a second engine (--image-model, --one-engine), with which in is refused",
    )
    # served default: CUDA graphs captured up to 4,096 tokens halve one question's latency at 500-2,000 token
    # states (236 -> 119 ms), answers bit-identical; engine start +105 s (+11 min with an adapter loaded)
    ap.add_argument(
        "--engine",
        default=json.dumps(SERVED_ENGINE),
        help="extra LLM(...) keyword arguments as JSON; qwen3.8-27b at a GPU share of 0.49 or less "
        "defaults to max_num_seqs 128 and refuses an explicit larger setting",
    )
    ap.add_argument(
        "--model-class",
        default=None,
        choices=MODEL_CLASSES,
        help="hidden-readout (the default): --model is the official checkpoint, loaded under decisio's "
        "registered text-only class that also returns the hidden state at the answer position, so "
        "registered tasks fit and serve an intent head from this one engine; text-only: the same class "
        "without the hidden state, and no head; view: vLLM loads the checkpoint as it is, using its own class "
        "(the default for qwen3.5-9b and qwen3.8-27b, also the text-only view built by decisio.serve.make_text_only). "
        "The decisio classes need the package installed, so vLLM's engine "
        "processes find the plugin through its entry point",
    )
    ap.add_argument(
        "--allow-deep-gemm",
        action="store_true",
        help="start even when VLLM_USE_DEEP_GEMM is set to something other than 0 (default: refuse)",
    )
    ap.add_argument(
        "--backend",
        default="vllm",
        choices=["vllm", "hf", "mlx"],
        help="hf: transformers (decisio.serve.hf_letters), the CPU stand-in for the CPU smoke test (--hf-device and "
        "--hf-dtype read a model on a card, for evaluation, not as a serving path); mlx: Apple silicon "
        "(decisio.serve.mlx_engine), --model an MLX conversion, the text route with every feature except the image "
        "route, packed mode and adapters",
    )
    ap.add_argument(
        "--hf-device",
        default="cpu",
        help="--backend hf: the torch device transformers runs the model on (cpu, the stand-in's; cuda to read a base "
        "on a card)",
    )
    ap.add_argument(
        "--hf-dtype",
        default="float32",
        choices=["float32", "bfloat16", "float16"],
        help="--backend hf: the precision the model is loaded in (float32, the stand-in's)",
    )
    ap.add_argument(
        "--prefix-cache-mb",
        type=int,
        default=None,
        help="--backend mlx: the budget of the cross-request prefix cache in MiB (the base's: 2048 for the Qwen base, "
        "7400 for gemma-4-12b; 0 turns it off): a request whose state prefix was seen before continues from its kept "
        "cache instead of prefilling it, with the same answers bit for bit",
    )
    ap.add_argument(
        "--mlx-memory-limit-gb",
        type=float,
        default=None,
        help="--backend mlx: MLX's memory limit in GiB. Default: what the base needs (its weights, its working set at "
        "a 32k-token state, the cache limit, the prefix cache and 2 GiB of headroom), never above two thirds of the "
        "machine's memory; 0 leaves MLX's own, about 80 percent of the memory, which a server that answers many "
        "states grows into. The server refuses to start when the base does not fit (docs/running.md, 'Memory on a "
        "Mac')",
    )
    ap.add_argument(
        "--mlx-cache-limit-gb",
        type=float,
        default=None,
        help="--backend mlx: MLX's cache limit in GiB, the freed buffers it keeps for reuse (default 2)",
    )
    ap.add_argument(
        "--tokenizer",
        default=None,
        help="--backend mlx: the tokenizer the prompts are built with, a directory, a repository or repo@revision "
        "(default: the base's official one, its checkpoint at its revision in decisio.families, so the prompts are "
        "the vLLM path's byte for byte; a conversion's own tokenizer may differ)",
    )
    ap.add_argument(
        "--served-name", default=None, help=f"the name GET /v1/models lists (default: the base's; Qwen: {SERVED_NAME})"
    )
    ap.add_argument(
        "--orders",
        type=int,
        default=1,
        choices=[1, 2],
        help="/v1/systemone: 2 = two-order averaging (after Reflex); the per-question disagreement goes "
        "to --branch-log",
    )
    ap.add_argument("--branch-log", default=None, help="JSONL of two-order branches and their disagreement")
    ap.add_argument(
        "--image-model",
        default=None,
        help="the full multimodal checkpoint: a second engine under the multimodal class, serving only "
        "/v1/systemone requests that carry images (decisio.serve.image_engine); the text route is "
        "unchanged; qwen3.5-9b and qwen3.8-27b use a separate server with --images on",
    )
    ap.add_argument(
        "--image-model-revision",
        default=None,
        help="the --image-model checkpoint's revision on the Hugging Face hub (default: the pinned revision of the "
        "base whose checkpoint it is, else the hub's head; a local directory has none)",
    )
    ap.add_argument(
        "--image-prompt",
        choices=("placed", "legacy"),
        default="placed",
        help="with --image-model: how the Qwen route writes a request's images into the prompt. placed (the default): "
        "each image at its place in the state or in one question's text, and a question's own image visible to that "
        "question only, as on the Gemma bases. legacy (deprecated, removed in a later release): every image at the "
        "start of the turn, visible to every question; every image response then carries Deprecation and Warning "
        "headers, and the server logs a warning",
    )
    ap.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="the most images one request may carry: on the --image-model engine (default 128: 128 images of 512 by "
        "512 pixels fill the context, so for photos the context ends a request; lower it to save the multimodal "
        "profiling memory at start-up, raise it for smaller images), and with --images on (default 16; vLLM sizes its "
        "start-up profile of the image path from it and from --image-budget (on the dense Qwen bases, "
        "from the processor's largest picture): on one 96 GB card, 128 images at 1120 "
        "added at most 0.8 GB of GPU memory and 40 s of start-up against images off, EVAL_CARD.md 10.7; on a Mac it "
        "only bounds a request)",
    )
    ap.add_argument(
        "--residual-head",
        choices=("off", "on"),
        default="off",
        help="on: the engine reads what the residual head needs (docs/tasks.md, 'The residual head'): on vLLM it adds "
        "decisio_tap_layers and decisio_tap_state_mean_layers [36] to the engine setting in effect (--engine's JSON, "
        "or the default one), keeping every other key; a Mac reads it without a setting. Refused on a base the head "
        "is not measured on. off (the default): the engine setting is used as given",
    )
    ap.add_argument(
        "--images",
        choices=("off", "on"),
        default="off",
        help="images on a Gemma base, Qwen3.5-4B, Qwen3.5-9B or Qwen3.8-27B (vLLM; also --backend mlx on a Mac "
        "except for Qwen3.8-27B): the engine that "
        "reads text reads the pictures too, each at its place in the state or in one question's text (docs/api.md, "
        "'Images on Gemma 4'); off (the default, as before) loads the text path alone. On vLLM the 12B raises "
        "its image limit, and the 31B and dense Qwen bases load their vision towers. On a Mac each supported base "
        "reads pictures from a conversion that keeps the vision weights, or with the base's vision add-on for one "
        "that dropped them (--vision-weights; docs/running.md, 'Images on a Mac')",
    )
    ap.add_argument(
        "--box-confidence",
        default=None,
        metavar="FILE",
        help="with --images on: the calibration of a Box question's confidence (a JSON file of knots, "
        "decisio.readout.box.ConfidenceMap), fitted for the served model; without it the confidence is the "
        "presence probability times the raw edge confidence, and says so (docs/box.md). A file named "
        "box_confidence.json in the model's folder is read when this is not given",
    )
    ap.add_argument(
        "--vision-weights",
        default=None,
        metavar="PATH",
        help="--backend mlx --images on: the base's vision add-on (a folder holding its vision.safetensors and "
        "vision_config.json, or the weights file with the config beside it) for an MLX conversion that has no vision "
        "weights. Without the flag the add-on is downloaded once from the base's repository at the revision this "
        "release pins, and until that repository is published the flag is needed. Both files are checked against the "
        "sha256 this release is pinned to (docs/running.md, 'Images on a Mac')",
    )
    ap.add_argument(
        "--image-budget",
        type=int,
        default=None,
        help="with --images on, the soft tokens one image may take: 70, 140, 280, 560 or 1120 (default 560 on "
        "Gemma 4 12B, 280, the model's own, on Gemma 4 31B, 1120 on Qwen3.5-4B; Qwen3.5-9B and Qwen3.8-27B "
        "also accept 16384, their default). On a Gemma base an image is scaled to fill the budget, "
        "so a request pays about this many tokens per image; on the dense Qwen bases the "
        "budget is the most a picture may take (budget x 32 x 32 pixels, the processor's upper bound; a small "
        "picture is not enlarged; docs/api.md has the tables). On a Gemma base without a vision encoder, a budget "
        "whose largest image block is longer than its sliding window is refused at start (1120 on Gemma 4 12B, "
        "whose window is 1,024 tokens)",
    )
    ap.add_argument(
        "--hide-index-keys",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="/v1/systemone: show only the descriptions of options whose keys are a pure enumeration "
        "(option_0, option_1, ...), never the index beside our letters (default on; "
        "--no-hide-index-keys renders `key: description` as before)",
    )
    ap.add_argument(
        "--desnake-labels",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="/v1/systemone: when options are shown as bare labels and every label is snake_case "
        "(card_arrival, ...), show them with spaces (default on; --no-desnake-labels leaves them)",
    )
    ap.add_argument(
        "--describe-options",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="/v1/systemone: show an option that has a description as its description alone, with no key; an "
        "option without one as its key (default on; --no-describe-options shows `key: description`; the keys stay "
        "the answer's keys)",
    )
    ap.add_argument(
        "--noul-rendering",
        default=None,
        choices=["words", "letters", "letters-keys"],
        help="/v1/systemone: how a yes/no question is asked (default: the base's; Qwen letters-keys, Gemma letters). "
        "letters-keys: a two-option "
        "choice, the false side first, the sides named ('No: ...', 'Yes: ...'), read from the letters; letters: as "
        "letters-keys with each side shown as its criteria description alone ('No' and 'Yes' without one); words: "
        "the instructions with 'Yes means' and 'No means' lines, read from the yes and no tokens. "
        "Abstention and two-order requests keep words",
    )
    ap.add_argument(
        "--abstention",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="/v1/systemone: apply registered per-task abstention thresholds (POST /v1/abstention/tasks; "
        "decisio.serve.abstention); --no-abstention ignores them (default on; no task, no change)",
    )
    ap.add_argument(
        "--abstention-tasks", default=None, help="a JSON list of tasks to load at start (as the endpoint returns them)"
    )
    ap.add_argument(
        "--abstain-option",
        default=None,
        help='offer this extra option (e.g. "can\'t tell") on every question of requests that use '
        "imajev's extension, and report its probability as unknown_probability / abstained; "
        "untrained, opt-in",
    )
    ap.add_argument(
        "--system-prompt",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="a system turn before each question (decisio.readout.system_prompt); default: the base's (Gemma: on, "
        "Qwen: off)",
    )
    ap.add_argument(
        "--prompt-tail",
        default=None,
        choices=["compact", "spaced"],
        help="the question's layout and last line (default: the base's, spaced for both): spaced (a blank line before "
        "and after the "
        "lettered options, then one line asking for the chosen option's letter alone, decisio.readout.spaced), or "
        "compact (for tasks fitted under it; no blank lines, 'Answer with the letter only.'). "
        "Tasks registered under one are not applied under the other",
    )
    ap.add_argument(
        "--flavor",
        default=None,
        choices=list(flavors.FLAVOR_NAMES),
        help="serve a named configuration of the base (docs/design/flavors.md): calibrated (calibrated "
        "probabilities for every type), commit (commits yes/no answers outside the uncertain middle band) or "
        "read-enhanced (reads short requests twice). Every flavor uses the header layout; the server is named "
        "Decisio-31b-<flavor>, Decisio-12b-<flavor> or Decisio-12b-fp8-<flavor>. A flag you give still wins and is "
        "recorded as an override (/health, x-decisio-flavor, the start line, the fingerprint). Gemma bases only; "
        "not with a tuned repository. Without it the server is what it was",
    )
    ap.add_argument(
        "--layout",
        default=None,
        choices=["plain", "header"],
        help="the user turn's layout for a request that names none (a request's \"layout\" chooses its own). header "
        "(the default of the Gemma bases) lists the request's questions before the "
        "state ('Questions that will be asked about the context:' and a '- <question>' line each), then the state and "
        "the question as plain; plain is the state then the question (the Qwen base's default, and what the Gemma "
        "bases were served with before the header became theirs). Without the flag the server holds plain while it "
        "loads tasks fitted under plain, or an adapter or tuned repository that recorded no layout (the start says "
        "so). A state cached for one set of questions is not reused for another under header: a client that asks a "
        "series of questions about one state wants plain. Tasks fitted and certificates made under one layout apply "
        "to the requests of that layout only (docs/running.md)",
    )
    ap.add_argument(
        "--read-twice-under",
        type=int,
        default=None,
        metavar="N",
        help="read short requests twice (off; never the default): when a request read once is at most N counted "
        "input tokens (the header, the state and each question's text: what usage.input_tokens reports for it), "
        "each question's user turn is written twice, joined by 'Read the same input again before answering:'. It "
        "roughly doubles the input tokens of the requests it applies to, and usage.input_tokens counts both copies. "
        "Measured on the 31B with the header: N = 2000 was the smallest within 0.25 points of the best on our proxies "
        "(+3.2) and gave +1.8 on a public multi-domain sample with p80 about 866 ms; a threshold of 3000 counted on "
        "rows is at or over a 1,000 ms p80 target. Pair it with --read-twice-max-questions. Tasks and "
        "certificates are per setting (docs/running.md)",
    )
    ap.add_argument(
        "--read-twice-max-questions",
        type=int,
        default=None,
        metavar="R",
        help="with --read-twice-under: a request with more than R questions is read once, whatever its size (default: "
        "no cap). A doubled request costs more with every question, which the token count does not see, so R is what "
        "keeps a latency target: set it from a timing run on your card (the largest question count "
        "whose doubled request at N = 2000 stays under about 900 ms)",
    )
    ap.add_argument(
        "--answer-slot",
        default=None,
        choices=["prefill", "template"],
        help="where the label is read: after 'Answer:' prefilled in the assistant turn (prefill; the Qwen base's), or "
        "at the chat template's own first assistant position (template; the Gemma base's)",
    )
    ap.add_argument(
        "--label-variants",
        default=None,
        choices=["single", "summed"],
        help="the tokens read per label: single (the Qwen base's; one, the form the slot reads), or summed (the Gemma "
        "base's; every single-token form: ' A', 'A' and a byte-fallback token where there is one; ' yes', 'yes', "
        "' Yes' and 'Yes'; their probabilities summed)",
    )
    ap.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="/v1/systemone: the global temperature on the text route's plain readout, softmax(log p / T) "
        "(decisio.serve.temperature; default: the value fitted on the suite's served readouts); a "
        "registered task's own correction replaces it; 1 switches it off (the output before it, bit "
        "for bit); never changes the most probable option",
    )
    for qtype in ("choice", "noul", "score"):
        ap.add_argument(
            f"--temperature-{qtype}",
            type=float,
            default=None,
            help=f"/v1/systemone: the temperature for {qtype} questions in place of --temperature (default: "
            + (
                f"the base's; Qwen {SERVED_CHOICE_TEMPERATURE}, fitted on the suite's choice items; Gemma the "
                "global one"
                if qtype == "choice"
                else "the global one"
            )
            + "); 1 switches it off for that type",
        )
    for qtype in ("choice", "noul", "score"):
        ap.add_argument(
            f"--think-temperature-{qtype}",
            type=float,
            default=None,
            help=f"/v1/systemone: the temperature for the {qtype} answers that thought (the mix of the plain read and "
            f"the read after the reasoning, --think) in place of the {qtype} temperature (default: a tuned "
            "repository's think_temperatures, else the single-pass temperature); whether a question thinks is still "
            "decided at the single-pass temperature",
        )
    ap.add_argument(
        "--temperatures-file",
        default=None,
        metavar="FILE",
        help="the base's temperatures from a decisio.adapter/1 file (`python -m decisio.serve.adapter_temperatures "
        "fit`, from labelled off-suite reads taken under the layout you serve): per question type and, for choice, "
        "by number of options. Precedence: a --temperature-<type> flag, this file, a tuned repository's defaults, "
        "the base's profile. The values are in the serving-stack fingerprint, so a certificate made under others is "
        "suspended",
    )
    ap.add_argument(
        "--noul-commit",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="/v1/systemone: an output transform on yes/no answers: P(yes) strictly between 0.20 and 0.80 is reported "
        "as 0.80 above 0.5 and 0.20 at or below it; the answer never changes, its calibration does. Off by default; "
        "a tuned repository's defaults state their own setting, and --noul-commit / --no-noul-commit override it",
    )
    ap.add_argument(
        "--over-limit",
        choices=("refuse", "truncate"),
        default=None,
        help="/v1/systemone: a state over the engine's prompt ceiling. refuse (the default): a 422 that says so. "
        "truncate: the state, never a question, is cut once per request to its start, the response says what was cut "
        "(header x-decisio-state-truncated, body state_truncated) and none of the request's answers is certified; a "
        "request's \"over_limit\" field decides for that request, and a tuned repository's defaults state their own "
        "setting",
    )
    ap.add_argument(
        "--batch-invariant",
        choices=batch_invariant.CHOICES,
        default=None,
        help="vLLM's batch-invariant kernels (VLLM_BATCH_INVARIANT=1, set before the engine starts): every row is "
        "computed the same whatever else is in its batch, so a repeated request gives the same answer under load and "
        "after a restart, and a read from the prefix cache gives the bits of a read without it (measured on the 12B). "
        "on or off; without it a tuned repository's defaults.batch_invariant decides, then VLLM_BATCH_INVARIANT, then "
        "the default: off for every base (it was on for the Gemma 4 12B from 0.39.0 to 0.44.0). A variable in the "
        "environment that says the opposite of the flag is refused. It costs time that grows with the input: 1.60 "
        "times a single bf16 read and 1.03 on FP8 on short reads (12B, one RTX 5090), about 1.3 times on FP8 "
        "requests over 1,000 tokens (a field report, not yet measured here); the answers are not those of the other "
        "kernels",
    )
    ap.add_argument(
        "--calculator",
        choices=("auto", "off"),
        default="auto",
        help="exact arithmetic support (decisio.calculator): the server computes the line values a state states and "
        "shows them to the model in a fixed block after the state, never a total or a verdict. auto (the default): "
        "on only for a model whose repository records the block format it was trained with (defaults.calculator); "
        "off: never. A model that records none never sees the block, whatever a request asks",
    )
    ap.add_argument(
        "--calculator-reader",
        choices=("rules", "cascade"),
        default=None,
        help="how the calculator reads a state (docs/calculator.md): rules (the default), the rule reader; cascade (a "
        "preview, not the default): a role tagger, the rule reader and precision gates, which may show a block for "
        "states the rule reader does not read. Needs --calculator-tagger; applies only where the block is shown. "
        "Without this flag, --calculator-tagger and --calculator-thresholds, a tuned repository's "
        "defaults.calculator_reader decides, else rules. In /health and, with cascade, the serving-stack fingerprint",
    )
    ap.add_argument(
        "--calculator-tagger",
        default=None,
        help="the cascade reader's tagger: a local directory (its SHA256SUMS is checked) or owner/name@<full commit "
        "hash> on the Hugging Face Hub; loaded once at start. Required with --calculator-reader cascade",
    )
    ap.add_argument(
        "--calculator-thresholds",
        default=None,
        help="the cascade reader's thresholds: a JSON file with role, link and flag (and band); without it the "
        "threshold rule is off, so a block is shown only where the rule reader agrees or the state's own stated "
        "figures reproduce",
    )
    ap.add_argument(
        "--calculator-device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
        help="where the cascade reader's tagger runs: auto (the default) is the serving card for the vLLM backend on "
        "CUDA, else the CPU",
    )
    ap.add_argument(
        "--calculator-dtype",
        choices=("float32", "float16", "bfloat16"),
        default="float32",
        help="the cascade reader's tagger precision: float32 (the default, what its thresholds were fitted on); "
        "float16 or bfloat16 halve its memory and time on a GPU, and may move a probability inside the margin band",
    )
    ap.add_argument(
        "--emulate-precision-casts",
        choices=precision_casts.CHOICES,
        default=None,
        help="torch inductor's emulate_precision_casts (TORCHINDUCTOR_EMULATE_PRECISION_CASTS=1, set before the engine "
        "starts): the compiled kernels keep each bf16 rounding step, which narrows the difference between two cold "
        "starts of the same model. auto (the default): on for an FP8 base (the 12B FP8, the 31B served FP8, a tuned "
        "repository of either), off for bf16. A variable in the environment that says the opposite is refused. "
        'Changes FP8 numerics once compared with releases before 0.33.0 (docs/running.md, "Precision casts")',
    )
    ap.add_argument(
        "--deterministic-compile",
        choices=compile_pin.CHOICES,
        default=None,
        help="a compile with no timed choices (deterministic true and combo_kernels false in the inductor "
        "compile config, set before the engine starts): kernels whose launch settings are picked by timing at the "
        "first launch can sum the same values in another order, so two cold starts of the same model can differ. "
        "Off unless asked for. On the 12B it makes cold starts agree; on the 31B they agreed without it and turning "
        "it on changes answers. A variable in the environment that says the opposite is refused; a combo_kernels "
        'value in --engine wins. Changes the numerics once (docs/running.md, "Deterministic compile")',
    )
    ap.add_argument(
        "--header-limit",
        default="auto",
        metavar="auto|off|TOKENS",
        help="/v1/systemone, the header layout: a request whose rows would be over the context because the header "
        "lists every question's instructions is answered with a header that lists only the questions that fit, in the "
        "request's order (none: the plain layout's row); the response says so (body header_limited, header "
        "x-decisio-layout) and a certified task's answer is not certified. auto (the default): the limit is the "
        "context; a number: also at most that many tokens of header; off: a row over the context is a 422 that says "
        "where its tokens are. A request that fits is not touched",
    )
    ap.add_argument(
        "--think",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="/v1/systemone: think when unsure. A question whose served top probability is below its type's threshold "
        "(choice 0.75, yes/no 0.92, score 0.70, times --think-factor) and that has at most 16 options is read again "
        "after the served model (the adapter named in the request, or the merged weights) has written up to "
        "--think-budget tokens of reasoning; the two reads are mixed in log space and go through the type's think "
        "temperature if it has one (--think-temperature-<type>), else the same temperature. "
        'Off by default (single-pass speed and determinism); a request\'s "think" field decides for that request, a '
        "tuned repository's defaults can turn it on, and --no-think turns that off. Needs the vLLM engine; "
        "questions of a registered task stay at one read",
    )
    ap.add_argument(
        "--think-factor",
        type=float,
        default=None,
        help="the factor on the think thresholds (default 1; a tuned repository's defaults state theirs): a lower "
        "factor thinks on fewer questions",
    )
    ap.add_argument(
        "--think-types",
        default=None,
        metavar="TYPES",
        help="the question types that may think, comma separated: choice, noul, score (default: all; a tuned "
        "repository's defaults state theirs). A type outside the list stays at its single read",
    )
    ap.add_argument(
        "--think-budget",
        type=int,
        default=None,
        help="the most tokens of reasoning a thinking question may write (default 512)",
    )
    ap.add_argument(
        "--over-limit-tokens",
        type=int,
        default=None,
        help="the prompt ceiling in tokens a truncating server cuts to, where it is not the served context less one "
        "(default: a tuned repository's defaults.over_limit_tokens, else that; the MLX build, whose limit is a memory "
        "budget, needs it for --over-limit truncate)",
    )
    ap.add_argument(
        "--tasks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="/v1/systemone: apply registered per-task calibration and intent heads (POST /v1/tasks; "
        "decisio.serve.tasks); --no-tasks ignores them (default on; no task, no change)",
    )
    ap.add_argument("--tasks-file", default=None, help="a JSON list of tasks to load at start (GET /v1/tasks?full=1)")
    ap.add_argument(
        "--tasks-dir",
        default=None,
        help="a directory where taught tasks are kept, one file each, so that a restart does not lose them: every "
        "registration, import, certification and removal (calibration tasks and abstention tasks) is written "
        "through, atomically, before it is reported, and a write that fails fails the request; everything in it "
        "loads at start. With --tasks-file / --abstention-tasks, a task of the file whose id the directory does not "
        "hold is saved to it; one it holds stays as the directory has it. One server owns a directory "
        "(docs/tasks.md)",
    )
    ap.add_argument(
        "--task-store",
        default=None,
        metavar="URL",
        help="a store of taught tasks that replicas share (s3://bucket/prefix, gs://, az://; needs the obstore "
        "package, pip install 'decisio[task-store]'): a task taught on one replica is published as its exact fitted "
        "record and the others apply it within --task-store-poll-seconds, without fitting it again; a write names the "
        "version it replaces and fails with 409 if the store holds another (?replace=1 overrides); credentials come "
        "from the provider's usual chain or environment. An alternative to --tasks-dir (docs/tasks.md, "
        "docs/operating.md)",
    )
    ap.add_argument(
        "--task-store-endpoint",
        default=None,
        metavar="URL",
        help="--task-store: the endpoint of an S3-compatible service other than AWS (MinIO, R2, GCS interoperability)",
    )
    ap.add_argument(
        "--task-store-poll-seconds",
        type=float,
        default=5.0,
        help="--task-store: how often a replica checks the store for tasks taught elsewhere (default %(default)s)",
    )
    ap.add_argument(
        "--task-store-readonly",
        action="store_true",
        help="--task-store: this replica applies tasks from the store and does not teach them: registration, "
        "certification, import and removal answer 409 (send them to the designated replica)",
    )
    ap.add_argument(
        "--require-tasks",
        type=int,
        default=None,
        metavar="N",
        help="refuse to start unless at least N tasks (calibration tasks of this server's stack, abstention tasks of "
        "its served model) are loaded: a lost or empty store must not become untaught answers silently",
    )
    # two-engine mode is removed: the flags are refused with the reason, not ignored or unknown (docs/upgrading.md)
    ap.add_argument("--head-engine", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--head-gpu-memory-utilization", type=float, default=None, help=argparse.SUPPRESS)
    ap.add_argument(
        "--debug-readout",
        action="store_true",
        help="honour the x-decisio-debug header (the raw readout in the response; for reads and diagnostics, not for "
        "latency measurement or production: about 130 ms more per single-question request on a 12B)",
    )
    ap.add_argument(
        "--debug-box-tree",
        action="store_true",
        help="honour x-decisio-debug: box_tree on a Box question (--images on): each answer's debug readout then "
        "carries, per edge, the exact expected value from a real recursive expansion of the digit tree, the served "
        "branch-expanded estimator's own value, the plain greedy value and the tree mass covered; one card session's "
        "own check, costly (a real decode per node visited), never on without this flag and the header",
    )
    ap.add_argument(
        "--one-engine",
        action="store_true",
        help="load only the --image-model engine (at --gpu-memory-utilization) and serve text requests on "
        "it too: the fallback for a card that cannot hold both engines; changes the text route's "
        "class",
    )
    ap.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=None,
        help="the text engine's share of the card (default 0.90; 0.47 beside the image engine of --image-model, "
        "which needs the pair to fit on the card)",
    )
    ap.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help="the longest prompt, in tokens. Without it, the vLLM server on a Gemma base serves the largest length "
        "that fits this card, up to the base's ceiling (gemma-4-12b 65,536, gemma-4-31b 98,304) and not below 32,768; "
        "the Qwen base, --image-model, a second engine, --engine-process separate and the other backends stay at "
        "32,768. "
        "Given, it is that length, up to the ceiling (docs/running.md)",
    )
    ap.add_argument(
        "--kv-cache-dtype",
        choices=KV_CACHE_DTYPES,
        default=None,
        help="the KV cache's data type: auto (the model's, the default) or fp8, which holds twice the tokens and "
        "changes the numerics (a task and its certificate are fitted under one; docs/running.md)",
    )
    ap.add_argument(
        "--image-gpu-memory-utilization",
        type=float,
        default=None,
        help="the image engine's share of the card (default 0.49, beside the text engine's 0.47); a pair with a "
        "default in it may total at most 0.96, a pair given in full at most 1.0",
    )
    ap.add_argument(
        "--host",
        default="127.0.0.1",
        help="listen address (default: this machine only; put a reverse proxy in front to expose it)",
    )
    ap.add_argument("--port", type=int, default=8000)
    return ap


def open_task_sources(args):
    """Open what holds the taught tasks (`--tasks-file`, `--abstention-tasks`, `--tasks-dir` or `--task-store`) and read
    it, before anything is loaded: the layout the server serves depends on what was fitted under which layout
    (decisio.serve.layout). Returns a dict: `backend` (or None), `file_tasks`, `file_abstention` and `saved` (the
    backend's records, or None). Stops the start (SystemExit) when the directory or store cannot be used."""
    file_tasks = None
    if args.tasks_file:
        data = json.loads(Path(args.tasks_file).read_text())
        file_tasks = data["tasks"] if isinstance(data, dict) else data
    file_abstention = None
    if args.abstention_tasks:
        data = json.loads(Path(args.abstention_tasks).read_text())
        file_abstention = data["tasks"] if isinstance(data, dict) else data
    backend, saved = None, None
    if args.tasks_dir and args.task_store:
        raise SystemExit("--tasks-dir and --task-store are alternatives: a replica keeps its tasks in one of them")
    if args.task_store:
        from decisio.serve import task_store_shared as shared

        try:
            backend = shared.ObjectBackend(
                shared.open_store(args.task_store, args.task_store_endpoint),
                shared.sanitized(args.task_store),
                readonly=args.task_store_readonly,
                poll_seconds=args.task_store_poll_seconds,
            )
            if not args.task_store_readonly:
                backend.probe()
            saved = backend.load()
        except task_backends.TaskPersistError as e:
            raise SystemExit(f"--task-store: {e}")
    elif args.tasks_dir:
        try:
            backend = task_backends.DirBackend(args.tasks_dir)
            saved = backend.load()
        except task_backends.TaskPersistError as e:
            raise SystemExit(f"--tasks-dir: {e}")
    return {"backend": backend, "file_tasks": file_tasks, "file_abstention": file_abstention, "saved": saved}


def load_tasks(args, store, sources=None):
    """Fill the task store at start from `sources` (`open_task_sources`) and apply `--require-tasks`; returns (the
    abstention task records to serve, the backend or None, the report of what loaded from where). Stops the start
    (SystemExit) when the store holds fewer usable tasks than required."""
    sources = sources or open_task_sources(args)
    backend, file_tasks, file_abstention = sources["backend"], sources["file_tasks"], sources["file_abstention"]
    try:
        abstention_records, task_report = task_backends.load_at_start(
            store, backend, file_tasks, file_abstention, saved=sources["saved"]
        )
    except task_backends.TaskPersistError as e:
        raise SystemExit(f"--task-store: {e}" if args.task_store else f"--tasks-dir: {e}")
    stale = [t["id"] for t in store.by_key.values() if not store.applies(t)]
    if stale:
        print(f"WARNING: tasks fitted under another model or rendering are not applied: {stale}", flush=True)
    usable = task_backends.usable(store, abstention_records, args.served_name)
    task_report["usable"] = usable
    print("TASKS", json.dumps(task_report), flush=True)
    held = task_report.get("from_dir") or task_report.get("from_store")
    refusal = task_backends.start_refusal(
        usable,
        args.require_tasks,
        sum(held.values()) if held else None,
        f"the directory {args.tasks_dir}"
        if args.tasks_dir
        else f"the task store {task_report['saved_to']['url']}"
        if args.task_store
        else None,
    )
    if refusal:
        if backend is not None:
            backend.close()
        raise SystemExit(refusal)
    return abstention_records, backend, task_report


def task_store_fingerprint(args, fmt) -> str:
    """The fingerprint a task is fitted under on this server: the model, the rendering and the prompt format."""
    return task_fingerprint(
        served_name=args.served_name,
        # a decisio repository's copy of a checkpoint is named by its source: tasks fitted on one serve on both
        model=getattr(args, "model_identity", None) or os.path.basename(os.path.normpath(args.model)),
        pad_to=args.pad_to,
        pad_where=args.pad_where,
        hide_index_keys=args.hide_index_keys,
        desnake_labels=args.desnake_labels,
        pad_policy=args.pad_policy,
        prompt_format=None if fmt.is_default() else fmt.facts(),
        # a base other than Qwen (whose fingerprints predate bases)
        base=None if args.family.key == "qwen3.6-35b-a3b" else args.family.key,
        calculator=(
            f"{args.calculator_version}|{args.calculator_reader_id}"
            if getattr(args, "calculator_reader_id", None)
            else getattr(args, "calculator_version", None)
        ),
    )


def layout_records(args, adapters, adapter_temps) -> dict:
    """What each thing that answers recorded about the layout it was trained or fitted under, for the note a response
    served under another layout carries (decisio.serve.layout.notes): every loaded adapter (its file's `layout`, None
    when it records none or has no file), a tuned repository (its `defaults.layout`, None when none), the temperatures
    file's (when it records one) and a base flavor's (the header)."""
    out = {"adapters": {n: (adapter_temps.get(n) or {}).get("layout") for n in adapters}}
    if getattr(args, "layout_tuned", False):
        out["repository"] = getattr(args, "layout_recorded", None)
    tf = (getattr(args, "temperatures_file_facts", None) or {}).get("layout")
    if tf:
        out["temperatures_file"] = tf
    flavor = getattr(args, "flavor_report", None)
    if flavor and not getattr(args, "layout_tuned", False):  # a tuned repository's flavor is the repository's record
        out["flavor"] = {"name": flavor["name"], "layout": flavors.FLAVOR_LAYOUT}
    return out


def resolve_layout(args, fmt, sources, adapter_layouts):
    """(fmt with the layout this server serves, the decision): `decisio.serve.layout.decide_layout` from the flags, the
    base, the repository's and adapters' records and the stored tasks. Prints the decision."""
    from dataclasses import replace

    from decisio.serve import layout as lay

    plain = replace(fmt, layout="plain")
    records = list((sources["saved"] or {}).get("readout", [])) + list(sources["file_tasks"] or [])
    abstention = list((sources["saved"] or {}).get("abstention", [])) + list(sources["file_abstention"] or [])
    try:
        decision = lay.decide_layout(
            explicit=getattr(args, "layout", None),
            default=getattr(args, "layout_default", "plain"),
            tuned=getattr(args, "layout_tuned", False),
            recorded=getattr(args, "layout_recorded", None),
            adapters=adapter_layouts,
            tasks=lay.plain_fitted_readout(records, task_store_fingerprint(args, plain)),
            abstention=lay.plain_fitted_abstention(abstention, args.served_name),
        )
    except lay.LayoutConflict as e:
        raise SystemExit(f"LAYOUT: {e}")
    tf = getattr(args, "temperatures_file_facts", None) or {}
    if tf.get("layout") and tf["layout"] != decision["value"]:
        decision["notes"].append(f"--temperatures-file was fitted under the {tf['layout']} layout")
    print(lay.describe(decision), flush=True)
    if fmt.read_twice_under:
        cap = f" and at most {fmt.read_twice_max_questions} questions" if fmt.read_twice_max_questions else ""
        print(
            f"READ TWICE requests of at most {fmt.read_twice_under} counted input tokens{cap} are written twice",
            flush=True,
        )
    return replace(fmt, layout=decision["value"]), decision


def main():
    ap = build_parser()
    args = ap.parse_args()
    if args.metrics_port is not None and (not 1 <= args.metrics_port <= 65535 or args.metrics_port == args.port):
        ap.error("--metrics-port must be a different port in 1..65535")
    if args.head_engine or args.head_gpu_memory_utilization is not None:
        ap.error(
            "--head-engine and --head-gpu-memory-utilization were removed with two-engine mode: the intent head reads "
            "its hidden state from the serving engine (in the question's own request with an in-process engine); "
            "drop the flags (docs/upgrading.md)"
        )
    adapters = dict(a.split("=", 1) for a in args.adapter)
    if "none" in adapters:
        ap.error('an adapter cannot be named "none": a request\'s "adapter": "none" asks for the base')
    if args.default_adapter is not None and args.default_adapter not in adapters:
        ap.error(f"--default-adapter {args.default_adapter!r} is not a loaded adapter (loaded: {sorted(adapters)})")
    try:  # an unusable file is a refusal before the engine is built
        adapter_temps = adapter_temperatures.load(adapters, dict(a.split("=", 1) for a in args.adapter_temperatures))
    except (adapter_temperatures.AdapterFileError, ValueError) as e:
        ap.error(str(e))
    for name, entry in adapter_temps.items():
        print(
            f"ADAPTER TEMPERATURES {name} ({entry['source']}: {entry['file']}) "
            f"{json.dumps(adapter_temperatures.serving_temperatures(entry))}; types not listed keep the base's",
            flush=True,
        )
    for name in sorted(set(adapters) - set(adapter_temps)):
        print(
            f"WARNING: adapter {name} has no temperatures; it is served at the base's, which were fitted on the base",
            flush=True,
        )
    try:
        args.family, fmt = resolve_base(args)
    except ValueError as e:
        ap.error(str(e))
    tuned = bool((args.repository or {}).get("tuned"))
    print(base_line(args.family, args.model, args.backend, tuned), flush=True)
    try:
        args.engine = with_residual_head(args.engine, args.residual_head, args.family.key, args.backend)
    except ValueError as e:
        ap.error(str(e))
    if args.temperature <= 0:
        ap.error("--temperature must be positive (1 is off)")
    if args.repository_defaults:
        print(f"REPOSITORY DEFAULTS {json.dumps(args.repository_defaults, sort_keys=True)}", flush=True)
    if getattr(args, "calculator_version", None):
        print(
            f"CALCULATOR {args.calculator_version} (the repository's defaults): exact line values shown after a state "
            "the calculator reads with certainty; none otherwise",
            flush=True,
        )
    if args.calculator_reader is None:  # resolved by apply_repository_defaults; the rule reader where nothing ran it
        args.calculator_reader = "rules"
    # a repository's reader was checked with its file (decisio.hub.check_defaults); a reader flag is checked here
    if getattr(args, "calculator_reader_source", None) != "repository" and (
        why := calcs.check_flags(
            args.calculator_reader,
            args.calculator_tagger,
            args.calculator_thresholds,
            args.calculator_device,
        )
    ):
        ap.error(why)
    if getattr(args, "calculator_dtype", "float32") != "float32" and args.calculator_reader != "cascade":
        ap.error("--calculator-dtype is the cascade reader's tagger precision: it needs --calculator-reader cascade")
    if note := calcs.not_used_note(args.calculator_reader, getattr(args, "calculator_version", None)):
        print(note, flush=True)
    if getattr(args, "temperatures_file_facts", None):
        print(f"TEMPERATURES FILE {json.dumps(args.temperatures_file_facts, sort_keys=True)}", flush=True)
    if args.flavor_report:
        r = args.flavor_report
        print(f"FLAVOR {r['served_name']} ({r['name']})", flush=True)
        for k, v in sorted(r["overrides"].items()):
            print(f"FLAVOR OVERRIDE {k}: the flavor sets {v['flavor']!r}, served {v['served']!r}", flush=True)
        for note in r["pending"]:
            print(f"FLAVOR PENDING {note}", flush=True)
    if getattr(args, "profile_temperatures", None):
        print(f"BASE TEMPERATURES {json.dumps(args.profile_temperatures, sort_keys=True)}", flush=True)
    deep_gemm_guard(args.backend, os.environ, args.allow_deep_gemm)
    args.pad_policy = resolve_pad_policy(args.backend, args.pad_policy)
    if args.backend == "mlx":
        refused = [
            flag
            for flag, given in (
                ("--image-model", args.image_model),
                ("--one-engine", args.one_engine),
                ("--adapter", args.adapter),
                ("--adapter-temperatures", args.adapter_temperatures),
                ("--mode packed", args.mode == "packed"),
                (f"--multi-question {args.multi_question}", args.multi_question not in (None, "sequential")),
                ("--concurrency batched", args.concurrency == "batched"),
            )
            if given
        ]
        if refused:
            ap.error(f"--backend mlx serves the text route in separate mode, without {', '.join(refused)}")
    elif args.tokenizer:
        ap.error("--tokenizer is for --backend mlx (vLLM and the CPU stand-in use the model's own)")
    elif args.prefix_cache_mb is not None:
        ap.error("--prefix-cache-mb is for --backend mlx (vLLM has its own prefix cache)")
    if args.concurrency == "batched" and args.mode == "packed":
        ap.error("--concurrency batched scores the rows of separate mode together; --mode packed is one request each")
    if args.batch_max_requests < 1:
        ap.error("--batch-max-requests must be at least 1")
    for flag, value in (
        ("--mlx-memory-limit-gb", args.mlx_memory_limit_gb),
        ("--mlx-cache-limit-gb", args.mlx_cache_limit_gb),
    ):
        if value is not None and args.backend != "mlx":
            ap.error(f"{flag} is for --backend mlx")
        if value is not None and value < 0:
            ap.error(f"{flag} is a size in GiB, 0 or more")
    if args.mode == "packed" and not fmt.is_default():
        ap.error(
            "--mode packed reads the compact layout only: add --prompt-tail compact (and no --answer-slot or "
            "--label-variants)"
        )
    one = args.one_engine
    if one and not args.image_model:
        ap.error("--one-engine needs --image-model")
    try:  # the shares that fit one card, refused before either engine is built
        args.gpu_memory_utilization, args.image_gpu_memory_utilization = resolve_memory_shares(
            args.gpu_memory_utilization, args.image_gpu_memory_utilization, args.image_model, one, args.backend
        )
    except ValueError as e:
        ap.error(str(e))
    if args.image_prompt != "placed" and not args.image_model:
        ap.error("--image-prompt legacy needs --image-model (it is the Qwen image route's old layout)")
    if args.max_images is not None and not (args.image_model or args.images == "on"):
        ap.error("--max-images needs --image-model or --images on")
    if args.max_images is not None and args.max_images < 1:
        ap.error("--max-images must be at least 1")
    try:
        args.image_budget = resolve_images(args)
    except ValueError as e:
        ap.error(str(e))
    try:
        args.model_class, head_mode = resolve_head_mode(args.model_class, one, args.family)
    except ValueError as e:
        ap.error(str(e))
    second = [
        f
        for f, given in (
            ("--image-model", args.image_model),
            ("--one-engine", one),
        )
        if given
    ]
    given_length = args.max_model_len
    try:
        args.max_model_len, args.kv_cache_dtype = resolve_context(
            args.family, args.max_model_len, args.kv_cache_dtype, args.backend, args.image_model
        )
    except ValueError as e:
        ap.error(str(e))
    repo_default = ((args.repository or {}).get("defaults") or {}).get("batch_invariant")
    base_on = batch_invariant.base_default(getattr(args.family, "key", None), args.backend, args.image_model, args.mode)
    args.batch_invariant_report = batch_invariant.resolve(
        args.batch_invariant, repo_default, os.environ, args.backend, base_on
    )
    args.precision_casts_report = precision_casts.resolve(
        args.emulate_precision_casts, getattr(args, "fp8_weights", False), os.environ, args.backend
    )
    precision_casts.apply_in_process(args.precision_casts_report["on"])
    args.compile_pin_report = compile_pin.resolve(args.deterministic_compile, os.environ, args.backend)
    compile_pin.apply_in_process(args.compile_pin_report["on"])
    args.engine = compile_pin.merge_engine(args.engine, args.compile_pin_report["on"])
    if args.backend == "vllm" and (why_not := boundary_needs_cache(args.register_boundary, args.engine)):
        ap.error(why_not)
    args.engine_process, why = engine_process_guard(args.backend, args.engine_process, os.environ, second)
    args.context_source = "set by --max-model-len" if given_length is not None else None
    if isinstance(args.max_model_len, AutoContext) and (args.engine_process != "in" or second):
        # the fit is read from the engine's own configuration, which is the server's only with `--engine-process in`
        args.max_model_len = FLOOR
        args.context_source = (
            "default 32,768: the auto length needs one engine in the server's process and no image model"
        )
    elif given_length is None and not isinstance(args.max_model_len, AutoContext):
        args.context_source = "default 32,768" + (
            f" (this base's ceiling is {args.family.context_ceiling:,})" if args.family.context_ceiling == FLOOR else ""
        )
    args.multi_question = resolve_multi_question(args.family, args.multi_question, args.engine_process, args.backend)
    print(f"ENGINE PROCESS {args.engine_process} ({why}); multi-question {args.multi_question}", flush=True)
    try:  # the image model's revision and config, before the text engine is built
        args.image_revision = resolve_image_model(args) if args.backend != "mlx" else None
    except ValueError as e:
        ap.error(str(e))
    # the tagger's files: after the engine settings that must precede torch's import, before the layout and the tasks,
    # whose fingerprints name the reader in use
    calc_fallback = prepare_calculator_reader(args)
    from decisio.serve.tasks import TaskStore

    # what the stores hold decides the layout (a base with plain-fitted tasks loaded stays on plain), and the layout is
    # part of a task's fingerprint: a task is valid only for the model, the rendering and the layout it was fitted under
    sources = open_task_sources(args)
    fmt, args.layout_decision = resolve_layout(
        args, fmt, sources, {n: (adapter_temps.get(n) or {}).get("layout") for n in adapters}
    )
    # a request may ask for either layout: the store knows each one's fingerprint, and a task applies to the requests
    # of the layout it was fitted under
    from dataclasses import replace

    store = TaskStore(
        fingerprint=task_store_fingerprint(args, fmt),
        layouts={v: task_store_fingerprint(args, replace(fmt, layout=v)) for v in layout.LAYOUT_VALUES},
    )
    abstention_records, backend, task_report = load_tasks(args, store, sources)

    if one:  # the image engine alone, at the text engine's share of the card, serves both routes
        pad_to = None if args.pad_to == "none" else args.pad_to
        if args.backend == "hf":
            from decisio.serve.hf_letters import HFImageLettersEngine

            engine = HFImageLettersEngine(
                args.image_model,
                pad_to=pad_to,
                pad_where=args.pad_where,
                revision=args.image_revision,
                image_prompt=args.image_prompt,
            )
        else:
            from decisio.serve.image_engine import ImageLettersEngine

            engine = ImageLettersEngine(
                args.image_model,
                image_prompt=args.image_prompt,
                **({"max_images": args.max_images} if args.max_images is not None else {}),
                revision=args.image_revision,
                pad_to=pad_to,
                pad_where=args.pad_where,
                gpu_memory_utilization=args.gpu_memory_utilization,
                engine_kw=metrics_engine_kwargs(args),
            )
    elif args.backend == "hf":
        from decisio.serve.hf_letters import HFLettersEngine

        engine = HFLettersEngine(
            args.model,
            pad_to=None if args.pad_to == "none" else args.pad_to,
            pad_where=args.pad_where,
            revision=args.revision,
            device=args.hf_device,
            dtype=args.hf_dtype,
        )
        engine.fmt, engine.family = fmt, args.family
    elif args.backend == "mlx":
        from decisio.serve.mlx_engine import MLXLettersEngine

        make = MLXLettersEngine
        if args.images == "on" and args.family.image_route == "qwen":
            from decisio.serve.mlx_qwen_images import MLXQwenImageLettersEngine
            from decisio.serve.qwen_images import DEFAULT_MAX_IMAGES

            make = functools.partial(
                MLXQwenImageLettersEngine,
                vision_weights=args.vision_weights,
                image_budget=args.image_budget,
                max_images=args.max_images if args.max_images is not None else DEFAULT_MAX_IMAGES,
            )
        elif args.images == "on":
            from decisio.readout import residual_head
            from decisio.serve.gemma_images import DEFAULT_MAX_IMAGES
            from decisio.serve.mlx_images import MLXGemmaImageLettersEngine

            make = functools.partial(
                MLXGemmaImageLettersEngine,
                vision_weights=args.vision_weights,
                image_budget=args.image_budget,
                max_images=args.max_images if args.max_images is not None else DEFAULT_MAX_IMAGES,
                # the residual head's input on an image task: the state's layer mean comes out of the prefix's own
                # forward on the Mac, so the base the head is tested on always reads it (docs/tasks.md)
                state_mean_layers=(residual_head.LAYER,) if args.family.key in residual_head.BASES else (),
            )
        engine = make(
            args.model,
            tokenizer=args.tokenizer,
            family=args.family,
            prefix_cache_mb=args.family.mlx_prefix_cache_mb if args.prefix_cache_mb is None else args.prefix_cache_mb,
            prefix_cache_explicit=args.prefix_cache_mb is not None,
            memory_limit_gb=args.mlx_memory_limit_gb,
            cache_limit_gb=args.mlx_cache_limit_gb,
            pad_to=None if args.pad_to == "none" else args.pad_to,
            pad_where=args.pad_where,
            revision=args.revision,
        )
    else:
        if args.images == "on" and args.family.image_route == "qwen":
            from decisio.serve.qwen_images import DEFAULT_MAX_IMAGES, QwenImageLettersEngine

            make = functools.partial(
                QwenImageLettersEngine,
                image_budget=args.image_budget,
                max_images=args.max_images if args.max_images is not None else DEFAULT_MAX_IMAGES,
            )
        elif args.images == "on":
            from decisio.serve.gemma_images import DEFAULT_MAX_IMAGES, GemmaImageLettersEngine

            make = functools.partial(
                GemmaImageLettersEngine,
                image_budget=args.image_budget,
                max_images=args.max_images if args.max_images is not None else DEFAULT_MAX_IMAGES,
            )
        else:
            make = LettersEngine
        engine = make(
            args.model,
            mode=args.mode,
            pad_to=None if args.pad_to == "none" else args.pad_to,
            pad_where=args.pad_where,
            adapters=adapters,
            pack=args.pack,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            kv_cache_dtype=args.kv_cache_dtype,
            context_source=args.context_source,
            engine_kw=engine_kwargs(args),
            fmt=fmt,
            family=args.family,
            revision=args.revision,
        )
    engine.fmt = fmt
    engine.pad_policy, engine.multi_question = args.pad_policy, args.multi_question
    engine.concurrency, engine.batch_max_requests = args.concurrency, args.batch_max_requests
    engine.register_boundary = args.register_boundary = resolve_register_boundary(
        args.family, args.register_boundary, getattr(engine, "prefix_caching", True)
    )
    engine.repository = args.repository
    engine.repository_defaults = args.repository_defaults
    engine.temperatures_file = getattr(args, "temperatures_file_facts", None)
    engine.layout_decision = getattr(args, "layout_decision", None)
    engine.over_limit_tokens = args.over_limit_tokens
    if args.backend in ("mlx", "hf") and isinstance(args.max_model_len, int):
        engine.context_window = args.max_model_len
    if args.batch_invariant_report["on"]:
        args.batch_invariant_report["confirmed"] = batch_invariant.engine_state()
        sched = getattr(
            getattr(getattr(getattr(engine, "llm", None), "llm_engine", None), "vllm_config", None),
            "scheduler_config",
            None,
        )
        if sched is not None:  # vLLM's own budget: decisio sets none (a value in --engine is the caller's)
            args.batch_invariant_report["max_num_batched_tokens"] = int(sched.max_num_batched_tokens)
    print(batch_invariant.start_line(args.batch_invariant_report), flush=True)
    if args.precision_casts_report["on"]:
        args.precision_casts_report["confirmed"] = precision_casts.engine_state()
    print(precision_casts.start_line(args.precision_casts_report), flush=True)
    if args.compile_pin_report["on"]:
        args.compile_pin_report["confirmed"] = compile_pin.engine_state()
    print(compile_pin.start_line(args.compile_pin_report), flush=True)
    try:
        engine.header_limit_setting = header_limit.parse(args.header_limit)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    if args.think and not engine.can_think():
        why = getattr(engine, "think_blocked", lambda: None)() or "think needs the vLLM engine"
        raise SystemExit(f"--think: this engine cannot write reasoning ({why})")
    if args.over_limit == "truncate" and engine.prompt_limit() is None:
        raise SystemExit(
            "--over-limit truncate: this engine has no prompt ceiling to cut to; give --over-limit-tokens N"
        )
    print(
        "ENGINE",
        json.dumps({**engine.facts(), "pad_policy": args.pad_policy, "multi_question": args.multi_question}),
        flush=True,
    )
    image_engine = engine if one else None
    if args.image_model and not one and args.backend == "vllm":
        print(
            "ENGINE SHARES",
            json.dumps({"text": args.gpu_memory_utilization, "image": args.image_gpu_memory_utilization}),
            flush=True,
        )
    if args.image_model and not one:
        pad_to = None if args.pad_to == "none" else args.pad_to
        if args.backend == "hf":
            from decisio.serve.hf_letters import HFImageLettersEngine

            image_engine = HFImageLettersEngine(
                args.image_model,
                pad_to=pad_to,
                pad_where=args.pad_where,
                revision=args.image_revision,
                image_prompt=args.image_prompt,
            )
        else:
            from decisio.serve.image_engine import ImageLettersEngine

            image_engine = ImageLettersEngine(
                args.image_model,
                image_prompt=args.image_prompt,
                **({"max_images": args.max_images} if args.max_images is not None else {}),
                revision=args.image_revision,
                pad_to=pad_to,
                pad_where=args.pad_where,
                gpu_memory_utilization=args.image_gpu_memory_utilization,
                engine_kw=metrics_engine_kwargs(args, primary=False),
            )
        print("IMAGE ENGINE", json.dumps(image_engine.facts()), flush=True)
    if getattr(image_engine, "image_prompt", "placed") == "legacy":
        from decisio.serve.systemone import SystemOne as _SystemOne

        print(f"decisio: DEPRECATED: {_SystemOne.LEGACY_WARNING}", flush=True)
    hidden_engine = None
    if head_mode == "single-engine":
        if args.backend == "mlx":
            from decisio.readout import residual_head
            from decisio.serve.mlx_engine import MLXHiddenReadout

            hidden_engine = MLXHiddenReadout(
                engine,
                state_mean_layers=(residual_head.LAYER,) if args.family.key in residual_head.BASES else (),
            )
        elif args.backend == "hf":
            from decisio.serve.hidden_engine import HFReservedHiddenEngine

            hidden_engine = HFReservedHiddenEngine(
                args.model,
                pad_to=engine.pad_unit,
                pad_where=args.pad_where,
                revision=args.revision,
                device=args.hf_device,
                dtype=args.hf_dtype,
            )
            hidden_engine.family = args.family
            hidden_engine.fmt = fmt
        else:
            hidden_engine = single_engine_reader(engine, args)
        print("HEAD ENGINE", json.dumps(hidden_engine.facts()), flush=True)
    # the calculator's reader, loaded once, after the engine: on CUDA the tagger takes its memory from the headroom vLLM
    # leaves under --gpu-memory-utilization (about 0.5 GB for a base-size encoder), so it never shrinks the KV cache
    calc_reader = load_calculator_reader(args, calc_fallback, store, fmt)

    from decisio.serve.systemone import SystemOne

    so = SystemOne(
        engine,
        args.served_name,
        orders=args.orders,
        branch_log=args.branch_log,
        image_engine=image_engine,
        image_temperature_scale=args.family.image_temperature_scale,
        box_confidence=_box_confidence(args),
        abstain_option=args.abstain_option,
        hide_index_keys=args.hide_index_keys,
        describe_options=args.describe_options,
        noul_rendering=args.noul_rendering,
        noul_commit=args.noul_commit,
        over_limit=args.over_limit,
        think=args.think,
        think_factor=args.think_factor,
        think_budget=args.think_budget,
        think_types=getattr(args, "think_types", None),
        flavor=args.flavor_report,
        desnake_labels=args.desnake_labels,
        abstention=args.abstention,
        abstention_tasks=abstention_records,
        task_backend=backend,
        task_report=task_report,
        tasks_enabled=args.tasks,
        task_store=store,
        hidden_engine=hidden_engine,
        debug_readout=args.debug_readout,
        debug_box_tree=args.debug_box_tree,
        temperature=args.temperature,
        temperatures={
            "choice": args.temperature_choice,
            "noul": args.temperature_noul,
            "score": args.temperature_score,
        },
        adapter_temperatures={n: adapter_temperatures.serving_temperatures(e) for n, e in adapter_temps.items()},
        default_adapter=args.default_adapter,
        batch_invariant=args.batch_invariant_report,
        precision_casts=args.precision_casts_report,
        compile_pin=args.compile_pin_report,
        choice_bands=args.choice_bands,
        think_temperatures={
            "choice": args.think_temperature_choice,
            "noul": args.think_temperature_noul,
            "score": args.think_temperature_score,
        },
        layout_records=layout_records(args, adapters, adapter_temps),
        calculator=getattr(args, "calculator_version", None),
        calculator_reader=calc_reader,
    )
    if backend is not None and hasattr(backend, "sync_once"):
        from decisio.serve.task_store_shared import TaskSync

        TaskSync(backend).start()  # follows the shared store; the replica keeps serving if the store goes away
    # one engine state for every engine of this server: a dead engine refuses requests, turns /health to 503 and ends
    # the process with code 70, so that a restart policy starts a new server (decisio.serve.engine_health)
    health = EngineHealth()
    engines = [e for e in dict.fromkeys([engine, image_engine, hidden_engine]) if e is not None]
    for e in engines:
        e.health = health
    health.watch(engines)
    probe_ms = health.calibrate(engines)  # one timed probe per engine: the first request's probe allows for a slow one
    print("ENGINE PROBE", json.dumps({"ms": probe_ms, "deadline_s": health.probe_deadline_s()}), flush=True)
    from decisio.serve.metrics import Monitoring, run_server

    monitor = Monitoring(
        engine,
        so,
        health,
        enabled=args.metrics == "on",
        log_json=args.log_format == "json",
        task_labels=args.metrics_task_labels == "on",
        vllm=args.vllm_metrics == "on",
    )
    so.monitoring, so.metrics_port = monitor, args.metrics_port
    run_server(make_app(engine, so), monitor, args.host, args.port, args.metrics_port)


if __name__ == "__main__":
    run_or_die(main)
