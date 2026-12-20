# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""Letter readout: list the options with letter markers and read one answer position.

Scoring every option string as its own continuation costs one continuation row per option (77 for a
Banking77 question), and in serving each row carries its own copy of the question's cache, including
the Gated DeltaNet state. Score levels rendered " 0" to " 9" are two tokens each in the Qwen3.6
tokenizer, with an identical first token, so every level pays for a row that adds nothing.

The letter readout asks for the option's letter instead. Each question is then one prefill and one read
at its last position, through only the K label rows of the output layer: no option rows, no per-row
state copies. It needs no training, because a base model already answers multiple choice by letter,
which is MMLU's native format.

Labels are " A" to " Z", then " AA", " AB", ... in order, keeping only strings that encode to exactly
one token. In the Qwen3.6 tokenizer all 26 single letters and 544 of the 676 two-letter codes are
single tokens, so 255 labels exist without adding to the vocabulary.
"""

from __future__ import annotations

import json
import string
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

MAX_LABELS = 255  # the wire format's cap, an 8-bit option index

LETTERS_INSTRUCTION = "Answer with the letter only."
CODES_INSTRUCTION = "Answer with the code only."

# `--labels consonant-pairs`: two-letter uppercase codes without vowels or Y. " A" .. " J" are also
# words or word-starts (" I", " A"), and a base model over-picked " I" and " J" on MMLU-Pro; codes like
# " BK" carry no such meaning. 321 of the 400 pairs are single tokens in the Qwen3.6 tokenizer.
CONSONANTS = "BCDFGHJKLMNPQRSTVWXZ"
LABEL_SCHEMES = ("letters", "consonant-pairs")


def fmt_state(state):
    """How a state is rendered into the prompt, the same for serving and evaluation."""
    if isinstance(state, str):
        return state
    if isinstance(state, dict):  # "_" keys are item metadata, never shown
        return "\n".join(f"{k}: {v}" for k, v in state.items() if not k.startswith("_"))
    return str(state)


# a task's context and the request's state are joined by a blank line, as the state and the question are
CONTEXT_SEP = "\n\n"


class ContextState(str):
    """The state a request of a task with a context is read with (`context_state`): the text every engine reads, the
    context, a blank line and the rendered state, which also says where the context ends (`context`), so that a text
    engine can keep the context's tokens in its prefix cache once for every request of the task
    (decisio.serve.vllm_engine.LettersEngine._prepare_separate, "the context boundary"). An engine that does not look
    reads it as the string it is."""

    context: str

    def __new__(cls, context: str, state):
        out = super().__new__(cls, f"{context}{CONTEXT_SEP}{fmt_state(state)}")
        out.context = context
        return out

    def __reduce__(self):  # pickled as its context and the rendered state, which rebuild it
        return (ContextState, (self.context, str(self)[len(self.context) + len(CONTEXT_SEP) :]))


def context_state(context: str | None, state):
    """The state a request of a task with a context is read with: the context, a blank line, the rendered state
    (`ContextState`). The context comes first, so it is the same prefix on every request of the task; without a
    context, the state itself."""
    return state if not context else ContextState(context, state)


def _candidates():
    letters = string.ascii_uppercase
    yield from letters
    for a in letters:
        for b in letters:
            yield a + b


@lru_cache(maxsize=None)
def _labels_for(tok_key, k, tok, form="spaced"):
    out, seen = [], set()
    for code in _candidates():
        ids = tok.encode((" " + code) if form == "spaced" else code, add_special_tokens=False)
        if len(ids) != 1:
            continue
        if ids[0] in seen:
            raise AssertionError(f"label {code!r} collides with an earlier label's token {ids[0]}")
        seen.add(ids[0])
        out.append(code)
        if len(out) == k:
            return tuple(out)
    raise AssertionError(f"only {len(out)} single-token letter labels exist in this tokenizer, {k} were asked for")


def letter_labels(tok, k, form="spaced"):
    """The first `k` single-token letter codes, without the leading space ("A", "B", ... "AA", ...).

    `form`: the form that must be one token, "spaced" (" AA", today's rule) or "bare" ("AA", for a format that reads
    the bare form only: the template's answer slot with one form per label). In the Qwen3.6 tokenizer the two lists
    agree up to 85 options; past that the bare list skips CJ, CZ, EJ, GK and JL.

    Fails loudly rather than silently falling back to a multi-token label: a multi-token label would
    need a continuation row, which is exactly the cost this readout exists to remove.
    """
    if not 1 <= k <= MAX_LABELS:
        raise AssertionError(f"letter readout supports 1 to {MAX_LABELS} options, got {k}")
    if form not in ("spaced", "bare"):
        raise ValueError(f"form must be 'spaced' or 'bare', not {form!r}")
    return list(_labels_for(getattr(tok, "name_or_path", id(tok)), k, tok, form))


def consonant_pair_pool(tok):
    """Every two-consonant code whose " XY" is one token, alphabetical. Order it with order_pool."""
    out, seen = [], set()
    for a in CONSONANTS:
        for b in CONSONANTS:
            ids = tok.encode(" " + a + b, add_special_tokens=False)
            if len(ids) == 1 and ids[0] not in seen:
                seen.add(ids[0])
                out.append(a + b)
    return out


def pool_prior_prompt():
    """The content-free prompt a label pool is ordered under: no state and no option list, so the
    score of each code is its prior as an answer, not its position in some listing."""
    return f"N/A\n\nWhich option correctly answers the question?\n{CODES_INSTRUCTION}\nAnswer:"


def order_pool(pool, logprobs):
    """Flattest first: codes sorted by distance of their content-free log-probability from the pool's
    median, so every prefix of the order - the first K codes are what a K-option question uses - is
    as close to uniform as the pool allows. Ties keep alphabetical order."""
    lp = [float(x) for x in logprobs]
    med = sorted(lp)[len(lp) // 2]
    return [c for _, c in sorted(zip([abs(x - med) for x in lp], pool), key=lambda t: t[0])]


def label_token_ids(tok, labels):
    """Token id for each candidate string (with its leading space); each must be exactly one token."""
    ids = []
    for lab in labels:
        t = tok.encode(lab, add_special_tokens=False)
        if len(t) != 1:
            raise AssertionError(f"candidate {lab!r} is {len(t)} tokens; letter readout needs one")
        ids.append(t[0])
    if len(set(ids)) != len(ids):
        raise AssertionError(f"candidate labels collide: {labels}")
    return ids


PROMPT_MODES = ("base", "chat", "chat-think")


def chat_wrap(tok, prompt, mode):
    """A completion-format prompt (ending "\nAnswer:") in the given prompt mode.

    base:       unchanged.
    chat:       the body (without "\nAnswer:") as the user turn of the chat template with thinking
                disabled, then "Answer:" prefilled in the assistant turn. Qwen3.6's template disables
                thinking by writing an empty, closed "<think>\n\n</think>" block, so the check is that no
                think block is left open.
    chat-think: the template's default, which opens "<think>" and leaves it open.

    The one implementation for serving and evaluation, so the two cannot drift apart.
    """
    if mode == "base":
        return prompt
    if mode not in PROMPT_MODES:
        raise ValueError(f"unknown prompt mode {mode!r}")
    assert prompt.endswith("\nAnswer:"), prompt[-40:]
    kw = {"enable_thinking": False} if mode == "chat" else {}
    out = tok.apply_chat_template(
        [{"role": "user", "content": prompt[: -len("\nAnswer:")]}], add_generation_prompt=True, tokenize=False, **kw
    )
    if mode == "chat":
        check_thinking_closed(out, prompt[: -len("\nAnswer:")])
    return out + "Answer:"


def letters_prompt(tok, kind, body, instructions, options, pool=None, form="spaced"):
    """The letters-mode prompt and its candidate strings, for an already-formatted state `body`.

    Choice lists options as "A. <option>" lines. Score labels its levels with the same letters, so
    each is one token; the text-mode Score format (" 0" to " 9") is left alone because the trained
    adapters were trained on it. Yes/no is unchanged: " yes" and " no" are already single tokens.

    `pool` replaces the letters with an ordered list of codes (consonant_pair_pool + order_pool): the
    first K are used and the instruction asks for the code rather than the letter. `form`: as letter_labels.
    """
    if kind == "noul":
        return f"{body}\n\n{instructions}\nAnswer yes or no.\nAnswer:", [" yes", " no"]
    if pool is None:
        labs, say = letter_labels(tok, len(options), form), LETTERS_INSTRUCTION
    else:
        if len(options) > len(pool):
            raise AssertionError(f"{len(options)} options but only {len(pool)} codes in the pool")
        labs, say = list(pool[: len(options)]), CODES_INSTRUCTION
    if kind == "score":
        legend = "; ".join(f"{lab} = {o}" for lab, o in zip(labs, options))
        q = f"{body}\n\n{instructions}\nRate on this scale: {legend}.\n{say}"
    else:
        listing = "\n".join(f"{lab}. {o}" for lab, o in zip(labs, options))
        q = f"{body}\n\n{instructions}\nOptions:\n{listing}\n{say}"
    return q + "\nAnswer:", [" " + lab for lab in labs]


# ---- prompt formats: tail, answer slot, label forms -----------------------------------------------------------------

PROMPT_TAILS = ("compact", "spaced")
ANSWER_SLOTS = ("prefill", "template")
LABEL_VARIANTS = ("single", "summed")
LAYOUTS = ("plain", "header")
# the header layout: the request's questions listed before the state, as jev-brain and FlexDM do
QUESTIONS_HEAD = "Questions that will be asked about the context:\n"
# read twice: the user turn written again after this line, for a short request
READ_AGAIN = "\n\nRead the same input again before answering:\n"


# a request's declared question list (`"header_questions"`): carried on each engine question under this key, it replaces
# the request's own instruction lines in the header (decisio.serve.header_questions)
DECLARED_KEY = "header_questions"


def header_instructions(questions) -> list[str]:
    """The instruction lines the header of a request lists, before any header limit: the list the request declared
    (the same on every question of it) where it declared one, else each question's own instructions in order."""
    for q in questions:
        declared = q.get(DECLARED_KEY)
        if declared is not None:
            return list(declared)
    return [q["instructions"] for q in questions]


def layout_header(instructions) -> str:
    """The questions of a request listed before its state (`--layout header`): a heading, one "- <instructions>" line
    per question in the request's order, and a blank line. The state follows it in the same user turn."""
    return QUESTIONS_HEAD + "".join(f"- {text}\n" for text in instructions) + "\n"


# chat template dialects (PromptFormat.template): "" renders the checkpoint's own chat template; "strands-chat" writes
# the prompt a Strands Decider checkpoint was trained on (its decision_config.json `"prompt": "strands-chat"`) without
# any chat template: "<bos><|turn>user\n<state>\n{state}\n</state>\n<question ...>...</question><turn|>\n<|turn>model\n"
TEMPLATE_DIALECTS = ("", "strands-chat")
STRANDS_CHAT = "strands-chat"
STRANDS_HEAD = "<bos><|turn>user\n"
STRANDS_TAIL = "<turn|>\n<|turn>model\n"
STRANDS_QUESTION = '<question type="'
STRANDS_HEADERS = {
    "noul": "Decide whether the statement is true of the state.",
    "choice": "Select exactly one option.",
    "score": "Rate the state against the ordered levels below (lowest first).",
}
STRANDS_ANSWER = "Answer with the code of one option.\n</question>"
# a yes/no side without a description, as Strands Decider describes it
STRANDS_NOUL_DEFAULTS = {
    "false": "the statement does not hold for this state",
    "true": "the statement holds for this state",
}


def strands_content(x) -> str:
    """A state, an instruction or a description as Strands Decider writes it: a string stripped, structured content as
    indented JSON in its own key order, nothing for None."""
    if x is None:
        return ""
    if isinstance(x, str):
        return x.strip()
    return json.dumps(x, indent=2, ensure_ascii=False)


def strands_option(name: str, description: str) -> str:
    """One option's text after its code ("A."): a space and the name, then a space, an em dash (U+2014) and a space and
    the description, each part on one line, either part left out when empty."""
    name, description = " ".join(name.split()), " ".join(description.split())
    return (f" {name}" if name else "") + (f" \u2014 {description}" if description else "")


def strands_question_text(tok, kind, instructions, options):
    """A question's part of a strands-chat prompt and its labels: `kind` is the question's own type (noul, choice,
    score), `options` each option's text after its code (`strands_option`), in the order shown. The codes are the bare
    single-token letter codes (A .. Z, AA ..), read in the template slot."""
    codes = letter_labels(tok, len(options), "bare")
    listing = "".join(f"{c}.{o}\n" for c, o in zip(codes, options))
    head = f'{STRANDS_QUESTION}{kind}">\n{STRANDS_HEADERS[kind]}\n' + (f"{instructions}\n" if instructions else "")
    return f"{head}<options>\n{listing}</options>\n{STRANDS_ANSWER}", list(codes)


def state_body(state, fmt: "PromptFormat") -> str:
    """A request's state as the format writes it into the prompt: `strands_content` under strands-chat, `fmt_state`
    under every other format."""
    return strands_content(state) if fmt.template == STRANDS_CHAT else fmt_state(state)


def strands_turn(content: str) -> str:
    """The strands-chat prompt of `content`, which is a state, a blank line and a strands question
    (`strands_question_text`): the state inside <state> tags, the question after them, then the model's turn opened. The
    blank line before the question is the one place the state ends; a request whose state or question also holds it is
    refused, not guessed. Content without a question (the engine's probes of the template's head and tail) is written
    between the head and the tail as it is."""
    marker = "\n\n" + STRANDS_QUESTION
    n = content.count(marker) + content.startswith(STRANDS_QUESTION)
    if n == 0:
        return STRANDS_HEAD + content + STRANDS_TAIL
    if n > 1:
        raise ValueError("strands-chat: the state or a question holds the text that starts a question; refused")
    if content.startswith(STRANDS_QUESTION):
        state, question = "", content
    else:
        i = content.index(marker)
        state, question = content[:i], content[i + 2 :]
    state_part = "<state>\n" + (f"{state}\n" if state else "") + "</state>\n"
    return STRANDS_HEAD + state_part + question + STRANDS_TAIL


# thinking blocks a chat template may write; with thinking off each must be closed
THINK_MARKERS = (("<think>", "</think>"), ("<|channel>", "<channel|>"))


@dataclass(frozen=True)
class PromptFormat:
    """How a letters question is put to the chat model; every row the engine builds goes through it.

    tail     compact: "<instructions>\nOptions:\n<listing>\nAnswer with the letter only." (a score as a legend);
             spaced: "<instructions>\n\nOptions:\n<listing>\n\n" + decisio.readout.spaced.ANSWER_LINE (score levels
             listed as options)
    slot     prefill: "Answer:" after the template's generation prompt; template: the template's own first
             assistant position (Qwen3.6 with thinking off: after its empty, closed "<think>" block)
    variants single: one token per label, the form the slot reads (" A" after "Answer:", "A" in the template
             slot); summed: every single-token form of a label (" A" and "A"; " yes", "yes", " Yes", "Yes"; a
             byte-fallback token where the tokenizer has one), read as allowed tokens of the same request, their
             probabilities summed per label
    system_prompt  a system turn before the question (decisio.readout.system_prompt): the Gemma base's setting
             (decisio.families), off for the Qwen base
    layout   plain: the user turn is the state, a blank line, the question (the served prompt); header: the request's
             questions are listed first (`layout_header`), then the state and the question as plain. Opt-in
             (--layout header); a state read for one set of questions is not reused for another
    read_twice_under  0: off; N: when a request read once is at most N counted input tokens (the header, the state
             and each question's own text, what usage.input_tokens reports for it), each question's user turn is
             written twice, joined by READ_AGAIN. Opt-in (--read-twice-under N); roughly doubles the tokens computed
             for such a request
    read_twice_max_questions  0: no cap; R: a request with more than R questions is read once, whatever its size
             (--read-twice-max-questions R): the cost of a doubled request grows with its questions, which the token
             count does not see
    template the prompt dialect: "" (the checkpoint's chat template, thinking disabled) or "strands-chat" (the
             Strands Decider prompt, written without a chat template: `strands_turn`, `strands_question_text`)

    The default is the compact layout, the served prompt before 2026-10-03, token for token, so tasks fitted under it
    keep their fingerprint; the server's own default is the spaced layout (--prompt-tail)."""

    tail: str = "compact"
    slot: str = "prefill"
    variants: str = "single"
    system_prompt: bool = False
    layout: str = "plain"
    read_twice_under: int = 0
    read_twice_max_questions: int = 0
    template: str = ""

    def __post_init__(self):
        for value, allowed, what in (
            (self.tail, PROMPT_TAILS, "tail"),
            (self.slot, ANSWER_SLOTS, "slot"),
            (self.variants, LABEL_VARIANTS, "variants"),
            (self.layout, LAYOUTS, "layout"),
            (self.template, TEMPLATE_DIALECTS, "template"),
        ):
            if value not in allowed:
                raise ValueError(f"PromptFormat.{what} must be one of {allowed}, not {value!r}")
        if (
            isinstance(self.read_twice_under, bool)
            or not isinstance(self.read_twice_under, int)
            or self.read_twice_under < 0
        ):
            raise ValueError(
                f"PromptFormat.read_twice_under must be 0 (off) or a token count, not {self.read_twice_under!r}"
            )
        if (
            isinstance(self.read_twice_max_questions, bool)
            or not isinstance(self.read_twice_max_questions, int)
            or self.read_twice_max_questions < 0
        ):
            raise ValueError(
                "PromptFormat.read_twice_max_questions must be 0 (no cap) or a number of questions, not "
                f"{self.read_twice_max_questions!r}"
            )
        if self.read_twice_max_questions and not self.read_twice_under:
            raise ValueError("PromptFormat.read_twice_max_questions limits read twice, which is off (read_twice_under)")

    def is_default(self) -> bool:
        return self == PromptFormat()

    def core(self) -> "PromptFormat":
        """This format without its request-level layout (header, read twice): how one row's text and labels are
        rendered, which those layouts leave as they are."""
        return replace(self, layout="plain", read_twice_under=0, read_twice_max_questions=0)

    def label_form(self) -> str:
        """The letter-code list the format needs: "bare" when it reads the bare form only, else "spaced"."""
        return "bare" if (self.variants, self.slot) == ("single", "template") else "spaced"

    def facts(self) -> dict:
        # the system prompt enters only when on, so the facts (and task fingerprints) of every Qwen format are unchanged
        return {
            "tail": self.tail,
            "slot": self.slot,
            "variants": self.variants,
            **({"system_prompt": True} if self.system_prompt else {}),
            # the layout enters only when on, so the facts (and task fingerprints) of every served format are
            # unchanged; a task fitted under one layout is not applied under another
            **({"layout": self.layout} if self.layout != "plain" else {}),
            **({"read_twice_under": self.read_twice_under} if self.read_twice_under else {}),
            **({"read_twice_max_questions": self.read_twice_max_questions} if self.read_twice_max_questions else {}),
            # the dialect enters only when set, so the facts of every other base are unchanged
            **({"template": self.template} if self.template else {}),
        }


DEFAULT_FORMAT = PromptFormat()


def question_body(tok, kind, instructions, options, fmt: PromptFormat = DEFAULT_FORMAT):
    """A question's own text, the part after "<state>\n\n" in the user turn, and its label strings (" A", ...;
    " yes", " no"). Under the default format exactly what letters_prompt writes between the state's blank line and
    "\nAnswer:"."""
    form = fmt.label_form()
    if fmt.tail == "compact":
        full, cands = letters_prompt(tok, kind, "", instructions, options, form=form)
        assert full.startswith("\n\n") and full.endswith("\nAnswer:")
        return full[2 : -len("\nAnswer:")], cands
    from decisio.readout.spaced import ANSWER_LINE

    if kind == "noul":
        return f"{instructions}\n\nAnswer with yes or no, and nothing else:", [" yes", " no"]
    labs = letter_labels(tok, len(options), form)
    listing = "\n".join(f"{lab}. {o}" for lab, o in zip(labs, options))
    return f"{instructions}\n\nOptions:\n{listing}\n\n{ANSWER_LINE}", [" " + lab for lab in labs]


def template_text(text: str, content: str | None) -> str:
    """The rendered chat prompt without the caller's own words: `content` (the user turn as written, which a chat
    template may trim) cut out of `text` at its last occurrence. Without `content`, or where the template changed it
    beyond trimming so it is not found, `text` whole (the stricter reading: a refusal, never a missed open block)."""
    if not content or not content.strip():
        return text
    c = content.strip()
    i = text.rfind(c)
    return text if i < 0 else text[:i] + text[i + len(c) :]


def check_thinking_closed(text: str, content: str | None = None) -> None:
    """Refuse a prompt whose chat template left a thinking block open. Only the template's own markers count: a state,
    question or option that quotes `<think>` (an abstract about reasoning models, a code sample) is the caller's text,
    not an open block, so it is cut out first (`content`, the user turn as written). A block is open when the template
    opened more than it closed: a template that turns thinking off by closing a block it never opened (a generation
    prompt that ends "</think>") leaves none open."""
    own = template_text(text, content)
    for open_, close in THINK_MARKERS:
        if own.count(open_) > own.count(close):
            raise AssertionError(f"thinking left open in chat mode: {text[-80:]!r}")


def chat_turn(tok, content, fmt: PromptFormat = DEFAULT_FORMAT) -> str:
    """One question's chat prompt: the system turn (if the format has one), `content` as the user turn, the template's
    generation prompt with thinking disabled, then "Answer:" under the prefill slot. With the default format this is
    chat_wrap(tok, content + "\nAnswer:", "chat"), the prompt evaluation scores, by construction."""
    if fmt.core().is_default():
        return chat_wrap(tok, content + "\nAnswer:", "chat")
    if fmt.template == STRANDS_CHAT:
        return strands_turn(content)
    messages = [{"role": "user", "content": content}]
    if fmt.system_prompt:
        from decisio.readout.system_prompt import SYSTEM_PROMPT

        messages.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
    out = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    check_thinking_closed(out, content)
    return out + ("Answer:" if fmt.slot == "prefill" else "")


def _byte_token(tok, ch):
    """The id of a byte-fallback token for one ASCII character ("<0x41>" for "A"), or None (byte-level BPE
    tokenizers such as Qwen's have none)."""
    if len(ch) != 1 or ord(ch) > 127:
        return None
    name = f"<0x{ord(ch):02X}>"
    tid = tok.convert_tokens_to_ids(name)
    unk = getattr(tok, "unk_token_id", None)
    return tid if isinstance(tid, int) and tid >= 0 and tid != unk and tok.convert_ids_to_tokens(tid) == name else None


def _one_token(tok, text):
    ids = tok.encode(text, add_special_tokens=False)
    return ids[0] if len(ids) == 1 and tok.decode(ids) == text else None


def label_forms(tok, cand, fmt: PromptFormat = DEFAULT_FORMAT) -> tuple[int, ...]:
    """The token ids read for one label string (" A", " yes"), in a fixed order.

    single: one token, the form the slot reads (spaced after "Answer:", bare in the template slot), which must be
    one token. summed: every form that is exactly one token (spaced, bare, and for yes / no the capitalised forms;
    a byte-fallback token where the tokenizer has one), at least one."""
    lab = cand.strip()
    if fmt.variants == "single":
        text = (" " + lab) if fmt.slot == "prefill" else lab
        ids = tok.encode(text, add_special_tokens=False)
        if len(ids) != 1:
            raise AssertionError(f"label {text!r} is {len(ids)} tokens; the letter readout needs one")
        return (ids[0],)
    texts = [" " + lab, lab]
    if lab.isalpha() and lab.islower():  # yes / no
        texts += [" " + lab.capitalize(), lab.capitalize()]
    forms = [_one_token(tok, t) for t in texts] + [_byte_token(tok, lab)]
    out = tuple(dict.fromkeys(t for t in forms if t is not None))
    if not out:
        raise AssertionError(f"label {lab!r} has no single-token form in this tokenizer")
    return out


def label_groups(tok, cands, fmt: PromptFormat = DEFAULT_FORMAT):
    """A question's label ids: a list of ints, one token per label, under single (the prefill slot's is exactly
    label_token_ids, today's rule); a tuple of per-label tuples of ids under summed. Two labels never share a token."""
    if fmt.variants == "single" and fmt.slot == "prefill":
        return label_token_ids(tok, cands)
    groups = tuple(label_forms(tok, c, fmt) for c in cands)
    flat = [t for g in groups for t in g]
    if len(set(flat)) != len(flat):
        raise AssertionError(f"label forms collide: {cands}")
    return [g[0] for g in groups] if fmt.variants == "single" else groups


def is_grouped(lab) -> bool:
    return bool(lab) and isinstance(lab[0], tuple)


def allowed_ids(lab) -> list[int]:
    """The token ids a question's read allows (every form of every label, in label order)."""
    return [t for g in lab for t in g] if is_grouped(lab) else list(lab)


def label_logprobs(lab, lp_of):
    """Per-label log-probabilities from per-token ones (`lp_of(token id)`, a log-softmax over allowed_ids(lab)): the
    tokens themselves for one token per label; the log of each label's summed probability otherwise. float64."""
    if not is_grouped(lab):
        return np.array([lp_of(t) for t in lab], dtype=np.float64)
    out = []
    for g in lab:
        v = np.array([lp_of(t) for t in g], dtype=np.float64)
        m = v.max()
        out.append(m + np.log(np.exp(v - m).sum()))
    return np.array(out, dtype=np.float64)


def label_log_softmax(z_allowed, lab):
    """Per-label log-probabilities from the logits of allowed_ids(lab), in that order: the log-softmax over the allowed
    ids (what vLLM returns as processed log-probabilities), then label_logprobs. float64."""
    z = np.asarray(z_allowed, dtype=np.float64)
    z = z - z.max()
    lp = z - np.log(np.exp(z).sum())
    at = {t: i for i, t in enumerate(allowed_ids(lab))}
    return label_logprobs(lab, lambda t: lp[at[t]])
