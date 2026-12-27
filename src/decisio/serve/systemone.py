# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""TypeSafe's System One wire format (`POST /v1/systemone`, `GET /v1/models`) on the letters engine.

The request and response schemas are TypeSafe's own (typesafe-sdk 0.7.0, `_schemas/models.py`, generated from
api.typesafe.ai/openapi.json; MIT). Each question becomes one
question of the state-plus-questions engine and is rendered by the same letters readout as `/v1/answer`, so a request
whose criteria carry no descriptions scores exactly the token rows `/v1/answer` scores (a conformance check).
The mapping was fixed before any benchmark item was sent (runs/2026-09-27_boards-baseline):

  state         passed to the engine unchanged (a string as is; an object as `key: value` lines, like evaluation)
  instructions  a string as is; an object or array as compact JSON; absent or blank: a fixed default per type
  noul          instructions, then "Yes means: <true>" / "No means: <false>" lines when criteria are given; P(yes)
  choice        options in the request's key order, shown "<key>: <description>" or "<key>"; letters readout
  score         levels in criteria order as the letters legend; score = probability-weighted mean level
  confidence    the System One adapter's rules (choice: max rescaled from uniform; score: concentration at the mode)
  usage         input_tokens = state + each question's own text in this tokenizer (plus the header the layout lists, a
                task's context, and the second copy of every row under read-twice: what is read); output_tokens = one
                per question

Two-order mode (after Reflex, github.com/kshetrajna12/reflex, MIT, `prompt.distinct_orders` and
`ensemble.disagreement`): each question is also read in one distinct second order (seeded by its name; the swap for two
options; "Answer no or yes." for yes/no), the two distributions are averaged per label, and the disagreement (mean
total-variation distance of each branch from their average) goes to a branch log, never into the response.
"""

from __future__ import annotations

import base64
import contextlib
import functools
import hashlib
import json
import logging
import os
import random
import re
import secrets
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from pydantic_core import PydanticCustomError

from decisio import flavors
from decisio.names import DEBUG_KEY, check_format, header, request_header, same_fingerprint
from decisio.readout import box as boxmod
from decisio.readout import labels_needed, residual_head
from decisio.readout.letters import CONTEXT_SEP, SHARED_KEY, context_state, fmt_state, header_instructions
from decisio.serve import calculator_serving as calcs
from decisio.serve import dynamic, header_limit
from decisio.serve import fast_table as FT
from decisio.serve import fast_table_learn as FTL
from decisio.serve import header_questions as hq
from decisio.serve import image_marks as marks
from decisio.serve import labels as LB
from decisio.serve import layout as lay
from decisio.serve import over_limit as over
from decisio.serve import think as thinking
from decisio.serve.adapter_temperatures import band_table
from decisio.serve.combine import reads_serial
from decisio.serve.engine_health import client_error
from decisio.serve.stack import sha256 as stack_sha256
from decisio.serve.task_backends import (
    WRITE_INTENT,
    TaskConflict,
    TaskPersistError,
    TaskStoreReadOnly,
    TaskStoreUnavailable,
    WriteIntent,
)
from decisio.serve.tasks import (
    FAST_TABLE_VOLATILE,
    IMAGE_ROUTE,
    IMAGE_TASK_BASES,
    ImageInput,
    TaskSelectionError,
    context_sha,
    context_text,
    head_applies,
    head_v2_applies,
)
from decisio.serve.temperature import apply_temperature

JSONContent = Any  # str | dict | list, as the SDK's schema allows

HOLDOUT_RULE = (
    "examples with the same input go to the same side; groups are ordered by the sha256 of the task id and the input "
    "and the first ones, up to the held-out share, certify; the fit sees the rest"
)
SUPPLIED_RULE = "the certification examples were supplied separately and share no input with the fit examples"


# ---- wire schema (TypeSafe's SystemOneRequest and its questions) -----------------------------------------------------


logger = logging.getLogger(__name__)


class NoulCriteria(BaseModel):
    true: JSONContent | None = None
    false: JSONContent | None = None


class NoulQuestion(BaseModel):
    type: Literal["noul"]
    instructions: JSONContent | None = None
    criteria: NoulCriteria | None = None


# System One's cap on the options of a choice (`maxProperties: 255` in its OpenAPI): more is a 422 `too_long`, as there
MAX_CHOICE_OPTIONS = 255
# System One's message for it, word for word (docs/api.md): pydantic 2.14.2 ends its own with "not more" instead of the
# count, so the cap is checked here rather than by `max_length`, and the message does not follow pydantic's wording
CHOICE_TOO_LONG = "Dictionary should have at most {max_length} items after validation, not {actual_length}"


class ChoiceQuestion(BaseModel):
    type: Literal["choice"]
    instructions: JSONContent | None = None
    # the cap stays in the schema (`maxProperties`), and is enforced by the validator below
    criteria: dict[str, JSONContent | None] = Field(
        ..., min_length=1, json_schema_extra={"maxProperties": MAX_CHOICE_OPTIONS}
    )

    @field_validator("criteria")
    @classmethod
    def _at_most_255(cls, v):
        if len(v) > MAX_CHOICE_OPTIONS:
            raise PydanticCustomError(
                "too_long",
                CHOICE_TOO_LONG,
                {"field_type": "Dictionary", "max_length": MAX_CHOICE_OPTIONS, "actual_length": len(v)},
            )
        return v


class ScoreQuestion(BaseModel):
    type: Literal["score"]
    instructions: JSONContent | None = None
    criteria: list[JSONContent] = Field(..., min_length=1)


class BoxQuestion(BaseModel):
    """Where one target is in an image. No criteria; extra fields are ignored like the other question types.

    Served on the `--images on` route of a Gemma 4 base, Qwen3.5-4B or Qwen3.8-27B (`decisio.families.BOX_BASES`);
    refused with 422 on Qwen3.5-9B, and a request with a Box and no image is refused.
    """

    type: Literal["box"]
    instructions: JSONContent | None = None


class BoxEdges(BaseModel):
    """The four edges of a box, as fractions of the image's height (top, bottom) and width (left, right)."""

    top: float
    bottom: float
    left: float
    right: float

    @field_validator("top", "bottom", "left", "right")
    @classmethod
    def _two_decimals(cls, v: float) -> float:
        return round(v, 2)


class BoxAnswer(BaseModel):
    type: Literal["box"] = "box"
    box: BoxEdges
    confidence: float


Question = Annotated[NoulQuestion | ChoiceQuestion | ScoreQuestion | BoxQuestion, Field(discriminator="type")]


class Asset(BaseModel):
    """System One's image asset: an image that replaces its placeholder, with its bytes in `data_base64` (and their
    `format`), or, in a multipart request, the name of the image part that holds them."""

    type: Literal["image"] = "image"  # System One's schema requires nothing of an asset
    format: Literal["png", "jpg", "jpeg"] | None = None
    data_base64: str | None = None
    part: str | None = None


class TaskApplier:
    """What a shared task store applies other replicas' tasks through (decisio.serve.task_store_shared): as an import
    does, nothing is fitted again; a record of another stack is kept and not applied, a certificate made under another
    serving stack is suspended when it is served."""

    def __init__(self, systemone):
        self.so = systemone

    def apply(self, kind: str, records: list) -> None:
        if kind == "readout":
            if self.so.task_store is not None:
                store = self.so.task_store
                store.load(records, persist=False)
                for r in records:  # a task that learns: its learner now, so that the poll reads its learned state
                    if r.get("learn") and store.applies(r):
                        self.so.learning.get(store.snapshot(r["id"]))
        else:
            self.so.load_abstention(records, persist=False)

    def occupant(self, record: dict):
        """The task this replica serves in `record`'s slot (the same question, layout and context), or None."""
        store = self.so.task_store
        return None if store is None else store.by_key.get(store.slot(record))

    def applies(self, task: dict) -> bool:
        store = self.so.task_store
        return store is not None and store.applies(task)

    def supersede(self, kind: str, record: dict, by_id: str) -> None:
        """A task the store holds that the task this replica serves in its slot shadows: not served here. One of this
        server's stack is listed as superseded (DELETE removes it); one of another stack is simply not loaded here."""
        store = self.so.task_store
        if kind == "readout" and store is not None and store.applies(record):
            store.superseded[record["id"]] = by_id

    def drop(self, kind: str, task_id: str) -> None:
        if kind == "readout":
            if self.so.task_store is not None:
                self.so.task_store.remove(task_id, persist=False)
            self.so.learning.forget(task_id)  # the replica that removed it deletes its learned rows and versions
        else:
            self.so.tasks.pop(task_id, None)


def request_count(t) -> int:
    """How many labelled examples a task's registration request gave, before a certificate's held-out split: stored
    since the temperature-and-bias fit; for an older task, its fit examples plus a held-out split's share."""
    if t.get("n_request") is not None:
        return int(t["n_request"])
    split = ((t.get("certificate") or {}).get("split")) or {}
    held = int(split.get("certify_examples") or 0) if split.get("method") == "holdout" else 0
    return int(t.get("n_examples") or 0) + held


def calibration_rule_stale(t, large_types=()) -> bool:
    """A kept calibration fitted by another rule than this release's (`calibration.CURRENT_METHOD`) for a task whose
    question is in `large_types` (the base's `large_calibration_types`, `calibration.in_large_scope`) and whose request
    had at least `calibration.min_examples_for_fit(K)` labelled examples: not what this release fits for such a task."""
    from decisio.readout.calibration import CURRENT_METHOD, in_large_scope, min_examples_for_fit

    cal = (t or {}).get("calibration") or {}
    k = len((t or {}).get("options") or ()) or int(cal.get("K") or 0)
    return (
        in_large_scope(large_types, (t or {}).get("type", "choice"), k)
        and bool(cal.get("applied"))
        and cal.get("method") != CURRENT_METHOD
        and request_count(t) >= min_examples_for_fit(k)
    )


class SystemOneRequest(BaseModel):
    model_config = ConfigDict(extra="allow")  # extensions (`orders`) and fields TypeSafe may add later are ignored
    state: str | dict[str, Any] | list[Any]
    # TypeSafe's API requires `model`; imajev's requests (github.com/mohit67890/imajev, Apache-2.0) omit it, so it is
    # optional here and the response names the served model when it is absent
    model: str | None = None
    questions: dict[str, Question] = Field(..., min_length=1)
    # System One's images: placeholders in the state and the questions' texts, replaced by these (`bind_assets` does it
    # before the request is validated, so a validated request never carries them)
    assets: dict[str, Asset] | None = Field(None, min_length=1)
    # decisio's extensions are read from the extra fields, so that the declared ones stay System One's (C5,
    # decisio.serve.systemone_conformance): `orders`, `adapter`, `over_limit`, `think`, `layout`, and `task` (a
    # registered task named by its id: it answers the request's questions that ask its question, whatever task they
    # would find by themselves, so that two tasks of one question with different contexts can both be served)


# the note on every text request read under the header layout (x-decisio-note): its questions come before the state,
# so a later request with other questions about the same state shares no cached prefix with it and reads it again
HEADER_NOTE = (
    "header layout: the questions are read before the state, so a later request with other questions about this "
    "state reads the whole state again; send all questions about a state in one request, the same "
    '"header_questions" on every request about it, or "layout": "plain"'
)
# the note on a request that declared its header (`"header_questions"`): the cache is shared, the accuracy unmeasured
HEADER_DECLARED_NOTE = (
    'header layout with "header_questions": every request about this state that sends the same list shares its '
    "cached prefix; the accuracy of a header that lists questions the request does not ask is not measured yet"
)
# the states a header-layout counter remembers (state digest -> header digest), least recently seen out first
HEADER_SEEN_MAX = 4096
# the warning of a request whose state already starts with its task's context (x-decisio-warning)
CONTEXT_TWICE = "state starts with the task's context; send only the varying part"
# the refusal (422) of a request whose question has no task under its layout but a task with a context under the
# other one: it is never read without the context
CONTEXT_ELSEWHERE = (
    "task {id!r} asks this question with a context and is fitted under the {layout} layout, and this request is read "
    'under the {request_layout} one; send the request with "layout": "{layout}"'
)


# ---- mapping --------------------------------------------------------------------------------------------------------


def render_text(x) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


# absent instructions (the wire format allows them): the letters prompt needs a question line, or the question's text
# would start with whitespace and merge with the state's last token (PREREG amendment 1, before any measurement)
DEFAULT_INSTRUCTIONS = {"noul": "Is this true?", "choice": "Which option applies?", "score": "Which level applies?"}


INDEX_KEY = re.compile(r"^([A-Za-z]+[_\- ]?)?(\d+)$")


def index_keys(criteria: dict) -> bool:
    """True when a choice question's keys are a pure enumeration carrying no meaning of their own: every key is one
    shared word stem plus a number (or a bare number), the numbers are exactly 0..n-1 or 1..n (in any order: a shuffled
    enumeration is still no more than an index), and every option has a non-empty description to show instead (the
    Decision Index's intent format: `option_0` ... `option_76`, each described by its intent name). Keys such as
    `sku_12`, `room 101` or `2xl` are meaning, not an index."""
    keys = list(criteria)
    matches = [INDEX_KEY.match(k) for k in keys]
    if len(keys) < 2 or not all(matches) or len({(m.group(1) or "").lower() for m in matches}) != 1:
        return False
    nums = sorted(int(m.group(2)) for m in matches)
    if nums not in (list(range(len(nums))), list(range(1, len(nums) + 1))):
        return False
    return all(d is not None and render_text(d).strip() != "" for d in criteria.values())


SNAKE_LABEL = re.compile(r"^[a-z]+(?:_[a-z]+)*$")


def snake_label(label: str) -> bool:
    """True for a snake_case label: lowercase words joined by underscores, at least two words (no digits, capitals,
    spaces or punctuation): the Decision Index's BANKING77 names such as `card_arrival`. Any other label is left as sent
    (two of BANKING77's 77: `Refund_not_showing_up`, `reverted_card_payment?`)."""
    return "_" in label and SNAKE_LABEL.match(label) is not None


def to_engine_question(
    q, hide_index_keys: bool = True, desnake_labels: bool = True, describe_options: bool = True
) -> tuple[dict, list[str]]:
    """(engine question dict, the answer keys in engine option order) for one wire question.

    `hide_index_keys` (the served default): a choice question whose keys are a pure enumeration (`index_keys`) shows
    each option's description alone; the keys stay the answer's keys. Otherwise an option shows `key: description`, or
    the key alone. Rendering `B. option_1: card_linking` put a second index beside our letters, which the single-order
    readout confused with its own (runs/2026-09-27_boards-baseline, EVAL_CARD.md).

    `desnake_labels` (the served default): when the options are shown as bare labels (index keys hidden, or keys without
    descriptions), each snake_case label (`snake_label`) is shown with spaces (`card arrival`) and every other label as
    sent; the keys stay the answer's keys. `key: description` renderings are never changed.

    `describe_options` (the served default; `--no-describe-options` turns it off): an option with a description is
    shown as its description alone, with no key; an option without one is shown as its key (de-snaked as above).
    The keys stay the answer's keys. If two options would then read the same, the question is rendered as without
    the rule."""
    instr = render_text(q.instructions).strip() or DEFAULT_INSTRUCTIONS[q.type]
    if q.type == "noul":
        extra = []
        if q.criteria is not None:
            if q.criteria.true is not None:
                extra.append(f"Yes means: {render_text(q.criteria.true)}")
            if q.criteria.false is not None:
                extra.append(f"No means: {render_text(q.criteria.false)}")
        text = "\n".join([instr, *extra]) if extra else instr
        return {"kind": "noul", "instructions": text}, ["yes", "no"]
    if q.type == "choice":
        keys = list(q.criteria)
        bare = None  # options shown as bare labels, if they are
        if hide_index_keys and index_keys(q.criteria):
            bare = [render_text(d) for d in q.criteria.values()]
        elif all(d is None or render_text(d) == "" for d in q.criteria.values()):
            bare = list(keys)
        if bare is None and describe_options:
            has = [d is not None and render_text(d) != "" for d in q.criteria.values()]
            shown = [
                render_text(d) if h else (k.replace("_", " ") if desnake_labels and snake_label(k) else k)
                for (k, d), h in zip(q.criteria.items(), has)
            ]
            if len(set(shown)) == len(shown):
                return {"kind": "choice", "instructions": instr, "options": shown}, keys
        if bare is not None:
            if desnake_labels:
                bare = [x.replace("_", " ") if snake_label(x) else x for x in bare]
            return {"kind": "choice", "instructions": instr, "options": bare}, keys
        shown = [
            f"{k}: {render_text(d)}" if d is not None and render_text(d) != "" else k for k, d in q.criteria.items()
        ]
        return {"kind": "choice", "instructions": instr, "options": shown}, keys
    levels = [render_text(c) for c in q.criteria]
    return {"kind": "score", "instructions": instr, "options": levels}, [str(i) for i in range(len(levels))]


UNKNOWN_KEY = "__unknown__"


NOUL_RENDERINGS = ("words", "letters", "letters-keys")


def noul_as_letters(q, keys_shown: bool = False) -> tuple[dict, list[str]] | None:
    """A yes/no question as a two-option choice read from the option letters (--noul-rendering letters): the false
    side first, each side shown as its criteria description, "No" and "Yes" for a side without one;
    `keys_shown` (letters-keys) names the sides, "No: <false>" and "Yes: <true>". Returns the engine question and its
    keys in engine order (["no", "yes"]), or None when the two sides would read the same (the question is then asked
    in words)."""
    instr = render_text(q.instructions).strip() or DEFAULT_INSTRUCTIONS["noul"]
    crit = q.criteria

    def side(desc, word):
        text = None if desc is None else render_text(desc).strip()
        if not text:
            return word
        return f"{word}: {text}" if keys_shown else text

    options = [side(crit.false if crit else None, "No"), side(crit.true if crit else None, "Yes")]
    if options[0] == options[1]:
        return None
    return {"kind": "choice", "instructions": instr, "options": options}, ["no", "yes"]


def key_order(lp, swapped: bool) -> np.ndarray:
    """A readout's label log-probabilities in its question's key order: reversed for a yes/no question asked as
    letters (`engine_question`'s `swapped`, read false first), as every yes/no readout is read as (yes, no)."""
    lp = np.asarray(lp)
    return lp[::-1].copy() if swapped else lp


COMMIT_LO, COMMIT_HI = 0.20, 0.80


# A certified task whose traffic alert is on stops certifying its answers (`certified_reason: traffic_changed`) until
# the alert clears, unless its certify block says `"suspend_on_alert": false`. The promise is for traffic like the
# examples.
SUSPEND_ON_ALERT = True

# The number of orders a certification reads (`served_rows`: one question, one order), whatever the server's --orders.
# The serving stack records it, so a certificate made on a server started with --orders 2 is the one made anywhere
# else; a request of another number of orders is not certified (`certified_reason: orders_changed`), and the
# certificate is not suspended by it. A certificate made by an earlier release on such a server recorded the server's 2,
# though its reads were one order: it is read as 1 (`SystemOne.certificate_stack`, `SystemOne.stack_sha`).
CERTIFIED_ORDERS = 1


def recorded_orders(stack: dict) -> int:
    """The orders a stored serving stack (a certificate's) records; absent, the certified number."""
    return int((stack.get("serving") or {}).get("orders", CERTIFIED_ORDERS))


def with_orders(stack: dict, orders: int) -> dict:
    """`stack` with its serving orders set to `orders` (a copy; the input is not changed)."""
    if recorded_orders(stack) == orders:
        return stack
    return {**stack, "serving": {**(stack.get("serving") or {}), "orders": orders}}


# a catch-all option: the words of an option's key that say "none of the above"
CATCH_ALL = re.compile(
    r"\b(other|others|none|neither|unknown|unclear|irrelevant|miscellaneous|misc|else|nonsense|oos|"
    r"out[ _-]?of[ _-]?(scope|domain)|not[ _-]?applicable|n/?a|no[ _-]?intent|can'?t[ _-]?tell|cannot[ _-]?tell)\b"
)


def has_catch_all(keys) -> bool:
    return any(CATCH_ALL.search(str(k).lower().replace("_", " ")) for k in keys)


def commit_noul(p: np.ndarray) -> np.ndarray:
    """--noul-commit: a yes/no answer with 0.20 < P(yes) < 0.80 is reported at the band's edge on its own side, 0.80 if
    P(yes) > 0.5 and 0.20 otherwise (exactly 0.5 stays no, the served tie-break); outside the band it is unchanged. An
    output transform: the answer never changes, its probability does."""
    py = float(p[0])
    if COMMIT_LO < py < COMMIT_HI:
        py = COMMIT_HI if py > 0.5 else COMMIT_LO
    return np.array([py, 1.0 - py])


def with_abstain(eq: dict, keys: list[str], option: str) -> tuple[dict, list[str]]:
    """The engine question with one more option, `option` (e.g. "can't tell"), listed last; yes/no questions become a
    three-option choice (yes, no, option). Its key is UNKNOWN_KEY. No training: the option is only offered."""
    if eq["kind"] == "noul":
        return {"kind": "choice", "instructions": eq["instructions"], "options": ["yes", "no", option]}, [
            "yes",
            "no",
            UNKNOWN_KEY,
        ]
    return {**eq, "options": [*eq["options"], option]}, [*keys, UNKNOWN_KEY]


def abstain_answer(q, keys: list[str], p: np.ndarray, abstained: bool | None = None) -> dict:
    """imajev's extension from a distribution whose last entry is the offered "can't tell" option: `unknown_probability`
    is that entry, `abstained` is whether it is the most likely outcome (or the task's threshold decision, when given),
    and the answer's own probabilities are over the real options, conditional on answering (imajev's decoder multiplies
    them by 1 - unknown_probability); a yes/no answer's `noul` is P(yes) plus half the unknown mass, imajev's
    convention."""
    unknown, real = float(p[-1]), np.asarray(p[:-1], dtype=np.float64)
    if abstained is None:
        abstained = bool(unknown > real.max())
    if q.type == "noul":
        out = {"type": "noul", "noul": float(real[0] + unknown / 2)}
    else:
        out = to_answer(q, keys[:-1], real / real.sum())
    return {**out, "unknown_probability": unknown, "abstained": abstained}


def second_order(name: str, q: dict, keys: list[str]) -> tuple[dict, list[int]]:
    """The second branch of two-order mode and its permutation (position j shows original option perm[j])."""
    if q["kind"] == "noul":
        return dict(q, noul_order="no_yes"), [0, 1]
    n = len(q["options"])
    rng = random.Random(f"0:{name}")  # Reflex's seeding: one question's order never depends on the others
    perm = list(range(n))
    if n == 2:
        perm = [1, 0]
    else:
        for _ in range(50):
            rng.shuffle(perm)
            if perm != list(range(n)):
                break
    return dict(q, options=[q["options"][j] for j in perm]), perm


def choice_confidence(p) -> float:
    k = len(p)
    if k == 1:
        return 1.0
    return float((max(p) - 1.0 / k) / (1.0 - 1.0 / k))


def score_confidence(p) -> float:
    k = len(p)
    if k == 1:
        return 1.0
    mode = int(np.argmax(p))
    dist = float(sum(pi * abs(i - mode) for i, pi in enumerate(p)))
    centre = (k - 1) / 2
    uniform_mad = sum(abs(i - centre) for i in range(k)) / k
    return max(0.0, 1.0 - dist / uniform_mad)


class UnknownAdapter(LookupError):
    """A request named an adapter this server did not load (a 404 that names it and the ones that are loaded)."""


class NonFiniteReadout(RuntimeError):
    """An engine returned NaN or infinity as a probability. It is a fault in the model's arithmetic on this server (a
    dtype or matmul precision the checkpoint does not survive, a checkpoint that does not belong to the base's
    profile), not in the request, so the route answers 500 with a message that says so (`add_routes`), never 400."""


def prompt_figures(infos, totals=False) -> dict:
    """The x-decisio-prompt figures over several engine reads: the mean prompt tokens per question, and the mean the
    prefix cache served (each read's per-row `cached_tokens`, or its `cached_tokens_mean` for every row). {} when no
    read reported its prompt tokens."""
    tokens, cached = [], []
    for info in infos:
        rows = [float(x) for x in (info.get("engine_prompt_tokens") or [])]
        if not rows:
            continue
        tokens += rows
        per_row = info.get("cached_tokens")
        if isinstance(per_row, list) and len(per_row) == len(rows):
            cached += [float(x) for x in per_row]
        elif isinstance(info.get("cached_tokens_mean"), (int, float)):
            cached += [float(info["cached_tokens_mean"])] * len(rows)
    if not tokens:
        return {}
    return {
        "prompt_tokens_mean": float(np.mean(tokens)),
        **({"prompt_tokens_total": sum(tokens), "cached_tokens_total": sum(cached)} if totals else {}),
        **({"cached_tokens_mean": float(np.mean(cached))} if cached else {}),
    }


# the response fields of a request's groups (`SystemOne._answer_groups`) that are means over questions, merged weighted
# by each group's questions; the ones that name one read, the first group's
_MEAN_FIELDS = frozenset(("prompt_tokens_mean", "cached_tokens_mean"))
# what names one read, one state or one setting: the first part's (the state is the same in each part)
_FIRST_FIELDS = frozenset(
    ("request_id", "route", "model", "adapter", "state_truncated", "factor", "budget", "layout", "header_limited")
)


def _merged(items, key=None):
    items = [(v, w) for v, w in items if v is not None]
    if not items:
        return None
    vals = [v for v, _ in items]
    if key in _FIRST_FIELDS:
        return vals[0]
    if all(isinstance(v, dict) for v in vals):
        keys = list(dict.fromkeys(k for v in vals for k in v))
        return {k: _merged([(v.get(k), w) for v, w in items], k) for k in keys}
    if all(isinstance(v, bool) for v in vals):
        return any(vals)
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
        if key in _MEAN_FIELDS:
            return sum(v * w for v, w in items) / sum(w for _, w in items)
        return sum(vals)
    if all(isinstance(v, list) for v in vals):
        if key == "tasks":
            return sorted({x for v in vals for x in v})
        if key == "types":
            return list(dict.fromkeys(x for v in vals for x in v))
        return [x for v in vals for x in v]
    if all(v == vals[0] for v in vals):
        return vals[0]
    if all(isinstance(v, str) for v in vals):
        return "; ".join(dict.fromkeys(vals))
    return vals[0]


def merge_group_outputs(parts, names) -> dict:
    """One response from the responses of a request's groups of questions [(response, its question count)], each read
    under its own layout: the answers in the request's order; counts, token counts and stage times summed; the means
    over questions weighted by each group's questions; lists joined (the tasks once each); notes joined."""
    out = _merged(parts)
    answers = {}
    for o, _ in parts:
        answers.update(o["answers"])
    out["answers"] = {n: answers[n] for n in names}
    return out


def require_finite(p, what: str = "an engine probability") -> None:
    if not np.isfinite(np.asarray(p, dtype=np.float64)).all():
        raise NonFiniteReadout(f"{what} is not finite (NaN or infinity)")


def top_index(keys, p, among=None) -> int:
    """The declared choice: the most probable option; among options whose probabilities are exactly equal, the one whose
    key sorts first (Unicode code-point order), so the choice never depends on the order of the keys on the wire (JSON
    objects are unordered, and clients that serialise with sorted keys reorder them; docs/handoffs/tasks.md,
    "Exact ties"). `among`: the candidate indices (default: all)."""
    idx = list(range(len(p))) if among is None else list(among)
    require_finite([p[i] for i in idx], "a choice question's probability")
    m = max(p[i] for i in idx)
    return min((i for i in idx if p[i] == m), key=lambda i: keys[i])


def to_answer(q, keys, p) -> dict:
    p = [float(x) for x in p]
    require_finite(p, f"a {q.type} question's probability")
    if q.type == "noul":
        return {"type": "noul", "noul": p[0]}
    if q.type == "choice":
        top = keys[top_index(keys, p)]
        return {
            "type": "choice",
            "choice": top,
            "confidence": choice_confidence(p),
            "probabilities": dict(zip(keys, p)),
        }
    return {
        "type": "score",
        "score": float(sum(i * pi for i, pi in enumerate(p))),
        "confidence": score_confidence(p),
        "legend": {str(i): c for i, c in enumerate(q.criteria)},
        "probabilities": dict(zip(keys, p)),
    }


def disagreement(branches: list[np.ndarray]) -> float:
    m = np.stack(branches)
    return float(0.5 * np.abs(m - m.mean(0)).sum(1).mean())


IMAGE_DATA_URL = re.compile(r"data:image/[\w.+-]+;base64,[A-Za-z0-9+/=]+")


def decode_data_url(value: str) -> bytes:
    m = (
        re.fullmatch(r"data:image/[\w.+-]+;base64,([A-Za-z0-9+/=\s]+)", value.strip())
        if isinstance(value, str)
        else None
    )
    if m is None:
        raise ValueError("images must be data:image/...;base64 URLs")
    return base64.b64decode(m.group(1), validate=False)


def extract_state_images(state, placed: bool = False, first: int = 1, tag: str | None = None):
    """imajev's rule: data:image URIs anywhere in the state become images, in reading order, replaced by "[image N]".
    `placed` (the Gemma image route): each is replaced by its mark (`decisio.serve.image_marks`) instead, numbered from
    `first`, carrying `tag` (the request's, a fresh one when not given)."""
    found = []
    tag = tag or marks.new_tag()

    def one(m):
        found.append(m.group(0))
        return marks.mark(first + len(found) - 1, tag) if placed else f"[image {len(found)}]"

    def walk(node):
        if isinstance(node, str):
            return IMAGE_DATA_URL.sub(one, node) if "data:image/" in node else node
        if isinstance(node, list):
            return [walk(x) for x in node]
        if isinstance(node, dict):
            return {k: walk(v) for k, v in node.items()}
        return node

    return walk(state), found


class ImageRequestError(ValueError):
    """An image problem in a request that uses `assets`. System One answers these with 400 and
    `{"detail": {"error_type": "api_usage_error", "message": ...}}` (the route's handler does the same)."""


class BoxRequestError(ImageRequestError):
    """A Box question this request or this server cannot answer: 400 `api_usage_error`, with what to change."""


class BoxBaseRefused(BoxRequestError):
    """A Box question on a base whose Box answers are refused (`Family.box` false): 422 `api_usage_error`, naming the
    bases that answer one. The request is well formed; this server's base does not answer it."""


class BoxReadError(RuntimeError):
    """The model's reply to a Box question had no readable box: 502, naming the question. No box is ever made up."""


class ImageRequestTooLarge(ImageRequestError):
    """An image reference over System One's size limits: 413 in the same error shape."""


MAX_REFERENCE_BYTES = 1024  # one placeholder name, in UTF-8 (System One's limit)
MAX_REFERENCES_BYTES = 65536  # all the names of a request together
IMAGE_PART_TYPES = ("image/png", "image/jpeg", "image/jpg", "application/octet-stream")


def check_image_part_type(name: str, content_type: str | None) -> None:
    """System One's rule for a multipart image part: `image/png`, `image/jpeg`, `image/jpg`, `application/octet-stream`
    or no content type; any other is a 400. Parameters and case do not matter."""
    if not content_type:
        return
    kind = content_type.split(";")[0].strip().lower()
    if kind not in IMAGE_PART_TYPES:
        raise ImageRequestError(
            f'Part "{name}" has content type "{kind}": an image part is image/png, image/jpeg, image/jpg or '
            "application/octet-stream, or has no content type."
        )


def place_listed_images(payload: dict, count: int, tag: str):
    """Images that came as a list (imajev's `images`, multipart parts) carry no place of their own, but the text may
    name it: a literal "[image N]" in the state or in a question's instructions or criteria is image N's reference
    position (the first occurrence in reading order: the state, then each question's instructions, then its criteria;
    a later one stays text, as one image has one place). That occurrence becomes the image's mark, exactly as an asset's
    placeholder or a data:image URI in the same place does, so every encoding of a picture reads the same. Returns the
    payload and the numbers of the images with no marker in the text, which open the state."""
    found: set[int] = set()
    literal = re.compile(r"\[image (\d+)\]")

    def sub(text: str) -> str:
        def one(m):
            n = int(m.group(1))
            if 1 <= n <= count and n not in found:
                found.add(n)
                return marks.mark(n, tag)
            return m.group(0)

        return literal.sub(one, text) if "[image " in text else text

    def walk(node):
        if isinstance(node, str):
            return sub(node)
        if isinstance(node, list):
            return [walk(x) for x in node]
        if isinstance(node, dict):
            return {k: walk(v) for k, v in node.items()}
        return node

    out = dict(payload)
    if "state" in out:
        out["state"] = walk(out["state"])
    if isinstance(out.get("questions"), dict):
        qs = {}
        for qname, q in out["questions"].items():
            if isinstance(q, dict):
                q = dict(q)
                if "instructions" in q:
                    q["instructions"] = walk(q["instructions"])
                if isinstance(q.get("criteria"), (dict, list)):
                    c = q["criteria"]
                    q["criteria"] = {k: walk(v) for k, v in c.items()} if isinstance(c, dict) else walk(c)
            qs[qname] = q
        out["questions"] = qs
    return out, [i for i in range(1, count + 1) if i not in found]


def bind_assets(
    payload: dict,
    parts: dict[str, bytes] | None = None,
    placed: bool = False,
    scopes: list | None = None,
    tag: str | None = None,
):
    """System One's `assets`: every placeholder (an asset's name, found as or inside a string of the state, a question's
    instructions or its criteria's descriptions, longest name first) becomes the marker "[image N]", N counting the
    occurrences in reading order (the state, then each question: instructions, then criteria), and the asset's bytes
    become image N, once per occurrence, exactly as a data:image URI in the state does (`extract_state_images`). Option
    keys are not searched. Returns (the payload without `assets`, the images' bytes in order, the score questions'
    original levels by name, so the legend can show the text the caller wrote). `parts`: a multipart request's image
    parts by name. Raises ImageRequestError for an asset that is not usable or never used, an image part that no asset
    uses or two assets share.

    `placed` (the Gemma image route): each occurrence becomes a mark (`decisio.serve.image_marks`) that the engine
    turns into the image at that place, in the state's text or in one question's own text; the marks carry `tag`, the
    request's own (a fresh one when not given), so text that merely looks like a mark stays text.
    `scopes`, a list the call fills, gets one entry per image in order: None for an image in the
    state, the question's name for an image in its instructions or criteria."""
    assets = payload.pop("assets", None)
    if assets is None:
        return payload, [], {}
    if not isinstance(assets, dict) or not assets:
        raise ImageRequestError("assets must be a non-empty object of placeholder names to images.")
    sizes = [len(n.encode()) for n in assets if isinstance(n, str)]
    if any(n > MAX_REFERENCE_BYTES for n in sizes):
        raise ImageRequestTooLarge(f"An asset's placeholder name is over {MAX_REFERENCE_BYTES} bytes of UTF-8.")
    if sum(sizes) > MAX_REFERENCES_BYTES:
        raise ImageRequestTooLarge(f"The assets' placeholder names are over {MAX_REFERENCES_BYTES} bytes in total.")
    data: dict[str, bytes] = {}
    used_parts: set[str] = set()
    for name, raw in assets.items():
        if not isinstance(name, str) or not name.strip():
            raise ImageRequestError("Each asset needs a placeholder name that is not empty or only whitespace.")
        try:
            asset = Asset.model_validate(raw)
        except ValidationError:
            raise ImageRequestError(f'Asset "{name}": an image asset has type "image" and format png, jpg or jpeg.')
        if asset.part is not None:
            if not parts or asset.part not in parts:
                raise ImageRequestError(f'Asset "{name}": no image part named "{asset.part}" in the request.')
            if asset.part in used_parts:
                raise ImageRequestError(f'Image part "{asset.part}" is used by more than one asset.')
            used_parts.add(asset.part)
            data[name] = parts[asset.part]
            continue
        if asset.format is None:
            raise ImageRequestError(f'Asset "{name}": format must be png, jpg or jpeg.')
        try:
            blob = base64.b64decode(asset.data_base64 or "", validate=True)
        except ValueError:
            raise ImageRequestError(f'Asset "{name}": data_base64 is not valid base64.')
        if not blob:
            raise ImageRequestError(f'Asset "{name}": data_base64 is empty.')
        data[name] = blob
    unused_parts = sorted(set(parts or ()) - used_parts)
    if unused_parts:
        raise ImageRequestError(f'Image part "{unused_parts[0]}" is not used by any asset.')

    pattern = re.compile("|".join(re.escape(n) for n in sorted(data, key=len, reverse=True)))
    blobs: list[bytes] = []
    used: set[str] = set()
    tag = tag or marks.new_tag()
    scope: list = [None]  # where the text being searched stands: None for the state, else a question's name

    def sub(text: str) -> str:
        def one(m):
            blobs.append(data[m.group(0)])
            used.add(m.group(0))
            if scopes is not None:
                scopes.append(scope[0])
            return marks.mark(len(blobs), tag) if placed else f"[image {len(blobs)}]"

        return pattern.sub(one, text)

    def walk(node):
        if isinstance(node, str):
            return sub(node)
        if isinstance(node, list):
            return [walk(x) for x in node]
        if isinstance(node, dict):
            return {k: walk(v) for k, v in node.items()}
        return node

    legends: dict[str, list] = {}
    out = dict(payload)
    if "state" in out:
        out["state"] = walk(out["state"])
    if isinstance(out.get("questions"), dict):
        qs = {}
        for qname, q in out["questions"].items():
            if not isinstance(q, dict):
                qs[qname] = q
                continue
            scope[0] = qname
            q = dict(q)
            if "instructions" in q:
                q["instructions"] = walk(q["instructions"])
            crit = q.get("criteria")
            if isinstance(crit, dict):  # option keys are answers' names: only the descriptions are searched
                q["criteria"] = {k: walk(v) for k, v in crit.items()}
            elif isinstance(crit, list):
                if q.get("type") == "score":
                    legends[qname] = list(crit)
                q["criteria"] = walk(crit)
            qs[qname] = q
        out["questions"] = qs
    unused = [n for n in data if n not in used]
    if unused:
        raise ImageRequestError(f'Asset "{unused[0]}" is not used: its name appears in no text of the request.')
    return out, blobs, legends


def option_set(q, described: bool = False) -> str:
    """A choice question's task identity for abstention: its options (keys and descriptions, in any order). The same
    question asked of different states keeps its options, whatever its instructions (the Decision Index puts the
    utterance there). `described`: as `decisio.serve.tasks.task_key`, the --describe-options rule changes how this
    question is shown, so a threshold fitted under the other rendering is not applied."""
    crit = sorted([k, render_text(d)] for k, d in q.criteria.items()) if q.type == "choice" else None
    spec = {"type": q.type, "criteria": crit, **({"rendering": "describe_options"} if described else {})}
    return hashlib.sha256(json.dumps(spec, ensure_ascii=False).encode()).hexdigest()


def option_keys(q) -> str:
    """A choice question's task identity by its option keys alone: the set of keys, whatever their descriptions, their
    order and the question's instructions. For a family of questions that share their labels but not their texts (a
    multiple-choice exam: the keys A to D and "idk", each item with its own four answers), where `option_set` would see
    a different question every time."""
    spec = {"type": q.type, "keys": sorted(q.criteria) if q.type == "choice" else None}
    return hashlib.sha256(json.dumps(spec, ensure_ascii=False).encode()).hexdigest()


def abstention_route(t: dict) -> str:
    """The route an abstention task applies on: `image` for one fitted on image examples read by the server's own
    engine (requests with images on an `--images on` base), else `text` (every record written before the field, and
    a task of the `--image-model` engine, which applies where it always did)."""
    return t.get("route") or "text"


def _serial(method):
    """A method whose engine reads take the serial path on a batched server (decisio.serve.combine.serial_reads): a
    certified task's answers and a task's registration and certification reads stay a function of the request alone,
    so a certificate is made and served on reads no other traffic shares."""
    import functools

    from decisio.serve.combine import serial_reads

    @functools.wraps(method)
    def run(*args, **kwargs):
        with serial_reads():
            return method(*args, **kwargs)

    return run


def _in_layout(method):
    """A method that takes `layout=` (a request's or a registration's; None: the one in effect, else the server's own)
    and runs under it (decisio.serve.layout.using): its engine reads build that layout's prompts and its tasks are
    fitted under that layout's fingerprint."""

    @functools.wraps(method)
    def run(self, *args, layout=None, **kwargs):
        with lay.using(layout if layout is not None else self.request_layout):
            return method(self, *args, **kwargs)

    return run


def _in_task_list(method):
    """A method whose first argument is a task and which reads that task's questions: it reads them under the task's
    declared list (`hq.for_task`; none for a task registered without `"header_questions"`), so its rows are the rows
    the task was fitted and certified on."""

    @functools.wraps(method)
    def run(self, t, *args, **kwargs):
        with hq.for_task(t.get(hq.FIELD) if isinstance(t, dict) else None):
            return method(self, t, *args, **kwargs)

    return run


def teach_outcomes(rts) -> dict:
    """Per calibration outcome, how many of a request's questions were answered through a registered task: "applied"
    (its calibration is applied), "gate_kept_base" (an image task whose no-harm gate kept the model's confidence) or
    "not_applied" (no calibration is applied: too few examples, no clear gain, a head serves it)."""
    out: dict[str, int] = {}
    for t in rts:
        if t is None:
            continue
        cal = t.get("calibration") or {}
        gate = cal.get("gate")
        kind = (
            "applied" if cal.get("applied") else "gate_kept_base" if gate and not gate.get("passed") else "not_applied"
        )
        out[kind] = out.get(kind, 0) + 1
    return out


class SystemOne:
    """Serves the wire format on a text engine and, optionally, an image engine (decisio.serve.image_engine): requests
    with images go to the image engine, every other request to the text engine."""

    def __init__(
        self,
        engine,
        served_name: str,
        orders: int = 1,
        branch_log: str | None = None,
        release_date: str = "2026-09-27",
        description: str = "",
        image_engine=None,
        image_temperature_scale: float | None = None,
        abstain_option: str | None = None,
        hide_index_keys: bool = True,
        desnake_labels: bool = True,
        describe_options: bool = True,
        noul_rendering: str = "words",
        noul_commit: bool = False,
        abstention: bool = True,
        abstention_tasks: list[dict] | None = None,
        task_backend=None,
        task_report: dict | None = None,
        tasks_enabled: bool = True,
        task_store=None,
        hidden_engine=None,
        debug_readout: bool = False,
        debug_box_tree: bool = False,
        temperature: float = 1.0,
        temperatures: dict | None = None,
        adapter_temperatures: dict | None = None,
        think_temperatures: dict | None = None,
        choice_bands: dict | None = None,
        over_limit: str = "refuse",
        think: bool = False,
        think_factor: float = thinking.DEFAULT_FACTOR,
        think_budget: int = thinking.DEFAULT_BUDGET,
        think_types: list | None = None,
        flavor: dict | None = None,
        default_adapter: str | None = None,
        batch_invariant: dict | None = None,
        precision_casts: dict | None = None,
        compile_pin: dict | None = None,
        layout_records: dict | None = None,
        box_confidence=None,
        calculator: str | None = None,
        calculator_reader: calcs.Reader | None = None,
    ):
        # the map from presence times raw edge confidence to the confidence a Box answer carries (decisio.readout.box);
        # the identity until a card read has fitted one for the served model
        self.box_confidence = box_confidence or boxmod.ConfidenceMap()
        self.engine, self.image_engine, self.name, self.orders = engine, image_engine, served_name, orders
        # the layouts what answers was trained or fitted under (decisio.serve.layout.notes): a response served under
        # another layout says so (`layout_note`); empty for a server that records none
        self.layout_records = dict(layout_records or {})
        # the calculator block format this server shows (decisio.calculator; None: none), only ever the one its model
        # records (`--calculator auto` and a repository's defaults.calculator), and what it did (/health)
        # (never in packed mode, which reads no block: its requests, registrations and fingerprints all go without it)
        self.calculator = None if getattr(engine, "mode", None) == "packed" else calculator
        # how the calculator reads a state (calcs.Reader): the rule reader by default; the cascade (a preview, its
        # tagger loaded once at start) only where a flag asks for it and the block is shown
        self.calc_reader = calculator_reader if calculator_reader is not None and self.calculator else calcs.Reader()
        self.calc_counts = calcs.Counts(self.calculator, self.calc_reader)
        # a named configuration (decisio.flavors): its name, overrides and pending values; None for a server with no
        # flavor, which is then exactly what it was (the model it echoes, the fingerprint, the headers)
        self.flavor = dict(flavor) if flavor else None
        # the loaded adapter that answers a request naming none (--default-adapter); "none" asks for the base
        self.default_adapter = default_adapter
        # vLLM's batch-invariant kernels (decisio.serve.batch_invariant): {"on", "source", "confirmed"}; None where the
        # server does not run them, which is then exactly what it was
        self.batch_invariant = dict(batch_invariant) if batch_invariant and batch_invariant.get("on") else None
        # inductor's emulate_precision_casts (decisio.serve.precision_casts): {"on", "source", "confirmed"}; None where
        # the server does not run it, which is then exactly what it was
        self.precision_casts = dict(precision_casts) if precision_casts and precision_casts.get("on") else None
        # a compile with no timed choices (decisio.serve.compile_pin): {"on", "source", "confirmed"}; None where the
        # server does not run it, which is then exactly what it was
        self.compile_pin = dict(compile_pin) if compile_pin and compile_pin.get("on") else None
        self.hide_index_keys = hide_index_keys  # to_engine_question; the served default is on
        self.desnake_labels = desnake_labels  # likewise
        self.describe_options = describe_options  # likewise
        if noul_rendering not in NOUL_RENDERINGS:
            raise ValueError(f"noul_rendering must be one of {NOUL_RENDERINGS}")
        self.noul_rendering = noul_rendering  # how a yes/no question is asked (noul_as_letters); words by default
        self.noul_commit = bool(noul_commit)  # an output transform on yes/no answers (commit_noul); off by default
        # a state over the engine's prompt ceiling: refused (the engine's 422) or cut to its start (decisio.serve.
        # over_limit); a request's "over_limit" field decides for that request. Counted in /health.
        self.over_limit = over.check_mode(over_limit, "over_limit")
        self.truncated = {"requests": 0, "largest_state_tokens": 0}
        # requests whose header listed only the questions that fit the context (decisio.serve.header_limit), those of
        # them that fell back to the plain layout (no line fit), those refused because even that did not fit
        self.header_limited = {"requests": 0, "plain": 0, "refused": 0, "lines_dropped": 0}
        # think when unsure (decisio.serve.think): the server's default (a request's "think" field decides for that
        # request), the factor on the type thresholds and the token budget; counted in /health
        self.think = bool(think)
        self.think_factor = thinking.check_factor(think_factor, "think_factor")
        self.think_budget = thinking.check_budget(think_budget, "think_budget")
        # the question types that may think (None: every type); a type outside the list stays at its single read
        self.think_types = thinking.check_types(think_types, "think_types") if think_types else None
        self.thought = {"requests": 0, "questions": 0, "unavailable": 0, "tokens": 0, "ms": 0.0}
        self.head_v2_skipped = 0  # questions of a task with a residual head whose state mean could not be read
        # opt-in: requests using imajev's extension are offered one more option, whose probability is reported as
        # imajev's unknown_probability
        self.abstain_option = abstain_option
        # per-task abstention thresholds (decisio.serve.abstention; docs/handoffs/tasks.md): tasks registered
        # from labelled examples; `abstention=False` ignores them all
        self.abstention = abstention
        for t in abstention_tasks or []:  # records written before the rename load unchanged
            check_format(t.get("config"), "abstention", f"abstention task {t.get('id')!r}")
        self.tasks: dict[str, dict] = {t["id"]: t for t in (abstention_tasks or [])}
        # where taught tasks survive a restart (decisio.serve.task_backends; docs/tasks.md): both kinds are written
        # through before they are stored in memory; None keeps them in memory only. `task_report`: what the start loaded
        self.task_backend = task_backend
        if task_store is not None:
            task_store.backend = task_backend
        self.task_report = task_report or {}
        # header-layout reads (`note_header_read`): how many, and how many read a state again that an earlier request
        # had read under another header (its cache could not serve it); /health systemone.header_layout
        self._header_lock = threading.Lock()
        self._header_seen: OrderedDict = OrderedDict()
        self.header_reads = 0
        self.header_rereads = 0
        if task_backend is not None and hasattr(task_backend, "applier"):
            task_backend.applier = TaskApplier(self)  # a shared store applies other replicas' tasks through this
        # per-task calibration and the intent head (decisio.serve.tasks; docs/handoffs/tasks.md): registered by
        # POST /v1/tasks, applied to text-route questions whose option list matches; the head needs the hidden-state
        # engine (decisio.serve.hidden_engine); `debug_readout` lets a request ask for its raw readout (verification)
        self.tasks_enabled, self.task_store, self.hidden_engine = tasks_enabled, task_store, hidden_engine
        self.debug_readout = debug_readout
        self.debug_box_tree = debug_box_tree
        # the global temperature on the text route's plain readout (decisio.serve.temperature); 1.0 is off, bit for bit;
        # a registered task's own correction replaces it
        self.temperature = float(temperature)
        # the factor on the temperature of a request with images on a Gemma base (`--images on`); None reads images at
        # the text route's own temperatures (decisio.families, `image_temperature_scale`)
        self.image_temperature_scale = None if image_temperature_scale is None else float(image_temperature_scale)
        # --image-prompt legacy (deprecated): requests served on the old layout, for the notice's log line
        self.legacy_image_requests = 0
        if task_store is not None:  # image tasks (docs/tasks.md, "Image tasks"): fitted and applied on this stack only
            task_store.set_image_facts(self.image_task_facts())
        # per question type ("choice", "noul", "score"), a temperature replacing the global one; unset types keep it
        self.temperatures = {k: float(v) for k, v in (temperatures or {}).items() if v is not None}
        # the choice temperature by the question's number of options, {"lo-hi": temperature}, replacing the choice
        # temperature above for a question whose option count falls in a band (a tuned repository's defaults,
        # decisio.hub); the adapter's own bands (below) come first
        self.choice_bands = {b: float(t) for b, t in (choice_bands or {}).items()}
        self._base_bands = band_table(self.choice_bands) if self.choice_bands else []
        # per question type, the temperature of an answer that thought (the mix of the plain read and the read after the
        # reasoning, decisio.serve.think), replacing the type's single-pass temperature for those answers only; a type
        # without one keeps the single-pass temperature (a tuned repository's `think_temperatures`)
        self.think_temperatures = {k: float(v) for k, v in (think_temperatures or {}).items() if v is not None}
        # per adapter, {question type: temperature} replacing the base's for a request that names the adapter
        # (decisio.serve.adapter_temperatures); a type the adapter has none for keeps the base's. A "choice_bands"
        # entry, {"lo-hi": temperature}, is the adapter's choice temperature by the question's number of options; a
        # "think" entry, {question type: temperature}, is its temperature for the answers that thought
        self.adapter_temperatures = {
            n: {
                k: ({b: float(x) for b, x in v.items()} if k in ("choice_bands", "think") else float(v))
                for k, v in t.items()
            }
            for n, t in (adapter_temperatures or {}).items()
            if t
        }
        self._adapter_bands = {
            n: band_table(b) for n, t in self.adapter_temperatures.items() if (b := t.get("choice_bands"))
        }
        self.release_date, self.description = release_date, description
        self.branch_log = branch_log
        self._log_lock = threading.Lock()
        self._probe = threading.local()  # set while a registration re-reads its sample through the serving path
        # the engine reads a request makes outside its own engine call (a certified task's served rows), collected for
        # its stages and prompt figures; None outside a request (a registration's reads are not a request's)
        self._reads = threading.local()
        # fast tables that learn from traffic (decisio.serve.fast_table_learn): their rows are kept under the tasks
        # directory, or in memory without one, or learned across the replicas of a shared task store
        # (decisio.serve.fast_table_replicas); the clocks are this module's, so a test's virtual clock times them too
        root, shared = None, None
        backend_kind = task_backend.describe().get("backend") if task_backend is not None else None
        if backend_kind == "dir":
            root = Path(task_backend.describe()["path"]) / "learn"
        elif backend_kind == "object-store":
            from decisio.serve import fast_table_replicas as FTR

            shared = FTR.Shared(FTR.Objects(task_backend.store), readonly=task_backend.readonly)
        # the label logs of the tasks that ask for labels (decisio.serve.labels): beside learn/ under --tasks-dir, on
        # the shared store under labels/ (each replica its own files, joined when read), else in memory
        self.labels_root = (Path(task_backend.describe()["path"]) / "labels") if backend_kind == "dir" else None
        self.labels_objects, self.labels_writes = None, True
        self.labels_logs: dict = {}
        self.labels_replica = os.environ.get("DECISIO_REPLICA") or secrets.token_hex(3)
        self.labels_lease = None
        if shared is not None:
            self.labels_objects, self.labels_writes = shared.objects, shared.writes
            self.labels_replica = shared.replica  # one replica id for its learned rows and its label log
            if shared.writes:  # the one replica that merges the label logs (decisio.serve.labels.TaskLabels.compact)
                self.labels_lease = FTR.Lease(shared, path="labels/LEASE.json", what="labels")
        self.learning = FTL.Learning(
            root,
            stack_sha=lambda layout=None: stack_sha256(self.stack_under(layout))[:16],
            layout_of=lambda t: self.task_store.layout_of(t) if self.task_store is not None else None,
            perf=lambda: time.perf_counter(),
            now=lambda: time.time(),
            task=lambda task_id: self.task_store.snapshot(task_id) if self.task_store is not None else None,
            shared=shared,
            commit_band=lambda: (COMMIT_LO, COMMIT_HI) if self.noul_commit else None,
        )
        for t in list(task_store.by_key.values()) if task_store is not None else []:
            self.learning.get(t)  # a learning task loaded at start resumes its versions and its log
        if shared is not None:
            task_backend.followers.append(self.learning.sync)  # the task store's poll follows the learned state too
            self.learning.sync()  # the promoted versions now, as the tasks were loaded

    def models(self) -> dict:
        return {
            "models": [
                {
                    "name": self.name,
                    "description": self.description or "letters readout, served default",
                    "release_date": self.release_date,
                }
            ]
        }

    def usage_tokens(self, state, qs: list[dict], header_lines=None) -> int:
        from decisio.readout.letters import DEFAULT_FORMAT, READ_AGAIN
        from decisio.serve.vllm_engine import counted_tokens

        tok, fmt = self.engine.tok, getattr(self.engine, "fmt", DEFAULT_FORMAT)
        c = counted_tokens(tok, fmt, state, qs, header_lines)
        total = c["total"]
        if fmt.read_twice_under and self.engine.read_plan(state, qs)["twice"]:
            # what is read: every question's row reads its whole user turn again (the header, the state, its own
            # text, and the line that joins them), none of it a cached prefix
            again = len(tok.encode(READ_AGAIN, add_special_tokens=False))
            total += sum(c["header"] + c["state"] + a + again for a in c["asked"])
        return total

    def think_pass(
        self,
        state,
        names,
        wire,
        mapped,
        swapped,
        qs,
        at,
        probs,
        plans,
        rts,
        orders,
        abstain,
        use_image,
        adapter,
        engine,
    ):
        """({question index: log-probabilities of the second read in the question's own option order}, the report, ms):
        every question that is unsure at its served confidence (decisio.serve.think) is read again after the served
        model has written its reasoning, in one call of the engine. A question a registered task answers, an abstention
        or an image request, a request of two orders and a question of more than 16 options stay at one read."""
        if not (use_image or orders != 1 or abstain) and not getattr(engine, "can_think", lambda: False)():
            raise thinking.ThinkUnavailable(
                "this server's engine cannot write reasoning (think needs the vLLM engine); send the request without "
                '"think": true'
            )
        why, cand = {}, []
        for i, name in enumerate(names):
            if use_image or orders != 1 or abstain or plans[i]:
                why[name] = thinking.NOT_COMBINED
            elif rts[i] is not None or i not in at:
                why[name] = thinking.REGISTERED_TASK
            elif self.think_types is not None and wire[i].type not in self.think_types:
                why[name] = thinking.NOT_THINKING_TYPE
            elif len(mapped[i][1]) > thinking.MAX_OPTIONS:
                why[name] = thinking.TOO_MANY_OPTIONS
            else:
                p = np.asarray(probs[at[i]], dtype=np.float64)
                p = p[::-1].copy() if swapped[i] else p
                t_q = self.temperature_of(wire[i].type, adapter, len(p))
                served = apply_temperature(p, t_q) if t_q != 1.0 else p
                if thinking.is_unsure(served, wire[i].type, self.think_factor):
                    cand.append(i)
                else:
                    why[name] = thinking.SURE
        second, per_question, tokens, ms, unavailable = {}, {}, 0, 0.0, 0
        if cand:
            t = time.perf_counter()
            asked = [qs[i] for i in sorted(at, key=at.get)]  # the questions as the first read had them
            lps, counts, parts = engine.think(state, asked, adapter, self.think_budget, [at[i] for i in cand])
            wall = (time.perf_counter() - t) * 1000
            ms = float(parts.get("generate_ms", 0.0) + parts.get("read_ms", 0.0)) or wall  # the engine's own timing
            tokens = sum(counts)
            bad = parts.get("unavailable") or {}
            for k, (i, lp, n) in enumerate(zip(cand, lps, counts)):
                if lp is None or k in bad:  # no usable reasoning: this question keeps its single-pass answer
                    cause = bad.get(k, "no second read")
                    per_question[names[i]] = {"thought": False, "thinking": "unavailable", "why": cause}
                    unavailable += 1
                    logger.warning("think unavailable for %r: %s; its single-pass answer is served", names[i], cause)
                    continue
                second[i] = np.asarray(lp)[::-1].copy() if swapped[i] else np.asarray(lp)
                per_question[names[i]] = {"thought": True, "tokens": n}
        for name, reason in why.items():
            per_question[name] = {"thought": False, "why": reason}
        self.thought["requests"] += 1
        self.thought["questions"] += len(cand) - unavailable
        self.thought["unavailable"] += unavailable
        self.thought["tokens"] += tokens
        self.thought["ms"] += ms
        report = {
            "questions": len(cand) - unavailable,
            **({"unavailable": unavailable} if unavailable else {}),
            "of": len(names),
            "tokens": tokens,
            "ms": round(ms, 1),
            "factor": self.think_factor,
            "budget": self.think_budget,
            **({"types": self.think_types} if self.think_types is not None else {}),
            "per_question": {n: per_question[n] for n in names},
        }
        return second, report, ms

    def header_plan(self, state, qs: list[dict], engine, context: str | None = None) -> dict | None:
        """The engine's header plan for the request (decisio.serve.header_limit): None where the header layout is not in
        use or nothing was over; a request that cannot be answered even from the plain layout, or with the limit off
        and its header over the context, is refused here with where its tokens are (a 422). `state`: the state as read,
        with the task's `context` before it, which the refusal counts apart."""
        plan = getattr(engine, "header_plan", None)
        hp = plan(state, qs) if plan is not None else None
        if hp is None:
            return None
        if not hp["fits"]:
            self.header_limited["refused"] += 1
            off = bool(hp.get("off"))
            pieces = self.context_pieces(engine, hp["pieces"], context)
            raise over.OverLimit(header_limit.refusal(hp["limit"], pieces, off))
        if hp["limited"]:
            self.header_limited["requests"] += 1
            self.header_limited["plain"] += 1 if hp["listed"] == 0 else 0
            self.header_limited["lines_dropped"] += hp["of"] - hp["listed"]
        return hp

    @staticmethod
    def context_pieces(engine, pieces: dict, context: str | None) -> dict:
        """A refusal's pieces (decisio.serve.header_limit.refusal) with a task's context counted apart from the state it
        was read with."""
        if not context:
            return pieces
        n = len(engine.tok.encode(context, add_special_tokens=False))
        return {**pieces, "context": n, "state": max(0, pieces["state"] - n)}

    def refuse_over_context(self, state, qs: list[dict], engine, context: str) -> None:
        """A request read with a task's context under the plain layout whose longest row is over the engine's prompt
        ceiling: refused here (a 422) with where its tokens are, the context apart from the state, as the header limit
        refuses a header row; the engine's own refusal would count them together. `state`: the state as read."""
        from decisio.readout.letters import DEFAULT_FORMAT
        from decisio.serve.vllm_engine import question_text, user_turn

        limit = getattr(engine, "prompt_limit", lambda: None)()
        if limit is None:
            return
        tok, fmt = engine.tok, getattr(engine, "fmt", DEFAULT_FORMAT)
        body = fmt_state(state)
        texts = [question_text(tok, q, fmt)[0] for q in qs]
        reserve = int(getattr(engine, "pad_unit", 0) or 0)
        # a token is at least one byte: a request whose bytes fit without being tokenized fits
        if len(body.encode("utf-8")) + max(len(t.encode("utf-8")) for t in texts) + 2048 + reserve <= limit:
            return
        enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
        row = max(len(enc(user_turn(tok, f"{body}\n\n{t}", fmt))) for t in texts)
        if row + reserve <= limit:
            return
        pieces = {
            "state": len(enc(body)),
            "question": max(len(enc(t)) for t in texts),
            "template": len(enc(user_turn(tok, "", fmt))),
            "row": row,
        }
        raise over.OverLimit(header_limit.refusal(limit, self.context_pieces(engine, pieces, context), False))

    @staticmethod
    def bounded_tokens(enc, text: str, ceiling: int) -> tuple[int, bool]:
        """(tokens, exact) of `text` for a check against `ceiling`: a text of more than 8 times the ceiling in
        characters is first tokenized on its first `8 * ceiling` characters only, and when those alone are over the
        ceiling that count is returned (exact False: "at least"), so that a huge text is never tokenized whole to be
        refused; any other text is counted exactly, once."""
        head = 8 * max(1, ceiling)
        if len(text) > head:
            n = len(enc(text[:head]))
            if n > ceiling:
                return n, False
        return len(enc(text)), True

    def check_window(self, context: str | None, pairs, *, what: str = "example") -> int | None:
        """Refuse, before any model work, what no row of the engine's prompt ceiling could hold: the task's `context`
        (None: the examples alone) with each of `pairs` ((state, wire question): the examples a registration or a
        certification will read, each with its own question) and the template. Returns the context's tokens (None
        without a context or a ceiling). ValueError (a 422) gives the tokens of the context, of the example's state
        and the ceiling, and never a text.

        Cheap by construction: the context is tokenized once (a huge one on its first part only); an example whose
        bytes fit the room left needs no tokenizing (a token is at least a byte), one is rendered at a time, and the
        check stops at the first example over."""
        from decisio.readout.letters import DEFAULT_FORMAT, layout_header
        from decisio.serve.vllm_engine import question_text, user_turn

        engine = self.engine
        tok = getattr(engine, "tok", None)
        limit = getattr(engine, "prompt_limit", lambda: None)()
        if tok is None or limit is None:
            return None
        enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
        fmt = getattr(engine, "fmt", DEFAULT_FORMAT)
        reserve = over.MARGIN + int(getattr(engine, "pad_unit", 0) or 0)
        advice = "Shorten the context (or start the server with a longer --max-model-len)"
        n_ctx, said = None, ""
        if context:
            n_ctx, exact = self.bounded_tokens(enc, context, limit)
            said = f"{n_ctx:,}" if exact else f"more than {n_ctx:,}"
            if not exact:
                raise ValueError(
                    f"context: {said} tokens, over the {limit:,} the server answers (counted on its first "
                    f"{8 * limit:,} characters, of {len(context):,}). {advice}"
                )
            if n_ctx + reserve > limit:  # over alone: no row is built
                raise ValueError(
                    f"context: {said} tokens, over the {limit:,} the server answers before the question, the template "
                    f"and any state. {advice}"
                )
        seen: dict[str, int] = {}  # the row's tokens without its state, per question text

        def overhead(q) -> int:
            eq = self.engine_question(q)[0]
            ask = question_text(tok, eq, fmt)[0]
            if ask not in seen:
                head = layout_header([eq["instructions"]]) if fmt.layout == "header" else ""
                seen[ask] = len(enc(user_turn(tok, f"{head}{CONTEXT_SEP if context else ''}\n\n{ask}", fmt)))
            return seen[ask] + (n_ctx or 0)

        for i, (state, q) in enumerate(pairs):
            if q is None:
                continue
            row = overhead(q)  # the row without its state: context, question, template
            room = limit - reserve - row
            if context and room < 0:
                raise ValueError(
                    f"context: {said} tokens; with {what} {i}'s question and the template a row takes {row:,} "
                    f"tokens before any state, over the {limit:,} the server answers. {advice}"
                )
            body = fmt_state(state)
            if len(body.encode("utf-8")) <= room:  # a token is at least a byte: it fits untokenized
                continue
            n_state, exact = self.bounded_tokens(enc, body, max(room, 1))
            if n_state > room:
                more = "" if exact else "more than "
                if context:
                    raise ValueError(
                        f"context: {said} tokens; {what} {i}'s state is {more}{n_state:,} tokens, and with the "
                        f"context, its question and the template its row takes {'at least ' if not exact else ''}"
                        f"{row + n_state:,}, over the {limit:,} the server answers. {advice}, or shorten that {what}"
                    )
                raise ValueError(
                    f"{what} {i}: its state is {more}{n_state:,} tokens, and with its question and the template its "
                    f"row takes {'at least ' if not exact else ''}{row + n_state:,}, over the {limit:,} the server "
                    f"answers; shorten that {what} (or start the server with a longer --max-model-len)"
                )
        return n_ctx

    def context_record(self, text: str | None, q, pairs=()) -> dict | None:
        """The stored context of a task registered with `text` (None: no context) and asked as question `q` (None:
        not known, as on import): its text, digest and lengths. Refused (ValueError, a 422) before any model work by
        `check_window`: the context alone, or beside the question and one of `pairs` (the examples), over the engine's
        prompt ceiling."""
        from decisio.serve.tasks import context_record

        if text is None:
            return None
        tok = getattr(self.engine, "tok", None)
        n = self.check_window(text, [("", q)] if q is not None and not pairs else pairs)
        if n is None and tok is not None:
            n = len(tok.encode(text, add_special_tokens=False))
        return context_record(text, n)

    def request_context(self, names: list, rts: list) -> str | None:
        """The context a request's state is read with: the one context of its questions' tasks, or None. The questions
        of a request share one read of its state, so they share one context; a request whose questions' tasks have
        different contexts, or a question of a task with a context beside one without, is refused
        (TaskSelectionError): send them as separate requests."""
        shas = {context_sha(t) if t is not None else None for t in rts}
        if len(shas) <= 1:
            return next((context_text(t) for t in rts if t is not None and context_sha(t)), None)

        def says(t):
            if t is None:
                return "no task"
            sha = context_sha(t)
            return f"task {t['id']!r}, " + (f"context sha256 {sha[:12]}" if sha else "no context")

        each = "; ".join(f"{n!r}: {says(t)}" for n, t in zip(names, rts))
        raise TaskSelectionError(
            f"the questions of one request are read with one context, and these differ ({each}); send them as separate "
            "requests"
        )

    def context_twice(self, t, state, context: str) -> str | None:
        """The warning of a request whose state already starts with its task's context (`CONTEXT_TWICE`), else None:
        the context is read twice, because the server cannot tell. Logged once per task in this process."""
        if not fmt_state(state).lstrip().startswith(context.lstrip()):
            return None
        warned = self.__dict__.setdefault("_context_warned", set())
        if t["id"] not in warned:
            warned.add(t["id"])
            logger.warning("task %s: a request's state starts with the task's context (%s)", t["id"], CONTEXT_TWICE)
        return CONTEXT_TWICE

    def truncated_request(
        self, req: SystemOneRequest, qs: list[dict], engine, context: str | None = None
    ) -> tuple[SystemOneRequest, dict | None]:
        """(the request, the report): the request with its state cut to its start where a row would be over the
        engine's prompt ceiling, and what was cut; the request itself and None where the whole state fits.
        decisio.serve.over_limit says how the cut is made: once, to what the longest question leaves. A task's
        `context` is never cut: it counts with the question, and the state takes what both leave."""
        from decisio.readout.letters import DEFAULT_FORMAT, header_instructions, layout_header
        from decisio.serve.vllm_engine import question_text, user_turn

        limit = getattr(engine, "prompt_limit", lambda: None)()
        if limit is None:
            raise over.OverLimit(
                "this engine has no prompt ceiling to cut to; start the server with --over-limit-tokens N, or send "
                'the request without "over_limit": "truncate"'
            )
        tok, fmt = engine.tok, getattr(engine, "fmt", DEFAULT_FORMAT)
        enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
        # a row is the user turn of the header (under the header layout: every question of the request, listed before
        # the state), the state, a blank line and the question; the budget the state may take is what is left of the
        # ceiling beside the longest such row, so the header counts as much as the question
        # (with the header limit on, an undeclared header gives way before the state does: the state is cut for the
        # plain row. A declared header is read whole, so the state must leave room for it.)
        limited = hasattr(engine, "header_plan") and getattr(engine, "header_limit_setting", ("auto", None))[0] != "off"
        declared = any(q.get(hq.FIELD) is not None for q in qs)
        keep_header = fmt.layout == "header" and (declared or not limited)
        head = layout_header(header_instructions(qs)) if keep_header else ""
        head += f"{context}{CONTEXT_SEP}" if context else ""
        overhead = max(len(enc(user_turn(tok, f"{head}\n\n{question_text(tok, q, fmt)[0]}", fmt))) for q in qs)
        try:
            text, report = over.fit_state(
                tok, fmt_state(req.state), overhead, limit, reserve=int(getattr(engine, "pad_unit", 0) or 0)
            )
        except over.OverLimit as e:
            if not context:
                raise
            n = len(enc(context))
            raise over.OverLimit(f"{e} (the task's context takes {n:,} of them; it is never cut)") from e
        if report is None:
            return req, None
        self.truncated["requests"] += 1
        self.truncated["largest_state_tokens"] = max(self.truncated["largest_state_tokens"], report["of_tokens"])
        return req.model_copy(update={"state": text}), report

    def answer(
        self,
        req: SystemOneRequest,
        adapter=None,
        images=None,
        imajev_ext=False,
        route=None,
        debug=None,
        over_limit=None,
        think=None,
        layout=None,
        image_tag=None,
    ) -> dict:
        """The response to a request (`_answer`), served under `layout`: the layout of the user turn this request asked
        for ("plain" or "header"; None: the one in effect, else the server's). A request of the other layout than the
        server's is built, looked up among the tasks and certified exactly as a server of that layout would; the image
        route builds its own prompt and refuses the field (LayoutRefused). A question whose task was fitted state-first
        (`layout.STATE_FIRST`) is answered state-first whatever the request's layout (`layout_groups`)."""
        layout = lay.request_value(layout)
        if layout == "header" and any(q.type == "box" for q in req.questions.values()):
            self.refuse_box_base()
            raise BoxRequestError(
                'a Box question is read under the plain layout: send the request with "layout": "plain" '
                'or without "layout"'
            )
        if layout is not None and (images or route == "image") and not self.reads_images_itself():
            raise lay.LayoutRefused(
                "the image route builds its own prompt (the images, then the state and the question) and has no "
                'layout: send the request without "layout"'
            )
        declared = hq.parse((req.model_extra or {}).get(hq.FIELD))
        if declared is not None and (images or route == "image"):
            raise lay.LayoutRefused(
                "a request with images names each question's image in its own part of the prompt and lists no "
                f'declared header: send the request without "{hq.FIELD}"'
            )
        extras = req.model_extra or {}
        decision = calcs.decide(
            self.calculator,
            calcs.request_value(extras.get("calculator")),
            extras.get("calculator_input"),
            images=bool(images) or route == "image",
            packed=getattr(self.engine, "mode", None) == "packed",
        )
        with lay.using(layout if layout is not None else self.request_layout), calcs.deciding(decision):
            state_means = getattr(self._reads, "state_means", None)
            self._reads.state_means = {}
            try:
                groups = self.layout_groups(req, images, route, adapter, imajev_ext)
                args = (adapter, images, imajev_ext, route, debug, over_limit, think, image_tag)
                out = self._answer(req, *args) if groups is None else self._answer_groups(req, groups, *args)
            finally:
                self._reads.state_means = state_means
        self.calc_counts.note(decision)
        timing = out.get("_timing")
        if timing is not None:
            if decision.warning:
                timing["warning"] = "; ".join(w for w in (timing.get("warning"), decision.warning) if w)
            if value := decision.header_value():
                timing["calculator"] = value
                if getattr(self, "observe_requests", False):
                    feature = "calculator" if value.startswith("shown") else "calculator_declined"
                    timing.setdefault("features", {})[feature] = len(req.questions)
            if decision.ms is not None and isinstance(timing.get("stages"), dict):  # the cascade reader's time
                timing["stages"]["calculator"] = decision.ms
        return out

    def header_shared(self, names, gen_names, qs, listed_with, words, abstain):
        """The engine questions whose lines the header part of a split request lists (`_answer_groups`), in the
        request's order, or None when this is not such a part: this part's questions read in its shared engine call
        (`gen_names`; None: all of them, for the header plan) and the request's state-first questions, rendered as a
        header request read whole rendered them. `listed_with`: {"order": every question name of the request in
        order, "moved": {name: wire question} of its state-first questions}."""
        if not listed_with or self.request_layout != "header":
            return None
        own = {n: q for n, q in zip(names, qs) if gen_names is None or n in gen_names}
        moved = {}
        for n, q in listed_with["moved"].items():
            eq, keys, _ = self.engine_question(q, words=words)
            moved[n] = with_abstain(eq, keys, self.abstain_option)[0] if abstain else eq
        return [own.get(n) or moved[n] for n in listed_with["order"] if n in own or n in moved]

    def layout_groups(self, req, images, route, adapter, imajev_ext):
        """[(layout, question names, the "task" it gets)] for a request whose questions are not all read under one
        layout, else None (the request is read whole under the layout in effect). A question that finds a task fitted
        state first (`layout.STATE_FIRST`: a readout task, an image task, or an abstention task, text or image, fitted
        with `"layout": "plain"` or on a plain server) is answered under that
        layout, as the task was fitted and certified, whatever the request's layout; the request's other questions
        keep its layout (docs/tasks.md, "Which layout a task reads"). A request that names a task (`"task"`) not fitted
        state first, carries an adapter, a Box question, or `"calculator": false`, is read whole as before."""
        from decisio.serve.tasks import IMAGE_ROUTE

        if self.request_layout == lay.STATE_FIRST or adapter or not self.tasks_enabled:
            return None
        if any(q.type == "box" for q in req.questions.values()):
            return None
        if int((req.model_extra or {}).get("orders") or self.orders) == 2:
            return None  # two-order averaging lists a second order of each question: read whole, as before
        own = self.reads_images_itself()
        if (images or route == "image") and not own:
            return None  # the --image-model engine applies no registered task
        decision = calcs.current()
        if decision is not None and self.calculator is not None and decision.reason == "off-by-request":
            return None
        store = self.task_store
        readout = store is not None and bool(store.by_key)
        abstention = bool(self.abstention and self.tasks)
        if not (readout or abstention):
            return None
        with_images = own and bool(images)
        task_route = IMAGE_ROUTE if with_images else "text"
        task_id = (req.model_extra or {}).get("task")
        with lay.using(lay.STATE_FIRST):
            selected = None
            if task_id is not None:
                t = store.by_id(task_id) if store is not None else None
                if t is None or store.layout_of(t) != lay.STATE_FIRST:
                    return None  # served, or refused, under the request's layout
                selected = self.selected_task(task_id, task_route)
            first, found_tasks = [], []
            for name, q in req.questions.items():
                found = None
                try:
                    if readout:
                        found = self.image_readout_task(q, selected) if with_images else self.readout_task(q, selected)
                    if found is None and abstention:
                        found = self.task_for(q, imajev_ext, task_route)
                except TaskSelectionError:  # several state-first tasks ask it (each with a context, say): the
                    continue  # request's layout decides, and refuses it there if it must (`refuse_context_elsewhere`)
                if found is not None:
                    first.append(name)
                    found_tasks.append(found)
        if not first or (selected is not None and not any(t is selected for t in found_tasks)):
            return None  # a named task that asks none of the questions is refused under the request's layout
        rest = [n for n in req.questions if n not in first]
        groups = [(lay.STATE_FIRST, first, task_id)]
        return groups if not rest else [(self.request_layout, rest, None), *groups]

    def _answer_groups(self, req, groups, adapter, images, imajev_ext, route, debug, over_limit, think, image_tag):
        """`_answer` of a request read under several layouts (`layout_groups`): each group of its questions answered as
        its own request under its layout, then one response (`merge_group_outputs`). The state is read once per
        layout: what a request that mixes the two costs over one read whole."""
        t0 = time.perf_counter()
        outs = []
        order = list(req.questions)
        first = next(names for layout, names, _ in groups if layout == lay.STATE_FIRST)
        moved = {"order": order, "moved": {n: req.questions[n] for n in first}}
        for layout, names, task_id in groups:
            extra = {k: v for k, v in (req.model_extra or {}).items() if k != "task"}
            if layout == lay.STATE_FIRST:
                extra.pop(hq.FIELD, None)  # a declared header lists the questions of a header read only
            if task_id is not None:
                extra["task"] = task_id
            sub = req.model_copy(update={"questions": {n: req.questions[n] for n in names}})
            sub.__pydantic_extra__ = extra
            with lay.using(layout):
                outs.append(
                    (
                        layout,
                        len(names),
                        self._answer(
                            sub,
                            adapter,
                            images,
                            imajev_ext,
                            route,
                            debug,
                            over_limit,
                            think,
                            image_tag,
                            listed_with=moved if layout != lay.STATE_FIRST else None,
                            request_questions=len(order),
                        ),
                    )
                )
        if len(outs) == 1:
            out = outs[0][2]
        else:
            # in the order of each part's first question, so what names one read (a request id) is the first's
            parts = sorted(outs, key=lambda x: min(order.index(n) for n in x[2]["answers"]))
            out = merge_group_outputs([(o, n) for _, n, o in parts], order)
            out["_timing"]["server_ms"] = (time.perf_counter() - t0) * 1000
            out["_timing"]["layout"] = self.request_layout
        out["_timing"]["layouts"] = {layout: n for layout, n, _ in outs}
        return out

    def read_state(self, context, state, examples: bool = False):
        """The state as every read sees it (decisio.readout.letters.context_state): the task's context, a blank line,
        the rendered state, and the calculator block after it where one is shown (docs/calculator.md). Within a
        request, the block decided for the request's state. Outside one, no block, unless the caller reads a task's
        examples (`examples`: registration, certification, a table's refit), which are read as this server reads
        requests: with the block where the server shows it."""
        from decisio.calculator import Annotation, annotate, attach

        decision = calcs.current()
        if decision is not None:
            ann = decision.annotation if (decision.state is state or decision.state == state) else None
        elif examples and self.calculator is not None:
            ann = annotate(state, context, self.calculator, **self.calc_reader.kwargs())
        else:
            ann = None
        if isinstance(ann, Annotation):
            return context_state(context, attach(fmt_state(state), ann))
        return context_state(context, state)

    def decide_block(self, decision, req, qs, engine, context, truncate: bool):
        """The request's block (`decision.annotation`), once its context is known: the request's own amounts, else what
        the calculator reads from the state with the context. Never a block that would not fit: a state the block would
        push over the engine's prompt ceiling is read without it (`reason`: over-limit), so the block never causes a
        refusal or a cut the request would not otherwise get."""
        from decisio.calculator import Abstain, Annotation, annotate, attach

        if decision is None or not decision.on:
            return
        if decision.given is not None:
            ann = decision.given
        elif self.calc_reader.cascade:  # timed (x-decisio-stages `calculator`), with the path it took (/health)
            t0 = time.perf_counter()
            ann = annotate(req.state, context, decision.version, **self.calc_reader.kwargs())
            decision.ms = (decision.ms or 0.0) + (time.perf_counter() - t0) * 1000
            decision.path = ann.path or None
        else:
            ann = annotate(req.state, context, decision.version)
        if isinstance(ann, Annotation):
            limit = getattr(engine, "prompt_limit", lambda: None)()
            if limit is not None and hasattr(engine, "tok"):
                probe = req.model_copy(update={"state": attach(fmt_state(req.state), ann)})
                try:
                    _, cut = self.truncated_request(probe, qs, engine, context)
                except over.OverLimit:
                    cut = True
                if cut is not None:
                    ann = Abstain("over-limit")
        decision.annotation, decision.state = ann, req.state
        if isinstance(ann, Abstain):
            decision.reason = ann.reason

    # ---- Box -------------------------------------------------------------------------------------------------------

    PRESENCE_PREFIX = "__box_presence__"

    def refuse_box_base(self) -> None:
        """BoxBaseRefused (422) when this server's base does not answer Box questions (`Family.box` false); checked
        before every other Box rule, so the caller hears first that no change to the request will help."""
        from decisio.families import BOX_BASES

        fam = getattr(self.engine, "family", None)
        if fam is not None and not getattr(fam, "box", True):
            raise BoxBaseRefused(
                f"Box questions are not answered on {fam.key}: its boxes are not reliably on the grid decisio reads; "
                f"serve {BOX_BASES} with --images on"
            )

    def check_box_request(self, req, images, imajev_ext) -> None:
        """The rules of a request with a Box question; each is a 400 `api_usage_error` that says what to change, except
        a base whose Box answers are refused (`Family.box` false), a 422 that names the bases that answer one."""
        from decisio.families import BOX_BASES

        self.refuse_box_base()
        if self.image_engine is not None:
            raise BoxRequestError(
                f"Box questions are not answered on the --image-model route; serve {BOX_BASES} with --images on"
            )
        if not getattr(self.engine, "images_enabled", False):
            raise BoxRequestError(
                f"this server does not answer Box questions: start a server on {BOX_BASES} with --images on"
            )
        if not hasattr(self.engine, "box"):
            raise BoxRequestError(
                "this server's engine does not answer Box questions (the image engines of a Gemma 4 base on vLLM and "
                "of the Qwen bases do)"
            )
        extra = req.model_extra or {}
        if int(extra.get("orders") or self.orders) != 1:
            raise BoxRequestError("a Box question is read in one order: send the request without orders 2")
        if self.abstain_option and imajev_ext:
            raise BoxRequestError("a Box question is not served with abstention")
        if extra.get("task") is not None:
            raise BoxRequestError('a Box question applies no registered task: send the request without "task"')
        if not images:
            raise BoxRequestError(
                "a Box question needs an image: put one in the state or in the question's instructions"
            )
        reason = self.engine.box_blocked()
        if reason:
            raise BoxRequestError(reason)

    def _answer_with_box(self, req, adapter, images, imajev_ext, route, debug, over_limit, think, image_tag, t0):
        """A request with Box questions: the other questions are answered as ever, together with one presence read per
        Box (a yes/no question on the same prefix, "Is this in the picture: ..."); then every Box is one greedy
        generation, in one batch. The answers come back in the request's order."""
        self.check_box_request(req, images, imajev_ext)
        names = list(req.questions)
        box_names = [n for n in names if req.questions[n].type == "box"]
        rest = {n: q for n, q in req.questions.items() if q.type != "box"}
        pres = {}
        for n in box_names:
            key = f"{self.PRESENCE_PREFIX}{n}"
            while key in rest or key in req.questions:
                key += "_"
            pres[n] = key
            rest[key] = NoulQuestion(
                type="noul", instructions=boxmod.presence_instructions(req.questions[n].instructions)
            )
        # every Box and its presence read is read under the plain layout, whatever the server's default (the header
        # layout would list the request's questions in the prefix they share); the other questions keep the
        # request's layout, so a mixed request on a header layout reads the state twice
        decisions = {n: q for n, q in rest.items() if n not in pres.values()}
        presence = {k: rest[k] for k in pres.values()}
        shared = not decisions or self.request_layout == "plain"

        def read(questions):
            return self._answer(
                req.model_copy(update={"questions": questions}),
                adapter,
                images,
                imajev_ext,
                route,
                debug,
                over_limit,
                think,
                image_tag,
            )

        if shared:
            with lay.using("plain"):
                out = read(rest)
        else:
            out = read(decisions)
            with lay.using("plain"):
                pout = read(presence)
            out["answers"].update(pout["answers"])
            for k in ("input_tokens", "output_tokens"):
                out["usage"][k] += pout["usage"][k]
            stages = out["_timing"]["stages"]
            for k, v in pout["_timing"]["stages"].items():
                stages[k] = stages.get(k, 0.0) + v
        p_yes = {n: float(out["answers"].pop(k)["noul"]) for n, k in pres.items()}
        exact_tree = debug == "box_tree"
        results, info = self.engine.box(
            req.state,
            [{"kind": "box", "instructions": req.questions[n].instructions} for n in box_names],
            adapter,
            images=images,
            tag=image_tag,
            presence=[{"kind": "noul", "instructions": rest[pres[n]].instructions} for n in box_names],
            exact_tree=exact_tree,
        )
        boxes, details, trees = {}, {}, {}
        for i, (n, toks, res) in enumerate(zip(box_names, info["generated_tokens"], results)):
            if isinstance(res, boxmod.BoxParseError):
                raise BoxReadError(f'Box question "{n}": the model wrote no readable box ({res.reason})') from res
            if isinstance(res, boxmod.BoxAbsent):
                # TypeSafe's Box answer always carries a box: the model says the target is not there, so the whole
                # image at confidence 0 (the presence read is still read, and still in the debug readout)
                whole = {"top": 0.0, "bottom": 1.0, "left": 0.0, "right": 1.0}
                boxes[n] = BoxAnswer(box=BoxEdges(**whole), confidence=0.0).model_dump()
                details[n] = {
                    "tokens": toks,
                    "flags": [],
                    "absent": True,
                    "branches_decoded": 0,
                    **({"presence": p_yes[n]} if debug else {}),
                }
                if exact_tree:
                    trees[n] = {"absent": True}  # no digit tree to read: the model wrote null
                continue
            rd = res
            conf, calibrated = boxmod.box_confidence(p_yes[n], rd.raw_confidence, self.box_confidence)
            boxes[n] = BoxAnswer(box=BoxEdges(**boxmod.wire_box(rd.box)), confidence=conf).model_dump()
            br = info["branches"][i]
            details[n] = {
                "tokens": toks,
                "flags": list(rd.flags),
                "calibrated": calibrated,
                "branches_decoded": br["decoded"],
                **({"branches_capped": True} if br["capped"] else {}),
                **({"presence": p_yes[n], "raw_confidence": rd.raw_confidence, "edges": rd.summary()} if debug else {}),
            }
            if exact_tree and info.get("tree") and info["tree"][i] is not None:
                trees[n] = dict(zip(boxmod.EDGE_NAMES, info["tree"][i], strict=True))
        out["answers"] = {n: boxes[n] if n in boxes else out["answers"][n] for n in names}
        out["usage"]["output_tokens"] += (
            sum(info["generated_tokens"]) - len(box_names) + info["branch_tokens"]
        )  # the presence reads were counted; the branch decodes are extra generation, as the main reply is
        out["usage"]["input_tokens"] += sum(info["box_input_tokens"])
        timing = out["_timing"]
        timing["box"] = {"generate_ms": info["generate_ms"], "layout": "plain", "questions": details}
        timing["stages"]["box"] = info["generate_ms"]
        timing["server_ms"] = (time.perf_counter() - t0) * 1000
        if debug and self.debug_readout:
            out.setdefault(DEBUG_KEY, {}).update({n: {"box": d} for n, d in details.items()})
        if trees:
            for n, tree in trees.items():
                out.setdefault(DEBUG_KEY, {}).setdefault(n, {})["box_tree"] = tree
        return out

    def reads_images_itself(self) -> bool:
        """Whether the server's own engine reads images (`--images on` on a Gemma base,
        decisio.serve.gemma_images), so that a request with images is read by the engine that reads text, under the
        text route's prompt, tasks aside."""
        return self.image_engine is None and getattr(self.engine, "images_enabled", False)

    def image_task_facts(self) -> dict | None:
        """What an image task is fitted under besides the text fingerprint, on a server whose own engine reads images
        (`--images on`): the image budget, the image temperature scale and the vision weights (a Mac's add-on); None
        elsewhere, where no image task is registered or applied (the `--image-model` route is a second engine)."""
        if not self.reads_images_itself():
            return None
        from decisio.serve.stack import _name

        try:
            vision = (self.engine.facts() or {}).get("vision") if hasattr(self.engine, "facts") else None
        except Exception:  # a stand-in without facts: the rest still identifies the stack
            vision = None
        if isinstance(vision, dict):
            vision = {k: _name(v) for k, v in sorted(vision.items())}
        return {
            "budget": getattr(self.engine, "image_budget", None),
            "temperature_scale": self.image_temperature_scale,
            "vision": vision,
        }

    def images_placed(self) -> bool:
        """Whether the engine that reads a request's images writes each at its place in the text (a mark,
        decisio.serve.image_marks): the Gemma engine with `--images on`, and the `--image-model` engine unless it is
        started with `--image-prompt legacy`."""
        return bool(getattr(self.image_engine or self.engine, "images_placed", False)) and (
            self.image_engine is not None or self.reads_images_itself()
        )

    def legacy_images(self) -> bool:
        """Whether the `--image-model` engine writes images in the deprecated layout (`--image-prompt legacy`)."""
        return self.image_engine is not None and getattr(self.image_engine, "image_prompt", "placed") == "legacy"

    LEGACY_NOTICE_EVERY = 1000  # the deprecation log line: the first legacy request and every this many after it
    LEGACY_WARNING = (
        "--image-prompt legacy is deprecated: images at the start of the turn, visible to every question, "
        "are removed in a later release; drop the flag to read each image at its place (docs/upgrading.md)"
    )

    def note_legacy_request(self) -> None:
        """Counts a request answered on the legacy image layout and logs the deprecation on the first and then once per
        `LEGACY_NOTICE_EVERY` requests, never once per request."""
        self.legacy_image_requests += 1
        n = self.legacy_image_requests
        if n == 1 or n % self.LEGACY_NOTICE_EVERY == 0:
            logger.warning("%s (%d request%s so far)", self.LEGACY_WARNING, n, "" if n == 1 else "s")

    def qwen_image_temperature(self) -> float:
        """The temperature of a question read by the `--image-model` route: that route reads images at 1.0, not at the
        text temperatures, so `image_temperature_scale` is the temperature itself, and only on the placed layout (the
        scale was fitted there; `--image-prompt legacy` keeps 1.0)."""
        if self.image_temperature_scale is None or not getattr(self.image_engine, "images_placed", False):
            return 1.0
        return self.image_temperature_scale

    def image_temperature_of(self, qtype: str, adapter: str | None = None, options: int | None = None) -> float:
        """The temperature a question of a request with images is served at: the named adapter's own (an adapter's
        temperatures are fitted on its own reads), else the text route's (`temperature_of`) times
        `image_temperature_scale` where the base has one."""
        t = self.temperature_of(qtype, adapter, options)
        if adapter is None and self.image_temperature_scale is not None:
            return t * self.image_temperature_scale
        return t

    def _answer(
        self,
        req: SystemOneRequest,
        adapter=None,
        images=None,
        imajev_ext=False,
        route=None,
        debug=None,
        over_limit=None,
        think=None,
        image_tag=None,
        listed_with=None,
        request_questions=None,
    ) -> dict:
        """`images`: decoded PIL images (the request is then served by the image engine); `imajev_ext`: the request used
        imajev's `images` extension, so every answer also carries `unknown_probability` and `abstained` (0.0 and false:
        the letters readout has no unknown outcome); `route="image"` sends a text request to the image engine (the
        paired check). `adapter`: the name of a loaded LoRA adapter (a request's `"adapter"` field), served on the
        text route; the registered tasks were fitted on the base's readout, so a question one matches is refused.
        `over_limit`: this request's choice for a state over the engine's prompt ceiling ("refuse" or "truncate"; the
        server's own when absent). A truncated state is cut to its start, reported as `state_truncated`, and none of
        the request's answers is certified. `think`: this request's choice for think when unsure (True or False; the
        server's own when None): an unsure question is read again after the served model has written its reasoning,
        and the response's `thinking` says which questions did and what it cost."""
        t0 = time.perf_counter()  # the whole answer: mapping, plans and every read (the route adds its own parsing)
        images = list(images or [])
        if any(q.type == "box" for q in req.questions.values()):
            return self._answer_with_box(
                req, adapter, images, imajev_ext, route, debug, over_limit, think, image_tag, t0
            )
        # the server's own engine reads images (Gemma, `--images on`): the request is read as text is, with the images
        # at their places; the other route is a second engine (`--image-model`)
        own = self.reads_images_itself()
        with_images = own and bool(images)
        use_image = (bool(images) or route == "image") and not own
        tagged = bool(images) and (with_images or (use_image and self.images_placed()))  # the images have marks
        if use_image and self.image_engine is None:
            raise ValueError("this server has no image engine (start it with --images on, or --image-model)")
        pictures = use_image or with_images
        # a request with images read by the server's own engine is answered through image tasks only (docs/tasks.md,
        # "Image tasks"); the --image-model route, a second engine, applies no registered task
        no_tasks = use_image
        task_route = IMAGE_ROUTE if with_images else "text"
        decision = calcs.current()
        # "calculator": false on a server that shows the block: the tasks were fitted on reads with it, so none applies
        calc_off = decision is not None and self.calculator is not None and decision.reason == "off-by-request"
        if calc_off and (req.model_extra or {}).get("task") is not None:
            raise TaskSelectionError(calcs.TASKS_OFF)
        no_tasks = no_tasks or calc_off
        adapter = adapter or None
        if adapter is not None:
            if use_image:
                raise ValueError("an adapter is served on the text route only")
            loaded = getattr(self.engine, "adapters", None) or {}
            if adapter not in loaded:
                raise UnknownAdapter(f"unknown adapter {adapter!r}; loaded: {sorted(loaded)}")
        engine = self.image_engine if use_image else self.engine
        orders = int((req.model_extra or {}).get("orders") or self.orders)
        names = list(req.questions)
        wire = [req.questions[n] for n in names]
        # a yes/no question asked as letters is read false first and reversed to (yes, no) below; abstention and
        # two-order mode keep the words form, whose arithmetic they assume; the image route keeps it too, the prompt
        # its ImajevBench figures were measured with (its engine builds photo prompts without --prompt-tail)
        words = orders == 2 or (bool(self.abstain_option) and imajev_ext) or use_image
        asked = [self.engine_question(q, words=words) for q in wire]
        mapped = [(eq, keys) for eq, keys, _ in asked]
        swapped = [sw for _, _, sw in asked]
        # per-task abstention: (abstain index, config, appended?) per question, or None; a request with images read by
        # this server's own engine finds the image abstention tasks only, any other request the others
        plans = [self.abstention_plan(q, keys, imajev_ext, task_route) for q, (_, keys) in zip(wire, mapped)]
        for i, pl in enumerate(plans):  # an abstention task asks its yes/no question in words
            if pl and swapped[i]:
                eq, keys, _ = self.engine_question(wire[i], words=True)
                mapped[i], swapped[i] = (eq, keys), False
                plans[i] = self.abstention_plan(wire[i], keys, imajev_ext, task_route)
        for i, pl in enumerate(plans):
            if pl and pl[2]:
                mapped[i] = with_abstain(*mapped[i], pl[3])
        abstain = bool(self.abstain_option) and imajev_ext
        if abstain:
            if orders == 2:
                raise ValueError("the abstain option is served with one order only")
            mapped = [m if pl and pl[2] else with_abstain(*m, self.abstain_option) for m, pl in zip(mapped, plans)]
        qs = [m[0] for m in mapped]
        # a declared question list (decisio.serve.header_questions): every question of the request is in it; under the
        # header layout the engine's header lists it, whole, in place of the request's own lines
        declared = hq.parse((req.model_extra or {}).get(hq.FIELD))
        if declared is not None:
            hq.check(
                declared,
                [
                    (n, [render_text(w.instructions).strip() or DEFAULT_INSTRUCTIONS[w.type], q["instructions"]])
                    for n, w, q in zip(names, wire, qs)
                ],
            )
            if self.request_layout != "header":
                declared = None  # the plain layout lists no questions: no effect
        qs = hq.stamp(qs, declared)
        task_id = (req.model_extra or {}).get("task")
        if task_id is not None and no_tasks:
            raise TaskSelectionError(
                '"task": a request with images on the --image-model route applies no registered task (image tasks are '
                f"served by a base that reads images itself: {IMAGE_TASK_BASES})"
            )
        selected = None if no_tasks else self.selected_task(task_id, task_route)
        find_task = self.image_readout_task if with_images else self.readout_task
        if adapter is not None:
            # a task (calibration, intent head, certificate, abstention threshold) was fitted on the base's readout and
            # would be applied to another one: refuse rather than answer with a correction that does not fit
            clash = sorted(
                {t["id"] for t in (find_task(q, selected) for q in wire) if t is not None}
                | {t["id"] for t in (self.task_for(q, imajev_ext) for q in wire) if t is not None}
            )
            if clash:
                raise ValueError(
                    f"adapter {adapter!r}: the question matches the registered task(s) {clash}, which were fitted on "
                    "the base's readout; ask without the adapter, or delete the task"
                )
        # per-task calibration and head: the registered task of each text-route question (None when there is none). A
        # question answered through an abstention task (a declared abstain option) gets only a task without a context:
        # its threshold was fitted on the state read alone, so it is never read with a context (docs/tasks.md); an image
        # question's threshold is fitted after its image task, as a text one after its task
        rts = [
            None
            if no_tasks or (plans[i] and plans[i][2]) or abstain
            else self.image_readout_task(q, selected)
            if with_images
            else self.abstention_readout_task(q, selected, imajev_ext)
            if plans[i]
            else self.readout_task(q, selected)
            for i, q in enumerate(wire)
        ]
        if selected is not None and not any(t is selected for t in rts):
            raise TaskSelectionError(
                f'"task": {selected["id"]!r} asks another question than this request\'s: its question type and options '
                "are not those of any of the request's questions"
            )
        # a task's context is read before the state (docs/tasks.md, "Task context"): `read` is the state as the engine
        # reads it; the fast table, the learned rows and the truncation see the request's own state
        context = None if no_tasks or with_images else self.request_context(names, rts)  # an image task has none
        warning = None
        if context is not None:
            warning = self.context_twice(next(t for t in rts if t is not None), req.state, context)
        elif not no_tasks and not with_images:
            # a question answered through an abstention task reads no context, whatever tasks ask it
            self.refuse_context_elsewhere(wire, rts, skip={i for i, pl in enumerate(plans) if pl or abstain})
        cut = None
        truncate = (over_limit or self.over_limit) == "truncate" and not pictures
        # the calculator block for this request's state (docs/calculator.md), read with the context, before any cut
        self.decide_block(decision, req, qs, engine, context, truncate)
        if truncate:
            req, cut = self.truncated_request(req, qs, engine, context)
        read = self.read_state(context, req.state)
        # the header part of a request read under two layouts (`_answer_groups`): its header lists what the request's
        # header listed when read whole, the state-first questions' lines included, so its answers are those
        shared = self.header_shared(names, gen_names=None, qs=qs, listed_with=listed_with, words=words, abstain=abstain)
        hp = None if pictures else self.header_plan(read, shared if shared is not None else qs, engine, context)
        if context is not None and not truncate and getattr(getattr(engine, "fmt", None), "layout", "plain") == "plain":
            self.refuse_over_context(read, qs, engine, context)
        header_lines = hp["listed"] if hp is not None and hp["limited"] else None
        hl = hp["report"] if hp is not None and hp["limited"] else None
        header_note = None
        if not use_image and self.request_layout == "header" and (hl is None or hl["listed"] > 0):
            header_note = HEADER_NOTE if declared is None else HEADER_DECLARED_NOTE
        # a question of a certified task is scored by the function its certificate was made with (`served_rows`): one
        # question at a time, in request order, never batched with the request's other questions (docs/tasks.md)
        own = [
            i
            for i, t in enumerate(rts)
            if t is not None
            and (t.get("certificate") or t.get("learn"))
            and wire[i].type != "score"
            and orders == CERTIFIED_ORDERS
            and not abstain
            and not no_tasks
        ]
        # before[i]: a yes/no answer's distribution before --noul-commit moved it, which the confidence monitor reads
        served, via, learned, before = {}, {}, {}, {}
        plain_of = {}  # per question: (the plain readout's label log-probabilities, h), for a task that logs labels
        traffic_of = {}  # per question: its certificate fields under the traffic-labels certificate in force
        label_free_served = set()  # the questions certified under it, served with the label-free readout
        task_ms, task_reads = 0.0, []
        if own:
            self._reads.infos = task_reads
            t_task = time.perf_counter()
            try:
                for i in own:  # decisio's own read, or the fast table's where the task has one and it is sure
                    # served_rows leaves its plain readout here for a task that logs labels (labels.TaskLabels.observe)
                    self._reads.plain = [] if (rts[i] or {}).get("labels") else None
                    row_state = ImageInput(req.state, images, image_tag) if with_images else req.state
                    p, via[i], learned[i] = self.serve_row(rts[i], row_state, wire[i], learn=cut is None)
                    plain_of[i] = (self._reads.plain or [None])[-1]
                    if self.commits(wire[i]):  # whoever answered, the commit rule last; the monitor reads before it
                        before[i], p = p, commit_noul(p)
                    served[i] = p
            finally:
                self._reads.infos = None
                self._reads.plain = None
            task_ms = (time.perf_counter() - t_task) * 1000
        head = [
            i
            for i, t in enumerate(rts)
            if t is not None and head_applies(t) and self.hidden_engine and i not in served and not self.head_stale(t)
        ]
        if head and orders == 2:
            raise ValueError(
                "the intent head is not combined with two-order averaging: a question of a task with a "
                "head was asked with orders=2 (the head is bound to one option order)"
            )
        gen = [i for i in range(len(names)) if i not in head and i not in served]
        engine_qs, plan = [qs[i] for i in gen], {}
        if orders == 2:
            for i in gen:
                q2, perm = second_order(names[i], *mapped[i])
                plan[i] = (len(engine_qs), perm)
                engine_qs.append(q2)
        if declared is None and listed_with:
            lines = self.header_shared(names, {names[i] for i in gen}, qs, listed_with, words, abstain)
            if lines:
                shared = [q["instructions"] for q in lines]
                engine_qs = [{**q, SHARED_KEY: shared} for q in engine_qs]
        else:
            engine_qs = hq.stamp(engine_qs, declared)
        probs, info, prepared_head_row = [], {}, None
        if engine_qs:
            if images:
                probs, info = engine.answer(
                    req.state, engine_qs, adapter, images=images, **({"tag": image_tag} if tagged else {})
                )
            else:
                if header_note:  # the header this engine call lists: its own or declared lines, up to the header limit
                    self.note_header_read(read, header_instructions(engine_qs)[:header_lines])
                # A standalone answer uses the same header, state and padding as the residual head's own prompt.
                # Requests that declared a header or changed the question's options keep the standalone reader.
                read_prepared = getattr(engine, "answer_with_prepared", None)
                alone = (
                    len(engine_qs) == 1
                    and engine_qs[0] == asked[gen[0]][0]
                    and self.head_v2_on(rts[gen[0]], wire[gen[0]])
                )
                # a request of one question with a residual head reads the head's standalone prompt: where the reader
                # can, that read's own forward also gives the state mean (`state_mean_capture`). State first, every
                # question's prompt starts with the same tokens up to the state's end as its standalone prompt, so
                # the read of several questions gives it too (one state, one forward).
                at_head = gen[0] if alone else None
                if at_head is None and self.request_layout == lay.STATE_FIRST:
                    at_head = next((i for i in gen if self.head_v2_on(rts[i], wire[i])), None)
                capture = (
                    self.state_mean_capture(rts[at_head], wire[at_head], read)
                    if at_head is not None
                    else contextlib.nullcontext()
                )
                with capture:
                    if alone and read_prepared is not None:
                        probs, info, prepared_head_row = read_prepared(read, engine_qs[0], adapter)
                    else:
                        probs, info = engine.answer(read, engine_qs, adapter)
        at = {i: n for n, i in enumerate(gen)}
        effective_think = self.think if think is None else bool(think)
        second, think_report, think_ms = {}, None, 0.0
        if effective_think and with_images:
            effective_think = False  # thinking is not served on a request with images
        if effective_think and cut is not None:
            # a state cut to the ceiling is answered by the single pass: a thinking read on a state that long can take
            # longer than a caller waits, and thinking was not measured there (counted, so a server shows it)
            self.thought["skipped_truncated"] = self.thought.get("skipped_truncated", 0) + 1  # only once there is one
            effective_think = False
        if effective_think:
            second, think_report, think_ms = self.think_pass(
                read, names, wire, mapped, swapped, qs, at, probs, plans, rts, orders, abstain, use_image,
                adapter, engine,
            )  # fmt: skip
        t_head = time.perf_counter()
        hidden = (
            {
                i: (key_order(lp, swapped[i]), h)
                for i, (lp, h) in zip(head, self.hidden_engine.readout(read, [qs[i] for i in head]))
            }
            if head
            else {}
        )
        head_ms = (time.perf_counter() - t_head) * 1000 if head else 0.0
        head_read = self.head_read_info() if head else None
        dbg = {}
        if debug == "hidden" and self.hidden_engine is not None:  # verification: every question's hidden readout
            for i, (lp, h) in enumerate(self.hidden_engine.readout(read, qs)):  # lp in key order, as p is
                dbg[names[i]] = {"hidden_lp": key_order(lp, swapped[i]).tolist(), "h": h.tolist()}
            # the tap's middle layers at the answer position, and their means over the state's tokens
            for field, got in (
                ("layers", getattr(self.hidden_engine, "last_layers", lambda: None)()),
                ("state_mean", getattr(self.hidden_engine, "last_state_means", lambda: None)()),
            ):
                for i, per in enumerate(got or []):
                    if per:
                        dbg[names[i]][field] = {
                            str(k): (v.tolist() if hasattr(v, "tolist") else v) for k, v in per.items()
                        }
        answers, log = {}, []
        observing = getattr(self, "observe_requests", False)
        abstained_count = 0
        abstained_by_task = 0  # of those, the questions answered through an abstention task
        calibrated_count = 0
        head_v2_count = 0  # questions answered with a residual head (decisio_teach_residual_head_answers_total)
        state_mean_ms = 0.0  # the residual head's state-mean reads of the questions answered here (x-decisio-stages)
        for i, (name, q, (eq, keys)) in enumerate(zip(names, wire, mapped)):
            t = rts[i]
            if i in served:  # a certified task's question: the registration's own function, already applied
                p = served[i]
                if observing and via.get(i) not in ("table", "learn:table", "learn:spot_check"):
                    calibrated_count += int(
                        bool(t.get("calibration", {}).get("applied"))
                        and not head_applies(t)
                        and not self.head_stale(t)
                        and not self.calibration_stale(t, q.type, len(p))
                    )
                if swapped[i]:
                    keys = ["yes", "no"]
                if debug:
                    dbg.setdefault(name, {}).update(path="served", task=t["id"], p=p.tolist())
            elif i in hidden:  # the intent head (reference arithmetic)
                from decisio.readout.intent_head import apply_intent_head

                lp, h = hidden[i]
                plain_of[i] = (np.asarray(lp, dtype=np.float64), h)
                p = apply_intent_head(lp, h, t["head"], t["options"])
                if debug:
                    dbg.setdefault(name, {}).update(path="head", task=t["id"], hidden_lp=lp.tolist(), h=h.tolist())
            else:
                p = np.asarray(probs[at[i]], dtype=np.float64)
                if swapped[i]:  # read false first; from here on (yes, no), as every yes/no readout
                    p, keys = p[::-1].copy(), ["yes", "no"]
                with np.errstate(divide="ignore"):
                    plain_of[i] = (np.log(p), None)
                if i in second:  # an unsure question: the plain read and the read after reasoning, mixed in log space
                    if debug:
                        dbg.setdefault(name, {}).update(think_p1=p.tolist(), think_lp2=second[i].tolist())
                    p = thinking.mix(p, second[i])
                p2, corrected = None, False
                if orders == 2:
                    j, perm = plan[i]
                    p2 = np.zeros_like(p)
                    for pos, orig in enumerate(perm):  # branch 2 position pos shows original option perm[pos]
                        p2[orig] = probs[j][pos]
                    d = disagreement([p, p2])
                    log.append(
                        {
                            "name": name,
                            "kind": eq["kind"],
                            "k": len(keys),
                            "p1": p.tolist(),
                            "p2": p2.tolist(),
                            "perm": perm,
                            "disagreement": d,
                            "images": len(images),
                        }
                    )
                if debug:  # the served readout before any task (order 1)
                    dbg.setdefault(name, {}).update(path="plain", p=p.tolist())
                    forms = info.get("label_token_logprobs")
                    if forms:  # --label-variants summed: each form's log-probability, in engine order
                        dbg[name]["form_logprobs"] = forms[at[i]]
                if t is not None and self.head_stale(t):
                    # its head was fitted on another hidden-state reader's reads: served as without the task, below,
                    # and not certified
                    if debug:
                        dbg.setdefault(name, {}).update(head_stale=t["id"])
                elif t is not None and t["calibration"].get("applied") and self.calibration_stale(t, q.type, len(p)):
                    # fitted at another temperature (a record made before 0.52.0): served as without the task, below,
                    # and not certified
                    if debug:
                        dbg.setdefault(name, {}).update(calibration_stale=t["id"])
                elif t is not None and t["calibration"].get("applied"):  # per-task calibration (reference arithmetic)
                    from decisio.readout.calibration import apply_task_prior
                    from decisio.readout.debias import log_probs

                    t_cal = self.task_temperature(t, q.type, len(p))  # the bias works on top of the temperature
                    pc = apply_task_prior(log_probs(p), t["calibration"], t_cal)
                    if p2 is not None:  # the bias is per displayed slot: apply it in branch 2's order
                        j, perm = plan[i]
                        shown = apply_task_prior(
                            log_probs(np.asarray(probs[j], dtype=np.float64)), t["calibration"], t_cal
                        )
                        p2 = np.zeros_like(p)
                        for pos, orig in enumerate(perm):
                            p2[orig] = shown[pos]
                    p = pc
                    if debug:
                        dbg[name].update(path="calibration", task=t["id"])
                    corrected = True
                    if observing:
                        calibrated_count += 1
                if p2 is not None:
                    p = (p + p2) / 2
                # the global temperature, where no task correction applied; after two-order averaging, so the most
                # probable option is the same with and without it
                t_q = (
                    self.image_temperature_of
                    if with_images
                    else self.think_temperature_of
                    if i in second
                    else self.temperature_of
                )(q.type, adapter, len(p))
                if not corrected and t_q != 1.0 and not use_image:
                    p = apply_temperature(p, t_q)
                    if debug:
                        dbg[name].update(path="temperature", temperature=t_q, adapter=adapter)
                elif not corrected and use_image and (t_img := self.qwen_image_temperature()) != 1.0:
                    p = apply_temperature(p, t_img)
                    if debug:
                        dbg[name].update(path="temperature", temperature=t_img, adapter=adapter)
                skipped = self.head_v2_skipped
                t_mean = time.perf_counter()
                if p2 is None and i not in second and not use_image and not with_images and self.head_v2_on(t, q):
                    # the residual head on what the task serves (decisio.readout.residual_head); order 1 only
                    p = self.with_head_v2(t, read, q, p, eq=asked[i][0], prepared=prepared_head_row)
                    head_v2_count += self.head_v2_skipped == skipped
                    if debug:
                        dbg[name].update(head_v2=t["id"])
                elif p2 is None and with_images and self.image_head_v2_on(t, q):
                    # an image task's residual head, on the state's image blocks (one question's standalone prompt)
                    p = self.with_image_head_v2(t, ImageInput(req.state, images, image_tag), q, p)
                    head_v2_count += self.head_v2_skipped == skipped
                    if debug:
                        dbg[name].update(head_v2=t["id"])
                state_mean_ms += (time.perf_counter() - t_mean) * 1000
            if plans[i]:
                answers[name] = self.abstention_answer(q, keys, p, plans[i], imajev_ext)
                if observing:
                    did = int(
                        answers[name]["abstained"]
                        if "abstained" in answers[name]
                        else answers[name].get("choice") == keys[plans[i][0]]
                    )
                    abstained_count += did
                    abstained_by_task += did
                continue
            if abstain:
                answers[name] = abstain_answer(q, keys, p)
                if observing:
                    abstained_count += int(answers[name].get("abstained", False))
                continue
            # certification from traffic labels (decisio.serve.labels): once its certificate is in force, an answer
            # whose label-free score reaches its threshold is certified under it and served with the label-free readout
            traffic = (
                self.traffic_certificate(t) if t is not None and t.get("certificate") and q.type != "score" else None
            )
            if traffic is not None:
                pl = plain_of.get(i)
                s0 = pf = None
                if pl is not None:
                    pf = LB.label_free(pl[0], self.temperature_of(q.type, None, len(keys)))
                    s0 = float(pf.max())
                fields = self.traffic_fields(t, t["certificate"], (traffic, s0))
                # only a certified answer is served with the label-free readout; one that a later branch below marks
                # not certified (a cut state, a limited header, other orders, a stale fit, a learned table's answer) is
                # served as today, like every answer the certificate does not certify
                held = (cut is not None or hl is not None or orders != CERTIFIED_ORDERS
                        or via.get(i) in ("learn:table", "learn:spot_check") or self.head_stale(t)
                        or self.calibration_stale(t, q.type, len(keys)))  # fmt: skip
                if fields["certified"] and not held:
                    p = pf
                    label_free_served.add(i)
                traffic_of[i] = fields
            # the certificate an answer is reported under: the traffic certificate once in force, else the task's
            in_force_id = (
                traffic_of[i]["certificate"]
                if i in traffic_of
                else (t["certificate"]["id"] if t is not None and t.get("certificate") else None)
            )
            # --noul-commit, the output transform, last (abstention answers above keep theirs, and so does an answer
            # certified from traffic labels, which is served with the label-free readout)
            if self.commits(q) and i not in served and i not in label_free_served:  # served rows are committed already
                before[i] = p
                p = commit_noul(p)
            answers[name] = to_answer(q, keys, p)
            if cut is not None and t is not None and t.get("certificate") and q.type != "score":
                # the promise is for whole inputs like the examples; the monitor does not see a cut state's answer
                answers[name].update(
                    {
                        "certified": False,
                        "certificate": in_force_id,
                        "certificate_kind": "gold",
                        "certified_reason": "state_truncated",
                    }
                )
            elif hl is not None and t is not None and t.get("certificate") and q.type != "score":
                # the certificate was made with the whole header; this request's lists fewer of its questions
                answers[name].update(
                    {
                        "certified": False,
                        "certificate": in_force_id,
                        "certificate_kind": "gold",
                        "certified_reason": "header_limited",
                    }
                )
            elif orders != CERTIFIED_ORDERS and t is not None and t.get("certificate") and q.type != "score":
                # the certificate was made on one-order reads; this request asked for another number of orders. Its
                # answer is served as read, not certified, and the monitor does not count it (its confidences are not
                # the ones the baseline was made on); the certificate is not suspended
                answers[name].update(
                    {
                        "certified": False,
                        "certificate": in_force_id,
                        "certificate_kind": "gold",
                        "certified_reason": "orders_changed",
                    }
                )
            elif (
                t is not None
                and t.get("certificate")
                and q.type != "score"
                and (self.head_stale(t) or self.calibration_stale(t, q.type, len(keys)))
            ):
                # its calibration was fitted at another temperature (before 0.52.0): served as without the task, so not
                # what the certificate was made on; the monitor does not count it. Registering the task again fits and
                # certifies it at this server's temperature
                answers[name].update(
                    {
                        "certified": False,
                        "certificate": in_force_id,
                        "certificate_kind": "gold",
                        "certified_reason": "head_refit" if self.head_stale(t) else "calibration_refit",
                    }
                )
            elif via.get(i) in ("learn:table", "learn:spot_check"):  # a learned table's answer: its own certificate
                answers[name].update(self.learned_fields(learned[i]))
            elif t is not None and t.get("certificate") and q.type != "score":
                # an answer scored in an engine call shared with other requests (--concurrency batched; never a
                # certified task's own read, which is serial) is not observed against the certificate's baseline
                shared = i not in served and bool(info.get("batch"))
                answers[name].update(
                    self.certified_fields(
                        t,
                        q,
                        keys,
                        p,
                        top_index(keys, p),
                        shared,
                        via.get(i),
                        before=before.get(i),
                        traffic=traffic_of.get(i),
                        forecast_state=req.state if len(wire) == 1 and i not in second else None,
                    )  # fmt: skip
                )
            elif t is None and not no_tasks and not with_images and adapter is None and q.type != "score":
                stale = self.stale_certified_task(q)
                if stale is not None:  # fitted under another model, rendering or layout: not applied, not certified
                    answers[name].update(
                        {
                            "certified": False,
                            "certificate": stale[0]["certificate"]["id"],
                            "certificate_kind": "gold",
                            # layout_mismatch: a task of this server fitted under the other layout than the request's:
                            # decisio's own read of this request's layout, which the certificate does not cover
                            "certified_reason": stale[1],
                        }
                    )
            if via.get(i):  # a task with a fast table says which of the two answered
                table = via[i] in ("table", "learn:table", "learn:spot_check")
                answers[name]["answered_by"] = "table" if table else "decisio"
            if imajev_ext:
                answers[name].update(unknown_probability=0.0, abstained=False)
        if log and self.branch_log:
            body = json.dumps(
                {"state": req.state, "questions": {n: q.model_dump() for n, q in req.questions.items()}},
                sort_keys=True,
                ensure_ascii=False,
            )
            h = hashlib.sha256(body.encode()).hexdigest()
            with self._log_lock, open(self.branch_log, "a") as f:
                for rec in log:
                    f.write(json.dumps({"t": time.time(), "request_sha256": h, **rec}) + "\n")
        # a task context's warm-up (vLLM) or its prefix (MLX), over every read of the request that read the context:
        # its own engine call, a certified task's reads and the intent head's (None when no read did)
        context_ms = [
            r["context_ms"]
            for r in (info, *task_reads, head_read or {})
            if isinstance(r.get("context_ms"), (int, float))
        ]
        context_ms = sum(context_ms) if context_ms else None
        usage = {
            # what is read: the header, a task's context, the state and each question's text
            "input_tokens": (
                self.usage_tokens(
                    marks.without_marks(read, image_tag), marks.without_marks(qs, image_tag), header_lines
                )
                if tagged
                else self.usage_tokens(read, qs, header_lines)
            )
            + sum(self.image_tokens_read(info, task_reads)),
            "output_tokens": len(names),
        }
        if think_report is not None:  # the generated tokens are output tokens, and said so
            usage["output_tokens"] += think_report["tokens"]
            usage["thinking_tokens"] = think_report["tokens"]
        first_id = self.label_answers(
            req,
            names,
            wire,
            rts,
            answers,
            plain_of,
            forecast_eligible=(
                (request_questions or len(wire)) == 1
                and cut is None
                and hl is None
                and orders == CERTIFIED_ORDERS
                and not second
                and not getattr(self._probe, "on", False)
                and not info.get("batch")
            ),
        )
        out = {
            "model": self.name if self.flavor else req.model or self.name,
            "answers": answers,
            "usage": usage,
            "_timing": {
                "server_ms": (time.perf_counter() - t0) * 1000,
                "route": "image" if use_image or with_images else "text",
                "layout": "plain" if hl is not None and hl["listed"] == 0 else self.request_layout,
                "tasks": sorted({t["id"] for t in rts if t is not None}),
                **(
                    {
                        "features": {
                            "teach": calibrated_count,
                            "dynamic": sum(bool(t and t.get("dynamic")) for t in rts),
                            "intent_head": len(hidden)
                            + sum(
                                i in served and head_applies(t) and not self.head_stale(t)
                                for i, t in enumerate(rts)
                                if t is not None
                                and via.get(i) not in ("table", "learn:table", "learn:spot_check")
                                and self.hidden_engine is not None
                            ),
                            "context": len(wire) if context is not None else 0,
                            "abstention": sum(bool(p) or bool(abstain) for p in plans),
                            "abstained": abstained_count,
                            "table_answered": sum(
                                v in ("table", "learn:table", "learn:spot_check") for v in via.values()
                            ),
                            "table_deferred": sum(v in ("deferred", "learn:deferred") for v in via.values()),
                            "table_inactive": sum(v in ("alone", "learn:no_table") for v in via.values()),
                            "table_explored": sum(v in ("explored", "learn:explored") for v in via.values()),
                            "layout_header": len(wire) if self.request_layout == "header" else 0,
                        },
                        # the questions answered through a registered task, by route and by what their calibration
                        # did (decisio.serve.metrics, decisio_teach_answers_total)
                        "teach": {
                            "route": task_route,
                            "calibration": teach_outcomes(rts),
                            "residual_head": head_v2_count,
                        },
                        # the questions answered through an abstention task, and how many abstained, by route
                        # (decisio_abstention_answers_total)
                        "abstention": {
                            "route": task_route,
                            "answered": sum(bool(p) for p in plans),
                            "abstained": abstained_by_task,
                        },
                    }
                    if observing
                    else {}
                ),
                **({"warning": warning} if warning else {}),
                **({"note": header_note} if header_note else {}),
                # the mean prompt the engine computed or read per question, and how much of it the cache served, for the
                # x-decisio-prompt header: over the request's engine call and a certified task's own reads
                **prompt_figures([info, *task_reads], totals=observing),
                **{k: v for k, v in info.items() if k in ("image_tokens", "waited_behind_registration", "batch")},
                # where the engine's time went, for the x-decisio-stages header (milliseconds)
                "stages": {
                    **{
                        {"server_ms": "engine", "waited_ms": "wait"}.get(k, k[:-3]): v
                        for k in (
                            "prepare_ms",
                            "context_ms",
                            "warm_ms",
                            "questions_ms",
                            "readout_ms",
                            "server_ms",
                            "waited_ms",
                        )
                        if isinstance(v := (context_ms if k == "context_ms" else info.get(k)), (int, float))
                    },
                    # a certified task's questions, read one at a time by the certificate's function (or answered by
                    # its fast table), and the intent head's hidden-state read
                    **({"task": task_ms} if own else {}),
                    **({"head": head_ms} if head else {}),
                    # the residual head's state means read for the questions not read by a certified task's function
                    # (a mean kept from an earlier read costs about nothing)
                    **({"state_mean": state_mean_ms} if head_v2_count else {}),
                },
            },
        }
        if adapter is not None:
            out["adapter"] = adapter  # which adapter answered; absent when the base did
        notes = [] if use_image else lay.notes(self.layout_records, self.request_layout, adapter)
        if notes:  # served as asked, under another layout than what answered was trained or fitted under
            out["layout_note"] = "; ".join(notes)
        if cut is not None:
            out["state_truncated"] = cut  # absent when the whole state was read
        if hl is not None:
            out["header_limited"] = hl  # absent when the header listed every question
        if think_report is not None:
            out["thinking"] = think_report  # present when thinking was on for the request
            out["_timing"]["think_ms"] = think_ms
            out["_timing"]["think_tokens"] = think_report["tokens"]
            out["_timing"]["stages"]["think"] = think_ms
        if first_id is not None:
            out["_timing"]["request_id"] = first_id  # the x-decisio-request-id header: the first logged question's id
        if debug and self.debug_readout:
            out[DEBUG_KEY] = dbg
        return out

    # ---- per-task calibration and the intent head ----------------------------------------------------------------

    def temperature_of(self, qtype: str, adapter: str | None = None, options: int | None = None) -> float:
        """The temperature a question of this type is served at: the named adapter's own for the type (for a choice
        question of `options` options, its temperature for the band that count falls in, if it has bands), else, for a
        choice question, the band of the server's own bands (a tuned repository's), else the type's
        (--temperature-<type>), else the global one."""
        if adapter is not None:
            if qtype == "choice" and options is not None:
                for lo, hi, t in self._adapter_bands.get(adapter, ()):
                    if lo <= options <= hi:
                        return t
            own = self.adapter_temperatures.get(adapter, {}).get(qtype)
            if own is not None:
                return own
        if qtype == "choice" and options is not None:
            for lo, hi, t in self._base_bands:
                if lo <= options <= hi:
                    return t
        return self.temperatures.get(qtype, self.temperature)

    @property
    def large_calibration_types(self) -> tuple:
        """The questions (types, or score level ranges) whose tasks this server calibrates by the temperature and bias
        fitted together, from
        `calibration.min_examples_for_fit(K)` examples: its base's (`Family.large_calibration_types`)."""
        return tuple(getattr(getattr(self.engine, "family", None), "large_calibration_types", ()) or ())

    def calibration_stale(self, t, qtype: str, options: int) -> bool:
        """Whether a task's kept calibration is one this server does not apply: fitted at another temperature than the
        question is served at here (every record made before 0.52.0 was fitted at 1), or by the gated bias for a task
        of at least `calibration.TB_MIN_EXAMPLES` labelled examples, which is now fitted with its temperature
        (`calibration_rule_stale`). It is not applied, the question is served as without the task, and the task's
        answers are not certified until it is registered again. A task that serves its head does not use it."""
        from decisio.readout.calibration import is_current

        cal = (t or {}).get("calibration") or {}
        if not cal.get("applied") or ((t or {}).get("head") or {}).get("applied") and self.hidden_engine is not None:
            return False
        return not is_current(cal, self.task_temperature(t, qtype, options)) or calibration_rule_stale(
            t, self.large_calibration_types
        )

    def task_temperature(self, t, qtype: str, options: int | None = None) -> float:
        """The temperature task t's question is served at without a correction, and its calibration is fitted at: the
        image temperature for an image task (`image_temperature_of`), else the text route's."""
        from decisio.serve.tasks import IMAGE_ROUTE, route_of

        if route_of(t) == IMAGE_ROUTE:
            return self.image_temperature_of(qtype, None, options)
        return self.temperature_of(qtype, None, options)

    def think_temperature_of(self, qtype: str, adapter: str | None = None, options: int | None = None) -> float:
        """The temperature an answer that thought is served at: the named adapter's think temperature for the type, else
        (an adapter that has its own single-pass temperature for the type keeps it) the server's think temperature for
        the type (--think-temperature-<type>, a tuned repository's `think_temperatures`), else the single-pass
        temperature of `temperature_of`. Only the answer after thinking uses it; whether a question thinks is decided at
        the single-pass temperature."""
        if adapter is not None:
            own = self.adapter_temperatures.get(adapter, {})
            if qtype in own.get("think", {}):
                return own["think"][qtype]
            single = self.temperature_of(qtype, adapter, options)
            if single != self.temperature_of(qtype, None, options):
                return (
                    single  # the adapter's own single-pass temperature, which the base's think temperature does not fit
                )
        if qtype in self.think_temperatures:
            return self.think_temperatures[qtype]
        return self.temperature_of(qtype, adapter, options)

    def engine_question(self, q, words: bool = False) -> tuple[dict, list[str], bool]:
        """(engine question, keys in engine order, swapped) for one wire question as this server asks it. A yes/no
        question under --noul-rendering letters or letters-keys is asked as a two-option choice whose readout comes
        back false first: `swapped` says to reverse it to (yes, no) before anything else reads it. `words` asks yes/no
        questions in words whatever the setting (abstention and two-order mode, whose arithmetic assumes it).
        Inside `hq.for_task` (the reads of a task registered with `"header_questions"`) the question carries the
        task's list, so its header lists those lines whatever else is read with it."""
        declared = hq.task_list()
        if q.type == "noul" and self.noul_rendering != "words" and not words:
            got = noul_as_letters(q, keys_shown=self.noul_rendering == "letters-keys")
            if got is not None:
                return hq.stamp([got[0]], declared)[0], got[1], True
        eq, keys = to_engine_question(q, self.hide_index_keys, self.desnake_labels, self.describe_options)
        return hq.stamp([eq], declared)[0], keys, False

    def head_read(self, state, q):
        """(lp, h) of question q's hidden-state readout, read on the question as this server serves it
        (`engine_question`) and with lp in the task's key order: a yes/no question asked as letters comes back false
        first and is reversed to (yes, no), as its plain readout is. Registration, certification and serving read a
        head through this one function, so a head is fitted and applied on the same prompt and the same order."""
        eq, _, swapped = self.engine_question(q)
        lp, h = self.hidden_engine.readout(state, [eq])[0]
        return key_order(lp, swapped), h

    def noul_rendered(self, q) -> str | None:
        """The yes/no rendering that enters question q's task key, or None (words, or not a yes/no question)."""
        if q.type != "noul" or self.noul_rendering == "words" or noul_as_letters(q) is None:
            return None
        return self.noul_rendering

    def described(self, q) -> bool:
        """Whether this server's --describe-options rule changes how question q is shown (part of its task keys)."""
        if not self.describe_options or q.type != "choice":
            return False
        on = to_engine_question(q, self.hide_index_keys, self.desnake_labels, True)[0]
        return on != to_engine_question(q, self.hide_index_keys, self.desnake_labels, False)[0]

    def question_keys(self, q) -> list[str]:
        """The keys a wire question's task can be kept under: its task key (`decisio.serve.tasks.task_key`, under this
        server's rendering), then, for a choice question with instructions, the key of a dynamic-option task matched on
        them."""
        from decisio.serve.tasks import task_key

        keys = [task_key(q, render_text, self.described(q), self.noul_rendered(q))]
        if q.type == "choice" and q.instructions is not None:
            keys.append(dynamic.task_key(render_text(q.instructions)))
        return keys

    def context_tasks_of(self, q) -> list:
        """The tasks with a context that ask question q under the layout in effect."""
        store = self.task_store
        if not self.tasks_enabled or store is None or not store.by_key:
            return []
        return [t for key in self.question_keys(q) for t in store.matches(key) if context_sha(t)]

    def plain_readout_task(self, q):
        """The task without a context that question q finds under the layout in effect, or None: what an abstention
        question is answered through, at registration and in serving (it reads no context)."""
        store = self.task_store
        if not self.tasks_enabled or store is None or not store.by_key:
            return None
        for key in self.question_keys(q):
            plain = [t for t in store.matches(key) if not context_sha(t)]
            if plain:
                return plain[0]
        return None

    def abstention_readout_task(self, q, selected, imajev_ext: bool):
        """`plain_readout_task` for a question of a request answered through an abstention task (a declared abstain
        option); the request's `"task"` applies when it is that task, and is refused (TaskSelectionError) when it names
        a task with a context that asks the question."""
        if selected is not None and selected["key"] in self.question_keys(q):
            if context_sha(selected):
                raise TaskSelectionError(
                    f'"task": {selected["id"]!r} reads a context, and this question is answered through the abstention '
                    f'task {self.task_for(q, imajev_ext)["id"]!r}, which reads none; ask without "task"'
                )
            return selected
        return self.plain_readout_task(q)

    @staticmethod
    def image_tokens_read(info, task_reads) -> list:
        """The image tokens a request read: its engine call's, which carries every image of the request's state; when
        every question was an image task's own read (no shared call), the first such read's, which carries them too."""
        if info.get("image_tokens"):
            return info["image_tokens"]
        return next((r["image_tokens"] for r in task_reads if r.get("image_tokens")), [])

    def image_key(self, q) -> str:
        """The key of an image task of wire question q (`decisio.serve.tasks.image_task_key`): its text key under this
        server's rendering, under the image route."""
        from decisio.serve.tasks import image_task_key, task_key

        return image_task_key(task_key(q, render_text, self.described(q), self.noul_rendered(q)))

    def image_readout_task(self, q, selected=None):
        """The image task a question of a request with images is answered through (`--images on`), or None: the
        request's `"task"` when it asks q's question, else the image task of q's question under the layout in effect.
        A question that carries an image of its own has no task: an image task's images are in the state."""
        from decisio.serve.tasks import IMAGE_ROUTE

        if not self.tasks_enabled or self.task_store is None or not self.task_store.by_key:
            return None
        if marks.OPEN in json.dumps(q.model_dump(mode="json"), ensure_ascii=False):
            return None
        key = self.image_key(q)
        if selected is not None and selected["key"] == key:
            return selected
        return self.task_store.lookup(key, IMAGE_ROUTE)

    def readout_task(self, q, selected=None):
        """The registered task a text-route question is answered through, or None: the one place a question finds its
        task. `selected` (`selected_task`, a request's `"task"`): that task, when q asks its question; otherwise the
        task the question finds under the layout in effect (`TaskStore.lookup`), by its task key first, then by the
        instructions of a dynamic-option task. Raises TaskSelectionError when several tasks ask the question, each with
        a context, and the request names none."""
        if not self.tasks_enabled or self.task_store is None or not self.task_store.by_key:
            return None
        keys = self.question_keys(q)
        if selected is not None and selected["key"] in keys:
            return selected
        for key in keys:
            t = self.task_store.lookup(key)
            if t is not None:
                return t
        return None

    def refuse_context_elsewhere(self, wire, rts, skip=()):
        """Refuse (TaskSelectionError, a 422) a request whose question has no task under the request's layout but a task
        with a context under the other one (`CONTEXT_ELSEWHERE`): the context is the task's instruction, so the request
        is never read without it; the message names the layout to send. `skip`: the indices of questions answered
        through an abstention task, which read no context."""
        store = self.task_store
        if not self.tasks_enabled or store is None or not store.by_key:
            return
        for i, (q, t) in enumerate(zip(wire, rts)):
            if t is not None or i in skip:
                continue
            for key in self.question_keys(q):
                other = next(
                    (
                        x
                        for x in store.of_question(key)
                        if context_sha(x) and store.layout_of(x) not in (None, self.request_layout)
                    ),
                    None,
                )
                if other is not None:
                    raise TaskSelectionError(
                        CONTEXT_ELSEWHERE.format(
                            id=other["id"], layout=store.layout_of(other), request_layout=self.request_layout
                        )
                    )

    def selected_task(self, task_id, route: str = "text"):
        """The task a request names (`"task"`), or None when it names none. Refused (TaskSelectionError, a 422) when
        there is no task of that id, or it does not apply to this request: a text task named by a request with images
        or an image task by one without (`route`), fitted under the other layout than the request's (the request may
        ask for that layout), or under another model or rendering."""
        from decisio.serve.tasks import IMAGE_ROUTE, route_of

        if task_id is None:
            return None
        store = self.task_store
        if not self.tasks_enabled or store is None:
            raise TaskSelectionError('"task": this server applies no registered tasks (--no-tasks)')
        t = store.by_id(task_id)
        if t is None:
            raise TaskSelectionError(f'"task": there is no registered task {task_id!r}')
        if route_of(t) != route:
            if route == IMAGE_ROUTE:
                raise TaskSelectionError(
                    f'"task": {task_id!r} is a text task and this request carries images; a task applies to the '
                    "requests it was registered from: register an image task from examples with images"
                )
            raise TaskSelectionError(
                f'"task": {task_id!r} is an image task and this request carries no images; a task applies to the '
                "requests it was registered from: send the request with its images, or register a text task"
            )
        if route == IMAGE_ROUTE and not same_fingerprint(t["fingerprint"], store.image_fingerprint):
            other = store.layout_of(t)
            if other is not None:
                raise TaskSelectionError(
                    f'"task": {task_id!r} is fitted under the {other} layout and this request is read under the '
                    f'{self.request_layout} one; send the request with "layout": "{other}"'
                )
            raise TaskSelectionError(
                f'"task": {task_id!r} was fitted under another model, rendering or image setting (budget, vision '
                "weights) than this server's; register it again from its examples"
            )
        if route == IMAGE_ROUTE:
            return t
        if not same_fingerprint(t["fingerprint"], store.fingerprint):
            other = store.layout_of(t)
            if other is not None:
                raise TaskSelectionError(
                    f'"task": {task_id!r} is fitted under the {other} layout and this request is read under the '
                    f'{self.request_layout} one; send the request with "layout": "{other}"'
                )
            raise TaskSelectionError(
                f'"task": {task_id!r} was fitted under another model or rendering than this server\'s; register it '
                "again from its examples"
            )
        return t

    def commits(self, q) -> bool:
        """Whether --noul-commit moves question q's answer (a yes/no question on a server with the rule on)."""
        return self.noul_commit and q.type == "noul"

    def commit_band(self, q):
        """(lo, hi) of the --noul-commit band when the rule moves question q's answer, else None: what a fast table's
        confidence is read after (`FT.top_confidence`), as decisio's certified yes/no answers are."""
        return (COMMIT_LO, COMMIT_HI) if self.commits(q) else None

    def stale_certified_task(self, q):
        """(task, reason) for a stored task of this question that has a certificate but is not applied because its
        fingerprint (the model, rendering and layout it was fitted under) is not this request's, or None: its answers
        are plain, so not certified. A task that applies to the server's other layout (`TaskStore.applies`) is a
        layout mismatch, not another stack. A yes/no task fitted under another --noul-rendering, or a choice task
        fitted under the other --describe-options setting for a question the rule changes, has another task key
        (`noul_rendered`, `described`), and the rendering is part of the stack its certificate was made on:
        serving_stack_changed."""
        store = self.task_store
        if not self.tasks_enabled or store is None or not store.by_key:
            return None
        from decisio.serve.tasks import task_key

        for key in self.question_keys(q):
            if store.matches(key):
                return None  # a task of this question applies to this request
            certified = [t for t in store.of_question(key) if t.get("certificate")]
            if certified:
                return certified[0], "layout_mismatch" if store.applies(certified[0]) else "serving_stack_changed"
        if q.type == "choice":
            # a choice question --describe-options changes has another key under the other setting of the rule, which is
            # part of the stack its certificate was made on
            certified = [
                t
                for t in store.of_question(task_key(q, render_text, not self.described(q), None))
                if t.get("certificate")
            ]
            if certified:
                return certified[0], "serving_stack_changed"
        if q.type == "noul":
            own = self.noul_rendered(q)
            for rendering in (None, *NOUL_RENDERINGS[1:]):  # words enters the key as None
                if rendering == own:
                    continue
                certified = [
                    t for t in store.of_question(task_key(q, render_text, False, rendering)) if t.get("certificate")
                ]
                if certified:
                    return certified[0], "serving_stack_changed"
        return None

    @_in_layout
    @_serial
    def register_readout_task(
        self,
        task_id: str,
        examples: list[tuple],
        certify: dict | None = None,
        certify_examples=None,
        *args,
        header_questions=None,
        **kwargs,
    ):
        """`_register_readout_task`, with the task's declared list: `header_questions` (`hq.parse`'s lines, or None).
        Under the header layout every read of the task's questions, its fit, its certificate and its serving alike,
        lists exactly those lines (`hq.for_task`), and the task keeps them; each example's question must be among them
        (HeaderQuestionsRefused names the first that is not). Under the plain layout the list has no effect and is not
        kept, as on a request."""
        declared = header_questions
        if declared is not None:
            exact = [getattr(e, "cache_hit_exact", True) for e in (self.engine, self.image_engine) if e is not None]
            if not all(exact):
                raise hq.HeaderQuestionsRefused(
                    'a task\'s "header_questions" is served on the Mac (--backend mlx) only: on vLLM a certified '
                    "question read on a shared prefix is not bit for bit the read it was certified on. Register the "
                    'task without it, or with "layout": "plain" for the shared prefix (docs/tasks.md, "Make task '
                    'requests fast")'
                )
            for name, rows in (("examples", examples), ("certify.examples", certify_examples or [])):
                hq.check(
                    declared,
                    [(f"{name}[{i}]", self.declared_candidates(q)) for i, (_, q, _) in enumerate(rows)],
                    '"header_questions"',
                )
            if (lay.current() or self.request_layout) != "header":
                declared = None
        with hq.for_task(declared):
            return self._register_readout_task(task_id, examples, certify, certify_examples, *args, **kwargs)

    def declared_candidates(self, q) -> list[str]:
        """The lines question q may be declared as in a `"header_questions"` list: the line the server renders for the
        header, or its own instructions as the engine reads them."""
        return [
            render_text(q.instructions).strip() or DEFAULT_INSTRUCTIONS[q.type],
            self.engine_question(q)[0]["instructions"],
        ]

    def _register_readout_task(
        self,
        task_id: str,
        examples: list[tuple],
        certify: dict | None = None,
        certify_examples=None,
        dynamic_options: dict | None = None,
        fast_table: bool | dict = False,
        learn: dict | None = None,
        context: str | None = None,
        labels: dict | None = None,
        average_error: dict | None = None,
        coverage_examples: list | None = None,
        route: str = "text",
    ):
        """Fit and store a task from labelled examples [(state, wire question, gold)] (decisio.serve.tasks).
        `route="image"`: the examples' states are `ImageInput`s and the task is an image task (`register_image_task`).
        With `certify` (`certify_settings`) the task is also certified on examples held out of the fit:
        `certify_examples` when given, else a deterministic share of `examples` (`certify["holdout"]`); the fit then
        uses the rest only.
        With `fast_table` (true, or `{"kind", "static_model"}`: `FT.parse_request`) the task also gets a classifier on
        a student's features that answers the requests it is sure of without asking the model, kept only if it times at
        least its `min_saving` faster (`FT.MIN_SAVING` by default; decisio.serve.fast_table).
        With `learn` (`FTL.split_request`'s settings) the task's table also learns from its traffic: the examples join
        every refit's fit and give its gold certificate (decisio.serve.fast_table_learn).
        `layout=`: the layout the task is fitted under (`_in_layout`; the server's by default): its reads, its
        fingerprint and its certificate are that layout's, and it applies to the requests of that layout only.
        `labels` (`decisio.serve.labels.parse_settings`'s settings, or None): the task logs its answers and takes labels
        from traffic; nothing is logged without it.
        `context`: the text read before every state of the task (`decisio.serve.tasks.serialise_context`), the
        examples' included, so the task is fitted, certified and timed on what it serves.
        A yes/no task's table is a two-class one whose P(yes) is calibrated on the fit examples by cross-fitting
        (`FT.cross_fit_temperature`); the request's `min_saving` is the saving it must time (`FT.parse_min_saving`).
        Nothing is stored when the request is refused or the certification fails."""
        if self.task_store is None:
            raise ValueError("this server has no task store (--no-tasks)")
        if route == IMAGE_ROUTE:
            refused = [
                name
                for name, given in (
                    ("fast_table", fast_table or learn),
                    ("options", dynamic_options),
                    ("context", context),
                    ("labels", labels or average_error),
                    ("coverage_examples", coverage_examples),
                )
                if given
            ]
            if refused:
                raise ValueError(
                    f"{refused[0]}: not served for an image task (its examples carry images); an image task has "
                    "calibration, the residual head where it applies, and a certificate "
                    '(docs/tasks.md, "Image tasks")'
                )
            return self.register_image_task(task_id, examples, certify, certify_examples)
        fast_table = FT.parse_request(fast_table)
        if learn is not None and not fast_table:
            fast_table = learn["request"]
        if fast_table and certify is None:
            raise ValueError("fast_table: the table is part of the task's certificate; give a certify block")
        self.task_precheck("readout", task_id)
        if dynamic_options is not None and fast_table:
            raise ValueError("fast_table: a task whose options change with every request has no table")
        if dynamic_options is not None:
            return self.register_dynamic_task(
                task_id, examples, certify, certify_examples, dynamic_options, context, labels=labels
            )
        from decisio.serve.task_report import registration_summary
        from decisio.serve.tasks import gold_index, task_key

        pairs = [(e[0], e[1]) for e in [*examples, *(certify_examples or [])]]  # every example this call will read
        ctx = self.context_record(context, examples[0][1], pairs) if examples and context is not None else None
        if context is None:
            self.check_window(None, pairs)  # a state over the window is refused before any example is read
        full = [(q, s, g) for s, q, g in examples]
        cert_ex, split = [], None
        if certify is not None:
            fit_ex, cert_ex, split = self.certification_split(task_id, full, certify, certify_examples)
        else:
            fit_ex = full
        prepared = self.prepare_fast_table(fit_ex, cert_ex, request=fast_table) if fast_table else None

        def score(pairs):
            out = []
            for state, q in pairs:
                eq, _, swapped = self.engine_question(q)
                probs, _ = self.engine.answer(self.read_state(context, state, examples=True), [eq])
                require_finite(probs[0], "a registration example's probability")
                out.append(probs[0][::-1] if swapped else probs[0])
            return out

        def hidden(pairs):
            out = []
            for state, q in pairs:
                lp, h = self.head_read(self.read_state(context, state, examples=True), q)
                require_finite(lp, "a registration example's label log-probability")
                require_finite(h, "a registration example's hidden state")
                out.append((lp, h))
            return out

        def state_means(pairs):
            return [self.state_mean_read(self.read_state(context, state, examples=True), q) for state, q in pairs]

        from decisio.serve.tasks import answer_keys

        q0 = fit_ex[0][0]
        temperature = self.temperature_of(q0.type, None, len(answer_keys(q0)))
        result = self.task_store.register(
            task_id,
            fit_ex,
            score,
            hidden if self.hidden_engine is not None else None,
            key_fn=lambda q: task_key(q, render_text, self.described(q), self.noul_rendered(q)),
            # the calibration is fitted at the temperature the question is served at without a task
            temperature=temperature,
            head_reader=getattr(self.hidden_engine, "reader", None),
            state_fn=state_means,
            head_v2_scope=self.head_v2_scope(),
            n_request=len(full),  # the request's labelled examples, before the held-out split
            large_types=self.large_calibration_types,
            # opted in (decisio.serve.labels): its settings and two new secrets; a task registered again gets new ones
            label_settings=None
            if labels is None
            else LB.label_record(labels if average_error is None else {**labels, "_fdr": average_error}),
            commit=False,
            **({"context": ctx} if ctx else {}),
        )
        task, fitted = result
        supplied = [(q, s, g) for s, q, g in certify_examples] if certify_examples is not None else []
        fitted["label_review"] = self.review_labels(
            task_id, full, supplied, fit_ex, fitted, score, hidden, temperature, state_means
        )
        options = task["options"]
        positions = {id(example): {"list": "examples", "index": i} for i, example in enumerate(full)}
        report = task["registration_report"] = {
            "fit": registration_summary(
                options,
                fitted["labels"],
                (top_index(options, p) for p in fitted["lps"]),
                (positions[id(example)] for example in fit_ex),
            ),
            "held_out": None,
            "label_review": fitted["label_review"],
        }
        if certify is None:
            self.task_store.put(task)
            self.learning.drop(task_id)  # a task registered again without learning keeps no rows
            return result
        reads = None
        if prepared is not None:  # decisio's own reads of the held-out examples, timed one at a time, then the decision
            reads = self.read_certification(task, cert_ex)
            self.decide_fast_table(task, cert_ex, reads, prepared, certify)
        if learn is not None:
            task["learn"] = {
                **learn,
                "alpha": certify["alpha"],
                "delta": certify["delta"],
                **self.learning.new_registration(),
            }
        registered = self.attach_certificate(task, cert_ex, certify, split, reads)  # stored only once it is made
        held_positions = (
            ({"list": "certify.examples", "index": i} for i in range(len(cert_ex)))
            if certify_examples is not None
            else (positions[id(example)] for example in cert_ex)
        )
        report["held_out"] = registration_summary(
            options, (gold_index(q, g) for q, _, g in cert_ex), registered[1], held_positions
        )
        self.prepare_labels_needed(task, fit_ex, cert_ex, certify, registered, coverage_examples)
        previous = self.task_store.snapshot(task["id"])
        self.task_store.put(task, persist=False)  # served from memory for the check below, written once it has run
        self.check_served(task, cert_ex, *registered)
        try:
            self.task_store.persist_task(task)
        except Exception:
            self.task_store.rollback(task["id"], previous)  # not saved: not registered
            raise
        if learn is not None:
            self.learning.start_task(task, labels=self.learning_labels(fit_ex, cert_ex, reads, prepared))
        else:
            self.learning.drop(task_id)
        return task, fitted

    def register_image_task(self, task_id: str, examples: list[tuple], certify=None, certify_examples=None):
        """Fit, gate, certify and store an image task from labelled examples [(ImageInput, wire question, gold)]
        (docs/tasks.md, "Image tasks"). Each example is read alone with its images, as a request with images is read on
        this server (`image_plain`); the calibration is fitted at the image temperature as a text task's is, then kept
        only where the no-harm gate (`decisio.serve.tasks.no_harm_gate`) shows on the fit examples, cross-fitted, that
        it beats the model's own confidence. With `certify`, the certificate is made on held-out examples as a text
        task's is. Nothing is stored when the request is refused or the certification fails."""
        from decisio.readout import calibration as C
        from decisio.serve.task_report import registration_summary
        from decisio.serve.tasks import (
            IMAGE_HEAD_REASON,
            IMAGE_REVIEW_REASON,
            answer_keys,
            example_digest,
            fit_head_v2,
            gate_folds,
            gold_index,
            image_head_v2_reason,
            no_harm_gate,
        )

        store = self.task_store
        if store.image_fingerprint is None:
            raise ValueError(
                f"an image task is served by a base whose own engine reads images ({IMAGE_TASK_BASES}); this server "
                "reads none, or reads them with the --image-model engine, which applies no registered task"
            )
        self.task_precheck("readout", task_id)
        full = [(q, s, g) for s, q, g in examples]
        q0 = full[0][0]
        if q0.type not in ("choice", "noul"):
            raise ValueError(f"an image task asks a choice or yes/no question, not {q0.type}")
        cert_ex, split = [], None
        if certify is not None:
            fit_ex, cert_ex, split = self.certification_split(task_id, full, certify, certify_examples)
        else:
            fit_ex = full
        K = len(answer_keys(q0))
        temperature = self.image_temperature_of(q0.type, None, K)

        plain = []

        def score(pairs):
            plain[:] = [self.image_plain(state, q) for state, q in pairs]
            return list(plain)

        task, fitted = store.register(
            task_id,
            fit_ex,
            score,
            None,
            key_fn=self.image_key,
            temperature=temperature,
            n_request=len(full),
            large_types=self.large_calibration_types,
            head_v2_scope="an image task's residual head is fitted after its no-harm gate",  # replaced below
            fingerprint=store.image_fingerprint,
            commit=False,
        )
        task["route"] = IMAGE_ROUTE
        task["head"] = {**task["head"], "reason": IMAGE_HEAD_REASON}
        lps, labels = fitted["lps"], fitted["labels"]
        n_request = len(full)
        large = C.in_large_scope(self.large_calibration_types, q0.type, K) and n_request >= C.min_examples_for_fit(K)

        def refit(idx):
            sub, ys = [lps[i] for i in idx], [labels[i] for i in idx]
            args = {"fingerprint": store.image_fingerprint, "task_id": task_id, "K": K, "temperature": temperature}
            if large:
                return C.fit_large_prior(sub, ys, n_request=n_request, **args)
            return C.fit_task_prior(sub, ys, **args)

        folds = gate_folds(task_id, [example_digest(s, q) for q, s, _ in fit_ex])
        task["calibration"] = no_harm_gate(task["calibration"], lps, labels, refit, temperature, folds)
        # the residual head, on what the task serves once the gate has decided (its calibration or the model's own
        # confidence): fitted as a text task's is, on the image state's layer mean (docs/tasks.md)
        task["head_v2"], fitted["state_means"] = fit_head_v2(
            q0,
            task["options"],
            labels,
            [(s, q) for q, s, _ in fit_ex],
            plain,
            task["calibration"],
            temperature,
            task["head"],
            n_request,
            lambda pairs: [self.image_state_mean(s, q) for s, q in pairs],
            self.image_head_v2_scope(),
            fingerprint=store.image_fingerprint,
            task_id=task_id,
            reason_fn=image_head_v2_reason,
        )
        fitted["label_review"] = {"reviewed": False, "reason": IMAGE_REVIEW_REASON}
        options = task["options"]
        positions = {id(example): {"list": "examples", "index": i} for i, example in enumerate(full)}
        report = task["registration_report"] = {
            "fit": registration_summary(
                options,
                labels,
                (top_index(options, p) for p in lps),
                (positions[id(example)] for example in fit_ex),
            ),
            "held_out": None,
            "label_review": fitted["label_review"],
        }
        if certify is None:
            store.put(task)
            self.learning.drop(task_id)
            return task, fitted
        registered = self.attach_certificate(task, cert_ex, certify, split)
        held_positions = (
            ({"list": "certify.examples", "index": i} for i in range(len(cert_ex)))
            if certify_examples is not None
            else (positions[id(example)] for example in cert_ex)
        )
        report["held_out"] = registration_summary(
            options, (gold_index(q, g) for q, _, g in cert_ex), registered[1], held_positions
        )
        previous = store.snapshot(task["id"])
        store.put(task, persist=False)  # served from memory for the check below, written once it has run
        self.check_served(task, cert_ex, *registered)
        try:
            store.persist_task(task)
        except Exception:
            store.rollback(task["id"], previous)
            raise
        self.learning.drop(task_id)
        return task, fitted

    def prepare_labels_needed(self, task, fit_ex, cert_ex, settings, registered, coverage_examples):
        """Keep the bootstrap sample and disjointness digests with the monitor baseline."""
        from decisio.serve.tasks import gold_index

        cert = task["certificate"]
        split = cert["split"]
        n_now = split["fit_examples"] + split["certify_examples"]
        target_share = settings["target_share"] or 0.30
        q = cert_ex[0][0]
        if cert["stack"].get("base") != "gemma-4-12b":
            return
        label_record = task.get("labels") or {}
        if (traffic := label_record.get("traffic")) is not None:
            if LB.supports_labels_needed(traffic):
                key = label_record["secret"]["digest_key"]
                task["monitor"]["traffic_forecast_excluded"] = sorted(
                    {LB.hk1(key, LB.state_text(state)) for _, state, _ in (*fit_ex, *cert_ex)}
                )
            return
        if (
            task.get("fast_table")
            or task.get("learn")
            or self.commits(q)
            or self.head_v2_on(task, q)
            or cert["alpha"] not in labels_needed.SUPPORTED_ALPHA["examples"]
            or cert["delta"] != 0.1
            or split["holdout"] != 0.5
            or n_now not in labels_needed.CURRENT_COUNTS
            or len(cert_ex) != n_now // 2
            or target_share not in labels_needed.TARGET_SHARES
            or settings["asked"] > settings["floor"]
        ):
            return
        scores, chosen = registered
        excluded = {coverage_digest(state) for _, state, _ in (*fit_ex, *cert_ex)}
        pairs, digests, seen = [], [], set(excluded)
        for state in coverage_examples or ():
            digest = coverage_digest(state)
            if digest in seen:
                raise ValueError(
                    "coverage_examples: each input must be distinct from the labelled examples and each other"
                )
            seen.add(digest)
            pairs.append((state, q))
            digests.append(digest)
        self.check_window(context_text(task), pairs, what="coverage example")
        coverage = [float(max(row)) for row in self.served_rows(task, pairs)] if pairs else []
        task["monitor"]["labels_needed_sample"] = {
            "alpha": cert["alpha"],
            "target_share": target_share,
            "certificate": cert["id"],
            "scores": scores.tolist(),
            "correct": [int(top) == gold_index(question, gold) for top, (question, _, gold) in zip(chosen, cert_ex)],
            "n_now": n_now,
            "excluded": sorted(excluded),
            "coverage": dict(zip(digests, coverage)),
        }

    def review_labels(self, task_id, full, supplied, fit_ex, fitted, score, hidden, temperature, state_fn=None) -> dict:
        """The registration's label review (decisio.readout.label_review) over every labelled example of the request,
        `examples` then `certify.examples`, in their order: the fit examples' reads are the registration's own, the
        others are read here (their plain readout, and their hidden-state readout when the task can have a head, and
        their state means when the registration could fit a residual head, so the folds follow it)."""
        from decisio.readout import intent_head, label_review
        from decisio.readout.debias import log_probs
        from decisio.serve.tasks import MIN_OPTIONS_FOR_HEAD, answer_keys, gold_index

        everything = [*full, *supplied]
        positions = [{"list": "examples", "index": i} for i in range(len(full))]
        positions += [{"list": "certify.examples", "index": i} for i in range(len(supplied))]
        q0 = everything[0][0]
        if q0.type == "score":
            return {"reviewed": False, "reason": "score questions are not reviewed"}
        if q0.type == "choice" and len(answer_keys(q0)) == 2:
            # measured: on two-option choice tasks too many correct labels were flagged (2.05% against the 2% bar);
            # a yes/no question is reviewed
            return {"reviewed": False, "reason": label_review.TWO_OPTION_REASON}
        base = getattr(getattr(self.engine, "family", None), "key", None)
        if base not in label_review.CHECKED_BASES:
            return {
                "reviewed": False,
                "reason": f"label review is not available on {base or 'this base'}: it runs on Gemma 4 12B only",
            }
        if len(everything) < label_review.MIN_EXAMPLES:
            return label_review.too_few(len(everything))
        options = answer_keys(q0)
        labels = [gold_index(q, g) for q, _, g in everything]
        known = {id(e): i for i, e in enumerate(fit_ex)}
        missing = [e for e in everything if id(e) not in known]
        read = (
            dict(zip(map(id, missing), (log_probs(p) for p in score([(s, q) for q, s, _ in missing]))))
            if missing
            else {}
        )
        lps = [fitted["lps"][known[id(e)]] if id(e) in known else read[id(e)] for e in everything]
        readout = None
        counts = np.bincount(labels, minlength=len(options))
        head_possible = len(options) >= MIN_OPTIONS_FOR_HEAD and counts.min() >= intent_head.MIN_PER_OPTION
        if self.hidden_engine is not None and head_possible:
            have = fitted.get("readout")
            todo = [e for e in everything if have is None or id(e) not in known]
            new = dict(zip(map(id, todo), hidden([(s, q) for q, s, _ in todo]))) if todo else {}
            readout = [have[known[id(e)]] if have is not None and id(e) in known else new[id(e)] for e in everything]
        states = None
        if state_fn is not None and fitted.get("state_means") is not None:  # read: the registration could fit a head
            have = fitted["state_means"]  # the fit examples', read when the head was fitted
            todo = [e for e in everything if have is None or id(e) not in known]
            new = dict(zip(map(id, todo), state_fn([(s, q) for q, s, _ in todo]))) if todo else {}
            states = [have[known[id(e)]] if have is not None and id(e) in known else new[id(e)] for e in everything]
        from decisio.readout.calibration import in_large_scope, min_examples_for_fit

        # the folds are calibrated as the registration is: the request's examples decide the rule (TaskStore.register)
        large = in_large_scope(self.large_calibration_types, q0.type, len(options)) and len(
            full
        ) >= min_examples_for_fit(len(options))
        return label_review.review(
            lps,
            labels,
            options,
            temperature,
            readout,
            task_id,
            positions,
            min_options_for_head=MIN_OPTIONS_FOR_HEAD,
            large=large,
            states=states,
            n_request=len(full),
        )

    def learning_labels(self, fit_ex, cert_ex, reads, prepared) -> dict | None:
        """What a labelled task that learns keeps of its examples for its refits: each student's features of the fit
        and the held-out examples, their gold answers, and the times decisio and the student took on the held-out
        ones."""
        from decisio.serve.tasks import gold_index

        if prepared is None or reads is None:
            return None
        out = {
            "fit_y": np.array([gold_index(q, g) for q, _, g in fit_ex], dtype=np.int16),
            "cert_y": np.array([gold_index(q, g) for q, _, g in cert_ex], dtype=np.int16),
            "cert_ms_decisio": np.asarray(reads["ms"], dtype=np.float32),
            "students": {},
        }
        for c in prepared["candidates"]:
            kind = c["features"]["kind"]
            if c["X_fit"] is None:
                continue
            out["students"][kind] = FTL.feature_id(c["features"])
            out[f"fit_X_{kind}"] = np.asarray(c["X_fit"], dtype=np.float16)
            out[f"cert_X_{kind}"] = np.asarray(c["X_cert"], dtype=np.float16)
            out[f"cert_ms_{kind}"] = np.asarray(c["feature_ms"], dtype=np.float32)
        return out

    @_in_layout
    @_serial
    def register_learning_task(
        self, task_id: str, q, learn: dict, certify_spec: dict | None = None, context: str | None = None
    ) -> dict:
        """Register a task that learns its fast table from traffic, from its question alone: decisio answers it until
        a refit certifies a table on the rows its answers logged (decisio.serve.fast_table_learn). `learn`:
        `FTL.split_request`'s settings; `certify_spec`: alpha and delta of the agreement certificate; `context`: the
        text decisio reads before every state of the task (the table learns on the states alone)."""
        from decisio.serve.tasks import FORMAT as TASK_FORMAT
        from decisio.serve.tasks import answer_keys, dynamic_placeholders, task_key

        if self.task_store is None:
            raise ValueError("this server has no task store (--no-tasks)")
        if q.type not in ("choice", "noul"):
            raise ValueError(
                f"fast_table.learn: choice and yes/no questions only (this one is {q.type}): a score question has no "
                "table"
            )
        spec = dict(certify_spec or {})
        extra = sorted(set(spec) - {"alpha", "delta"})
        if extra:
            raise ValueError(
                f"certify: {extra} do not apply to a learning task, whose certificate is made on its own traffic; "
                "alpha and delta do (it always suspends on an alert, as `suspend_on_alert` does by default)"
            )
        settings = self.certify_settings(spec)
        self.task_precheck("readout", task_id)
        try:
            FT.require_fit()
        except FT.TableUnavailable as e:
            raise ValueError(str(e))
        feats = FT.requested_features(learn["request"])
        missing = []
        for f in feats:
            try:
                FT.load_student(f)
            except FT.TableUnavailable as e:
                if learn["request"]["kind"] != "auto":
                    raise ValueError(str(e))
                missing.append(str(e))
        if len(missing) == len(feats):
            raise ValueError("fast_table: no student can be had: " + "; ".join(missing))
        ctx = self.context_record(context, q)
        calibration, head = dynamic_placeholders(
            "a task that learns its fast table from traffic: nothing is fitted on decisio's readout"
        )
        task = {
            "format": TASK_FORMAT,
            "id": task_id,
            "key": task_key(q, render_text, self.described(q), self.noul_rendered(q)),
            "type": q.type,
            "options": answer_keys(q),
            "fingerprint": self.task_store.fingerprint,
            "calibration": calibration,
            "head": head,
            "head_v2": residual_head.off(
                "a task that learns its fast table from traffic: nothing is fitted on decisio's readout"
            ),
            "n_examples": 0,
            "per_option_min": None,
            "registration_report": {"message": "this task was registered without labelled examples"},
            "learn": {
                **learn,
                "alpha": settings["alpha"],
                "delta": settings["delta"],
                **self.learning.new_registration(),
            },
            **({"context": ctx} if ctx else {}),
        }
        self.task_store.put(task)  # written first: a write that fails registers nothing
        self.learning.start_task(task)
        return task

    def dynamic_examples(self, examples, none_key: str):
        """The examples of a dynamic task, checked: choice questions of one set of instructions, two or more options
        each, an answer that is one of the request's option keys (null: the request's none option). Returns
        [(question, state, gold key)] and the normalised instructions."""
        from decisio.serve.tasks import answer_keys

        out, seen = [], set()
        for n, (state, q, gold) in enumerate(examples):
            if q.type != "choice":
                raise ValueError(f"example {n}: a dynamic-option task is a choice question (this one is {q.type})")
            ins = dynamic.norm(render_text(q.instructions)) if q.instructions is not None else ""
            if not ins:
                raise ValueError(
                    f"example {n}: a dynamic-option task is matched on the question's instructions; give them"
                )
            seen.add(ins)
            keys = answer_keys(q)
            if len(keys) < 2:
                raise ValueError(f"example {n}: a request offers at least two options")
            if gold is None:
                if none_key not in keys:
                    raise ValueError(
                        f"example {n}: answer null means the none option, and this request offers no {none_key!r}"
                    )
                gold = none_key
            out.append((q, state, gold))
        if len(seen) != 1:
            raise ValueError("the examples of a dynamic-option task must share one set of instructions")
        return out, seen.pop()

    def dynamic_example(self, state, q, p_raw, gold, none_key):
        """One example for `dynamic.fit`: the request's texts and decisio's raw and served distributions."""
        from decisio.serve.tasks import gold_index

        _, texts, hashes, none_i = dynamic.question_parts(q.criteria, render_text, none_key)
        gi = gold_index(q, gold)
        served = apply_temperature(p_raw, self.temperature_of(q.type, None, len(p_raw)))
        return {
            "static": dynamic.static_features(dynamic.state_text(state), texts),
            "keys": hashes,
            "p": p_raw,
            "served": served,
            "none_index": none_i,
            "gold": gi,
            "gold_real": gi if gi != none_i else -1,
        }

    def register_dynamic_task(
        self, task_id, examples, certify, certify_examples, opts: dict, context=None, labels: dict | None = None
    ):
        """Fit and store a task whose options change with every request (decisio.serve.dynamic): matched on the
        instructions, certified on its top probability whatever the options, with a re-ranker where cross-validation
        shows a gain. Always certified: the certificate is what a dynamic task adds. Nothing is stored when refused."""
        from decisio.serve.tasks import FORMAT as TASK_FORMAT
        from decisio.serve.tasks import dynamic_placeholders

        if certify is None:
            raise ValueError(
                "options: dynamic needs a certify block ({} for the defaults): a dynamic-option task is certified, and "
                "the certificate is made on held-out examples"
            )
        none_key = opts.get("none_option", dynamic.NONE_KEY)
        full, instructions = self.dynamic_examples(examples, none_key)
        held_pairs = []
        if certify_examples is not None:
            held, held_instructions = self.dynamic_examples(certify_examples, none_key)
            held_pairs = [(st, q) for q, st, _ in held]
            if held_instructions != instructions:
                raise ValueError("certify.examples must carry the same instructions as the examples")
            certify_examples = [(s, q, g) for q, s, g in held]
        fit_ex, cert_ex, split = self.certification_split(task_id, full, certify, certify_examples)
        pairs = [(st, q) for q, st, _ in full] + held_pairs
        ctx = self.context_record(context, full[0][0], pairs) if context is not None else None
        if context is None:
            self.check_window(None, pairs)

        def read(ex):
            out = []
            for q, state, gold in ex:
                eq, _, swapped = self.engine_question(q)
                probs, _ = self.engine.answer(self.read_state(context, state, examples=True), [eq])
                p = np.asarray(probs[0], dtype=np.float64)
                require_finite(p, "a registration example's probability")
                out.append(self.dynamic_example(state, q, p[::-1].copy() if swapped else p, gold, none_key))
            return out

        rec = dynamic.fit(read(fit_ex))
        calibration, head = dynamic_placeholders()
        rec = {
            **rec,
            "none_option": none_key,
            "match": "instructions",
            "instructions_sha256": hashlib.sha256(instructions.encode()).hexdigest(),
        }
        rec["storage"] = (
            "Stored with the task: the re-ranker's weights and a table of hashed option texts from your examples, "
            "two counts each. No request text and no option text is stored."
        )
        task = {
            "format": TASK_FORMAT,
            "id": task_id,
            "key": dynamic.task_key(instructions),
            "type": "choice",
            "options": None,
            "fingerprint": self.task_store.fingerprint,
            "calibration": calibration,
            "head": head,
            "head_v2": residual_head.off("this task's options change with every request (dynamic options)"),
            "dynamic": rec,
            **hq.task_record(),
            "registration_report": {"message": "registration counts require the same labels on every example"},
            "n_examples": len(fit_ex),
            "per_option_min": None,
            **({"context": ctx} if ctx else {}),
            # opted in (decisio.serve.labels): its settings and two new secrets; options are kept as digests only
            **({"labels": LB.label_record(labels)} if labels is not None else {}),
        }
        registered = self.attach_certificate(task, cert_ex, certify, split)  # stored only once it is made
        previous = self.task_store.snapshot(task["id"])
        self.task_store.put(task, persist=False)  # served from memory for the check below, written once it has run
        self.check_served(task, cert_ex, *registered)
        try:
            self.task_store.persist_task(task)
        except Exception:
            self.task_store.rollback(task["id"], previous)  # not saved: not registered
            raise
        return task, {"lps": [], "labels": [], "readout": None}

    # ---- the fast table (decisio.serve.fast_table) -------------------------------------------------------------------

    def prepare_fast_table(self, fit_ex, cert_ex, existing: dict | None = None, request: dict | None = None) -> dict:
        """The table's side of a registration, before the model is asked anything: for each student the request names
        (`FT.parse_request`; `auto`: the static and the encoder), the classifier on the fit examples' features
        (`existing`: a stored table kept as it is, with its own feature function, on a re-certification), and the
        held-out examples featurised and classified one at a time with the time each took, on this host. A student that
        cannot be had is refused, or under `auto` left out and named, unless no student can be had."""
        from decisio.serve.tasks import answer_keys, gold_index

        q0 = (fit_ex or cert_ex)[0][0]
        if q0.type not in ("choice", "noul"):
            raise ValueError("fast_table: choice and yes/no questions only (a score question has no table)")
        noul = q0.type == "noul"
        k = len(answer_keys(q0))
        if existing is not None:
            feats = [FT.record_features(existing)]
            why = FT.cannot_compute(feats[0])
            if why:
                raise ValueError(f"fast_table: the table was {why}")
            # re-certified with its own features, and held to the saving it was kept under
            request = {
                "kind": feats[0]["kind"],
                "existing_table": True,
                "min_saving": FT.record_min_saving(existing),
            }
        else:
            request = request or FT.parse_request(True)
            feats = FT.requested_features(request)
        try:
            FT.require_fit()
        except FT.TableUnavailable as e:
            raise ValueError(str(e))
        usable, unavailable = [], []
        for f in feats:
            try:
                FT.load_student(f)
            except FT.TableUnavailable as e:
                if request["kind"] != "auto":
                    raise ValueError(str(e))
                unavailable.append({"kind": f["kind"], "model": f["model"], "reason": str(e)})
            else:
                usable.append(f)
        if not usable:
            raise ValueError("fast_table: no student can be had: " + "; ".join(u["reason"] for u in unavailable))
        if existing is None and len(fit_ex) < FT.MIN_EXAMPLES:
            raise ValueError(
                f"fast_table: {len(fit_ex)} fit examples, and at least {FT.MIN_EXAMPLES} are needed to fit a table"
            )
        if existing is None and noul:
            yes = sum(1 for q, _, g in fit_ex if gold_index(q, g) == 0)
            if min(yes, len(fit_ex) - yes) < 2:
                raise ValueError(
                    f"fast_table: a yes/no table needs at least two fit examples of each answer ({yes} yes, "
                    f"{len(fit_ex) - yes} no)"
                )
        candidates = []
        for f in usable:
            Xf = None
            if existing is None:
                Xf = FT.featurize(f, [render_text(s) for _, s, _ in fit_ex])
                yf = [gold_index(q, g) for q, _, g in fit_ex]
                rec = FT.fit(Xf, yf, k, features=f)
                if noul:  # its own P(yes), calibrated on the fit examples by cross-fitting, before any held-out label
                    rec["calibration"] = FT.cross_fit_temperature(Xf, yf, rec, reference="gold")
            else:  # kept as fitted, its calibration with it (made on the fit examples, not on the held-out ones)
                rec = {x: v for x, v in existing.items() if x not in (*FAST_TABLE_VOLATILE, "thresholds")}
            rec["min_saving"] = request["min_saving"]
            FT.featurize(f, ["warm"])  # the student is loaded and warm before anything is timed
            P, ms, X, fms = [], [], [], []
            for _, s, _ in cert_ex:
                t0 = time.perf_counter()
                x = FT.featurize(f, [render_text(s)])
                t1 = time.perf_counter()
                P.append(FT.predict(rec, x)[0])
                ms.append((time.perf_counter() - t0) * 1000.0)
                X.append(x[0])
                fms.append((t1 - t0) * 1000.0)
            P = np.stack(P)
            # the examples' features are kept for a task that also learns from traffic (its refits fit on them)
            candidates.append(
                {"features": f, "record": rec, "P": P, "ms": ms, "X_fit": Xf, "X_cert": np.stack(X),
                 "feature_ms": fms}
            )  # fmt: skip
        return {"request": request, "candidates": candidates, "unavailable": unavailable}

    def read_certification(self, t, cert_ex) -> dict:
        """decisio's own distribution for each held-out example, read one at a time with the time each read took:
        `ps` as served (after --noul-commit, for a yes/no question the rule moves) and `before`, before the rule (what
        the confidence monitor of such a task reads)."""
        ps, ms, before = [], [], []
        for q, s, _ in cert_ex:
            t0 = time.perf_counter()
            p = self.served_rows(t, [(s, q)], commit=False)[0]
            ms.append((time.perf_counter() - t0) * 1000.0)
            before.append(p)
            ps.append(commit_noul(p) if self.commits(q) else p)
        return {"ps": ps, "ms": ms, "before": before}

    def fast_table_stack(self, features: dict | None = None) -> dict:
        """This server's timing stack for a table of `features` (`FT.timing_stack`), made once per student."""
        cache = self.__dict__.setdefault("_ft_stacks", {})
        key = None if features is None or features["kind"] == "encoder" else (features["model"], features["revision"])
        if key not in cache:
            cache[key] = FT.timing_stack(self.engine.facts() if hasattr(self.engine, "facts") else {}, features)
        return cache[key]

    def decide_fast_table(self, t, cert_ex, reads, prepared, settings) -> None:
        """Keep a table on task `t` or say why not. For each student prepared, the cascade's thresholds are made on the
        held-out examples (the table's, then decisio's on the requests the table defers) and the timing guard gives its
        expected saving; a student is eligible when a table threshold holds and it saves at least the request's
        `min_saving` of the expected time per request. One student: kept when eligible. `auto`: the eligible one with
        the largest saving, the static one when it is within `FT.STATIC_MARGIN` of it (`FT.choose`); none eligible, no
        table. A yes/no table's confidence is its calibrated P(yes)'s top probability, read after --noul-commit when
        the rule is on, as decisio's certified yes/no answers are."""
        from decisio.serve.tasks import answer_keys, gold_index

        q0 = cert_ex[0][0]
        keys = answer_keys(q0)
        y = np.array([gold_index(q, g) for q, _, g in cert_ex])
        cD = np.array([float(max(p)) for p in reads["ps"]])
        pD = np.array([top_index(keys, p) for p in reads["ps"]])
        alpha, delta = settings["alpha"], settings["delta"]
        request = prepared["request"]
        need = request.get("min_saving", FT.MIN_SAVING)
        tried = []
        for c in prepared["candidates"]:
            P = c["P"]
            cT = FT.top_confidence(P, self.commit_band(q0))
            pT = np.array([top_index(keys, p) for p in P])
            casc = FT.cascade(cT, pT, y, cD, pD, alpha, delta)
            holds = casc["table_threshold"] is not None
            deferred = ~(cT >= casc["table_threshold"]) if holds else np.ones(len(cT), bool)
            guard = FT.timing_guard(c["ms"], reads["ms"], casc["table_share"], need, deferred=deferred)
            stage = FT.table_stage(cT, pT, y, casc["table_threshold"], delta)
            if not holds:
                why = (
                    f"on the {len(y)} held-out examples no confidence threshold keeps the table's wrong answers at "
                    f"{alpha:.0%} or fewer with probability {1 - delta / 2:.0%}"
                )
            elif not guard["kept"]:
                why = (
                    f"it would save {guard['saving']:.0%} of the time per request ({guard['table_ms_mean']} ms for "
                    f"the table on every request, decisio {guard['decisio_ms_mean']} ms on the "
                    f"{1 - casc['table_share']:.0%} it defers), under the {need:.0%} required"
                )
            else:
                why = None
            tried.append(
                {
                    **c,
                    "cT": cT,
                    "pT": pT,
                    "casc": casc,
                    "guard": guard,
                    "holds": holds,
                    "saving": guard["saving"],
                    "kind": c["features"]["kind"],
                    "stage": stage,
                    "why": why,
                }
            )
        auto = request["kind"] == "auto"
        if auto:
            chosen, why_chosen = FT.choose(tried, need)
        else:
            chosen, why_chosen = (0, None) if tried[0]["why"] is None else (None, tried[0]["why"])
        kinds = []
        for i, c in enumerate(tried):
            f, st = c["features"], c["stage"]
            kinds.append(
                {
                    "kind": f["kind"],
                    "model": f["model"],
                    "revision": f["revision"],
                    "long_state": f["long_state"],
                    "table_threshold": c["casc"]["table_threshold"],
                    "table_share": round(st["table_share"], 4),
                    "errors_at_threshold": st["errors"],
                    "error_rate_at_threshold": None if st["error_rate"] is None else round(st["error_rate"], 4),
                    "upper_bound_at_threshold": None if st["upper_bound"] is None else round(st["upper_bound"], 4),
                    "expected_saving": c["guard"]["saving"],
                    "table_ms_mean": c["guard"]["table_ms_mean"],
                    "eligible": c["why"] is None,
                    "chosen": i == chosen,
                    **({"why_not": c["why"]} if c["why"] else {}),
                }
            )
        pick = tried[chosen] if chosen is not None else (None if auto else tried[0])
        report = {
            "requested": True,
            "request": request,
            "kind": tried[chosen]["kind"] if chosen is not None else None,
            "features": tried[chosen]["features"] if chosen is not None else None,
            "guard": pick["guard"] if pick else None,
            "cascade": pick["casc"] if pick else None,
            "kinds": kinds,
            "required": need,
            "rule": (
                f"auto: each kind ({', '.join(c['kind'] + ' ' + c['features']['model'] for c in tried)}) is fitted "
                "on the fit examples, its table threshold is made on the held-out examples, and its table path is "
                "timed on this host, one request at a time, on the held-out examples; the kind kept is the one with "
                f"the largest expected saving that is at least {need:.0%} and whose threshold holds, and the "
                f"static one when its saving is within {FT.STATIC_MARGIN * 100:.0f} points of the other's; when no "
                "kind qualifies there "
                "is no table"
                if auto
                else f"kept when a table threshold holds and the expected time per request falls by at least "
                f"{need:.0%} (the table's time on every request plus decisio's on the share it defers, both "
                "timed on this host, one request at a time, on the held-out examples)"
            ),
        }
        if prepared.get("unavailable"):
            report["unavailable"] = prepared["unavailable"]
        if chosen is None:
            report.update(kept=False, reason=why_chosen)
        else:
            c = tried[chosen]
            report.update(kept=True, reason=None)
            if auto:
                report["why"] = why_chosen
            if c["record"].get("calibration"):  # a yes/no table's P(yes): how it was calibrated
                report["calibration"] = c["record"]["calibration"]
            by_table = c["cT"] >= c["casc"]["table_threshold"]
            disagree = (c["pT"] != pD)[by_table]
            stack = self.fast_table_stack(c["features"])
            rec = dict(c["record"])
            rec["min_saving"] = need
            if q0.type == "noul":  # the --noul-commit band its threshold was made under: served only under the same
                band = self.commit_band(q0)
                rec["commit_band"] = list(band) if band else None
            rec["thresholds"] = c["casc"]
            rec["timing"] = {"stack": stack, "stack_sha256": FT.sha256(stack), "guard": c["guard"]}
            rec["agreement"] = FT.agreement_baseline(disagree, t["id"])
            t["fast_table"] = rec
            reads["P_table"] = c["P"]
        t["fast_table_report"] = report

    def table_runtime(self, t):
        """This replica's state for the task's table; a new record (registered again, imported, or another replica's
        version, say a suspension) starts a new one."""
        ft = t["fast_table"]
        cache = self.__dict__.setdefault("_ft_runtime", {})
        rt = cache.get(t["id"])
        if rt is None or rt.rec is not ft:
            band = (COMMIT_LO, COMMIT_HI) if self.noul_commit else None
            rt = cache[t["id"]] = FT.Runtime(ft, self.fast_table_stack(FT.record_features(ft)), commit_band=band)
        return rt

    def labels_log(self, t, *, activate: bool = True):
        """Task t's label log (decisio.serve.labels.TaskLabels), opened on first use, or None for a task that does
        not ask for labels. A task registered again (new secrets) starts a new log. With activate=False, a reader
        can open the stored log without registering it for background processing."""
        from decisio.serve.fast_table_learn import DirPlace, MemoryPlace

        rec = (t or {}).get("labels")
        if not rec:
            return None
        log = self.labels_logs.get(t["id"])
        if log is None or log.secret != rec["secret"]:
            if self.labels_objects is not None:
                prefix = LB.shared_prefix(FTL.task_digest(t["id"]), rec["secret"]["salt"])
                place = LB.SharedPlace(self.labels_objects, prefix, self.labels_replica, writes=self.labels_writes)
            elif self.labels_root is not None:
                place = DirPlace(self.labels_root / FTL.task_digest(t["id"]) / rec["secret"]["salt"][:12])
            else:
                place = MemoryPlace()
            log = LB.TaskLabels(t["id"], rec["settings"], rec["secret"], place, self.labels_replica,
                                dynamic=bool(t.get("dynamic")))  # fmt: skip
            if not activate:
                return log
            qtype = t.get("type") or "choice"
            stack_now = stack_sha256(self.stack_under(self.task_store.layout_of(t)))[:16] if self.task_store else None
            if rec.get("fdr"):  # the average-error mode: marks per closed window, under this server's stack and readout
                log.fdr = {**rec["fdr"], "qtype": qtype, "stack": stack_now}
                log.fdr_callback_url = (rec["fdr"].get("callback") or {}).get("url")
                log.fdr_temperature = lambda k, qtype=qtype: self.temperature_of(qtype, None, k)
            if rec.get("traffic"):  # certification from traffic labels: under this server's stack and temperature
                log.traffic = {**rec["traffic"], "stack": stack_now}
                log.traffic_temperature = lambda k, qtype=qtype: self.temperature_of(qtype, None, k)
            self.labels_logs[t["id"]] = log
            self._start_labels_flusher()
        return log

    def labels_view(self, t) -> dict | None:
        """A task's labels as its listing shows them: the settings in force (the current epoch's, which a
        `PUT .../labels/settings` changes), what they store, and the registration's own settings; never a secret."""
        log = self.labels_log(t)
        if log is None:
            return None
        if not log.loaded:  # the epochs alone (one small read), never a first full read of the log inside a listing
            try:
                log.read_epochs()
            except Exception:  # the store out of reach: what this replica holds
                pass
        s = log.settings
        return {"settings": s, "stored_fields": LB.stored_fields(s), "epoch": log.epoch["epoch"],
                "registered_settings": t["labels"]["settings"]}  # fmt: skip

    @property
    def labels_location(self) -> str:
        """Where the label logs are kept: `task_store`, `tasks_dir` or `memory`."""
        return "task_store" if self.labels_objects is not None else "tasks_dir" if self.labels_root else "memory"

    def _start_labels_flusher(self) -> None:
        """A daemon thread that, every `LB.FLUSH_EVERY` seconds and off the request path, gives each label log its turn
        (`TaskLabels.tick`: read what other replicas wrote, start a due epoch, write a due segment), and writes every
        buffered row at exit."""
        if getattr(self, "_labels_flusher", None) is not None:
            return
        import atexit

        def loop():
            FTL.lower_priority()
            while True:
                time.sleep(LB.FLUSH_EVERY)
                self.flush_labels()

        self._labels_flusher = threading.Thread(target=loop, name="decisio-labels-flush", daemon=True)
        self._labels_flusher.start()
        atexit.register(self.flush_labels, True)

    def labels_merger(self) -> bool:
        """Whether this server merges the label logs: one server always; on a shared store the holder of the labels
        lease (taken or renewed here, on the labels thread)."""
        if self.labels_objects is None:
            return True
        if self.labels_lease is None:
            return False
        try:
            return self.labels_lease.step()
        except Exception as e:  # the store out of reach: no merge this turn
            logger.warning("labels: could not take or renew the merger's lease: %s", e)
            return False

    def labels_student(self):
        """The static student's embedding function for the typical slice, loaded once on the labels thread and only
        from files already on this server (`local_files_only`: a label setting never downloads a model); None with
        the reason in `labels_student_off` when it is not here."""
        if getattr(self, "_labels_student", None) is None and getattr(self, "labels_student_off", None) is None:
            try:
                enc = FT.StaticEncoder.load(FT.DEFAULT_STATIC_MODEL, local_files_only=True)
                self._labels_student = lambda text: enc.encode([text])[0]
            except Exception as e:  # the table extra not installed, or its files not fetched here
                self.labels_student_off = f"no static student on this server ({type(e).__name__})"
        return getattr(self, "_labels_student", None)

    def flush_labels(self, force: bool = False) -> None:
        merge = self.labels_merger() if self.labels_logs else False
        wants = any(
            log.settings.get("typical_pi_max", 0) > 0
            or (log.settings.get("per_day") and log.settings["shares"]["typical"])
            for log in self.labels_logs.values()
        )
        embed = self.labels_student() if wants else None
        for task_id, log in list(self.labels_logs.items()):
            t = self.task_store.snapshot(task_id) if self.task_store is not None else None
            if t is None or (t.get("labels") or {}).get("secret") != log.secret:
                self.labels_logs.pop(task_id, None)  # removed or registered again (on another replica, too)
                continue
            log.embed = embed
            log.embed_off = None if embed is not None else getattr(self, "labels_student_off", None) or "not loaded"
            cert = t.get("certificate") or {}
            log.cert_threshold = (
                cert.get("threshold") if cert.get("certified", cert.get("threshold") is not None) else None
            )
            log.cert_alpha = cert.get("alpha")
            log.cert_id = cert.get("id")
            log.cert_label_free = False
            tc = log.traffic_in_force() if log.traffic else None
            if tc is not None:  # the traffic-labels certificate replaced it: the label monitor watches that one
                log.cert_id, log.cert_alpha, log.cert_threshold = tc["id"], tc["alpha"], tc["threshold"]
                log.cert_label_free = True
            try:
                log.tick(force, merge=merge)
            except (
                Exception
            ) as e:  # a full disk or a store out of reach must not stop serving; rows wait for the next try
                logger.warning("labels: could not read or write the log of task %s: %s", log.task_id, e)
            else:
                if merge and not force:
                    try:
                        self.refit_calibration(t, log)
                    except Exception as e:  # leave the current fit in place and retry on the next turn
                        logger.warning("labels: calibration refit of task %s: %s", task_id, e)
            if merge:  # the merger delivers the marks callback (one sender for every replica's windows)
                self.deliver_marks(t, log)

    def refit_calibration(self, t, log) -> None:
        """Train on the labels thread, then publish only if this task and the fit's labels still match."""
        from decisio.readout.calibration import C_METHOD, in_large_scope
        from decisio.serve import calibration_refit

        qtype, k = t["type"], len(t["options"])
        store = self.task_store
        if (
            not log.writes
            or not store.applies(t)
            or not t.get("calibration_examples")
            or t.get("learn")
            or t["calibration"].get("method") != C_METHOD
            or not t["calibration"].get("applied")
            or not in_large_scope(self.large_calibration_types, qtype, k)
            or head_applies(t)
            or head_v2_applies(t)
            or self.calibration_stale(t, qtype, k)
        ):
            return
        stack = stack_sha256(self.stack_under(store.layout_of(t)))[:16]
        result = calibration_refit.refit(t, log, stack, self.temperature_of(qtype, None, k))
        if result is None:
            return
        state, prior, fit_ids, inputs = result

        def record_inputs():
            if not log.calibration_rows_current(inputs):
                return False
            if prior is not None:
                log.record_fit_use(f"calibration:{state['last_look']}", fit_ids)
            return True

        store.replace_calibration(t, state, prior, record_inputs)

    # the marks callback: one signed POST per closed window, retried with backoff up to a cap, on the merger
    CALLBACK_BACKOFF = (30, 120, 600, 3600, 6 * 3600)  # seconds before tries 2 to 6
    CALLBACK_PER_TURN = 4  # deliveries started per task per labels turn

    def callback_poster(self):
        from decisio.serve import callbacks as CB

        return getattr(self, "_callback_post", None) or CB.post

    def deliver_marks(self, t, log) -> None:
        """Start the marks callback's due deliveries for one task (on the labels thread; the POSTs run on a small pool
        so a slow receiver never holds the labels thread). A window is tried at once, then after each step of
        `CALLBACK_BACKOFF`; a 2xx is delivered and recorded, and after the last try it is recorded as given up."""
        cb = (((t or {}).get("labels") or {}).get("fdr") or {}).get("callback")
        log.fdr_callback_url = cb["url"] if cb else None
        if not cb or not log.fdr or not log.writes:
            return
        if not hasattr(self, "_callback_state"):
            from concurrent.futures import ThreadPoolExecutor

            self._callback_state: dict[str, dict] = {}
            self._callback_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="decisio-callback")
            self._callback_futures: list = []
        state = self._callback_state.setdefault(t["id"], {})
        log.fdr_retry = state
        now = time.time()
        started = 0
        for w in list(log.fdr_windows):
            i = w["index"]
            if i in log.fdr_deliveries:
                state.pop(i, None)
                continue
            st = state.setdefault(i, {"attempts": 0, "next_try": 0.0})
            if st.get("busy") or now < st["next_try"] or started >= self.CALLBACK_PER_TURN:
                continue
            st["busy"] = True
            started += 1
            self._callback_futures.append(self._callback_pool.submit(self._deliver_window, log, w, dict(cb), st))
        self._callback_futures = [f for f in self._callback_futures if not f.done()]

    def wait_callbacks(self, timeout: float = 30.0) -> None:
        """Wait for the marks callback's deliveries in flight (tests)."""
        from concurrent.futures import wait

        wait(list(getattr(self, "_callback_futures", [])), timeout=timeout)

    def _deliver_window(self, log, w, cb, st) -> None:
        from decisio import __version__
        from decisio.serve import callbacks as CB

        try:
            body = json.dumps(log.fdr_payload(w), sort_keys=True, default=float).encode()
            ts = int(time.time())
            headers = {"X-Decisio-Signature": CB.sign(cb["secret"], ts, body),
                       "X-Decisio-Event": "average_error.window",
                       "Idempotency-Key": f"{log.task_id}/average_error/{w['id']}",
                       "User-Agent": f"decisio/{__version__}"}  # fmt: skip
            status, error = None, None
            try:
                status = self.callback_poster()(cb["url"], body, headers)
                if not 200 <= status < 300:
                    error = f"HTTP {status}" + (" (redirects are not followed)" if 300 <= status < 400 else "")
            except CB.CallbackError as e:
                error = str(e)
            st["attempts"] += 1
            if error is None:
                log.record_fdr_delivery(w["index"], True, st["attempts"], status=status)
            elif st["attempts"] > len(self.CALLBACK_BACKOFF):
                log.record_fdr_delivery(w["index"], False, st["attempts"], status=status, error=error)
            else:
                st["next_try"] = time.time() + self.CALLBACK_BACKOFF[st["attempts"] - 1]
                st["error"] = error
        except Exception as e:  # a log write that failed: the window is tried again at the next turn
            logger.warning("labels: marks callback of task %s window %s: %s", log.task_id, w.get("index"), e)
        finally:
            st["busy"] = False

    def drop_labels(self, task_id: str) -> None:
        """A removed task's label log goes with it: its rows, its labels and its files."""
        log = self.labels_logs.pop(task_id, None)
        if log is not None and hasattr(log.place, "remove_all"):
            try:
                log.place.remove_all()
            except Exception as e:  # the task is gone; what is left on a shared store is the store's gc's
                logger.warning("labels: could not delete the log of task %s: %s", task_id, e)

    def label_answers(self, req, names, wire, rts, answers, plain_of, *, forecast_eligible=False) -> str | None:
        """Log every answered question of a task that asks for labels, and give its answer a request id (and
        `label_requested` when the draw chose it); the first id, or None when no question was logged."""
        from decisio.serve.tasks import answer_keys

        first = None
        text = None
        lang = ((req.model_extra or {}).get("meta") or {}).get("lang")
        for i, name in enumerate(names):
            t = rts[i]
            log = self.labels_log(t) if t is not None else None
            a = answers.get(name)
            if log is None or not isinstance(a, dict):
                continue
            q = wire[i]
            keys = answer_keys(q)
            if "noul" in a:
                p = [float(a["noul"]), 1.0 - float(a["noul"])]
            elif isinstance(a.get("probabilities"), dict):
                p = [float(a["probabilities"][k]) for k in keys]
            else:
                continue
            text = LB.state_text(req.state) if text is None else text
            plain = plain_of.get(i)
            s0 = s0_top = None
            if plain is not None:  # the label-free readout (softmax(log p / T), no task fit): its top and probability
                pf = LB.label_free(plain[0], self.temperature_of(q.type, None, len(keys)))
                s0, s0_top = float(pf.max()), keys[int(pf.argmax())]
            rid = LB.request_id(self.labels_replica)
            add = log.observe(
                rid, name, text=text, keys=keys, served=p,
                lp=None if plain is None else plain[0], h=None if plain is None else plain[1],
                via="model" if plain is not None else "table",
                certified=a.get("certified"), version=t.get("store_version"), certificate=a.get("certificate"),
                s0=s0, s0_top=s0_top,
                forecast_eligible=forecast_eligible and "traffic_forecast_excluded" in (t.get("monitor") or {}),
                stack=stack_sha256(self.stack_under(self.task_store.layout_of(t)))[:16] if self.task_store else None,
                lang=lang if isinstance(lang, str) else None,
                option_texts=[str(v) for v in q.criteria.values()] if t.get("dynamic") else None,
                embed_text=render_text(req.state) if log.embed is not None else None,
            )  # fmt: skip
            a.update(add)
            if add.get("request_id"):  # a replica that does not write logs nothing and gives no id
                first = first or rid
        return first

    def serve_row(self, t, state, q, learn: bool = True):
        """(distribution, via, version) of a certified or learning task's question: for a task with a fast table, the
        table's where it is on and its confidence reaches the table's threshold (the model is not asked), else
        decisio's own read. `via`: None (no table), "table", "deferred", "explored" (the table was sure, decisio
        answered: exploration) or "alone" (the table is off on this replica); a learned table's (`learn_row`) are
        "learn:<kind>". `version`: the learned version that read the request, or None. `learn`: false when the
        request's state was cut, which is neither served by a learned table nor logged.
        The distribution is the one before --noul-commit (the caller applies the rule, and the confidence monitor reads
        the distribution before it); a yes/no table's sureness is read on its confidence after the rule, as its
        threshold was made (`commit_band`)."""
        probe = getattr(self._probe, "on", False)  # a registration's re-read does not count in the table's statistics
        L = self.learning.get(t) if learn and not probe else None
        ft = t.get("fast_table")
        if L is not None and (not ft or L.has_versions()):
            return self.learn_row(t, L, state, q)
        if not ft:
            return self.served_rows(t, [(state, q)], commit=False)[0], None, None
        from decisio.serve.tasks import answer_keys

        band = self.commit_band(q)
        rt = self.table_runtime(t)
        text = render_text(state)
        feats, conf = {}, float("nan")
        explored = False
        # the switchback (FT.Runtime): this question's mode, and its whole time reported when it is answered; a
        # registration's re-read is not counted
        token = None if probe else rt.begin()
        use = rt.uses_table if probe else (token is not None and token[1] == "on")
        t_row = time.perf_counter()
        if use:
            try:
                t0 = time.perf_counter()
                x = FT.featurize(rt.features, [text])
                t1 = time.perf_counter()
                P = FT.predict(ft, x)[0]
                ms = (time.perf_counter() - t0) * 1000.0
            except FT.TableUnavailable as e:
                rt.unavailable(str(e))
            else:
                conf = float(FT.top_confidence(P[None], band)[0])
                feats[rt.features["kind"]] = (x[0], (t1 - t0) * 1000.0, FTL.feature_id(rt.features))
                sure = conf >= ft["thresholds"]["table_threshold"]
                explored = L is not None and L.explore_draw()  # a learning task's exploration: decisio answers
                if sure and not explored:
                    if not probe:
                        rt.table_answered(ms)
                        if rt.sample_due():  # decisio reads this one too, to compare; its answer is not served
                            t2 = time.perf_counter()
                            pD = self.served_rows(t, [(state, q)], commit=False)[0]
                            d_ms = (time.perf_counter() - t2) * 1000.0
                            keys = answer_keys(q)
                            rt.agreement.observe(top_index(keys, pD) != top_index(keys, P))
                            self.check_table_alarm(t, None)
                            if L is not None:
                                L.record(text, feats, pD, top_index(keys, pD), d_ms, FTL.SPOT_CHECK, conf, True)
                        rt.finish(token, (time.perf_counter() - t_row) * 1000.0)
                    return P, "table", None
        active = use
        t0 = time.perf_counter()
        p = self.served_rows(t, [(state, q)], commit=False)[0]
        ms = (time.perf_counter() - t0) * 1000.0
        if L is not None:
            sure = active and conf >= ft["thresholds"]["table_threshold"]
            kind = FTL.EXPLORED if explored else FTL.DEFERRED if active else FTL.NO_TABLE
            L.record(text, feats, p, top_index(answer_keys(q), p), ms, kind, conf, sure)
        if not probe:
            rt.finish(token, (time.perf_counter() - t_row) * 1000.0)
        if explored and active and conf >= ft["thresholds"]["table_threshold"]:
            return p, "explored", None
        return p, ("deferred" if active else "alone"), None

    def learn_row(self, t, L, state, q):
        """(distribution, via, version) of a learning task's question (decisio.serve.fast_table_learn): the learned
        table's answer where a version is live and sure (one in `FT.SAMPLE_EVERY` also read by decisio, a spot check),
        else decisio's; a share `explore` of the requests the table reads goes to decisio anyway. Every request decisio
        reads is logged. A version this replica is still timing (one learned on a shared store) does not answer, and
        some of the requests decisio answers meanwhile time it too. As `serve_row`, the distribution is the one before
        --noul-commit, and a yes/no version's sureness is read on its confidence after the rule (`L.commit_band`)."""
        from decisio.serve.tasks import answer_keys

        keys = answer_keys(q)
        text = render_text(state)
        v = L.serving()
        feats, conf, sure, explored = {}, float("nan"), False, False
        timing, table_ms = (L.timing_due() if v is None else None), None
        if timing is not None:
            try:
                t0 = time.perf_counter()
                x, f_ms, _ = L.table_read(timing, text)
                table_ms = (time.perf_counter() - t0) * 1000.0
            except FT.TableUnavailable as e:
                L.unavailable[timing.kind] = str(e)
            else:
                feats[timing.kind] = (x, f_ms, FTL.feature_id(timing.features))
        if v is not None:
            try:
                x, f_ms, P = L.table_read(v, text)
            except FT.TableUnavailable as e:
                L.unavailable[v.kind] = str(e)
                v = None
            else:
                feats[v.kind] = (x, f_ms, FTL.feature_id(v.features))
                conf = float(FT.top_confidence(P[None], L.commit_band)[0])
                sure = conf >= v.threshold
                L.observe_confidence(v, sure, raw=float(P.max()))  # the guard reads before the rule, too
                if L.serving() is not v:  # this request raised the alarm: decisio answers it
                    v = None
                else:
                    explored = L.explore_draw()
                    if sure and not explored:
                        if L.spot_check_due():  # decisio reads it too; the table's answer is served
                            t0 = time.perf_counter()
                            pD = self.served_rows(t, [(state, q)], commit=False)[0]
                            d_ms = (time.perf_counter() - t0) * 1000.0
                            top = top_index(keys, pD)
                            L.observe_check(v, top != top_index(keys, P))
                            L.record(text, feats, pD, top, d_ms, FTL.SPOT_CHECK, conf, True)
                            return P, "learn:spot_check", v
                        return P, "learn:table", v
        t0 = time.perf_counter()
        p = self.served_rows(t, [(state, q)], commit=False)[0]
        ms = (time.perf_counter() - t0) * 1000.0
        if table_ms is not None:
            L.timed(timing, table_ms, ms)
        top = top_index(keys, p)
        if v is None:
            kind = FTL.NO_TABLE
        elif explored:
            kind = FTL.EXPLORED
            if sure:  # an explored request the table would have answered is a check of the table too
                L.observe_check(v, top != top_index(keys, P))
        else:
            kind = FTL.DEFERRED
        L.record(text, feats, p, top, ms, kind, conf, sure and v is not None)
        return p, f"learn:{FTL.ROW_KINDS[kind]}", v

    def learned_fields(self, v) -> dict:
        """The fields of an answer a learned table gave: certified under its own certificate, of its kind."""
        return {"certified": True, "certificate": v.cert_id, "certificate_kind": v.certificate_kind}

    def check_table_alarm(self, t, m) -> None:
        """Suspend the table when the monitor's confidence alarm or the sampled-agreement alarm fires and the task
        suspends on alerts."""
        rt = self.table_runtime(t)
        if rt.state != "active" or not t["certificate"].get("suspend_on_alert", SUSPEND_ON_ALERT):
            return
        if m is not None and m.conf_alerting:
            why = "the confidences of the answers moved away from the certification examples'"
        elif rt.agreement is not None and rt.agreement.alerting:
            why = "decisio's answers differ from the table's more often than on the certification examples"
        else:
            return
        self.suspend_table(t, why)

    def suspend_table(self, t, reason: str) -> None:
        """Switch the table off for the task: here at once, and for every replica that shares the task store by writing
        the record again with the suspension in it (a new version of the task, which they follow). With `--tasks-dir`,
        or when the write is refused, only this replica."""
        import socket

        ft = t["fast_table"]
        rt = self.table_runtime(t)
        who = socket.gethostname()
        sus = {"reason": reason, "by": who, "certificate": t["certificate"]["id"], "shared": False}
        rt.suspend(f"suspended by {who}: {reason}")
        ft["suspended"] = sus
        logger.warning("task %s: the fast table is suspended: %s", t["id"], reason)
        backend = self.task_store.backend
        # what the record says when it is written: it is shared when the store it goes to is
        sus["shared"] = backend is not None and backend.describe().get("backend") == "object-store"
        try:
            if not self.task_store.persist_if_current(t):
                # a registration or removal replaced this task while it was being suspended: its record is not
                # written again (that would bring back what the other write replaced); the suspension holds here
                sus["shared"] = False
                logger.warning(
                    "task %s: replaced while its table was suspended; the suspension is not written", t["id"]
                )
        except Exception as e:  # serving goes on: the suspension holds on this replica
            sus["shared"] = False
            sus["write_error"] = f"{type(e).__name__}: {e}"
            logger.warning("task %s: the suspension could not be written to the task store: %s", t["id"], e)

    def with_readout_task(self, state, q, eq, p):
        """A text-route question's order-1 distribution as served: its registered task's head or calibration applied to
        the plain readout p (for abstention examples, so a threshold is fitted on what it will decide). Only a task
        without a context applies, as in serving: an abstention question reads no context."""
        t = self.plain_readout_task(q)
        if t is None:
            return apply_temperature(p, self.temperature_of(q.type, None, len(p)))
        if self.head_stale(t):
            return apply_temperature(p, self.temperature_of(q.type, None, len(p)))
        if head_applies(t) and self.hidden_engine is not None:
            from decisio.readout.intent_head import apply_intent_head

            lp, h = self.head_read(state, q)
            return apply_intent_head(lp, h, t["head"], t["options"])
        if t["calibration"].get("applied") and not self.calibration_stale(t, q.type, len(p)):
            from decisio.readout.calibration import apply_task_prior
            from decisio.readout.debias import log_probs

            p = apply_task_prior(log_probs(p), t["calibration"], self.temperature_of(q.type, None, len(p)))
        else:
            p = apply_temperature(p, self.temperature_of(q.type, None, len(p)))
        return self.with_head_v2(t, state, q, p) if self.head_v2_on(t, q) else p

    # ---- certified answers and their monitor (decisio.readout.certify, decisio.serve.monitor, decisio.serve.stack) --

    @staticmethod
    def certify_settings(spec: dict | None) -> dict:
        """The settings of a certification, from the request's `certify` block: alpha (the most wrong answers
        tolerated among the certified ones, default 0.05), delta (the chance allowed that the promise fails, default
        0.1), min_examples (at least this many held-out examples, never fewer than the procedure needs at all) and
        holdout (the share of `examples` held out when no separate list is given, default 0.5) and suspend_on_alert
        (whether the traffic monitor's confidence or unseen-options alert stops the task certifying while it is on,
        default true; false only reports it)."""
        from decisio.readout import certify

        spec = dict(spec or {})
        known = {
            "alpha",
            "delta",
            "min_examples",
            "holdout",
            "examples",
            "suspend_on_alert",
            "target_share",
            "looks",
            "mode",
            "window",
            "callback",
        }
        unknown = sorted(set(spec) - known)
        if unknown:
            raise ValueError(
                f"certify: unknown settings {unknown}; the settings are alpha, delta, min_examples, holdout, examples, "
                "suspend_on_alert, target_share, looks, mode, window, callback"
            )
        mode = spec.get("mode", "certificate")
        if mode not in ("certificate", "average_error"):
            raise ValueError('certify: mode is "certificate" (the default) or "average_error"')
        window = spec.get("window", LB.FDR_WINDOW)
        if isinstance(window, bool) or not isinstance(window, int) or window < 20:
            raise ValueError("certify: window is a number of answers, at least 20 (default 250)")
        callback = spec.get("callback")
        if callback is not None:
            from decisio.serve import callbacks as CB

            if mode != "average_error":
                raise ValueError('certify: callback is for mode "average_error" (the marks of each closed window)')
            if not isinstance(callback, dict) or set(callback) != {"url"}:
                raise ValueError('certify: callback is {"url": "https://..."}')
            try:
                CB.check_url(callback["url"])
            except CB.CallbackError as e:
                raise ValueError(f"certify: {e}") from None
        share = spec.get("target_share")
        if share is not None and (isinstance(share, bool) or not isinstance(share, (int, float)) or not 0 < share <= 1):
            raise ValueError("certify: target_share is the certified share aimed at, a fraction above 0 and at most 1")
        looks = spec.get("looks", list(LB.TRAFFIC_LOOKS))
        ok = isinstance(looks, list) and bool(looks)
        ok = ok and all(isinstance(n, int) and not isinstance(n, bool) and n >= 1 for n in looks)
        if not ok or looks != sorted(set(looks)):
            raise ValueError("certify: looks is a list of increasing labelled-answer counts, as [300] or [200, 400]")
        suspend = spec.get("suspend_on_alert", SUSPEND_ON_ALERT)
        if not isinstance(suspend, bool):
            raise ValueError("certify: suspend_on_alert is true or false")
        try:
            alpha, delta = float(spec.get("alpha", 0.05)), float(spec.get("delta", 0.1))
            holdout = float(spec.get("holdout", 0.5))
            asked = int(spec.get("min_examples") or 0)
        except (TypeError, ValueError) as e:
            raise ValueError(f"certify: {e}")
        if not 0 < alpha < 1 or not 0 < delta < 1:
            raise ValueError("certify: alpha and delta are fractions between 0 and 1 (defaults 0.05 and 0.1)")
        if not 0 < holdout < 1:
            raise ValueError("certify: holdout is a fraction between 0 and 1 (default 0.5)")
        floor = certify.minimum_examples(alpha, delta)
        return {
            "alpha": alpha,
            "delta": delta,
            "holdout": holdout,
            "suspend_on_alert": suspend,
            "min_examples": max(asked, floor),
            "floor": floor,
            "asked": asked,
            "target_share": None if share is None else float(share),
            "looks": list(looks),
            "mode": mode,
            "window": window,
            "callback": None if callback is None else {"url": callback["url"]},
        }

    def certification_split(self, task_id, examples, settings, certify_examples):
        """(fit examples, certification examples, the split's evidence); refuses a certification that cannot be made."""
        from decisio.serve.tasks import example_digest, split_holdout

        q0 = examples[0][0] if examples else None
        if q0 is not None and q0.type == "score":
            raise ValueError(
                "certify: score questions are not certified (an ordinal answer has no single wrong answer)"
            )
        if certify_examples is not None:
            cert_ex = [(q, s, g) for s, q, g in certify_examples]
            fit_ex = examples
            fit_keys = {example_digest(s, q) for q, s, _ in fit_ex}
            overlap = sum(example_digest(s, q) in fit_keys for q, s, _ in cert_ex)
            if overlap:
                raise ValueError(
                    f"certify: {overlap} of the {len(cert_ex)} certification examples are also fit examples (same "
                    "input); certification runs on examples the fit has not seen"
                )
            method = "supplied"
        else:
            fit_i, cert_i = split_holdout(task_id, examples, settings["holdout"])
            fit_ex, cert_ex = [examples[i] for i in fit_i], [examples[i] for i in cert_i]
            method = "holdout"
        if len(cert_ex) < settings["min_examples"]:
            if settings["asked"] > settings["floor"]:
                why = f"you asked for at least {settings['asked']}"
            else:
                why = (
                    f"with alpha {settings['alpha']} and delta {settings['delta']} even a task answered right every "
                    f"time needs {settings['floor']}"
                )
            share = f", {settings['holdout']:g} of {len(examples)}" if method == "holdout" else ""
            raise ValueError(
                f"certify: {len(cert_ex)} held-out labelled examples ({method}{share}), and at least "
                f"{settings['min_examples']} are needed: {why}. Give more examples, or a separate list in "
                "certify.examples (docs/tasks.md says how many a task of a given accuracy needs)"
            )
        split = {
            "method": method,
            "holdout": settings["holdout"] if method == "holdout" else None,
            "fit_examples": len(fit_ex),
            "certify_examples": len(cert_ex),
            "disjoint": True,
            "rule": HOLDOUT_RULE if method == "holdout" else SUPPLIED_RULE,
            "fit_digests": sorted({example_digest(s, q)[:16] for q, s, _ in fit_ex}),
        }
        return fit_ex, cert_ex, split

    def head_read_info(self) -> dict | None:
        """What the hidden reader's last read on this thread said of a task context (`read_info`), or None."""
        read_info = getattr(self.hidden_engine, "read_info", None)
        out = read_info() if callable(read_info) else None
        return out if isinstance(out, dict) else None

    def collect_read(self, info) -> None:
        """Keep an engine read's info for the request being answered (its stages and prompt figures), if one is."""
        infos = getattr(self._reads, "infos", None)
        if infos is not None and isinstance(info, dict):
            infos.append(info)

    @_serial
    @_in_task_list
    def served_rows(self, t, pairs, commit: bool = True) -> list[np.ndarray]:
        """The distribution this server serves for each (state, question), through the task `t`: what a
        certification is made on and an answer is checked against. `commit=False`: a yes/no answer before
        --noul-commit moves it (what the confidence monitor of such a task reads)."""
        from decisio.readout.calibration import apply_task_prior
        from decisio.readout.debias import log_probs
        from decisio.readout.intent_head import apply_intent_head

        if t.get("dynamic"):
            return self.dynamic_rows(t, pairs)
        if t.get("route") == "image":
            return self.image_rows(t, pairs, commit)
        out = []
        head_stale = self.head_stale(t)
        with_head = head_applies(t) and self.hidden_engine is not None and not head_stale
        context = context_text(t)  # read before each state; the states themselves are the requests'
        for state, q in pairs:
            state = self.read_state(context, state, examples=True)
            if with_head:
                # the head's answer comes from the hidden-state read alone, as serving always read it. Registration
                # used to make a plain read first and discard it, but that read ran before the hidden-state one, and on
                # vLLM the hidden-state read then differs slightly from the same read made without it (the card session
                # of 2026-10-16: 154 served above the threshold against 153 certified, whether read one at a time or
                # 16 in flight).
                lp, h = self.head_read(state, q)
                self.collect_read(self.head_read_info())
                if getattr(self._reads, "plain", None) is not None:
                    self._reads.plain.append((np.asarray(lp, dtype=np.float64), h))
                p = apply_intent_head(lp, h, t["head"], t["options"])
                if commit and self.commits(q):
                    p = commit_noul(p)
                out.append(np.asarray(p, dtype=np.float64))
                continue
            eq, _, swapped = self.engine_question(q)
            with self.state_mean_capture(t, q, state):
                probs, info = self.engine.answer(state, [eq])
            self.collect_read(info)
            p = np.asarray(probs[0], dtype=np.float64)
            if swapped:
                p = p[::-1].copy()
            if getattr(self._reads, "plain", None) is not None:
                self._reads.plain.append((log_probs(p), None))  # the log-scores a task's calibration is applied to
            if not head_stale and t["calibration"].get("applied") and not self.calibration_stale(t, q.type, len(p)):
                p = apply_task_prior(log_probs(p), t["calibration"], self.temperature_of(q.type, None, len(p)))
            else:
                p = apply_temperature(p, self.temperature_of(q.type, None, len(p)))
            if self.head_v2_on(t, q):  # the residual head on what the task serves
                p = self.with_head_v2(t, state, q, p, eq=eq)
            if commit and self.commits(q):
                p = commit_noul(p)
            out.append(np.asarray(p, dtype=np.float64))
        return out

    def image_plain(self, inp, q) -> np.ndarray:
        """One image question's plain readout as a request with images reads it on this server (`--images on`): the
        state and its images (`decisio.serve.tasks.ImageInput`) and the one question, in (yes, no) order for a yes/no
        question, before any temperature. What an image task is fitted, certified and served on."""
        eq, _, swapped = self.engine_question(q)
        probs, info = self.engine.answer(inp.state, [eq], None, images=list(inp.images), tag=inp.tag)
        self.collect_read(info)
        p = np.asarray(probs[0], dtype=np.float64)
        require_finite(p, "an image example's probability")
        return p[::-1].copy() if swapped else p

    @_in_task_list
    def image_rows(self, t, pairs, commit: bool = True) -> list[np.ndarray]:
        """`served_rows` of an image task: each (ImageInput, question) read alone with its images, then the task's
        calibration where its no-harm gate applied it, else the image temperature (the model's own confidence), then
        its residual head where it has one."""
        from decisio.readout.calibration import apply_task_prior
        from decisio.readout.debias import log_probs

        out = []
        for inp, q in pairs:
            p = self.image_plain(inp, q)
            if getattr(self._reads, "plain", None) is not None:
                self._reads.plain.append((log_probs(p), None))
            T = self.image_temperature_of(q.type, None, len(p))
            if t["calibration"].get("applied") and not self.calibration_stale(t, q.type, len(p)):
                p = apply_task_prior(log_probs(p), t["calibration"], T)
            else:
                p = apply_temperature(p, T)
            if self.image_head_v2_on(t, q):  # the residual head on what the task serves
                p = self.with_image_head_v2(t, inp, q, p)
            if commit and self.commits(q):
                p = commit_noul(p)
            out.append(np.asarray(p, dtype=np.float64))
        return out

    @_in_task_list
    def dynamic_rows(self, t, pairs) -> list[np.ndarray]:
        """`served_rows` of a dynamic-option task: decisio's own distribution for each (state, question), re-ranked
        where the task's re-ranker was kept. The options are the request's own."""
        from decisio.readout.debias import log_probs

        rec = t["dynamic"]
        none_key = rec.get("none_option", dynamic.NONE_KEY)
        out = []
        for state, q in pairs:
            eq, _, swapped = self.engine_question(q)
            probs, info = self.engine.answer(self.read_state(context_text(t), state, examples=True), [eq])
            self.collect_read(info)
            p = np.asarray(probs[0], dtype=np.float64)
            require_finite(p, "a dynamic task's probability")
            if swapped:
                p = p[::-1].copy()
            if getattr(self._reads, "plain", None) is not None:  # a task that logs labels: its plain readout
                self._reads.plain.append((log_probs(p), None))
            plain = apply_temperature(p, self.temperature_of(q.type, None, len(p)))
            if rec.get("applied"):
                _, texts, hashes, none_i = dynamic.question_parts(q.criteria, render_text, none_key)
                p = dynamic.apply(rec, dynamic.static_features(dynamic.state_text(state), texts), hashes, p, none_i)
            else:
                p = plain
            out.append(np.asarray(p, dtype=np.float64))
        return out

    def stack_under(self, layout: str | None) -> dict:
        """`stack_facts` under `layout` (None: the server's own)."""
        with lay.using(layout):
            return self.stack_facts()

    def flavor_facts(self) -> dict:
        """The flavor's part of the fingerprint under the layout in effect: its layout override is the request's
        layout against the flavor's, not the one the server was started with, so that a certificate made under one
        layout matches it on every server that serves the flavor, whatever that server's own layout. A server serving
        its own layout to every request has the facts it had before requests could choose one."""
        f = flavors.fingerprint_facts(self.flavor)
        overrides = {k: v for k, v in f["overrides"].items() if k != "layout"}
        if self.request_layout != flavors.FLAVOR_LAYOUT:
            overrides["layout"] = self.request_layout
        return {**f, "overrides": dict(sorted(overrides.items()))}

    def stack_facts(self) -> dict:
        """The live serving stack's fingerprint (decisio.serve.stack) under the layout in effect, taken once per layout:
        the rows of the probe, the prompt format and the task fingerprint are that layout's, so a certificate made under
        one layout is served under it on any server that serves it."""
        cache = self.__dict__.setdefault("_stack", {})
        key = self.request_layout
        if key not in cache:
            from importlib.metadata import PackageNotFoundError, version

            from decisio.serve import stack

            try:
                ver = version("decisio")
            except PackageNotFoundError:
                ver = "unknown"
            serving = {
                # the orders a certification reads, not the server's --orders: a request's own orders are compared
                # with it per answer (`orders_changed`), and the server's default does not move the fingerprint
                "orders": CERTIFIED_ORDERS,
                "multi_question": getattr(self.engine, "multi_question", None),
                "pad_policy": getattr(self.engine, "pad_policy", None),
                "hide_index_keys": self.hide_index_keys,
                "desnake_labels": self.desnake_labels,
                "describe_options": self.describe_options,
                "noul_rendering": self.noul_rendering,
                "noul_commit": self.noul_commit,
                "abstention": self.abstention,
                "abstain_option": self.abstain_option,
                "head_engine": self.hidden_engine is not None,
                # the server's think default and procedure, only when on, so that every other server's fingerprint is
                # what it was; a certificate made with thinking off is suspended by a server that thinks, and the
                # other way round (`think_mode_changed`)
                **({"think": self.think_facts()} if self.think else {}),
                # the flavor, only when one is set: a certificate made under another flavor, other overrides or
                # placeholder values is suspended
                **({"flavor": self.flavor_facts()} if self.flavor else {}),
                # the default adapter, only when one is set: a certificate made when requests were answered by the base
                # (or by another adapter) is suspended
                **({"default_adapter": self.default_adapter} if self.default_adapter else {}),
                # the calculator block format shown, only when on: a certificate made on reads with the block is
                # suspended by a server that shows none, and the other way round
                **({"calculator": self.calculator} if self.calculator else {}),
                # the cascade reader, only when on (its tagger's revision and thresholds): a certificate made on reads
                # with the rule reader is suspended by a server that reads with the cascade, and the other way round
                **({"calculator_reader": self.calc_reader.fingerprint()} if self.calc_reader.cascade else {}),
                # batch-invariant kernels, only when on: other kernels, so other numerics; a certificate made without
                # them is suspended
                **({"batch_invariant": True} if self.batch_invariant else {}),
                # and vLLM's batch budget with it: a prompt longer than the budget is prefilled in several steps, which
                # is repeatable under the mode but other arithmetic than one step, so a certificate made under another
                # budget is suspended (only when the mode is on, so every other server's fingerprint is what it was)
                **(
                    {"batch_budget": self.batch_invariant["max_num_batched_tokens"]}
                    if self.batch_invariant and self.batch_invariant.get("max_num_batched_tokens")
                    else {}
                ),
                # emulated precision casts, only when on: other arithmetic in the compiled kernels, so other numerics;
                # a certificate made without them is suspended
                **({"emulate_precision_casts": True} if self.precision_casts else {}),
                # a compile with no timed choices, only when on: other kernels, so other numerics; a certificate made
                # without it is suspended
                **({"deterministic_compile": True} if self.compile_pin else {}),
                # --concurrency, only when batched, so that a serial server's fingerprint is what it was; a certificate
                # made one request at a time is suspended by a batching server, and the other way round
                # (`concurrency_changed`): a batched answer depends on the traffic it was scored with
                **({"concurrency": self.concurrency_facts()} if self.batched else {}),
            }
            cache[key] = stack.stack_facts(
                self.engine,
                decisio_version=ver,
                serving=serving,
                temperatures={
                    "global": self.temperature,
                    **self.temperatures,
                    **({"choice_bands": self.choice_bands} if self.choice_bands else {}),
                    **({"adapters": self.adapter_temperatures} if self.adapter_temperatures else {}),
                },
                task_fingerprint=self.task_store.fingerprint if self.task_store else None,
            )
        return cache[key]

    @property
    def batched(self) -> bool:
        return getattr(self.engine, "concurrency", "serial") == "batched"

    def concurrency_facts(self) -> dict:
        """What identifies how this server batches requests: the mode and the most requests in one engine call."""
        return {"mode": "batched", "max_requests": getattr(self.engine, "batch_max_requests", None)}

    def think_facts(self) -> dict:
        """What identifies how this server thinks: the factor, the budget and the procedure (prefix, suffix, thresholds,
        option limit), the last as a digest."""
        proc = json.dumps(
            [thinking.PREFIX, thinking.SUFFIX, thinking.TAU, thinking.MAX_OPTIONS], sort_keys=True, ensure_ascii=False
        )
        adapters = {n: t["think"] for n, t in self.adapter_temperatures.items() if t.get("think", None)}
        return {
            "factor": self.think_factor,
            "budget": self.think_budget,
            # the types that think, only when a list is set, so that a server without one keeps its fingerprint
            **({"types": self.think_types} if self.think_types is not None else {}),
            "procedure_sha256": hashlib.sha256(proc.encode()).hexdigest()[:16],
            # the temperatures of the answers that thought, only when there are any, so that a server without them keeps
            # its fingerprint; they change what a thinking answer is, so a certificate made under others is suspended
            **(
                {"temperatures": {**self.think_temperatures, **({"adapters": adapters} if adapters else {})}}
                if self.think_temperatures or adapters
                else {}
            ),
        }

    def stack_with_fit(self, t) -> dict:
        """The live stack under the layout the task was fitted under, with the task's fit."""
        s = self.stack_under(self.task_layout(t))
        out = {**s, "calibration": {**s["calibration"], "task_fit": t.get("fit_sha256")}}
        if t.get("route") == "image":  # an image task's certificate is made on the image stack as well
            out["images"] = self.image_task_facts()
            out["calibration"]["image_temperature_scale"] = self.image_temperature_scale
        return out

    def stack_sha(self, t, orders: int = CERTIFIED_ORDERS) -> str:
        """The live stack with the task's fit, hashed; cached per layout and fit. `orders`: the stack's orders taken as
        that number, to compare with a certificate that recorded another (`certificate_stack_changed`)."""
        from decisio.serve import stack

        cache = self.__dict__.setdefault("_stack_sha", {})
        key = (self.task_layout(t), t.get("fit_sha256"), orders, t.get("route"))
        if key not in cache:
            cache[key] = stack.sha256(with_orders(self.stack_with_fit(t), orders))
        return cache[key]

    @staticmethod
    def certificate_stack(cert) -> dict:
        """The serving stack a certificate was made on, as its reads were: one order. A certificate an earlier release
        made on a server started with --orders 2 recorded the server's 2, though certification read one order, so it is
        read as 1; the stored record is not changed."""
        return with_orders(cert["stack"], CERTIFIED_ORDERS)

    def certificate_stack_changed(self, t, cert) -> bool:
        """Whether the live stack differs from the one task `t`'s certificate was made on, orders read as 1: the
        digest a certificate stores was taken over the orders it recorded, so the live stack is hashed under those."""
        return self.stack_sha(t, recorded_orders(cert["stack"])) != cert["stack_sha256"]

    def attach_certificate(self, t, cert_ex, settings, split, reads=None):
        """Certify task `t` (fitted, not yet stored) on the held-out examples [(question, state, gold)] and attach the
        certificate and the monitor's baseline to it. Returns the held-out examples' registered confidences and chosen
        options, for `check_served`. `reads`: decisio's reads of the held-out examples when they were made already (a
        task with a fast table: they were timed); the task's table, when it has one, makes the certificate a cascade
        and what is returned is what the cascade serves."""
        from decisio.readout import certify
        from decisio.serve import monitor
        from decisio.serve.stack import sha256
        from decisio.serve.tasks import CERTIFICATE_FORMAT, answer_keys, fit_digest, gold_index

        t["fit_sha256"] = fit_digest(t)
        # a yes/no task under --noul-commit: the certificate is made on the committed confidences, the ones every
        # answer reports and is marked certified on; the confidence monitor reads them before the rule, which would
        # otherwise fold every answer between 0.20 and 0.80 onto 0.80 and leave no tail to watch. So with reads made
        # already (a fast table's registration or re-certification: `read_certification`) as without them
        pairs = [(s, q) for q, s, _ in cert_ex]
        committing = self.commits(cert_ex[0][0])
        if reads:
            ps, before = reads["ps"], reads["before"] if committing else None
        elif committing:
            before = self.served_rows(t, pairs, commit=False)
            ps = [commit_noul(p) for p in before]
        else:
            ps, before = self.served_rows(t, pairs), None
        dyn = t.get("dynamic")
        keys = answer_keys(cert_ex[0][0])
        # a dynamic task's examples each have their own options: the chosen option indexes the example's own list
        chosen = [top_index(answer_keys(q) if dyn else keys, p) for p, (q, _, _) in zip(ps, cert_ex)]
        gold = np.array([gold_index(q, g) for q, _, g in cert_ex])
        correct = np.array(chosen) == gold
        conf = np.array([float(max(p)) for p in ps])
        cert = certify.certificate(conf, correct, settings["alpha"], settings["delta"])
        served = None
        fast = t.get("fast_table")
        if fast:
            casc = fast["thresholds"]
            P = reads["P_table"]  # a yes/no table's calibrated; its confidence read as `decide_fast_table` read it
            cT, pT = FT.top_confidence(P, self.commit_band(cert_ex[0][0])), np.array([top_index(keys, p) for p in P])
            by_table, certified, chosen_s = FT.served(cT, pT, conf, np.array(chosen), casc)
            conf_s = np.where(by_table, cT, conf)
            thr_s = np.where(
                by_table,
                casc["table_threshold"],
                np.inf if casc["decisio_threshold"] is None else casc["decisio_threshold"],
            )
            alone = {**cert, "summary": self.certificate_summary(cert)}
            cert = FT.certificate(settings["alpha"], settings["delta"], casc, by_table, certified, chosen_s == gold)
            cert["decisio_only"] = alone
            served = (conf_s, [int(c) for c in chosen_s], thr_s)
        stack = self.stack_with_fit(t)
        stack_sha = sha256(stack)
        ident = [t["id"], cert["threshold"], cert["n"], split["fit_digests"], stack_sha, split["method"]]
        if fast:
            ident.append(cert["table_threshold"])
        ident = sha256(ident)[:12]
        cert.update(
            {
                "format": CERTIFICATE_FORMAT,
                "id": f"{t['id']}#{ident}",
                "min_examples": settings["min_examples"],
                "split": split,
                "fit_sha256": t["fit_sha256"],
                "stack": stack,
                "stack_sha256": stack_sha,
                "summary": FT.summary(cert, fast["thresholds"]["table_share"])
                if fast
                else self.certificate_summary(cert),
            }
        )
        cert["suspend_on_alert"] = settings["suspend_on_alert"]
        if not dyn and t.get("type", "choice") == "choice" and not has_catch_all(keys):
            cert["warnings"] = [
                {
                    "code": "no_catch_all_option",
                    "text": "This task has no option for a message that fits none of its labels (such as 'other' or "
                    "'out of scope'), so such a message gets a wrong answer that can be certified. Add one, or rely on "
                    "the traffic monitor, which watches the answer mix and the confidences.",
                }
            ]
            cert["summary"] += " Warning: " + cert["warnings"][0]["text"]
        t["certificate"] = cert
        if dyn:
            none_key = dyn.get("none_option", dynamic.NONE_KEY)
            unseen = [
                dynamic.all_unseen(dyn, dynamic.question_parts(q.criteria, render_text, none_key)[2])
                for q, _, _ in cert_ex
            ]
            t["monitor"] = monitor.dynamic_baseline(conf, unseen, cert["id"])
        elif fast:
            conf_s, chosen_s, thr_s = served
            if committing:  # before the rule: the table's calibrated P(yes) where it answers, decisio's elsewhere
                conf_b = np.array([float(max(p)) for p in before])
                seen = np.where(by_table, P.max(axis=1), conf_b)
                t["monitor"] = monitor.baseline(
                    chosen_s, len(keys), cert["id"], seen, conf_reads=monitor.BEFORE_NOUL_COMMIT
                )
                t["monitor_alone"] = monitor.baseline(
                    chosen, len(keys), cert["id"] + "/alone", conf_b, conf_reads=monitor.BEFORE_NOUL_COMMIT
                )
            else:
                t["monitor"] = monitor.baseline(chosen_s, len(keys), cert["id"], conf_s)
                t["monitor_alone"] = monitor.baseline(chosen, len(keys), cert["id"] + "/alone", conf)
            return conf_s, chosen_s, thr_s
        elif committing:
            t["monitor"] = monitor.baseline(
                chosen,
                len(keys),
                cert["id"],
                np.array([float(max(p)) for p in before]),
                conf_reads=monitor.BEFORE_NOUL_COMMIT,
            )
        else:
            t["monitor"] = monitor.baseline(chosen, len(keys), cert["id"], conf)
        return conf, chosen

    SERVED_CHECK_SHARE, SERVED_CHECK_MIN, SERVED_CHECK_MAX = 0.1, 20, 200

    def check_served(self, t, cert_ex, conf, chosen, thresholds=None) -> None:
        """Re-read a sample of the held-out examples through the serving path (`answer`, one question per request) and
        record how far the confidences it serves are from the ones the certificate was made on: the largest and the
        99th-percentile difference, how many items changed sides of the threshold and how many changed their top
        answer. A certified question is scored by the function that registered it, so on one stack this reads zero;
        a nonzero value is the certificate's exposure, stated in the certificate and its summary. Not made when
        nothing is certified (no answer would carry the promise); the answer-mix monitor does not see these reads."""
        cert = t["certificate"]
        if not cert.get("certified", cert["threshold"] is not None) or not cert_ex:
            return
        import math

        from decisio.serve.tasks import answer_keys

        n = len(cert_ex)
        k = min(n, max(self.SERVED_CHECK_MIN, math.ceil(self.SERVED_CHECK_SHARE * n)), self.SERVED_CHECK_MAX)
        idx = sorted({int(i * n / k) for i in range(k)})
        thr = cert["threshold"]
        if thresholds is None:
            thresholds = np.full(n, thr)  # a fast table's: the threshold of the stage that answered each example
        shifts, crossed, top_changed, applied = [], 0, 0, 0
        self._probe.on = True
        try:
            for i in idx:
                q, state, _ = cert_ex[i]
                # the task named, as a request of a question several tasks ask (each with its context) names it, read
                # in the orders certification reads, whatever the server's --orders: the path a certified answer takes
                if isinstance(state, ImageInput):  # an image task's example: a request with its images
                    out = self.answer(
                        SystemOneRequest(state=state.state, questions={"q": q}, task=t["id"], orders=CERTIFIED_ORDERS),
                        images=list(state.images),
                        image_tag=state.tag,
                    )
                else:
                    out = self.answer(
                        SystemOneRequest(state=state, questions={"q": q}, task=t["id"], orders=CERTIFIED_ORDERS)
                    )
                a = out["answers"]["q"]
                applied += t["id"] in out["_timing"]["tasks"]
                if a["type"] == "noul":
                    p = np.array([a["noul"], 1.0 - a["noul"]])
                else:
                    p = np.array(list(a["probabilities"].values()), dtype=np.float64)
                shifts.append(abs(float(max(p)) - float(conf[i])))
                crossed += (float(max(p)) >= thresholds[i]) != (float(conf[i]) >= thresholds[i])
                top_changed += top_index(answer_keys(q), p) != chosen[i]
        except Exception as e:  # the check never blocks a registration; its failure is recorded
            cert["served_check"] = {"error": f"{type(e).__name__}: {e}"}
            return
        finally:
            self._probe.on = False
        sh = np.asarray(shifts)
        cert["served_check"] = {
            "n": len(idx),
            "task_applied": applied,
            "max_shift": float(sh.max()),
            "p99_shift": float(np.percentile(sh, 99)),
            "crossed_threshold": int(crossed),
            "top_answer_changed": int(top_changed),
            "rule": "every 1/10th held-out example (20 to 200), each as a request of its own, through the serving path",
        }
        if crossed or sh.max() > 0:
            cert["summary"] += (
                f" Re-read through the serving path, {len(idx)} of the held-out examples moved by at most "
                f"{sh.max():.2g} in confidence and {int(crossed)} changed sides of the threshold: served confidences "
                "can differ from the ones this certificate was made on."
            )

    @staticmethod
    def certificate_summary(c: dict) -> str:
        """The certificate in words: what is certified and the promise, or that nothing is."""
        if c["threshold"] is None:
            return (
                f"Nothing is certified: on the {c['n']} held-out examples no confidence threshold keeps the wrong "
                f"answers above it at {c['alpha']:.0%} or fewer with probability {1 - c['delta']:.0%}. "
                "The task works as before, and every answer carries certified: false. "
                f"(Without the bound, {c['empirical_share_at_alpha']:.0%} of the examples would have met "
                f"{c['alpha']:.0%} on these examples themselves; that is not a promise.)"
            )
        return (
            f"Answers whose top probability is at least {c['threshold']:.4f} are certified: on the {c['n']} held-out "
            f"examples that is {c['certified_share']:.0%} of the answers, {c['errors_at_threshold']} of "
            f"{c['certified_n']} wrong. With probability at least {1 - c['delta']:.0%} over the draw of such examples, "
            f"at most {c['alpha']:.0%} of the certified answers are wrong, for traffic like them and on this "
            "serving stack."
        )

    @_serial
    def recertify_task(self, task_id: str, examples: list[tuple], spec: dict | None):
        """Make the certificate of a stored task again, under this server's stack, on new labelled examples (the fit is
        kept; the examples must not share an input with the fit's). Read under the layout the task was fitted under."""
        store = self.task_store
        t = next((x for x in (store.by_key.values() if store else []) if x["id"] == task_id), None)
        if t is None:
            raise KeyError(task_id)
        with lay.using(self.task_layout(t)):
            return self._recertify(t, examples, spec)

    def _recertify(self, t, examples: list[tuple], spec: dict | None):
        store, task_id = self.task_store, t["id"]
        self.task_precheck("readout", task_id)
        if not t.get("certificate"):
            raise ValueError(
                f"task {task_id!r} was registered without certification: register it again with a certify block"
            )
        if note := self.calibration_note(t) or self.head_note(t):  # a stale fit: a certificate on it would not serve
            raise ValueError(f"task {task_id!r}: {note['why']}; {note['register_again']}")
        from decisio.readout import certify
        from decisio.serve.tasks import example_digest

        old = t["certificate"]
        # min_examples is carried over only if the original call set it: a stored value above what the old alpha and
        # delta need can only have been asked for; a value at that floor was derived, and the new alpha and delta
        # derive their own (a looser target needs fewer examples than the 59 of the defaults)
        asked_before = old.get("min_examples") or 0
        if asked_before <= certify.minimum_examples(old["alpha"], old["delta"]):
            asked_before = None
        spec = {
            **{k: old[k] for k in ("alpha", "delta")},
            "min_examples": asked_before,
            "suspend_on_alert": old.get("suspend_on_alert", SUSPEND_ON_ALERT),
            **(spec or {}),
        }
        settings = self.certify_settings(spec)
        if t.get("route") != IMAGE_ROUTE:  # an image task's examples are read with their images, no window check
            self.check_window(context_text(t), [(s, q) for s, q, _ in examples])  # before any example is read
        cert_ex = [(q, s, g) for s, q, g in examples]
        if t.get("dynamic"):  # answer null is the request's none option
            cert_ex, _ = self.dynamic_examples(examples, t["dynamic"].get("none_option", dynamic.NONE_KEY))
        fit_digests = set(old["split"]["fit_digests"])
        overlap = sum(example_digest(s, q)[:16] in fit_digests for q, s, _ in cert_ex)
        if overlap:
            raise ValueError(
                f"certify: {overlap} of the {len(cert_ex)} examples share an input with the fit; use new examples"
            )
        if len(cert_ex) < settings["min_examples"]:
            raise ValueError(
                f"certify: {len(cert_ex)} labelled examples, and at least {settings['min_examples']} are needed "
                f"for alpha {settings['alpha']} and delta {settings['delta']}"
            )
        split = {
            **old["split"],
            "method": "supplied",
            "holdout": None,
            "certify_examples": len(cert_ex),
            "disjoint": True,
            "rule": "re-certified on new examples that share no input with the fit",
        }
        new = {
            k: v
            for k, v in t.items()
            if k not in ("certificate", "monitor", "monitor_alone", "fast_table", "fast_table_report")
        }
        reads = None
        if t.get("fast_table"):  # the table is kept as fitted; its thresholds and its timing are made again
            prepared = self.prepare_fast_table([], cert_ex, existing=t["fast_table"])
            reads = self.read_certification(new, cert_ex)
            self.decide_fast_table(new, cert_ex, reads, prepared, settings)
        registered = self.attach_certificate(new, cert_ex, settings, split, reads)
        store.stage_recertification(t, new)
        try:
            self.check_served(new, cert_ex, *registered)
            store.persist_task(new)
        except Exception:
            store.rollback(new["id"], t)  # not saved: the previous certificate stays
            raise
        finally:
            store.finish_recertification(new["id"])
        return new

    def certified_fields(
        self,
        t,
        q,
        keys,
        p,
        chosen: int,
        shared: bool = False,
        via: str | None = None,
        before=None,
        traffic=None,
        forecast_state=None,
    ) -> dict:
        """The fields an answer of a certified task carries: whether it is certified, the certificate (of kind gold:
        made on labelled examples), and why not. `via`, for a task with a fast table: "table" (the table answered),
        "deferred" (the table was on and deferred) or "alone" (the table is off, decisio answered, under the
        certificate decisio's own reads make). For a task that also learns: "explored" (decisio answered a request the
        table was sure of) and a learned table's "learn:deferred" and "learn:explored" are decisio's answers under its
        own certificate, not observed by the answer-mix monitor (the requests a table leaves are not drawn like the
        traffic its baseline was made on); "learn:no_table" is "alone". `before`: a yes/no answer's distribution before
        --noul-commit moved it, for the confidence monitor. `traffic`: the answer's fields under the traffic-labels
        certificate in force (`traffic_fields`), which then decides in place of the certificate from examples (it
        replaced it at its first look)."""
        cert = t["certificate"]
        if traffic is not None:  # decided in the answer loop, which served the label-free readout when certified
            return traffic
        observe = via not in ("explored", "learn:deferred", "learn:explored")
        if via in ("explored", "learn:deferred", "learn:explored", "learn:no_table") and "decisio_only" not in cert:
            via = None  # no cascade: decisio's certificate is the task's
        if via in ("alone", "explored", "learn:deferred", "learn:explored", "learn:no_table"):
            thr, monitors = cert["decisio_only"]["threshold"], self.task_store.monitors_alone
        else:
            thr = cert["table_threshold"] if via == "table" else cert["threshold"]
            monitors = self.task_store.monitors
        if self.certificate_stack_changed(t, cert):
            from decisio.serve import stack

            # a stack that differs only in how the server thinks is its own reason: a task certified one-pass is not
            # served as certified by a server that thinks, and the other way round; the same for how it batches
            diff = set(stack.differences(self.certificate_stack(cert), self.stack_with_fit(t)))
            if all(d == "serving.think" or d.startswith("serving.think.") for d in diff):
                reason = "think_mode_changed"
            elif diff <= {"serving.concurrency"} | {f"serving.concurrency.{k}" for k in ("mode", "max_requests")}:
                reason = "concurrency_changed"
            else:
                reason = "serving_stack_changed"
        elif thr is None:
            reason = "nothing_certified"
        elif float(max(p)) >= thr:
            reason = None
        else:
            reason = "below_threshold"
        m = monitors.get(t["id"])
        if (
            m is not None
            and m.base is t.get("monitor")
            and m.forecast_pending
            and forecast_state is not None
            and not shared
            and not getattr(self._probe, "on", False)
            and reason in (None, "below_threshold", "nothing_certified")
        ):
            m.observe_forecast(coverage_digest(forecast_state), float(max(p)))
        if (
            reason is None
            and m is not None
            and (m.conf_alerting or m.unseen_alerting)
            and cert.get("suspend_on_alert", SUSPEND_ON_ALERT)
        ):
            reason = "traffic_changed"  # the promise is for traffic like the examples, and the monitor says it is not
        if reason is None and cert.get("suspend_on_alert", SUSPEND_ON_ALERT) and self.label_drift_alerting(t, cert):
            reason = "label_drift"  # the labels of certified answers say the certified error rose above alpha
        if m is not None and observe and not getattr(self._probe, "on", False):
            extra = {"shared": True} if shared else {}
            if t.get("dynamic"):
                none_key = t["dynamic"].get("none_option", dynamic.NONE_KEY)
                extra["unseen"] = dynamic.all_unseen(
                    t["dynamic"], dynamic.question_parts(q.criteria, render_text, none_key)[2]
                )
            # a yes/no task certified under --noul-commit watches the confidence before the rule (`attach_certificate`);
            # a record made before that watches the committed one, as its baseline was read
            seen = before if before is not None and m.reads_before_noul_commit else p
            m.observe(chosen, reason is None, float(max(seen)), **extra)
            if via in ("table", "deferred"):
                self.check_table_alarm(t, m)
        out = {"certified": reason is None, "certificate": cert["id"], "certificate_kind": "gold"}
        if reason is not None:
            out["certified_reason"] = reason
        return out

    def traffic_certificate(self, t) -> dict | None:
        """The traffic-labels certificate in force for task t (decisio.serve.labels, `TaskLabels.traffic_in_force`), or
        None: before its first look, or for a task that does not certify from traffic labels."""
        rec = (t or {}).get("labels") or {}
        if not rec.get("traffic"):
            return None
        log = self.labels_log(t)
        return log.traffic_in_force() if log is not None else None

    def traffic_fields(self, t, cert, traffic) -> dict:
        """An answer's certificate fields under certification from traffic labels: certified when its label-free
        score reaches the certificate's threshold, the stack is the certificate's, and no monitor suspends."""
        tc, s0 = traffic
        if (
            tc.get("stack") is not None
            and tc["stack"] != stack_sha256(self.stack_under(self.task_store.layout_of(t)))[:16]
        ):
            reason = "serving_stack_changed"
        elif tc.get("threshold") is None:
            reason = tc.get("reason") or "nothing_certified"
        elif s0 is None:
            reason = "no_label_free_score"  # answered without a plain readout (a fast table's answer)
        elif s0 >= tc["threshold"]:
            reason = None
        else:
            reason = "below_threshold"
        m = self.task_store.monitors.get(t["id"])
        if reason is None and m is not None and m.conf_alerting and cert.get("suspend_on_alert", SUSPEND_ON_ALERT):
            reason = "traffic_changed"
        if reason is None and cert.get("suspend_on_alert", SUSPEND_ON_ALERT) and self.label_drift_alerting(t, tc):
            reason = "label_drift"
        # the same promise as the certificate from examples, so the same kind; the record's procedure names the route
        out = {"certified": reason is None, "certificate": tc["id"], "certificate_kind": "gold"}
        if reason is not None:
            out["certified_reason"] = reason
        return out

    def label_drift_alerting(self, t, cert) -> bool:
        """Whether the task's label monitor (decisio.serve.labels, `TaskLabels.drift`) alerts for this certificate:
        its last reading on the labels thread, so the answer path only reads a flag."""
        log = self.labels_logs.get(t["id"])
        d = log.drift_state if log is not None else None
        return bool(d and d["alerting"] and d["certificate"] == cert.get("id"))

    def task_status(self, t) -> dict | None:
        """The state of a certified task: ok, traffic_changed (the answer-mix alert) or suspended (the stack
        changed)."""
        cert = t.get("certificate")
        if not cert:
            return None
        from decisio.serve import stack

        if self.certificate_stack_changed(t, cert):
            out = {
                "state": "suspended",
                "text": "suspended: serving stack changed",
                "changed": stack.differences(self.certificate_stack(cert), self.stack_with_fit(t)),
                "recertify": f"POST /v1/tasks/{t['id']}/certify with new labelled examples",
            }
            if t.get("fast_table"):  # what this replica does with the table, which can be off for its own reason
                out["fast_table"] = self.table_runtime(t).facts()
            return out
        rt = self.table_runtime(t) if t.get("fast_table") else None
        m = (self.task_store.monitors_alone if rt is not None and not rt.uses_table else self.task_store.monitors).get(
            t["id"]
        )
        f = m.facts() if m is not None else None
        state = f["state"] if f else "ok"
        if state == "traffic_changed":
            what = " and ".join(
                {
                    "answer_mix": "the mix of chosen options",
                    "confidence": "the confidences",
                    "unseen_options": "the share of requests whose options the examples never contained",
                }[x]
                for x in f["signals"]
            )
            if cert.get("suspend_on_alert", SUSPEND_ON_ALERT) and (
                "confidence" in f["signals"] or "unseen_options" in f["signals"]
            ):
                text = (
                    f"traffic changed: {what} moved away from the certification examples'; certification is "
                    "suspended (every answer is certified: false) until the alert clears"
                )
            else:
                text = (
                    f"traffic changed: {what} moved away from the certification examples' (the certificate is not "
                    "suspended; this alert says the traffic is not like the examples)"
                )
        else:
            text = "ok"
        log = self.labels_logs.get(t["id"])
        drift = log.drift_state if log is not None else None
        if drift and drift["certificate"] == cert.get("id") and drift["alerting"]:
            if cert.get("suspend_on_alert", SUSPEND_ON_ALERT):
                state = "label_drift"
                text = (
                    "label drift: the labels of certified answers say their error rose above the certificate's alpha; "
                    "certification is suspended (every answer is certified: false) until the monitor clears"
                )
            else:
                text = "label drift: the labels of certified answers say their error rose above alpha (not suspended)"
        if f and self.batched:  # which reads the monitor counts on a batched server
            f = {**f, "concurrency": "batched: answers scored in a shared engine call are not observed"}
        out = {
            "state": state,
            "text": text,
            **({"monitor": f} if f else {}),
            **({"label_monitor": drift} if drift else {}),
            **({"traffic_certification": tcs} if (tcs := log.traffic_status() if log is not None else None) else {}),
        }
        if rt is not None:
            out["fast_table"] = rt.facts()  # this replica's: each replica says for itself whether it uses the table
        elif t.get("fast_table_report"):
            out["fast_table"] = {"state": "off", "uses_table": False, "reason": t["fast_table_report"]["reason"]}
        return out

    def labels_needed_status(self, task, state):
        """Forecast availability for the certificate route used by this task."""
        cert = task["certificate"]
        traffic = (task.get("labels") or {}).get("traffic")
        route, alpha = ("traffic", traffic["alpha"]) if traffic else ("examples", cert["alpha"])
        out = {"route": route, "alpha": alpha}
        if task.get("route") == IMAGE_ROUTE:
            reason = (
                "No estimate is available for an image task: the estimate of how many labels a task needs was measured "
                "on text tasks only."
            )
            return {**out, "status": "unavailable", "reason": reason}
        if alpha not in labels_needed.SUPPORTED_ALPHA[route]:
            reason = "No estimate is available at this error level for this certification route."
        elif state != "ok":
            reason = "No estimate is available while certification shows an alert or suspension."
        elif traffic and (excluded := (task.get("monitor") or {}).get("traffic_forecast_excluded")) is not None:
            log = self.labels_logs.get(task["id"])
            if log is not None and log.secret == task["labels"]["secret"]:
                return {**out, **log.labels_needed_status(excluded)}
            reason = "No estimate is available yet. It needs answered requests and certification-region labels."
        elif (
            not traffic
            and (monitor := self.task_store.monitors.get(task["id"])) is not None
            and (monitor.base is task.get("monitor") and monitor.forecast_sample)
        ):
            return {**out, **monitor.labels_needed_status()}
        else:
            reason = "No estimate is available for this task's model or certification settings."
        return {**out, "status": "unavailable", "reason": reason}

    def full_status(self, t) -> dict | None:
        """A task's status as the routes report it: `task_status` for a certified task, and for a task that learns its
        fast table from traffic the learning's facts under `fast_table` (a labelled table's own facts, when the task
        has one, under `fast_table.labelled_table`)."""
        st = self.task_status(t)
        if st is not None:
            st["labels_needed"] = self.labels_needed_status(t, st["state"])
        L = self.learning.get(t)
        if L is None:
            return st
        if st is None:
            st = {
                "state": "ok",
                "text": "learning from traffic: decisio's answers carry no certificate (the task has no labelled "
                "examples); a learned table's answers carry its agreement certificate",
            }
        else:
            st = dict(st)
        facts = L.facts()
        own = st.pop("fast_table", None)
        if own is not None:
            facts["labelled_table"] = own
        st["fast_table"] = facts
        return st

    def rollback_table(self, task_id: str, version: int) -> dict:
        """Serve a kept version of a learning task's table again (`POST /v1/tasks/{id}/fast_table/rollback`)."""
        store = self.task_store
        t = next((x for x in (store.by_key.values() if store else []) if x["id"] == task_id), None)
        if t is None:
            raise KeyError(task_id)
        L = self.learning.get(t)
        if L is None:
            raise ValueError(f"task {task_id!r} does not learn its fast table from traffic: there are no versions")
        L.rollback(version)
        return t

    def metrics_text(self, task_labels=True) -> str:
        """Per certified task, in Prometheus text format: its state, answers, certified answers and the answer-mix
        distance."""
        rows = []
        for t in list(self.task_store.by_key.values()) if self.task_store and task_labels else []:
            st = self.task_status(t)
            if st is None:
                continue
            tid = str(t["id"]).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
            f = st.get("monitor") or {}
            for s in ("ok", "traffic_changed", "suspended"):
                rows.append(("decisio_task_state", f'task="{tid}",state="{s}"', int(st["state"] == s)))
            rows += [
                ("decisio_task_answers_total", f'task="{tid}"', f.get("answers", 0)),
                ("decisio_task_certified_answers_total", f'task="{tid}"', f.get("certified_answers", 0)),
                ("decisio_task_mix_alerts_total", f'task="{tid}"', f.get("alerts", 0)),
                ("decisio_task_window_answers", f'task="{tid}"', f.get("window_answers", 0)),
                ("decisio_task_mix_line", f'task="{tid}"', f.get("line", 0.0)),
            ]
            if f.get("distance") is not None:
                rows.append(("decisio_task_mix_distance", f'task="{tid}"', f["distance"]))
            if f.get("confidence"):
                rows += [
                    ("decisio_task_confidence_statistic", f'task="{tid}"', f["confidence"]["statistic"]),
                    ("decisio_task_confidence_limit", f'task="{tid}"', f["confidence"]["limit"]),
                    ("decisio_task_confidence_alerts_total", f'task="{tid}"', f["confidence"]["alerts"]),
                ]
        helps = {
            "decisio_task_state": ("gauge", "Current certified task state"),
            "decisio_task_answers_total": ("counter", "Monitored task answers"),
            "decisio_task_certified_answers_total": ("counter", "Monitored certified task answers"),
            "decisio_task_mix_alerts_total": ("counter", "Answer mix alerts"),
            "decisio_task_window_answers": ("gauge", "Answers in the current mix window"),
            "decisio_task_mix_line": ("gauge", "Answer mix alert threshold"),
            "decisio_task_mix_distance": ("gauge", "Answer mix total variation distance"),
            "decisio_task_confidence_statistic": ("gauge", "Confidence drift statistic"),
            "decisio_task_confidence_limit": ("gauge", "Confidence drift alert threshold"),
            "decisio_task_confidence_alerts_total": ("counter", "Confidence drift alerts"),
        }
        out = []
        for name, (kind, description) in helps.items():
            samples = [f"{name}{{{labels}}} {value}" for metric, labels, value in rows if metric == name]
            if samples:
                out += [f"# HELP {name} {description}", f"# TYPE {name} {kind}", *samples]
        metrics = getattr(self.task_backend, "metrics", None)
        if metrics is not None:  # a shared store: is it reachable, how stale is this replica (per replica, as the rest)
            out += metrics()
        return "\n".join(out) + ("\n" if out else "")

    # ---- per-task abstention -------------------------------------------------------------------------------------

    def task_for(self, q, imajev_ext: bool, route: str = "text") -> dict | None:
        """The abstention task question q finds, on the route of its request (`image`: a request with images read by
        this server's own engine, whose tasks were fitted on image examples; `text`: any other request): the exact
        option set or the imajev extension first, then the key set."""
        if not self.abstention or not self.tasks:
            return None
        fp = option_set(q, self.described(q)) if q.type == "choice" else None
        kp = option_keys(q) if q.type == "choice" else None
        for t in self.tasks.values():  # the exact option set first, then the imajev extension
            if not self.abstention_applies(t) or abstention_route(t) != route:
                continue
            m = t["match"]
            if (m.get("option_set") and m["option_set"] == fp) or (m.get("imajev_extension") and imajev_ext):
                return t
        for t in self.tasks.values():  # then the key set alone: the most general match, so the last
            if not self.abstention_applies(t) or abstention_route(t) != route:
                continue
            if kp is not None and t["match"].get("option_keys") == kp:
                return t
        return None

    def abstention_plan(self, q, keys: list[str], imajev_ext: bool, route: str = "text"):
        """(abstain index, config, appended, append text) for a question whose task has an abstain option, else None.
        A declared option is the customer's own key; an appended one is served only with imajev's extension (a plain
        TypeSafe answer has no key for it) and only when the task's threshold was accepted (otherwise the question is
        served exactly as without the feature)."""
        t = self.task_for(q, imajev_ext, route)
        if t is None:
            return None
        opt, cfg = t["option"], t.get("config") or {}
        if opt.get("key") is not None:
            return (keys.index(opt["key"]), cfg, False, None) if opt["key"] in keys and q.type == "choice" else None
        if opt.get("append") and imajev_ext and cfg.get("applied"):
            n = 3 if q.type == "noul" else len(keys) + 1
            return (n - 1, cfg, True, opt["append"])
        return None

    def abstention_answer(self, q, keys: list[str], p, plan, imajev_ext: bool) -> dict:
        """The answer under the task's decision: `choice` (or imajev's `abstained`) follows the threshold; the
        probabilities are reported unchanged."""
        from decisio.serve.abstention import decide

        idx, cfg, appended, _ = plan
        abstain, best = decide(p, idx, cfg, keys=keys)
        if appended:
            return abstain_answer(q, keys, p, abstained=abstain)
        out = to_answer(q, keys, p)
        c = idx if abstain else best
        k = len(p)
        out["choice"] = keys[c]
        out["confidence"] = float(max(0.0, (p[c] - 1.0 / k) / (1.0 - 1.0 / k))) if k > 1 else 1.0
        if imajev_ext:
            out.update(unknown_probability=float(p[idx]), abstained=bool(abstain))
        return out

    def score_example(self, req: SystemOneRequest, images, option: dict, imajev_ext: bool, tag: str | None = None):
        """One labelled example of a task, scored exactly as served: (p with the abstain option, its index, keys with
        it, the plain behaviour's distribution and keys). Declared option: one scoring, plain is the argmax over the
        customer's options. Appended option: scored with and without it (plain is the question without it)."""
        if len(req.questions) != 1:
            raise ValueError("an abstention example carries exactly one question")
        ((name, q),) = req.questions.items()
        if isinstance(images, ImageInput):  # this server's own engine reads the images (`--images on`)
            return self.score_image_example(images, q, option)
        if images and self.image_engine is None:
            raise ValueError("an abstention example with images needs the --image-model engine")
        ctx = [] if images else self.context_tasks_of(q)
        if ctx:
            raise ValueError(
                f"the question is asked by the task(s) {sorted(t['id'] for t in ctx)} with a context, and an "
                "abstention task reads none (its threshold is fitted and served on the state alone); register it for a "
                "question no task with a context asks, or delete those tasks first"
            )
        eq, keys = to_engine_question(q, self.hide_index_keys, self.desnake_labels, self.describe_options)
        engine = self.image_engine if images else self.engine
        run = (
            (lambda qs: engine.answer(req.state, qs, None, images=images, **({"tag": tag} if tag else {})))
            if images
            else (lambda qs: engine.answer(req.state, qs, None))
        )
        if option.get("key") is not None:
            if q.type != "choice" or option["key"] not in keys:
                raise ValueError(f"the declared abstain option {option['key']!r} is not one of the question's options")
            probs, _ = run([eq])
            p = np.asarray(probs[0], dtype=np.float64)
            if not images:  # the threshold composes after calibration and the head
                p = self.with_readout_task(req.state, q, eq, p)
            return q, p, keys.index(option["key"]), keys, p, keys
        eq2, keys2 = with_abstain(eq, keys, option["append"])
        if images:  # the --image-model route, unchanged
            probs, _ = run([eq, eq2])
            return (
                q,
                np.asarray(probs[1], dtype=np.float64),
                len(keys2) - 1,
                keys2,
                np.asarray(probs[0], dtype=np.float64),
                keys,
            )
        # each read alone, as served: the question with the option in words at the question's temperature (a request
        # whose threshold applies), and the question as it is served without the option, the plain behaviour the
        # threshold must beat (a yes/no question in the server's rendering, then its text task or its temperature)
        probs, _ = run([eq2])
        p = np.asarray(probs[0], dtype=np.float64)
        p = apply_temperature(p, self.temperature_of(q.type, None, len(p)))
        return q, p, len(keys2) - 1, keys2, self.served_plain(req.state, q, run), keys

    def served_plain(self, state, q, run) -> np.ndarray:
        """A text question as a request without an abstention threshold is served (order 1, no context), in the
        question's key order with yes/no as (yes, no): what an appended abstain option's threshold is compared with."""
        eq, _, swapped = self.engine_question(q, words=bool(self.abstain_option))
        probs, _ = run([eq])
        p = np.asarray(probs[0], dtype=np.float64)
        return self.with_readout_task(state, q, eq, p[::-1].copy() if swapped else p)

    def score_image_example(self, inp, q, option: dict):
        """`score_example` for an example with images on a server whose own engine reads them: the question read alone
        with the state's images, as a request with images reads it. A declared option: what the question is served
        with before its threshold (its image task's calibration and residual head where an image task asks it, else
        the image temperature). An appended option: the question with it, read alone in words at the image temperature
        (as a request is served when the threshold applies), and the question as it is served without the option (the
        plain behaviour the threshold must beat), as for a declared option."""
        eq, keys, _ = self.engine_question(q, words=True)
        declared = option.get("key") is not None
        if declared and (q.type != "choice" or option["key"] not in keys):
            raise ValueError(f"the declared abstain option {option['key']!r} is not one of the question's options")
        t = self.image_readout_task(q)
        if t is not None:
            plain = self.image_rows(t, [(inp, q)], commit=False)[0]
        else:
            plain = self.image_plain(inp, q)
            plain = apply_temperature(plain, self.image_temperature_of(q.type, None, len(plain)))
        if declared:
            return q, plain, keys.index(option["key"]), keys, plain, keys
        eq2, keys2 = with_abstain(eq, keys, option["append"])
        probs, info = self.engine.answer(inp.state, [eq2], None, images=list(inp.images), tag=inp.tag)
        self.collect_read(info)
        p = np.asarray(probs[0], dtype=np.float64)
        require_finite(p, "an image example's probability")
        return (
            q,
            apply_temperature(p, self.image_temperature_of(q.type, None, len(p))),
            len(keys2) - 1,
            keys2,
            plain,
            keys,
        )

    @_in_layout
    @_serial
    def register_task(self, task_id: str, option: dict, match: str, examples: list[tuple]) -> dict:
        """Fit and store a task from labelled examples [(request, images, imajev_ext, gold, tag)], gold None for
        unanswerable (decisio.serve.abstention.fit, its acceptance rule)."""
        from decisio.serve.abstention import decide, fit

        self.task_precheck("abstention", task_id)
        if bool(option.get("key") is not None) == bool(option.get("append")):
            raise ValueError("option: exactly one of {'key': <declared key>} or {'append': <text>}")
        if match not in ("option_set", "option_keys", "imajev_extension"):
            raise ValueError("match: 'option_set', 'option_keys' or 'imajev_extension'")
        if option.get("append") and match != "imajev_extension" and not all(e[2] for e in examples):
            raise ValueError("an appended abstain option is answered only through imajev's extension")
        own = [isinstance(e[1], ImageInput) for e in examples]
        if any(own) and not all(own):
            raise ValueError(
                "an abstention task is text or image: examples with images (read by this server's own engine) and "
                "examples without are not registered together"
            )
        p_abs, unans, ok, plain_right, plain_false, fps, kps = [], [], [], [], [], set(), set()
        for req, images, ext, gold, tag in examples:
            q, p, idx, keys, p0, keys0 = self.score_example(req, images, option, ext, tag)
            fps.add(option_set(q, self.described(q)))
            kps.add(option_keys(q))
            gold_key = gold_key_of(q, gold)
            _, best = decide(p, idx, None, keys=keys)
            u = gold_key is None
            p_abs.append(float(p[idx]))
            unans.append(u)
            ok.append((not u) and keys[best] == gold_key)
            if option.get("key") is not None:
                plain_abs, _ = decide(p, idx, None, keys=keys)
                plain_right.append(plain_abs if u else (not plain_abs and keys[best] == gold_key))
                plain_false.append((not u) and plain_abs)
            else:
                plain_right.append((not u) and keys0[top_index(keys0, p0)] == gold_key)
                plain_false.append(False)
        if match == "option_set" and len(fps) != 1:
            raise ValueError(
                "the examples of an option-set task must share one option set (the same keys and the same "
                "descriptions); examples that share their keys but not their texts take match 'option_keys'"
            )
        if match == "option_keys" and len(kps) != 1:
            raise ValueError("the examples of an option-keys task must share one set of option keys")
        cfg = fit(p_abs, unans, ok, plain_right, plain_false)
        task = {
            "id": task_id,
            "option": option,
            "match": (
                {"option_set": fps.pop()}
                if match == "option_set"
                else {"option_keys": kps.pop()}
                if match == "option_keys"
                else {"imajev_extension": True}
            ),
            "config": cfg,
            "model": self.name,
            # the layout it was fitted under, written only when it is not plain, so plain records are what they were
            **({"layout": self.request_layout} if self.request_layout != "plain" else {}),
            # fitted on image examples read by this server's own engine: applied to requests with images only; written
            # only then, so the other records are what they were
            **({"route": IMAGE_ROUTE} if own and all(own) else {}),
        }
        self.save_abstention(task)
        self.tasks[task_id] = task
        return task

    def task_precheck(self, kind: str, task_id: str) -> None:
        """Before an expensive registration: a shared store refuses now what it would refuse at the end (a replica that
        does not teach, a task someone else changed)."""
        if self.task_backend is not None:
            self.task_backend.precheck(kind, task_id)

    def task_version(self, kind: str, task_id: str):
        """The shared store's version of this task as this replica holds it, or None (no shared store, or unknown)."""
        return self.task_backend.version_of(kind, task_id) if self.task_backend is not None else None

    def save_abstention(self, task: dict) -> None:
        """Write an abstention task through to the backend, if there is one (TaskPersistError when it fails)."""
        if self.task_backend is not None:
            self.task_backend.save("abstention", task)

    def remove_abstention(self, task_id: str) -> bool:
        if task_id not in self.tasks:
            return False
        if self.task_backend is not None:
            self.task_backend.delete("abstention", task_id)
        del self.tasks[task_id]
        return True

    def load_abstention(self, records: list, persist: bool = True) -> list[str]:
        """Load abstention task records as `GET /v1/abstention/tasks` returns them. Validated first, so a bad record
        stores nothing; saved as they load (`persist=False`: they came from the backend)."""
        for t in records:
            if not isinstance(t, dict) or not t.get("id") or not isinstance(t.get("option"), dict):
                raise ValueError("an abstention task record has an id and an option")
            if not isinstance(t.get("match"), dict):
                raise ValueError(f"abstention task {t['id']!r}: no match")
            check_format(t.get("config"), "abstention", f"abstention task {t.get('id')!r}")
        for t in records:
            if persist:
                self.save_abstention(t)
            self.tasks[t["id"]] = t
        return [t["id"] for t in records]

    @property
    def layout(self) -> str:
        """The layout of the user turn this server serves when a request names none (decisio.serve.layout)."""
        return getattr(lay.server_fmt(self.engine), "layout", "plain")

    def note_header_read(self, state, lines) -> None:
        """Count a text request read under the header layout, and whether its state was read before under another
        header (an earlier request with other questions about it), which the prefix cache cannot serve. Answers do not
        depend on it: a count for /health only."""
        key = hashlib.blake2b(fmt_state(state).encode("utf-8"), digest_size=16).digest()
        head = hashlib.blake2b("\n".join(str(x) for x in lines).encode("utf-8"), digest_size=16).digest()
        with self._header_lock:
            self.header_reads += 1
            prev = self._header_seen.get(key)
            if prev is not None and prev != head:
                self.header_rereads += 1
            self._header_seen[key] = head
            self._header_seen.move_to_end(key)
            while len(self._header_seen) > HEADER_SEEN_MAX:
                self._header_seen.popitem(last=False)

    def header_layout_facts(self) -> dict:
        """/health systemone.header_layout."""
        with self._header_lock:
            return {
                "reads": self.header_reads,
                "state_rereads": self.header_rereads,
                "states_remembered": len(self._header_seen),
                "window": HEADER_SEEN_MAX,
            }

    @property
    def request_layout(self) -> str:
        """The layout in effect: the one the request (or the registration) being served asked for, else the server's."""
        return lay.current() or self.layout

    def task_layout(self, t) -> str:
        """The layout task `t` was fitted under, among this server's; the one in effect where the store cannot tell (a
        task of another model or rendering, a store without layouts)."""
        found = self.task_store.layout_of(t) if self.task_store is not None else None
        return found or self.request_layout

    def abstention_applies(self, t: dict) -> bool:
        """A task fitted under another served model is kept but not applied (its threshold is for that model's
        probabilities), and one fitted under the other layout of the user turn applies to the requests of its layout
        only; records written before the fields carry no model and apply, and no layout means plain."""
        return t.get("model") in (None, self.name) and (t.get("layout") or "plain") == self.request_layout

    REGISTER_AGAIN = (
        "register the task again with the same body as its registration: curl -s http://<host>:<port>/v1/tasks "
        "-H 'Content-Type: application/json' -d @<your task>.json"
    )

    def calibration_note(self, t) -> dict | None:
        """Why a task's kept calibration is not applied on this server, and what to do, or None: fitted at another
        temperature than the question is served at here (every record made before 0.52.0 was fitted at 1)."""
        from decisio.readout.calibration import fitted_temperature, is_current, min_examples_for_fit

        options = len(t.get("options") or ())
        if not options or not self.calibration_stale(t, t.get("type", "choice"), options):
            return None
        served = self.temperature_of(t.get("type", "choice"), None, options)
        if is_current(t["calibration"], served) and calibration_rule_stale(t, self.large_calibration_types):
            why = (
                f"its calibration was fitted by an earlier rule, and a task of {request_count(t)} labelled examples "
                f"(at least {min_examples_for_fit(options)}) is now calibrated by its temperature and bias fitted "
                "together: the task answers as without it, and is not certified, until it is registered again"
            )
        else:
            why = (
                f"its calibration was fitted at temperature {fitted_temperature(t['calibration']):g}, and this server "
                f"serves the question at {served:g}: the task answers as without it, and is not certified, until it is "
                "registered again (decisio 0.52.0 fits the calibration on top of the temperature)"
            )
        return {"stale": True, "why": why, "register_again": self.REGISTER_AGAIN}

    def head_stale(self, t) -> bool:
        """Whether a task's kept intent head was fitted on another hidden-state reader's reads than this server's: on a
        server whose head reader is the tap (decisio.vllm_plugin.tap), a head fitted before it, on the reserved columns'
        reads (which re-read the prompt from the prefix cache: 1.5 to 4.5% apart from the tap's on a card), is not
        applied. The task answers as without it, and is not certified, until it is registered again."""
        head = (t or {}).get("head") or {}
        reader = getattr(self.hidden_engine, "reader", None)
        return bool(head.get("applied")) and reader == "tap" and head.get("reader") != "tap"

    def head_v2_scope(self) -> str | None:
        """Why this server cannot serve the residual head (decisio.readout.residual_head), or None when it can: it reads
        a hidden state, runs Gemma 4 12B, and its tap engine reads layer 36's mean over the state's tokens."""
        if self.hidden_engine is None:
            return "this server reads no hidden state (--model-class text-only or view, or --one-engine)"
        base = getattr(getattr(self.engine, "family", None), "key", None)
        if base not in residual_head.BASES:
            return (
                "the residual head is measured on Gemma 4 12B only (bf16, FP8, MLX); "
                f"this server runs {base or 'another base'}"
            )
        if residual_head.LAYER not in getattr(self.hidden_engine, "state_mean_layers", ()):
            return (
                f"this server's engine does not read layer {residual_head.LAYER}'s state mean: start it with "
                "--residual-head on"
            )
        return None

    def state_mean_read(self, state, q, *, eq=None, prepared=None):
        """The layer-36 mean state over the state's tokens (float64) of question q's prompt, as the residual head reads
        it; None when this server reads none, or the state's span was not found in the prompt. `state`: as the engine
        reads it (`read_state`)."""
        if self.head_v2_scope() is not None:
            return None
        if eq is None:
            eq, _, _ = self.engine_question(q)
        means = getattr(self._reads, "state_means", None)
        if means is not None:
            # A request can serve several tasks with the same standalone prompt. Preserve its layout and context:
            # certified rows and the ordinary text route can serve the same request with different contexts.
            key = (
                self.request_layout,
                reads_serial(),
                fmt_state(state),
                getattr(state, "context", None),
                eq["instructions"],
                tuple(eq["options"]),
                tuple(eq.get(hq.FIELD) or ()),  # a task's declared list is part of the prompt
            )
            if key in means:
                return means[key]
        kwargs = {"prepared": prepared} if prepared is not None else {}
        got = self.hidden_engine.state_mean_read(state, [eq], **kwargs).get(residual_head.LAYER)
        mean = None if got is None else np.asarray(got, dtype=np.float64)
        if means is not None:
            means[key] = mean
        return mean

    def state_mean_capture(self, t, q, state):
        """A context for the engine read of question `q` alone about `state`, when task `t` applies its residual head
        to it: on a reader that can (the Mac's, `MLXHiddenReadout.capturing`), the read's own forward also keeps the
        state's mean, so `state_mean_read` finds it instead of computing the prompt a second time. A no-op
        elsewhere: the answer and the mean are what they were."""
        capturing = getattr(self.hidden_engine, "capturing", None)
        if capturing is None or not self.head_v2_on(t, q):
            return contextlib.nullcontext()
        return capturing(state)

    def head_v2_on(self, t, q) -> bool:
        """Whether a question of task `t` is served with its residual head: the record is applied (the intent head
        does not serve the task), this server reads the state mean, and the task is served on its own fit (a head or a
        calibration this server does not apply, `head_stale`, `calibration_stale`, means the task answers as without
        it)."""
        return (
            t is not None
            and head_v2_applies(t)
            and self.head_v2_scope() is None
            and not self.head_stale(t)
            and not self.calibration_stale(t, q.type, len(t["options"]))
        )

    def with_head_v2(self, t, state, q, p, *, eq=None, prepared=None):
        """The distribution `p` that task `t` serves without its residual head, with the head applied to the
        question's state mean; `p` itself when the state mean cannot be read (the state's span was not found), which is
        counted."""
        x = self.state_mean_read(state, q, eq=eq, prepared=prepared)
        if x is None:
            self.head_v2_skipped += 1
            return p
        return residual_head.apply_residual_head(p, x, t["head_v2"], t["options"])

    # ---- the residual head on image tasks (docs/tasks.md, "The residual head" and "Image tasks") ---------------------

    def image_state_reader(self):
        """What reads an image state's layer mean on this server: the tap reader on the vLLM path (its engine built with
        layer 36's state mean), the Mac's own image engine (which reads it in the prefix's forward), or None."""
        for reader in (self.hidden_engine, self.engine):
            if hasattr(reader, "image_state_mean_read") and residual_head.LAYER in (
                getattr(reader, "state_mean_layers", None) or ()
            ):
                return reader
        return None

    def image_head_v2_scope(self) -> str | None:
        """Why this server cannot serve the residual head on image tasks, or None when it can: its own engine reads
        images (`--images on`), it runs Gemma 4 12B, and it reads layer 36's mean over an image state's tokens."""
        if not self.reads_images_itself():
            return "this server's own engine reads no images (--images on)"
        base = getattr(getattr(self.engine, "family", None), "key", None)
        if base not in residual_head.BASES:
            return (
                "the residual head is measured on Gemma 4 12B only (bf16, FP8, MLX); "
                f"this server runs {base or 'another base'}"
            )
        if self.image_state_reader() is None:
            return (
                f"this server's engine does not read layer {residual_head.LAYER}'s state mean: on vLLM start it with "
                "--residual-head on"
            )
        return None

    def image_state_mean(self, inp, q):
        """The layer-36 mean (float64) over the image blocks of the state of an image question (`ImageInput`, the wire
        question), read from the question's standalone prompt as the head is fitted and served; None when this server
        reads none or the state carries no image."""
        reader = self.image_state_reader()
        if reader is None or self.image_head_v2_scope() is not None:
            return None
        eq, _, _ = self.engine_question(q)
        got = reader.image_state_mean_read(inp.state, [eq], list(inp.images), inp.tag).get(residual_head.LAYER)
        return None if got is None else np.asarray(got, dtype=np.float64)

    def image_head_v2_on(self, t, q) -> bool:
        """`head_v2_on` for an image task: its residual head is applied and kept, this server reads an image state's
        mean, and the task is served on its own fit."""
        return (
            t is not None
            and t.get("route") == IMAGE_ROUTE
            and head_v2_applies(t)
            and self.image_head_v2_scope() is None
            and not self.calibration_stale(t, q.type, len(t["options"]))
        )

    def with_image_head_v2(self, t, inp, q, p):
        """`with_head_v2` for an image question: `p` (what the task serves without the head) with the head applied
        to the state's mean; `p` itself, counted, when the mean cannot be read."""
        x = self.image_state_mean(inp, q)
        if x is None:
            self.head_v2_skipped += 1
            return p
        return residual_head.apply_residual_head(p, x, t["head_v2"], t["options"])

    def head_note(self, t) -> dict | None:
        """Why a task's kept head is not applied on this server, and what to do (`head_stale`), or None."""
        if not self.head_stale(t):
            return None
        return {
            "stale": True,
            "why": (
                "its intent head was fitted on hidden states read through the reserved logit columns, and this server "
                "reads them in the question's own request: the task answers as without it, and is not certified, "
                "until it is registered again"
            ),
            "register_again": self.REGISTER_AGAIN,
        }

    def task_store_report(self) -> dict:
        """What /health and GET /v1/tasks say about the saved tasks: where they are kept, how many are loaded, how
        many of those apply to this server's stack, and what the start loaded from where."""
        store = self.task_store
        readout = list(store.by_key.values()) if store else []
        # a task applies to the requests of the layout it was fitted under: either layout counts
        applied = sum(1 for t in readout if store.applies(t))
        a_model = sum(1 for t in self.tasks.values() if t.get("model") not in (None, self.name))
        stale = sorted(t["id"] for t in readout if self.calibration_note(t))
        refit = {"calibration_refit": {"tasks": stale, "register_again": self.REGISTER_AGAIN}} if stale else {}
        heads = sorted(t["id"] for t in readout if self.head_note(t))
        if heads:
            refit["head_refit"] = {"tasks": heads, "register_again": self.REGISTER_AGAIN}
        return {
            "saved_to": self.task_backend.describe() if self.task_backend is not None else None,
            "readout": {"loaded": len(readout), "applied": applied, "other_stack": len(readout) - applied, **refit},
            "abstention": {"loaded": len(self.tasks), "applied": len(self.tasks) - a_model, "other_model": a_model},
            "at_start": self.task_report,
        }


def gold_key_of(q, gold):
    """A labelled example's answer as an engine key: None (unanswerable), a choice key, "yes"/"no" for yes/no
    (booleans accepted), a level index for score."""
    if gold is None:
        return None
    if q.type == "noul":
        return {True: "yes", False: "no"}.get(gold, gold)
    return str(gold)


def coverage_digest(state) -> str:
    """Identify repeat text states even when the request's question is rendered differently."""
    return stack_sha256(LB.canonical_text(LB.state_text(state)))[:16]


def add_routes(app, systemone: SystemOne, legacy_metrics=True):
    """Mount POST /v1/systemone and GET /v1/models on a FastAPI app. The body is exactly the wire object (plus imajev's
    two answer fields when a request uses its `images` extension); the server time and the route taken go in
    `x-decisio-server-ms` and `x-decisio-route` headers, never in the body.

    Accepted encodings (imajev's server accepts the same three): JSON with an optional `images` list of data URLs;
    multipart/form-data with the JSON request in the `request` field and up to two files in `image` (or `images`,
    `image[]`); data:image URIs anywhere in the state, which become images and are replaced by "[image N]"."""
    from fastapi import HTTPException, Request
    from fastapi.concurrency import run_in_threadpool
    from fastapi.responses import JSONResponse
    from pydantic import ValidationError

    def raise_client_error(e):
        """An error vLLM says the request caused (a prompt over the context) is a 4xx, not a 500 (engine_health)."""
        hit = client_error(e)
        if hit is not None:
            raise HTTPException(*hit) from e

    @app.exception_handler(ImageRequestError)
    def image_request_error(request, exc):
        return JSONResponse({"detail": {"error_type": "api_usage_error", "message": str(exc)}}, status_code=400)

    @app.exception_handler(BoxBaseRefused)
    def box_base_refused(request, exc):
        return JSONResponse({"detail": {"error_type": "api_usage_error", "message": str(exc)}}, status_code=422)

    @app.exception_handler(ImageRequestTooLarge)
    def image_request_too_large(request, exc):
        return JSONResponse({"detail": {"error_type": "api_usage_error", "message": str(exc)}}, status_code=413)

    @app.exception_handler(NonFiniteReadout)
    async def non_finite_readout(request, exc):
        facts = systemone.engine.facts()
        said = {k: facts[k] for k in ("base", "engine", "model", "quantization", "vllm", "mode") if k in facts}
        return JSONResponse(
            {
                "detail": f"{exc}. The request is not at fault: the model's arithmetic on this server produced it. "
                f"Served model {systemone.name!r}, engine {json.dumps(said, default=str)}. Check the device's dtype "
                "and matmul precision and that the checkpoint belongs to the base given with --base."
            },
            status_code=500,
        )

    @app.get("/v1/models")
    def models():
        return systemone.models()

    async def read(request: Request):
        """The body as (payload, image bytes, imajev's extension used, the score levels as written, whether `assets`
        bound the images). `assets` (System One's images) replaces its placeholders by "[image N]" markers and takes the
        images from the asset's `data_base64`, or from the multipart part its `part` names."""
        ctype = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
        blobs = []
        parts = None
        if ctype == "multipart/form-data":
            form = await request.form()
            raw = form.get("request")
            if raw is None:
                raise HTTPException(422, "multipart requests need the 'request' form field")
            try:
                payload = json.loads(raw if isinstance(raw, str) else (await raw.read()).decode())
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                raise HTTPException(422, f"the 'request' form field is not valid JSON: {e}")
            if not isinstance(payload, dict):
                raise HTTPException(422, "the 'request' form field must be a JSON object")
            if "assets" in payload:  # System One's multipart: the request first, then every image as a part of its own
                items = form.multi_items()
                if not items or items[0][0] != "request":
                    raise ImageRequestError(
                        'A multipart request must start with a "request" part holding the JSON request.'
                    )
                parts = {}
                for key, f in items[1:]:
                    if not key or key in parts:
                        raise ImageRequestError("Each part needs a unique, nonempty name.")
                    if isinstance(f, str):
                        raise ImageRequestError(f'Part "{key}" must be an uploaded image.')
                    check_image_part_type(key, f.content_type)
                    parts[key] = await f.read()
            else:
                for key in ("image", "images", "image[]"):
                    for f in form.getlist(key):
                        if isinstance(f, str):
                            raise HTTPException(422, f"form field {key!r} must be an uploaded file")
                        blobs.append(await f.read())
            ext = True
        else:
            try:
                payload = await request.json()
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                raise HTTPException(422, f"request body is not valid JSON: {e}")
            if not isinstance(payload, dict):
                raise HTTPException(422, "request body must be a JSON object")
            if "assets" in payload and "images" in payload:
                raise ImageRequestError('A request carries its images in "assets" or in "images", not both.')
            ext = "images" in payload
            imgs = payload.pop("images", None) or []
            if not isinstance(imgs, list):
                raise HTTPException(422, "'images' must be a list of data URLs")
            try:
                blobs += [decode_data_url(u) for u in imgs]
            except (ValueError, TypeError) as e:
                raise HTTPException(422, str(e))
        return bind_images(payload, blobs, parts, ext)

    def bind_images(payload, blobs, parts, ext):
        """`read`'s binding of a body's images (`blobs`: the listed images' bytes, `parts`: System One's multipart
        parts), the same for a served request and a registration example: (payload, image bytes, imajev's extension
        used, the score levels as written, whether `assets` bound the images, the tag of the marks)."""
        # a server that reads images puts each at its place in the text (a mark, image_marks); only the deprecated
        # `--image-prompt legacy` layout of the second engine writes "[image N]" and puts the images first
        placed = systemone.images_placed()
        tag = marks.new_tag()  # this request's marks carry it; no text of the request can contain it
        if "assets" in payload:  # System One's images; the imajev encodings are not read beside them
            payload, blobs, legends = bind_assets(payload, parts, placed=placed, tag=tag)
            return payload, blobs, False, legends, True, tag
        lead = len(blobs)  # images that came as a list or as parts: a literal "[image N]" names the place, else none
        opening = list(range(1, lead + 1))
        if placed and lead and systemone.image_engine is not None:  # the Qwen route only; Gemma opens the state
            payload, opening = place_listed_images(payload, lead, tag)
        if payload.get("state") is not None:
            original = payload["state"]
            payload["state"], found = extract_state_images(original)
            if found:
                ext = True
                if placed:  # the same extraction, each image a mark numbered after the leading ones
                    payload["state"], _ = extract_state_images(original, True, lead + 1, tag)
                try:
                    blobs += [decode_data_url(u) for u in found]
                except (ValueError, TypeError) as e:
                    raise HTTPException(422, f"image in the state: {e}")
        if placed and opening and payload.get("state") is not None:
            # the listed images that no text places open the state
            head = "".join(marks.mark(i, tag) for i in opening)
            payload["state"] = f"{head}\n{fmt_state(payload['state'])}"
        return payload, blobs, ext, {}, False, tag

    async def system_one(request: Request):
        from decisio.serve.image_engine import DEFAULT_MAX_IMAGES, load_image

        # x-decisio-server-ms: from here, before the body is read, to the response: reading and validating the body,
        # loading its images, the whole answer (every question's read, a certified task's and the head's included)
        t_request = time.perf_counter()
        payload, blobs, ext, legends, from_assets, tag = await read(request)
        try:
            req = SystemOneRequest.model_validate(payload)
        except ValidationError as e:
            detail = [
                {**{k: v for k, v in err.items() if k in ("type", "msg", "input", "ctx")}, "loc": ["body", *err["loc"]]}
                for err in e.errors(include_url=False)
            ]
            return JSONResponse({"detail": json.loads(json.dumps(detail, default=str))}, status_code=422)
        limit = getattr(systemone.image_engine or systemone.engine, "max_images", DEFAULT_MAX_IMAGES)
        if len(blobs) > limit:
            if from_assets:
                raise ImageRequestError(f"at most {limit} images per request; the placeholders make {len(blobs)}.")
            raise HTTPException(422, f"at most {limit} images per request; got {len(blobs)}")
        image_load_start = time.perf_counter()
        try:
            images = [load_image(b) for b in blobs]
            check = getattr(
                systemone.engine if systemone.reads_images_itself() else systemone.image_engine, "check_image", None
            )
            for img in images if check else ():
                check(img)
        except (ValueError, OSError) as e:
            if from_assets:
                raise ImageRequestError(f"Invalid image: {e}")
            raise HTTPException(422, f"bad image: {e}")
        image_load_seconds = time.perf_counter() - image_load_start
        route = request_header(request.headers, "route")
        if route not in (None, "text", "image"):
            raise HTTPException(422, "x-decisio-route must be 'text' or 'image'")
        if systemone.flavor and req.model:
            others = {n.lower() for n in flavors.siblings(systemone.flavor)}
            if req.model.lower() in others:
                raise HTTPException(
                    422,
                    f'"model" {req.model!r} is another flavor: this server serves {systemone.name} '
                    f"(case does not matter)",
                )
        debug = debug_of(request)
        lang = request.headers.get(header("lang"))  # the request's language tag, for a task that logs labels
        if lang and req.model_extra is not None:
            meta = req.model_extra.get("meta") if isinstance(req.model_extra.get("meta"), dict) else {}
            if meta.get("lang") not in (None, lang):  # two tags that disagree: refused, never one picked silently
                raise HTTPException(422, f"meta.lang {meta['lang']!r} and the x-decisio-lang header {lang!r} differ")
            req.model_extra["meta"] = {**meta, "lang": lang}
        adapter = (req.model_extra or {}).get("adapter")
        if adapter is not None and not isinstance(adapter, str):
            raise HTTPException(422, '"adapter" must be the name of a loaded adapter, "none" or null')
        if adapter == "none":
            adapter = None  # the base, even on a server with a default adapter
        elif adapter is None:
            adapter = systemone.default_adapter  # None when the server has none
        over_limit = (req.model_extra or {}).get("over_limit")
        if over_limit is not None and over_limit not in over.MODES:
            raise HTTPException(422, f'"over_limit" must be one of {list(over.MODES)}, or null')
        think = (req.model_extra or {}).get("think")
        if think is not None and not isinstance(think, bool):
            raise HTTPException(422, '"think" must be true, false or null')
        try:
            layout = lay.request_value((req.model_extra or {}).get("layout"))
        except lay.LayoutRefused as e:
            raise HTTPException(422, str(e))
        task = (req.model_extra or {}).get("task")
        if task is not None and not isinstance(task, str):
            raise HTTPException(422, '"task" must be the id of a registered task, or null')
        try:
            calcs.request_value((req.model_extra or {}).get("calculator"))
        except ValueError as e:
            raise HTTPException(422, str(e))
        from decisio.calculator import CalculatorInputError

        try:
            out = await run_in_threadpool(
                functools.partial(systemone.answer, layout=layout, image_tag=tag),
                req, adapter, images, ext, route, debug, over_limit, think,
            )  # fmt: skip
        except UnknownAdapter as e:
            raise HTTPException(404, str(e))
        except over.OverLimit as e:
            request.scope["decisio_observation"] = {"error": "over_limit"}
            raise HTTPException(422, str(e))
        except (
            thinking.ThinkUnavailable,
            lay.LayoutRefused,
            TaskSelectionError,
            CalculatorInputError,
        ) as e:
            raise HTTPException(422, str(e))
        except ImageRequestError:
            raise  # the app's handlers: 400 or 413 in System One's error shape
        except BoxReadError as e:
            raise HTTPException(502, {"error_type": "api_error", "message": str(e)})
        except (KeyError, ValueError, AssertionError) as e:
            raise HTTPException(400, str(e))
        except Exception as e:
            raise_client_error(e)
            raise
        timing = out.pop("_timing")
        if getattr(app.state, "observe_requests", False):
            from decisio.serve.metrics import answer_metadata

            request.scope["decisio_observation"] = answer_metadata(
                timing, out, [q.type for q in req.questions.values()], len(images), image_load_seconds
            )
        for qname, levels in legends.items():  # a score's legend shows the levels as the caller wrote them
            ans = out["answers"].get(qname)
            if ans and ans.get("type") == "score":
                ans["legend"] = {str(i): c for i, c in enumerate(levels)}
        timing["server_ms"] = (time.perf_counter() - t_request) * 1000
        headers = {header("server-ms"): f"{timing['server_ms']:.1f}", header("route"): timing["route"]}
        if systemone.flavor:
            headers[header("flavor")] = flavors.header_value(systemone.flavor)
        if timing.get("tasks"):
            headers[header("tasks")] = ",".join(timing["tasks"])
        if timing.get("warning"):  # the request was served as sent; something in it is likely a mistake
            headers[header("warning")] = timing["warning"]
        if timing.get("note"):  # how the request was read, where that has a cost the client can avoid
            headers[header("note")] = timing["note"]
        if timing.get("calculator"):  # the calculator block: shown (its lines and version), or why there is none
            headers[header("calculator")] = timing["calculator"]
        if timing.get("request_id"):  # a task that logs labels: the first logged question's id (each has its own)
            headers[header("request-id")] = timing["request_id"]
        if images and systemone.legacy_images():  # the old layout: served as asked, and said to be going away
            headers["Deprecation"] = "true"
            headers["Warning"] = f'299 - "{systemone.LEGACY_WARNING}"'
            systemone.note_legacy_request()
        if out.get("adapter"):
            headers[header("adapter")] = out["adapter"]
        # what the prompt cost: the layout, the mean prompt tokens per question and how many of them the cache served
        # (under the header layout a state cached for another set of questions is read again)
        if timing.get("prompt_tokens_mean") is not None:
            headers[header("prompt")] = (
                f"layout={timing['layout']}; tokens={timing['prompt_tokens_mean']:.0f}; "
                f"cached={timing.get('cached_tokens_mean', 0.0):.0f}"
            )
        if timing.get("think_tokens") is not None and "thinking" in out:
            headers[header("think-ms")] = f"{timing['think_ms']:.1f}"
            headers[header("think-tokens")] = str(timing["think_tokens"])
        if out.get("header_limited"):
            headers[header("layout")] = header_limit.header_value(out["header_limited"])
        if len(timing.get("layouts") or {}) > 1:  # questions of tasks fitted state first, read apart from the others
            headers[header("layouts")] = "; ".join(f"{k}={v}" for k, v in timing["layouts"].items())
        if out.get("state_truncated"):
            cut = out["state_truncated"]
            headers[header("state-truncated")] = f"kept={cut['kept_tokens']}; of={cut['of_tokens']}; part={cut['part']}"
        # where the engine's time went, e.g. "prepare=1.2;warm=0.0;questions=52.1;readout=0.1;engine=53.6"
        if timing.get("stages"):
            headers[header("stages")] = ";".join(f"{k}={v:.1f}" for k, v in timing["stages"].items())
        if timing.get("box"):  # the Box questions: whether their confidence was calibrated, their tokens and flags
            qs = timing["box"]["questions"]
            cal = [d["calibrated"] for d in qs.values() if not d.get("absent")]  # an absent answer has no confidence
            headers[header("box")] = (
                f"calibrated={'true' if cal and all(cal) else 'false'}; "
                f"tokens={sum(d['tokens'] for d in qs.values())}; "
                f"flags={','.join(sorted({f for d in qs.values() for f in d['flags']})) or 'none'}"
                + ("; absent=true" if any(d.get("absent") for d in qs.values()) else "")
            )
        if timing.get("waited_behind_registration"):  # the wait in `stages` was behind a boundary registration (#132)
            headers[header("wait-behind")] = "registration"
        if timing.get("batch"):  # --concurrency batched: the engine call this request shared with others
            b = timing["batch"]
            headers[header("batch")] = f"requests={b['requests']}; rows={b['rows']}"
        return JSONResponse(out, headers=headers)

    def debug_of(request):
        """`x-decisio-debug: readout` (the served readout before any task, the path taken) or `hidden` (also the hidden
        readout of every question), only on a server started with --debug-readout; `box_tree` (a Box answer's exact
        digit-tree readout beside the served estimator's and the plain greedy value), only on a server started with
        --debug-box-tree. Verification and one card session's own check, never production."""
        debug = request_header(request.headers, "debug")
        if debug is None:
            return None
        if debug == "box_tree":
            if not systemone.debug_box_tree:
                raise HTTPException(422, "x-decisio-debug: box_tree needs a server started with --debug-box-tree")
            return debug
        if not systemone.debug_readout:
            raise HTTPException(422, "x-decisio-debug needs a server started with --debug-readout")
        if debug not in ("readout", "hidden"):
            raise HTTPException(422, "x-decisio-debug must be 'readout', 'hidden' or 'box_tree'")
        return debug

    # this module has `from __future__ import annotations`: give FastAPI the Request class itself, or it reads the
    # parameter as a missing query field (the same defect `/v1/answer` had)
    system_one.__annotations__["request"] = Request
    app.post("/v1/systemone")(system_one)

    def not_saved(e: Exception) -> HTTPException:
        """A task that could not be written: nothing was registered (or removed), and the caller is told so. A shared
        store adds three answers: 409 (someone changed the task since, or this replica does not teach), 503 (the store
        cannot be reached)."""
        if isinstance(e, TaskConflict):
            return HTTPException(
                409,
                {
                    "message": str(e),
                    "kind": e.kind,
                    "task": e.task_id,
                    "store_version": e.store_version,
                    "your_version": e.your_version,
                },
            )
        if isinstance(e, TaskStoreReadOnly):
            return HTTPException(409, str(e))
        if isinstance(e, TaskStoreUnavailable):
            return HTTPException(503, f"{e}; the change was not made")
        return HTTPException(500, f"{e}; the change was not made")

    def set_intent(request: Request) -> None:
        """What the caller says about the shared store's versions: `?replace=1` replaces whatever the store holds,
        `x-decisio-replaces: N` names the version the caller was shown (a task's `store_version`). Set for the
        request's own context, which the worker thread that registers inherits."""
        q = request.query_params.get("replace", "").lower() in ("1", "true", "yes")
        named = request.headers.get("x-decisio-replaces")
        try:
            replaces = int(named) if named is not None else None
        except ValueError:
            raise HTTPException(422, "x-decisio-replaces must be a whole number (a task's store_version)")
        WRITE_INTENT.set(WriteIntent(replace=q, replaces=replaces))

    def with_version(out: dict, kind: str, task_id: str) -> dict:
        v = systemone.task_version(kind, task_id)
        if v is not None:
            out["store_version"] = v
        return out

    # per-task abstention (decisio.serve.abstention; docs/handoffs/tasks.md): register a task from labelled
    # examples, each a /v1/systemone request (JSON, images as data URLs) with its answer (null: unanswerable)
    async def register(request: Request):
        from decisio.serve.image_engine import DEFAULT_MAX_IMAGES, load_image

        body = await request.json()
        if not isinstance(body, dict) or not body.get("id") or not isinstance(body.get("examples"), list):
            raise HTTPException(422, "body: {'id', 'option', 'match', 'examples': [{'request', 'answer'}]}")
        set_intent(request)
        refuse_adapter(body)
        refuse_declared(body, "an abstention task")
        layout = task_layout_of(body)
        examples = []
        for n, ex in enumerate(body["examples"]):
            payload = dict(ex.get("request") or {})
            refuse_adapter(payload, f"example {n}")
            if systemone.reads_images_itself() and carries_images(payload):
                # this server's own engine reads the images (`--images on`): the example is bound and read as a served
                # request with images is (an image task's examples are), and fits an image abstention task under the
                # task's layout (`"layout"`, the server's by default)
                ext = "images" in payload
                inp, q = image_example(dict(payload), f"example {n}")
                req = SystemOneRequest.model_validate({"state": inp.state, "questions": {"q": q}})
                examples.append((req, inp, ext, ex.get("answer"), None))
                continue
            example_layout(payload, f"example {n}", layout or systemone.layout)
            ext = "images" in payload
            imgs = payload.pop("images", None) or []
            placed = systemone.images_placed()  # an example is read as a request is: each image at its place
            tag = marks.new_tag()
            try:
                if "assets" in payload:
                    if imgs:
                        raise ValueError('a request carries its images in "assets" or in "images", not both')
                    payload, blobs, _ = bind_assets(payload, placed=placed, tag=tag)
                    ext = False
                else:
                    blobs = [decode_data_url(u) for u in imgs]
                lead = len(blobs) if "assets" not in ex.get("request", {}) else 0
                opening = list(range(1, lead + 1))
                if placed and lead and systemone.image_engine is not None:  # the Qwen route only
                    payload, opening = place_listed_images(payload, lead, tag)
                if "assets" not in ex.get("request", {}) and payload.get("state") is not None:
                    original = payload["state"]
                    payload["state"], found = extract_state_images(original)
                    if found and placed:
                        payload["state"], _ = extract_state_images(original, True, lead + 1, tag)
                    ext = ext or bool(found)
                    blobs += [decode_data_url(u) for u in found]
                if placed and opening and payload.get("state") is not None:
                    head = "".join(marks.mark(i, tag) for i in opening)
                    payload["state"] = f"{head}\n{fmt_state(payload['state'])}"
                limit = getattr(systemone.image_engine, "max_images", DEFAULT_MAX_IMAGES)
                if len(blobs) > limit:
                    raise ValueError(f"at most {limit} images per request")
                req = SystemOneRequest.model_validate(payload)
                images = [load_image(b) for b in blobs]
            except (ValueError, TypeError, OSError, ValidationError) as e:
                raise HTTPException(422, f"example {n}: {e}")
            if images and layout is not None:
                raise HTTPException(
                    422,
                    f"example {n}: an image example is read by the image route, which has no layout: register the "
                    'task without "layout"',
                )
            examples.append((req, images, ext, ex.get("answer"), tag if placed else None))
        try:
            task = await run_in_threadpool(
                functools.partial(systemone.register_task, layout=layout),
                str(body["id"]),
                body.get("option") or {},
                body.get("match", "option_set"),
                examples,
            )
        except (KeyError, ValueError) as e:
            raise HTTPException(422, str(e))
        except TaskPersistError as e:
            raise not_saved(e)
        except Exception as e:
            raise_client_error(e)
            raise
        request.scope["decisio_observation"] = {
            "abstention_registration": {
                "route": abstention_route(task),
                "applied": bool((task.get("config") or {}).get("applied")),
            }
        }
        return with_version(dict(task), "abstention", task["id"])

    register.__annotations__["request"] = Request
    app.post("/v1/abstention/tasks")(register)

    @app.get("/v1/abstention/tasks")
    def tasks():
        """Every abstention task, in the form `POST /v1/abstention/tasks/import` and `--abstention-tasks` load."""
        return {
            "enabled": systemone.abstention,
            "tasks": list(systemone.tasks.values()),
            "store": systemone.task_store_report(),
        }

    def import_abstention_tasks(body: dict, request: Request):
        """Load abstention tasks as `GET /v1/abstention/tasks` returns them (no re-scoring); refused when fitted for
        another served model. A task of either layout loads, and applies to the requests of its layout."""
        set_intent(request)
        records = body.get("tasks") if isinstance(body, dict) else None
        if not isinstance(records, list):
            raise HTTPException(422, "body: {'tasks': [<task as GET /v1/abstention/tasks returns it>]}")
        other = [t.get("id") for t in records if isinstance(t, dict) and t.get("model") not in (None, systemone.name)]
        if other:
            raise HTTPException(422, f"fitted for another served model than {systemone.name!r}: {other}")
        try:
            loaded = systemone.load_abstention(records)
        except (KeyError, TypeError, ValueError) as e:
            raise HTTPException(422, f"not an abstention task record: {e}")
        except TaskPersistError as e:
            raise not_saved(e)
        return {"loaded": loaded}

    import_abstention_tasks.__annotations__["request"] = Request
    app.post("/v1/abstention/tasks/import")(import_abstention_tasks)

    def remove_abstention_task(task_id: str, request: Request):
        set_intent(request)
        try:
            removed = systemone.remove_abstention(task_id)
        except TaskPersistError as e:
            raise not_saved(e)
        if not removed:
            raise HTTPException(404, f"no abstention task {task_id!r}")
        return {"removed": task_id}

    remove_abstention_task.__annotations__["request"] = Request
    app.delete("/v1/abstention/tasks/{task_id}")(remove_abstention_task)

    # per-task calibration and the intent head (decisio.serve.tasks; docs/handoffs/tasks.md): register a task from
    # labelled examples, each a text /v1/systemone request with one question and its answer
    NO_ADAPTER = (
        '"adapter" is not accepted when registering or certifying a task: a task is fitted on the base\'s readout, '
        "and the field would be ignored"
    )

    NO_OVER_LIMIT = (
        '"over_limit" is not accepted when registering or certifying a task: registration never truncates a state, '
        "a certificate is made on whole inputs only"
    )

    def refuse_adapter(body, where="body"):
        if isinstance(body, dict) and body.get("adapter") is not None:
            raise HTTPException(422, f"{where}: {NO_ADAPTER}")
        if isinstance(body, dict) and body.get("over_limit") is not None:
            raise HTTPException(422, f"{where}: {NO_OVER_LIMIT}")
        if isinstance(body, dict) and body.get("task") is not None:
            raise HTTPException(422, f'{where}: "task" names the task a served request is for; an example names none')

    def context_of(body) -> str | None:
        """A registration's `context` as the text read before the state, or None."""
        from decisio.serve.tasks import serialise_context

        if not isinstance(body, dict) or body.get("context") is None:
            return None
        try:
            return serialise_context(body["context"])
        except ValueError as e:
            raise HTTPException(422, str(e))

    def declared_of(body) -> tuple[str, ...] | None:
        """A registration's declared question list (`"header_questions"`, decisio.serve.header_questions), or None."""
        try:
            return hq.parse(body.get(hq.FIELD) if isinstance(body, dict) else None)
        except hq.HeaderQuestionsRefused as e:
            raise HTTPException(422, str(e))

    def refuse_declared(body, what: str) -> None:
        """A registration that does not read a declared list refuses one, rather than ignore it."""
        if isinstance(body, dict) and body.get(hq.FIELD) is not None:
            raise HTTPException(
                422,
                f'"{hq.FIELD}": not read for {what}; a task with examples on /v1/tasks takes it '
                '(docs/tasks.md, "Make task requests fast")',
            )

    def task_layout_of(body) -> str | None:
        """The layout a task is registered under: the body's `layout` (None: the server's own)."""
        try:
            return lay.request_value(body.get("layout") if isinstance(body, dict) else None)
        except lay.LayoutRefused as e:
            raise HTTPException(422, str(e))

    def example_layout(payload, where: str, task_layout: str) -> None:
        """An example's request may carry a `layout`, as a served request does: it must be the task's. It may not carry
        a `header_questions`: a readout task takes its list once, beside its examples, and reads every example under
        it."""
        if payload.get(hq.FIELD) is not None:
            raise HTTPException(
                422,
                f'{where}: "{hq.FIELD}" is not read in a registration example: a readout task takes its list once, '
                'beside "examples" on /v1/tasks, and reads every example under it',
            )
        try:
            given = lay.request_value(payload.get("layout"), f'{where}: "layout"')
        except lay.LayoutRefused as e:
            raise HTTPException(422, str(e))
        if given is not None and given != task_layout:
            raise HTTPException(
                422,
                f'{where}: "layout" is {given!r} and the task is fitted under {task_layout!r}: a task is fitted under '
                "one layout, the body's \"layout\" (the server's when absent)",
            )

    def image_example(payload, where):
        """An example with images (an image task's, docs/tasks.md "Image tasks"): (ImageInput, wire question), its
        images bound at their places exactly as a served request's are (`bind_images`), on a server whose own engine
        reads images. Its images are in the state: a question with an image of its own is refused."""
        from decisio.serve.image_engine import load_image

        if not systemone.reads_images_itself():
            raise HTTPException(
                422,
                f"{where}: an example with images is for an image task, served by a base whose own engine reads "
                f"images ({IMAGE_TASK_BASES}); this server reads none, or reads them with the --image-model engine, "
                "which applies no registered task",
            )
        if payload.get("layout") is not None:
            raise HTTPException(
                422,
                f'{where}: an image example is read under its task\'s layout: send it without "layout" and register '
                'the task with "layout" to fit it under another one',
            )
        if "assets" in payload and "images" in payload:
            raise HTTPException(422, f'{where}: a request carries its images in "assets" or in "images", not both')
        ext = "images" in payload
        listed = payload.pop("images", None) or []
        if not isinstance(listed, list):
            raise HTTPException(422, f"{where}: 'images' must be a list of data URLs")
        try:
            blobs = [decode_data_url(u) for u in listed]
            payload, blobs, _, _, _, tag = bind_images(payload, blobs, None, ext)
            req = SystemOneRequest.model_validate(payload)
            limit = getattr(systemone.engine, "max_images", None)
            if limit is not None and len(blobs) > limit:
                raise ValueError(f"at most {limit} images per request; got {len(blobs)}")
            images = [load_image(b) for b in blobs]
            check = getattr(systemone.engine, "check_image", None)
            for img in images if check else ():
                check(img)
        except HTTPException as e:
            raise HTTPException(422, f"{where}: {e.detail}")
        except (ValueError, TypeError, OSError, ValidationError) as e:
            raise HTTPException(422, f"{where}: {e}")
        if len(req.questions) != 1:
            raise HTTPException(422, f"{where}: an example carries exactly one question")
        q = next(iter(req.questions.values()))
        if marks.OPEN in json.dumps(q.model_dump(mode="json"), ensure_ascii=False):
            raise HTTPException(
                422,
                f"{where}: an image task's images are in the state; this example's question carries an image of its "
                "own",
            )
        if not images:
            raise HTTPException(422, f"{where}: an image example carries at least one image")
        return ImageInput(req.state, images, tag), q

    def has_images(payload) -> bool:
        return (
            "images" in payload
            or "assets" in payload
            or (payload.get("state") is not None and bool(extract_state_images(payload["state"])[1]))
        )

    def carries_images(payload) -> bool:
        """The request carries at least one picture (`"images": []`, imajev's extension on a text request, carries
        none)."""
        return (
            bool(payload.get("images"))
            or bool(payload.get("assets"))
            or (payload.get("state") is not None and bool(extract_state_images(payload["state"])[1]))
        )

    def parse_examples(items, where="example", layout=None, route=None):
        """(the examples (state, wire question, answer), their route): `layout`, the task's, which an example's
        `layout` must be. A task is text or image, not both: examples with images (an image task's, their states
        `ImageInput`s) and examples without are refused together. `route`: the route the examples must have (a held-out
        list's, a re-certification's), or None."""
        examples, routes = [], []
        for n, ex in enumerate(items):
            if not isinstance(ex, dict):
                raise HTTPException(422, f"{where} {n}: must be an object {{'request', 'answer'}}")
            payload = dict(ex.get("request") or {})
            refuse_adapter(payload, f"{where} {n}")
            example_layout(payload, f"{where} {n}", layout or systemone.layout)
            if has_images(payload):
                state, q = image_example(payload, f"{where} {n}")
                routes.append(IMAGE_ROUTE)
                examples.append((state, q, ex.get("answer")))
                continue
            try:
                req = SystemOneRequest.model_validate(payload)
            except ValidationError as e:
                raise HTTPException(422, f"{where} {n}: {e}")
            if len(req.questions) != 1:
                raise HTTPException(422, f"{where} {n}: an example carries exactly one question")
            routes.append("text")
            examples.append((req.state, next(iter(req.questions.values())), ex.get("answer")))
        kinds = sorted(set(routes))
        if len(kinds) > 1:
            i, j = routes.index(IMAGE_ROUTE), routes.index("text")
            raise HTTPException(
                422,
                f"{where} {i} carries images and {where} {j} does not: a task is text or image, not both; register "
                "the examples with images as an image task of their own",
            )
        got = kinds[0] if kinds else (route or "text")
        if route is not None and got != route:
            raise HTTPException(
                422,
                f"{where}: the task is {'an image' if route == IMAGE_ROUTE else 'a text'} task and these examples "
                f"{'carry no images' if route == IMAGE_ROUTE else 'carry images'}; a task is text or image, not both",
            )
        return examples, got

    async def register_readout(request: Request):
        from decisio.serve.tasks import TaskStore

        try:
            body = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise HTTPException(422, f"request body is not valid JSON: {e}")
        try:
            table_block, learn = FTL.split_request(body.get("fast_table", False) if isinstance(body, dict) else None)
        except ValueError as e:
            raise HTTPException(422, str(e))
        if learn is not None and isinstance(body, dict) and body.get("id") and body.get("examples") is None:
            return await register_learning(request, body, learn)
        if not isinstance(body, dict) or not body.get("id") or not isinstance(body.get("examples"), list):
            raise HTTPException(
                422,
                "body: {'id', 'examples': [{'request': <a /v1/systemone request, one question>, 'answer': <key>}]}, "
                "or {'id', 'question': <a wire question>, 'fast_table': {'learn': true}} for a task that learns its "
                "fast table from traffic",
            )
        if body.get("question") is not None:
            raise HTTPException(
                422, "question: for a task registered without examples (the examples carry the question)"
            )
        set_intent(request)
        refuse_adapter(body)
        layout = task_layout_of(body)
        declared = declared_of(body)
        debug = debug_of(request)
        context = context_of(body)
        examples, route = parse_examples(body["examples"], layout=layout)
        coverage_examples = body.get("coverage_examples")
        if coverage_examples is not None and (
            not isinstance(coverage_examples, list)
            or len(coverage_examples) > 1000
            or any(
                not isinstance(state, (str, dict, list)) or extract_state_images(state)[1]
                for state in coverage_examples
            )
        ):
            raise HTTPException(422, "coverage_examples: up to 1000 unlabelled text states")
        dynamic_options = None
        if body.get("options") is not None or body.get("match") is not None:
            if body.get("options") != "dynamic":
                raise HTTPException(
                    422, "options: 'dynamic' is the only value (otherwise the options are the examples')"
                )
            if body.get("match", "instructions") != "instructions":
                raise HTTPException(422, "match: 'instructions' (a dynamic-option task is matched on the instructions)")
            none_option = body.get("none_option", dynamic.NONE_KEY)
            if not isinstance(none_option, str) or not none_option:
                raise HTTPException(
                    422, "none_option: the key of the requests' 'none of these' option (default 'none')"
                )
            dynamic_options = {"none_option": none_option}
        try:
            fast_table = FT.parse_request(table_block)
        except ValueError as e:
            raise HTTPException(422, str(e))
        if learn is not None and dynamic_options is not None:
            raise HTTPException(422, "fast_table: a task whose options change with every request has no table")
        if fast_table and dynamic_options is not None:
            raise HTTPException(422, "fast_table: a task whose options change with every request has no table")
        certify, held_out = None, None
        if body.get("certify") is not None:
            if not isinstance(body["certify"], dict):
                raise HTTPException(
                    422,
                    "certify: an object {'alpha', 'delta', 'min_examples', 'holdout', 'examples', 'suspend_on_alert'}",
                )
            try:
                certify = systemone.certify_settings(body["certify"])
            except ValueError as e:
                raise HTTPException(422, str(e))
            if body["certify"].get("examples") is not None:
                if not isinstance(body["certify"]["examples"], list):
                    raise HTTPException(422, "certify.examples: a list of {'request', 'answer'} like examples")
                held_out, _ = parse_examples(body["certify"]["examples"], "certify.examples", layout, route)
        try:
            labels = LB.parse_settings(body.get("labels"))
        except LB.LabelsError as e:
            raise HTTPException(422, str(e))
        if labels is not None:  # a strict alpha needs a share of its answers labelled: chances that cannot are refused
            err, _ = LB.strict_check(labels, certify.get("alpha") if certify else None)
            if err:
                raise HTTPException(422, err)
        average_error = None
        with_table = bool(fast_table) or learn is not None
        if certify is not None and certify["mode"] == "average_error":
            # marks per closed window of logged answers: answers are logged only for a task that opted into labels
            if labels is None:
                raise HTTPException(
                    422,
                    'certify: mode "average_error" marks windows of logged answers, and answers are logged only for a '
                    "task that opted into labels: add a labels block",
                )
            average_error = {"alpha": certify["alpha"], "window": certify["window"]}
            if certify.get("callback") is not None:
                from decisio.serve import callbacks as CB

                try:
                    CB.public_addresses(certify["callback"]["url"])  # checked again at every delivery
                except CB.CallbackError as e:
                    raise HTTPException(422, f"certify: {e}") from None
                average_error["callback"] = {"url": certify["callback"]["url"], "secret": CB.new_secret()}
            certify = None  # no certificate in this mode
        elif labels is not None and certify is not None and not with_table:
            # certification from traffic labels: the default when labels are on. Not for a task with a fast table: its
            # table's answers have no label-free score, and it keeps its cascade certificate
            labels = LB.with_traffic_certification(labels, certify)
        try:
            task, fitted = await run_in_threadpool(
                functools.partial(
                    systemone.register_readout_task,
                    layout=layout,
                    header_questions=declared,
                    labels=labels,
                    average_error=average_error,
                    coverage_examples=coverage_examples,
                    route=route,
                ),
                str(body["id"]),
                examples,
                certify,
                held_out,
                dynamic_options,
                fast_table,
                learn,
                context,
            )
        except (KeyError, ValueError) as e:
            raise HTTPException(422, str(e))
        except TaskPersistError as e:
            raise not_saved(e)
        except Exception as e:
            raise_client_error(e)
            raise
        out = with_version(TaskStore.public(task), "readout", task["id"])
        outcome = next(iter(teach_outcomes([task])), "not_applied")
        request.scope["decisio_observation"] = {
            "teach_registration": {
                "route": route,
                "calibration": outcome,
                "residual_head": bool((task.get("head_v2") or {}).get("applied")),
            }
        }
        if task.get("certificate") or task.get("learn"):
            out["status"] = systemone.full_status(task)
        forecast = (out.get("status") or {}).get("labels_needed")
        if forecast and forecast["status"] == "available":
            out["labels_needed"] = forecast
        if fitted.get("label_review") is not None:
            out["label_review"] = fitted["label_review"]
        if task.get("labels"):  # the digest key once, and what opting in keeps
            alpha = (task.get("certificate") or {}).get("alpha")
            out["labels"] = LB.registration_block(task["labels"], location=systemone.labels_location, alpha=alpha)
        elif off := LB.not_enabled_block((task.get("certificate") or {}).get("alpha")):
            out["labels"] = off  # a strict alpha without labels: told what it needs; nothing is turned on
        if task.get("certificate") and task.get("type") != "score":
            out["traffic_certification"] = LB.traffic_block(
                (task.get("labels") or {}).get("traffic"), fast_table=with_table and bool(task.get("labels"))
            )
        if (fdr := (task.get("labels") or {}).get("fdr")) is not None:
            out["average_error"] = LB.fdr_block(fdr)
            if fdr.get("callback"):  # the secret once, here
                out["average_error"]["callback"] = LB.callback_block(fdr["callback"])
        if debug:
            out[DEBUG_KEY] = {"lps": [np.asarray(x).tolist() for x in fitted["lps"]], "labels": fitted["labels"]}
            if debug == "hidden" and fitted["readout"] is not None:
                out[DEBUG_KEY]["readout"] = [[lp.tolist(), h.tolist()] for lp, h in fitted["readout"]]
        return JSONResponse(json.loads(json.dumps(out, default=float)))

    async def register_learning(request, body, learn):
        """A task that learns its fast table from traffic, registered from its question alone."""
        from decisio.serve.tasks import TaskStore

        set_intent(request)
        refuse_adapter(body)
        refuse_declared(body, "a task that learns from traffic with no examples")
        layout = task_layout_of(body)
        q = body.get("question")
        if not isinstance(q, dict):
            raise HTTPException(
                422,
                "question: a wire question ({'type': 'choice', 'instructions', 'criteria'} or {'type': 'noul', "
                "'instructions'}) for a task that learns its fast table from traffic, with no examples",
            )
        try:
            question = SystemOneRequest.model_validate({"state": "", "questions": {"q": q}}).questions["q"]
        except ValidationError as e:
            raise HTTPException(422, f"question: {e}")
        if body.get("options") is not None or body.get("match") is not None:
            raise HTTPException(422, "fast_table: a task whose options change with every request has no table")
        spec = body.get("certify")
        if spec is not None and not isinstance(spec, dict):
            raise HTTPException(422, "certify: an object {'alpha', 'delta'}")
        context = context_of(body)
        try:
            register = functools.partial(systemone.register_learning_task, layout=layout)
            task = await run_in_threadpool(register, str(body["id"]), question, learn, spec, context)
        except (KeyError, ValueError) as e:
            raise HTTPException(422, str(e))
        except TaskPersistError as e:
            raise not_saved(e)
        out = with_version(TaskStore.public(task), "readout", task["id"])
        out["status"] = systemone.full_status(task)
        return JSONResponse(json.loads(json.dumps(out, default=float)))

    register_readout.__annotations__["request"] = Request
    app.post("/v1/tasks")(register_readout)

    async def rollback_fast_table(task_id: str, request: Request):
        """Serve a kept version of a learning task's fast table again: `{"version": n}`."""
        from decisio.serve.tasks import TaskStore

        try:
            body = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise HTTPException(422, f"request body is not valid JSON: {e}")
        n = body.get("version") if isinstance(body, dict) else None
        if isinstance(n, bool) or not isinstance(n, int):
            raise HTTPException(422, "body: {'version': <the number of a kept version>}")
        set_intent(request)
        try:
            task = await run_in_threadpool(systemone.rollback_table, task_id, n)
        except KeyError:
            raise HTTPException(404, f"no task {task_id!r}")
        except ValueError as e:
            raise HTTPException(422, str(e))
        except TaskPersistError as e:  # on a shared store: a read-only replica (409), the store out of reach (503)
            raise not_saved(e)
        out = with_version(TaskStore.public(task), "readout", task["id"])
        out["status"] = systemone.full_status(task)
        return JSONResponse(json.loads(json.dumps(out, default=float)))

    rollback_fast_table.__annotations__["request"] = Request
    app.post("/v1/tasks/{task_id}/fast_table/rollback")(rollback_fast_table)

    @app.get("/v1/tasks")
    def readout_tasks(full: int = 0):
        """Every registered task; `?full=1` includes the heads' arrays, the form `--tasks-file` loads. A certified task
        also carries its `status` (ok, traffic_changed or suspended)."""
        from decisio.serve.tasks import TaskStore

        store = systemone.task_store
        listed = []
        for t in store.by_key.values() if store else []:
            item = (
                with_version(TaskStore.public(t, bool(full)), "readout", t["id"])
                if not full
                else TaskStore.public(t, True)
            )
            if (t.get("certificate") or t.get("learn")) and not full:
                item["status"] = systemone.full_status(t)
            if t.get("labels") and not full:
                item["labels"] = systemone.labels_view(t)
            if not full and (note := systemone.calibration_note(t)):
                item["calibration_refit"] = note
            if not full and (note := systemone.head_note(t)):
                item["head_refit"] = note
            listed.append(item)
        return {
            "enabled": systemone.tasks_enabled,
            "head_engine": systemone.hidden_engine is not None,
            "fingerprint": store.fingerprint if store else None,
            "store": systemone.task_store_report(),
            "tasks": listed,
        }

    @app.get("/v1/tasks/{task_id}")
    def readout_task_one(task_id: str):
        """One task, with its status and the answer-mix monitor's facts when it is certified."""
        from decisio.serve.tasks import TaskStore

        store = systemone.task_store
        t = next((x for x in (store.by_key.values() if store else []) if x["id"] == task_id), None)
        if t is None:
            raise HTTPException(404, f"no task {task_id!r}")
        out = with_version(TaskStore.public(t), "readout", t["id"])
        if t.get("certificate") or t.get("learn"):
            out["status"] = systemone.full_status(t)
        if t.get("labels"):
            from decisio.readout.calibration import C_METHOD

            out["labels"] = systemone.labels_view(t)
            if t["calibration"].get("method") == C_METHOD and not head_applies(t):
                st = out.get("status") or {}
                if head_v2_applies(t) or t.get("learn"):
                    st["calibration"] = {"message": "Automatic refits do not apply to this setup yet."}
                elif not t.get("calibration_examples"):
                    st["calibration"] = {"message": "Automatic refits need re-registration."}
                else:
                    st["calibration"] = {
                        "last_refitted_at": None,
                        "fit_labels": 0,
                        "audit_labels": 0,
                        **(t.get("calibration_learning") or {}),
                    }
                out["status"] = st
        if note := systemone.calibration_note(t):
            out["calibration_refit"] = note
        if note := systemone.head_note(t):
            out["head_refit"] = note
        return JSONResponse(json.loads(json.dumps(out, default=float)))

    async def certify_readout(task_id: str, request: Request):
        from decisio.serve.tasks import TaskStore

        try:
            body = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise HTTPException(422, f"request body is not valid JSON: {e}")
        if not isinstance(body, dict) or not isinstance(body.get("examples"), list):
            raise HTTPException(
                422,
                "body: {'examples': [{'request', 'answer'}], optional 'alpha', 'delta', 'min_examples', "
                "'suspend_on_alert'}",
            )
        set_intent(request)
        refuse_adapter(body)
        store = systemone.task_store
        known = next((x for x in (store.by_key.values() if store else []) if x["id"] == task_id), None)
        # a task is certified again under the layout it was fitted under
        from decisio.serve.tasks import route_of

        examples, _ = parse_examples(
            body["examples"],
            layout=systemone.task_layout(known) if known else None,
            route=route_of(known) if known else None,
        )
        spec = {k: body[k] for k in ("alpha", "delta", "min_examples", "suspend_on_alert") if k in body}
        try:
            task = await run_in_threadpool(systemone.recertify_task, task_id, examples, spec)
        except KeyError:
            raise HTTPException(404, f"no task {task_id!r}")
        except ValueError as e:
            raise HTTPException(422, str(e))
        except TaskPersistError as e:
            raise not_saved(e)
        except Exception as e:
            raise_client_error(e)
            raise
        out = with_version(TaskStore.public(task), "readout", task["id"])
        out["status"] = systemone.full_status(task)
        return JSONResponse(json.loads(json.dumps(out, default=float)))

    certify_readout.__annotations__["request"] = Request
    app.post("/v1/tasks/{task_id}/certify")(certify_readout)

    # ---- labels from traffic (decisio.serve.labels; docs/tasks.md, "Labels from traffic") ----

    def labels_log_of(task_id: str):
        store = systemone.task_store
        t = next((x for x in (store.by_key.values() if store else []) if x["id"] == task_id), None)
        if t is None:
            raise HTTPException(404, f"no task {task_id!r}")
        log = systemone.labels_log(t)
        if log is None:
            raise HTTPException(
                409, f'task {task_id!r} does not take labels: register it with a labels block ("labels": true)'
            )
        return log

    def synced(log) -> dict:
        """Read what the log's place holds that this server has not (other replicas' answers and labels) before a
        route reads or writes. A place out of reach: 503 if this server has never read it, else the route goes on
        with what it holds and says `"synced": false`."""
        try:
            log.sync()
        except (TaskPersistError, OSError) as e:
            if not log.loaded:
                raise not_saved(e)
            return {"synced": False}
        return {}

    def durable() -> dict:
        return {} if systemone.labels_location != "memory" else {"durable": False}

    def labels_json(out: dict) -> JSONResponse:
        return JSONResponse(json.loads(json.dumps({**out, **durable()}, default=float)))

    def label_write(log, fn, arg):
        extra = synced(log)
        try:
            return {**fn(arg), **extra}
        except LB.LabelsReadOnly as e:
            raise HTTPException(409, str(e))
        except LB.LabelsError as e:
            raise HTTPException(422, str(e))
        except (TaskPersistError, OSError) as e:  # the events could not be written: nothing is reported accepted
            raise not_saved(e)

    @app.get("/v1/tasks/{task_id}/report")
    def readout_task_report(task_id: str):
        """Label confusion counts, metrics and example references for one registered task."""
        from decisio.serve.task_report import summarize

        store = systemone.task_store
        t = store.snapshot(task_id) if store else None
        if t is None:
            raise HTTPException(404, f"no task {task_id!r}")
        options = () if t.get("dynamic") else t["options"]
        log = systemone.labels_log(t, activate=False)
        if log is None:
            traffic = summarize((), options)
        else:
            try:
                log.sync()
            except (TaskPersistError, OSError) as e:
                # A stale replica may have missed an erasure.
                raise HTTPException(503, "the label store could not be read") from e
            traffic = log.report(options)
        registration = t.get("registration_report")
        if registration is None:
            registration = {"message": "registration data unavailable; re-register the task to get it"}
        return JSONResponse(
            {"id": task_id, "registration": registration, "traffic": {**traffic, "text_status": "text not stored"}},
            headers={"Cache-Control": "no-store"},
        )

    async def post_labels(task_id: str, request: Request):
        try:
            body = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise HTTPException(422, f"request body is not valid JSON: {e}")
        if not isinstance(body, dict):
            raise HTTPException(422, 'body: {"labels": [{"request_id" | "digest" | "state" | "text", "answer"}, ...]}')
        log = labels_log_of(task_id)
        return labels_json(await run_in_threadpool(label_write, log, log.post, body.get("labels")))

    post_labels.__annotations__["request"] = Request
    app.post("/v1/tasks/{task_id}/labels")(post_labels)

    @app.get("/v1/tasks/{task_id}/labels/queue")
    def labels_queue(task_id: str, limit: int = 20):
        """The drawn answers still to label, oldest first: request ids, never the text."""
        log = labels_log_of(task_id)
        extra = synced(log)
        return labels_json({**log.queue(limit), **extra})

    @app.get("/v1/tasks/{task_id}/labels/status")
    def labels_status(task_id: str):
        """Counts by state and slice, and the label need per alpha (0.05, 0.10, 0.01, 0.005)."""
        log = labels_log_of(task_id)
        extra = synced(log)
        return labels_json({**log.counts(), "need": log.need(), "epoch": log.epoch["epoch"],
                            "settings": log.settings, "budget": log.budget(), "typical": log.typical_status(),
                            **log.overview(),
                            **extra})  # fmt: skip

    async def decline_labels(task_id: str, request: Request):
        try:
            body = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise HTTPException(422, f"request body is not valid JSON: {e}")
        refs = body.get("request_ids") if isinstance(body, dict) else None
        if not isinstance(refs, list):
            raise HTTPException(422, 'body: {"request_ids": [...]}')
        log = labels_log_of(task_id)
        return labels_json(await run_in_threadpool(label_write, log, log.decline, refs))

    decline_labels.__annotations__["request"] = Request
    app.post("/v1/tasks/{task_id}/labels/decline")(decline_labels)

    async def put_label_settings(task_id: str, request: Request):
        """Change the label settings: a new epoch (the rows drawn before keep theirs)."""
        try:
            body = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise HTTPException(422, f"request body is not valid JSON: {e}")
        log = labels_log_of(task_id)

        def change(b):
            epoch = log.set_settings(b)  # what the log keeps from now on, said as the registration said it
            return {"epoch": epoch, "labels": LB.disclosure(epoch["settings"], systemone.labels_location)}

        out = await run_in_threadpool(label_write, log, change, body)
        return labels_json(out)

    put_label_settings.__annotations__["request"] = Request
    app.put("/v1/tasks/{task_id}/labels/settings")(put_label_settings)

    def set_callback(task_id: str, make) -> dict:
        """Change a task's marks callback in its record (`make(current) -> new or None`), written to the task store,
        so every replica reads it there; a task not in the average-error mode is a 409."""
        from decisio.serve import callbacks as CB

        log = labels_log_of(task_id)
        if not log.fdr:
            raise HTTPException(
                409, f'task {task_id!r} is not in the average-error mode (certify mode "average_error")'
            )
        t = systemone.task_store.snapshot(task_id)
        labels = dict(t["labels"])
        fdr = dict(labels["fdr"])
        try:
            cb = make(fdr.get("callback"))
        except CB.CallbackError as e:
            raise HTTPException(422, str(e)) from None
        if cb is None:
            fdr.pop("callback", None)
        else:
            fdr["callback"] = cb
        labels["fdr"] = fdr
        try:
            systemone.task_store.put({**t, "labels": labels})
        except (TaskPersistError, OSError) as e:
            raise not_saved(e)
        log.fdr = {**log.fdr, **({"callback": cb} if cb else {})}
        if cb is None:
            log.fdr.pop("callback", None)
        log.fdr_callback_url = cb["url"] if cb else None
        return {"callback": LB.callback_block(cb) if cb else None}

    async def put_callback(task_id: str, request: Request):
        """Set or change the marks callback's URL: a new secret, shown once in the answer."""
        from decisio.serve import callbacks as CB

        try:
            body = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise HTTPException(422, f"request body is not valid JSON: {e}")
        if not isinstance(body, dict) or set(body) != {"url"}:
            raise HTTPException(422, 'body: {"url": "https://..."}')

        def make(_):
            CB.public_addresses(body["url"])  # https, a public host (checked again at every delivery)
            return {"url": body["url"], "secret": CB.new_secret()}

        return await run_in_threadpool(set_callback, task_id, make)

    put_callback.__annotations__["request"] = Request
    app.put("/v1/tasks/{task_id}/labels/callback")(put_callback)

    @app.post("/v1/tasks/{task_id}/labels/callback/rotate")
    def rotate_callback(task_id: str):
        """A new secret for the marks callback, shown once; the old one stops signing at once."""
        from decisio.serve import callbacks as CB

        def make(cur):
            if not cur:
                raise HTTPException(
                    409, f"task {task_id!r} has no marks callback: set one with PUT .../labels/callback"
                )
            return {"url": cur["url"], "secret": CB.new_secret()}

        return set_callback(task_id, make)

    @app.delete("/v1/tasks/{task_id}/labels/callback")
    def delete_callback(task_id: str):
        """Turn the marks callback off (the marks stay in the status and the export)."""
        return set_callback(task_id, lambda cur: None)

    @app.delete("/v1/tasks/{task_id}/labels/{request_id}")
    def erase_label(task_id: str, request_id: str):
        """Erase one request's logged answers and labels: `erased` at once, `purged` once the bytes are gone."""
        log = labels_log_of(task_id)
        return labels_json(label_write(log, lambda rid: log.erase(request_id=rid), request_id))

    @app.delete("/v1/tasks/{task_id}/labels")
    def erase_labels_before(task_id: str, before: float | None = None):
        """Erase every answer served, and every label received, before `before` (seconds since the epoch)."""
        if before is None:
            raise HTTPException(422, "give ?before=<seconds since the epoch> (or erase one request by its id)")
        log = labels_log_of(task_id)
        return labels_json(label_write(log, lambda t: log.erase(before=t), before))

    @app.get("/v1/tasks/{task_id}/labels/export")
    def labels_export(task_id: str, view: str = "table", cutoff: float | None = None):
        """The label table as JSON lines. `view`: `table` (every logged question with every stored field, its draws,
        state and label), `eval` (the rows an evaluation slice drew: certificates and tests only), `fit` (the rows a
        fit may use, with their weights), or `cohort` (the evaluation rows drawn by `cutoff`, default now - due_days,
        each closed: labelled, expired or declined)."""
        from fastapi.responses import PlainTextResponse

        log = labels_log_of(task_id)
        stale = synced(log)
        views = {"table": log.table, "eval": log.eval_rows, "fit": log.fit_rows, "cohort": lambda: log.cohort(cutoff),
                 "marks": log.fdr_marks}  # fmt: skip
        if view not in views:
            raise HTTPException(422, f"view is one of {sorted(views)}")
        try:
            rows = views[view]()
        except LB.LabelsError as e:
            raise HTTPException(422, str(e))
        headers = {"x-decisio-warning": "the task store could not be read: this replica's own view"} if stale else {}
        return PlainTextResponse(
            "".join(json.dumps(r, default=float) + "\n" for r in rows),
            media_type="application/x-ndjson",
            headers=headers,
        )

    def metrics():
        """Per certified task, in Prometheus text format: state, answers, certified answers, answer-mix distance."""
        from fastapi.responses import PlainTextResponse

        return PlainTextResponse(systemone.metrics_text(), media_type="text/plain; version=0.0.4")

    if legacy_metrics:
        app.get("/metrics")(metrics)

    def import_readout_tasks(body: dict, request: Request):
        """Load tasks as `GET /v1/tasks?full=1` returns them (no re-scoring); refused when fitted under another model or
        rendering (re-register those from their examples). A task of either layout loads, and applies to the requests
        of its layout."""
        set_intent(request)
        store = systemone.task_store
        if store is None:
            raise HTTPException(422, "this server has no task store")
        tasks = body.get("tasks") if isinstance(body, dict) else None
        if not isinstance(tasks, list):
            raise HTTPException(422, "body: {'tasks': [<task as GET /v1/tasks?full=1 returns it>]}")
        stale = [t.get("id") for t in tasks if not store.applies(t)]
        if stale:
            images = any(isinstance(t, dict) and t.get("route") == IMAGE_ROUTE and t.get("id") in stale for t in tasks)
            raise HTTPException(
                422, f"fitted under another model or rendering{' or image setting' if images else ''}: {stale}"
            )
        for t in tasks:  # a context over the window is refused before any task is loaded
            ctx = t.get("context") if isinstance(t, dict) else None
            if isinstance(ctx, dict) and isinstance(ctx.get("text"), str):
                try:
                    systemone.context_record(ctx["text"], None)
                except ValueError as e:
                    raise HTTPException(422, f"task {t.get('id')!r}: {e}")
        try:
            store.load(tasks)
        except (KeyError, TypeError, ValueError) as e:
            raise HTTPException(422, f"not a task record: {e}")
        except TaskPersistError as e:
            raise not_saved(e)
        return {"loaded": [t["id"] for t in tasks]}

    import_readout_tasks.__annotations__["request"] = Request
    app.post("/v1/tasks/import")(import_readout_tasks)

    def remove_readout_task(task_id: str, request: Request):
        set_intent(request)
        try:
            removed = systemone.task_store is not None and systemone.task_store.remove(task_id)
        except TaskPersistError as e:
            raise not_saved(e)
        if not removed:
            raise HTTPException(404, f"no task {task_id!r}")
        systemone.learning.drop(task_id)  # its logged rows and versions go with it
        systemone.drop_labels(task_id)  # and its label log
        return {"removed": task_id}

    remove_readout_task.__annotations__["request"] = Request
    app.delete("/v1/tasks/{task_id}")(remove_readout_task)

    return app
