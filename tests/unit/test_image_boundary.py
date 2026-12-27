# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""A single question about a picture whose state the engine already registered sends no second warm-up
(decisio.serve.placed_images, `_image_boundary`), as a single text question does (vllm_engine._answer_separate).

A request's certified questions are read one at a time, each in its own engine call; on vLLM each call used to send the
state's warm-up again, one extra engine call per certified question. On the CPU stand-in with a cache hit unit set (as
the vLLM engine sets it) and an engine call that records its warm-ups and reports what it took from the cache:
  B1  the first question on a state warms it; the next questions on the same state and pictures do not
  B2  another picture on the same text is another state: it warms again
  B3  a question that found its state evicted (fewer cached tokens than the state's whole hit units) drops the key, so
      the next question warms it again
  B4  answers are the same with and without the registry
  B5  an engine with no hit unit (the Mac's, the stand-in as it is) warms on every question, as before
  uv run pytest -q tests/unit/test_image_boundary.py      (the Gemma 4 tokenizer downloads once)
"""

import io

import numpy as np
import pytest
from PIL import Image

from decisio.families import GEMMA4
from decisio.readout.letters import PromptFormat
from decisio.serve import image_marks as marks

FORMAT = PromptFormat(tail="spaced", slot="template", variants="summed", system_prompt=True, layout="header")
TAG = "0123456789abcdef"
STATE = "Photo:" + marks.mark(1, TAG) + "Title: Blue ceramic mug, 350 ml\nPrice: 12 EUR\n" + "Hand-made. " * 40
Q = {"kind": "noul", "instructions": "Does the photo show the listed item?"}


def picture(seed):
    rng = np.random.default_rng(seed)
    b = io.BytesIO()
    Image.fromarray(rng.integers(0, 255, (96, 96, 3), dtype=np.uint8), "RGB").save(b, "PNG")
    return Image.open(io.BytesIO(b.getvalue())).convert("RGB")


@pytest.fixture(scope="module")
def base():
    from decisio.serve.hf_letters import HFGemmaImageLettersEngine

    engine = HFGemmaImageLettersEngine(GEMMA4.model, kind="unified", budget=280, max_images=4, revision=GEMMA4.revision)
    engine.fmt, engine.family = FORMAT, GEMMA4
    return engine


class Recorder:
    """Wraps the stand-in's engine call: records each call's warm-ups, and reports `cached` tokens for its first row."""

    def __init__(self, engine, hit):
        self.engine, self.warms, self.cached = engine, [], None
        self.inner = type(engine).score_prompts
        engine.__dict__.pop("_boundary_lru", None)

    def __call__(self, rows, adapter=None, warm=(), **kw):
        self.warms.append(len(warm))
        probs, info = self.inner(self.engine, rows, adapter, warm, **kw)
        if self.cached is not None:
            info["cached_tokens"] = [self.cached] + [0] * (len(rows) - 1)
        return probs, info


@pytest.fixture
def recorded(base, monkeypatch):
    def make(hit):
        rec = Recorder(base, hit)
        monkeypatch.setattr(base, "score_prompts", rec)
        monkeypatch.setattr(base, "cache_hit_unit", hit, raising=False)
        return rec

    yield make
    base.__dict__.pop("_boundary_lru", None)


def ask(engine, seed=0):
    return engine.answer(STATE, [Q], images=[picture(seed)], tag=TAG)


def test_b1_a_registered_state_is_not_warmed_again(base, recorded):
    rec = recorded(16)
    rec.cached = 10_000  # every later question finds the whole state in the cache
    for _ in range(3):
        ask(base)
    assert rec.warms == [1, 0, 0]


def test_b2_another_picture_is_another_state(base, recorded):
    rec = recorded(16)
    rec.cached = 10_000
    ask(base, 0)
    ask(base, 1)
    ask(base, 0)
    assert rec.warms == [1, 1, 0]


def test_b3_an_evicted_state_is_warmed_again(base, recorded):
    rec = recorded(16)
    ask(base)
    rec.cached = 0  # the next question finds nothing cached: the state was evicted
    ask(base)
    rec.cached = 10_000
    ask(base)
    ask(base)
    assert rec.warms == [1, 0, 1, 0]


def test_b4_answers_are_the_same_with_and_without_the_registry(base, recorded):
    rec = recorded(None)
    plain = [ask(base)[0] for _ in range(2)]
    rec = recorded(16)
    rec.cached = 10_000
    kept = [ask(base)[0] for _ in range(2)]
    assert rec.warms == [1, 0]
    assert all(np.array_equal(np.asarray(k), np.asarray(p)) for k, p in zip(kept, plain))


def test_b5_no_hit_unit_warms_every_question(base, recorded):
    rec = recorded(None)
    for _ in range(3):
        ask(base)
    assert rec.warms == [1, 1, 1]
