# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""Which bases answer Box questions (`Family.box`, `decisio.families.BOX_BASES`), on a fake engine (no model).

  Z1  the list the refusals and the docs name is the bases whose `--images on` server answers Box: the Gemma bases,
      Qwen3.5-4B and Qwen3.8-27B; Qwen3.5-9B is refused (EVAL_CARD.md 10.15: it answers plain pictures in pixels)
  Z2  a Box request on Qwen3.5-9B is a 422 naming the bases that answer one, before any other Box rule (also under
      "layout": "header" or orders 2)
  Z3  /health says `images.box` false on Qwen3.5-9B and true on Qwen3.8-27B and Qwen3.5-4B
  Z4  the 400 refusals of a server that cannot answer a Box name the same bases

  uv run pytest -q tests/unit/test_box_bases.py
"""

import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from decisio import families as F
from decisio.serve.systemone import BoxBaseRefused, BoxRequestError, SystemOne, add_routes
from decisio.serve.vllm_engine import images_facts


def png_b64():
    b = io.BytesIO()
    Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8), "RGB").save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()


class FakeTok:
    def encode(self, text, add_special_tokens=False):
        return [len(w) for w in str(text).split()]


class FakeImageEngine:
    """Just enough of an `--images on` engine for the Box rules: it says it reads images and writes boxes."""

    tok = FakeTok()
    multi_question = "sequential"
    pad_policy = "always"
    adapters = {}
    images_enabled = True
    box_enabled = True

    def __init__(self, family):
        self.family = family

    def facts(self):
        return {"engine": "fake", "base": self.family.key}

    def image_facts(self):
        return {"enabled": True, "budget": 1120, "max_images": 4, "route": "same engine"}

    def box(self, *a, **kw):  # never reached on a refused base
        raise AssertionError("a refused base must not read a Box")

    def box_blocked(self):
        return None


def box_body(**kw):
    return {
        "state": "The photo: PHOTO",
        "questions": {"mug": {"type": "box", "instructions": "the mug"}},
        "assets": {"PHOTO": {"type": "image", "format": "png", "data_base64": png_b64()}},
        **kw,
    }


def client_for(family):
    app = FastAPI()
    add_routes(app, SystemOne(FakeImageEngine(family), "decisio-test"))
    return TestClient(app, headers={"x-decisio-client": "test"})


def test_z1_the_named_bases_are_the_ones_that_answer_box():
    answering = {f.key for f in F.FAMILIES if f.image_route and f.box}
    gemma = {"gemma-4-12b", "gemma-4-12b-fp8", "gemma-4-31b", "gemma-4-31b-bf16"}
    assert answering == gemma | {"qwen3.5-4b", "qwen3.8-27b"}
    assert not F.QWEN35_9B.box and F.QWEN38_27B.box and F.QWEN35_4B.box
    assert all(f.key.startswith("gemma") for f in F.FAMILIES if f.box and f.image_route == "gemma")
    assert "Gemma 4" in F.BOX_BASES and "Qwen3.5-4B" in F.BOX_BASES and "Qwen3.8-27B" in F.BOX_BASES
    assert "9B" not in F.BOX_BASES


@pytest.mark.parametrize("extra", [{}, {"layout": "header"}, {"orders": 2}])
def test_z2_a_box_on_the_9b_is_a_422_naming_the_bases(extra):
    r = client_for(F.QWEN35_9B).post("/v1/systemone", json=box_body(**extra))
    assert r.status_code == 422, r.text
    d = r.json()["detail"]
    assert d["error_type"] == "api_usage_error"
    assert "qwen3.5-9b" in d["message"] and F.BOX_BASES in d["message"]


def test_z2_the_base_rule_comes_first_and_spares_the_27b():
    so9 = SystemOne(FakeImageEngine(F.QWEN35_9B), "decisio-test")
    with pytest.raises(BoxBaseRefused):
        so9.refuse_box_base()
    for fam in (F.QWEN38_27B, F.QWEN35_4B, F.GEMMA4):
        SystemOne(FakeImageEngine(fam), "decisio-test").refuse_box_base()  # no refusal
    assert issubclass(BoxBaseRefused, BoxRequestError)


def test_z3_health_says_box_per_base():
    so = SimpleNamespace(reads_images_itself=lambda: True)
    assert images_facts(FakeImageEngine(F.QWEN35_9B), None, so)["box"] is False
    assert images_facts(FakeImageEngine(F.QWEN38_27B), None, so)["box"] is True
    assert images_facts(FakeImageEngine(F.QWEN35_4B), None, so)["box"] is True


def test_z4_the_400_refusals_name_the_same_bases():
    eng = FakeImageEngine(F.QWEN38_27B)
    eng.images_enabled = False
    r = TestClient(_app(eng), headers={"x-decisio-client": "test"}).post("/v1/systemone", json=box_body())
    assert r.status_code == 400, r.text
    assert F.BOX_BASES in r.json()["detail"]["message"]


def _app(engine):
    app = FastAPI()
    add_routes(app, SystemOne(engine, "decisio-test"))
    return app
