# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the decisio project
"""Images on a Mac for Qwen3.5-4B (`--backend mlx --images on`, decisio.serve.mlx_qwen_images) on a tiny random model of
the architecture (mlx-vlm's `qwen3_5`, built here with random weights: no weights are downloaded), under the real
Qwen3.5-4B tokenizer and image processor. Apple silicon with the `mlx-images` extra only: the engine tests are skipped
where mlx-vlm is not installed; the position rule and the refusals that need no MLX run everywhere.

  X1  the M-RoPE positions: text at its own index on all three axes, a picture's tokens at its start plus their
      (frame, row, column), the text after it from the largest plus one; equal to mlx-vlm's `get_rope_index`
  X2  placement, scope and usage are the vLLM route's: the engine's prompts are the expected ones, a question's image
      is in its row alone
  X3  a read equals a cold one-piece forward of the whole prompt by mlx-vlm's language model at mlx-vlm's own
      positions: a state's picture read once and continued from the prefix cache, a question's own picture after the
      cached prefix, and a prompt read in chunks (against one piece on the CPU)
  X4  the prefix cache keeps a state with its pictures: a second read is a hit with the same answer
  X5  M-RoPE matters: the same prompt at plain positions (the cache's length) answers differently
  X6  the vision weights: the add-on in the conversion's own folder is found and checked; refusals
  X7  the budget: the engine's pixel bounds follow it, and its tokens are the processor's at every budget
  X8  Box's greedy decode (`generate_rows`): every step equals a cold one-piece forward of the prompt and the tokens
      generated so far at mlx-vlm's positions; a state's picture read once and continued from the prefix cache gives
      the same steps as a cold read; a question's own picture; a stop token ends the row

  uv run pytest -q tests/unit/test_mlx_qwen_images.py
"""

import json

import numpy as np
import pytest
from PIL import Image

from decisio.families import QWEN35_4B
from decisio.readout.letters import PromptFormat
from decisio.serve import image_marks as marks
from decisio.serve.mlx_qwen_images import mrope_positions

FORMAT = PromptFormat(tail="spaced", slot="template", variants="summed", system_prompt=True, layout="header")
TAG = "0123456789abcdef"
STATE = "Photo:" + marks.mark(1, TAG) + "Title: Blue ceramic mug, 350 ml\nPrice: 12 EUR"
QS = [
    {"kind": "noul", "instructions": "Does the photo show the listed item?"},
    {"kind": "choice", "instructions": "Which colour is the mug?", "options": ["blue", "red", "white"]},
]
IMG = 248056


def picture(w=64, h=64, seed=0):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8), "RGB")


# ---- X1 --------------------------------------------------------------------------------------------------------------


def test_x1_the_position_rule():
    ids = [1, 2, IMG, IMG, IMG, IMG, IMG, IMG, 3, 4]  # one picture of 2 x 3 tokens (a 4 x 6 patch grid)
    pos = mrope_positions(ids, IMG, [(1, 4, 6)], 2)
    assert pos[:, :2].tolist() == [[0, 1]] * 3
    assert pos[0, 2:8].tolist() == [2] * 6
    assert pos[1, 2:8].tolist() == [2, 2, 2, 3, 3, 3] and pos[2, 2:8].tolist() == [2, 3, 4, 2, 3, 4]
    assert pos[:, 8:].tolist() == [[5, 6]] * 3  # after the picture: 2 + max(1, 2, 3)
    assert mrope_positions([5, 6, 7], IMG, [], 2).tolist() == [[0, 1, 2]] * 3
    with pytest.raises(ValueError, match="does not match"):
        mrope_positions([1, IMG, IMG, 2], IMG, [(1, 4, 6)], 2)
    with pytest.raises(ValueError, match="differ"):
        mrope_positions([1, 2], IMG, [(1, 2, 2)], 2)


def test_x1_the_rule_is_mlx_vlms(mlx_stack):
    from mlx_vlm.models.qwen3_5.language import LanguageModel

    mx = mlx_stack
    grids = [(1, 4, 6), (1, 8, 2), (1, 2, 2)]
    ids = [7, 248053] + [IMG] * 6 + [248054, 9, 9, 248053] + [IMG] * 4 + [248054, 11, 248053, IMG, 248054, 12]
    cfg = type("C", (), {})()
    cfg.vision_config = type("V", (), {"spatial_merge_size": 2})()
    cfg.image_token_id, cfg.video_token_id, cfg.vision_start_token_id = IMG, 248057, 248053
    fake = type("L", (), {"config": cfg})()
    ref, _ = LanguageModel.get_rope_index(fake, mx.array([ids]), mx.array(grids))
    assert np.array(ref)[:, 0, :].tolist() == mrope_positions(ids, IMG, grids, 2).tolist()


# ---- the engine on a tiny random model -------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def mlx_stack():
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_vlm")
    pytest.importorskip("mlx_lm")
    return mx


def make(tmp_path_factory, prefill_step=2048, cache_mb=256, seed=0, text=None):
    from decisio.serve.mlx_qwen_images import MLXQwenImageLettersEngine

    d = tmp_path_factory.mktemp("tiny_qwen_images")
    e = MLXQwenImageLettersEngine(
        str(d),
        max_images=4,
        random={"seed": seed, "text": text or {}},
        family=QWEN35_4B,
        prefill_step=prefill_step,
        prefix_cache_mb=cache_mb,
        memory_limit_gb=0,
    )
    e.fmt, e.family, e.pad_policy = FORMAT, QWEN35_4B, "none"
    return e


@pytest.fixture(scope="module")
def engine(tmp_path_factory, mlx_stack):
    return make(tmp_path_factory)


def one_piece(e, ids_exp, images, labels, plain=False, hidden=False):
    """The label probabilities of a cold one-piece read of the expanded ids by mlx-vlm's language model, the pictures'
    features from its vision tower and the positions from its own `get_rope_index` (`plain`: the cache's length)."""
    from decisio.readout.letters import allowed_ids, is_grouped, label_log_softmax

    mx = e._mx
    lm = e.model.language_model
    emb = lm.model.embed_tokens(mx.array([ids_exp]))
    pieces, at, k, i = [], 0, 0, 0
    grids = []
    while i < len(ids_exp):
        if ids_exp[i] == e.image_token_id:
            j = i
            while j < len(ids_exp) and ids_exp[j] == e.image_token_id:
                j += 1
            px, grid, _ = e._processed(images[k])
            grids.append(grid)
            pieces += [emb[:, at:i], e._features(px, grid).astype(emb.dtype)[None]]
            at, i, k = j, j, k + 1
        else:
            i += 1
    pieces.append(emb[:, at:])
    x = mx.concatenate(pieces, axis=1)
    if plain:
        pos = None
    else:
        pos, _ = lm.get_rope_index(mx.array([ids_exp]), mx.array(grids) if grids else None)
    h = lm.model(mx.array([ids_exp]), inputs_embeds=x, cache=e.model.make_cache(), position_ids=pos)[0, -1]
    if hidden:
        return np.array(h.astype(mx.float32))
    z = np.array(e._head(h[None])[0][mx.array(allowed_ids(labels))].astype(mx.float32), dtype=np.float64)
    lp = label_log_softmax(z, labels) if is_grouped(labels) else z - np.log(np.exp(z - z.max()).sum()) - z.max()
    p = np.exp(lp - lp.max())
    return p / p.sum()


def expanded_rows(e, state, images, questions):
    rows, p_sent, _, state_found, row_found, _, _ = e._prepare_images(state, images, questions, TAG)
    out = []
    for (ids, lab), found in zip(rows, row_found):
        out.append(
            (e._expand(ids, [e._processed(images[i - 1])[2] for i in found]), [images[i - 1] for i in found], lab)
        )
    return out, p_sent


# ---- X2 --------------------------------------------------------------------------------------------------------------


def test_x2_the_arithmetic_is_the_processors(engine):
    for w, h in [(64, 64), (96, 32), (1536, 1024), (33, 17), (4000, 5000), (10, 10)]:
        img = picture(w, h)
        _, grid, n = engine._processed(img)
        assert engine._planned(img)[1:] == (grid, n) and n == engine.pad_tokens(img), (w, h)


def test_x2_prompts_and_scope_are_the_vllm_routes(engine):
    img = picture(64, 96)
    q = [QS[0], {"kind": "noul", "instructions": f"Is {marks.mark(2, TAG)} the same mug?"}]
    p, info = engine.answer(STATE, q, images=[img, picture(32, 32, 1)], tag=TAG)
    assert len(p) == 2
    assert info["engine_prompt_tokens"] == info["expected_prompt_tokens"]
    rows, _ = expanded_rows(engine, STATE, [img, picture(32, 32, 1)], q)
    assert rows[0][0].count(engine.image_token_id) == engine.pad_tokens(img)
    assert rows[1][0].count(engine.image_token_id) == engine.pad_tokens(img) + engine.pad_tokens(picture(32, 32, 1))
    assert info["image_tokens"] == [engine.image_tokens(img), engine.image_tokens(picture(32, 32, 1))]


# ---- X3, X4, X5 ------------------------------------------------------------------------------------------------------


def test_x3_reads_equal_a_cold_one_piece_forward(tmp_path_factory, mlx_stack):
    e = make(tmp_path_factory, seed=3)
    imgs = [picture(64, 96, 0), picture(96, 32, 1)]
    q = [QS[1], {"kind": "noul", "instructions": f"Does {marks.mark(2, TAG)} show the same mug?"}]
    got, info = e.answer(STATE, q, images=imgs, tag=TAG)
    assert info["prefix_cache_hit"] is False
    rows, _ = expanded_rows(e, STATE, imgs, q)
    for (ids, pics, lab), p in zip(rows, got):
        assert np.allclose(p, one_piece(e, ids, pics, lab), atol=2e-5), (p, one_piece(e, ids, pics, lab))
    # chunked: a prefill step shorter than the prompt (chunks never end inside an image block), against one piece.
    # On the CPU: a Metal float32 matmul rounds a row differently by the number of rows it is read with (since mlx
    # 0.33.0 fewer than 16 rows take a vector kernel, more take the GEMM), about 1e-3 of a value on an M5, which this
    # random model carries to the answer; on the CPU a row is the same at any count, so the chunking alone is compared.
    mx = mlx_stack
    with mx.stream(mx.cpu):
        whole, _ = make(tmp_path_factory, seed=3).answer(STATE, q, images=imgs, tag=TAG)
        chunked, _ = make(tmp_path_factory, prefill_step=7, seed=3).answer(STATE, q, images=imgs, tag=TAG)
    for a, b in zip(whole, chunked):
        assert np.allclose(a, b, rtol=0, atol=1e-6), (a, b)


def test_x4_the_prefix_cache_keeps_a_state_with_its_pictures(engine):
    img = picture(64, 64, 5)
    first, a = engine.answer(STATE, QS, images=[img], tag=TAG)
    again, b = engine.answer(STATE, QS, images=[img], tag=TAG)
    assert b["prefix_cache_hit"] is True
    for x, y in zip(first, again):
        assert np.array_equal(x, y)
    other, c = engine.answer(STATE, QS, images=[picture(64, 64, 6)], tag=TAG)  # same size, other pixels
    assert c["prefix_cache_hit"] is False


def test_x5_m_rope_matters(tmp_path_factory, mlx_stack):
    # a model whose rotary covers every dimension of its heads, in three sections (time, height, width)
    rope = {"rope_type": "default", "rope_theta": 10000, "partial_rotary_factor": 1.0, "mrope_interleaved": True}
    e = make(tmp_path_factory, seed=4, text={"head_dim": 32, "rope_parameters": {**rope, "mrope_section": [4, 6, 6]}})
    img = picture(96, 64, 2)
    rows, _ = expanded_rows(e, STATE, [img], [QS[1]])
    ids, pics, lab = rows[0]
    got, _ = e.answer(STATE, [QS[1]], images=[img], tag=TAG)
    assert np.allclose(got[0], one_piece(e, ids, pics, lab), atol=2e-5)
    # the final state moves well beyond rounding (a read against itself differs by 0) when the positions are the cache's
    # length; the tiny random model's letters are near uniform, so the state is where the difference shows
    a, b = (one_piece(e, ids, pics, lab, plain=plain, hidden=True) for plain in (False, True))
    assert np.array_equal(a, one_piece(e, ids, pics, lab, hidden=True))
    assert np.linalg.norm(a - b) / np.linalg.norm(a) > 1e-3


def test_x5_text_requests_take_the_text_route(engine):
    state = {"ticket": "Order 5521 arrived with a cracked screen."}
    p, info = engine.answer(state, QS)
    rows = engine._prepare_separate(state, QS)[0]
    for (ids, lab), got in zip(rows, p):
        assert np.allclose(got, one_piece(engine, list(ids), [], lab), atol=2e-5)


# ---- X6 --------------------------------------------------------------------------------------------------------------


def addon_folder(d, payload=b""):
    header = json.dumps({"model.visual.x": {"dtype": "BF16", "shape": [0], "data_offsets": [0, 0]}}).encode()
    (d / "vision.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + payload)
    (d / "vision_config.json").write_text(json.dumps({"model_type": "qwen3_5", "vision_config": {"depth": 1}}))


def test_x6_the_add_on_in_the_conversions_folder(tmp_path, monkeypatch):
    from dataclasses import replace

    from decisio.serve import mlx_vision

    monkeypatch.setenv("DECISIO_MLX_VISION_DIR", str(tmp_path / "merged"))

    d = tmp_path / "conv"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "text_config": {"hidden_size": 2560}}))
    header = json.dumps({"language_model.model.norm.weight": {"dtype": "BF16", "shape": [0], "data_offsets": [0, 0]}})
    (d / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header.encode())
    (d / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"language_model.model.norm.weight": "model.safetensors"}})
    )
    assert not mlx_vision.has_vision(d)
    addon_folder(d)
    fam = replace(
        QWEN35_4B,
        vision_addon_sha256=mlx_vision.sha256_of(d / "vision.safetensors"),
        vision_addon_config_sha256=mlx_vision.sha256_of(d / "vision_config.json"),
        vision_addon_revision="",
    )
    out, facts = mlx_vision.prepare(d, fam)
    assert facts["source"] == "add-on" and facts["file"] == str(d / "vision.safetensors")
    merged = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    assert merged["model.visual.x"] == "vision.safetensors" and json.loads((out / "config.json").read_text())[
        "vision_config"
    ] == {"depth": 1}
    # a file that differs from the pin is refused
    bad = replace(fam, vision_addon_sha256="0" * 64)
    with pytest.raises(mlx_vision.ImagesRefused, match="not the one this decisio release is pinned to"):
        mlx_vision.prepare(d, bad)
    # not in the folder and the repository not pinned: refused, naming --vision-weights
    (d / "vision.safetensors").unlink()
    with pytest.raises(mlx_vision.ImagesRefused, match="--vision-weights"):
        mlx_vision.prepare(d, fam)


def test_x6_another_architecture_is_refused(tmp_path):
    from decisio.serve import mlx_vision

    d = tmp_path / "conv"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": "qwen3_5_moe"}))
    assert "reads pictures as 'qwen3_5'" in mlx_vision.architecture_refusal(d, QWEN35_4B)


# ---- X7 --------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("budget", marks.BUDGETS)
def test_x7_the_budget_sets_the_processors_bounds_and_tokens(engine, budget):
    from decisio.serve.qwen_images import budget_bounds

    old = engine.image_budget
    try:
        engine._apply_budget(budget)
        assert engine.pixel_bounds() == budget_bounds(budget, 65_536) and engine.image_facts()["budget"] == budget
        for w, h in [(64, 64), (1536, 1024), (1920, 1080), (4000, 5000)]:
            img = picture(w, h)
            _, grid, n = engine._processed(img)  # the processor's own run, with the engine's bounds
            assert engine._planned(img)[1:] == (grid, n) and n == engine.pad_tokens(img) <= budget, (budget, w, h)
    finally:
        engine._apply_budget(old)


# ---- X8 --------------------------------------------------------------------------------------------------------------


def naive_steps(e, ids_exp, images, n, top):
    """Greedy decoding by a cold one-piece forward of the whole sequence at every step (mlx-vlm's own positions)."""
    mx = e._mx
    lm = e.model.language_model
    seq, out = list(ids_exp), []
    for _ in range(n):
        emb = lm.model.embed_tokens(mx.array([seq]))
        pieces, at, k, i, grids = [], 0, 0, 0, []
        while i < len(seq):
            if seq[i] == e.image_token_id:
                j = i
                while j < len(seq) and seq[j] == e.image_token_id:
                    j += 1
                px, grid, _ = e._processed(images[k])
                grids.append(grid)
                pieces += [emb[:, at:i], e._features(px, grid).astype(emb.dtype)[None]]
                at, i, k = j, j, k + 1
            else:
                i += 1
        pieces.append(emb[:, at:])
        x = mx.concatenate(pieces, axis=1)
        pos, _ = lm.get_rope_index(mx.array([seq]), mx.array(grids) if grids else None)
        h = lm.model(mx.array([seq]), inputs_embeds=x, cache=e.model.make_cache(), position_ids=pos)[0, -1]
        z = e._head(h[None])[0].astype(mx.float32)
        lp = np.array(z - mx.logsumexp(z), dtype=np.float64)
        best = np.argsort(-lp, kind="stable")[:top]
        out.append([(int(i), float(lp[i])) for i in best])
        seq.append(int(best[0]))
    return out


def generated(e, rows, row_images, prefix, n=4, top=5):
    row_mm = [{"image": list(im)} for im in row_images]
    row_ids = [{"image": [marks_id(i) for i in im]} for im in row_images]
    gens, info = e.generate_rows(
        [r for r, _ in rows], row_mm=row_mm, row_mm_uuids=row_ids, max_tokens=n, top=top, prefix=prefix
    )
    return [[[(e.tok.convert_tokens_to_ids(t), lp) for t, lp in top_] for _, top_ in g] for g in gens], info


def marks_id(img):
    from decisio.serve.placed_images import image_id

    return image_id(img)


def box_rows(e, state, images, questions):
    rows, p_sent, _, state_found, row_found, _, _ = e._prepare_images(state, images, questions, TAG)
    return [(ids, lab) for ids, lab in rows], p_sent, [[images[i - 1] for i in f] for f in row_found]


def test_x8_greedy_steps_equal_a_cold_forward_of_the_whole_sequence(tmp_path_factory, mlx_stack):
    e = make(tmp_path_factory, seed=7)
    imgs = [picture(64, 96, 0), picture(96, 32, 1)]
    q = [QS[0], {"kind": "noul", "instructions": f"Does {marks.mark(2, TAG)} show the same mug?"}]
    rows, p_sent, row_images = box_rows(e, STATE, imgs, q)
    got, info = generated(e, rows, row_images, p_sent)
    assert info["generated_tokens"] == [4, 4] and info["engine_prompt_tokens"][0] < info["engine_prompt_tokens"][1]
    exp_rows, _ = expanded_rows(e, STATE, imgs, q)
    for g, (ids_exp, pics, _) in zip(got, exp_rows):
        want = naive_steps(e, ids_exp, pics, 4, 5)
        for a, b in zip(g, want):
            assert [t for t, _ in a] == [t for t, _ in b]
            assert np.allclose([lp for _, lp in a], [lp for _, lp in b], atol=1e-3), (a, b)


def test_x8_a_cached_prefix_gives_the_cold_steps(tmp_path_factory, mlx_stack):
    e = make(tmp_path_factory, seed=8)
    img = picture(64, 64, 3)
    rows, p_sent, row_images = box_rows(e, STATE, [img], QS)
    cold, a = generated(e, rows, row_images, p_sent)
    assert a["cached_tokens"][0] > 0
    warm, _ = generated(e, rows, row_images, p_sent)  # the second read takes the prefix from the cache
    assert cold == warm
    fresh = make(tmp_path_factory, seed=8)  # and a server that never cached it
    again, _ = generated(fresh, rows, row_images, p_sent)
    assert again == cold
    # one row alone (no sharing to speak of): the same steps as inside the pair
    solo, _ = generated(e, rows[:1], row_images[:1], p_sent)
    assert solo[0] == cold[0]


def test_x8_a_stop_token_ends_a_row(tmp_path_factory, mlx_stack):
    e = make(tmp_path_factory, seed=9)
    img = picture(64, 64, 4)
    rows, p_sent, row_images = box_rows(e, STATE, [img], QS)
    first, _ = generated(e, rows[:1], row_images[:1], p_sent, n=1)
    stop = first[0][0][0][0]  # the model's own first token, made the stop token
    e.tok.__class__  # the tokenizer's eos is the engine's stop; patch it for the row
    old = e.tok.eos_token_id
    e.tok.eos_token_id = stop
    try:
        steps, info = generated(e, rows[:1], row_images[:1], p_sent, n=6)
    finally:
        e.tok.eos_token_id = old
    assert len(steps[0]) == 1 and info["generated_tokens"] == [1]


def test_x8_an_adapter_is_refused(engine):
    with pytest.raises(ValueError, match="no adapters"):
        engine.generate_rows([[1, 2]], adapter="x")
