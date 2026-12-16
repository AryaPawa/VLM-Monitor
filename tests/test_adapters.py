"""Exactness tests for the custom inference path (tiny random models, CPU, offline).

These are the CPU counterparts of the Exp 0 identity gate (cra.runner.verify_identity):
if they fail, no G0 number can be trusted.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from cra.models.operators import apply_operator
from tests.tiny_models import tiny_adapter

FAMILIES = ["llava", "qwen2_5_vl", "qwen3_vl"]
PROMPT = "is there a cat in the image ? answer using a single word or phrase ."


def _image(seed: int = 0, size=(56, 56)) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (*size, 3), dtype=np.uint8))


@pytest.fixture(scope="module", params=FAMILIES)
def adapter(request):
    return tiny_adapter(request.param)


def _identity(ad, enc):
    return apply_operator("identity", enc.vis, enc.deepstack, ad.visual_positions(enc), enc.grid, 1.0, "x")


def test_prefill_matches_stock_forward(adapter):
    img = _image(1)
    enc = adapter.encode(img, PROMPT)
    op = _identity(adapter, enc)
    embeds, pos, vis_mask, vis_orig, ds = adapter.assemble(enc, op)
    ours = adapter._run(embeds, pos, vis_mask, vis_orig, ds, None).logits
    ref = adapter.stock_last_logits(img, PROMPT)
    assert torch.allclose(ours, ref, atol=1e-5), float((ours - ref).abs().max())
    assert int(ours.argmax()) == int(ref.argmax())


def test_greedy_generate_matches_stock_generate(adapter):
    img = _image(2)
    enc = adapter.encode(img, PROMPT)
    g = adapter.generate(enc, _identity(adapter, enc), max_new_tokens=6)
    ref = adapter.stock_generate(img, PROMPT, max_new_tokens=6)
    assert g.text == ref
    assert 1 <= g.n_forwards <= 6


def test_stock_reference_ignores_checkpoint_sampling_config():
    """Qwen2.5-VL-7B-Instruct's generation_config.json sets do_sample=True, temperature=1e-6 and
    repetition_penalty=1.05. The stock reference must still be plain greedy, or long numbers
    drift (the 15 Dec identity-gate failure on PlotQA). Fails if either setting leaks through."""
    ad = tiny_adapter("qwen2_5_vl")
    gc = ad.model.generation_config
    gc.do_sample, gc.temperature, gc.repetition_penalty = True, 1e-6, 1.05
    prompt = "how many 2 3 4 dog ? answer using a single word or phrase ."
    for s in range(8):
        img = _image(20 + s)
        enc = ad.encode(img, prompt)
        ours = ad.generate(enc, _identity(ad, enc), max_new_tokens=10, want_answer_hidden=False).text
        assert ours == ad.stock_generate(img, prompt, max_new_tokens=10)
    assert ad.generation_config_overrides()["repetition_penalty"] == 1.05


def test_fastv_keep_all_equals_identity(adapter):
    img = _image(3)
    enc = adapter.encode(img, PROMPT)
    pos = adapter.visual_positions(enc)
    ident = adapter.generate(enc, _identity(adapter, enc), max_new_tokens=1)
    full = apply_operator("fastv", enc.vis, enc.deepstack, pos, enc.grid, 1.0, "x", K=2)
    fv = adapter.generate(enc, full, max_new_tokens=1)
    assert fv.n_vis_kept == enc.vis_end - enc.vis_start
    assert abs(fv.first_top_prob - ident.first_top_prob) < 1e-4
    assert fv.token_ids[0] == ident.token_ids[0]


def test_fastv_kept_set_is_fixed_after_prefill(adapter):
    img = _image(4)
    enc = adapter.encode(img, PROMPT)
    pos = adapter.visual_positions(enc)
    n = enc.vis_end - enc.vis_start
    op = apply_operator("fastv", enc.vis, enc.deepstack, pos, enc.grid, 0.25, "x", K=2)
    g = adapter.generate(enc, op, max_new_tokens=4, capture_layers=(1,))
    assert g.n_vis_kept == op.fastv.keep_k
    assert op.fastv.kept_orig is None  # the operator spec is never mutated
    assert g.resid.shape == (n,) and int((g.resid == 0).sum()) == g.n_vis_kept
    # the kept set is the top-k of layer K-1 last-row attention over visual tokens
    a = g.attn[1].numpy()
    top = set(np.argsort(-a, kind="stable")[: g.n_vis_kept].tolist())
    assert top == set(g.kept_orig.cpu().numpy().tolist())


def test_attention_capture_matches_eager(adapter):
    """Our SDPA capture of the last-row attention equals eager attention probabilities."""
    img = _image(5)
    enc = adapter.encode(img, PROMPT)
    op = _identity(adapter, enc)
    g = adapter.generate(enc, op, max_new_tokens=1, capture_layers=(0, 1))
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    text = adapter.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = adapter.processor(text=[text], images=[img], return_tensors="pt")
    inputs.pop("token_type_ids", None)
    model = adapter.model
    old = model.config._attn_implementation
    model.set_attn_implementation("eager")
    try:
        with torch.inference_mode():
            out = model(**inputs, use_cache=False, output_attentions=True)
    finally:
        model.set_attn_implementation(old)
    for li in (0, 1):
        ref = out.attentions[li][0, :, -1, enc.vis_start:enc.vis_end].float().mean(0)
        assert torch.allclose(g.attn[li], ref, atol=1e-5), float((g.attn[li] - ref).abs().max())
        assert torch.all(g.attn[li] >= 0)


@pytest.mark.parametrize("name", ["random", "pool", "divprune", "fastv"])
def test_compressed_runs_and_budget(adapter, name):
    img = _image(6, size=(84, 84))
    enc = adapter.encode(img, PROMPT)
    pos = adapter.visual_positions(enc)
    n = enc.vis_end - enc.vis_start
    op = apply_operator(name, enc.vis, enc.deepstack, pos, enc.grid, 0.25, "item-1", K=2)
    g = adapter.generate(enc, op, max_new_tokens=3, capture_layers=(1,), hidden_layers=(2, adapter.n_layers))
    assert 1 <= g.n_vis_kept < n
    assert g.hidden_last.shape[0] == 2 and torch.isfinite(g.hidden_last).all()
    assert g.attn[1].shape == (n,)
    assert np.all((g.resid >= 0) & (g.resid <= 1 + 1e-6))


@pytest.mark.parametrize("name", ["identity", "fastv", "pool", "random"])
def test_kv_cache_equals_full_recompute(adapter, name):
    """The cached decode must compute the same function as re-running the whole sequence."""
    img = _image(7, size=(84, 84))
    enc = adapter.encode(img, PROMPT)
    pos = adapter.visual_positions(enc)
    budget = 1.0 if name == "identity" else 0.25
    op = apply_operator(name, enc.vis, enc.deepstack, pos, enc.grid, budget, "item-kv", K=2)
    hl = (2, adapter.n_layers)
    a = adapter.generate(enc, op, max_new_tokens=5, hidden_layers=hl, use_cache=True)
    b = adapter.generate(enc, op, max_new_tokens=5, hidden_layers=hl, use_cache=False)
    assert a.token_ids == b.token_ids and a.text == b.text
    assert np.allclose(a.token_probs, b.token_probs, atol=1e-5)
    assert torch.allclose(a.hidden_ans, b.hidden_ans, atol=1e-4)
    assert a.n_forwards == b.n_forwards
    sample = {"temperature": 0.7, "top_p": 0.95}
    sa = adapter.generate(enc, op, 4, sample=sample, seed=11, use_cache=True)
    sb = adapter.generate(enc, op, 4, sample=sample, seed=11, use_cache=False)
    assert sa.token_ids == sb.token_ids


def test_shared_prefill_sampling_equals_separate_calls(adapter):
    img = _image(8)
    enc = adapter.encode(img, PROMPT)
    op = _identity(adapter, enc)
    sample = {"temperature": 0.9, "top_p": 0.95}
    seeds = [3, 4, 5, 6, 7]
    shared = adapter.sample_texts(enc, op, 4, sample, seeds)
    separate = [adapter.generate(enc, op, 4, sample=sample, seed=s, want_answer_hidden=False).text for s in seeds]
    assert shared == separate
