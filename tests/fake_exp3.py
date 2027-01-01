"""Made-up POPE cells for Experiment 3, with a known answer. Worlds (what the hidden state holds besides the answer, the confidence, the picture):
  nothing   no more than that                                                       -> both tests must say no
  question  the object asked about, and some objects are present far more often     -> test 1 must not say yes
  memory    how clearly visible the object was before the draw, which also shapes the answer -> no trace of the loss beyond the state before it
  evidence  the evidence that is left and how much is missing                        -> both tests must say yes
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from cra.exp3 import data as d3
from cra.models.operators import keep_count
from cra.runner.run_cells import cell_name
from cra.utils.chunkstore import pack_ragged
from tests.fake_results import write_cell

OBJECTS = [f"thing{i}" for i in range(12)]


def sig(x):
    return 1 / (1 + np.exp(-x))


def make_model(root: Path, model: str, pre: dict, world: str, seed: int, n: int = 1800, tokens: int = 64, layers: int = 2, wide: int = 0) -> None:
    """wide > 0: the 24 meaningful directions are spread over this many noisy columns, as in a real model (for timing)."""
    rng, width = np.random.default_rng(seed), 24
    mix = np.random.default_rng(2).normal(size=(width, wide)) if wide else None
    obj = rng.integers(0, len(OBJECTS), n)
    prior = np.linspace(0.08, 0.92, len(OBJECTS))[obj] if world == "question" else np.full(n, 0.45)
    there = rng.random(n) < prior
    ids, scene = [f"pope_adv:{i:05d}" for i in range(n)], rng.normal(size=(n, width)) * 0.5
    code = np.random.default_rng(1).normal(size=(len(OBJECTS), width)) * 0.7
    clear, cov = rng.normal(size=n) * (world == "memory"), []
    for i in range(n):  # a small or large object: some whole tokens, soft at the edge
        c = np.zeros(0)
        if there[i]:
            c = np.zeros(tokens)
            m = int(np.clip(np.ceil(np.exp(rng.normal(np.log(tokens / 40), 1.5))), 1, tokens // 2))
            at = rng.integers(0, tokens - m + 1)
            c[at:at + m] = rng.uniform(0.3, 1.0, m)
        cov.append(c.astype(np.float16))
    for op, b in [d3.FULL, *d3.configs(pre)]:
        if b == 1.0:
            share = np.where(there, 1.0, np.nan)
        elif op == "random":
            share = np.array([d3.drawn_share(c.astype(float), i, b) if c.size else np.nan for c, i in zip(cov, ids, strict=True)])
        else:
            share = np.where(there, rng.choice([0.0, 0.5, 1.0], n) * rng.uniform(0.3, 1, n), np.nan)
        left, z = np.where(there, share, 0.0), rng.normal(size=n)
        yes = rng.random(n) < np.where(there, sig(-1.5 + 4.0 * left + 2.5 * clear), 0.1)
        conf = sig(1.0 - z)
        H = rng.normal(size=(n, layers, width)) + scene[:, None]
        H[:, :, 0] += 6.0 * yes[:, None]
        H[:, 1, 1] += 2.0 * z
        if world == "question":
            H[:, 1] += code[obj]
        H[:, 1, 4] += 4.0 * clear
        if world == "evidence":
            H[:, 1, 2] += 4.0 * np.sqrt(left)
            H[:, 1, 3] += np.where(there, 3.0 * (1 - left), 0.0)
        if wide:
            H = (H @ mix + rng.normal(size=(n, layers, wide))).astype(np.float32)
        k = keep_count(b, tokens)
        recs = [{"item_id": ids[i], "task": "pope_adv", "cluster_id": f"pope_adv:c{i // 4}", "model": model, "operator": op, "budget": b,
                 "question": f"Is there a {OBJECTS[obj[i]]} in the image?", "gold": ["yes" if there[i] else "no"], "pred": "yes" if yes[i] else "no",
                 "pred_norm": "yes" if yes[i] else "no", "abstained": False, "correct": bool(yes[i] == there[i]), "failure": int(yes[i] != there[i]),
                 "failure_type": "none" if yes[i] == there[i] else "wrong", "first_tok_prob": float(conf[i]), "min_tok_prob": float(conf[i]),
                 "mean_tok_logprob": float(np.log(conf[i])), "first_entropy": float(-np.log(conf[i])), "p_yes": float(0.5 + (0.5 if yes[i] else -0.5) * conf[i]),
                 "p_no": float(0.5 - (0.5 if yes[i] else -0.5) * conf[i]), "n_gen_tokens": 2, "n_vis_full": tokens, "n_vis_kept": k, "seq_len": 40 + k,
                 "obj_kept_frac": float(share[i]) if there[i] else None, "obj_area_tokens": float(cov[i].sum()) if there[i] else None,
                 "meta": {"object": OBJECTS[obj[i]], "polarity": "yes" if there[i] else "no"}, "error": None} for i in range(n)]
        cdir = root / model / cell_name({"task": "pope_adv", "operator": op, "budget": b})
        write_cell(cdir, recs, H, [np.zeros(0)] * n, [np.zeros(0)] * n)
        p = cdir / "merged" / "arrays.npz"
        with np.load(p) as f:
            arrays = {k: f[k] for k in f.files if k not in ("hid_ans", "hid_vis")}
        arrays["rg_cov"], arrays["rg_cov__off"] = pack_ragged(cov, np.float16)  # the items are already in the order of their ids
        np.savez(p, **arrays)
