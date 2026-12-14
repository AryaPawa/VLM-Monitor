"""Discarded-evidence mass (DEM): the erasure-aware signal added in plan v2.1.

Compression is an erasure channel whose erasure pattern the system knows. For any
post-encoder operator, the deployed system can run the first K decoder layers on the full
sequence (FastV already does, K=2) and read how much of the question-conditioned attention
fell on tokens it then discards:

    DEM_l(x, c) = sum_j a_l,j(x) * r_j(x, c) / sum_j a_l,j(x)

a_l,j : last-prompt-token attention (head-averaged) to visual token j at layer l of the
        FULL-budget pass (identical to the first-K-layer pass of the deployed system
        for l < K; deeper layers are an upper reference, reported separately)
r_j   : loss of token j under config c (1 dropped / 0 kept; pooling: relative residual)

A monitor that sees DEM is not a function of the kept tokens alone, so PRUDENT's
Proposition 2 (kept-token detectors cannot separate images that share kept tokens) does not
bound it. Extra features: share of the top-10% most-attended tokens that were discarded,
and the total visual attention mass at full budget.
"""
from __future__ import annotations

import numpy as np

DEM_FEATURES = ("dem_l0", "dem_l1", "dem_l2", "top10_dropped_l0", "vis_mass_l0")


def dem_features(attn: np.ndarray, resid: np.ndarray) -> np.ndarray:
    """attn: [n_layers_captured, N] from the full-budget pass; resid: [N] for this config."""
    attn = np.asarray(attn, dtype=np.float64)
    r = np.clip(np.asarray(resid, dtype=np.float64), 0, 1)
    if attn.ndim != 2 or attn.shape[1] != r.size:
        raise ValueError(f"attention {attn.shape} and residual {r.shape} disagree")
    feats = []
    for li in range(3):
        if li < attn.shape[0]:
            a = attn[li]
            s = a.sum()
            feats.append(float((a * r).sum() / s) if s > 0 else 0.0)
        else:
            feats.append(0.0)
    a0 = attn[0]
    k = max(1, int(round(0.1 * a0.size)))
    top = np.argsort(-a0)[:k]
    feats.append(float((r[top] >= 0.5).mean()))
    feats.append(float(a0.sum()))
    return np.array(feats)
