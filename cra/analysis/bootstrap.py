"""Paired image-cluster bootstrap and Holm correction (plan v2, Section 11).

Resampling unit = image cluster, drawn with replacement WITHIN each resampling stratum
(the task), so the task mix is fixed; a cluster must lie in exactly one resampling stratum. Every monitor is evaluated on the same resample
(paired). Statistics are computed with integer item weights, which makes each resample
O(n) after a single sort.
"""
from __future__ import annotations

import numpy as np


class WeightedAUROC:
    """AUROC with item weights; scores are sorted once, every call is O(n)."""

    def __init__(self, y, s):
        y = np.asarray(y).astype(int)
        s = np.asarray(s, dtype=float)
        if np.isnan(s).any():
            raise ValueError("NaN scores")
        order = np.argsort(s, kind="mergesort")
        self.y = y[order]
        self.order = order
        _, self.group = np.unique(s[order], return_inverse=True)
        self.n_groups = int(self.group.max()) + 1 if s.size else 0

    def __call__(self, w) -> float:
        w = np.asarray(w, dtype=float)[self.order]
        wp = np.where(self.y == 1, w, 0.0)
        wn = np.where(self.y == 0, w, 0.0)
        P, N = wp.sum(), wn.sum()
        if P <= 0 or N <= 0:
            return float("nan")
        gp = np.bincount(self.group, weights=wp, minlength=self.n_groups)
        gn = np.bincount(self.group, weights=wn, minlength=self.n_groups)
        neg_below = np.concatenate([[0.0], np.cumsum(gn)[:-1]])
        return float((gp * (neg_below + 0.5 * gn)).sum() / (P * N))


class StratifiedWeightedAUROC:
    """Within-stratum pairs only, strata weighted by (weighted) n1*n0."""

    def __init__(self, y, s, strata):
        y = np.asarray(y).astype(int)
        strata = np.asarray(strata)
        self.parts = []
        for g in np.unique(strata):
            m = np.flatnonzero(strata == g)
            self.parts.append((m, WeightedAUROC(y[m], np.asarray(s)[m]), y[m]))

    def __call__(self, w) -> float:
        w = np.asarray(w, dtype=float)
        num = den = 0.0
        for m, f, ym in self.parts:
            wm = w[m]
            n1, n0 = wm[ym == 1].sum(), wm[ym == 0].sum()
            if n1 <= 0 or n0 <= 0:
                continue
            num += f(wm) * n1 * n0
            den += n1 * n0
        return num / den if den > 0 else float("nan")


def cluster_weights(clusters, strata, n_boot: int, seed: int) -> np.ndarray:
    """[n_boot, n_items] integer weights = multiplicity of each item's cluster."""
    clusters = np.asarray(clusters)
    strata = np.asarray(strata)
    rng = np.random.default_rng(seed)
    n = clusters.size
    pairs = np.unique(np.stack([clusters.astype(str), strata.astype(str)]), axis=1)
    if np.unique(pairs[0]).size != pairs.shape[1]:
        raise ValueError("a cluster spans several resampling strata: resample by a coarser stratum "
                         "(e.g. task), otherwise its items get independent weights")
    W = np.zeros((n_boot, n), dtype=np.float32)
    for g in np.unique(strata):
        m = np.flatnonzero(strata == g)
        uc, inv = np.unique(clusters[m], return_inverse=True)
        k = uc.size
        draws = rng.integers(0, k, size=(n_boot, k))
        for b in range(n_boot):
            counts = np.bincount(draws[b], minlength=k)
            W[b, m] = counts[inv]
    return W


def bootstrap_stats(stat_fns: dict, W: np.ndarray) -> dict[str, np.ndarray]:
    return {name: np.array([fn(w) for w in W]) for name, fn in stat_fns.items()}


def summarize_delta(point: float, boots: np.ndarray, alpha: float = 0.05) -> dict:
    b = boots[~np.isnan(boots)]
    p_one_sided = (1 + np.sum(b <= 0)) / (b.size + 1)  # H0: delta <= 0
    return {
        "point": float(point),
        "lower_one_sided_95": float(np.quantile(b, alpha)),
        "upper_one_sided_95": float(np.quantile(b, 1 - alpha)),
        "ci95_two_sided": [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))],
        "p_one_sided": float(p_one_sided),
        "sd": float(b.std(ddof=1)),
        "n_boot": int(b.size),
    }


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values."""
    keys = sorted(pvals, key=lambda k: pvals[k])
    m = len(keys)
    adj, running = {}, 0.0
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        adj[k] = running
    return adj


def holm_lower_bound(boots: np.ndarray, rank: int, m: int, alpha: float = 0.05) -> float:
    """Lower confidence bound at the Holm level alpha/(m-rank) for the rank-th smallest p."""
    b = boots[~np.isnan(boots)]
    return float(np.quantile(b, alpha / (m - rank)))
