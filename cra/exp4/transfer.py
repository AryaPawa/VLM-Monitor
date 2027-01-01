"""Exp 4, P4a: does the budget-aware monitor recover what a refit on the new configuration would gain?  AUROC, image bootstrap."""
from __future__ import annotations

import numpy as np


def auroc_draws(s: np.ndarray, y: np.ndarray, task: np.ndarray, W: np.ndarray, chunk: int = 100) -> np.ndarray:
    """AUROC of every resample (W[b, i] = how often item i was drawn). Pairs within a task only, tasks weighted by their number of
    pairs: cra.analysis.metrics.stratified_auroc with weights, for all resamples at once."""
    num, den = np.zeros(len(W)), np.zeros(len(W))
    for t in np.unique(task):
        m = np.flatnonzero(task == t)
        ok, bad = m[y[m] == 0], m[y[m] == 1]
        ok = ok[np.argsort(s[ok], kind="stable")]
        below, upto = (np.searchsorted(s[ok], s[bad], side=side) for side in ("left", "right"))
        for a in range(0, len(W), chunk):
            w, w_bad = W[a:a + chunk][:, ok], W[a:a + chunk][:, bad]
            c = np.zeros((len(w), ok.size + 1), np.float32)  # c[:, j] = weight of the j lowest correct answers; whole numbers, exact
            np.cumsum(w, axis=1, out=c[:, 1:])
            num[a:a + chunk] += np.einsum("ij,ij->i", w_bad, c[:, below] + c[:, upto], dtype=np.float64) / 2  # a tie counts half
            den[a:a + chunk] += c[:, -1].astype(np.float64) * w_bad.sum(1, dtype=np.float64)
    if (den == 0).any():
        raise RuntimeError("no pair of a failure and a success in some resample")
    return num / den


def summary(b: np.ndarray, alpha: float) -> dict:
    """b[0] = estimate, b[1:] = resamples; lower / upper = one-sided bounds at the level the verdicts use."""
    if not np.isfinite(b).all():
        raise RuntimeError("a statistic is undefined in some resample")
    q = np.quantile(b[1:], [0.025, 0.975, alpha, 1 - alpha])
    return {"point": float(b[0]), "ci95": [float(q[0]), float(q[1])], "lower": float(q[2]), "upper": float(q[3])}


def recovery(frozen: np.ndarray, monitor: np.ndarray, refit: np.ndarray, pre: dict, alpha: float) -> dict:
    """AUROC draws (already averaged over the cells of a scenario) -> gains, share of the refit gain recovered, verdict."""
    gain, full = monitor - frozen, refit - frozen
    out = {"auroc_frozen": summary(frozen, alpha), "auroc": summary(monitor, alpha), "auroc_refit": summary(refit, alpha),
           "gain": summary(gain, alpha), "refit_gain": summary(full, alpha),
           "above_not_recovered": summary(gain - float(pre["not_recovered"]) * full, alpha)}
    out["share"] = float(gain[0] / full[0]) if full[0] > 0 else None
    out["share_ci95"] = [float(q) for q in np.quantile(gain[1:] / full[1:], [0.025, 0.975])] if (full > 0).all() else None
    out["verdict"] = verdict(out, pre)
    return out


def verdict(r: dict, pre: dict) -> str:
    """Rules: prereg/Exp4_preregistration.md. A share means nothing when the refit itself gains next to nothing."""
    if r["refit_gain"]["point"] < float(pre["material_refit_gain"]) or r["refit_gain"]["lower"] <= 0:
        return "nothing to recover"
    if r["share"] < float(pre["not_recovered"]):
        return "not recovered"
    if r["share"] >= float(pre["recovered"]) and r["above_not_recovered"]["lower"] > 0:
        return "recovered"
    return "unclear"
