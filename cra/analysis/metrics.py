"""Failure-detection metrics. Convention: a monitor score is HIGHER for 'more likely failure'.

  auroc(y, s)                 P(s_fail > s_ok) + 0.5 P(tie)  (Mann-Whitney)
  stratified_auroc(y, s, g)   pairs only within strata g (tasks), weighted by n1*n0:
                              comparable across tasks whose scores live on different scales
  tpr_at_fpr(y, s, fpr)       threshold set on the negatives so FPR <= target
  augrc(y, s)                 Traub et al. 2024: mean over coverage of P(failure and accepted)
  delong_paired(y, s1, s2)    DeLong test for two correlated AUROCs (check only)
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm, rankdata


def _check(y, s):
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    if y.shape != s.shape:
        raise ValueError("y and s must have the same shape")
    if np.isnan(s).any():
        raise ValueError("scores contain NaN; impute or drop before computing metrics")
    return y, s


def auroc(y, s) -> float:
    y, s = _check(y, s)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def stratified_auroc(y, s, strata) -> float:
    y, s = _check(y, s)
    strata = np.asarray(strata)
    num, den = 0.0, 0.0
    for g in np.unique(strata):
        m = strata == g
        n1, n0 = int(y[m].sum()), int((1 - y[m]).sum())
        if n1 == 0 or n0 == 0:
            continue
        num += auroc(y[m], s[m]) * n1 * n0
        den += n1 * n0
    return num / den if den > 0 else float("nan")


def threshold_at_fpr(y, s, fpr: float) -> float:
    """Smallest threshold t with P(s > t | y=0) <= fpr (alarm if s > t)."""
    y, s = _check(y, s)
    neg = np.sort(s[y == 0])
    if neg.size == 0:
        return float("inf")
    k = int(math.floor(fpr * neg.size))  # number of negatives allowed above t
    if k <= 0:
        return float(neg[-1])
    return float(neg[neg.size - k - 1]) if neg.size - k - 1 >= 0 else float(-np.inf)


def tpr_at_fpr(y, s, fpr: float = 0.10) -> float:
    y, s = _check(y, s)
    if y.sum() == 0:
        return float("nan")
    t = threshold_at_fpr(y, s, fpr)
    return float((s[y == 1] > t).mean())


def stratified_tpr_at_fpr(y, s, strata, fpr: float = 0.10) -> float:
    """Per-stratum threshold (each task has its own operating point), failures pooled."""
    y, s = _check(y, s)
    strata = np.asarray(strata)
    hits, n = 0.0, 0
    for g in np.unique(strata):
        m = strata == g
        if y[m].sum() == 0 or (1 - y[m]).sum() == 0:
            continue
        t = threshold_at_fpr(y[m], s[m], fpr)
        hits += float((s[m][y[m] == 1] > t).sum())
        n += int(y[m].sum())
    return hits / n if n else float("nan")


def augrc(y, s) -> float:
    """Area under the generalized risk-coverage curve (lower is better).

    Accept items in order of increasing failure score; at coverage k/n the generalized risk
    is (#failures among the k accepted) / n. AUGRC is the mean over k = 1..n.
    """
    y, s = _check(y, s)
    n = y.size
    order = np.argsort(s, kind="mergesort")
    ys = y[order].astype(float)
    # average over ties so the metric does not depend on arbitrary tie order
    ss = s[order]
    _, idx, counts = np.unique(ss, return_index=True, return_counts=True)
    for i0, c in zip(idx, counts, strict=True):
        if c > 1:
            ys[i0 : i0 + c] = ys[i0 : i0 + c].mean()
    return float(np.mean(np.cumsum(ys) / n))


def undetected_failure_rate(y, s, t: float) -> float:
    """pU = P(F=1, D=0) with alarm D = 1[s > t]."""
    y, s = _check(y, s)
    return float(((y == 1) & (s <= t)).mean())


# ------------------------------------------------------------------------ DeLong
def _midrank(x):
    return rankdata(x)


def delong_paired(y, s1, s2) -> dict:
    """Two-sided DeLong test of AUROC(s1) - AUROC(s2) on the same items (Sun & Xu 2014)."""
    y, s1 = _check(y, s1)
    _, s2 = _check(y, s2)
    pos, neg = y == 1, y == 0
    m, n = int(pos.sum()), int(neg.sum())
    if m < 2 or n < 2:
        return {"delta": float("nan"), "se": float("nan"), "p_two_sided": float("nan")}
    v10, v01, aucs = [], [], []
    for s in (s1, s2):
        tx, ty = _midrank(s[pos]), _midrank(s[neg])
        tz = _midrank(np.concatenate([s[pos], s[neg]]))
        auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
        v10.append((tz[:m] - tx) / n)
        v01.append(1.0 - (tz[m:] - ty) / m)
        aucs.append(auc)
    sx, sy = np.cov(np.vstack(v10)), np.cov(np.vstack(v01))
    cov = sx / m + sy / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    delta = aucs[0] - aucs[1]
    se = math.sqrt(max(var, 1e-18))
    z = delta / se
    return {"delta": float(delta), "se": float(se), "p_two_sided": float(2 * norm.sf(abs(z)))}
