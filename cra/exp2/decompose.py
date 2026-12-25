"""Exp 2 statistics: why does a frozen monitor lose failures under compression?  (plan v2, Section 8.1)

Scores are higher for "more likely failure"; an alarm is score > threshold; thresholds are per task.
FNR = share of the failures, pooled over tasks, without an alarm. Everything is computed for all bootstrap
resamples at once: W[b, i] = how often item i's image was drawn; row 0 is all ones, so entry 0 is the estimate.

Step 1  Behaviour or monitor.  pU = P(failure and no alarm) = pF x FNR, so
            pU_c - pU_1 = (pF_c - pF_1) FNR_1  +  pF_c (FNR_c - FNR_1)
Step 2  Threshold.  The frozen monitor on configuration c with its old threshold, or with one re-set to 10% FPR.
Step 3  The matched-FPR gap  G = FNR(M1 on c, re-set threshold) - FNR(M1 at full budget), split by Shapley over
            stale  is the monitor fitted on the budget it reads (0), or on the other one (1)?
            info   are the inputs and failures those of full budget (0), or of configuration c (1)?
            mix    are the failure types weighted as at full budget (0), or as at c (1)?

        stale  info   monitor and inputs
          0     0     M1 on full     <- start (mix 0)
          0     1     Mc on c
          1     0     Mc on full
          1     1     M1 on c        <- end (mix 1)

These are the plan's 8 cells {M1, Mc} x {full, c} x mix. The plan labels the first factor "M1 or Mc"; then start and end are both
"M1" and the terms add up to the gap of the REFITTED monitor, not of the frozen one. Coding it as stale or not
uses the same cells and adds up to the frozen monitor's gap G, which is the quantity to explain.
"""
from __future__ import annotations

from itertools import permutations

import numpy as np

FACTORS = ("stale", "info", "mix")


def _by_task(task: np.ndarray):
    for t in np.unique(task):
        yield np.flatnonzero(task == t)


def _sorted(s: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Items of one task from the highest score down, and their scores."""
    order = m[np.argsort(-s[m], kind="stable")]
    return order, s[order]


def thresholds(s, y, task, W, fpr: float, chunk: int = 500) -> np.ndarray:
    """[resample, task]: the smallest threshold with FPR <= fpr among the task's successes
    (metrics.threshold_at_fpr with weights)."""
    out = []
    for m in _by_task(task):
        order, v = _sorted(s, m)
        t = np.empty(len(W))
        for a in range(0, len(W), chunk):
            above = np.cumsum(W[a:a + chunk][:, order] * (y[order] == 0), axis=1, dtype=np.float64)
            if (above[:, -1] == 0).any():
                raise ValueError("a task has no success in some resample")
            t[a:a + chunk] = v[np.argmax(above > fpr * above[:, -1:] + 1e-9, axis=1)]
        out.append(t)
    return np.column_stack(out)


def misses(s, group, n_groups: int, task, W, thr: np.ndarray, chunk: int = 500) -> dict[str, np.ndarray]:
    """Weighted counts at the given thresholds [resample, task]: missed and all failures per group [resample, group],
    false alarms and successes [resample]. group = 0..n_groups-1 for failures, -1 for successes."""
    B = len(W)
    out = {"miss": np.zeros((B, n_groups)), "fail": np.zeros((B, n_groups)), "fp": np.zeros(B), "ok": np.zeros(B)}
    for j, m in enumerate(_by_task(task)):
        order, v = _sorted(s, m)
        n_alarm = np.searchsorted(-v, -thr[:, j], side="left")  # items with a score strictly above the threshold
        for a in range(0, B, chunk):
            w, cut, rows = W[a:a + chunk][:, order], n_alarm[a:a + chunk], np.arange(min(chunk, B - a))
            for g in np.unique(group[m]):
                c = np.cumsum(w * (group[order] == g), axis=1, dtype=np.float64)
                alarmed = np.where(cut > 0, c[rows, np.maximum(cut, 1) - 1], 0.0)
                if g < 0:
                    out["fp"][a:a + chunk] += alarmed
                    out["ok"][a:a + chunk] += c[:, -1]
                else:
                    out["miss"][a:a + chunk, g] += c[:, -1] - alarmed
                    out["fail"][a:a + chunk, g] += c[:, -1]
    return out


def group_codes(y1, g1, yc, gc, min_failures: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Failure groups of a pair of configurations as integers (-1 = success). A group with fewer than `min_failures`
    failures on either side joins the largest group of its task: its miss rate could not be estimated."""
    names = sorted(set(g1[y1 == 1]) | set(gc[yc == 1]))
    size = {g: min(int(((g1 == g) & (y1 == 1)).sum()), int(((gc == g) & (yc == 1)).sum())) for g in names}
    target = {}
    for g in names:
        same = [h for h in names if h.split(":")[0] == g.split(":")[0]]
        target[g] = g if size[g] >= min_failures else max(same, key=lambda h: (size[h], h))
    final = sorted(set(target.values()))
    code = lambda y, g: np.array([final.index(target[h]) if f else -1 for f, h in zip(y, g, strict=True)])
    return code(y1, g1), code(yc, gc), final


def shapley(v: dict[tuple[int, int, int], np.ndarray]) -> dict[str, np.ndarray]:
    """Average contribution of each factor over the 6 orders in which the three can be switched on."""
    out = {f: 0.0 for f in FACTORS}
    for order in permutations(range(3)):
        state = [0, 0, 0]
        for k in order:
            before = v[tuple(state)]
            state[k] = 1
            out[FACTORS[k]] = out[FACTORS[k]] + (v[tuple(state)] - before) / 6.0
    return out


def _rate(counts: dict) -> np.ndarray:
    return counts["miss"].sum(1) / counts["fail"].sum(1)


def _with_mix(counts: dict, fail: np.ndarray) -> np.ndarray:
    """FNR if the failure groups had the shares of `fail` (importance reweighting of the groups)."""
    ok = counts["fail"] > 0  # a group can be empty in a rare resample: then the others share its weight
    r = np.divide(counts["miss"], counts["fail"], out=np.zeros_like(counts["miss"]), where=ok)
    return (fail * ok * r).sum(1) / (fail * ok).sum(1)


def decompose(S: dict[str, np.ndarray], y1, yc, g1, gc, task, W, fpr: float, min_failures: int) -> dict:
    """One configuration against full budget.  S: m1_full, m1_c, mc_c, mc_full = scores of M1 / Mc on both inputs.
    Returns arrays over resamples."""
    k1, kc, names = group_codes(y1, g1, yc, gc, min_failures)
    side = {"m1_full": (y1, k1), "mc_full": (y1, k1), "m1_c": (yc, kc), "mc_c": (yc, kc)}
    thr = {k: thresholds(S[k], side[k][0], task, W, fpr) for k in side}
    at = {k: misses(S[k], side[k][1], len(names), task, W, thr[k]) for k in side}
    old = misses(S["m1_c"], kc, len(names), task, W, thr["m1_full"])  # deployed as it is
    n_w = W.sum(1, dtype=np.float64)
    pF1, pFc = at["m1_full"]["fail"].sum(1) / n_w, at["m1_c"]["fail"].sum(1) / n_w
    fnr1, fnr_reset, fnr_old = _rate(at["m1_full"]), _rate(at["m1_c"]), _rate(old)
    fpr1 = at["m1_full"]["fp"] / at["m1_full"]["ok"]
    cell = {(0, 0): "m1_full", (0, 1): "mc_c", (1, 0): "mc_full", (1, 1): "m1_c"}
    shares = {0: at["m1_full"]["fail"], 1: at["m1_c"]["fail"]}
    v = {(d, i, m): _with_mix(at[cell[d, i]], shares[m]) for d in (0, 1) for i in (0, 1) for m in (0, 1)}
    out = {"fnr_full": fnr1, "fnr_frozen_reset": fnr_reset, "fnr_refit": _rate(at["mc_c"]),
           "fnr_frozen_deployed": fnr_old, "fpr_frozen_deployed": old["fp"] / old["ok"],
           "drift_fpr": old["fp"] / old["ok"] - fpr1, "drift_fnr": fnr_old - fnr_reset,
           "pF_full": pF1, "pF_c": pFc, "dpU_matched": pFc * fnr_reset - pF1 * fnr1,
           "dpU_behaviour": (pFc - pF1) * fnr1, "dpU_monitor": pFc * (fnr_reset - fnr1),
           "dpU_deployed": pFc * fnr_old - pF1 * fnr1, "gap": fnr_reset - fnr1}
    out |= {f"phi_{k}": x for k, x in shapley(v).items()}
    detail = {"groups": names, "failures_full": at["m1_full"]["fail"][0], "failures_c": at["m1_c"]["fail"][0],
              "miss_full": at["m1_full"]["miss"][0] / at["m1_full"]["fail"][0],
              "miss_frozen_reset": at["m1_c"]["miss"][0] / at["m1_c"]["fail"][0],
              "miss_refit": at["mc_c"]["miss"][0] / at["mc_c"]["fail"][0],
              "cells": {"".join(map(str, k)): float(x[0]) for k, x in v.items()}}
    return {"boot": out, "detail": detail}


def decompose_both_mixes(S, y1, yc, g1, gc, task, fpr: float, min_failures: int) -> dict[str, float]:
    """Sensitivity, point estimate only: `mix` also covers the SUCCESSES (true yes / no, abstained / answered), which
    set the thresholds. In the main analysis a change in their mix counts as information."""
    k1, kc, names = group_codes(y1, g1, yc, gc, min_failures)
    data = {0: (y1, k1, g1), 1: (yc, kc, gc)}
    cell = {(0, 0): "m1_full", (0, 1): "mc_c", (1, 0): "mc_full", (1, 1): "m1_c"}
    count = {i: {g: int(((y == 0) & (g_ == g)).sum()) for g in set(g1[y1 == 0]) | set(gc[yc == 0])} for i, (y, _, g_) in data.items()}
    n_fail = {i: np.array([(k == j).sum() for j in range(len(names))], float)[None] for i, (_, k, _) in data.items()}
    v = {}
    for (d, i), name in cell.items():
        y, k, g = data[i]
        for m in (0, 1):
            w = np.array([1.0 if f else count[m][h] / count[i][h] for f, h in zip(y, g, strict=True)])[None]
            c = misses(S[name], k, len(names), task, w, thresholds(S[name], y, task, w, fpr))
            v[(d, i, m)] = _with_mix(c, n_fail[m])
    return {f"phi_{k}": float(x[0]) for k, x in shapley(v).items()} | {"gap": float((v[1, 1, 1] - v[0, 0, 0])[0])}
