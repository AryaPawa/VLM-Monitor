"""Image-disjoint dev split and 5-fold cross-fitting (plan v2, Sections 8.1 and 11).

* dev split: ~20% of image clusters, chosen by a seeded hash (same clusters for every model
  and config). Used ONLY to choose the probe layer, its regularisation and the best output
  baseline. Never used to score G0.
* main split: the remaining clusters; 5 folds that never split a cluster, stratified by
  task x failure. Every main-split item gets an out-of-fold score; AUROCs are computed on
  the pooled out-of-fold scores.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from cra.utils.seeding import stable_int


def dev_mask(clusters, frac: float, seed: int) -> np.ndarray:
    clusters = np.asarray(clusters)
    u = np.array([stable_int(seed, "dev-split", c) / 2**63 for c in clusters])
    return u < frac


def assign_folds(clusters, y, strata, k: int, seed: int) -> np.ndarray:
    clusters = np.asarray(clusters)
    y = np.asarray(y).astype(int)
    strata = np.asarray(strata)
    _, sidx = np.unique(strata, return_inverse=True)
    label = sidx * 2 + y
    # a stratum x label class smaller than k makes StratifiedGroupKFold warn; that is fine
    skf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed % (2**31))
    folds = np.full(clusters.size, -1, dtype=int)
    for f, (_, te) in enumerate(skf.split(np.zeros(clusters.size), label, groups=clusters)):
        folds[te] = f
    if (folds < 0).any():
        raise RuntimeError("fold assignment failed")
    return folds


def check_disjoint(clusters, folds) -> None:
    clusters = np.asarray(clusters)
    for c in np.unique(clusters):
        if np.unique(folds[clusters == c]).size != 1:
            raise AssertionError(f"cluster {c} is split across folds")
