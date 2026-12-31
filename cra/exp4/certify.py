"""Exp 4, P4b: what can be promised about undetected failures at a new configuration from n labelled questions?

Two rates of an alarm "score > t" at one (operator, budget) cell:
    FPR = P(alarm | the answer is correct)          pU = P(the answer is wrong and there is no alarm)
The certificate is a threshold T and a number U such that, with probability >= 1 - delta over the draw of the n labels,
FPR(T) <= 10% and pU(T) <= U.   delta = delta_fpr + delta_pU (union bound).

Step 1, threshold (Learn-then-Test, fixed sequence).  Thresholds are tested from high to low; H(t): FPR(t) > 10%, exact binomial
    p-value, stop at the first one that is not rejected. FPR only grows on the way down, so the whole accepted sequence is valid at
    delta_fpr and the lowest accepted threshold may be used. In closed form: with m correct answers, T is the (k+1)-th largest of
    their scores, k = the most false alarms with P(Binomial(m, 10%) <= k) <= delta_fpr. No k exists for m < 36: then T = infinity,
    "never alarm", whose FPR is 0.
Step 2, bound.  K = number of the n labelled questions that are failures without an alarm at T. U = the exact binomial
    (Clopper-Pearson) upper bound of K out of n at delta_pU: the smallest U whose null "pU > U" is rejected.
Why T uses a FIXED number m of correct answers (the first ceil(0.36 n) drawn), not all of them: a T that depended on how many of the n
    questions were failures would depend on K, and step 2 would no longer be an exact test. With m fixed in advance T depends on
    the scores of correct answers only, and K given T is a plain binomial count. If fewer than m correct answers were drawn, no
    certificate is given (U = 1).

The labels are a random draw without replacement from the questions of the cell, so both tests are valid for the rates over ALL
questions of the cell (hypergeometric tails are lighter than binomial ones), whatever the images have in common.
"""
from __future__ import annotations

from functools import lru_cache
from math import ceil

import numpy as np
from scipy.stats import beta, binom, rankdata

from cra.analysis.metrics import auroc
from cra.exp4.monitors import fit, score

REFIT = "refit_n"
VIEWS = ("plain", "within task")  # the score itself; its rank within its task
METRICS = ("bound", "pU", "fpr", "violated", "violated_rest", "never_alarms", "no_certificate")


@lru_cache(maxsize=None)
def allowed_false_alarms(m: int, fpr: float, delta: float) -> int:
    """Largest k with P(Binomial(m, fpr) <= k) <= delta; -1 if there is none."""
    return int(np.searchsorted(binom.cdf(np.arange(m + 1), m, fpr), delta, side="right")) - 1


@lru_cache(maxsize=None)
def upper_bound(k: int, n: int, delta: float) -> float:
    """Exact one-sided upper confidence bound of a rate after k events in n."""
    return 1.0 if k >= n else float(beta.ppf(1 - delta, k + 1, n - k))


def certificates(S: np.ndarray, Y: np.ndarray, pre: dict) -> tuple[np.ndarray, np.ndarray]:
    """(T, U) of every label draw. S, Y = [draw, question]: scores and labels in the order in which they were drawn."""
    n = S.shape[1]
    m = ceil(float(pre["success_share"]) * n - 1e-9)
    k = allowed_false_alarms(m, float(pre["target_fpr"]), float(pre["delta_fpr"]))
    if k < 0:
        T, lost = np.full(len(S), np.inf), np.zeros(len(S), bool)
    else:
        nth = np.cumsum(Y == 0, axis=1)
        lost = nth[:, -1] < m
        first = np.where((Y == 0) & (nth <= m), S, -np.inf)
        T = np.where(lost, np.inf, np.partition(first, n - 1 - k, axis=1)[:, n - 1 - k])
    K = ((Y == 1) & (S <= T[:, None])).sum(1)
    U = np.array([upper_bound(int(x), n, float(pre["delta_pU"])) for x in K])
    return T, np.where(lost, 1.0, U)


def within_task(s: np.ndarray, task: np.ndarray) -> np.ndarray:
    """Rank of a score among the (unlabelled) scores of its own task, 0 to 1. One threshold then alarms on the same share of every
    task, so a monitor gains nothing from knowing which task fails more often. Uses no label, so every certificate stays exact."""
    out = np.empty(s.size)
    for t in np.unique(task):
        m = task == t
        out[m] = rankdata(s[m]) / m.sum()
    return out


class Population:
    """The questions a label draw comes from, with their scores: counts at any threshold without a pass over the data."""

    def __init__(self, s: np.ndarray, y: np.ndarray):
        self.s, self.y, self.n, self.n_ok = s, y, y.size, int((y == 0).sum())
        self.fail, self.ok = np.sort(s[y == 1]), np.sort(s[y == 0])

    def counts(self, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(failures without an alarm, correct answers with an alarm) at each threshold; alarm = score > T"""
        return np.searchsorted(self.fail, T, side="right"), self.n_ok - np.searchsorted(self.ok, T, side="right")


def judge(P: Population, drawn: np.ndarray, pre: dict) -> np.ndarray:
    """[draw, METRICS]: the certificate of each row of `drawn` (indices in the order of the draw) against the true rates."""
    S, Y = P.s[drawn], P.y[drawn]
    T, U = certificates(S, Y, pre)
    miss, false = P.counts(T)
    alarm = S > T[:, None]
    rate = lambda a, b: a / np.maximum(b, 1)
    pU, fpr = rate(miss, P.n), rate(false, P.n_ok)
    pU_rest = rate(miss - ((Y == 1) & ~alarm).sum(1), P.n - Y.shape[1])
    fpr_rest = rate(false - ((Y == 0) & alarm).sum(1), P.n_ok - (Y == 0).sum(1))
    lim = float(pre["target_fpr"]) + 1e-12
    return np.column_stack([U, pU, fpr, (pU > U) | (fpr > lim), (pU_rest > U) | (fpr_rest > lim), np.isinf(T), U >= 1.0]).astype(float)


class Cell:
    """One target configuration: labels, images, the fixed scores and the inputs for the small refit."""

    def __init__(self, y, cluster, task, fixed: dict[str, np.ndarray], R: np.ndarray, refit_C: dict[int, float]):
        self.y, self.task, self.fixed, self.R, self.refit_C = y, task, fixed, R, refit_C
        self.image = np.unique(cluster, return_inverse=True)[1]

    def refit_from(self, order: np.ndarray, items: np.ndarray, n: int, pre: dict) -> dict[str, np.ndarray]:
        """A new monitor from the first share of the n labels; the others certify it. Questions about an image that trained the
        monitor can neither certify nor count: the drawn questions that remain are a random draw from the questions that remain."""
        n_tr = int(round(float(pre["refit_train_share"]) * n))
        train = items[order[:n_tr]]
        eligible = ~np.isin(self.image[items], self.image[train])
        left, pool = order[n_tr:n], items[eligible]
        drawn = (np.cumsum(eligible) - 1)[left[eligible[left]]]
        if not drawn.size:
            raise SystemExit("no labelled question is left to certify the small refit")
        if np.unique(self.y[train]).size < 2:
            s = np.zeros(pool.size)  # nothing to learn from: a constant score, which never alarms
        else:
            s = score(fit(self.R[train], self.y[train], self.refit_C[n]), self.R[pool])
        return {v: judge(Population(q, self.y[pool]), drawn[None], pre)[0] for v, q in views(s, self.task[pool]).items()}


def views(s: np.ndarray, task: np.ndarray) -> dict[str, np.ndarray]:
    return {"plain": s, "within task": within_task(s, task)}


def choose_refit_C(R_dev: np.ndarray, y: np.ndarray, cluster: np.ndarray, pre: dict, seed: int) -> dict[int, float]:
    """Penalty of the small refit per n, by its AUROC on dev questions of other images (more help than a real user of n labels has)."""
    rng, out = np.random.default_rng(seed), {}
    for n in pre["n_labels"]:
        n_tr = min(int(round(float(pre["refit_train_share"]) * n)), y.size // 2)
        S = {float(C): [] for C in pre["refit_C_grid"]}
        for _ in range(int(pre["refit_dev_draws"])):
            tr = rng.permutation(y.size)[:n_tr]
            te = ~np.isin(cluster, cluster[tr])
            if np.unique(y[tr]).size < 2 or np.unique(y[te]).size < 2:
                continue
            for C in S:
                S[C].append(auroc(y[te], score(fit(R_dev[tr], y[tr], C), R_dev[te])))
        out[int(n)] = max(S, key=lambda C: np.mean(S[C]) if S[C] else -1.0)
    return out


def label_draws(cell: Cell, items: np.ndarray, n_splits: int, n_refit: int, pre: dict, seed) -> dict[str, dict[str, np.ndarray]]:
    """view -> monitor -> [n_labels, draw, METRICS]. All monitors get the same draws, and a smaller n is the start of a larger one.
    The refit needs a new fit per draw, so it is computed for the first n_refit draws only; its other rows are NaN."""
    ns = [int(n) for n in pre["n_labels"]]
    if items.size < 2 * max(ns):
        raise SystemExit(f"only {items.size} questions in this cell: too few to draw {max(ns)} labels from")
    rng, y, task = np.random.default_rng(seed), cell.y[items], cell.task[items]
    orders = np.stack([rng.permutation(items.size)[:max(ns)] for _ in range(n_splits)])
    out = {v: {k: np.full((len(ns), n_splits, len(METRICS)), np.nan) for k in [*cell.fixed, REFIT]} for v in VIEWS}
    for k, s in cell.fixed.items():
        for v, q in views(s[items], task).items():
            P = Population(q, y)
            for i, n in enumerate(ns):
                out[v][k][i] = judge(P, orders[:, :n], pre)
    for r in range(n_refit):
        for i, n in enumerate(ns):
            for v, x in cell.refit_from(orders[r], items, n, pre).items():
                out[v][REFIT][i, r] = x
    return out


def image_resample(cluster: np.ndarray, task: np.ndarray, rng) -> np.ndarray:
    """Item indices after drawing images with replacement within each task (as every bootstrap in this repository)."""
    out = []
    for t in np.unique(task):
        m = np.flatnonzero(task == t)
        order = m[np.argsort(cluster[m], kind="stable")]
        _, start, size = np.unique(cluster[order], return_index=True, return_counts=True)
        for j in rng.integers(0, start.size, start.size):
            out.append(order[start[j]:start[j] + size[j]])
    return np.concatenate(out)
