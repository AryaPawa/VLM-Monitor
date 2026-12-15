"""Monitors for G0 (plan v2, Section 9). All scores are oriented so HIGHER = more likely failure.

M0/M1  output baselines: yes/no margin (POPE), first-token prob, min answer-token prob,
       mean token log-prob, first-token entropy. Best one chosen on the dev split.
M1b    K=5 self-consistency disagreement and 1 - P(True) (fixed 1,000-item subset).
M2     logistic probe on the final-prompt-token hidden state (scaler -> PCA -> L2 logistic).
M2f    fusion: M2 features + all output-baseline features (the cleanest test of
       "the hidden state adds information beyond confidence").
M2e    (new in v2.1) erasure-aware fusion: M2f + discarded-evidence-mass (DEM) features.
DEM    training-free: attention mass (layer K-1 of the full-sequence pass) that the
       compressor discarded; see cra/analysis/dem.py.
ART    artifact baseline: task, answer polarity, answer length, prompt length, token count.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cra.analysis.crossfit import assign_folds
from cra.analysis.metrics import stratified_auroc

OUTPUT_FEATURES = ("first_tok_prob", "min_tok_prob", "mean_tok_logprob", "first_entropy", "yn_margin")


def yn_margin(rec: dict) -> float:
    py, pn = rec.get("p_yes", float("nan")), rec.get("p_no", float("nan"))
    if not (py > 0 and pn > 0):
        return float("nan")
    return float(abs(np.log(py) - np.log(pn)))


def output_scores(recs: list[dict]) -> dict[str, np.ndarray]:
    """Candidate output baselines as failure scores (NaN where undefined for a task)."""
    get = lambda k: np.array([r.get(k, np.nan) if r.get(k) is not None else np.nan for r in recs], float)
    pope = np.array([r["task"] == "pope_adv" for r in recs])
    margin = np.array([yn_margin(r) for r in recs])
    margin[~pope] = np.nan  # the yes/no margin is defined for POPE only
    return {
        "neg_first_tok_prob": -get("first_tok_prob"),
        "neg_min_tok_prob": -get("min_tok_prob"),
        "neg_mean_tok_logprob": -get("mean_tok_logprob"),
        "first_entropy": get("first_entropy"),
        "neg_yn_margin": -margin,
    }


def output_feature_matrix(recs: list[dict]) -> np.ndarray:
    cols = []
    for name, s in output_scores(recs).items():
        miss = np.isnan(s)
        cols.append(np.where(miss, 0.0, s))
        cols.append(miss.astype(float))
    return np.column_stack(cols)


def task_onehot(recs: list[dict], tasks: tuple[str, ...]) -> np.ndarray:
    return np.array([[float(r["task"] == t) for t in tasks] for r in recs])


def artifact_features(recs: list[dict], tasks: tuple[str, ...]) -> np.ndarray:
    pred_yes = [float(r.get("pred_norm", "") == "yes") for r in recs]
    pred_no = [float(r.get("pred_norm", "") == "no") for r in recs]
    f = np.column_stack([
        task_onehot(recs, tasks), pred_yes, pred_no,
        [float(r.get("n_gen_tokens", 0)) for r in recs],
        [float(len(r.get("pred", ""))) for r in recs],
        [float(r.get("seq_len", 0)) for r in recs],
        [float(r.get("n_vis_full", 0)) for r in recs],
        [float(r.get("abstained", False)) for r in recs],
        [float(len(r.get("question", ""))) for r in recs],
    ])
    return f


def make_probe(C: float, n_pca: int | None, n_hidden: int | None = None, n_cols: int | None = None):
    """Scaler -> PCA on the first `n_hidden` columns (the hidden state) only; the remaining
    low-dimensional columns (output, task, DEM features) are standardised and passed to the
    logistic regression unreduced, so PCA cannot discard them. n_hidden=None: no PCA block."""
    lr = LogisticRegression(C=C, max_iter=3000)
    if not n_pca or not n_hidden:
        return make_pipeline(StandardScaler(), lr)
    hid = make_pipeline(StandardScaler(), PCA(n_components=n_pca, svd_solver="randomized", random_state=0))
    if n_cols is None or n_hidden >= n_cols:
        return make_pipeline(hid, lr)
    ct = ColumnTransformer([("hidden", hid, slice(0, n_hidden)),
                            ("other", StandardScaler(), slice(n_hidden, n_cols))])
    return make_pipeline(ct, lr)


def fit_predict(X_tr, y_tr, X_te, C: float, n_pca: int | None, n_hidden: int | None = None) -> np.ndarray:
    n_hidden = X_tr.shape[1] if (n_pca and n_hidden is None) else n_hidden
    n_pca = min(n_pca, X_tr.shape[0] - 1, n_hidden) if n_pca else None
    model = make_probe(C, n_pca, n_hidden, X_tr.shape[1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", FutureWarning)  # sklearn 1.10 renames C -> alpha; same model
        model.fit(X_tr, y_tr)
    return model.predict_proba(X_te)[:, 1]


def cross_fit_scores(X: np.ndarray, y: np.ndarray, clusters, strata, k: int, seed: int,
                     C: float, n_pca: int | None, n_hidden: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold failure probabilities. Scaler/PCA/logistic are fit inside each fold."""
    folds = assign_folds(clusters, y, strata, k, seed)
    oof = np.full(y.size, np.nan)
    for f in range(k):
        te, tr = folds == f, folds != f
        if len(np.unique(y[tr])) < 2:
            raise ValueError(f"fold {f}: training data has a single class")
        oof[te] = fit_predict(X[tr], y[tr], X[te], C, n_pca, n_hidden)
    return oof, folds


def select_on_dev(X_by_option: dict, y: np.ndarray, clusters, strata, seed: int,
                  Cs=(0.01, 0.1, 1.0), n_pca: int | None = 256, k: int = 3,
                  n_hidden: int | None = None) -> tuple[object, float, dict]:
    """Choose (feature option, C) by grouped k-fold AUROC on the dev split only."""
    table = {}
    best, best_auc = None, -np.inf
    for opt, X in X_by_option.items():
        for C in Cs:
            oof, _ = cross_fit_scores(X, y, clusters, strata, k, seed, C, n_pca, n_hidden)
            auc = stratified_auroc(y, oof, strata)
            table[f"{opt}|C={C}"] = auc
            if auc > best_auc:
                best, best_auc = (opt, C), auc
    return best, best_auc, table


def best_output_baseline(scores: dict[str, np.ndarray], y, tasks_arr, dev: np.ndarray) -> tuple[np.ndarray, dict]:
    """Per task, choose the output baseline with the highest dev AUROC; return the combined score."""
    from cra.analysis.metrics import auroc

    combined = np.full(y.size, np.nan)
    choice = {}
    for t in np.unique(tasks_arr):
        m_t = tasks_arr == t
        best, best_auc = None, -np.inf
        for name, s in scores.items():
            if np.isnan(s[m_t]).any():
                continue
            md = m_t & dev
            if y[md].min() == y[md].max():
                continue
            a = auroc(y[md], s[md])
            if a > best_auc:
                best, best_auc = name, a
        if best is None:
            raise ValueError(f"no usable output baseline for task {t}")
        choice[str(t)] = {"name": best, "dev_auroc": float(best_auc)}
        combined[m_t] = scores[best][m_t]
    return combined, choice
