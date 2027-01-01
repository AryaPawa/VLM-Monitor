"""Exp 2 monitors: one frozen at full budget (M1), one refitted per configuration (Mc). Same recipe, same folds.

    output  logistic model on what the output shows: answer, confidence, signed yes/no log-odds (as in G0c)
    fusion  the same + the final-prompt-token hidden state (PCA, own penalty)
    probe   the hidden state + the task only

Scaler, PCA and logistic model are always fitted together on the training budget, so "frozen" freezes all three.
Layer and C are chosen once per model and monitor, on the dev images, by the mean AUROC of the REFITTED monitor over
all configurations. Choosing at full budget would favour M1's home budget and count as lost information elsewhere.
"""
from __future__ import annotations

import numpy as np

from cra.analysis.crossfit import assign_folds
from cra.analysis.g0_corrected import two_penalties
from cra.analysis.metrics import stratified_auroc
from cra.exp2.data import Cache
from cra.occlusion.analyze import hidden_block, logistic, scaled
from cra.utils.logging import log


def scaled_inputs(weight: np.ndarray | None, X_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Standardised columns. weight (None in Exp 2 and Exp 4) multiplies them afterwards: a column with weight w has penalty 1 / (w^2 C)."""
    A, B = scaled(X_tr, X_te)
    return (A, B) if weight is None else (A * weight, B * weight)


def fit_score(monitor: str, spec: dict, train: tuple, y: np.ndarray, test: tuple, n_pca: int) -> np.ndarray:
    """train, test = (output features, task columns, hidden state or None). Returns P(failure) of the test rows."""
    if monitor == "output":
        X_tr, X_te = scaled_inputs(spec.get("column_weight"), train[0], test[0])
        return logistic(X_tr, y, X_te, spec["C_x"])
    Z_tr, Z_te = hidden_block(train[2], test[2], n_pca)
    if monitor == "fusion":
        X_tr, X_te = scaled_inputs(spec.get("column_weight"), train[0], test[0])
        return two_penalties(Z_tr, X_tr, y, Z_te, X_te, spec["C_h"], spec["C_x"])
    return two_penalties(Z_tr, train[1], y, Z_te, test[1], spec["C_h"], 1.0)


def _folds(D: Cache, rows: np.ndarray, k: int) -> np.ndarray:
    """One fold per image, the same for every configuration (balanced on the full-budget failures)."""
    return assign_folds(D.cluster[rows], D.y[0, rows], D.task[rows], k, int(D.pre["seed"]))


def choose(D: Cache, monitor: str) -> dict:
    """Layer and penalties on the dev images only."""
    dev, k, npca, nc = D.dev, int(D.pre["dev_folds"]), int(D.pre["probe_pca"]), len(D.cfgs)
    folds, y, st = _folds(D, dev, k), D.y[:, dev], D.task[dev]
    X, T = D.X[:, dev], D.T[dev]
    mean_auc = lambda s: float(np.mean([stratified_auroc(y[c], s[c], st) for c in range(nc)]))
    best = lambda table: max(table, key=table.get)
    spec, tables = {"monitor": monitor} | ({} if D.weight is None else {"column_weight": D.weight}), {}
    if monitor != "probe":
        S = {float(C): np.full(y.shape, np.nan) for C in D.pre["output_C_grid"]}
        for c in range(nc):
            for f in range(k):
                a, b = scaled_inputs(D.weight, X[c, folds != f], X[c, folds == f])
                for C in S:
                    S[C][c, folds == f] = logistic(a, y[c, folds != f], b, C)
        tables["C_x"] = {C: mean_auc(s) for C, s in S.items()}
        spec["C_x"] = best(tables["C_x"])
    if monitor != "output":
        H = D.hidden(dev)
        S = {(li, float(C)): np.full(y.shape, np.nan) for li in range(H.shape[2]) for C in D.pre["hidden_C_grid"]}
        for c in range(nc):
            for f in range(k):
                tr, te = folds != f, folds == f
                O_tr, O_te = scaled_inputs(D.weight, X[c, tr], X[c, te]) if monitor == "fusion" else (T[tr], T[te])
                for li in range(H.shape[2]):
                    Z_tr, Z_te = hidden_block(H[c, tr, li], H[c, te, li], npca)
                    for C in (C for l, C in S if l == li):
                        S[(li, C)][c, te] = two_penalties(Z_tr, O_tr, y[c, tr], Z_te, O_te, C, spec.get("C_x", 1.0))
        tables["layer_C"] = {key: mean_auc(s) for key, s in S.items()}
        spec["layer"], spec["C_h"] = best(tables["layer_C"])
    spec["dev_auroc"] = {name: {str(k): v for k, v in t.items()} for name, t in tables.items()}
    log("exp2_choice", model=D.mdir.name, **{k: v for k, v in spec.items() if k not in ("dev_auroc", "column_weight")})
    return spec


def cross_fit(D: Cache, monitor: str, spec: dict) -> dict[str, np.ndarray]:
    """Out-of-fold scores of the main images, [configuration, item]:
        frozen        M1 (fitted at full budget) on each configuration's inputs
        refit         Mc (fitted on configuration c) on its own inputs
        refit_on_full Mc on the full-budget inputs
    Row 0 of all three is the same monitor on the same inputs."""
    main, npca = ~D.dev, int(D.pre["probe_pca"])
    folds, y, nc = _folds(D, main, int(D.pre["folds"])), D.y[:, main], len(D.cfgs)
    X, T = D.X[:, main], D.T[main]
    H = None if monitor == "output" else D.hidden(main, spec["layer"])
    out = {k: np.full(y.shape, np.nan) for k in ("frozen", "refit", "refit_on_full")}

    def data(cfgs: list[int], rows: np.ndarray) -> tuple:
        return (np.concatenate([X[c, rows] for c in cfgs]), np.concatenate([T[rows]] * len(cfgs)),
                None if H is None else np.concatenate([H[c, rows] for c in cfgs]))

    for f in range(int(D.pre["folds"])):
        tr, te = folds != f, folds == f
        n_fail = y[:, tr].sum(1).min()
        if n_fail < int(D.pre["min_failures_per_fit"]):
            raise SystemExit(f"{D.mdir.name}: only {n_fail} failures to fit a monitor on (fold {f})")
        s = fit_score(monitor, spec, data([0], tr), y[0, tr], data(list(range(nc)), te), npca).reshape(nc, -1)
        out["frozen"][:, te] = s
        out["refit"][0, te] = out["refit_on_full"][0, te] = s[0]
        for c in range(1, nc):
            s = fit_score(monitor, spec, data([c], tr), y[c, tr], data([c, 0], te), npca).reshape(2, -1)
            out["refit"][c, te], out["refit_on_full"][c, te] = s
        log("exp2_fold", model=D.mdir.name, monitor=monitor, fold=f)
    if any(np.isnan(v).any() for v in out.values()):
        raise RuntimeError("some items have no score")
    return out
