"""Exp 4 monitors: one budget-aware monitor (M4) against the alternatives, on configurations it has never seen.

    frozen       M1  fitted at full budget
    realign      M5  M1 behind a linear map from the new configuration's inputs to the full-budget inputs; no labels used
    pooled           fitted on all source configurations, not told which one it reads (ablation of M4)
    m4_budget    M4  fitted on the source budgets (100, 50, 25%) of all operators and told budget and operator
    m4_operator  M4  the same without any configuration of the operator it is tested on
    refit        M6  fitted on the new configuration itself: the upper reference

How M4 is told the budget: b = log2(1 / budget), so 0 at full budget and 3.2 at 11%. Its log-odds are
        w0 + w.x  +  b (v0 + slope * v.x + u[operator])
i.e. the level, and with slope = 1 every weight, may drift linearly in b. All operators agree at b = 0, where they are the same
configuration. An operator that M4 has never seen has u = 0: the shared drift only.

Every score is out of fold: no image is in both training and test, also not in another configuration. The penalties of M4 are
chosen on the dev images by leaving out the smallest SOURCE budget, never with a label from a configuration it is tested on.
"""
from __future__ import annotations

import copy
import warnings

import numpy as np
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from cra.analysis.crossfit import assign_folds
from cra.analysis.metrics import stratified_auroc
from cra.exp2.data import Cache
from cra.exp2.monitors import choose
from cra.utils.logging import log

NAMES = ("frozen", "realign", "pooled", "m4_budget", "m4_operator", "refit")


class Inputs:
    """Scaler (and PCA of the hidden state), fitted without labels. The hidden columns get the penalty 1/C_h through their scale."""

    def __init__(self, spec: dict, X: np.ndarray, H: np.ndarray | None, n_pca: int):
        self.sx, self.ratio, self.weight = StandardScaler().fit(X), 1.0, spec.get("column_weight")
        self.sh = self.pca = None
        if H is not None:
            self.ratio = float(np.sqrt(spec["C_h"] / spec["C_x"]))
            self.sh = StandardScaler().fit(H)
            self.pca = PCA(n_components=min(n_pca, H.shape[0] - 1, H.shape[1]), svd_solver="randomized", random_state=0)
            self.pca.fit(self.sh.transform(H))

    def __call__(self, X: np.ndarray, H: np.ndarray | None) -> np.ndarray:
        A = self.sx.transform(X)
        if self.weight is not None:  # never in Exp 4 itself; see cra.exp2.monitors.scaled_inputs
            A = A * self.weight
        if self.pca is None:
            return A
        return np.hstack([self.pca.transform(self.sh.transform(H)).astype(np.float64) * self.ratio, A])


def fit(A: np.ndarray, y: np.ndarray, C: float) -> LogisticRegression:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", FutureWarning)  # sklearn 1.10 renames C -> alpha; same model
        return LogisticRegression(C=C, max_iter=3000).fit(A, y)


def score(model: LogisticRegression, A: np.ndarray) -> np.ndarray:
    return model.predict_proba(A)[:, 1]


def budget_code(budget: float) -> float:
    return float(np.log2(1.0 / budget))


def conditioned(A: np.ndarray, b: np.ndarray, op: np.ndarray, ops: list[str], slope: float) -> np.ndarray:
    """Inputs of M4. b, op = budget code and operator of each row; ops = the operators M4 was fitted on."""
    b = b[:, None]
    cols = [A, b, b * np.column_stack([op == o for o in ops])]
    return np.hstack(cols + ([slope * b * A] if slope else []))


class View:
    """The rows of some configurations, stacked, with the budget and operator of each row."""

    def __init__(self, D: Cache, X: np.ndarray, H: np.ndarray | None, y: np.ndarray):
        self.D, self.X, self.H, self.y = D, X, H, y  # [configuration, item, ...]

    def rows(self, cfgs: list[int], items: np.ndarray) -> tuple:
        n = int(items.sum())
        return (np.concatenate([self.X[c, items] for c in cfgs]), None if self.H is None else np.concatenate([self.H[c, items] for c in cfgs]),
                np.concatenate([self.y[c, items] for c in cfgs]), np.repeat([budget_code(self.D.cfgs[c][1]) for c in cfgs], n),
                np.repeat([self.D.cfgs[c][0] for c in cfgs], n))


def sources(D: Cache, without: str | None = None) -> list[int]:
    """Configurations M4 may be fitted on: the source budgets, optionally without one operator. Never the target budget."""
    ok = [float(b) for b in D.pre["source_budgets"]]
    return [c for c, (o, b) in enumerate(D.cfgs) if any(abs(b - q) < 1e-9 for q in ok) and o != without]


def targets(D: Cache) -> list[int]:
    out = [c for c, (_, b) in enumerate(D.cfgs) if abs(b - float(D.pre["target_budget"])) < 1e-9]
    if not out or set(out) & set(sources(D)):
        raise SystemExit("the target budget must exist and must not be a source budget")
    return out


def operators(D: Cache, cfgs: list[int]) -> list[str]:
    return sorted({D.cfgs[c][0] for c in cfgs} - {"identity"})


def base_spec(D: Cache, monitor: str) -> dict:
    """Layer and penalties of the plain monitors: Exp 2's rule (dev images), on the source configurations only."""
    V, src = copy.copy(D), sources(D)
    V.cfgs, V.y, V.X = [D.cfgs[c] for c in src], D.y[src], D.X[src]
    return choose(V, monitor)


def folds_of(D: Cache, rows: np.ndarray, k: int) -> np.ndarray:
    """One fold per image, the same for every configuration and the same as in Exp 2."""
    return assign_folds(D.cluster[rows], D.y[0, rows], D.task[rows], k, int(D.pre["seed"]))


def choose_m4(D: Cache, V: View, spec: dict, src: list[int]) -> dict:
    """Penalty and slope of M4 on the dev images: fit on all source budgets but the smallest, compare on the smallest.
    That is the job M4 has later (a smaller budget than any it has seen), without touching the target."""
    low = min(D.cfgs[c][1] for c in src)
    fit_on, test_on = [c for c in src if D.cfgs[c][1] > low], [c for c in src if D.cfgs[c][1] == low]
    ops, folds, st = operators(D, fit_on), folds_of(D, D.dev, int(D.pre["dev_folds"])), D.task[D.dev]
    grid = [(float(C), float(k)) for C in D.pre["m4_C_grid"] for k in D.pre["m4_slope_grid"]]
    S = {g: np.full((len(test_on), folds.size), np.nan) for g in grid}
    for f in range(int(D.pre["dev_folds"])):
        X, H, y, b, op = V.rows(fit_on, folds != f)
        Xt, Ht, _, bt, opt = V.rows(test_on, folds == f)
        inp = Inputs(spec, X, H, int(D.pre["probe_pca"]))
        A, At = inp(X, H), inp(Xt, Ht)
        for C, k in grid:
            m = fit(conditioned(A, b, op, ops, k), y, C)
            S[C, k][:, folds == f] = score(m, conditioned(At, bt, opt, ops, k)).reshape(len(test_on), -1)
    table = {g: float(np.mean([stratified_auroc(V.y[c], s[i], st) for i, c in enumerate(test_on)])) for g, s in S.items()}
    C, k = max(table, key=table.get)
    return {"C": C, "slope": k, "dev_auroc": {str(g): v for g, v in table.items()}}


def cross_fit(D: Cache, monitor: str) -> tuple[dict[str, np.ndarray], dict]:
    """Out-of-fold scores [configuration, main item] of every monitor in NAMES, and the choices made on the dev images.
    m4_operator[c] comes from the M4 that never saw the operator of c. At full budget (row 0) realign and refit are M1 itself."""
    spec, npca, src, nc = base_spec(D, monitor), int(D.pre["probe_pca"]), sources(D), len(D.cfgs)
    targets(D)
    hidden = lambda rows: None if monitor == "output" else D.hidden(rows, spec["layer"])
    dev = View(D, D.X[:, D.dev], hidden(D.dev), D.y[:, D.dev])
    plans = {None: src} | {o: sources(D, without=o) for o in operators(D, list(range(nc)))}
    m4 = {o: choose_m4(D, dev, spec, s) for o, s in plans.items()}
    log("exp4_choice", model=D.mdir.name, monitor=monitor, **{f"m4_{o or 'all'}": [v["C"], v["slope"]] for o, v in m4.items()})
    del dev
    main = ~D.dev
    V = View(D, D.X[:, main], hidden(main), D.y[:, main])
    folds, everything = folds_of(D, main, int(D.pre["folds"])), list(range(nc))
    out = {k: np.full(V.y.shape, np.nan) for k in NAMES}
    for f in range(int(D.pre["folds"])):
        tr, te = folds != f, folds == f
        n_fail = V.y[:, tr].sum(1).min()
        if n_fail < int(D.pre["min_failures_per_fit"]):
            raise SystemExit(f"{D.mdir.name}: only {n_fail} failures to fit a monitor on (fold {f})")
        # M1, and M5 = M1 behind a label-free map
        X, H, y, _, _ = V.rows([0], tr)
        inp = Inputs(spec, X, H, npca)
        A = inp(X, H)
        m1 = fit(A, y, spec["C_x"])
        for c in everything:
            Xt, Ht, _, _, _ = V.rows([c], te)
            At = inp(Xt, Ht)
            out["frozen"][c, te] = score(m1, At)
            if c == 0:
                out["realign"][c, te] = out["refit"][c, te] = out["frozen"][c, te]
                continue
            Xc, Hc, yc, _, _ = V.rows([c], tr)
            to_full = Ridge(alpha=float(D.pre["realign_ridge"])).fit(inp(Xc, Hc), A)
            out["realign"][c, te] = score(m1, to_full.predict(At))
            own = Inputs(spec, Xc, Hc, npca)
            out["refit"][c, te] = score(fit(own(Xc, Hc), yc, spec["C_x"]), own(Xt, Ht))
        # M4 and its ablation
        for o, s in plans.items():
            X, H, y, b, op = V.rows(s, tr)
            inp, ops = Inputs(spec, X, H, npca), operators(D, s)
            A = inp(X, H)
            m = fit(conditioned(A, b, op, ops, m4[o]["slope"]), y, m4[o]["C"])
            plain = fit(A, y, m4[o]["C"]) if o is None else None
            for c in everything if o is None else [c for c in everything if D.cfgs[c][0] == o]:
                Xt, Ht, _, bt, opt = V.rows([c], te)
                At = inp(Xt, Ht)
                out["m4_budget" if o is None else "m4_operator"][c, te] = score(m, conditioned(At, bt, opt, ops, m4[o]["slope"]))
                if o is None:
                    out["pooled"][c, te] = score(plain, At)
        out["m4_operator"][0, te] = out["m4_budget"][0, te]
        log("exp4_fold", model=D.mdir.name, monitor=monitor, fold=f)
    if any(np.isnan(v).any() for v in out.values()):
        raise RuntimeError("some items have no score")
    return out, {"base": spec, "m4": {o or "all": v for o, v in m4.items()}}


def small_refit_inputs(D: Cache, monitor: str, spec: dict, c: int) -> tuple[np.ndarray, np.ndarray]:
    """Inputs (dev rows, main rows) for a monitor refitted from a handful of labels of configuration c.
    Scaler and PCA come from the unlabelled dev images of c: a gift to the refit, which could not estimate them from 50 rows."""
    dev, main = D.dev, ~D.dev
    if monitor == "output":
        Hd = Hm = None
    else:
        one = copy.copy(D)
        one.cfgs = [D.cfgs[0], D.cfgs[c]]
        Hd, Hm = one.hidden(dev, spec["layer"])[1], one.hidden(main, spec["layer"])[1]
    inp = Inputs(spec, D.X[c, dev], Hd, int(D.pre["probe_pca"]))
    return inp(D.X[c, dev], Hd), inp(D.X[c, main], Hm)
