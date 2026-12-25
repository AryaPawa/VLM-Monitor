"""Corrected G0 check (G0c): does the hidden state add anything once BOTH sides know the answer?  CPU only.

    python -m cra.analysis.g0_corrected --model qwen25vl_7b     # -> results/g0/analysis/g0c/g0c_<model>.json
    python -m cra.analysis.g0_corrected --decide                # -> results/g0/analysis/g0c/G0c_decision.md
    python -m cra.analysis.g0_corrected --export DIR            # small copy of the arrays, to run elsewhere

What was wrong in G0 (cra.analysis.g0, kept unchanged):
  1. The output-only monitor saw |log p_yes - log p_no| and never the answer. The hidden state encodes the answer.
  2. P0b used only questions whose true answer is "yes", so a failure was the same thing as not saying "yes".
  3. The hidden state had its own handicaps: every monitor chose the smallest C on the grid, and one direction had to
     serve "yes" and "no" answers although "the object is there" means correct for one and wrong for the other.

What is compared here. Every contrast has the SAME inputs on both sides, except for the hidden state:
  tier "output"   the answer (yes / no / abstained / other, and every frequent answer word), five confidence signals
                  and the signed yes/no log-odds, each with its own slope per task (part A) or operator (part B)
                  and per answer class
  tier "visible"  the same + everything else an outside observer sees: the object asked about, the question's first
                  word and length, the answer length, the prompt length, the number of image tokens, the data source
Each side may be a logistic model or boosted trees; the dev images choose which, separately for each side:
  output side     linear, trees
  hidden side     linear (hidden state + inputs, two penalties), stack (trees on the inputs + a hidden-state score)
Part A: full budget, three tasks, y = failure (G0's P0a).
Part B: 11% budget, POPE questions answered "no". y = 1: the object is there, but the compressor removed most of its
tokens; y = 0: the object is truly absent. The answer is the same on both sides of every comparison.
All numbers come from prereg/G0c_thresholds.yaml.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from cra.analysis.bootstrap import cluster_weights, holm, summarize_delta
from cra.analysis.crossfit import assign_folds, dev_mask
from cra.analysis.g0 import monitor_block
from cra.analysis.metrics import auroc, stratified_auroc, stratified_tpr_at_fpr
from cra.occlusion.analyze import hidden_block, logistic, require_committed, scaled, trees_predict
from cra.runner.run_cells import cell_name
from cra.utils.config import REPO_ROOT, load_paths, load_yaml
from cra.utils.logging import log

PREREG_MD = "prereg/G0c_preregistration.md"
PREREG_YAML = "prereg/G0c_thresholds.yaml"
TASKS = ("answerability", "gqa", "pope_adv")
TIERS = ("output", "visible")
OUT, HID = ("linear", "trees"), ("linear", "stack")


# ------------------------------------------------------------------------- loading
class Cell:
    """Records and the final-prompt-token hidden states of one merged cell (nothing else is read)."""

    def __init__(self, cell_dir: Path, n_expected: int | None):
        m = cell_dir / "merged"
        if not (m / "arrays.npz").exists():
            raise SystemExit(f"missing {m / 'arrays.npz'}: this check needs the hidden states, not only the records")
        recs = [json.loads(l) for l in open(m / "records.jsonl", encoding="utf-8") if l.strip()]
        if n_expected is not None and len(recs) != n_expected:
            raise SystemExit(f"{cell_dir.name}: {len(recs)} rows, expected {n_expected} (a smoke merge?)")
        with np.load(m / "arrays.npz", allow_pickle=False) as z:
            if [str(x) for x in z["item_ids"]] != [r["item_id"] for r in recs]:
                raise SystemExit(f"{cell_dir}: records and arrays are not aligned")
            ok = z["ok"] & np.array([not r.get("error") for r in recs])
            H = z["hid_last"]
        keep = np.flatnonzero(ok)
        self.n_errors = len(recs) - keep.size
        self.recs = [recs[i] for i in keep]
        self.H = (H if keep.size == len(recs) else H[keep]).astype(np.float32)
        if not np.isfinite(self.H).all():
            raise SystemExit(f"{cell_dir}: hidden states contain NaN or infinity")


def cells_of(exp: dict, pre: dict) -> tuple[list[dict], list[dict]]:
    """Part A cells in the order of the config (as G0, so that dev split, folds and scores are the same), part B cells."""
    a = [c for c in exp["cells"] if c["operator"] == "identity" and float(c["budget"]) == 1.0]
    b = [c for op in pre["b_operators"] for c in exp["cells"] if c["operator"] == op and c["task"] == "pope_adv"
         and abs(float(c["budget"]) - float(pre["b_budget"])) < 1e-9]
    if sorted(c["task"] for c in a) != sorted(TASKS) or len(b) != len(pre["b_operators"]):
        raise SystemExit("the config does not hold the cells this check needs")
    return a, b


# ------------------------------------------------------------------------ features
def answer_class(r: dict) -> str:
    if r.get("abstained"):
        return "abstained"
    return r["pred_norm"] if r.get("pred_norm") in ("yes", "no") else "other"


def signed_log_odds(r: dict) -> float:
    """log p_yes - log p_no at the first answer token, for yes/no answers; 0 for other answers, where it means nothing."""
    py, pn = r.get("p_yes"), r.get("p_no")
    if answer_class(r) not in ("yes", "no") or py is None or pn is None or not np.isfinite([py, pn]).all():
        return 0.0
    return float(np.log(max(py, 1e-12)) - np.log(max(pn, 1e-12)))


def _numbers(recs: list[dict], key: str, base: np.ndarray) -> np.ndarray:
    v = np.array([np.nan if r.get(key) is None else r[key] for r in recs], float)
    for b in np.unique(base):
        m = base == b
        if np.isnan(v[m]).any():
            v[m & np.isnan(v)] = np.nanmedian(v[m]) if (~np.isnan(v[m])).any() else 0.0
    return v


def _onehot(labels: np.ndarray, min_rows: int) -> np.ndarray:
    """One column per label with at least `min_rows` rows (labels come from the question, never from the gold answer)."""
    names = [k for k, n in sorted(Counter(labels.tolist()).items()) if k and n >= min_rows]
    return np.column_stack([labels == k for k in names]).astype(float) if names else np.zeros((labels.size, 0))


def features(recs: list[dict], base: np.ndarray, min_rows: int) -> dict:
    """Input matrices per tier, once for the logistic model (own intercept and slopes per group) and once for trees.

    base = task (part A) or operator (part B); group = base x answer class. A group too small for its own slopes
    shares those of its base."""
    group = np.array([f"{b}|{answer_class(r)}" for b, r in zip(base, recs, strict=True)])
    S = np.column_stack([_numbers(recs, k, base) for k in ("first_tok_prob", "min_tok_prob", "mean_tok_logprob",
                                                           "first_entropy")] + [[signed_log_odds(r) for r in recs]])
    S = np.column_stack([S, np.abs(S[:, 4])])
    N = np.column_stack([_numbers(recs, k, base) for k in ("n_gen_tokens", "seq_len", "n_vis_full")]
                        + [[float(len(r.get("pred") or "")) for r in recs], [float(len(r.get("question") or "")) for r in recs]])
    B, G = _onehot(base, 1), _onehot(group, min_rows)
    slopes = lambda I, X: np.hstack([I] + [I[:, [j]] * X for j in range(I.shape[1])])
    meta = lambda r, k: str((r.get("meta") or {}).get(k) or "")
    word = lambda r: ((r.get("question") or "").lower().split() or [""])[0]
    cat = [_onehot(np.array([f"{b}|{meta(r, k)}" if meta(r, k) else "" for b, r in zip(recs_task(recs), recs, strict=True)]),
                   min_rows) for k in ("config", "object")]  # NOT meta.state / polarity: they give the gold label away
    cat.append(_onehot(np.array([f"{t}|{word(r)}" for t, r in zip(recs_task(recs), recs, strict=True)]), min_rows))
    C = np.hstack(cat)
    # the answer itself, for answers other than yes / no ("left", "white"): the hidden state encodes it too
    A = _onehot(np.array([f"{t}|{r.get('pred_norm')}" if answer_class(r) == "other" else ""
                          for t, r in zip(recs_task(recs), recs, strict=True)]), min_rows)
    lin, tree = np.hstack([slopes(B, S), slopes(G, S), A]), np.hstack([B, G, S, A])
    drop = lambda X: X[:, X.std(0) > 0]
    return {"base": B, "group": G, "group_names": group,
            "lin": {"output": drop(lin), "visible": drop(np.hstack([lin, slopes(B, N), C]))},
            "tree": {"output": drop(tree), "visible": drop(np.hstack([tree, N, C]))}}


def recs_task(recs: list[dict]) -> np.ndarray:
    return np.array([r["task"] for r in recs])


# ------------------------------------------------------------------------ monitors
class Part:
    """One question set: labels, inputs, hidden states and which rows count in the reported number."""

    def __init__(self, recs, H, base, pre, counted=None):
        self.recs, self.H, self.base = recs, H, base
        self.y = np.array([r["failure"] for r in recs], int)
        self.clusters = np.array([r["cluster_id"] for r in recs])
        self.f = features(recs, base, int(pre["min_group_rows"]))
        self.counted = np.ones(self.y.size, bool) if counted is None else counted
        self.dev = dev_mask(self.clusters, float(pre["dev_fraction"]), int(pre["seed"]))

    def auc(self, s, m) -> float:
        m = m & self.counted
        return stratified_auroc(self.y[m], s[m], self.base[m])


def hidden_design(Z: np.ndarray, G: np.ndarray, per_group: bool) -> np.ndarray:
    """The PCA scores; with per_group also one copy per answer class (a shared direction + class-specific deviations)."""
    return np.hstack([Z] + [Z * G[:, [j]] for j in range(G.shape[1])]) if per_group else Z


def two_penalties(Z_tr, X_tr, y, Z_te, X_te, C_h: float, C_x: float) -> np.ndarray:
    """Logistic model with penalty 1/C_h on the hidden columns and 1/C_x on the others: scaling a block by
    sqrt(C_h / C_x) under a common C_x is the same model."""
    r = np.sqrt(C_h / C_x)
    return logistic(np.hstack([Z_tr * r, X_tr]), y, np.hstack([Z_te * r, X_te]), C_x)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p) - np.log1p(-p)


def fold_ids(P: Part, m: np.ndarray, k: int, seed: int) -> np.ndarray:
    out = np.full(P.y.size, -1)
    out[m] = assign_folds(P.clusters[m], P.y[m], P.base[m], k, seed)
    return out


def _probe(P: Part, tr, te, Zs, per_group: bool, C_h: float) -> np.ndarray:
    """Hidden state alone (+ intercepts per task or operator and answer class), as a log-odds score."""
    Z_tr, Z_te = Zs
    G, I = P.f["group"], np.hstack([P.f["base"], P.f["group"]])
    return logit(two_penalties(hidden_design(Z_tr, G[tr], per_group), I[tr], P.y[tr],
                               hidden_design(Z_te, G[te], per_group), I[te], C_h, 1.0))


def stack_scores(P: Part, tr, te, layer: int, per_group: bool, C_h: float, Zs, pre: dict, seed: int) -> dict[str, np.ndarray]:
    """Trees on the inputs + the hidden-state score. The training rows get an inner out-of-fold score."""
    h = np.full(P.y.size, np.nan)
    inner = fold_ids(P, tr, int(pre["folds"]), seed + 1)
    for g in range(int(pre["folds"])):
        a, b = tr & (inner != g), inner == g
        h[b] = _probe(P, a, b, hidden_block(P.H[a, layer], P.H[b, layer], int(pre["probe_pca"])), per_group, C_h)
    h[te] = _probe(P, tr, te, Zs, per_group, C_h)
    return {t: trees_predict(np.column_stack([P.f["tree"][t][tr], h[tr]]), P.y[tr],
                             np.column_stack([P.f["tree"][t][te], h[te]]), seed) for t in TIERS}


def choose(P: Part, pre: dict) -> dict:
    """Every choice, on the dev images only, by the AUROC that is reported later."""
    seed, k, npca, dev = int(pre["seed"]), int(pre["folds"]), int(pre["probe_pca"]), P.dev
    folds, y = fold_ids(P, dev, k, seed), P.y
    Cx, Ch = [float(c) for c in pre["output_C_grid"]], [float(c) for c in pre["hidden_C_grid"]]
    n_g = P.f["group"].shape[1]
    grid = [(li, pg, c) for li in range(P.H.shape[1]) for pg in ((False, True) if n_g > 1 else (False,)) for c in Ch]
    new = lambda: np.full(y.size, np.nan)
    best = lambda table: max(table, key=table.get)  # the first of equals
    lin = {(t, c): new() for t in TIERS for c in Cx}
    trees = {t: new() for t in TIERS}
    for f in range(k):
        tr, te = dev & (folds != f), folds == f
        for t in TIERS:
            x_tr, x_te = scaled(P.f["lin"][t][tr], P.f["lin"][t][te])
            for c in Cx:
                lin[(t, c)][te] = logistic(x_tr, y[tr], x_te, c)
            trees[t][te] = trees_predict(P.f["tree"][t][tr], y[tr], P.f["tree"][t][te], seed)
    T_lin = {key: P.auc(s, dev) for key, s in lin.items()}
    ch = {"C_x": {t: best({c: T_lin[(t, c)] for c in Cx}) for t in TIERS}}
    probe, fus, Zs = {g: new() for g in grid}, {(t, *g): new() for t in TIERS for g in grid}, {}
    for f in range(k):
        tr, te = dev & (folds != f), folds == f
        X = {t: scaled(P.f["lin"][t][tr], P.f["lin"][t][te]) for t in TIERS}
        for li in range(P.H.shape[1]):
            Z = Zs[(f, li)] = hidden_block(P.H[tr, li], P.H[te, li], npca)
            for _, pg, c in (g for g in grid if g[0] == li):
                probe[(li, pg, c)][te] = _probe(P, tr, te, Z, pg, c)
                D = [hidden_design(z, P.f["group"][m], pg) for z, m in zip(Z, (tr, te), strict=True)]
                for t in TIERS:
                    fus[(t, li, pg, c)][te] = two_penalties(D[0], X[t][0], y[tr], D[1], X[t][1], c, ch["C_x"][t])
    T_probe, T_fus = {g: P.auc(s, dev) for g, s in probe.items()}, {g: P.auc(s, dev) for g, s in fus.items()}
    ch["probe"] = best(T_probe)
    ch["fusion"] = {t: best({g: T_fus[(t, *g)] for g in grid}) for t in TIERS}
    stack = {t: new() for t in TIERS}
    for f in range(k):
        tr, te = dev & (folds != f), folds == f
        for t, s in stack_scores(P, tr, te, *ch["probe"], Zs[(f, ch["probe"][0])], pre, seed).items():
            stack[t][te] = s
    T_fam = {t: {"out": {"linear": T_lin[(t, ch["C_x"][t])], "trees": P.auc(trees[t], dev)},
                 "hid": {"linear": T_fus[(t, *ch["fusion"][t])], "stack": P.auc(stack[t], dev)}} for t in TIERS}
    ch["family"] = {t: {side: best(T_fam[t][side]) for side in ("out", "hid")} for t in TIERS}
    name = lambda key: "|".join(str(x) for x in key)
    ch["dev_auroc"] = {"family": T_fam, "output_linear": {name(g): v for g, v in T_lin.items()},
                       "probe": {name(g): v for g, v in T_probe.items()}, "fusion": {name(g): v for g, v in T_fus.items()}}
    ch["n_dev"], ch["n_dev_failures"] = int(dev.sum()), int(y[dev].sum())
    return ch


def score(P: Part, ch: dict, pre: dict) -> dict[str, np.ndarray]:
    """Out-of-fold scores of the main images. Names: <tier>/<out|hid>:<model class>, <tier>/out*, <tier>/hid* = chosen."""
    seed, k, npca, main, y = int(pre["seed"]), int(pre["folds"]), int(pre["probe_pca"]), ~P.dev, P.y
    folds = fold_ids(P, main, k, seed)
    sc = {f"{t}/{side}:{fam}": np.full(y.size, np.nan) for t in TIERS for side, fs in (("out", OUT), ("hid", HID)) for fam in fs}
    sc["probe"] = np.full(y.size, np.nan)
    for f in range(k):
        tr, te = main & (folds != f), folds == f
        Zs = {li: hidden_block(P.H[tr, li], P.H[te, li], npca) for li in {ch["probe"][0], *(g[0] for g in ch["fusion"].values())}}
        sc["probe"][te] = _probe(P, tr, te, Zs[ch["probe"][0]], *ch["probe"][1:])
        st = stack_scores(P, tr, te, *ch["probe"], Zs[ch["probe"][0]], pre, seed)
        for t in TIERS:
            x_tr, x_te = scaled(P.f["lin"][t][tr], P.f["lin"][t][te])
            li, pg, c = ch["fusion"][t]
            D = [hidden_design(z, P.f["group"][m], pg) for z, m in zip(Zs[li], (tr, te), strict=True)]
            sc[f"{t}/out:linear"][te] = logistic(x_tr, y[tr], x_te, ch["C_x"][t])
            sc[f"{t}/out:trees"][te] = trees_predict(P.f["tree"][t][tr], y[tr], P.f["tree"][t][te], seed)
            sc[f"{t}/hid:linear"][te] = two_penalties(D[0], x_tr, y[tr], D[1], x_te, c, ch["C_x"][t])
            sc[f"{t}/hid:stack"][te] = st[t]
    for t in TIERS:
        for side in ("out", "hid"):
            sc[f"{t}/{side}*"] = sc[f"{t}/{side}:{ch['family'][t][side]}"]
    return sc


# ---------------------------------------------------------------------- statistics
def boot_auroc(y, s, strata, W: np.ndarray, chunk: int = 500) -> np.ndarray:
    """Stratified AUROC of every resample; same statistic as bootstrap.StratifiedWeightedAUROC, vectorised."""
    num, den = np.zeros(len(W)), np.zeros(len(W))
    for g in np.unique(strata):
        m = np.flatnonzero(strata == g)
        if y[m].min() == y[m].max():
            continue
        m = m[np.argsort(s[m], kind="mergesort")]
        starts = np.flatnonzero(np.r_[True, np.diff(s[m]) != 0])
        for a in range(0, len(W), chunk):
            w = W[a:a + chunk][:, m].astype(np.float64)
            gp = np.add.reduceat(w * (y[m] == 1), starts, axis=1)
            gn = np.add.reduceat(w * (y[m] == 0), starts, axis=1)
            num[a:a + chunk] += (gp * (np.cumsum(gn, 1) - 0.5 * gn)).sum(1)
            den[a:a + chunk] += gp.sum(1) * gn.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def report(P: Part, sc: dict, pre: dict, seed: int, use: np.ndarray, contrasts=None) -> dict:
    """AUROCs and paired differences hidden side - output side on the main rows in `use`. An image keeps one weight
    per resample, also when it appears under several operators."""
    m = ~P.dev & use
    y, st = P.y[m], P.base[m]
    out = {"n_items": int(m.sum()), "n_failures": int(y.sum()), "n_images": int(np.unique(P.clusters[m]).size)}
    if min(y.sum(), (1 - y).sum()) < 10:
        return out | {"status": "too few failures or successes"}
    s = {k: v[m] for k, v in sc.items()}
    out["auroc"] = {k: stratified_auroc(y, v, st) for k, v in s.items()}
    out["auroc_by_stratum"] = {str(g): {k: auroc(y[st == g], v[st == g]) for k, v in s.items() if k.endswith("*") or k == "probe"}
                               for g in np.unique(st)}
    out["tpr_at_10fpr"] = {k: stratified_tpr_at_fpr(y, v, st, 0.10) for k, v in s.items()}
    contrasts = contrasts or [(f"{t}/hid{a}", f"{t}/out{b}") for t in TIERS for a, b in (("*", "*"), (":linear", ":linear"),
                                                                                         (":stack", ":trees"))]
    W = cluster_weights(P.clusters[m], recs_task([r for r, q in zip(P.recs, m, strict=True) if q]), int(pre["n_boot"]), seed)
    b = {k: boot_auroc(y, s[k], st, W) for k in sorted({x for c in contrasts for x in c})}
    out["deltas"] = {f"{p} - {q}": summarize_delta(out["auroc"][p] - out["auroc"][q], b[p] - b[q]) for p, q in contrasts}
    return out


def answer_only(P: Part, use: np.ndarray) -> dict[str, float]:
    """Guard: how well does the answer class ALONE give the label away, per stratum? (failure rate per class; the
    rate is taken on the same rows, which can only make the guard stricter)."""
    m, out = ~P.dev & use, {}
    for g in np.unique(P.base[m]):
        q = m & (P.base == g)
        rate = {c: P.y[q & (P.f["group_names"] == c)].mean() for c in np.unique(P.f["group_names"][q])}
        out[str(g)] = auroc(P.y[q], np.array([rate[c] for c in P.f["group_names"][q]]))
    return out


# ----------------------------------------------------------------------- one model
def reproduce_g0(P: Part, pre: dict, model: str) -> dict:
    """The published G0 full-budget AUROCs from these arrays, with G0's own code and choices."""
    ref = (pre.get("g0_published") or {}).get(model)
    if not ref:
        return {"status": "no published value"}
    sc, _, _ = monitor_block(P.recs, P.H, P.y, P.base, P.clusters, P.dev,
                             {"folds": pre["folds"], "probe_pca": pre["probe_pca"], "probe_C_grid": [ref["C"]]}, int(pre["seed"]),
                             layer=int(ref["layer"]), C=float(ref["C"]), C_f=float(ref["C_f"]), C_o=float(ref["C_o"]))
    m = ~P.dev
    got = {k: stratified_auroc(P.y[m], sc[k], P.base[m]) for k in ("M1f_output_fusion", "M2f_fusion", "M2_probe")}
    worst = max(abs(v - float(ref[k])) for k, v in got.items())
    if worst > float(pre["g0_check_tolerance"]):
        raise SystemExit(f"{model}: G0 is not reproduced from these arrays (largest AUROC difference {worst:.4f}; now {got}, "
                         f"published {ref}). Nothing new was scored. Send this message.")
    return {"status": "reproduced", "largest_difference": worst, "now": got}


def analyze_model(mdir: Path, exp: dict, pre: dict) -> dict:
    seed, n = int(pre["seed"]), pre.get("n_items") or {}
    a_cells, b_cells = cells_of(exp, pre)
    out = {"model": mdir.name}

    # ---- part A: full budget
    cs = [Cell(mdir / cell_name(c), n.get(c["task"])) for c in a_cells]
    recs = [r for c in cs for r in c.recs]
    A = Part(recs, np.concatenate([c.H for c in cs]), recs_task(recs), pre)
    out["error_rows_dropped"] = sum(c.n_errors for c in cs)
    del cs
    out["g0_reproduction"] = reproduce_g0(A, pre, mdir.name)
    log("g0c_arrays_ok", model=mdir.name, **{k: v for k, v in out["g0_reproduction"].items() if k != "now"})
    ch = choose(A, pre)
    log("g0c_a_choices", model=mdir.name, probe=ch["probe"], family=ch["family"])
    sc, everything = score(A, ch, pre), np.ones(A.y.size, bool)
    out["A"] = {"choices": ch, "answer_only_auroc": answer_only(A, everything), "main": report(A, sc, pre, seed, everything)}
    log("g0c_a_done", model=mdir.name, delta=out["A"]["main"]["deltas"]["output/hid* - output/out*"]["point"])
    del A, sc

    # ---- part B: 11% budget, "no" answers
    recs, Hs = [], []
    for c in b_cells:
        cell = Cell(mdir / cell_name(c), n.get(c["task"]))
        no = np.array([answer_class(r) == "no" for r in cell.recs])
        out["error_rows_dropped"] += cell.n_errors
        recs += [r for r, k in zip(cell.recs, no, strict=True) if k]
        Hs.append(cell.H[no])
    kept = np.array([np.nan if r.get("obj_kept_frac") is None else r["obj_kept_frac"] for r in recs], float)
    y = np.array([r["failure"] for r in recs], int)
    removed = (y == 0) | (kept <= float(pre["b_removed_max_kept_frac"]))  # NaN (no mask) compares False
    B = Part(recs, np.concatenate(Hs), np.array([r["operator"] for r in recs]), pre, counted=removed)
    ch = choose(B, pre)
    log("g0c_b_choices", model=mdir.name, probe=ch["probe"], family=ch["family"])
    sc = score(B, ch, pre)
    chosen = [(f"{t}/hid*", f"{t}/out*") for t in TIERS]
    out["B"] = {"choices": ch, "answer_only_auroc": answer_only(B, removed), "main": report(B, sc, pre, seed + 2, removed),
                "all_missed_objects": report(B, sc, pre, seed + 3, np.ones(y.size, bool), chosen),
                "object_fully_removed": report(B, sc, pre, seed + 4, (y == 0) | (kept == 0), chosen)}
    log("g0c_b_done", model=mdir.name, delta=out["B"]["main"].get("deltas", {}).get("output/hid* - output/out*", {}).get("point"))
    return out


# ------------------------------------------------------------------------ decision
def decide(res: dict[str, dict], pre: dict) -> dict:
    """Same bars as G0. A part is GO only if the gain also survives in the "visible" tier: a gain that disappears when
    the output monitor may see the question is knowledge about the question, not about a failure of the model."""
    alpha, need = float(pre["alpha"]), int(pre["min_models"])
    missing = sorted(set(pre["models"]) - set(res))
    out = {"models": sorted(res), "missing_models": missing}
    for part, bar, floor, nogo in (("A", "a_min_delta", "a_min_failures", "a_nogo_upper"), ("B", "b_min_delta", "b_min_failures", "b_min_delta")):
        rows: dict[str, dict] = {m: {} for m in res}
        for t in TIERS:
            key = f"{t}/hid* - {t}/out*"
            have = {m: r[part]["main"]["deltas"][key] for m, r in res.items() if "deltas" in r[part]["main"]}
            adj = holm({m: d["p_one_sided"] for m, d in have.items()}) if have else {}
            for m, d in have.items():
                R = res[m][part]
                tpr = R["main"]["tpr_at_10fpr"][f"{t}/hid*"] - R["main"]["tpr_at_10fpr"][f"{t}/out*"]
                enough = R["main"]["n_failures"] >= int(pre[floor])
                ok = enough and adj[m] < alpha and d["point"] >= float(pre[bar])
                if part == "A":
                    ok = ok and tpr >= float(pre["a_min_tpr10_gain"])
                rows[m][t] = {"auroc_output": R["main"]["auroc"][f"{t}/out*"], "auroc_hidden": R["main"]["auroc"][f"{t}/hid*"],
                              "delta": d["point"], "ci95": d["ci95_two_sided"], "holm_p": adj[m], "tpr10_gain": tpr,
                              "pass": bool(ok), "ruled_out": bool(enough and d["upper_one_sided_95"] < float(pre[nogo]))}
        for m, r in res.items():
            rows[m] |= {"n_failures": r[part]["main"]["n_failures"], "answer_only_auroc": max(r[part]["answer_only_auroc"].values())}
        bad = [m for m, r in rows.items() if r["answer_only_auroc"] > float(pre["answer_only_max_auroc"])]
        n = lambda f: sum(bool(f(r)) for r in rows.values())
        both = n(lambda r: all(r.get(t, {}).get("pass") for t in TIERS))
        if missing:
            status = f"INCOMPLETE (missing: {', '.join(missing)})"
        elif bad:
            status = f"INVALID (the answer alone gives the label away: {', '.join(bad)})"
        elif both >= need:
            status = "GO"
        elif n(lambda r: r.get("output", {}).get("pass")) >= need:
            status = "SHORTCUT (gain over the output, but not over the output + the visible question)"
        elif n(lambda r: r.get("output", {}).get("ruled_out")) >= need:
            status = "NO-GO"
        else:
            status = "AMBIGUOUS"
        out[part] = {"status": status, "per_model": rows}
    a, b = out["A"]["status"], out["B"]["status"]
    if missing or "INVALID" in a + b:
        out["G0c"] = "NO DECISION"
    elif "GO" in (a, b):
        out["G0c"] = "PASS"
    else:
        out["G0c"] = "FAIL" if a == "NO-GO" else "AMBIGUOUS"
    return out


def to_markdown(d: dict, res: dict[str, dict]) -> str:
    L = ["# Corrected G0 check (generated by cra.analysis.g0_corrected; do not edit by hand)", "",
         f"**G0c: {d['G0c']}**  |  part A: {d['A']['status']}  |  part B: {d['B']['status']}", "",
         "Both sides of every comparison get the same inputs; the hidden side also gets the hidden state."]
    title = {"A": "Part A: full budget, all three tasks (corrects P0a)",
             "B": "Part B: 11% budget, \"no\" answers: object absent, or its tokens removed? (corrects P0b)"}
    for part in ("A", "B"):
        L += ["", f"## {title[part]}: {d[part]['status']}", "",
              "| model | inputs of both sides | AUROC without | AUROC with hidden state | gain [95% CI] | Holm p | TPR@10%FPR gain "
              "| failures | pass |", "|---|---|---|---|---|---|---|---|---|"]
        for m, r in d[part]["per_model"].items():
            for t in TIERS:
                if t not in r:
                    L.append(f"| {m} | {t} | - | - | - | - | - | {r['n_failures']} | no estimate |")
                    continue
                x = r[t]
                L.append(f"| {m} | {t} | {x['auroc_output']:.3f} | {x['auroc_hidden']:.3f} | {x['delta']:+.3f} "
                         f"[{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}] | {x['holm_p']:.4f} | {x['tpr10_gain']:+.3f} | {r['n_failures']} | "
                         f"{'yes' if x['pass'] else 'no'}{' (ruled out)' if x['ruled_out'] else ''} |")
    L += ["", "## Checks and secondary numbers (no decision)", "",
          "| model | G0 reproduced (largest AUROC difference) | A: linear pair / tree pair, output tier | B: linear pair / tree pair, "
          "output tier | B: all missed objects | B: object fully removed | highest AUROC of the answer alone, A / B |",
          "|---|---|---|---|---|---|---|"]
    pt = lambda r, k: "-" if "deltas" not in r else f"{r['deltas'][k]['point']:+.3f}"
    pair = lambda r: f"{pt(r, 'output/hid:linear - output/out:linear')} / {pt(r, 'output/hid:stack - output/out:trees')}"
    for m, r in res.items():
        g = r["g0_reproduction"]
        L.append(f"| {m} | {g['status']}{' (%.4f)' % g['largest_difference'] if 'largest_difference' in g else ''} | {pair(r['A']['main'])} | "
                 f"{pair(r['B']['main'])} | {pt(r['B']['all_missed_objects'], 'output/hid* - output/out*')} | "
                 f"{pt(r['B']['object_fully_removed'], 'output/hid* - output/out*')} | "
                 f"{max(r['A']['answer_only_auroc'].values()):.2f} / {max(r['B']['answer_only_auroc'].values()):.2f} |")
    L += ["", "| model | part | by stratum: AUROC output / with hidden state (output tier) |", "|---|---|---|"]
    for m, r in res.items():
        for part in ("A", "B"):
            by = r[part]["main"].get("auroc_by_stratum", {})
            L.append(f"| {m} | {part} | " + "; ".join(f"{g} {v['output/out*']:.3f} / {v['output/hid*']:.3f}" for g, v in by.items()) + " |")
    L += ["", "Tiers: output = answer + confidence; visible = output + object, question and lengths. AUROC is stratified by task (A) or "
          "operator (B). Paired image-cluster bootstrap; Holm over models. The 22 Dec G0 decision stays on record as it was."]
    return "\n".join(L) + "\n"


def export(rdir: Path, exp: dict, pre: dict, models: list[str], dest: Path) -> None:
    """Copy only what this check reads (records + final-prompt-token hidden states), in the same folder layout."""
    for m in models:
        for c in (x for part in cells_of(exp, pre) for x in part):
            src, dst = rdir / m / cell_name(c) / "merged", dest / m / cell_name(c) / "merged"
            Cell(src.parent, (pre.get("n_items") or {}).get(c["task"]))  # same checks as the analysis
            dst.mkdir(parents=True, exist_ok=True)
            (dst / "records.jsonl").write_bytes((src / "records.jsonl").read_bytes())
            with np.load(src / "arrays.npz", allow_pickle=False) as z:
                np.savez(dst / "arrays.npz", item_ids=z["item_ids"], ok=z["ok"], hid_last=z["hid_last"])
        log("g0c_exported", model=m, gb=round(sum(p.stat().st_size for p in (dest / m).rglob("*") if p.is_file()) / 1e9, 2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--exp", default="configs/g0.yaml")
    ap.add_argument("--model", default=None)
    ap.add_argument("--decide", action="store_true")
    ap.add_argument("--export", default=None, metavar="DIR")
    ap.add_argument("--results-dir", default=None, help="folder that holds <model>/<cell>/merged (default: results/g0)")
    ap.add_argument("--prereg-md", default=PREREG_MD)
    ap.add_argument("--test-overrides", default=None, help="tests only: JSON that replaces pre-registered values")
    args = ap.parse_args()
    if bool(args.model) + args.decide + bool(args.export) != 1:
        raise SystemExit("give one of --model M, --decide, --export DIR")
    exp, pre = load_yaml(args.exp), load_yaml(PREREG_YAML)
    pre |= json.loads(args.test_overrides or "{}")
    rdir = Path(args.results_dir) if args.results_dir else load_paths()["results_dir"] / exp["name"]
    if args.export:
        export(rdir, exp, pre, pre["models"], Path(args.export))
        return
    require_committed(REPO_ROOT / args.prereg_md)
    adir = rdir / "analysis" / "g0c"
    adir.mkdir(parents=True, exist_ok=True)
    if args.model:
        if args.model not in pre["models"]:
            raise SystemExit(f"{args.model} is not one of the pre-registered models {pre['models']}")
        with threadpool_limits(limits=1):  # hundreds of small fits: several threads made them 10 times slower
            res = analyze_model(rdir / args.model, exp, pre)
        res["test_overrides"] = args.test_overrides
        (adir / f"g0c_{args.model}.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
        log("g0c_written", path=str(adir / f"g0c_{args.model}.json"))
        return
    res = {m: json.loads((adir / f"g0c_{m}.json").read_text(encoding="utf-8")) for m in pre["models"] if (adir / f"g0c_{m}.json").exists()}
    if not res:
        raise SystemExit(f"no g0c_<model>.json in {adir}; run --model first")
    d = decide(res, pre)
    md = to_markdown(d, res)
    (adir / "G0c_decision.json").write_text(json.dumps(d, indent=2, default=float), encoding="utf-8")
    (adir / "G0c_decision.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
