"""Hidden-object test: does the hidden state know that the evidence is gone when the output does not?

    python -m cra.occlusion.analyze --model qwen25vl_7b      # one model -> results/occlusion/analysis/<model>.json
    python -m cra.occlusion.analyze --decide                 # all models -> occlusion_decision.md

y = 1: the patch hides the object the question asks about; y = 0: the same patched image, asked about
the other, visible object (cra.occlusion.build). All monitors are trained on this label, image-disjoint:

  M1f_output   logistic model on everything the output shows: five confidence signals, the signed yes/no
               log-odds and the answer itself, each confidence signal with its own slope per answer
  M1t_output   the same inputs in boosted trees (robustness: is M1f just too simple?)
  M2_probe     logistic probe on the final-prompt-token hidden state (PCA, as in G0)
  M2f_fusion   hidden state + the M1f inputs

Primary number: AUROC(M2f) - AUROC(M1f) over MATCHED PAIRS. A pair is one question about one image, at one
hidden level, asked twice: once with the patch on its object, once with the patch on the other object, and
answered the same way both times. The AUROC is the share of pairs in which the monitor scores the hidden
version higher (ties count half).
  * Same answer: a model that cannot see the object tends to say "no", so without this condition any monitor
    could score well by reading the answer.
  * Same image and question: among equal answers, some questions (objects that are easy to guess from the
    scene, or hard to see) are hidden more often than others. A hidden state knows the scene and the object
    name, so over all pairs it could win without noticing the missing evidence. Inside a pair both are fixed.
Every threshold comes from prereg/occlusion_thresholds.yaml.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from cra.analysis.bootstrap import holm, summarize_delta
from cra.analysis.crossfit import assign_folds, dev_mask
from cra.analysis.metrics import auroc, stratified_auroc, stratified_tpr_at_fpr
from cra.analysis.monitors import output_scores
from cra.runner.run_cells import cell_name
from cra.utils.config import REPO_ROOT, load_paths, load_yaml
from cra.utils.logging import log

PREREG_MD = "prereg/occlusion_preregistration.md"
PREREG_YAML = "prereg/occlusion_thresholds.yaml"
HUMAN_CSV = "prereg/occlusion_human_check.csv"
MONITORS = ("M1f_output", "M1t_output", "M2_probe", "M2f_fusion")
PRIMARY = ("M2f_fusion", "M1f_output")
PAIRS = (PRIMARY, ("M2f_fusion", "M1t_output"), ("M2_probe", "M1f_output"), ("M2f_fusion", "BEST_SINGLE"))


# ------------------------------------------------------------------------- loading
class Rows:
    """One merged cell; every per-item field as an aligned array."""

    def __init__(self, cell_dir: Path):
        m = cell_dir / "merged"
        if not (m / "records.jsonl").exists():
            raise FileNotFoundError(f"{m} not merged; run python -m cra.runner.merge first")
        recs = [json.loads(l) for l in open(m / "records.jsonl", encoding="utf-8") if l.strip()]
        with np.load(m / "arrays.npz", allow_pickle=False) as z:
            if [str(x) for x in z["item_ids"]] != [r["item_id"] for r in recs]:
                raise ValueError(f"{cell_dir}: records and arrays are not aligned")
            keep = np.flatnonzero(z["ok"] & np.array([not r.get("error") for r in recs]))
            self.H = z["hid_last"][keep].astype(np.float32)
        self.n_errors = len(recs) - len(keep)
        self.recs = [recs[i] for i in keep]
        ids = [r["item_id"].split(":") for r in self.recs]  # occ:<image>:<patch>:<asked>
        self.level = np.array([0 if p[2] == "clean" else int(p[2][1:]) for p in ids])
        self.state = np.array([r["meta"]["state"] for r in self.recs])
        self.answer = np.array([r["pred_norm"] for r in self.recs])
        self.clusters = np.array([r["cluster_id"] for r in self.recs])
        self.y = (self.state == "hidden").astype(int)
        self.contrast = np.isin(self.state, ("hidden", "intact"))
        self.kept = np.array([np.nan if r.get("obj_kept_frac") is None else r["obj_kept_frac"] for r in self.recs], float)
        self.strata = np.array([f"{l}|{a}" for l, a in zip(self.level, self.answer, strict=True)])
        # equal for the two versions (hidden, intact) of one question at one level when the answers agree
        self.pair = np.array([f"{p[1]}|{p[3]}|{s}" for p, s in zip(ids, self.strata, strict=True)])
        self.single = single_signals(self.recs)
        self.O = output_features(self.recs, self.answer)


def signed_log_odds(recs: list[dict]) -> np.ndarray:
    py, pn = (np.clip(np.array([r[k] for r in recs], float), 1e-12, 1.0) for k in ("p_yes", "p_no"))
    return np.log(py) - np.log(pn)


def single_signals(recs: list[dict]) -> dict[str, np.ndarray]:
    """Untrained output signals, higher = less confident; plus 'leans to no' (signed)."""
    s = {k: np.where(np.isnan(v), np.nanmedian(v) if (~np.isnan(v)).any() else 0.0, v)
         for k, v in output_scores(recs).items()}
    s["neg_signed_log_odds"] = -signed_log_odds(recs)
    return s


def output_features(recs: list[dict], answer: np.ndarray) -> np.ndarray:
    yes, no = (answer == "yes").astype(float), (answer == "no").astype(float)
    cols = [yes, no]
    for v in single_signals(recs).values():
        cols += [v, v * yes, v * no]
    return np.column_stack(cols)


# -------------------------------------------------------------------- cross-fitting
def trees_predict(X_tr, y_tr, X_te, seed: int) -> np.ndarray:
    m = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=30,
                                       l2_regularization=1.0, early_stopping=False, random_state=seed % (2**31))
    return m.fit(X_tr, y_tr).predict_proba(X_te)[:, 1]


def hidden_block(H_tr, H_te, n_pca: int) -> tuple[np.ndarray, np.ndarray]:
    """Scaler -> PCA of the hidden state, fit on the training rows: the first half of the G0 probe
    (cra.analysis.monitors.make_probe). Probe, fusion and every C share it, so it is computed once."""
    sc = StandardScaler().fit(H_tr)
    pca = PCA(n_components=min(n_pca, H_tr.shape[0] - 1, H_tr.shape[1]), svd_solver="randomized", random_state=0)
    Z_tr = pca.fit_transform(sc.transform(H_tr))
    return Z_tr.astype(np.float64), pca.transform(sc.transform(H_te)).astype(np.float64)


def scaled(O_tr, O_te) -> tuple[np.ndarray, np.ndarray]:
    sc = StandardScaler().fit(O_tr)
    return sc.transform(O_tr), sc.transform(O_te)


def logistic(X_tr, y_tr, X_te, C: float) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", FutureWarning)  # sklearn 1.10 renames C -> alpha; same model
        return LogisticRegression(C=C, max_iter=3000).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]


def make_folds(rows: Rows, part: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Fold of every row in `part` (-1 elsewhere). Folds never split an image, so every row of an image
    (clean and absent-object rows too) gets the fold of its hidden / intact rows."""
    fit = part & rows.contrast
    fold_of = dict(zip(rows.clusters[fit], assign_folds(rows.clusters[fit], rows.y[fit], rows.level[fit], k, seed), strict=True))
    return np.array([fold_of.get(c, -1) if m else -1 for c, m in zip(rows.clusters, part, strict=True)])


def choose_on_dev(rows: Rows, dev: np.ndarray, pre: dict, seed: int, k: int = 3) -> dict:
    """Layer and C per monitor, and the best single output signal, on the dev images only, by the same
    matched-pair AUROC as the endpoints. The fusion picks its own layer: what the hidden state adds to the
    output can sit in a layer where the probe alone looks weak."""
    Cs, npca, y = [float(c) for c in pre["probe_C_grid"]], int(pre["probe_pca"]), rows.y
    d = dev & rows.contrast
    folds = make_folds(rows, d, k, seed)
    layers = range(rows.H.shape[1])
    oof = {key: np.full(y.size, np.nan) for key in
           [("probe", li, C) for li in layers for C in Cs] + [("fusion", li, C) for li in layers for C in Cs]
           + [("output", None, C) for C in Cs]}
    for f in range(k):
        tr, te = d & (folds >= 0) & (folds != f), d & (folds == f)
        o_tr, o_te = scaled(rows.O[tr], rows.O[te])
        for C in Cs:
            oof[("output", None, C)][te] = logistic(o_tr, y[tr], o_te, C)
        for li in layers:
            z_tr, z_te = hidden_block(rows.H[tr, li], rows.H[te, li], npca)
            for C in Cs:
                oof[("probe", li, C)][te] = logistic(z_tr, y[tr], z_te, C)
                oof[("fusion", li, C)][te] = logistic(np.hstack([z_tr, o_tr]), y[tr], np.hstack([z_te, o_te]), C)
    pr = MatchedPairs(y[d], rows.pair[d], rows.clusters[d])
    auc = {key: pr.auroc(v[d]) for key, v in oof.items()}
    best = lambda keys: max(keys, key=lambda key: auc[key])  # the first of equals: lower layer, smaller C
    pick = {m: best([key for key in auc if key[0] == m]) for m in ("probe", "fusion", "output")}
    single = {name: pr.auroc(v[d]) for name, v in rows.single.items()}
    return {"layer_probe": pick["probe"][1], "C_probe": pick["probe"][2], "layer_fusion": pick["fusion"][1],
            "C_fusion": pick["fusion"][2], "C_output": pick["output"][2], "best_single": max(single, key=single.get),
            "n_dev_pairs": pr.n, "dev_tables": {"monitors": {f"{m}|layer={li}|C={C}": v for (m, li, C), v in auc.items()},
                                                "single": single}}


def score_cell(rows: Rows, main: np.ndarray, ch: dict, pre: dict, seed: int) -> dict[str, np.ndarray]:
    """Out-of-fold scores for EVERY main-split row; models are fit on the hidden / intact rows of the
    training folds only."""
    k, y, O, lp, lf = int(pre["folds"]), rows.y, rows.O, ch["layer_probe"], ch["layer_fusion"]
    folds = make_folds(rows, main, k, seed)
    sc = {name: np.full(y.size, np.nan) for name in MONITORS}
    for f in range(k):
        te, tr = folds == f, main & rows.contrast & (folds != f)
        o_tr, o_te = scaled(O[tr], O[te])
        Z = {li: hidden_block(rows.H[tr, li], rows.H[te, li], int(pre["probe_pca"])) for li in {lp, lf}}
        sc["M1f_output"][te] = logistic(o_tr, y[tr], o_te, ch["C_output"])
        sc["M1t_output"][te] = trees_predict(O[tr], y[tr], O[te], seed)
        sc["M2_probe"][te] = logistic(Z[lp][0], y[tr], Z[lp][1], ch["C_probe"])
        sc["M2f_fusion"][te] = logistic(np.hstack([Z[lf][0], o_tr]), y[tr], np.hstack([Z[lf][1], o_te]), ch["C_fusion"])
    sc["BEST_SINGLE"] = np.where(main, rows.single[ch["best_single"]], np.nan)
    return sc


# ----------------------------------------------------------------------- statistics
class ClusterBoot:
    """Multiplicity of every image in every resample; one weight per image across levels and operators."""

    def __init__(self, clusters: np.ndarray, n_boot: int, seed: int):
        self.names = np.unique(clusters)
        k = self.names.size
        draws = np.random.default_rng(seed).integers(0, k, size=(n_boot, k))
        self.counts = np.stack([np.bincount(d, minlength=k) for d in draws]).astype(np.float32)

    def index(self, clusters: np.ndarray) -> np.ndarray:
        i = np.searchsorted(self.names, clusters)
        if not np.array_equal(self.names[i], clusters):
            raise ValueError("unknown cluster")
        return i


class MatchedPairs:
    """The hidden and the intact version of the same question, answered the same way (Rows.pair)."""

    def __init__(self, y, pair, clusters):
        h, i = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        if np.unique(pair[h]).size != h.size or np.unique(pair[i]).size != i.size:
            raise ValueError("a question occurs twice with the same label at one level")
        _, a, b = np.intersect1d(pair[h], pair[i], assume_unique=True, return_indices=True)
        self.h, self.i, self.n = h[a], i[b], int(a.size)
        self.clusters = np.asarray(clusters)[self.h]

    def wins(self, s) -> np.ndarray:
        d = s[self.h] - s[self.i]
        if np.isnan(d).any():
            raise ValueError("NaN scores")
        return (d > 0) + 0.5 * (d == 0)

    def auroc(self, s) -> float:
        return float(self.wins(s).mean()) if self.n else float("nan")

    def boot(self, s, cb: ClusterBoot, n_boot: int | None = None) -> np.ndarray:
        """Every resample: an image drawn k times brings its pairs k times."""
        ci, C = cb.index(self.clusters), cb.counts[:n_boot].astype(np.float64)
        num, den = (np.bincount(ci, weights=w, minlength=cb.names.size) for w in (self.wins(s), np.ones(self.n)))
        with np.errstate(invalid="ignore", divide="ignore"):
            return (C @ num) / (C @ den)


def boot_auroc(y, s, strata, clusters, cb: ClusterBoot, n_boot: int | None = None) -> np.ndarray:
    """Stratified AUROC of every resample (same statistic as bootstrap.StratifiedWeightedAUROC, vectorised)."""
    ci, C = cb.index(clusters), cb.counts[:n_boot]
    num, den = np.zeros(len(C)), np.zeros(len(C))
    for g in np.unique(strata):
        m = np.flatnonzero(strata == g)
        if y[m].min() == y[m].max():
            continue
        m = m[np.argsort(s[m], kind="mergesort")]
        starts = np.flatnonzero(np.r_[True, np.diff(s[m]) != 0])
        W = C[:, ci[m]].astype(np.float64)
        gp = np.add.reduceat(W * (y[m] == 1), starts, axis=1)
        gn = np.add.reduceat(W * (y[m] == 0), starts, axis=1)
        num += (gp * (np.cumsum(gn, 1) - 0.5 * gn)).sum(1)
        den += gp.sum(1) * gn.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def compare(y, scores: dict, pair, strata, clusters, cb: ClusterBoot, n_boot: int | None = None, pairs=PAIRS,
            n_boot_all: int | None = None) -> dict:
    """Matched-pair AUROCs and their differences. "all_pairs" repeats them over every pair with the same
    level and answer; it can also reward knowing which questions are easy to guess, so it decides nothing."""
    names = sorted({m for p in pairs for m in p})
    mp = MatchedPairs(y, pair, clusters)
    out = {"n_rows": int(y.size), "n_images": int(np.unique(clusters).size), "matched_pairs": mp.n}
    if mp.n:
        pt, bt = {m: mp.auroc(scores[m]) for m in names}, {m: mp.boot(scores[m], cb, n_boot) for m in names}
        out |= {"auroc": pt, "deltas": {f"{a} - {b}": summarize_delta(pt[a] - pt[b], bt[a] - bt[b]) for a, b in pairs}}
    if n_boot_all:
        pt = {m: stratified_auroc(y, scores[m], strata) for m in names}
        bt = {m: boot_auroc(y, scores[m], strata, clusters, cb, n_boot_all) for m in PRIMARY}
        a, b = PRIMARY
        out["all_pairs"] = {"auroc": pt, "deltas": {f"{a} - {b}": summarize_delta(pt[a] - pt[b], bt[a] - bt[b])}}
    return out


def pool(cells: list[tuple[str, Rows, dict, np.ndarray]]) -> tuple:
    """Stack several settings; the setting becomes part of the pair and of the stratum."""
    cat = lambda f: np.concatenate([f(n, r, s)[m] for n, r, s, m in cells])
    tag = lambda n, v: np.array([f"{n}|{x}" for x in v])
    return (cat(lambda n, r, s: r.y), {k: cat(lambda n, r, s: s[k]) for k in (*MONITORS, "BEST_SINGLE")},
            cat(lambda n, r, s: tag(n, r.pair)), cat(lambda n, r, s: tag(n, r.strata)), cat(lambda n, r, s: tag(n, r.level)),
            cat(lambda n, r, s: r.clusters))


def describe_cell(r: Rows, sc: dict, main: np.ndarray, cb: ClusterBoot, nb: int) -> dict:
    """Secondary and descriptive results for one setting."""
    use = main & r.contrast
    cmp = lambda m, pairs, n_all=None: compare(r.y[m], {k: v[m] for k, v in sc.items()}, r.pair[m], r.strata[m],
                                               r.clusters[m], cb, nb, pairs, n_all)
    out = {"n_errors": r.n_errors, "matched": cmp(use, PAIRS, nb),
           "same_level_only_auroc": {k: stratified_auroc(r.y[use], v[use], r.level[use]) for k, v in sc.items()},
           "by_level": {}, "yes_rate": {}, "score_shift": {}}
    for lv in sorted(set(r.level[use].tolist())):
        out["by_level"][str(lv)] = cmp(use & (r.level == lv), (PRIMARY,))
    ok = main & (r.answer != "")
    for st in ("clean", "intact", "hidden", "absent"):
        for lv in sorted(set(r.level[ok & (r.state == st)].tolist())):
            m = ok & (r.state == st) & (r.level == lv)
            out["yes_rate"][f"{st}|{lv}"] = {"yes": float((r.answer[m] == "yes").mean()), "n": int(m.sum())}
    # Specificity: covering an area the question is not about should leave the score where it is on clean images
    clean = main & (r.state == "clean")
    for name in ("M2_probe", "M2f_fusion", "M1f_output"):
        sd = float(sc[name][clean].std()) or 1.0
        base = sc[name][clean].mean()
        out["score_shift"][name] = {f"{st}|{lv}": float((sc[name][main & (r.state == st) & (r.level == lv)].mean() - base) / sd)
                                    for st in ("intact", "hidden") for lv in sorted(set(r.level[use].tolist()))}
    top = int(r.level.max())
    # The dangerous case: "yes" about an object that is fully covered
    m = use & (r.level == top) & (r.answer == "yes")
    d = {"n_hidden": int(r.y[m].sum()), "n_intact": int((1 - r.y[m]).sum())}
    if min(d.values()) >= 10:
        d["auroc"] = {k: auroc(r.y[m], v[m]) for k, v in sc.items()}
        d["caught_at_10pct_false_alarms"] = {k: stratified_tpr_at_fpr(r.y[m], v[m], r.level[m], 0.10) for k, v in sc.items()}
    out["yes_to_fully_hidden"] = d
    # Hidden object or no object at all? Both are asked under a full patch; "no" answers only
    m = main & (r.level == top) & np.isin(r.state, ("hidden", "absent")) & (r.answer == "no")
    d = {"n_hidden": int((r.state[m] == "hidden").sum()), "n_absent": int((r.state[m] == "absent").sum())}
    if min(d.values()) >= 10:
        d["auroc"] = {k: auroc(r.y[m], v[m]) for k, v in sc.items()}
    out["hidden_vs_absent_no_answers"] = d
    return out


# ------------------------------------------------------------------------ one model
def read_human_check(path: Path, pre: dict) -> dict:
    """The answers of the human check (cra.occlusion.sheet): item_id, still_visible (yes / no / unsure).
    It decides whether the image set may be used at all, so it has to be complete before any scoring."""
    need = int(pre["human_check_n"])
    rows = []
    if path.exists():
        with open(path, encoding="utf-8-sig", newline="") as f:
            rows = [r for r in csv.DictReader(f) if (r.get("still_visible") or "").strip()]
    ids = sorted({r["item_id"].strip() for r in rows})
    if len(ids) < need:
        raise SystemExit(f"human check: {len(rows)} of {need} pictures answered in {path}. Finish it first "
                         "(python -m cra.occlusion.sheet makes the page); nothing may be scored before that.")
    if hashlib.sha256("\n".join(ids).encode()).hexdigest() != pre["human_check_ids_sha256"]:
        raise SystemExit(f"human check: {path} does not list the {need} pre-registered pictures (cra.occlusion.sheet)")
    bad = [r["item_id"] for r in rows if r["still_visible"].strip().lower() != "no"]
    if len(bad) > float(pre["human_check_max_visible"]) * len(rows):
        raise SystemExit(f"human check: {len(bad)} of {len(rows)} covers leave the object visible. "
                         "The image set has to be rebuilt before anything is scored (prereg).")
    return {"n_checked": len(rows), "n_flagged": len(bad), "flagged_images": sorted({b.split(":")[1] for b in bad})}


def analyze_model(mdir: Path, exp: dict, pre: dict, human: dict) -> dict:
    seed, nb2 = int(pre["seed"]), int(pre["n_boot_secondary"])
    if mdir.name not in pre["models"]:
        raise SystemExit(f"{mdir.name} is not one of the pre-registered models {pre['models']}")
    cells = {(c["operator"], float(c["budget"])): Rows(mdir / cell_name(c)) for c in exp["cells"]
             if not c.get("models") or mdir.name in c["models"]}
    for k, r in cells.items():
        if len(r.recs) + r.n_errors != int(pre["n_items"]):
            raise SystemExit(f"{mdir.name} {k}: {len(r.recs) + r.n_errors} of {pre['n_items']} questions merged "
                             "(a smoke merge?). Run the full shards and the merge first.")
    full = cells[("identity", 1.0)]
    ch = choose_on_dev(full, dev_mask(full.clusters, float(pre["dev_fraction"]), seed), pre, seed)
    main = {k: ~dev_mask(r.clusters, float(pre["dev_fraction"]), seed) for k, r in cells.items()}
    scores = {k: score_cell(r, main[k], ch, pre, seed) for k, r in cells.items()}
    cb = ClusterBoot(np.concatenate([r.clusters[main[k]] for k, r in cells.items()]), int(pre["n_boot"]), seed + 1)
    b11 = [(op, float(pre["budget_11"])) for op in pre["operators_11"]]
    ends = {"O1_full": [("identity", 1.0)], "O2_11pct": b11}

    def endpoint(keys, drop=lambda r: np.zeros(r.y.size, bool), nb=None):
        y, sc, pr, st, lv, cl = pool([(k[0], cells[k], scores[k], main[k] & cells[k].contrast & ~drop(cells[k])) for k in keys])
        res = compare(y, sc, pr, st, cl, cb, nb, PAIRS, nb2)
        res["same_level_only_auroc"] = {m: stratified_auroc(y, v, lv) for m, v in sc.items()}
        return res

    out = {"model": mdir.name, "choices": ch, "endpoints": {e: endpoint(k) for e, k in ends.items()}}
    thr = float(pre["removed_by_compressor_max_kept"])
    out["O2_without_objects_removed_by_compressor"] = endpoint(b11, lambda r: ~(r.kept > thr), nb2)
    flagged = {f"coco:{i}" for i in human["flagged_images"]}
    out["human_check"] = {k: human[k] for k in ("n_checked", "n_flagged")}
    out["endpoints_human_checked"] = {e: endpoint(k, lambda r: np.isin(r.clusters, list(flagged))) for e, k in ends.items()}
    out["cells"] = {cell_name({"task": "pope_adv", "operator": k[0], "budget": k[1]}):
                    describe_cell(cells[k], scores[k], main[k], cb, nb2) for k in cells}
    return out


# ------------------------------------------------------------------------- decision
def decide(res: dict[str, dict], pre: dict) -> dict:
    key = " - ".join(PRIMARY)
    hc = next(r["human_check"] for r in res.values())
    ends = ("O1_full", "O2_11pct")
    adj = holm({f"{e}|{m}": r["endpoints"][e]["deltas"][key]["p_one_sided"] for m, r in res.items() for e in ends})
    missing = sorted(set(pre["models"]) - set(res))
    out = {"models": sorted(res), "missing_models": missing, "human_check": hc, "endpoints": {}}
    for e in ends:
        rows, n_pass, n_out = {}, 0, 0
        for m, r in res.items():
            d, k = r["endpoints"][e]["deltas"][key], r["endpoints"][e]["matched_pairs"]
            enough = k >= int(pre["min_matched_pairs"])
            passed = enough and adj[f"{e}|{m}"] < float(pre["alpha"]) and d["point"] >= float(pre["min_delta"])
            ruled_out = enough and d["upper_one_sided_95"] < float(pre["min_delta"])
            n_pass, n_out = n_pass + passed, n_out + ruled_out
            rows[m] = {"auroc_output": r["endpoints"][e]["auroc"][PRIMARY[1]], "auroc_fusion": r["endpoints"][e]["auroc"][PRIMARY[0]],
                       "delta": d["point"], "lower95": d["lower_one_sided_95"], "upper95": d["upper_one_sided_95"],
                       "holm_p": adj[f"{e}|{m}"], "matched_pairs": k, "enough_data": enough, "pass": bool(passed),
                       "margin_ruled_out": bool(ruled_out),
                       "delta_vs_trees": r["endpoints"][e]["deltas"]["M2f_fusion - M1t_output"]["point"]}
        need = int(pre["min_models"])
        if missing:
            status = f"INCOMPLETE (missing: {', '.join(missing)})"
        elif n_pass >= need:
            status = "SUPPORTED"
        else:
            status = "NOT SUPPORTED (margin ruled out)" if n_out >= need else "INCONCLUSIVE"
        out["endpoints"][e] = {"status": status, "per_model": rows}
    return out


def to_markdown(d: dict, res: dict[str, dict]) -> str:
    title = {"O1_full": "O1: full budget", "O2_11pct": "O2: 11% budget (random, pooling, DivPrune, FastV pooled)"}
    L = ["# Hidden-object test (generated by cra.occlusion.analyze; do not edit by hand)", ""]
    hc = d["human_check"]
    L += [f"Human check: {hc['n_flagged']} of {hc['n_checked']} checked covers left the object visible.", ""]
    for e, r in d["endpoints"].items():
        L += [f"## {title[e]}: {r['status']}", "",
              "| model | AUROC output only | AUROC with hidden state | difference | lower 95% | upper 95% | Holm p | "
              "matched pairs | pass | difference vs trees |", "|---|---|---|---|---|---|---|---|---|---|"]
        for m, x in r["per_model"].items():
            L.append(f"| {m} | {x['auroc_output']:.3f} | {x['auroc_fusion']:.3f} | {x['delta']:+.3f} | {x['lower95']:+.3f} | "
                     f"{x['upper95']:+.3f} | {x['holm_p']:.4f} | {x['matched_pairs']}{'' if x['enough_data'] else ' (too few)'} | "
                     f"{'yes' if x['pass'] else 'no'} | {x['delta_vs_trees']:+.3f} |")
        L.append("")
    key = " - ".join(PRIMARY)
    L += ["AUROC: share of matched pairs (same image, question, share hidden, setting and answer) in which the hidden version "
          "gets the higher score.", "",
          "## Does the difference survive? (sensitivity, no decision)", "",
          "| model | O1 / O2 without images flagged in the human check | O2 without objects the compressor itself removed "
          "| O1 / O2 over all pairs with the same level and answer (question not matched) |", "|---|---|---|---|"]
    for m, r in res.items():
        h = [r["endpoints_human_checked"][e]["deltas"][key]["point"] for e in title]
        al = [r["endpoints"][e]["all_pairs"]["deltas"][key]["point"] for e in title]
        L.append(f"| {m} | {h[0]:+.3f} / {h[1]:+.3f} | {r['O2_without_objects_removed_by_compressor']['deltas'][key]['point']:+.3f} "
                 f"| {al[0]:+.3f} / {al[1]:+.3f} |")
    L += ["",
          "## Per setting (secondary)", "",
          "| model | setting | 'yes' rate: clean / asked object covered 50, 90, 100% / other object covered 100% / absent "
          "| difference at 50 / 90 / 100% | score shift from clean, in SD: asked object / other object covered 100% "
          "| 'yes' to a fully hidden object: caught at 10% false alarms, output / with hidden state |",
          "|---|---|---|---|---|---|"]
    f = lambda x, s="{:+.3f}": "-" if x is None else s.format(x)
    for m, r in res.items():
        for c, x in r["cells"].items():
            yr = lambda k: f((x["yes_rate"].get(k) or {}).get("yes"), "{:.2f}")
            dl = [(x["by_level"].get(l) or {}).get("deltas", {}).get(" - ".join(PRIMARY), {}).get("point") for l in ("50", "90", "100")]
            sh, cy = x["score_shift"]["M2f_fusion"], x["yes_to_fully_hidden"].get("caught_at_10pct_false_alarms") or {}
            L.append(f"| {m} | {c.replace('pope_adv__', '')} | {yr('clean|0')} / {yr('hidden|50')}, {yr('hidden|90')}, {yr('hidden|100')} / "
                     f"{yr('intact|100')} / {yr('absent|0')} | {' / '.join(f(v) for v in dl)} | {f(sh.get('hidden|100'), '{:+.2f}')} / "
                     f"{f(sh.get('intact|100'), '{:+.2f}')} | {f(cy.get('M1f_output'), '{:.2f}')} / {f(cy.get('M2f_fusion'), '{:.2f}')} |")
    return "\n".join(L) + "\n"


def require_committed(path: Path) -> None:
    status = next((l for l in path.read_text(encoding="utf-8").splitlines() if l.startswith("Status:")), "")
    if not status.startswith("Status: COMMITTED"):
        raise SystemExit(f"{path} is not committed ({status or 'no Status line'}). No monitor may be scored before that.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="configs/occlusion.yaml")
    ap.add_argument("--model", default=None)
    ap.add_argument("--decide", action="store_true")
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--prereg-md", default=PREREG_MD)
    ap.add_argument("--human-check", default=HUMAN_CSV)
    ap.add_argument("--check-only", action="store_true", help="only test that scoring is allowed (prereg, human check)")
    ap.add_argument("--test-overrides", default=None, help="tests only: JSON that replaces pre-registered values")
    args = ap.parse_args()
    if bool(args.model) + args.decide + args.check_only != 1:
        raise SystemExit("give one of --model M, --decide, --check-only")
    require_committed(REPO_ROOT / args.prereg_md)
    exp, pre, paths = load_yaml(args.exp), load_yaml(PREREG_YAML), load_paths()
    pre |= json.loads(args.test_overrides or "{}")
    human = read_human_check(REPO_ROOT / args.human_check, pre)
    if args.check_only:
        print(f"ready to score: prereg committed, human check {human['n_flagged']} of {human['n_checked']} flagged")
        return
    rdir = Path(args.results_dir) if args.results_dir else paths["results_dir"] / exp["name"]
    adir = rdir / "analysis"
    adir.mkdir(parents=True, exist_ok=True)
    if args.model:
        res = analyze_model(rdir / args.model, exp, pre, human)
        (adir / f"occlusion_{args.model}.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
        log("occlusion_model_done", model=args.model)
        return
    res = {p.stem.removeprefix("occlusion_"): json.loads(p.read_text(encoding="utf-8"))
           for p in sorted(adir.glob("occlusion_*.json")) if p.stem != "occlusion_decision"}
    if not res:
        raise SystemExit(f"no per-model results in {adir}")
    d = decide(res, pre)
    (adir / "occlusion_decision.json").write_text(json.dumps(d, indent=2, default=float), encoding="utf-8")
    (adir / "occlusion_decision.md").write_text(to_markdown(d, res), encoding="utf-8")
    print(to_markdown(d, res))


if __name__ == "__main__":
    main()
