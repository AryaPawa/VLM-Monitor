"""G0 analysis for one model (plan v2, Exp 0b: P0a and P0b), on CPU from cached results.

    python -m cra.analysis.g0 --exp configs/g0.yaml --model qwen25vl_7b

Reads the merged cells, writes results/<exp>/analysis/<model>/g0_<model>.json plus the
bootstrap draws needed for the cross-model Holm step (cra.analysis.gate).
Every threshold and choice comes from prereg/G0_thresholds.yaml (the pre-registration).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cra.analysis.bootstrap import StratifiedWeightedAUROC, cluster_weights, summarize_delta
from cra.analysis.crossfit import dev_mask
from cra.analysis.dem import dem_features
from cra.analysis.metrics import augrc, auroc, delong_paired, stratified_auroc, stratified_tpr_at_fpr
from cra.analysis.monitors import (artifact_features, best_output_baseline, cross_fit_scores, output_feature_matrix,
                                   output_scores, select_on_dev, task_onehot)
from cra.runner.run_cells import cell_name
from cra.utils.chunkstore import unpack_ragged
from cra.utils.config import load_paths, load_yaml
from cra.utils.logging import log

TASKS = ("answerability", "gqa", "pope_adv")


# ----------------------------------------------------------------------- loading
class Cell:
    def __init__(self, cell_dir: Path):
        m = cell_dir / "merged"
        if not (m / "records.jsonl").exists():
            raise FileNotFoundError(f"{m} not merged; run python -m cra.runner.merge first")
        self.recs = [json.loads(l) for l in open(m / "records.jsonl", encoding="utf-8") if l.strip()]
        z = np.load(m / "arrays.npz", allow_pickle=False)
        self.ids = [str(x) for x in z["item_ids"]]
        if self.ids != [r["item_id"] for r in self.recs]:
            raise ValueError(f"{cell_dir}: records and arrays are not aligned")
        self.ok = z["ok"] & np.array([not r.get("error") for r in self.recs])
        self.hid_last = z["hid_last"]
        self.attn = unpack_ragged(z["rg_attn"], z["rg_attn__off"])
        self.resid = unpack_ragged(z["rg_resid"], z["rg_resid__off"])

    def select(self, mask: np.ndarray):
        idx = np.flatnonzero(mask)
        return [self.recs[i] for i in idx], self.hid_last[idx].astype(np.float32), idx


def impute_by_task(s: np.ndarray, tasks: np.ndarray) -> tuple[np.ndarray, int]:
    s = s.copy()
    n = int(np.isnan(s).sum())
    for t in np.unique(tasks):
        m = tasks == t
        if np.isnan(s[m]).any():
            med = np.nanmedian(s[m]) if (~np.isnan(s[m])).any() else 0.0
            s[m & np.isnan(s)] = med
    return s, n


def monitor_block(recs, H, y, tasks, clusters, dev, cfg, seed, layer=None, C=None, C_f=None, C_o=None, extra=None):
    """Fit/choose on dev, cross-fit on main. Returns scores on main + choices.

    M1f_output_fusion is the control for the fusion monitor: the SAME logistic model on the output
    features + task alone. M2f - BEST_OUTPUT mixes two gains (combining several confidence
    features, and the hidden state); M2f - M1f isolates the hidden state's contribution."""
    tasks_t = tuple(sorted(set(TASKS) | set(tasks.tolist())))
    T = task_onehot(recs, tasks_t)
    outF = output_feature_matrix(recs)
    k, n_pca = int(cfg["folds"]), int(cfg["probe_pca"])
    Cs = tuple(cfg["probe_C_grid"])
    choices = {}
    d = H.shape[2]  # hidden width: PCA acts on these columns only (monitors.make_probe)
    if layer is None:
        opts = {li: np.hstack([H[dev][:, li, :], T[dev]]) for li in range(H.shape[1])}
        (layer, C), _, table = select_on_dev(opts, y[dev], clusters[dev], tasks[dev], seed, Cs, n_pca, n_hidden=d)
        f_opts = {"fusion": np.hstack([H[dev][:, layer, :], outF[dev], T[dev]])}
        (_, C_f), _, table_f = select_on_dev(f_opts, y[dev], clusters[dev], tasks[dev], seed, Cs, n_pca, n_hidden=d)
        o_opts = {"output_fusion": np.hstack([outF[dev], T[dev]])}
        (_, C_o), _, table_o = select_on_dev(o_opts, y[dev], clusters[dev], tasks[dev], seed, Cs, None)
        choices.update(dev_table_probe=table, dev_table_fusion=table_f, dev_table_output_fusion=table_o)
    choices.update(layer_index=int(layer), C_probe=float(C), C_fusion=float(C_f), C_output_fusion=float(C_o))
    main = ~dev
    Xp = np.hstack([H[:, layer, :], T])
    Xf = np.hstack([H[:, layer, :], outF, T])
    Xa = artifact_features(recs, tasks_t)
    sc = {}
    sc["M2_probe"], folds = cross_fit_scores(Xp[main], y[main], clusters[main], tasks[main], k, seed, C, n_pca, d)
    sc["M2f_fusion"], _ = cross_fit_scores(Xf[main], y[main], clusters[main], tasks[main], k, seed, C_f, n_pca, d)
    Xo = np.hstack([outF, T])
    sc["M1f_output_fusion"], _ = cross_fit_scores(Xo[main], y[main], clusters[main], tasks[main], k, seed, C_o, None)
    sc["ART_artifact"], _ = cross_fit_scores(Xa[main], y[main], clusters[main], tasks[main], k, seed, 1.0, None)
    if extra is not None:
        Xe = np.hstack([Xf, extra])
        sc["M2e_erasure_aware"], _ = cross_fit_scores(Xe[main], y[main], clusters[main], tasks[main], k, seed, C_f, n_pca, d)
    return sc, choices, folds


def summarize_scores(y, scores: dict, strata, fpr_list=(0.05, 0.10)) -> dict:
    out = {}
    for name, s in scores.items():
        d = {"auroc_stratified": stratified_auroc(y, s, strata), "augrc": augrc(y, s)}
        for f in fpr_list:
            d[f"tpr_at_{int(f * 100)}fpr"] = stratified_tpr_at_fpr(y, s, strata, f)
        d["per_stratum_auroc"] = {str(g): auroc(y[strata == g], s[strata == g]) for g in np.unique(strata)}
        out[name] = d
    return out


def paired_bootstrap(y, scores: dict, strata, clusters, pairs: list[tuple[str, str]], B: int, seed: int,
                     resample_strata=None) -> tuple[dict, dict]:
    """AUROC is stratified by `strata`; clusters are resampled within `resample_strata`
    (default: the same). An image that appears in several strata (G0b: one POPE image under 3
    operators) must get ONE weight per resample, so G0b resamples by task, not by operator."""
    W = cluster_weights(clusters, strata if resample_strata is None else resample_strata, B, seed)
    fns = {k: StratifiedWeightedAUROC(y, s, strata) for k, s in scores.items()}
    boot = {k: np.array([fn(w) for w in W]) for k, fn in fns.items()}
    res, draws = {}, {}
    for a, b in pairs:
        point = stratified_auroc(y, scores[a], strata) - stratified_auroc(y, scores[b], strata)
        d = boot[a] - boot[b]
        res[f"{a} - {b}"] = summarize_delta(point, d)
        draws[f"{a} - {b}"] = d
    return res, draws


# -------------------------------------------------------------------------- G0a
def run_g0a(cells: dict[str, Cell], exp: dict, pre: dict, seed: int) -> tuple[dict, dict, dict]:
    full_cells = [c for c in exp["cells"] if c["operator"] == "identity" and float(c["budget"]) == 1.0]
    recs, Hs = [], []
    n_err = 0
    for c in full_cells:
        cell = cells[cell_name(c)]
        r, h, _ = cell.select(cell.ok)
        n_err += int((~cell.ok).sum())
        recs += r
        Hs.append(h)
    H = np.concatenate(Hs)
    y = np.array([r["failure"] for r in recs], int)
    tasks = np.array([r["task"] for r in recs])
    clusters = np.array([r["cluster_id"] for r in recs])
    dev = dev_mask(clusters, float(pre["dev_fraction"]), seed)
    outs = output_scores(recs)
    best_out, choice = best_output_baseline(outs, y, tasks, dev)
    best_out, n_imp = impute_by_task(best_out, tasks)
    sc, choices, folds = monitor_block(recs, H, y, tasks, clusters, dev, pre, seed)
    main = ~dev
    ym, tm, cm = y[main], tasks[main], clusters[main]
    scores = {"BEST_OUTPUT": best_out[main], **sc}
    for name, s in outs.items():  # every individual output baseline, for the table
        if not np.isnan(s[main]).any():
            scores[f"out:{name}"] = s[main]
    summary = summarize_scores(ym, scores, tm)
    pairs = [("M2f_fusion", "BEST_OUTPUT"), ("M2_probe", "BEST_OUTPUT"), ("BEST_OUTPUT", "ART_artifact"),
             ("M2f_fusion", "M1f_output_fusion"), ("M1f_output_fusion", "BEST_OUTPUT")]
    boot, draws = paired_bootstrap(ym, {k: scores[k] for k in ("BEST_OUTPUT", "M2_probe", "M2f_fusion", "ART_artifact",
                                                                "M1f_output_fusion")},
                                   tm, cm, pairs, int(pre["n_boot"]), seed)
    delong = {str(t): delong_paired(ym[tm == t], scores["M2f_fusion"][tm == t], scores["BEST_OUTPUT"][tm == t])
              for t in np.unique(tm)}
    tpr_gain = {m: summary[m]["tpr_at_10fpr"] - summary["BEST_OUTPUT"]["tpr_at_10fpr"] for m in ("M2f_fusion", "M2_probe")}
    tpr_gain["M2f_fusion_vs_output_fusion"] = (summary["M2f_fusion"]["tpr_at_10fpr"]
                                               - summary["M1f_output_fusion"]["tpr_at_10fpr"])

    # M1b subset: self-consistency and P(True) on the fixed subset (main split items only)
    sub = np.array([("sc_agree" in r) for r in recs]) & main
    m1b = {}
    if sub.sum() > 50:
        rs = [r for r, s in zip(recs, sub, strict=True) if s]
        ys = y[sub]
        ts = tasks[sub]
        idx_main = np.flatnonzero(main)
        pos_in_main = {i: j for j, i in enumerate(idx_main)}
        sub_main_pos = np.array([pos_in_main[i] for i in np.flatnonzero(sub)])
        s_sub = {
            "SC_disagree": 1.0 - np.array([r["sc_agree"] for r in rs]),
            "PTRUE_neg": 1.0 - np.nan_to_num(np.array([r.get("ptrue", np.nan) for r in rs]), nan=0.5),
            "BEST_OUTPUT": scores["BEST_OUTPUT"][sub_main_pos],
            "M2f_fusion": scores["M2f_fusion"][sub_main_pos],
            "M2_probe": scores["M2_probe"][sub_main_pos],
        }
        m1b["summary"] = summarize_scores(ys, s_sub, ts)
        m1b["bootstrap"], _ = paired_bootstrap(ys, s_sub, ts, clusters[sub], [("M2f_fusion", "SC_disagree"),
                                                                              ("M2_probe", "SC_disagree")],
                                               int(pre["n_boot"]), seed + 1)
        m1b["n_items"], m1b["n_failures"] = int(sub.sum()), int(ys.sum())

    res = {
        "n_items_main": int(main.sum()), "n_items_dev": int(dev.sum()), "n_error_rows_dropped": n_err,
        "n_failures_main": int(ym.sum()), "n_failures_by_task": {str(t): int(ym[tm == t].sum()) for t in np.unique(tm)},
        "accuracy_by_task_all_rows": {str(t): float(1 - y[tasks == t].mean()) for t in np.unique(tasks)},
        "best_output_choice": choice, "n_best_output_imputed": n_imp, "choices": choices,
        "summary": summary, "bootstrap": boot, "delong_check": delong, "tpr10_gain": tpr_gain, "m1b": m1b,
        "failure_types": {ft: int(sum(r["failure_type"] == ft for r in recs)) for ft in ("wrong", "unsup", "abst")},
    }
    return res, draws, choices


# -------------------------------------------------------------------------- G0b
def run_g0b(cells: dict[str, Cell], exp: dict, pre: dict, seed: int, choices: dict) -> tuple[dict, dict]:
    b_cells = [c for c in exp["cells"] if abs(float(c["budget"]) - float(pre["g0b_budget"])) < 1e-9
               and c["operator"] in pre["g0b_operators"]]
    full_by_task = {c["task"]: cells[cell_name(c)] for c in exp["cells"] if c["operator"] == "identity" and float(c["budget"]) == 1.0}
    pooled = {k: [] for k in ("y", "strata", "tasks", "clusters", "kept", "BEST_OUTPUT", "M2_probe", "M2f_fusion",
                              "M2e_erasure_aware", "DEM_l0", "M1f_output_fusion")}
    per_cell = {}
    for op in pre["g0b_operators"]:
        cs = [c for c in b_cells if c["operator"] == op]
        if not cs:
            continue
        recs, Hs, dems = [], [], []
        for c in cs:
            cell = cells[cell_name(c)]
            full = full_by_task[c["task"]]
            full_idx = {iid: i for i, iid in enumerate(full.ids)}
            mask = cell.ok.copy()
            for i, iid in enumerate(cell.ids):  # need the full-budget attention for DEM
                j = full_idx.get(iid)
                mask[i] = mask[i] and j is not None and bool(full.ok[j])
            r, h, idx = cell.select(mask)
            for i_local, i in enumerate(idx):
                j = full_idx[cell.ids[i]]
                n = int(r[i_local]["n_vis_full"])
                a = np.asarray(full.attn[j], dtype=np.float64)
                if a.size % n != 0:
                    raise ValueError(f"attention size {a.size} not a multiple of N={n} for {cell.ids[i]}")
                dems.append(dem_features(a.reshape(-1, n), cell.resid[i]))
            recs += r
            Hs.append(h)
        H = np.concatenate(Hs)
        D = np.array(dems)
        y = np.array([r["failure"] for r in recs], int)
        tasks = np.array([r["task"] for r in recs])
        clusters = np.array([r["cluster_id"] for r in recs])
        dev = dev_mask(clusters, float(pre["dev_fraction"]), seed)
        best_out, choice = best_output_baseline(output_scores(recs), y, tasks, dev)
        best_out, _ = impute_by_task(best_out, tasks)
        sc, _, _ = monitor_block(recs, H, y, tasks, clusters, dev, pre, seed, layer=choices["layer_index"],
                                 C=choices["C_probe"], C_f=choices["C_fusion"], C_o=choices["C_output_fusion"],
                                 extra=D)
        main = ~dev
        rm = [r for r, m in zip(recs, main, strict=True) if m]
        kept = np.array([r.get("obj_kept_frac", np.nan) if r.get("obj_kept_frac") is not None else np.nan for r in rm], float)
        scores_main = {"BEST_OUTPUT": best_out[main], **sc, "DEM_l0": D[main][:, 0]}
        per_cell[op] = {"all_items": summarize_scores(y[main], scores_main, tasks[main]),
                        "n_items_main": int(main.sum()), "n_failures_main": int(y[main].sum()),
                        "best_output_choice": choice}
        pooled["y"].append(y[main])
        pooled["strata"].append(np.array([op] * int(main.sum())))
        pooled["clusters"].append(clusters[main])
        pooled["tasks"].append(tasks[main])
        pooled["kept"].append(kept)
        for k in ("BEST_OUTPUT", "M2_probe", "M2f_fusion", "M2e_erasure_aware", "DEM_l0", "M1f_output_fusion"):
            pooled[k].append(scores_main[k])
    if not pooled["y"]:
        return {"status": "no G0b cells found"}, {}
    P = {k: np.concatenate(v) for k, v in pooled.items()}
    thr = float(pre["removed_evidence_max_kept_frac"])
    rem = ~np.isnan(P["kept"]) & (P["kept"] <= thr)
    y, strata, clusters = P["y"][rem], P["strata"][rem], P["clusters"][rem]
    scores = {k: P[k][rem] for k in ("BEST_OUTPUT", "M2_probe", "M2f_fusion", "M2e_erasure_aware", "DEM_l0",
                                     "M1f_output_fusion")}
    res = {"per_cell_all_items": per_cell, "removed_evidence_threshold": thr,
           "n_removed_evidence_items": int(rem.sum()), "n_removed_evidence_failures": int(y.sum()),
           "by_operator_counts": {str(o): {"items": int((strata == o).sum()), "failures": int(y[strata == o].sum())}
                                  for o in np.unique(strata)}}
    draws = {}
    if y.sum() >= 10 and (1 - y).sum() >= 10:
        res["summary"] = summarize_scores(y, scores, strata)
        primary = [("M2f_fusion", "BEST_OUTPUT"), ("M2_probe", "BEST_OUTPUT")]
        secondary = [("M2e_erasure_aware", "M2f_fusion"), ("M2e_erasure_aware", "BEST_OUTPUT"), ("DEM_l0", "BEST_OUTPUT"),
                     ("M2f_fusion", "M1f_output_fusion")]
        res["bootstrap"], draws = paired_bootstrap(y, scores, strata, clusters, primary + secondary, int(pre["n_boot"]),
                                                   seed + 2, resample_strata=P["tasks"][rem])
        zero = (P["kept"][rem] == 0)
        if zero.sum() > 20 and 0 < y[zero].sum() < zero.sum():
            res["zero_kept_bin"] = {"n": int(zero.sum()), "failures": int(y[zero].sum()),
                                    "auroc": {k: auroc(y[zero], s[zero]) for k, s in scores.items()}}
    else:
        res["summary"] = "too few removed-evidence failures or successes for AUROC"
    return res, draws


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prereg", default="prereg/G0_thresholds.yaml")
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--n-boot", type=int, default=None, help="override (tests only)")
    args = ap.parse_args()
    exp = load_yaml(args.exp)
    pre = load_yaml(args.prereg)
    if args.n_boot:
        pre["n_boot"] = args.n_boot
    seed = int(pre["seed"])
    results_dir = Path(args.results_dir) if args.results_dir else load_paths()["results_dir"] / exp["name"]
    mdir = results_dir / args.model
    cells = {}
    for c in exp["cells"]:
        if c.get("models") and args.model not in c["models"]:
            continue
        cells[cell_name(c)] = Cell(mdir / cell_name(c))
    log("g0_start", model=args.model, cells=sorted(cells))
    g0a, draws_a, choices = run_g0a(cells, exp, pre, seed)
    log("g0a_done", model=args.model, delta=g0a["bootstrap"]["M2f_fusion - BEST_OUTPUT"])
    g0b, draws_b = run_g0b(cells, exp, pre, seed, choices)
    log("g0b_done", model=args.model, n_removed_failures=g0b.get("n_removed_evidence_failures"))
    out_dir = results_dir / "analysis" / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"g0_{args.model}.json").write_text(json.dumps({"model": args.model, "g0a": g0a, "g0b": g0b}, indent=2,
                                                              default=float), encoding="utf-8")
    np.savez(out_dir / f"g0_draws_{args.model}.npz",
             **{f"a::{k}": v for k, v in draws_a.items()}, **{f"b::{k}": v for k, v in draws_b.items()})
    log("g0_written", path=str(out_dir))


if __name__ == "__main__":
    main()
