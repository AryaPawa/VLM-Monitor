"""Exp 2 (P2): why do failure monitors break under visual-token compression?  CPU only, reads the Exp 1 cache.

    python -m cra.exp2.analyze --check                                  # are all Exp 1 cells what they should be? scores nothing
    python -m cra.exp2.analyze --model llava15_7b --monitor output      # records only: runs on a laptop
    python -m cra.exp2.analyze --model llava15_7b --monitor fusion      # needs the hidden states; also: probe
    python -m cra.exp2.analyze --decide                                 # -> results/exp1/analysis/exp2/Exp2_decision.md

data.py loads and checks the cells, monitors.py fits the monitors, decompose.py splits the loss, this file reports.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from cra.analysis.bootstrap import cluster_weights
from cra.analysis.metrics import stratified_auroc
from cra.exp2.data import BadCell, Cache, check_model, config_name
from cra.exp2.decompose import decompose, decompose_both_mixes
from cra.exp2.monitors import choose, cross_fit
from cra.occlusion.analyze import require_committed
from cra.utils.config import REPO_ROOT, load_paths, load_yaml
from cra.utils.logging import log

PREREG_MD, PREREG_YAML = "prereg/Exp2_preregistration.md", "prereg/Exp2_thresholds.yaml"
CLEAN = ("threshold", "information", "direction + mix")  # verdicts that name one dominant term


# ---------------------------------------------------------------------- one model, one monitor
def summary(b: np.ndarray, alpha_verdict: float) -> dict:
    """b[0] = estimate, b[1:] = resamples.  lower / upper: one-sided bounds at the level the verdicts use."""
    r = b[1:]
    if not np.isfinite(b).all():
        raise RuntimeError("a statistic is undefined in some resample")
    return {"point": float(b[0]), "ci95": [float(q) for q in np.quantile(r, [0.025, 0.975])],
            "lower": float(np.quantile(r, alpha_verdict)), "upper": float(np.quantile(r, 1 - alpha_verdict))}


def threshold_moved(s: dict[str, dict], pre: dict) -> bool:
    d = s["drift_fpr"]
    return bool(abs(d["point"]) >= float(pre["material_drift"]) and (d["lower"] > 0 or d["upper"] < 0))


def regime_verdict(s: dict[str, dict], pre: dict) -> str:
    """Which term dominates in one budget regime (rules: prereg/Exp2_preregistration.md)."""
    margin, drift = float(pre["material_gap"]), float(pre["material_drift"])
    if s["gap"]["point"] >= margin and s["gap"]["lower"] > 0:  # detection is lost even at matched false alarms
        if s["info_minus_rest"]["lower"] > 0:
            return "information"
        return "direction + mix" if s["info_minus_rest"]["upper"] < 0 else "mixed"
    if s["gap"]["upper"] < margin:  # nothing material left once the threshold is re-set
        if threshold_moved(s, pre):
            return "threshold"
        d = s["drift_fpr"]
        return "no degradation" if max(abs(d["lower"]), abs(d["upper"])) < drift else "unclear"
    return "unclear"


def analyze(D: Cache, monitor: str) -> tuple[dict, dict]:
    pre, model = D.pre, D.mdir.name
    log("exp2_loaded", model=model, monitor=monitor, configs=len(D.cfgs), items=len(D.item_ids), dropped=D.n_dropped)
    spec = choose(D, monitor)
    S = cross_fit(D, monitor, spec)
    main = ~D.dev
    y, g, task = D.y[:, main], D.group[:, main], D.task[main]
    W = np.vstack([np.ones((1, main.sum()), np.float32), cluster_weights(D.cluster[main], task, int(pre["n_boot"]), int(pre["seed"]))])
    a = float(pre["alpha"]) / len(pre["models"])
    rows, boots = {}, {}
    for c in range(1, len(D.cfgs)):
        scores = {"m1_full": S["frozen"][0], "m1_c": S["frozen"][c], "mc_c": S["refit"][c], "mc_full": S["refit_on_full"][c]}
        args = (scores, y[0], y[c], g[0], g[c], task)
        r = decompose(*args, W, float(pre["target_fpr"]), int(pre["min_group_failures"]))
        b = boots[c] = r["boot"]
        b["info_minus_rest"] = b["phi_info"] - b["phi_stale"] - b["phi_mix"]
        rows[config_name(D.cfgs[c])] = {
            "operator": D.cfgs[c][0], "budget": D.cfgs[c][1], "stats": {k: summary(v, a) for k, v in b.items()},
            "detail": r["detail"], "both_mixes": decompose_both_mixes(*args, float(pre["target_fpr"]), int(pre["min_group_failures"])),
            "auroc": {k: stratified_auroc(y[c], S[k][c], task) for k in ("frozen", "refit")}}
        log("exp2_config", model=model, monitor=monitor, config=config_name(D.cfgs[c]))
    regimes = {}
    for name, budgets in pre["regimes"].items():
        cs = [c for c in boots if any(abs(D.cfgs[c][1] - q) < 1e-9 for q in budgets)]
        if not cs:
            raise BadCell(f"no configuration in regime {name}")
        st = {k: summary(np.mean([boots[c][k] for c in cs], axis=0), a) for k in boots[cs[0]]}
        regimes[name] = {"configs": [config_name(D.cfgs[c]) for c in cs], "stats": st, "verdict": regime_verdict(st, pre),
                         "threshold_moved": threshold_moved(st, pre)}
    out = {"model": model, "monitor": monitor, "choice": spec, "n_items_main": int(main.sum()), "n_items_dev": int(D.dev.sum()),
           "n_dropped": D.n_dropped, "failures_main": {config_name(k): int(v) for k, v in zip(D.cfgs, y.sum(1), strict=True)},
           "auroc_full": stratified_auroc(y[0], S["frozen"][0], task), "configs": rows, "regimes": regimes}
    arrays = {k: v for k, v in S.items()} | {"y": y, "group": g, "item_ids": np.array(D.item_ids)[main], "task": task,
                                             "cluster": D.cluster[main], "configs": np.array([config_name(k) for k in D.cfgs])}
    return out, arrays


# ---------------------------------------------------------------------- all models
def decide(res: dict[str, dict], pre: dict) -> dict:
    """P2 and gate G2 for one monitor, from the per-model verdicts."""
    missing = sorted(set(pre["models"]) - set(res))
    v = {m: {k: x["verdict"] for k, x in r["regimes"].items()} for m, r in res.items()}
    out = {"verdicts": v, "missing_models": missing}
    if missing:
        return out | {"P2": f"INCOMPLETE (missing: {', '.join(missing)})", "G2": "INCOMPLETE"}
    need = int(pre["min_models"])
    count = {k: Counter(x[k] for x in v.values()) for k in pre["regimes"]}
    moderate = count["moderate"]["threshold"] + count["moderate"]["direction + mix"] >= need
    severe = count["severe"]["information"] >= need
    if moderate and severe:
        p2 = "SUPPORTED"
    elif count["moderate"]["information"] >= need:
        p2 = "REFUTED (information dominates already at 25-50%)"
    else:
        p2 = "PARTLY SUPPORTED (" + ("25-50%" if moderate else "11%") + " only)" if moderate or severe else "NOT SUPPORTED"
    dominant = {k: next((t for t in CLEAN if n[t] >= need), None) for k, n in count.items()}
    return out | {"P2": p2, "G2": "PASS" if all(dominant.values()) else "FAIL", "dominant": dominant}


def _pp(s: dict) -> str:
    return f"{100 * s['point']:+.1f} [{100 * s['ci95'][0]:+.1f}, {100 * s['ci95'][1]:+.1f}]"


def to_markdown(dec: dict[str, dict], res: dict[str, dict[str, dict]]) -> str:
    L = ["# Exp 2: why monitors break under compression (generated by cra.exp2.analyze; do not edit by hand)", "",
         "All numbers in percentage points [95% CI]. Gap = extra missed failures of the frozen monitor at a re-set 10% false-alarm threshold. "
         "Gap = stale direction + information + failure mix (exact, before rounding). Verdicts use one-sided bounds at 0.05 / number of models."]
    for mon, d in dec.items():
        L += ["", f"## Monitor: {mon}", "", f"**P2: {d['P2']}**  |  gate G2: {d['G2']}", "",
              "| model | regime | false alarms: old threshold, change | misses: old minus re-set threshold | gap | stale direction | information | "
              "failure mix | verdict | threshold moved too |", "|---|---|---|---|---|---|---|---|---|---|"]
        for m, r in res[mon].items():
            for k, x in r["regimes"].items():
                s = x["stats"]
                L.append(f"| {m} | {k} ({len(x['configs'])} configs) | " + " | ".join(_pp(s[q]) for q in (
                    "drift_fpr", "drift_fnr", "gap", "phi_stale", "phi_info", "phi_mix")) + f" | {x['verdict']} | {'yes' if x['threshold_moved'] else 'no'} |")
        L += ["", "| model | config | misses full / frozen, re-set / refit | false alarms, old threshold | gap | stale | information | mix | "
              "information if the mix of successes is also held fixed | undetected failures, change: behaviour / monitor | AUROC frozen / refit |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for m, r in res[mon].items():
            for c, x in r["configs"].items():
                s, p = x["stats"], lambda q: 100 * x["stats"][q]["point"]
                L.append(f"| {m} | {c} | {p('fnr_full'):.1f} / {p('fnr_frozen_reset'):.1f} / {p('fnr_refit'):.1f} | {p('fpr_frozen_deployed'):.1f} | "
                         f"{_pp(s['gap'])} | {p('phi_stale'):+.1f} | {p('phi_info'):+.1f} | {p('phi_mix'):+.1f} | {100 * x['both_mixes']['phi_info']:+.1f} | "
                         f"{p('dpU_behaviour'):+.1f} / {p('dpU_monitor'):+.1f} | {x['auroc']['frozen']:.3f} / {x['auroc']['refit']:.3f} |")
    return "\n".join(L) + "\n"


def write_csv(path: Path, res: dict[str, dict[str, dict]]) -> None:
    """One row per monitor, model, configuration or regime, and statistic: the source of Figure 3."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["monitor", "model", "level", "name", "statistic", "point", "ci_low", "ci_high"])
        for mon, by_model in res.items():
            for m, r in by_model.items():
                for level in ("configs", "regimes"):
                    for name, x in r[level].items():
                        for k, s in x["stats"].items():
                            w.writerow([mon, m, level[:-1], name, k, s["point"], *s["ci95"]])


def check(rdir: Path, exp: dict, pre: dict, models: list[str]) -> bool:
    good = True
    for m in models:
        r = check_model(rdir / m, exp, pre)
        bad = r["problems"]
        good &= not bad
        print(f"{m}: {'OK' if not bad else 'NOT READY'}, {r['cells'] - len(bad)} of {r['cells']} cells as expected, "
              f"{r['cells_without_arrays']} without hidden states" + (" (only --monitor output can run)" if r["cells_without_arrays"] else ""))
        for b in bad[:10]:
            print("   ", b)
        if len(bad) > 10:
            print(f"    ... and {len(bad) - 10} more")
    return good


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--exp", default="configs/exp1.yaml")
    ap.add_argument("--check", action="store_true", help="check the cells of all (or --model) models; scores nothing")
    ap.add_argument("--model", default=None)
    ap.add_argument("--monitor", default=None, choices=["output", "fusion", "probe"])
    ap.add_argument("--decide", action="store_true")
    ap.add_argument("--results-dir", default=None, help="folder that holds <model>/<cell>/merged (default: results/exp1)")
    ap.add_argument("--prereg-md", default=PREREG_MD)
    ap.add_argument("--test-overrides", default=None, help="tests only: JSON that replaces pre-registered values")
    args = ap.parse_args()
    if args.check + args.decide + bool(args.monitor) != 1 or (args.monitor and not args.model):
        raise SystemExit("give one of: --check | --model M --monitor K | --decide")
    exp, pre = load_yaml(args.exp), load_yaml(PREREG_YAML) | json.loads(args.test_overrides or "{}")
    if args.model and args.model not in pre["models"]:
        raise SystemExit(f"{args.model} is not one of the pre-registered models {pre['models']}")
    rdir = Path(args.results_dir) if args.results_dir else load_paths()["results_dir"] / exp["name"]
    if args.check:
        raise SystemExit(0 if check(rdir, exp, pre, [args.model] if args.model else pre["models"]) else 1)
    require_committed(REPO_ROOT / args.prereg_md)
    adir = rdir / "analysis" / "exp2"
    adir.mkdir(parents=True, exist_ok=True)
    if args.monitor:
        try:
            with threadpool_limits(limits=1):  # many small fits: several threads made them about 10 times slower
                res, arrays = analyze(Cache(rdir / args.model, exp, pre), args.monitor)
        except BadCell as e:
            raise SystemExit(f"{e}\nNothing was written. Run --check for all problems.") from e
        res["prereg"] = pre
        name = f"exp2_{args.model}_{args.monitor}"
        np.savez_compressed(adir / f"{name}_scores.npz", **arrays)
        (adir / f"{name}.json").write_text(json.dumps(res, indent=2, default=lambda o: np.asarray(o).tolist()), encoding="utf-8")
        log("exp2_written", path=str(adir / f"{name}.json"), verdicts={k: v["verdict"] for k, v in res["regimes"].items()})
        return
    res = {}
    for mon in pre["monitors"]:
        found = {m: adir / f"exp2_{m}_{mon}.json" for m in pre["models"]}
        found = {m: json.loads(p.read_text(encoding="utf-8")) for m, p in found.items() if p.exists()}
        if found:
            res[mon] = found
    if not res:
        raise SystemExit(f"no exp2_<model>_<monitor>.json in {adir}; run --model M --monitor K first")
    old = [f"{m}/{mon}" for mon, by_model in res.items() for m, r in by_model.items() if r["prereg"] != pre]
    if old:
        raise SystemExit(f"{old} were computed with other pre-registered values than {PREREG_YAML} has now; run them again")
    dec = {mon: decide(r, pre) for mon, r in res.items()}
    md = to_markdown(dec, res)
    (adir / "Exp2_decision.json").write_text(json.dumps(dec, indent=2), encoding="utf-8")
    (adir / "Exp2_decision.md").write_text(md, encoding="utf-8")
    write_csv(adir / "exp2_terms.csv", res)
    print(md)


if __name__ == "__main__":
    main()
