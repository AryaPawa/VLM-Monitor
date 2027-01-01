"""Exp 4 (P4, gate G4): one budget-aware failure monitor, repaired and certified with few labels.  CPU only, reads the Exp 1 cache.

    python -m cra.exp4.analyze --check                                  # are all Exp 1 cells what they should be? scores nothing
    python -m cra.exp4.analyze --model llava15_7b --monitor output      # records only: runs on a laptop
    python -m cra.exp4.analyze --model llava15_7b --monitor fusion      # needs the hidden states
    python -m cra.exp4.analyze --decide                                 # -> results/exp1/analysis/exp4/Exp4_decision.md

monitors.py fits the monitors, transfer.py answers P4a (does it carry over to a new budget and operator?), certify.py answers P4b
(what can n labels promise?), this file runs both and applies the pre-registered rules.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm
from threadpoolctl import threadpool_limits

from cra.analysis.bootstrap import cluster_weights
from cra.analysis.metrics import threshold_at_fpr
from cra.exp2.analyze import check
from cra.exp2.data import BadCell, Cache, config_name
from cra.exp4.certify import METRICS, REFIT, VIEWS, Cell, choose_refit_C, image_resample, label_draws
from cra.exp4.monitors import NAMES, cross_fit, small_refit_inputs, sources, targets
from cra.exp4.transfer import auroc_draws, recovery
from cra.occlusion.analyze import require_committed
from cra.utils.config import REPO_ROOT, load_paths, load_yaml
from cra.utils.logging import log

PREREG_MD, PREREG_YAML = "prereg/Exp4_preregistration.md", "prereg/Exp4_thresholds.yaml"
SCENARIOS = {"new budget": "m4_budget", "new budget and operator": "m4_operator"}  # the two tests of P4a, on the same cells
RIVALS = ("frozen", REFIT)  # P4b: M4 must certify a lower rate than both
POPULATIONS = ("all", "answered")  # answered: without the questions on which the model refused, which a user can see


def answered(group: np.ndarray) -> np.ndarray:
    """Questions on which the model gave an answer (its refusals are the groups '...:abst' and '...:abstained')."""
    return ~np.array([g.endswith((":abst", ":abstained")) for g in group.astype(str)])


# ---------------------------------------------------------------------- one model, one monitor
def transfer_part(S: dict, y, task, keep, cells: list[int], W, pre: dict, alpha: float) -> dict:
    """P4a on some cells: AUROC averaged over the cells, for every monitor against the frozen one and the refit."""
    A = {k: np.mean([auroc_draws(S[k][c], y[c], task, W * keep[c]) for c in cells], axis=0) for k in NAMES}
    return {k: recovery(A["frozen"], A[k], A["refit"], pre, alpha) for k in NAMES if k not in ("frozen", "refit")}


def certificate_part(cells: dict[int, Cell], keep, cluster, task, pre: dict, alpha: float) -> dict:
    """P4b, for the plain scores and for the ranks within a task."""
    seed, items, few, few_refit = int(pre["seed"]), np.arange(task.size), int(pre["n_splits_per_boot"]), int(pre["n_splits_per_boot_refit"])
    runs = [label_draws(x, items[keep[c]], int(pre["n_splits"]), int(pre["n_splits_refit"]), pre, [seed, 0, c]) for c, x in cells.items()]
    boots = {v: {k: [] for k in runs[0][v]} for v in VIEWS}
    for b in range(int(pre["n_boot_populations"])):
        drawn = image_resample(cluster, task, np.random.default_rng([seed, 1, b]))
        r = [label_draws(x, drawn[keep[c][drawn]], few, few_refit, pre, [seed, 2, b, c]) for c, x in cells.items()]
        for v in VIEWS:
            for k, u in boots[v].items():
                u.append(np.mean([np.nanmean(q[v][k][:, :, METRICS.index("bound")], axis=1) for q in r], axis=0))
    out = {v: certificate_summary({k: np.stack([r[v][k] for r in runs]) for k in runs[0][v]}, {k: np.array(u) for k, u in boots[v].items()}, pre, alpha)
           for v in VIEWS}
    plain, ranks = (out[v]["verdict"] for v in VIEWS)
    out["verdict"] = {m: plain[m] if plain[m] != "lower" or ranks[m] == "lower" else "lower only by telling tasks apart" for m in plain}
    return out


def certificate_summary(M: dict[str, np.ndarray], boots: dict[str, np.ndarray], pre: dict, alpha: float) -> dict:
    """M[monitor] = [cell, n, draw, metric], NaN = a draw without a small refit; boots[monitor] = [image resample, n], mean bound.
    -> certified bound per monitor and n (mean over label draws and cells), M4 against the others, how often each was wrong."""
    ns, U, bad = [str(n) for n in pre["n_labels"]], METRICS.index("bound"), METRICS.index("violated")
    out = {"levels": {k: {n: {q: float(np.nanmean(x[:, i, :, j])) for j, q in enumerate(METRICS)}
                          | {"bound_se": float(boots[k][:, i].std(ddof=1)), "worst_cell_violated": float(np.nanmean(x[:, i, :, bad], axis=1).max())}
                          for i, n in enumerate(ns)} for k, x in M.items()}, "against": {}}
    for m4 in SCENARIOS.values():
        for k in M.keys() - set(SCENARIOS.values()):
            out["against"][f"{m4} - {k}"] = r = {}
            for i, n in enumerate(ns):
                d = float(np.nanmean(M[m4][:, i, :, U] - M[k][:, i, :, U]))  # the same draws on both sides
                se = float((boots[m4][:, i] - boots[k][:, i]).std(ddof=1))
                r[n] = {"point": d, "se": se, "ci95": [d - 1.96 * se, d + 1.96 * se], "upper": d + float(norm.isf(alpha)) * se}
    out["verdict"] = {m4: certificate_verdict(out, m4, pre) for m4 in SCENARIOS.values()}
    return out


def certificate_verdict(r: dict, m4: str, pre: dict) -> str:
    """'lower': at every n of n_decide the bound of M4 is certainly below that of both rivals, and it is wrong in at most delta."""
    ns, delta = [str(n) for n in pre["n_decide"]], float(pre["delta_fpr"]) + float(pre["delta_pU"])
    if any(r["levels"][m4][n]["violated"] > delta for n in ns):
        return "not valid"
    return "lower" if all(r["against"][f"{m4} - {k}"][n]["upper"] < 0 for k in RIVALS for n in ns) else "not lower"


def without_labels(S: dict, y, src: list[int], cells: list[int], fpr: float) -> dict:
    """No label of the new cell at all: the threshold comes from the configurations each monitor was fitted on. No guarantee."""
    out = {}
    for k, home in (("frozen", [0]), ("pooled", src), ("m4_budget", src)):
        T = threshold_at_fpr(np.concatenate([y[c] for c in home]), np.concatenate([S[k][c] for c in home]), fpr)
        out[k] = {"fpr": float(np.mean([(S[k][c][y[c] == 0] > T).mean() for c in cells])),
                  "pU": float(np.mean([((y[c] == 1) & (S[k][c] <= T)).mean() for c in cells]))}
    return out


def analyze(D: Cache, monitor: str) -> tuple[dict, dict]:
    pre, model = D.pre, D.mdir.name
    log("exp4_loaded", model=model, monitor=monitor, configs=len(D.cfgs), items=len(D.item_ids), dropped=D.n_dropped)
    S, choice = cross_fit(D, monitor)
    main, cells, alpha = ~D.dev, targets(D), float(pre["alpha"]) / len(pre["models"])
    y, group, task, cluster = D.y[:, main], D.group[:, main], D.task[main], D.cluster[main]
    keep = {"all": np.ones(y.shape, bool), "answered": np.array([answered(g) for g in group])}
    W = np.vstack([np.ones((1, task.size), np.float32), cluster_weights(cluster, task, int(pre["n_boot"]), int(pre["seed"]))])
    transfer = {p: transfer_part(S, y, task, keep[p], cells, W, pre, alpha) for p in POPULATIONS}
    seen = [c for c in sources(D) if c]
    known_budgets = transfer_part(S, y, task, keep["all"], seen, W, pre, alpha)  # 50% and 25%: only the operator is new to m4_operator
    log("exp4_transfer", model=model, monitor=monitor, **{k: transfer["all"][m]["verdict"] for k, m in SCENARIOS.items()})
    del W
    small, refit_C = {}, {}
    for c in cells:
        R_dev, R = small_refit_inputs(D, monitor, choice["base"], c)
        refit_C[config_name(D.cfgs[c])] = C = choose_refit_C(R_dev, D.y[c, D.dev], D.cluster[D.dev], pre, int(pre["seed"]))
        small[c] = Cell(y[c], cluster, task, {k: S[k][c] for k in NAMES}, R, C)
    certified = {}
    for p in POPULATIONS:
        certified[p] = certificate_part(small, keep[p], cluster, task, pre, alpha)
        log("exp4_certificate", model=model, monitor=monitor, population=p, **certified[p]["verdict"])
    per_cell = {config_name(D.cfgs[c]): {"failure_rate": float(y[c].mean()), "refused": float(1 - keep["answered"][c].mean())} for c in cells}
    out = {"model": model, "monitor": monitor, "n_items_main": int(main.sum()), "n_items_dev": int(D.dev.sum()), "n_dropped": D.n_dropped,
           "choice": choice, "refit_C": refit_C, "target_cells": per_cell, "transfer": transfer, "known_budgets": known_budgets,
           "certified": certified, "without_labels": without_labels(S, y, sources(D), cells, float(pre["target_fpr"]))}
    arrays = S | {"y": y, "group": group, "item_ids": np.array(D.item_ids)[main], "task": task, "cluster": cluster,
                  "configs": np.array([config_name(k) for k in D.cfgs])}
    return out, arrays


# ---------------------------------------------------------------------- all models
def decide(res: dict[str, dict], pre: dict, population: str = "all") -> dict:
    """P4a, P4b and gate G4 for one monitor. The gate uses population 'all' (the plan's definition of a failure)."""
    missing = sorted(set(pre["models"]) - set(res))
    a = {m: {k: r["transfer"][population][x]["verdict"] for k, x in SCENARIOS.items()} for m, r in res.items()}
    b = {m: r["certified"][population]["verdict"]["m4_budget"] for m, r in res.items()}
    out = {"P4a_verdicts": a, "P4b_verdicts": b, "missing_models": missing}
    if missing:
        s = f"INCOMPLETE (missing: {', '.join(missing)})"
        return out | {"P4a": s, "P4b": s, "G4": "INCOMPLETE"}
    need = int(pre["min_models"])
    first = next(iter(SCENARIOS))
    if sum(set(v.values()) == {"recovered"} for v in a.values()) >= need:
        p4a = "SUPPORTED"
    elif sum(v[first] == "not recovered" for v in a.values()) >= need:
        p4a = "REFUTED (a refit per budget is needed)"
    elif sum(v[first] == "recovered" for v in a.values()) >= need:
        p4a = "PARTLY SUPPORTED (new budget only)"
    else:
        p4a = "NOT SUPPORTED"
    p4b = "SUPPORTED" if sum(v == "lower" for v in b.values()) >= need else "NOT SUPPORTED"
    return out | {"P4a": p4a, "P4b": p4b, "G4": "PASS" if "SUPPORTED" in (p4a, p4b) else "FAIL"}


def to_markdown(dec: dict, res: dict, pre: dict) -> str:
    pp = lambda x: f"{100 * x:.1f}"
    ci = lambda s, k=100: f"{k * s['point']:+.1f} [{k * s['ci95'][0]:+.1f}, {k * s['ci95'][1]:+.1f}]"
    ns = [str(n) for n in pre["n_labels"]]
    L = ["# Exp 4: a budget-aware monitor and its certificate (generated by cra.exp4.analyze; do not edit by hand)", "",
         f"New cells: every operator at {100 * float(pre['target_budget']):.0f}% of the tokens. M4 was fitted on "
         f"{', '.join(f'{100 * float(b):.0f}%' for b in pre['source_budgets'])}. Intervals are 95%; verdicts use one-sided bounds at 0.05 / number of models."]
    for mon, by_pop in dec.items():
        d = by_pop["all"]
        L += ["", f"## Monitor: {mon}", "", f"**P4a: {d['P4a']}**  |  **P4b: {d['P4b']}**  |  gate G4: {d['G4']}", "",
              f"Refusals left out (secondary, not the gate): P4a {by_pop['answered']['P4a']}, P4b {by_pop['answered']['P4b']}", "",
              "### P4a: share of the refit's AUROC gain that M4 recovers", "",
              "| model | questions | new for M4 | AUROC frozen / M4 / refit | gain of the refit (points) | gain of M4 (points) | recovered | "
              "realigned, pooled (points) | verdict |", "|---|---|---|---|---|---|---|---|---|"]
        for m, r in res[mon].items():
            rows = [(p, k, r["transfer"][p], x) for p in POPULATIONS for k, x in SCENARIOS.items()]
            rows += [("all, at 50% and 25%", "operator", r["known_budgets"], "m4_operator")]
            for p, k, t, x in rows:
                q = t[x]
                share = "-" if q["share"] is None else f"{100 * q['share']:.0f}%" + (
                    f" [{100 * q['share_ci95'][0]:.0f}, {100 * q['share_ci95'][1]:.0f}]" if q["share_ci95"] else "")
                L.append(f"| {m} | {p} | {k} | {q['auroc_frozen']['point']:.3f} / {q['auroc']['point']:.3f} / {q['auroc_refit']['point']:.3f} | "
                         f"{ci(q['refit_gain'])} | {ci(q['gain'])} | {share} | {100 * t['realign']['gain']['point']:+.1f}, "
                         f"{100 * t['pooled']['gain']['point']:+.1f} | {q['verdict']} |")
        L += ["", "### P4b: certified undetected-failure rate (%), mean over the new cells and the label draws; lower is better", "",
              f"With probability {1 - float(pre['delta_fpr']) - float(pre['delta_pU']):.2f} the true rate is below the bound and false alarms are at most "
              f"{100 * float(pre['target_fpr']):.0f}%. `refit_n` trains on half of the n labels and certifies with the rest; `refit` had thousands. "
              "`within task`: every score replaced by its rank within its task, so that knowing which task is harder does not help.", ""]
        L += [f"* {m}, {p}: M4 is **{r['certified'][p]['verdict']['m4_budget']}**" for m, r in res[mon].items() for p in POPULATIONS]
        L += ["", "| model | questions | scores | monitor | " + " | ".join(f"n = {n}" for n in ns) + " | true rate at largest n | wrong certificates, worst n | verdict |",
              "|---|---|---|---|" + "---|" * (len(ns) + 3)]
        rows = [(m, p, v, r["certified"][p][v]) for m, r in res[mon].items() for p in POPULATIONS for v in VIEWS]
        for m, p, v, c in rows:
            for k, x in c["levels"].items():
                L.append(f"| {m} | {p} | {v} | {k} | " + " | ".join(pp(x[n]["bound"]) for n in ns) + f" | {pp(x[ns[-1]]['pU'])} | "
                         f"{pp(max(x[n]['violated'] for n in ns))}% | {c['verdict'].get(k, '')} |")
        L += ["", "| model | questions | scores | M4 minus | " + " | ".join(f"n = {n}" for n in ns) + " |", "|---|---|---|---|" + "---|" * len(ns)]
        for m, p, v, c in rows:
            for k in RIVALS:
                L.append(f"| {m} | {p} | {v} | {k} | " + " | ".join(ci(c["against"][f"m4_budget - {k}"][n]) for n in ns) + " |")
        L += ["", "### No label of the new cell: threshold taken from the monitor's own training configurations (no guarantee)", "",
              "| model | monitor | false alarms (%; 10 was the aim) | undetected failures (%) |", "|---|---|---|---|"]
        L += [f"| {m} | {k} | {pp(v['fpr'])} | {pp(v['pU'])} |" for m, r in res[mon].items() for k, v in r["without_labels"].items()]
    return "\n".join(L) + "\n"


def write_csv(path: Path, res: dict) -> None:
    """The certified label curves: the source of Figure 5."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["monitor", "model", "questions", "scores", "certified_monitor", "n_labels", *METRICS, "bound_se", "worst_cell_violated"])
        for mon, by_model in res.items():
            for m, r in by_model.items():
                for p in POPULATIONS:
                    for v in VIEWS:
                        for k, by_n in r["certified"][p][v]["levels"].items():
                            for n, x in by_n.items():
                                w.writerow([mon, m, p, v, k, n, *(x[q] for q in METRICS), x["bound_se"], x["worst_cell_violated"]])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--exp", default="configs/exp1.yaml")
    ap.add_argument("--check", action="store_true", help="check the cells of all (or --model) models; scores nothing")
    ap.add_argument("--model", default=None)
    ap.add_argument("--monitor", default=None, choices=["output", "fusion"])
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
    adir = rdir / "analysis" / "exp4"
    adir.mkdir(parents=True, exist_ok=True)
    if args.monitor:
        try:
            with threadpool_limits(limits=1):  # many small fits: several threads made them about 10 times slower
                res, arrays = analyze(Cache(rdir / args.model, exp, pre), args.monitor)
        except BadCell as e:
            raise SystemExit(f"{e}\nNothing was written. Run --check for all problems.") from e
        res["prereg"] = pre
        name = f"exp4_{args.model}_{args.monitor}"
        np.savez_compressed(adir / f"{name}_scores.npz", **arrays)
        (adir / f"{name}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        log("exp4_written", path=str(adir / f"{name}.json"))
        return
    res = {}
    for mon in pre["monitors"]:
        found = {m: adir / f"exp4_{m}_{mon}.json" for m in pre["models"]}
        found = {m: json.loads(p.read_text(encoding="utf-8")) for m, p in found.items() if p.exists()}
        if found:
            res[mon] = found
    if not res:
        raise SystemExit(f"no exp4_<model>_<monitor>.json in {adir}; run --model M --monitor K first")
    old = [f"{m}/{mon}" for mon, by_model in res.items() for m, r in by_model.items() if r["prereg"] != pre]
    if old:
        raise SystemExit(f"{old} were computed with other pre-registered values than {PREREG_YAML} has now; run them again")
    dec = {mon: {p: decide(r, pre, p) for p in POPULATIONS} for mon, r in res.items()}
    md = to_markdown(dec, res, pre)
    (adir / "Exp4_decision.json").write_text(json.dumps(dec, indent=2), encoding="utf-8")
    (adir / "Exp4_decision.md").write_text(md, encoding="utf-8")
    write_csv(adir / "exp4_label_curves.csv", res)
    print(md)


if __name__ == "__main__":
    main()
