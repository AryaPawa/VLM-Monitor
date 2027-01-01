"""Does the hidden state make an alarm miss fewer failures, and is that more than knowing the question?  CPU only.

    python -m cra.fair.compare --model M --fit exp2     # the two alarms of Exp 2 that also see the question; needs the hidden states
    python -m cra.fair.compare --model M --fit exp4     # the same for Exp 4
    python -m cra.fair.compare --model M                # compares them with the alarms that Exp 2 and Exp 4 have saved
    python -m cra.fair.compare --decide                 # -> results/exp1/analysis/fair/Fair_decision.md

Four alarms, fitted with the same code, folds and dev images, and two fair pairs:
                       without hidden state        with hidden state
    answer             output (Exp 2, Exp 4)       fusion (Exp 2, Exp 4)
    answer + question  question                    question_fusion
Gain = failures missed without the hidden state - failures missed with it, as a share of all failures, both at 10% false alarms on the
same questions of the same configuration. Only a gain in BOTH pairs counts. Rules: prereg/FairComparison_preregistration.md
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import norm
from threadpoolctl import threadpool_limits

from cra.analysis.bootstrap import cluster_weights
from cra.exp2 import monitors as exp2
from cra.exp2.analyze import PREREG_YAML as EXP2_YAML
from cra.exp2.data import BadCell, config_name
from cra.exp2.decompose import misses, thresholds
from cra.exp4 import monitors as exp4
from cra.exp4.analyze import PREREG_YAML as EXP4_YAML
from cra.exp4.analyze import answered
from cra.exp4.certify import METRICS, VIEWS, Cell, image_resample, label_draws
from cra.exp4.transfer import summary
from cra.fair.question import QuestionCache, choose_question_strength
from cra.occlusion.analyze import require_committed
from cra.utils.config import REPO_ROOT, load_paths, load_yaml
from cra.utils.logging import log

PREREG_MD, PREREG_YAML = "prereg/FairComparison_preregistration.md", "prereg/FairComparison_thresholds.yaml"
PAIRS = {"answer": ("output", "fusion"), "answer + question": ("question", "question_fusion")}  # (without, with) the hidden state
ALARMS = [a for p in PAIRS.values() for a in p]
RECIPE = {"question": "output", "question_fusion": "fusion"}  # the same recipe as in Exp 2 and Exp 4, on more columns
VERSIONS = {"refit": "exp2", "frozen": "exp2", "m4_budget": "exp4"}  # alarm version -> the experiment that fitted it
POPULATIONS = ("all", "answered")
ALIGNED = ("item_ids", "configs", "task", "cluster", "y", "group")
HELPS, KNOWS, NO_HELP, UNCLEAR = "helps", "no help beyond the question", "no help", "unclear"


# ---------------------------------------------------------------------- fitting the two alarms that see the question
def fit_question_alarms(mdir: Path, exp: dict, pre: dict, which: str) -> tuple[dict[str, np.ndarray], dict]:
    """Out-of-fold scores '<alarm>/<version>' [configuration, main item], and what the dev images chose."""
    D, out, choice = QuestionCache(mdir, exp, pre), {}, {}
    strength = choose_question_strength(D, (lambda d: exp2.choose(d, "output")) if which == "exp2" else (lambda d: exp4.base_spec(d, "output")))
    log("fair_question", model=mdir.name, experiment=which, share=strength["question_share"], **D.n_columns)
    for alarm, recipe in RECIPE.items():
        if which == "exp2":
            choice[alarm] = exp2.choose(D, recipe)
            S = exp2.cross_fit(D, recipe, choice[alarm])
        else:
            S, choice[alarm] = exp4.cross_fit(D, recipe)
        out |= {f"{alarm}/{v}": S[v] for v, e in VERSIONS.items() if e == which}
    main = ~D.dev
    return out | {"y": D.y[:, main], "group": D.group[:, main], "item_ids": np.array(D.item_ids)[main], "task": D.task[main],
                  "cluster": D.cluster[main], "configs": np.array([config_name(k) for k in D.cfgs])}, {"question": strength, "choice": choice, "columns": D.n_columns}


# ---------------------------------------------------------------------- loading
def read_scores(adir: Path, model: str) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, np.ndarray]]:
    """version -> alarm -> scores, and what they share. Stops unless every file is about the same questions with the same labels."""
    S, same, first = {v: {} for v in VERSIONS}, {}, None
    for e in ("exp2", "exp4"):
        files = {a: adir / e / f"{e}_{model}_{a}_scores.npz" for a in PAIRS["answer"]} | {"fair": adir / "fair" / f"fair_{e}_{model}_scores.npz"}
        for a, p in files.items():
            if not p.exists():
                cmd = f"cra.fair.compare --model {model} --fit {e}" if a == "fair" else f"cra.{e}.analyze --model {model} --monitor {a}"
                raise SystemExit(f"missing {p}\nrun first: python -m {cmd}")
            with np.load(p, allow_pickle=False) as z:
                now = {k: z[k] for k in ALIGNED}
                for v in (v for v, x in VERSIONS.items() if x == e):
                    S[v] |= {x: z[f"{x}/{v}"] for x in RECIPE} if a == "fair" else {a: z[v]}
            if first is None:
                same, first = now, p
            bad = [k for k in ALIGNED if not np.array_equal(now[k], same[k])]
            if bad:
                raise SystemExit(f"{p.name} and {first.name} differ in {bad}: one of them was computed from other records or before the label "
                                 "correction. Run it again.")
    return S, same


def budget_of(config: str) -> float:
    return int(config.rsplit("_", 1)[1]) / 100


def rows_at(configs: np.ndarray, budgets: list[float]) -> list[int]:
    out = [c for c, n in enumerate(configs) if any(abs(budget_of(str(n)) - round(float(b), 2)) < 1e-9 for b in budgets)]
    if not out:
        raise SystemExit(f"no configuration at {budgets}")
    return out


# ---------------------------------------------------------------------- statistics
def missed(s: np.ndarray, y: np.ndarray, task: np.ndarray, W: np.ndarray, fpr: float) -> tuple[np.ndarray, np.ndarray]:
    """(failures without an alarm, failures) [resample, task] at the smallest threshold with at most `fpr` false alarms per task: the
    operating point of Exp 2. The threshold is set again in every resample."""
    names, code = np.unique(task, return_inverse=True)
    c = misses(s, np.where(y == 1, code, -1), names.size, task, W, thresholds(s, y, task, W, fpr))
    return c["miss"], c["fail"]


def verdict(g: dict[str, dict], pre: dict) -> str:
    """g[pair] = summary of the gain. Exactly one of the four words (rules: prereg/FairComparison_preregistration.md)."""
    bar = float(pre["material_gain"])
    passed = {p: x["point"] >= bar and x["lower"] > 0 for p, x in g.items()}
    if all(passed.values()):
        return HELPS
    if g["answer"]["upper"] < bar:
        return NO_HELP
    return KNOWS if g["answer + question"]["upper"] < bar else UNCLEAR


def compare(S: dict[str, dict], A: dict[str, np.ndarray], pre: dict) -> dict:
    """Misses of the four alarms and the two gains, per alarm version, regime and population; the verdict on the smallest budget."""
    y, task, configs, alpha = A["y"], A["task"], A["configs"], float(pre["alpha"]) / len(pre["models"])
    W = np.vstack([np.ones((1, task.size), np.float32), cluster_weights(A["cluster"], task, int(pre["n_boot"]), int(pre["seed"]))])
    regimes = {k: rows_at(configs, b) for k, b in pre["regimes"].items()}
    tasks, out = np.unique(task), {}
    for pop in POPULATIONS:
        keep = np.ones(y.shape, bool) if pop == "all" else np.array([answered(g) for g in A["group"]])
        out[pop] = {}
        for v in VERSIONS:
            rate, by_task = {}, {}  # [alarm, configuration] -> resamples
            for c in range(len(configs)):
                w = W * keep[c]
                for a in ALARMS:
                    m, f = missed(S[v][a][c], y[c], task, w, float(pre["target_fpr"]))
                    rate[a, c], by_task[a, c] = m.sum(1) / f.sum(1), m[0] / np.maximum(f[0], 1)
            r = out[pop][v] = {"regimes": {}, "configs": {}}
            gain = lambda cs, p: np.mean([rate[PAIRS[p][0], c] - rate[PAIRS[p][1], c] for c in cs], axis=0)
            for k, cs in regimes.items():
                g = {p: gain(cs, p) for p in PAIRS}
                r["regimes"][k] = {
                    "missed": {a: summary(np.mean([rate[a, c] for c in cs], axis=0), alpha) for a in ALARMS},
                    "gain": {p: summary(x, alpha) for p, x in g.items()},
                    "gain_minus_full": {p: summary(x - gain(regimes["full"], p), alpha) for p, x in g.items()},
                    "gain_by_task": {p: dict(zip(tasks.tolist(), np.mean([by_task[w, c] - by_task[h, c] for c in cs], axis=0).tolist(), strict=True))
                                     for p, (w, h) in PAIRS.items()}}
            r["configs"] = {str(configs[c]): {a: float(rate[a, c][0]) for a in ALARMS} for c in range(len(configs))}
            r["verdict"] = verdict(r["regimes"][pre["decide_on"]]["gain"], pre)
            log("fair_verdict", population=pop, version=v, verdict=r["verdict"])
    return out


def certificates(S: dict[str, dict], A: dict[str, np.ndarray], pre: dict, cert: dict) -> dict:
    """P4b with the four alarms side by side: the certified limit on undetected failures, from the same label draws. Secondary."""
    y, task, cluster, seed, items = A["y"], A["task"], A["cluster"], int(pre["seed"]), np.arange(A["task"].size)
    cells = {c: Cell(y[c], cluster, task, {f"{a}/{v}": S[v][a][c] for v in ("frozen", "m4_budget") for a in ALARMS}, None, {})
             for c in rows_at(A["configs"], [float(cert["target_budget"])])}
    U, ns = METRICS.index("bound"), [str(n) for n in cert["n_labels"]]
    mean = lambda runs, v, k: np.mean([r[v][k][:, :, U].mean(1) for r in runs], axis=0)  # [n]
    full = [label_draws(x, items, int(cert["n_splits"]), 0, cert, [seed, 20, c]) for c, x in cells.items()]
    boots = []
    for b in range(int(cert["n_boot_populations"])):
        drawn = image_resample(cluster, task, np.random.default_rng([seed, 21, b]))
        boots.append([label_draws(x, drawn, int(cert["n_splits_per_boot"]), 0, cert, [seed, 22, b, c]) for c, x in cells.items()])
    z, out = float(norm.isf(float(pre["alpha"]) / len(pre["models"]))), {}
    for view in VIEWS:
        out[view] = {}
        for v in ("frozen", "m4_budget"):
            r = out[view][v] = {"bound": {a: dict(zip(ns, mean(full, view, f"{a}/{v}").tolist(), strict=True)) for a in ALARMS}, "gain": {}}
            for p, (w, h) in PAIRS.items():
                d = mean(full, view, f"{w}/{v}") - mean(full, view, f"{h}/{v}")
                se = np.std([mean(x, view, f"{w}/{v}") - mean(x, view, f"{h}/{v}") for x in boots], axis=0, ddof=1)
                r["gain"][p] = {n: {"point": float(d[i]), "ci95": [float(d[i] - 1.96 * se[i]), float(d[i] + 1.96 * se[i])], "lower": float(d[i] - z * se[i])}
                                for i, n in enumerate(ns)}
    return out


# ---------------------------------------------------------------------- all models
def decide(res: dict[str, dict], pre: dict) -> dict:
    """One word per alarm version: the verdict shared by at least min_models models."""
    missing, out = sorted(set(pre["models"]) - set(res)), {}
    for pop in POPULATIONS:
        for v in VERSIONS:
            per = {m: r["comparison"][pop][v]["verdict"] for m, r in res.items()}
            word, n = Counter(per.values()).most_common(1)[0]
            shared = word if n >= int(pre["min_models"]) else "mixed"
            out[f"{pop}/{v}"] = {"per_model": per, "verdict": f"INCOMPLETE (missing: {', '.join(missing)})" if missing else shared}
    return out


def to_markdown(dec: dict, res: dict, pre: dict) -> str:
    pp = lambda s: f"{100 * s['point']:+.1f} [{100 * s['ci95'][0]:+.1f}, {100 * s['ci95'][1]:+.1f}]"
    label = {"refit": "fitted again at each budget", "frozen": "fitted at full budget", "m4_budget": "fitted on 100, 50 and 25%"}
    L = ["# Does the hidden state help the alarm? (generated by cra.fair.compare; do not edit by hand)", "",
         f"**Headline, alarm {label[pre['headline']]}: {dec['all/' + pre['headline']]['verdict'].upper()}**", "",
         f"**For use at a new budget, alarm {label[pre['deployment']]}: {dec['all/' + pre['deployment']]['verdict'].upper()}**", "",
         f"Gain = failures missed without the hidden state minus with it, in points of all failures, at {100 * float(pre['target_fpr']):.0f}% false alarms per task "
         f"[95% CI]. A verdict needs both pairs; the bar is {100 * float(pre['material_gain']):.0f} points at 11% of the tokens."]
    for pop in POPULATIONS:
        L += ["", f"## Questions: {pop}" + ("" if pop == "all" else " (without the questions on which the model refused; no decision)"), "",
              "| alarm | model | tokens | missed: answer, without / with hidden state | missed: answer + question, without / with | gain, answer | gain, answer + question | verdict |",
              "|---|---|---|---|---|---|---|---|"]
        for v in VERSIONS:
            for m, r in res.items():
                x = r["comparison"][pop][v]
                for k, q in x["regimes"].items():
                    if k == "full" and v == "frozen":
                        continue  # the same alarm as the refit
                    a = {n: f"{100 * s['point']:.1f}" for n, s in q["missed"].items()}
                    L.append(f"| {label[v]} | {m} | {', '.join(f'{100 * float(b):.0f}%' for b in pre['regimes'][k])} | {a['output']} / {a['fusion']} | {a['question']} / "
                             f"{a['question_fusion']} | {pp(q['gain']['answer'])} | {pp(q['gain']['answer + question'])} | "
                             f"{x['verdict'] if k == pre['decide_on'] else ''} |")
    L += ["", "## Is the gain larger under compression? (gain at 11% minus gain at full budget; no decision)", "", "| alarm | model | answer | answer + question |", "|---|---|---|---|"]
    L += [f"| {label[v]} | {m} | " + " | ".join(pp(r["comparison"]["all"][v]["regimes"][pre["decide_on"]]["gain_minus_full"][p]) for p in PAIRS) + " |"
          for v in VERSIONS for m, r in res.items()]
    tasks = sorted(next(iter(res.values()))["comparison"]["all"][pre["headline"]]["regimes"][pre["decide_on"]]["gain_by_task"]["answer"])
    L += ["", "## Gain by task at 11%, all questions (points, no interval, no decision)", "", "| alarm | model | pair | " + " | ".join(tasks) + " |", "|---|---|---|" + "---|" * len(tasks)]
    L += [f"| {label[v]} | {m} | {p} | " + " | ".join(f"{100 * r['comparison']['all'][v]['regimes'][pre['decide_on']]['gain_by_task'][p][t]:+.1f}" for t in tasks) + " |"
          for v in VERSIONS for m, r in res.items() for p in PAIRS]
    ns = list(next(iter(res.values()))["certificates"][VIEWS[0]]["frozen"]["gain"]["answer"])
    L += ["", "## Certified limit on undetected failures at 11% (points lower with the hidden state; no decision)", "",
          "`within task`: every score replaced by its rank in its task, so that knowing which task is harder does not help.", "",
          "| alarm | model | scores | pair | " + " | ".join(f"n = {n}" for n in ns) + " |", "|---|---|---|---|" + "---|" * len(ns)]
    L += [f"| {label[v]} | {m} | {view} | {p} | " + " | ".join(pp(r["certificates"][view][v]["gain"][p][n]) for n in ns) + " |"
          for v in ("frozen", "m4_budget") for m, r in res.items() for view in VIEWS for p in PAIRS]
    return "\n".join(L) + "\n"


def write_csv(path: Path, res: dict) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "questions", "alarm", "regime", "quantity", "name", "point", "ci_low", "ci_high"])
        for m, r in res.items():
            for pop, by_v in r["comparison"].items():
                for v, x in by_v.items():
                    for k, q in x["regimes"].items():
                        for what in ("missed", "gain", "gain_minus_full"):
                            for name, s in q[what].items():
                                w.writerow([m, pop, v, k, what, name, s["point"], *s["ci95"]])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--exp", default="configs/exp1.yaml")
    ap.add_argument("--model", default=None)
    ap.add_argument("--fit", default=None, choices=["exp2", "exp4"])
    ap.add_argument("--decide", action="store_true")
    ap.add_argument("--results-dir", default=None, help="folder that holds <model>/<cell>/merged (default: results/exp1)")
    ap.add_argument("--prereg-md", default=PREREG_MD)
    ap.add_argument("--test-overrides", default=None, help="tests only: JSON that replaces pre-registered values")
    args = ap.parse_args()
    if bool(args.model) == args.decide or (args.fit and not args.model):
        raise SystemExit("give one of: --model M --fit exp2 | --model M --fit exp4 | --model M | --decide")
    over = json.loads(args.test_overrides or "{}")
    exp, pre, fits = load_yaml(args.exp), load_yaml(PREREG_YAML), {"exp2": load_yaml(EXP2_YAML), "exp4": load_yaml(EXP4_YAML)}
    fits = {e: p | {"question_share_grid": pre["question_share_grid"]} for e, p in fits.items()}
    pre, fits = pre | {k: v for k, v in over.items() if k in pre}, {e: p | {k: v for k, v in over.items() if k in p} for e, p in fits.items()}
    if args.model and args.model not in pre["models"]:
        raise SystemExit(f"{args.model} is not one of the pre-registered models {pre['models']}")
    require_committed(REPO_ROOT / args.prereg_md)
    rdir = Path(args.results_dir) if args.results_dir else load_paths()["results_dir"] / exp["name"]
    fair = rdir / "analysis" / "fair"
    fair.mkdir(parents=True, exist_ok=True)
    used = {"fair": pre, **fits}
    if args.fit:
        try:
            with threadpool_limits(limits=1):
                arrays, info = fit_question_alarms(rdir / args.model, exp, fits[args.fit], args.fit)
        except BadCell as e:
            raise SystemExit(f"{e}\nNothing was written.") from e
        np.savez_compressed(fair / f"fair_{args.fit}_{args.model}_scores.npz", **arrays)
        (fair / f"fair_{args.fit}_{args.model}_choice.json").write_text(json.dumps(info, indent=2, default=lambda o: np.asarray(o).tolist()), encoding="utf-8")
        log("fair_written", experiment=args.fit, model=args.model)
        return
    if args.model:
        S, A = read_scores(rdir / "analysis", args.model)
        with threadpool_limits(limits=1):
            out = {"model": args.model, "n_items": int(A["task"].size), "comparison": compare(S, A, pre), "certificates": certificates(S, A, pre, fits["exp4"]), "prereg": used}
        (fair / f"fair_{args.model}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        return
    res = {m: json.loads(p.read_text(encoding="utf-8")) for m in pre["models"] if (p := fair / f"fair_{m}.json").exists()}
    if not res:
        raise SystemExit(f"no fair_<model>.json in {fair}; run --model M first")
    old = [m for m, r in res.items() if r["prereg"] != used]
    if old:
        raise SystemExit(f"{old} were computed with other pre-registered values; run them again")
    dec = decide(res, pre)
    md = to_markdown(dec, res, pre)
    (fair / "Fair_decision.json").write_text(json.dumps(dec, indent=2), encoding="utf-8")
    (fair / "Fair_decision.md").write_text(md, encoding="utf-8")
    write_csv(fair / "fair_gains.csv", res)
    print(md)


if __name__ == "__main__":
    main()
