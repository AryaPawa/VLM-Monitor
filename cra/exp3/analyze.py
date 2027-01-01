"""Experiment 3 (P3): does the hidden state notice that the evidence is gone, when the output does not?  CPU only.

    python -m cra.exp3.analyze --check                 # files only, no score
    python -m cra.exp3.analyze --model llava15_7b      # -> <results>/exp1/analysis/exp3/exp3_<model>.json
    python -m cra.exp3.analyze --decide                # -> Exp3_decision.md, one verdict per model

Every comparison gives both sides the same inputs except for the hidden state, in the two tiers of G0c: "output" = answer + confidence,
"visible" = the same + the question. Fitting, tuning and cross-fitting are the code of G0c (cra.analysis.g0_corrected), unchanged.

Test 1, missed or absent.  The model said "no". y = 1: the object is there, and 1-75% of its tokens were kept; y = 0: there is no such object.
Limit.                     The same when nothing of the object is left.
Test 2, unlucky or lucky.  Random pruning, object present. y = 1: the draw kept at most half of the object's fair share; y = 0: at least the
                           fair share. The draw is a coin toss: nothing that existed before it can predict it.
All numbers come from prereg/Exp3_thresholds.yaml.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from cra.analysis import g0_corrected as gc
from cra.analysis.bootstrap import cluster_weights
from cra.analysis.metrics import stratified_auroc
from cra.exp2.data import config_name
from cra.exp3 import data as d3
from cra.occlusion.analyze import hidden_block, logistic, require_committed, scaled
from cra.utils.config import REPO_ROOT, load_paths, load_yaml
from cra.utils.logging import log

PREREG_MD, PREREG_YAML = "prereg/Exp3_preregistration.md", "prereg/Exp3_thresholds.yaml"


# ---------------------------------------------------------------------- question sets
def missed_or_absent(mdir: Path, pre: dict) -> tuple[gc.Part, np.ndarray]:
    """All "no" answers under compression. Fitted on every missed object, whatever share of it was kept; scored per share."""
    recs, H = [], []
    for cfg in d3.configs(pre):
        cell = d3.load(mdir, cfg, pre)
        no = np.array([gc.answer_class(r) == "no" for r in cell.recs])
        recs += [r for r, k in zip(cell.recs, no, strict=True) if k]
        H.append(cell.H[no])
    P = gc.Part(recs, np.concatenate(H), np.array([config_name((r["operator"], float(r["budget"]))) for r in recs]), pre)
    if not np.array_equal(P.y == 1, d3.present(recs)):
        raise SystemExit(f"{mdir.name}: a 'no' is a failure exactly when the object is there, but the labels say otherwise")
    # a shared direction + one deviation per operator (one per configuration would be 12 copies of the hidden state)
    P.f["group"] = gc._onehot(np.array([r["operator"] for r in recs]), 1)
    return P, d3.kept_share(recs)


class Draws(gc.Part):
    """Random pruning: unlucky (1) against lucky (0) draws. Compared only within the same budget, answer and chance of bad luck."""

    def __init__(self, recs, H, base, pre, unlucky, chance):
        super().__init__(recs, H, base, pre)
        self.y = unlucky
        answer = np.array([gc.answer_class(r) for r in recs])
        edges = np.quantile(chance, np.linspace(0, 1, int(pre["chance_bins"]) + 1)[1:-1])
        self.chance = np.array([f"{b}|{k}" for b, k in zip(base, np.searchsorted(edges, chance, side="right"), strict=True)])
        self.strata = np.array([f"{c}|{a}" for c, a in zip(self.chance, answer, strict=True)])
        c = gc.logit(chance)[:, None]
        self.design = np.hstack([self.f["base"], *(self.f["base"][:, [j]] * c for j in range(self.f["base"].shape[1]))])
        for t in gc.TIERS:  # both sides know how likely bad luck was
            self.f["lin"][t] = np.hstack([self.f["lin"][t], self.design[:, self.f["base"].shape[1]:]])
            self.f["tree"][t] = np.hstack([self.f["tree"][t], c])
        self.f["group"] = gc._onehot(answer, 1)

    def auc(self, s, m) -> float:
        return stratified_auroc(self.y[m], s[m], self.strata[m])


def lucky_or_unlucky(mdir: Path, pre: dict) -> tuple[Draws, np.ndarray, np.ndarray]:
    """The draws, the kept shares and the hidden states of the same questions BEFORE pruning (full budget)."""
    full = d3.load(mdir, d3.FULL, pre)
    at = {r["item_id"]: i for i, r in enumerate(full.recs)}
    recs, H, before, base, y, chance, share = [], [], [], [], [], [], []
    for b in map(float, pre["budgets"]):
        cfg = ("random", b)
        cell, cov = d3.load(mdir, cfg, pre), d3.coverage(mdir, cfg, pre)
        rec_share = d3.kept_share(cell.recs)
        for i, r in enumerate(cell.recs):
            if not np.isfinite(rec_share[i]) or r["item_id"] not in at:
                continue
            c = cov[r["item_id"]]
            s = d3.drawn_share(c, r["item_id"], b)  # agrees with the record (d3.check)
            o = int(d3.outcome(np.array(s), b, pre))
            if o < 0:
                continue
            p = d3.chance_unlucky(c, b, pre, np.random.default_rng([int(pre["seed"]), i, round(b * 1000)]))
            if not float(pre["chance_range"][0]) <= p <= float(pre["chance_range"][1]):
                continue
            recs.append(r), H.append(cell.H[i]), before.append(full.H[at[r["item_id"]]])
            base.append(config_name(cfg)), y.append(o), chance.append(p), share.append(s)
    return Draws(recs, np.stack(H), np.array(base), pre, np.array(y), np.array(chance)), np.array(share), np.stack(before)


def before_pruning(P: Draws, before: np.ndarray, ch: dict, pre: dict) -> tuple[np.ndarray, np.ndarray]:
    """Guard: scores from the chance of bad luck alone, and from the same + the state the model had BEFORE the draw, without the answer.
    That state cannot know the draw, so the second must not be better than the first."""
    (layer, _, C), main, chance, s = ch["probe"], ~P.dev, np.full(P.y.size, np.nan), np.full(P.y.size, np.nan)
    folds = gc.fold_ids(P, main, int(pre["folds"]), int(pre["seed"]))
    for f in range(int(pre["folds"])):
        tr, te = main & (folds != f), folds == f
        Z = hidden_block(before[tr, layer], before[te, layer], int(pre["probe_pca"]))
        X = scaled(P.design[tr], P.design[te])
        chance[te] = logistic(X[0], P.y[tr], X[1], 1.0)
        s[te] = gc.two_penalties(Z[0], X[0], P.y[tr], Z[1], X[1], C, 1.0)
    return chance, s


def with_state_before(P: Draws, before: np.ndarray, ch: dict, pre: dict) -> dict[str, np.ndarray]:
    """The alarm of test 2 with the state BEFORE the draw in place of the state after it. Once the answer is known, that state says something about
    the draw after all: a clearly visible object that is now answered "no" was probably unlucky. Only what the state after the draw knows beyond
    this one is a trace of the loss itself. Fitted twice, with its own dev choices and with those of the state after the draw (ch); the better
    of the two on the reported images counts, so that an unlucky dev choice cannot invent a trace."""
    Q = copy.copy(P)
    Q.H = before
    tries = [gc.score(Q, c, pre) for c in (gc.choose(Q, pre), ch)]
    return {t: max((s[f"{t}/hid*"] for s in tries), key=lambda s: P.auc(s, ~P.dev)) for t in gc.TIERS}


# -------------------------------------------------------------------------- statistics
class Gains:
    """AUROC with and without the hidden state on a subset of the main rows; one bootstrap weight per image, everywhere the same."""

    def __init__(self, P: gc.Part, sc: dict, strata: np.ndarray, pre: dict):
        self.P, self.sc, self.strata, self.main = P, sc, strata, ~P.dev
        self.W = np.zeros((int(pre["n_boot"]), P.y.size), np.float32)
        self.W[:, self.main] = cluster_weights(P.clusters[self.main], np.zeros(int(self.main.sum()), int), int(pre["n_boot"]), int(pre["seed"]))
        self.a = float(pre["alpha"]) / len(pre["models"])

    def bounds(self, point: float, boots: np.ndarray) -> dict:
        b = boots[np.isfinite(boots)]
        q = np.quantile(b, [self.a, 1 - self.a, 0.025, 0.975]) if b.size else [np.nan] * 4
        return {"point": point, "lower": float(q[0]), "upper": float(q[1]), "ci95": [float(q[2]), float(q[3])]}

    def pair(self, without: np.ndarray, with_: np.ndarray, strata: np.ndarray) -> dict:
        y, st, W = self.P.y[self.main], strata[self.main], self.W[:, self.main]
        a, b = (stratified_auroc(y, s[self.main], st) for s in (without, with_))
        boots = [gc.boot_auroc(y, s[self.main], st, W) for s in (without, with_)]
        return {"auroc_without": a, "auroc_with": b, **self.bounds(b - a, boots[1] - boots[0])}

    def __call__(self, use: np.ndarray, boot: bool = True) -> dict:
        m = self.main & use
        y, st = self.P.y[m], self.strata[m]
        out = {"n_positive": int(y.sum()), "n_negative": int((1 - y).sum()), "n_images": int(np.unique(self.P.clusters[m]).size)}
        if min(out["n_positive"], out["n_negative"]) < 10:
            return out | {"status": "too few"}
        out["auroc"] = {k: stratified_auroc(y, v[m], st) for k, v in self.sc.items()}
        if boot:
            W = self.W[:, m]
            b = {k: gc.boot_auroc(y, self.sc[k][m], st, W) for t in gc.TIERS for k in (f"{t}/hid*", f"{t}/out*")}
            out["gain"] = {t: self.bounds(out["auroc"][f"{t}/hid*"] - out["auroc"][f"{t}/out*"], b[f"{t}/hid*"] - b[f"{t}/out*"])
                           for t in gc.TIERS}
        return out


def bin_names(pre: dict) -> list[tuple[str, float, float]]:
    e = [float(x) for x in pre["bins"]]
    return [("0%", -1.0, 0.0)] + [(f"{'1' if a == 0 else round(100 * a)}-{round(100 * b)}%", a, b) for a, b in zip(e, e[1:], strict=False)]


# --------------------------------------------------------------------------- one model
def analyze_model(mdir: Path, pre: dict) -> tuple[dict, dict]:
    out, arrays = {"model": mdir.name}, {}

    # ---- test 1 and the limit
    P, kept = missed_or_absent(mdir, pre)
    ch = gc.choose(P, pre)
    log("exp3_missed_choices", model=mdir.name, probe=ch["probe"], fusion=ch["fusion"], family=ch["family"])
    sc = gc.score(P, ch, pre)
    G, absent = Gains(P, sc, P.base, pre), P.y == 0
    lo, hi = (float(x) for x in pre["part_kept"])
    within = lambda a, b: (kept > a) & (kept <= b)  # NaN (no mask) compares False
    seen = np.isin(P.base, [config_name((c.split("@")[0], float(c.split("@")[1]))) for c in pre["seen_before"]])
    op = np.array([r["operator"] for r in P.recs])
    gone_ops = np.isin(op, pre["gone_operators"])
    out["missed"] = {"choices": ch, "part_kept": G(absent | within(lo, hi)), "part_kept_unseen": G(~seen & (absent | within(lo, hi))),
                     "gone": G(gone_ops & (absent | (kept == 0))),
                     "bins": {n: G(absent | within(a, b)) for n, a, b in bin_names(pre)},
                     "bins_token_removal": {n: G(gone_ops & (absent | within(a, b))) for n, a, b in bin_names(pre)},
                     "by_config": {c: G((P.base == c) & (absent | within(lo, hi)), boot=False) for c in np.unique(P.base)}}
    arrays |= _arrays("missed", P, sc, kept)
    log("exp3_missed_done", model=mdir.name)
    del P, sc, G

    # ---- test 2
    P, share, before = lucky_or_unlucky(mdir, pre)
    ch = gc.choose(P, pre)
    log("exp3_draws_choices", model=mdir.name, probe=ch["probe"], fusion=ch["fusion"], family=ch["family"])
    sc = gc.score(P, ch, pre)
    G, answer = Gains(P, sc, P.strata, pre), np.array([gc.answer_class(r) for r in P.recs])
    everything, sb = np.ones(P.y.size, bool), with_state_before(P, before, ch, pre)
    out["draws"] = {"choices": ch, "main": G(everything), "before_pruning": G.pair(*before_pruning(P, before, ch, pre), P.chance),
                    "beyond_before": {t: G.pair(sb[t], sc[f"{t}/hid*"], P.strata) for t in gc.TIERS},
                    "nothing_left": G((P.y == 0) | (share == 0)),
                    "by_config": {c: G(P.base == c, boot=False) for c in np.unique(P.base)},
                    "by_answer": {a: G(answer == a, boot=False) for a in ("yes", "no")}}
    arrays |= _arrays("draws", P, sc | {f"before:{t}/hid*": sb[t] for t in gc.TIERS}, share) | {"draws_strata": P.strata}
    log("exp3_draws_done", model=mdir.name)
    return out, arrays


def _arrays(name: str, P: gc.Part, sc: dict, kept: np.ndarray) -> dict:
    """What is needed to recompute every number: the out-of-fold score of every question, no hidden state."""
    return {f"{name}_item_id": np.array([r["item_id"] for r in P.recs]), f"{name}_cluster": P.clusters, f"{name}_config": P.base, f"{name}_y": P.y,
            f"{name}_dev": P.dev, f"{name}_kept": kept, **{f"{name}_score_{k}": v for k, v in sc.items()}}


# ---------------------------------------------------------------------------- verdicts
def judge(r: dict, floor: int, bar: float) -> str:
    """yes: a gain of at least the bar with a lower bound above 0, in BOTH tiers. no: a gain of the bar is ruled out in at least one tier."""
    if "gain" not in r or r["n_positive"] < floor:
        return "too few questions"
    g = [r["gain"][t] for t in gc.TIERS]
    if all(x["point"] >= bar and x["lower"] > 0 for x in g):
        return "yes"
    return "no" if any(x["upper"] < bar for x in g) else "unclear"


def verdicts(r: dict, pre: dict) -> dict:
    bar = float(pre["min_gain"])
    m, d = r["missed"], r["draws"]
    one = judge(m["part_kept"], int(pre["missed_min"]), bar)
    new = m["part_kept_unseen"]
    if one == "yes" and ("gain" not in new or new["n_positive"] < int(pre["missed_min_unseen"])
                         or min(new["gain"][t]["lower"] for t in gc.TIERS) <= 0):
        one = "unclear"  # it must also hold where nothing had been seen before
    two = judge(d["main"], int(pre["lost_min"]), bar)
    b = d["before_pruning"]
    if b["lower"] > 0 and b["point"] >= float(pre["before_max_gain"]):
        two = "invalid"
    trace = two == "yes" and all(x["point"] >= bar and x["lower"] > 0 for x in d["beyond_before"].values())
    lim = judge(m["gone"], int(pre["gone_min"]), bar)
    yes = (one == "yes") + (two == "yes")
    p3 = "supported" if yes == 2 else "partly supported" if yes else "not supported" if one == two == "no" else "unclear"
    return {"missed_or_absent": one, "unlucky_or_lucky": two, "P3": "no decision" if two == "invalid" else p3, "G3": yes == 2,
            "trace_of_the_loss": "yes" if trace else "not shown", "limit": {"yes": "does not hold", "no": "holds"}.get(lim, lim)}


def to_markdown(V: dict, res: dict, missing: list[str]) -> str:
    L = ["# Experiment 3: does the hidden state notice that the evidence is gone? (generated by cra.exp3.analyze)", ""]
    if missing:
        L += [f"**INCOMPLETE: no result for {', '.join(missing)}.**", ""]
    L += ["One verdict per model; there is none over the models.", "",
          "| model | test 1: missed or absent | test 2: unlucky or lucky | P3 | gate G3 | trace of the loss itself | limit at 0% |", "|---|---|---|---|---|---|---|"]
    L += [f"| {m} | {v['missed_or_absent']} | {v['unlucky_or_lucky']} | **{v['P3']}** | {'pass' if v['G3'] else 'no pass'} | {v['trace_of_the_loss']} | {v['limit']} |"
          for m, v in V.items()]
    g = lambda x: f"{x['point']:+.3f} [{x['lower']:+.3f}, {x['upper']:+.3f}]"

    def row(m: str, name: str, r: dict) -> str:
        if "auroc" not in r:
            return f"| {m} | {name} | {r['n_positive']} | {r['n_negative']} | too few | | | |"
        a = r["auroc"]
        cells = [x for t in gc.TIERS for x in (f"{a[f'{t}/out*']:.3f} / {a[f'{t}/hid*']:.3f}", g(r["gain"][t]) if "gain" in r else
                                               f"{a[f'{t}/hid*'] - a[f'{t}/out*']:+.3f}")]
        return f"| {m} | {name} | {r['n_positive']} | {r['n_negative']} | " + " | ".join(cells) + " |"

    def table(title: str, rows: list[str]) -> list[str]:
        return ["", f"## {title}", "", "| model | set | y = 1 | y = 0 | answer + confidence: without / with | gain [bounds] | + question: without / with "
                "| gain [bounds] |", "|---|---|---|---|---|---|---|---|", *rows]

    L += table("Test 1: the model said \"no\"; is the object there (1-75% of it kept) or absent?",
               [row(m, n, r["missed"][k]) for m, r in res.items() for n, k in (("all", "part_kept"), ("not seen before", "part_kept_unseen"))])
    L += table("Limit: nothing of the object is left (random, DivPrune)", [row(m, "0%", r["missed"]["gone"]) for m, r in res.items()])
    L += table("Test 2: random pruning, was the draw unlucky or lucky for the object?",
               [row(m, n, r["draws"][k]) for m, r in res.items() for n, k in (("all", "main"), ("nothing left, or lucky", "nothing_left"))])
    L += ["", "Guard of test 2, what the state BEFORE pruning adds to the chance of bad luck (must be about 0): " + "; ".join(
        f"{m} {g(r['draws']['before_pruning'])}" for m, r in res.items())]
    L += ["", "State after the draw against the state before it, both with the same other inputs (for the verdict on a trace of the loss itself):", "",
          "| model | answer + confidence: before / after | gain [bounds] | + question: before / after | gain [bounds] |", "|---|---|---|---|---|"]
    for m, r in res.items():
        b = [r["draws"]["beyond_before"][t] for t in gc.TIERS]
        L.append(f"| {m} | " + " | ".join(f"{x['auroc_without']:.3f} / {x['auroc_with']:.3f} | {g(x)}" for x in b) + " |")
    L += table("By share kept, all operators (no verdict; small objects fill the 0% bin)",
               [row(m, n, x) for m, r in res.items() for n, x in r["missed"]["bins"].items()])
    L += table("By share kept, random and DivPrune only (no verdict)",
               [row(m, n, x) for m, r in res.items() for n, x in r["missed"]["bins_token_removal"].items()])
    L += table("By configuration and answer (no verdict, no interval)",
               [row(m, f"{k}: {n}", x) for m, r in res.items() for k, s in (("test 1", r["missed"]["by_config"]), ("test 2", r["draws"]["by_config"]),
                                                                          ("test 2, answer", r["draws"]["by_answer"])) for n, x in s.items()])
    L += ["", "AUROC within configuration (test 1) or within budget, answer and chance of bad luck (test 2). Bounds: one-sided, 0.05 / number of models, "
          "paired bootstrap over images."]
    return "\n".join(L) + "\n"


def csv_rows(res: dict) -> list[dict]:
    rows = []
    for m, r in res.items():
        sets = {"test1|part_kept": r["missed"]["part_kept"], "test1|part_kept_unseen": r["missed"]["part_kept_unseen"], "limit": r["missed"]["gone"],
                "test2|all": r["draws"]["main"], "test2|nothing_left": r["draws"]["nothing_left"]}
        sets |= {f"{k}|{n}": x for k in ("bins", "bins_token_removal") for n, x in r["missed"][k].items()}
        for n, x in sets.items():
            for t in gc.TIERS if "gain" in x else ():
                rows.append({"model": m, "set": n, "inputs": t, "n_positive": x["n_positive"], "n_negative": x["n_negative"],
                             "auroc_without": x["auroc"][f"{t}/out*"], "auroc_with": x["auroc"][f"{t}/hid*"],
                             **{k: x["gain"][t][k] for k in ("point", "lower", "upper")}})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--decide", action="store_true")
    ap.add_argument("--results-dir", default=None, help="folder that holds <model>/<cell>/merged (default: results/exp1)")
    ap.add_argument("--prereg-md", default=PREREG_MD)
    ap.add_argument("--test-overrides", default=None, help="tests only: JSON that replaces pre-registered values")
    args = ap.parse_args()
    if args.check + bool(args.model) + args.decide != 1:
        raise SystemExit("give one of --check, --model M, --decide")
    pre = load_yaml(PREREG_YAML) | json.loads(args.test_overrides or "{}")
    rdir = Path(args.results_dir) if args.results_dir else load_paths()["results_dir"] / "exp1"
    if args.check:
        bad = {m: d3.check(rdir / m, pre) for m in pre["models"]}
        for m, b in bad.items():
            print(f"{m}: " + ("OK" if not b else f"{len(b)} problem(s)\n  " + "\n  ".join(b)))
        raise SystemExit(int(any(bad.values())))
    require_committed(REPO_ROOT / args.prereg_md)
    adir = rdir / "analysis" / "exp3"
    adir.mkdir(parents=True, exist_ok=True)
    if args.model:
        if args.model not in pre["models"]:
            raise SystemExit(f"{args.model} is not one of the pre-registered models {pre['models']}")
        if bad := d3.check(rdir / args.model, pre):
            raise SystemExit(f"{args.model}: " + "; ".join(bad))
        with threadpool_limits(limits=1):  # hundreds of small fits: several threads make them slower
            res, arrays = analyze_model(rdir / args.model, pre)
        res["test_overrides"] = args.test_overrides
        np.savez_compressed(adir / f"exp3_{args.model}_scores.npz", **arrays)
        (adir / f"exp3_{args.model}.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")  # last: its presence means done
        log("exp3_written", path=str(adir / f"exp3_{args.model}.json"))
        return
    res = {m: json.loads(p.read_text(encoding="utf-8")) for m in pre["models"] if (p := adir / f"exp3_{m}.json").exists()}
    if not res:
        raise SystemExit(f"no exp3_<model>.json in {adir}; run --model first")
    if not args.test_overrides and any(r.get("test_overrides") for r in res.values()):
        raise SystemExit("a result was made with --test-overrides; run --model again without it")
    V, missing = {m: verdicts(r, pre) for m, r in res.items()}, sorted(set(pre["models"]) - set(res))
    md = to_markdown(V, res, missing)
    (adir / "Exp3_decision.json").write_text(json.dumps({"per_model": V, "missing": missing}, indent=2), encoding="utf-8")
    (adir / "Exp3_decision.md").write_text(md, encoding="utf-8")
    rows = csv_rows(res)
    with open(adir / "exp3_gains.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(md)


if __name__ == "__main__":
    main()
