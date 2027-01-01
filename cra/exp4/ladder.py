"""Exp 4c (P4c, optional in the plan): the smallest token budget for which n labels can keep a promise.  CPU only, reads the scores of Exp 4.

    python -m cra.exp4.ladder [--results-dir results/exp1]        # all three models, about 3 minutes; -> analysis/exp4/Exp4c_ladder.md, .csv, .json

Promise a: at most a share a of all questions is a failure without an alarm, and at most 10% of the correct answers raise an alarm.
Per operator the budgets form a ladder, 100 -> 50 -> 25 -> 11%. certify.certificates gives (T, U) at each of them from the same n questions.
    sequence      walk down while U <= a, stop at the first failure. P(a budget that is truly unsafe gets certified) <= delta.
    all at once   risks divided by the number of budgets, so all certificates hold together: the smallest budget with U <= a.
Proof, and what the first one does not promise: prereg/Exp4c_preregistration.md.
"""
from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import norm

from cra.exp4.certify import Population, certificates, image_resample, upper_bound
from cra.occlusion.analyze import require_committed
from cra.utils.config import REPO_ROOT, load_paths, load_yaml
from cra.utils.logging import log

PREREG_MD, PREREG_YAML, CERT_YAML = "prereg/Exp4c_preregistration.md", "prereg/Exp4c_thresholds.yaml", "prereg/Exp4_thresholds.yaml"
NONE = "none"  # no alarm at all
WALKS = ("sequence", "all at once")
COUNTS = ("all failures", "refusals visible")
VISIBLE = 2  # outcome of a question: 0 = correct, 1 = failure that counts when there is no alarm, 2 = failure the user can see


def ladders(configs: list[str]) -> dict[str, list[int]]:
    """operator -> rows of its budgets, from the full budget down. Names are like 'pool_25'; row 0 is the full budget of every operator."""
    if configs[0] != "identity_100":
        raise SystemExit("the first configuration must be the full budget")
    rows: dict[str, list[tuple[int, int]]] = {}
    for i, c in enumerate(configs[1:], 1):
        op, b = c.rsplit("_", 1)
        rows.setdefault(op, []).append((-int(b), i))
    return {op: [0] + [i for _, i in sorted(r)] for op, r in sorted(rows.items())}


def budgets(configs: list[str], ladder: list[int]) -> list[int]:
    return [int(configs[i].rsplit("_", 1)[1]) for i in ladder]


def outcomes(y: np.ndarray, group: np.ndarray, count: str) -> np.ndarray:
    """0 / 1 / 2 per question. A wrong refusal is the failure group '<task>:abst'."""
    if count == COUNTS[0]:
        return y.copy()
    return np.where((y == 1) & np.char.endswith(group.astype(str), ":abst"), VISIBLE, y)


def delta(cert: dict) -> float:
    return float(cert["delta_fpr"]) + float(cert["delta_pU"])


def limits(s: np.ndarray | None, y: np.ndarray, drawn: np.ndarray, cert: dict) -> tuple[np.ndarray, np.ndarray]:
    """(T, U) of every label draw at one budget. s = None: no alarm, and the whole risk goes into the one limit that is left."""
    if s is not None:
        return certificates(s[drawn], y[drawn], cert)
    n = drawn.shape[1]
    U = np.array([upper_bound(k, n, delta(cert)) for k in range(n + 1)])
    return np.full(len(drawn), np.inf), U[(y[drawn] == 1).sum(1)]


def best_possible(s: np.ndarray | None, y: np.ndarray, fpr: float) -> float:
    """The true undetected-failure rate at the lowest threshold whose true false-alarm rate is <= fpr: what an unlimited number of labels gives."""
    if s is None:
        return float((y == 1).mean())
    ok = np.sort(s[y == 0])[::-1]
    allowed = int(np.floor(fpr * ok.size + 1e-9))
    t = ok[allowed] if allowed < ok.size else -np.inf
    return float(((y == 1) & (s <= t)).mean())


def steps_down(ok: np.ndarray) -> np.ndarray:
    """ok[budget, ...] -> how many budgets are certified before the first failure; 0 = not even the full budget."""
    return np.cumprod(ok, axis=0).sum(0)


def steps_any(ok: np.ndarray) -> np.ndarray:
    """ok[budget, ...] -> position (1 = full budget) of the smallest budget that is ok; 0 = none."""
    pos = np.arange(1, len(ok) + 1).reshape(-1, *[1] * (ok.ndim - 1))
    return (ok * pos).max(0)


def walk(S: list, Y: list, orders: np.ndarray, pre: dict, cert: dict) -> dict[str, np.ndarray]:
    """One operator, one alarm. S, Y = scores (None = no alarm) and outcomes at each budget of the ladder, over the same questions.
    -> walk name -> steps [n, promise, draw]; with '<walk>: unsafe' (a truly unsafe budget was certified) and '<walk>: broken' (the
    threshold that would be deployed breaks the promise), and 'truth' = steps [promise] with the true rates."""
    A, fpr = np.array(pre["promises"], float), float(cert["target_fpr"])
    strict = cert | {k: float(cert[k]) / len(S) for k in ("delta_fpr", "delta_pU")}
    best = np.array([best_possible(s, y, fpr) for s, y in zip(S, Y, strict=True)])
    safe = best[:, None] <= A[None] + 1e-12  # [budget, promise]
    P = [None if s is None else Population(s, y) for s, y in zip(S, Y, strict=True)]
    shape = (len(pre["n_labels"]), A.size, len(orders))
    out = {f"{w}{x}": np.zeros(shape, int if not x else bool) for w in WALKS for x in ("", ": unsafe", ": broken")} | {"truth": steps_down(safe)}
    for i, n in enumerate(pre["n_labels"]):
        for w, c in zip(WALKS, (cert, strict), strict=True):
            T, U = (np.stack(x) for x in zip(*[limits(s, y, orders[:, :int(n)], c) for s, y in zip(S, Y, strict=True)], strict=True))
            ok = U[:, None] <= A[None, :, None]  # [budget, promise, draw]
            d = steps_down(ok) if w == WALKS[0] else steps_any(ok)
            certified = np.cumprod(ok, axis=0).astype(bool) if w == WALKS[0] else ok
            out[w][i] = d
            out[f"{w}: unsafe"][i] = (certified & ~safe[:, :, None]).any(0)
            # the threshold in use at the chosen budget: is the promise true for all questions?
            bad = np.empty(ok.shape, bool)
            for k, p in enumerate(P):
                if p is None:
                    bad[k] = (Y[k] == 1).mean() > A[:, None] + 1e-12
                    continue
                miss, false = p.counts(T[k])
                bad[k] = (miss[None] / p.n > A[:, None] + 1e-12) | (false[None] / max(p.n_ok, 1) > fpr + 1e-12)
            out[f"{w}: broken"][i] = (d > 0) & np.take_along_axis(bad, np.maximum(d - 1, 0)[None], 0)[0]
    return out


def draw_orders(n_items: int, n_draws: int, longest: int, seed) -> np.ndarray:
    if n_items < longest:
        raise SystemExit(f"only {n_items} questions: too few to draw {longest} labels from")
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(n_items)[:longest] for _ in range(n_draws)])


def analyze(Z: dict, pre: dict, cert: dict) -> dict:
    """Z = the arrays of exp4_<model>_output_scores.npz."""
    configs, longest, seed = [str(c) for c in Z["configs"]], max(int(n) for n in pre["n_labels"]), int(pre["seed"])
    L, alarms, N = ladders(configs), [NONE, *pre["monitors"]], Z["y"].shape[1]
    orders = draw_orders(N, int(pre["n_splits"]), longest, [seed, 10])
    boot = []
    for b in range(int(pre["n_boot_populations"])):
        items = image_resample(Z["cluster"], Z["task"], np.random.default_rng([seed, 11, b]))
        boot.append((items, draw_orders(items.size, int(pre["n_splits_per_boot"]), longest, [seed, 12, b])))
    out = {}
    for count in COUNTS:
        Y = np.stack([outcomes(Z["y"][c], Z["group"][c], count) for c in range(len(configs))])
        full = {k: {op: walk([None if k == NONE else Z[k][c] for c in r], [Y[c] for c in r], orders, pre, cert) for op, r in L.items()} for k in alarms}
        mean = {k: {w: np.zeros((len(boot), len(pre["n_labels"]))) for w in WALKS} for k in alarms}
        for b, (items, o) in enumerate(boot):
            for k in alarms:
                r = [walk([None if k == NONE else Z[k][c][items] for c in rows], [Y[c][items] for c in rows], o, pre, cert) for rows in L.values()]
                for w in WALKS:
                    mean[k][w][b] = np.mean([x[w].mean((1, 2)) for x in r], axis=0)
        out[count] = summary(full, mean, L, configs, pre)
    return {"ladders": {op: budgets(configs, r) for op, r in L.items()}, "n_items": N, "counts": out}


def summary(full: dict, mean: dict, L: dict, configs: list[str], pre: dict) -> dict:
    ns, A = [str(n) for n in pre["n_labels"]], [f"{a:.2f}" for a in pre["promises"]]
    shown = [0] + sorted({b for r in L.values() for b in budgets(configs, r)}, reverse=True)  # 0 = nothing certified
    names = {op: np.array([0] + budgets(configs, r)) for op, r in L.items()}  # steps -> budget
    share = lambda get: {str(b): float(np.mean([(names[op][get(op)] == b).mean() for op in L])) for b in shown}
    out = {"alarms": {}, "against": {}}
    for k, by_op in full.items():
        out["alarms"][k] = {"truth": {a: share(lambda op: by_op[op]["truth"][j]) for j, a in enumerate(A)},
                            "truth_steps": float(np.mean([r["truth"].mean() for r in by_op.values()]))}
        for w in WALKS:
            out["alarms"][k][w] = {n: {
                "steps": float(np.mean([r[w][i].mean() for r in by_op.values()])),
                "ends_at": {a: share(lambda op: by_op[op][w][i, j]) for j, a in enumerate(A)},
                "unsafe_worst": float(max(r[f"{w}: unsafe"][i].mean(1).max() for r in by_op.values())),
                "broken_worst": float(max(r[f"{w}: broken"][i].mean(1).max() for r in by_op.values())),
                "broken_mean": float(np.mean([r[f"{w}: broken"][i].mean() for r in by_op.values()]))} for i, n in enumerate(ns)}
    z = float(norm.isf(float(pre["alpha"]) / len(pre["models"])))
    for a, b in (("frozen", NONE), ("m4_budget", "frozen")):
        out["against"][f"{a} - {b}"] = {w: {} for w in WALKS}
        for w in WALKS:
            for i, n in enumerate(ns):
                d = out["alarms"][a][w][n]["steps"] - out["alarms"][b][w][n]["steps"]
                se = float((mean[a][w][:, i] - mean[b][w][:, i]).std(ddof=1))
                out["against"][f"{a} - {b}"][w][n] = {"point": d, "se": se, "ci95": [d - 1.96 * se, d + 1.96 * se], "lower": d - z * se}
    return out


def not_valid(res: dict, pre: dict, cert: dict) -> list[str]:
    """Places where a promise was broken more often than proven (three Monte Carlo standard errors allowed). Must be empty."""
    lim = delta(cert)
    lim += 3 * np.sqrt(lim * (1 - lim) / int(pre["n_splits"]))
    checks = ((WALKS[0], "unsafe_worst"), (WALKS[1], "unsafe_worst"), (WALKS[1], "broken_worst"))
    return [f"{m}, {c}, {k}, {w}, n = {n}: {q} = {x[q]:.3f}" for m, r in res.items() for c, v in r["counts"].items() for k, a in v["alarms"].items()
            for w, q in checks for n, x in a[w].items() if x[q] > lim]


def to_markdown(res: dict, pre: dict, bad: list[str]) -> str:
    n0, ns = str(pre["n_headline"]), [str(n) for n in pre["n_labels"]]
    L = ["# Exp 4c: the smallest token budget that can be certified (generated by cra.exp4.ladder; do not edit by hand)", "",
         "Optional in the plan, decides no gate. Promise a: at most a share a of all questions is wrong without an alarm, with at most 10% false alarms.", "",
         f"Validity check: {'FAILED: ' + '; '.join(bad) if bad else 'passed'}"]
    for count in COUNTS:
        L += ["", f"## {count}", "", f"### Where the walk ends with n = {n0} labels (sequence; % of label draws, mean over operators)", "",
              "'true' = the same walk with the true rates. 'none' = not even the full budget can be promised.", ""]
        for m, r in res.items():
            shown = [b for b in next(iter(r["counts"][count]["alarms"].values()))["truth"][f"{pre['promises'][0]:.2f}"] if b != "0"]
            L += [f"**{m}**", "", "| promise | alarm | none | " + " | ".join(f"{b}%" for b in shown) + " | true: none | " + " | ".join(f"true: {b}%" for b in shown) + " |",
                  "|---|---|" + "---|" * (2 * len(shown) + 2)]
            for a in (f"{x:.2f}" for x in pre["promises"]):
                for k, v in r["counts"][count]["alarms"].items():
                    e, t = v[WALKS[0]][n0]["ends_at"][a], v["truth"][a]
                    L.append(f"| {100 * float(a):.0f}% | {k} | " + " | ".join(f"{100 * x[b]:.0f}" for x in (e, t) for b in ("0", *shown)) + " |")
            L.append("")
        L += ["### Steps down the ladder (0 = none, 1 = full budget, then one per smaller budget; mean over promises, operators and draws)", "",
              "| model | alarm | walk | " + " | ".join(f"n = {n}" for n in ns) + " | true | unsafe budget certified, worst | deployed threshold breaks the promise, worst (mean) |",
              "|---|---|---|" + "---|" * (len(ns) + 3)]
        for m, r in res.items():
            for k, v in r["counts"][count]["alarms"].items():
                for w in WALKS:
                    L.append(f"| {m} | {k} | {w} | " + " | ".join(f"{v[w][n]['steps']:.2f}" for n in ns) + f" | {v['truth_steps']:.2f} | "
                             f"{100 * max(v[w][n]['unsafe_worst'] for n in ns):.1f}% | {100 * max(v[w][n]['broken_worst'] for n in ns):.1f}% "
                             f"({100 * np.mean([v[w][n]['broken_mean'] for n in ns]):.1f}%) |")
        L += ["", "| model | difference in steps | walk | " + " | ".join(f"n = {n}" for n in ns) + " |", "|---|---|---|" + "---|" * len(ns)]
        for m, r in res.items():
            for k, v in r["counts"][count]["against"].items():
                for w in WALKS:
                    L.append(f"| {m} | {k} | {w} | " + " | ".join(f"{v[w][n]['point']:+.2f} [{v[w][n]['ci95'][0]:+.2f}, {v[w][n]['ci95'][1]:+.2f}]" for n in ns) + " |")
    return "\n".join(L) + "\n"


def write_csv(path: Path, res: dict) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "failures", "alarm", "walk", "n_labels", "promise", "ends_at_budget", "share_of_draws"])
        for m, r in res.items():
            for c, v in r["counts"].items():
                for k, x in v["alarms"].items():
                    for a, e in x["truth"].items():
                        w.writerows([m, c, k, "truth", "", a, b, q] for b, q in e.items())
                    for s in WALKS:
                        for n, y in x[s].items():
                            for a, e in y["ends_at"].items():
                                w.writerows([m, c, k, s, n, a, b, q] for b, q in e.items())


def analyze_file(path: Path, pre: dict, cert: dict) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return analyze({k: z[k] for k in z.files}, pre, cert)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-dir", default=None, help="folder that holds analysis/exp4 (default: results/exp1)")
    ap.add_argument("--prereg-md", default=PREREG_MD)
    ap.add_argument("--test-overrides", default=None, help="tests only: JSON that replaces pre-registered values")
    args = ap.parse_args()
    pre, cert = load_yaml(PREREG_YAML) | json.loads(args.test_overrides or "{}"), load_yaml(CERT_YAML)
    require_committed(REPO_ROOT / args.prereg_md)
    adir = (Path(args.results_dir) if args.results_dir else load_paths()["results_dir"] / "exp1") / "analysis" / "exp4"
    files = {m: adir / f"exp4_{m}_output_scores.npz" for m in pre["models"]}
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise SystemExit(f"missing {missing}: run `python -m cra.exp4.analyze --model M --monitor output` first")
    with ProcessPoolExecutor(len(files)) as pool:  # one process per model
        jobs = {m: pool.submit(analyze_file, p, pre, cert) for m, p in files.items()}
        res = {m: j.result() for m, j in jobs.items()}
    log("exp4c_done", items={m: r["n_items"] for m, r in res.items()})
    bad = not_valid(res, pre, cert)
    md = to_markdown(res, pre, bad)
    (adir / "Exp4c_ladder.json").write_text(json.dumps({"prereg": pre, "models": res, "not_valid": bad}, indent=2), encoding="utf-8")
    (adir / "Exp4c_ladder.md").write_text(md, encoding="utf-8")
    write_csv(adir / "exp4c_ladder.csv", res)
    print(md)
    if bad:
        raise SystemExit("a promise is broken more often than proven: do not use these numbers\n" + "\n".join(bad))


if __name__ == "__main__":
    main()
