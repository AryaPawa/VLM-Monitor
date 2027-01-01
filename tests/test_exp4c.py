"""Exp 4c: the walk down the budget ladder, checked by brute force and in worlds where the safe budgets are known."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cra.exp4 import certify as ce
from cra.exp4 import ladder as la
from cra.utils.config import load_yaml

REPO = Path(__file__).resolve().parents[1]
CERT, REAL = load_yaml(la.CERT_YAML), load_yaml(la.PREREG_YAML)
PRE = REAL | {"n_splits": 300, "n_boot_populations": 6, "n_splits_per_boot": 10, "n_labels": [100, 500], "promises": [0.1, 0.2, 0.3]}
CONFIGS = ["identity_100", "a_50", "b_25", "a_11", "a_25", "b_11"]


def rung(rng, n, fail, signal=1.5, ties=False):
    y = (rng.random(n) < fail).astype(int)
    s = rng.normal(size=n) + signal * y
    return (np.round(s) if ties else s), y


def test_ladders_go_down_from_the_full_budget():
    L = la.ladders(CONFIGS)
    assert L == {"a": [0, 1, 4, 3], "b": [0, 2, 5]}
    assert la.budgets(CONFIGS, L["a"]) == [100, 50, 25, 11] and la.budgets(CONFIGS, L["b"]) == [100, 25, 11]
    with pytest.raises(SystemExit, match="full budget"):
        la.ladders(CONFIGS[1:])


def test_steps():
    ok = np.array([[1, 1, 0, 1], [1, 0, 1, 1], [1, 1, 1, 0]], bool)
    assert la.steps_down(ok).tolist() == [3, 1, 0, 2] and la.steps_any(ok).tolist() == [3, 3, 3, 2]
    assert la.steps_any(np.zeros((3, 2), bool)).tolist() == [0, 0]


@pytest.mark.parametrize("ties", [False, True])
def test_best_possible_is_the_best_over_all_thresholds(ties):
    s, y = rung(np.random.default_rng(0), 400, 0.4, ties=ties)
    y[:20] = la.VISIBLE
    brute = min(((y == 1) & (s <= t)).mean() for t in [-np.inf, *s] if (s[y == 0] > t).mean() <= 0.1)
    assert np.isclose(la.best_possible(s, y, 0.1), brute)
    assert la.best_possible(None, y, 0.1) == (y == 1).mean()


def test_walk_against_a_direct_count():
    """Every draw again, one at a time, from the definition in the pre-registration."""
    rng = np.random.default_rng(1)
    S, Y = (list(x) for x in zip(*[rung(rng, 1500, f) for f in (0.2, 0.3, 0.45)], strict=True))
    Y[1][:100] = la.VISIBLE
    orders = la.draw_orders(1500, 25, 500, 0)
    for alarm in (S, [None] * 3):
        got = la.walk(alarm, Y, orders, PRE, CERT)
        best = [la.best_possible(s, y, 0.1) for s, y in zip(alarm, Y, strict=True)]
        for i, n in enumerate(PRE["n_labels"]):
            for j, a in enumerate(PRE["promises"]):
                for r, o in enumerate(orders[:, :n]):
                    for w, share in (("sequence", 1), ("all at once", 3)):
                        c = CERT | {k: CERT[k] / share for k in ("delta_fpr", "delta_pU")}
                        ok, broken = [], []
                        for s, y in zip(alarm, Y, strict=True):
                            if s is None:
                                T, U = np.inf, ce.upper_bound(int((y[o] == 1).sum()), n, 0.05 / share)
                                fp = 0.0
                            else:
                                (T,), (U,) = ce.certificates(s[o][None], y[o][None], c)
                                fp = (s[y == 0] > T).mean()
                            miss = (y == 1).mean() if s is None else ((y == 1) & (s <= T)).mean()
                            ok.append(U <= a)
                            broken.append(miss > a or fp > 0.1)
                        if w == "sequence":
                            d = next((k for k, q in enumerate(ok) if not q), 3)
                            certified = range(d)
                        else:
                            certified = [k for k, q in enumerate(ok) if q]
                            d = max(certified, default=-1) + 1
                        assert got[w][i, j, r] == d
                        assert got[f"{w}: unsafe"][i, j, r] == any(best[k] > a for k in certified)
                        assert got[f"{w}: broken"][i, j, r] == (d > 0 and broken[d - 1])


@pytest.mark.parametrize("fails", [(0.1, 0.33, 0.5, 0.6), (0.35, 0.2, 0.1, 0.1), (0.2, 0.36, 0.1, 0.36), (0.36,) * 4])
@pytest.mark.parametrize("signal", [1.5, 0.0])
def test_an_unsafe_budget_is_certified_in_at_most_5_percent(fails, signal):
    """Also where risk does not grow as the budget shrinks, and where the same questions fail at all budgets. Promises sit just below the truth: the worst case."""
    rng, n = np.random.default_rng(2), 4000
    u, e = rng.random(n), rng.normal(size=n)
    Y = [(u < f).astype(int) for f in fails]
    S = [e + signal * y for y in Y]
    edge = sorted({round(la.best_possible(s, y, 0.1) - 1e-6, 8) for s, y in zip(S, Y, strict=True)})
    pre = PRE | {"promises": edge, "n_labels": [200, 1000]}
    orders = la.draw_orders(n, 2000, 1000, 3)
    for alarm in (S, [None] * 4):
        r = la.walk(alarm, Y, orders, pre, CERT)
        room = 0.05 + 3 * np.sqrt(0.05 * 0.95 / 2000)
        for k in ("sequence: unsafe", "all at once: unsafe", "all at once: broken"):
            assert r[k].mean(2).max() <= room, (k, r[k].mean(2).max())


def test_many_labels_reach_the_truth_and_few_do_not_overshoot():
    rng = np.random.default_rng(4)
    S, Y = (list(x) for x in zip(*[rung(rng, 30000, f, 2.5) for f in (0.1, 0.25, 0.4, 0.6)], strict=True))
    pre = PRE | {"n_labels": [100, 20000], "promises": [0.15, 0.22]}
    r = la.walk(S, Y, la.draw_orders(30000, 20, 20000, 0), pre, CERT)
    assert (r["sequence"][1] == r["truth"][:, None]).all() and r["truth"].max() >= 3
    assert r["sequence"][0].mean() < r["sequence"][1].mean()
    assert (r["all at once"][1] <= r["truth"][:, None]).all()


def test_the_full_risk_goes_into_the_limit_without_an_alarm():
    y = np.array([1] * 30 + [0] * 70)
    T, U = la.limits(None, y, np.arange(100)[None], CERT)
    assert np.isinf(T).all() and U[0] == ce.upper_bound(30, 100, 0.05)


def test_only_wrong_refusals_become_visible():
    y = np.array([1, 0, 1, 1, 0])
    g = np.array(["answerability:abst", "answerability:abstained", "answerability:unsup", "pope_adv:missed_object", "gqa:answered"])
    assert la.outcomes(y, g, la.COUNTS[0]).tolist() == [1, 0, 1, 1, 0]
    assert la.outcomes(y, g, la.COUNTS[1]).tolist() == [2, 0, 1, 1, 0]


def scores(seed, n=1400):
    rng = np.random.default_rng(seed)
    fail = [0.15, 0.25, 0.3, 0.5, 0.35, 0.5]
    u, e, x = rng.random(n), rng.normal(size=n), rng.normal(size=n)
    y = np.stack([(u < f).astype(int) for f in fail])
    task = np.repeat(["answerability", "gqa"], n // 2)
    refused = (task == "answerability") & (np.arange(n) % 3 == 0)
    group = np.array([[f"{t}:{('abst' if r else 'wrong') if k else 'answered'}" for t, k, r in zip(task, row, refused, strict=True)] for row in y])
    return {"y": y, "group": group, "task": task, "cluster": np.array([f"{t}{i // 2}" for i, t in enumerate(task)]), "configs": np.array(CONFIGS),
            "frozen": e + 1.0 * y, "m4_budget": e + 1.0 * y, "refit": x + 3.0 * y}


def test_analysis_orders_the_alarms_and_makes_refusals_cheaper():
    r = la.analyze(scores(0), PRE, CERT)
    a, b = r["counts"]["all failures"], r["counts"]["refusals visible"]
    for n in ("100", "500"):
        for w in la.WALKS:
            assert a["against"]["m4_budget - frozen"][w][n]["point"] == 0 == a["against"]["m4_budget - frozen"][w][n]["se"]
            assert a["alarms"]["refit"][w]["500"]["steps"] > a["alarms"]["frozen"][w]["500"]["steps"] > a["alarms"]["none"][w]["500"]["steps"]
            for k in a["alarms"]:
                assert b["alarms"][k][w][n]["steps"] >= a["alarms"][k][w][n]["steps"]
                assert all(np.isclose(sum(e.values()), 1) for e in a["alarms"][k][w][n]["ends_at"].values())
    assert a["against"]["frozen - none"]["sequence"]["500"]["lower"] > 0
    assert json.dumps(r) == json.dumps(la.analyze(scores(0), PRE, CERT))


def run(root, status):
    (root / "p.md").write_text(f"Status: {status}\n", encoding="utf-8")
    return subprocess.run([sys.executable, "-m", "cra.exp4.ladder", "--results-dir", str(root), "--prereg-md", str(root / "p.md"), "--test-overrides", json.dumps(
        {k: PRE[k] for k in ("n_splits", "n_boot_populations", "n_splits_per_boot", "n_labels", "promises")} | {"models": ["mA", "mB"]})],
        cwd=REPO, env=os.environ | {"OMP_NUM_THREADS": "1"}, capture_output=True, text=True, encoding="utf-8")


def test_from_files_to_tables(tmp_path):
    d = tmp_path / "analysis" / "exp4"
    d.mkdir(parents=True)
    np.savez_compressed(d / "exp4_mA_output_scores.npz", **scores(0))
    r = run(tmp_path, "COMMITTED test")
    assert r.returncode and "missing" in r.stderr and "mB" in r.stderr
    np.savez_compressed(d / "exp4_mB_output_scores.npz", **scores(1))
    r = run(tmp_path, "DRAFT")
    assert r.returncode and "not committed" in r.stderr and not (d / "Exp4c_ladder.md").exists()
    r = run(tmp_path, "COMMITTED test")
    assert r.returncode == 0, r.stderr[-2000:]
    md = (d / "Exp4c_ladder.md").read_text(encoding="utf-8")
    assert "Validity check: passed" in md and "**mB**" in md and "refusals visible" in md
    assert len((d / "exp4c_ladder.csv").read_text(encoding="utf-8").splitlines()) == 1 + 2 * 2 * 4 * 3 * 5 * (1 + 2 * 2)


def test_a_broken_promise_stops_the_run():
    r = la.analyze(scores(0), PRE, CERT)
    assert la.not_valid({"m": r}, PRE, CERT) == []
    r["counts"]["all failures"]["alarms"]["frozen"]["all at once"]["500"]["broken_worst"] = 0.2
    assert len(la.not_valid({"m": r}, PRE, CERT)) == 1
