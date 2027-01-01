"""Exp 4: planted worlds with known answers, a certificate that is checked by brute force, and no label of a target cell in M4."""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.stats import binom, hypergeom

from cra.analysis.bootstrap import cluster_weights
from cra.analysis.crossfit import dev_mask
from cra.analysis.metrics import stratified_auroc
from cra.exp2 import monitors as mo2
from cra.exp4 import analyze as an
from cra.exp4 import certify as ce
from cra.exp4 import monitors as mo
from cra.exp4 import transfer as tr
from cra.runner.run_cells import cell_name
from cra.utils.config import load_yaml
from tests.fake_results import write_cell

REPO = Path(__file__).resolve().parents[1]
ENV = os.environ | {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
TASKS = ["answerability", "gqa"]
CFGS = [("identity", 1.0), ("a", 0.5), ("b", 0.5), ("a", 0.25), ("b", 0.25), ("a", 0.111), ("b", 0.111)]
REAL = load_yaml(an.PREREG_YAML)
PRE = REAL | {"n_boot": 200, "probe_pca": 8, "hidden_C_grid": [1e-3, 1e-1], "output_C_grid": [0.1, 1.0], "m4_C_grid": [1e-2, 1e-1],
              "min_failures_per_fit": 20, "models": ["mA", "mB"], "n_items": {}, "n_splits": 40, "n_splits_refit": 30, "n_boot_populations": 20,
              "n_splits_per_boot": 5, "n_splits_per_boot_refit": 2, "refit_dev_draws": 3}


class World:
    """A ready-made cache. x0 and x1 are both visible; which of them says "failure" is `kind`, as a function of b = log2(1/budget)."""

    weight = None

    def __init__(self, kind: str, seed: int = 0, n: int = 2000, only_hidden: bool = False):
        rng, N, nc = np.random.default_rng(seed), 2 * n, len(CFGS)
        self.mdir, self.pre, self.cfgs, self.tasks, self.n_dropped = Path("mA"), PRE, CFGS, TASKS, 0
        self.task = np.repeat(TASKS, n)
        self.item_ids = [f"{t}:{i}" for i, t in enumerate(self.task)]
        self.cluster = np.array([f"{t}:{i // 2}" for i, t in enumerate(self.task)])
        self.dev = dev_mask(self.cluster, 0.2, 1)
        self.X, self.y = rng.normal(size=(nc, N, 4)), np.zeros((nc, N), int)
        u, x = rng.random(N), rng.normal(size=(N, 2))
        for c, (op, budget) in enumerate(CFGS):
            b = np.log2(1 / budget)
            turn = {"linear": 0.35 * b, "jump": 1.2 * (budget < 0.2), "same": 0.0}[kind]  # the angle of the direction that matters
            z = np.cos(turn) * x[:, 0] + np.sin(turn) * x[:, 1]
            self.X[c, :, :2] = x
            self.y[c] = u < 1 / (1 + np.exp(1.0 - 2.5 * z))
        self.group = np.array([[f"{t}:{'wrong' if q else 'answered'}" for t, q in zip(self.task, row, strict=True)] for row in self.y])
        self.T = np.column_stack([self.task == t for t in TASKS]).astype(float)
        self.H = np.stack([rng.normal(size=(nc, N, 12)), np.concatenate([self.X, rng.normal(size=(nc, N, 8))], 2)], 2).astype(np.float32)
        if only_hidden:  # layer 1 of the hidden state is then the only place with the signal
            self.X = rng.normal(size=self.X.shape)

    def hidden(self, rows, layer=None):  # like Cache.hidden: only the configurations in self.cfgs
        H = np.stack([self.H[CFGS.index(c)] for c in self.cfgs])
        return H[:, rows] if layer is None else H[:, rows, layer]


# ------------------------------------------------------------------------- P4a
@pytest.mark.parametrize("kind,monitor,verdict", [("linear", "output", "recovered"), ("jump", "output", "not recovered"),
                                                  ("same", "output", "nothing to recover"), ("linear", "fusion", "recovered")])
def test_planted_worlds_get_the_right_transfer_verdict(kind, monitor, verdict):
    D = World(kind, only_hidden=monitor == "fusion")
    S, choice = mo.cross_fit(D, monitor)
    main, cells = ~D.dev, mo.targets(D)
    W = np.vstack([np.ones((1, main.sum()), np.float32), cluster_weights(D.cluster[main], D.task[main], 200, 0)])
    r = an.transfer_part(S, D.y[:, main], D.task[main], np.ones((len(CFGS), main.sum()), bool), cells, W, PRE, 0.05 / 3)
    for m in an.SCENARIOS.values():
        assert r[m]["verdict"] == verdict, {k: v for k, v in r[m].items() if k in ("share", "gain", "refit_gain")}
    if kind == "linear":
        assert choice["m4"]["all"]["slope"] == 1.0 and r["pooled"]["share"] < r["m4_budget"]["share"]
    if monitor == "fusion":
        assert choice["base"]["layer"] == 1


def test_frozen_and_refit_are_exp2s():
    D = World("linear", n=600)
    S, choice = mo.cross_fit(D, "output")
    old = mo2.cross_fit(D, "output", choice["base"])
    for k in ("frozen", "refit"):
        assert np.allclose(S[k], old[k], atol=1e-3), k


@pytest.mark.parametrize("monitor", ["output", "fusion"])
def test_m4_never_depends_on_a_target_label_or_its_held_out_operator(monitor):
    """The strongest test of a leak: change what must not be used, and nothing may move."""
    D = World("linear", n=500)
    S, choice = mo.cross_fit(D, monitor)
    E = World("linear", n=500)
    t = mo.targets(E)
    E.y[t] = 1 - E.y[t]
    S2, choice2 = mo.cross_fit(E, monitor)
    assert choice == choice2
    for k in ("frozen", "realign", "pooled", "m4_budget", "m4_operator"):
        assert np.array_equal(S[k], S2[k]), k
    assert not np.allclose(S["refit"][t], S2["refit"][t])
    # inputs AND labels of operator a at 50 and 25% replaced: the M4 without a must stay, the M4 with a must move
    G, rng = World("linear", n=500), np.random.default_rng(5)
    for c in (1, 3):
        G.y[c] = rng.permutation(G.y[c])
        G.X[c] = rng.normal(size=G.X[c].shape)
        G.H[c] = rng.normal(size=G.H[c].shape)
    if monitor == "fusion":  # layer and penalties of the plain monitor may differ (disclosed in the prereg): hold them fixed
        old, mo.base_spec = mo.base_spec, lambda *a: choice["base"]
    try:
        S3, choice3 = mo.cross_fit(G, monitor)
    finally:
        if monitor == "fusion":
            mo.base_spec = old
    a = CFGS.index(("a", 0.111))
    assert choice3["m4"]["a"] == choice["m4"]["a"] and np.array_equal(S3["m4_operator"][a], S["m4_operator"][a])
    assert not np.allclose(S3["m4_budget"][a], S["m4_budget"][a])


def test_no_image_is_in_training_and_test(monkeypatch):
    """Change every label of the images of one fold: the scores of that fold may not move (fixed penalties)."""
    D = World("linear", n=500)
    main = ~D.dev
    folds = mo.folds_of(D, main, 5)
    monkeypatch.setattr(mo, "base_spec", lambda *a: {"C_x": 1.0})
    monkeypatch.setattr(mo, "choose_m4", lambda *a: {"C": 0.1, "slope": 1.0})
    monkeypatch.setattr(mo, "folds_of", lambda *a: folds)
    S, _ = mo.cross_fit(D, "output")
    te = np.flatnonzero(main)[folds == 2]
    D.y[:, te] = 1 - D.y[:, te]
    S2, _ = mo.cross_fit(D, "output")
    for k in mo.NAMES:
        assert np.array_equal(S[k][:, folds == 2], S2[k][:, folds == 2]) and not np.allclose(S[k][:, folds == 1], S2[k][:, folds == 1]), k
    assert not set(D.cluster[main][folds == 2]) & set(D.cluster[main][folds != 2])


def test_auroc_draws_match_the_direct_formula_with_ties():
    rng = np.random.default_rng(1)
    n = 300
    task, y = np.repeat(["a", "b", "c"], n // 3), rng.integers(0, 2, n)
    s = np.round(rng.normal(size=n) + 0.7 * y, 1)
    W = np.vstack([np.ones(n), rng.integers(0, 4, (12, n))]).astype(np.float32)
    got = tr.auroc_draws(s, y, task, W, chunk=5)
    for g, w in zip(got, W.astype(int), strict=True):
        i = np.repeat(np.arange(n), w)
        assert np.isclose(g, stratified_auroc(y[i], s[i], task[i]))


def gains(full, share, noise=0.0, n=2000):
    e = np.random.default_rng(0).normal(size=(3, n)) * noise
    e[:, 0] = 0
    return 0.7 + e[0], 0.7 + share * full + e[1], 0.7 + full + e[2]


@pytest.mark.parametrize("full,share,noise,verdict", [
    (0.03, 0.8, 0.001, "recovered"), (0.03, 0.8, 0.02, "nothing to recover"), (0.03, 0.55, 0.008, "unclear"),
    (0.03, 0.4, 0.001, "unclear"), (0.03, 0.1, 0.001, "not recovered"), (0.03, -0.5, 0.001, "not recovered"),
    (0.005, 1.0, 0.0001, "nothing to recover"), (-0.01, 1.0, 0.001, "nothing to recover")])
def test_transfer_verdicts(full, share, noise, verdict):
    assert tr.recovery(*gains(full, share, noise), REAL, 0.05 / 3)["verdict"] == verdict


# ------------------------------------------------------------------------- P4b
def test_the_exact_tests_against_their_definition():
    for m in (18, 36, 72, 180, 360):
        k = ce.allowed_false_alarms(m, 0.1, 0.025)
        assert (k < 0 or binom.cdf(k, m, 0.1) <= 0.025) and binom.cdf(k + 1, m, 0.1) > 0.025
    assert ce.allowed_false_alarms(35, 0.1, 0.025) == -1 and ce.allowed_false_alarms(36, 0.1, 0.025) == 0
    for k, n in ((0, 100), (7, 100), (50, 200)):
        assert np.isclose(binom.cdf(k, n, ce.upper_bound(k, n, 0.025)), 0.025)
    assert ce.upper_bound(5, 5, 0.025) == 1.0


def test_threshold_is_the_lowest_one_that_fixed_sequence_testing_accepts():
    rng = np.random.default_rng(3)
    for r in range(60):
        y = (rng.random(200) < 0.4).astype(int)
        s = np.round(rng.normal(size=200) + y, 1 if r % 2 else 6)
        (T,), (U,) = ce.certificates(s[None], y[None], REAL)
        ok = s[y == 0][:72]
        accepted = np.inf
        for t in np.unique(ok)[::-1]:  # from high to low, stop at the first that is not rejected
            if binom.cdf((ok > t).sum(), 72, 0.1) > 0.025:
                break
            accepted = t
        assert T == accepted
        K = sum(1 for a, b in zip(s, y, strict=True) if b == 1 and not a > T)
        assert np.isclose(U, ce.upper_bound(K, 200, 0.025))


@pytest.mark.parametrize("case", ["continuous", "ties", "constant", "many failures"])
def test_certificates_are_wrong_less_often_than_promised(case):
    """4,000 real label draws from a fixed finite population, far from and near the worst case."""
    rng = np.random.default_rng(4)
    y = (rng.random(3000) < (0.62 if case == "many failures" else 0.4)).astype(int)
    s = rng.normal(size=3000) + 1.0 * y
    s = {"ties": np.round(s), "constant": np.zeros(3000)}.get(case, s)
    P = ce.Population(s, y)
    for n in (100, 500):
        R = ce.judge(P, np.stack([rng.permutation(3000)[:n] for _ in range(2000)]), REAL)
        assert R[:, 3].mean() <= 0.05, (case, n, R[:, 3].mean())
        lost = R[:, 6] == 1
        assert (np.isinf(R[lost, 5]) | (R[lost, 0] == 1)).all()
        if case == "continuous":
            assert 0.01 < R[:, 3].mean()  # valid, and not absurdly loose
            assert (R[:, 0] < y.mean()).mean() > 0.3 if n == 500 else True  # says more than "at most the failure rate"


def test_judge_counts_match_a_direct_count():
    rng = np.random.default_rng(6)
    y = (rng.random(700) < 0.4).astype(int)
    s = np.round(rng.normal(size=700) + y, 1)
    P = ce.Population(s, y)
    draws = np.stack([rng.permutation(700)[:200] for _ in range(20)])
    got = ce.judge(P, draws, REAL)
    for i, d in enumerate(draws):
        (T,), (U,) = ce.certificates(s[d][None], y[d][None], REAL)
        r = np.setdiff1d(np.arange(700), d)
        u, pU, fpr, bad, bad_rest, never, none = got[i]
        assert u == U and np.isclose(pU, ((y == 1) & (s <= T)).mean()) and np.isclose(fpr, (s[y == 0] > T).mean())
        assert bad == float(pU > U or fpr > 0.1)
        assert bad_rest == float(((y[r] == 1) & (s[r] <= T)).mean() > U or (s[r][y[r] == 0] > T).mean() > 0.1)


def test_sampling_without_replacement_is_lighter_tailed_than_the_binomial():
    """The step from binomial tests to draws from a finite population, for the sizes that are used."""
    for m in (36, 72, 180, 360):
        k = ce.allowed_false_alarms(m, 0.1, 0.025)
        for N in (800, 3000):
            bad = int(np.floor(0.1 * N)) + 1  # the smallest number of possible false alarms that breaks the promise
            assert hypergeom.cdf(k, N, bad, m) <= 0.025


def cell(n=2400, seed=0, twins=2):
    rng = np.random.default_rng(seed)
    R = rng.normal(size=(n, 5))
    y = (rng.random(n) < 1 / (1 + np.exp(0.6 - 2 * R[:, 0]))).astype(int)
    fixed = {"frozen": rng.normal(size=n), "m4_budget": R[:, 0] + 0.1 * rng.normal(size=n)}
    return ce.Cell(y, np.array([f"i{i // twins}" for i in range(n)]), np.repeat(["a", "b"], n // 2), fixed, R, {n: 0.1 for n in REAL["n_labels"]})


def test_small_refit_uses_only_its_own_share_and_other_images(monkeypatch):
    c, seen = cell(), []
    real_fit, real_judge = ce.fit, ce.judge
    monkeypatch.setattr(ce, "fit", lambda A, y, C: seen.append(A) or real_fit(A, y, C))
    monkeypatch.setattr(ce, "judge", lambda P, d, pre: seen.append((P, d)) or real_judge(P, d, pre))
    items = np.random.default_rng(2).integers(0, 2400, 2200)  # a resample: items repeat
    order = np.random.default_rng(1).permutation(items.size)
    row = {tuple(r): i for i, r in enumerate(c.R)}
    for n in (100, 1000):  # at 1000, about a third of the other drawn questions share an image with the training share
        seen.clear()
        c.refit_from(order, items, n, REAL)
        A, (P, drawn), (Q, drawn_q) = seen  # the fit; the certificate of the scores; the one of the ranks
        train = {row[tuple(r)] for r in A}
        assert len(A) == n // 2 and train == set(items[order[:n // 2]])
        ok = ~np.isin(c.image[items], c.image[list(train)])
        assert P.n == ok.sum() and np.array_equal(P.y, c.y[items[ok]])
        want = [i for i in order[n // 2:n] if ok[i]]
        assert n == 100 or 200 < len(want) < 400
        assert np.array_equal(np.flatnonzero(ok)[drawn[0]], want) and np.array_equal(drawn, drawn_q) and np.array_equal(P.y, Q.y)


def test_all_monitors_get_the_same_nested_draws():
    c = cell()
    c.fixed["copy"] = c.fixed["m4_budget"]
    a = ce.label_draws(c, np.arange(2400), 5, 3, REAL, 0)["plain"]
    assert np.isfinite(a[ce.REFIT][:, :3]).all() and np.isnan(a[ce.REFIT][:, 3:]).all() and np.isfinite(a["frozen"]).all()
    assert np.array_equal(a["copy"], a["m4_budget"])
    b = ce.label_draws(c, np.arange(2400), 5, 0, REAL | {"n_labels": [100]}, 0)["plain"]
    assert np.array_equal(a["m4_budget"][0], b["m4_budget"][0])
    with pytest.raises(SystemExit, match="too few"):
        ce.label_draws(c, np.arange(1500), 5, 0, REAL, 0)


def test_a_refit_without_both_classes_or_labels_never_alarms():
    c = cell()
    c.y[:] = 0
    r = dict(zip(ce.METRICS, c.refit_from(np.arange(2400), np.arange(2400), 200, REAL)["plain"], strict=True))
    assert r["fpr"] == 0 and r["pU"] == 0 and not r["violated"]


def test_image_resample_keeps_images_whole_and_the_tasks_in_size():
    task = np.repeat(["a", "b"], [60, 40])
    img = np.array([f"{t}{i // 2}" for i, t in enumerate(task)])
    i = ce.image_resample(img, task, np.random.default_rng(0))
    assert (task[i] == "a").sum() == 60 and (task[i] == "b").sum() == 40
    count = np.bincount(i, minlength=100)
    assert np.array_equal(count[::2], count[1::2]) and count.max() > 1


def test_a_better_monitor_certifies_less_and_an_equal_one_does_not():
    img, task = np.array([f"i{i // 2}" for i in range(2400)]), np.repeat(["a", "b"], 1200)
    img = np.char.add(task, img)
    c = cell()
    for k in ("realign", "pooled", "m4_operator", "refit"):
        c.fixed[k] = c.fixed["frozen"]
    keep = np.ones((1, 2400), bool)
    full = an.certificate_part({0: c}, keep, img, task, PRE | {"n_splits": 2000}, 0.05 / 3)
    r = full["within task"]
    assert full["plain"]["verdict"] == r["verdict"] and full["verdict"]["m4_operator"] == "not lower"
    assert r["against"]["m4_budget - frozen"]["500"]["upper"] < -0.03 and r["verdict"]["m4_operator"] == "not lower"
    assert r["against"]["m4_operator - frozen"]["500"]["point"] == 0
    assert all(v[n]["violated"] <= 0.05 for v in r["levels"].values() for n in v)


def test_knowing_only_which_task_is_harder_does_not_pass():
    """Found in the dry run with shuffled labels: one threshold over all tasks rewards a score that only says which task it reads."""
    rng, n = np.random.default_rng(0), 3000
    task, img = np.repeat(["a", "b"], n), np.array([f"{t}{i}" for t in "ab" for i in range(n)])
    y = (rng.random(2 * n) < np.where(task == "a", 0.6, 0.15)).astype(int)
    fixed = {k: rng.normal(size=2 * n) for k in mo.NAMES}
    fixed["m4_budget"] = fixed["frozen"] + 3.0 * (task == "a")
    c = ce.Cell(y, img, task, fixed, rng.normal(size=(2 * n, 3)), {k: 0.1 for k in REAL["n_labels"]})
    r = an.certificate_part({0: c}, np.ones((1, 2 * n), bool), img, task, PRE | {"n_splits": 2000, "n_splits_per_boot": 30, "n_splits_per_boot_refit": 20}, 0.05 / 3)
    assert r["plain"]["verdict"]["m4_budget"] == "lower" and r["within task"]["verdict"]["m4_budget"] == "not lower"
    assert r["verdict"]["m4_budget"] == "lower only by telling tasks apart"
    assert r["within task"]["against"]["m4_budget - frozen"]["500"]["point"] == 0  # the ranks within a task are the same


def test_ranks_within_a_task():
    r = ce.within_task(np.array([5.0, 1.0, 5.0, 9.0, 7.0]), np.array(["a", "a", "a", "b", "b"]))
    assert np.allclose(r, [2.5 / 3, 1 / 3, 2.5 / 3, 1.0, 0.5])


def test_certificate_verdict_needs_every_n_both_rivals_and_valid_certificates():
    def r(upper=-0.01, bad=0.0, rival=None, n_bad=None):
        up = lambda k, n: 0.01 if (k, n) == (rival, n_bad) else upper
        return {"levels": {"m4_budget": {n: {"violated": bad} for n in ("100", "200", "500", "1000")}},
                "against": {f"m4_budget - {k}": {n: {"upper": up(k, n)} for n in ("100", "200", "500", "1000")} for k in an.RIVALS}}
    f = lambda **k: an.certificate_verdict(r(**k), "m4_budget", REAL)
    assert f() == "lower" and f(bad=0.06) == "not valid" and f(upper=0.0) == "not lower"
    assert f(rival="frozen", n_bad="100") == "not lower" and f(rival=ce.REFIT, n_bad="500") == "not lower"
    assert f(rival=ce.REFIT, n_bad="1000") == "lower"  # n = 1000 is reported, not decided on


def test_refusals_are_the_only_questions_left_out():
    g = np.array(["answerability:abst", "answerability:abstained", "answerability:answered", "answerability:unsup", "pope_adv:missed_object", "gqa:wrong"])
    assert an.answered(g).tolist() == [False, False, True, True, True, True]


# ------------------------------------------------------------------------- decision, files
def fake(a, b, c):
    t = {"m4_budget": {"verdict": a}, "m4_operator": {"verdict": b}}
    v = {"verdict": {"m4_budget": c, "m4_operator": c}}
    return {"transfer": {"all": t, "answered": t}, "certified": {"all": v, "answered": v}}


@pytest.mark.parametrize("v,p4a,p4b,g4", [
    ([("recovered", "recovered", "not lower")] * 2 + [("unclear", "unclear", "not lower")], "SUPPORTED", "NOT SUPPORTED", "PASS"),
    ([("recovered", "unclear", "not lower")] * 3, "PARTLY SUPPORTED (new budget only)", "NOT SUPPORTED", "FAIL"),
    ([("not recovered", "not recovered", "lower")] * 2 + [("recovered", "recovered", "not lower")], "REFUTED (a refit per budget is needed)", "SUPPORTED", "PASS"),
    ([("nothing to recover", "nothing to recover", "lower")] + [("nothing to recover", "unclear", "not valid")] * 2, "NOT SUPPORTED", "NOT SUPPORTED", "FAIL")])
def test_decision_over_models(v, p4a, p4b, g4):
    res = {m: fake(*x) for m, x in zip(REAL["models"], v, strict=True)}
    d = an.decide(res, REAL)
    assert (d["P4a"], d["P4b"], d["G4"]) == (p4a, p4b, g4)
    del res[REAL["models"][0]]
    assert an.decide(res, REAL)["G4"] == "INCOMPLETE"


def make_files(root: Path, model: str, seed: int, n: int = 700, dim: int = 16) -> dict:
    """Records and arrays as the runner and merge write them; some answerability questions are refused."""
    tasks = ("pope_adv", "gqa", "answerability", "textvqa")
    exp = {"name": "exp1", "seed": 1, "cells": [{"task": t, "operator": o, "budget": b} for t in tasks for o, b in CFGS]}
    for j, c in enumerate(exp["cells"]):
        rng, t = np.random.default_rng([seed, j]), c["task"]
        z = rng.normal(size=n)
        fail = rng.random(n) < 1 / (1 + np.exp(0.8 - 1.5 * z))
        conf = 1 / (1 + np.exp(-1 + z + 0.3 * rng.normal(size=n)))
        recs = []
        for i in range(n):
            gold = ["yes", "no"][i % 2] if t == "pope_adv" else "red"
            pred = ({"yes": "no", "no": "yes"}[gold] if fail[i] else gold) if t == "pope_adv" else ("blue" if fail[i] else "red")
            refused = t == "answerability" and i % 5 == 0
            recs.append({"item_id": f"{t}:{i:05d}", "task": t, "cluster_id": f"{t}:c{i // 2}", "model": model, "operator": c["operator"],
                         "budget": c["budget"], "question": f"q{i}?", "gold": [gold], "pred": pred, "pred_norm": pred, "correct": bool(not fail[i]),
                         "abstained": refused, "failure": int(fail[i]), "failure_type": ("abst" if refused else "wrong") if fail[i] else "none",
                         "first_tok_prob": float(conf[i]), "min_tok_prob": float(conf[i]), "mean_tok_logprob": float(np.log(conf[i])),
                         "first_entropy": float(-np.log(conf[i])), "p_yes": 0.4, "p_no": 0.5, "n_gen_tokens": 2, "n_vis_full": 100,
                         "n_vis_kept": round(100 * c["budget"]), "seq_len": 50, "meta": {}, "error": None})
        H = rng.normal(size=(n, 2, dim))
        H[:, 1, 0] += 2 * z
        write_cell(root / model / cell_name(c), recs, H, [np.zeros(0)] * n, [np.zeros(4)] * n)
    return exp


def cli(args, root, exp, over, status="COMMITTED test"):
    (root / "exp.yaml").write_text(yaml.safe_dump(exp), encoding="utf-8")
    (root / "p.md").write_text(f"Status: {status}\n", encoding="utf-8")
    return subprocess.run([sys.executable, "-m", "cra.exp4.analyze", *args, "--exp", str(root / "exp.yaml"), "--results-dir", str(root),
                           "--prereg-md", str(root / "p.md"), "--test-overrides", json.dumps(over)], cwd=REPO, env=ENV,
                          capture_output=True, text=True, encoding="utf-8")


def test_end_to_end_from_files_to_decision(tmp_path):
    over = {k: PRE[k] for k in ("probe_pca", "hidden_C_grid", "output_C_grid", "m4_C_grid", "min_failures_per_fit", "models", "refit_dev_draws")}
    over |= {"n_boot": 50, "n_splits": 10, "n_splits_refit": 6, "n_boot_populations": 5, "n_splits_per_boot": 3, "n_splits_per_boot_refit": 1, "min_group_rows": 20,
             "n_items": {t: 700 for t in ("pope_adv", "gqa", "answerability", "textvqa")}}
    for i, m in enumerate(PRE["models"]):
        exp = make_files(tmp_path, m, seed=i)
    r = cli(["--check"], tmp_path, exp, over, status="DRAFT")  # allowed before the commit: it scores nothing
    assert r.returncode == 0 and r.stdout.count("OK, 28 of 28") == 2, r.stdout + r.stderr
    r = cli(["--model", "mA", "--monitor", "output"], tmp_path, exp, over, status="DRAFT")
    assert r.returncode != 0 and "not committed" in r.stderr and not (tmp_path / "analysis").exists()
    r = cli(["--model", "mA", "--monitor", "fusion"], tmp_path, exp, over)
    assert r.returncode == 0, r.stderr[-3000:]
    for p in tmp_path.rglob("arrays.npz"):  # records alone are enough for the output monitor, and only for it
        p.unlink()
    r = cli(["--model", "mB", "--monitor", "fusion"], tmp_path, exp, over)
    assert r.returncode != 0 and "needs the hidden states" in r.stderr
    for m in PRE["models"]:
        r = cli(["--model", m, "--monitor", "output"], tmp_path, exp, over)
        assert r.returncode == 0, r.stderr[-3000:]
    r = cli(["--decide"], tmp_path, exp, over)
    assert r.returncode == 0, r.stderr[-3000:]
    out = tmp_path / "analysis" / "exp4"
    d = json.loads((out / "Exp4_decision.json").read_text(encoding="utf-8"))
    assert d["output"]["all"]["missing_models"] == [] and d["output"]["all"]["G4"] in ("PASS", "FAIL")
    assert d["fusion"]["all"]["G4"] == "INCOMPLETE" and "nan" not in (out / "Exp4_decision.md").read_text(encoding="utf-8")
    rows = list(csv.DictReader(open(out / "exp4_label_curves.csv", encoding="utf-8")))
    assert len(rows) == 3 * 2 * 2 * 7 * 4 and {x["certified_monitor"] for x in rows} == {*mo.NAMES, ce.REFIT}
    cells = json.loads((out / "exp4_mA_output.json").read_text(encoding="utf-8"))["target_cells"]
    assert all(0.03 < v["refused"] < 0.07 for v in cells.values()) and set(cells) == {"a_11", "b_11"}
    r = cli(["--decide"], tmp_path, exp, over | {"recovered": 0.4})  # results under other rules are never mixed
    assert r.returncode != 0 and "other pre-registered values" in r.stderr


def test_the_real_configurations_split_into_sources_and_targets():
    from types import SimpleNamespace

    from cra.exp2.data import configurations
    for m in REAL["models"]:
        D = SimpleNamespace(cfgs=configurations(load_yaml("configs/exp1.yaml"), m), pre=REAL)
        s, t = mo.sources(D), mo.targets(D)
        assert sorted(s + t) == list(range(len(D.cfgs))) and {D.cfgs[c][1] for c in t} == {0.111}
        assert {D.cfgs[c][0] for c in t} == set(mo.operators(D, s))  # every operator that is tested was seen at a higher budget
