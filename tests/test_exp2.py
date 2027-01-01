"""Exp 2: every cause of a monitor's loss, planted alone, must be found; the arithmetic must match a direct computation."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from cra.analysis.metrics import threshold_at_fpr
from cra.exp2 import analyze as an
from cra.exp2 import decompose as dc
from cra.exp2.data import SIGNALS, BadCell, Cache, check_model
from cra.runner.run_cells import cell_name
from cra.utils.config import load_yaml
from tests.fake_results import write_cell

REPO = Path(__file__).resolve().parents[1]
ENV = os.environ | {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
TASKS = ["answerability", "gqa"]
CFGS = [("identity", 1.0), ("pool", 0.5), ("pool", 0.111)]
PRE = load_yaml(an.PREREG_YAML) | {"n_boot": 300, "probe_pca": 8, "hidden_C_grid": [1e-3, 1e-1], "output_C_grid": [0.1, 1.0],
                                   "min_failures_per_fit": 50, "models": ["mA", "mB"], "n_items": {}}


# ------------------------------------------------------------------------- planted causes
def world(cause: str, seed: int = 0, n: int = 4000):
    """A ready-made cache. x0 carries the signal at full budget; what happens to it under compression is `cause`."""
    rng = np.random.default_rng(seed)
    N, sig = 2 * n, lambda x: 1 / (1 + np.exp(-x))
    task = np.repeat(TASKS, n)
    X, y = np.zeros((3, N, 4)), np.zeros((3, N), int)
    group = np.empty((3, N), object)
    x0, u, v = rng.normal(size=N), rng.random(N), rng.random(N)  # an item is much the same item in every configuration
    for c in range(3):
        k = c > 0
        hard = v < (0.55 if cause == "mix" and k else 0.1)
        y[c] = np.where(hard, u < 0.35, u < sig(-1.5 + 2.5 * x0))  # hard failures leave no trace in x0
        X[c] = rng.normal(size=(N, 4))
        X[c, :, 0] = x0
        if cause == "mix":
            X[c, hard, 0] = -0.8 + 0.6 * rng.normal(size=hard.sum())
        if k and cause == "threshold":
            X[c, :, 0] += 1.0
        if k and cause == "stale":
            X[c, :, [0, 1]] = X[c][:, [1, 0]].T
        if k and cause == "information":
            X[c, :, 0] = 0.5 * x0 + 0.9 * rng.normal(size=N)
        kind = np.where(hard, "unsup", "wrong") if cause == "mix" else np.full(N, "wrong")
        group[c] = [f"{t}:{q if f else 'answered'}" for t, q, f in zip(task, kind, y[c], strict=True)]
    cluster = np.array([f"{t}:{i // 2}" for i, t in enumerate(task)])
    from cra.analysis.crossfit import dev_mask
    D = SimpleNamespace(mdir=Path("mA"), pre=PRE, weight=None, cfgs=CFGS, tasks=TASKS, item_ids=[f"{t}:{i}" for i, t in enumerate(task)], n_dropped=0,
                        task=task, cluster=cluster, dev=dev_mask(cluster, 0.2, 1), y=y, group=group.astype(str), X=X,
                        T=np.column_stack([task == t for t in TASKS]).astype(float))
    H = np.stack([rng.normal(size=(3, N, 12)), np.concatenate([X, rng.normal(size=(3, N, 8))], 2)], 2).astype(np.float32)  # layer 1 = signal
    D.hidden = lambda rows, layer=None: H[:, rows] if layer is None else H[:, rows, layer]
    return D


@pytest.mark.parametrize("cause,monitor,verdict", [("threshold", "output", "threshold"), ("stale", "output", "direction + mix"),
                                                   ("information", "output", "information"), ("mix", "output", "direction + mix"),
                                                   ("none", "output", "no degradation"), ("stale", "probe", "direction + mix"),
                                                   ("information", "fusion", "information")])
def test_each_planted_cause_is_found(cause, monitor, verdict):
    r, arrays = an.analyze(world(cause), monitor)
    s = {k: v["point"] for k, v in r["regimes"]["severe"]["stats"].items()}
    assert [x["verdict"] for x in r["regimes"].values()] == [verdict] * 2, s
    assert abs(s["phi_stale"] + s["phi_info"] + s["phi_mix"] - s["gap"]) < 1e-9
    if cause in ("stale", "mix", "information"):
        term = {"stale": "phi_stale", "mix": "phi_mix", "information": "phi_info"}[cause]
        assert s[term] > 0.7 * s["gap"] > 0.03, s
    if cause == "threshold":
        assert s["drift_fpr"] > 0.10 and s["drift_fnr"] < 0 and abs(s["gap"]) < 0.03
    if monitor == "probe":
        assert r["choice"]["layer"] == 1
    # behaviour + monitor add up to the change in undetected failures
    assert abs(s["dpU_behaviour"] + s["dpU_monitor"] - s["dpU_matched"]) < 1e-9
    assert not np.isnan(arrays["refit"]).any() and np.array_equal(arrays["frozen"][0], arrays["refit_on_full"][0])


def test_scores_come_from_other_images_and_the_right_budget(monkeypatch):
    """Record every fit: no image in both training and test; M1 only ever sees full budget; Mc only configuration c."""
    D, seen = world("none", n=600), []
    D.pre = PRE | {"min_failures_per_fit": 10}
    N = len(D.item_ids)
    for c in range(3):
        D.X[c, :, 3] = c * 10 * N + np.arange(N)  # a tag that names configuration and item
    from cra.exp2 import monitors as mo
    def spy(monitor, spec, train, y, test, n_pca):
        tr, te = train[0][:, 3].astype(int), test[0][:, 3].astype(int)
        seen.append((set(tr // (10 * N)), set(te // (10 * N))))
        assert np.array_equal(y, D.y[tr // (10 * N), tr % (10 * N)])  # labels of the same configuration as the inputs
        assert not set(D.cluster[tr % (10 * N)]) & set(D.cluster[te % (10 * N)])
        assert not D.dev[tr % (10 * N)].any() and not D.dev[te % (10 * N)].any()
        return test[0][:, 3]  # the "score" is the tag of the scored row
    monkeypatch.setattr(mo, "fit_score", spy)
    S = mo.cross_fit(D, "output", {})
    assert seen == [({0}, {0, 1, 2}), ({1}, {0, 1}), ({2}, {0, 2})] * 5
    ids = np.flatnonzero(~D.dev)
    for c in range(3):  # every score lands on its own item and configuration
        assert np.array_equal(S["frozen"][c], c * 10 * N + ids) and np.array_equal(S["refit"][c], c * 10 * N + ids)
        assert np.array_equal(S["refit_on_full"][c], ids)


# ------------------------------------------------------------------------- arithmetic
def direct(s, y, g, task, thr):
    """FNR per group and the false-alarm rate, the slow and obvious way."""
    alarm = s > np.array([thr[t] for t in task])
    return {k: (~alarm[(g == k) & (y == 1)]).mean() for k in np.unique(g[y == 1])}, alarm[y == 0].mean()


def test_counts_match_a_direct_computation_with_ties_and_resampling():
    rng = np.random.default_rng(1)
    n = 400
    task = np.repeat(["a", "b"], n // 2)
    y = rng.integers(0, 2, n)
    s = np.round(rng.normal(size=n) + 0.8 * y, 1)  # many ties
    names = np.array([f"{t}:{'x' if i % 3 else 'z'}" for i, t in enumerate(task)])
    code = np.where(y == 1, np.unique(names, return_inverse=True)[1], -1)
    W = np.vstack([np.ones(n), rng.integers(0, 4, (30, n))]).astype(np.float32)
    thr = dc.thresholds(s, y, task, W, 0.1, chunk=7)
    c = dc.misses(s, code, code.max() + 1, task, W, thr, chunk=7)
    for b, w in enumerate(W.astype(int)):
        i = np.repeat(np.arange(n), w)  # the resample, written out
        t = {k: threshold_at_fpr(y[i][task[i] == k], s[i][task[i] == k], 0.1) for k in "ab"}
        assert np.allclose(thr[b], [t["a"], t["b"]])
        fnr, fpr = direct(s[i], y[i], names[i], task[i], t)
        assert np.allclose(c["miss"][b] / c["fail"][b], [fnr[k] for k in np.unique(names)])
        assert np.isclose(c["fp"][b] / c["ok"][b], fpr) and fpr <= 0.1 + 1e-9


def test_decomposition_matches_a_direct_computation():
    rng = np.random.default_rng(2)
    n = 1000
    task = np.repeat(["a", "b"], n // 2)
    y1, yc = rng.integers(0, 2, n), rng.integers(0, 2, n)
    lab = lambda y, p: np.array([f"{t}:{('u' if r < p else 'w') if f else 'ok'}" for t, f, r in zip(task, y, rng.random(n), strict=True)])
    g1, gc = lab(y1, 0.3), lab(yc, 0.7)
    S = {k: rng.normal(size=n) + a * y for k, a, y in (("m1_full", 1.5, y1), ("m1_c", 0.5, yc), ("mc_c", 1.0, yc), ("mc_full", 0.8, y1))}
    r = dc.decompose(S, y1, yc, g1, gc, task, np.ones((1, n), np.float32), 0.1, 20)
    b = {k: float(v[0]) for k, v in r["boot"].items()}
    t = lambda k, y: {q: threshold_at_fpr(y[task == q], S[k][task == q], 0.1) for q in "ab"}
    miss = {k: direct(S[k], y, g, task, t(k, y))[0] for k, y, g in (("m1_full", y1, g1), ("m1_c", yc, gc), ("mc_c", yc, gc), ("mc_full", y1, g1))}
    share = {i: {k: ((g == k) & (y == 1)).sum() / y.sum() for k in np.unique(g[y == 1])} for i, y, g in ((0, y1, g1), (1, yc, gc))}
    v = lambda k, i: sum(share[i][q] * miss[k][q] for q in share[i])
    f = {(0, 0): "m1_full", (0, 1): "mc_c", (1, 0): "mc_full", (1, 1): "m1_c"}
    V = lambda d, i, m: v(f[d, i], m)
    stale = ((V(1, 0, 0) - V(0, 0, 0)) + (V(1, 1, 1) - V(0, 1, 1))) / 3 + ((V(1, 1, 0) - V(0, 1, 0)) + (V(1, 0, 1) - V(0, 0, 1))) / 6
    assert np.isclose(b["phi_stale"], stale)
    assert np.isclose(b["gap"], V(1, 1, 1) - V(0, 0, 0)) and np.isclose(b["phi_stale"] + b["phi_info"] + b["phi_mix"], b["gap"])
    old, fpr = direct(S["m1_c"], yc, gc, task, t("m1_full", y1))
    assert np.isclose(b["fpr_frozen_deployed"], fpr)
    assert np.isclose(b["fnr_frozen_deployed"], sum(share[1][q] * old[q] for q in old))
    assert np.isclose(b["dpU_deployed"], yc.mean() * b["fnr_frozen_deployed"] - y1.mean() * b["fnr_full"])
    both = dc.decompose_both_mixes(S, y1, yc, g1, gc, task, 0.1, 20)  # successes have one type here: same answer
    assert np.isclose(both["phi_info"], b["phi_info"]) and np.isclose(both["gap"], b["gap"])


def test_small_failure_groups_join_the_largest_of_their_task():
    y = np.ones(100, int)
    g1 = np.array(["a:big"] * 60 + ["a:small"] * 3 + ["b:only"] * 37)
    gc = np.array(["a:big"] * 40 + ["a:small"] * 40 + ["b:only"] * 20)
    k1, kc, names = dc.group_codes(y, g1, y, gc, 20)
    assert names == ["a:big", "b:only"] and (k1 == [0] * 63 + [1] * 37).all() and (kc == [0] * 80 + [1] * 20).all()


# ------------------------------------------------------------------------- files, checks, decision
def make_files(root: Path, model: str, seed: int, n: int = 500, dim: int = 16) -> dict:
    """Records and arrays as the runner and merge write them, for four tasks and three configurations."""
    exp = {"name": "exp1", "seed": 1, "cells": [{"task": t, "operator": o, "budget": b} for t in ("pope_adv", "gqa", "answerability", "textvqa")
                                                for o, b in CFGS]}
    for c in exp["cells"]:
        rng = np.random.default_rng([seed, len(c["task"]), int(c["budget"] * 1000)])
        t, z = c["task"], rng.normal(size=n)
        fail = rng.random(n) < 1 / (1 + np.exp(0.8 - 1.5 * z))
        conf = 1 / (1 + np.exp(-1 + z + 0.3 * rng.normal(size=n)))
        recs = []
        for i in range(n):
            gold = ["yes", "no"][i % 2] if t == "pope_adv" else "red"
            pred = ({"yes": "no", "no": "yes"}[gold] if fail[i] else gold) if t == "pope_adv" else ("blue" if fail[i] else "red")
            recs.append({"item_id": f"{t}:{i:05d}", "task": t, "cluster_id": f"{t}:c{i // 2}", "model": model, "operator": c["operator"],
                         "budget": c["budget"], "question": f"q{i}?", "gold": [gold], "pred": pred, "pred_norm": pred, "correct": not fail[i],
                         "abstained": False, "failure": int(fail[i]), "failure_type": "wrong" if fail[i] else "none",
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
    return subprocess.run([sys.executable, "-m", "cra.exp2.analyze", *args, "--exp", str(root / "exp.yaml"), "--results-dir", str(root),
                           "--prereg-md", str(root / "p.md"), "--test-overrides", json.dumps(over)], cwd=REPO, env=ENV,
                          capture_output=True, text=True, encoding="utf-8")


def test_end_to_end_from_files_to_decision(tmp_path):
    over = {k: PRE[k] for k in ("n_boot", "probe_pca", "hidden_C_grid", "output_C_grid", "min_failures_per_fit", "models")}
    over |= {"min_group_rows": 20, "n_items": {t: 500 for t in ("pope_adv", "gqa", "answerability", "textvqa")}}
    for i, m in enumerate(PRE["models"]):
        exp = make_files(tmp_path, m, seed=i)
    r = cli(["--check"], tmp_path, exp, over, status="DRAFT")  # allowed before the commit: it scores nothing
    assert r.returncode == 0 and r.stdout.count("OK, 12 of 12") == 2, r.stdout + r.stderr
    r = cli(["--model", "mA", "--monitor", "output"], tmp_path, exp, over, status="DRAFT")
    assert r.returncode != 0 and "not committed" in r.stderr
    for m, mon in (("mA", "output"), ("mB", "output"), ("mA", "fusion")):
        r = cli(["--model", m, "--monitor", mon], tmp_path, exp, over)
        assert r.returncode == 0, r.stderr[-3000:]
    r = cli(["--decide"], tmp_path, exp, over)
    assert r.returncode == 0, r.stderr[-3000:]
    d = json.loads((tmp_path / "analysis/exp2/Exp2_decision.json").read_text(encoding="utf-8"))
    assert d["output"]["missing_models"] == [] and d["fusion"]["P2"].startswith("INCOMPLETE") and "probe" not in d
    r = cli(["--decide"], tmp_path, exp, over | {"material_gap": 0.01})  # results under other rules are never mixed
    assert r.returncode != 0 and "other pre-registered values" in r.stderr
    # records alone are enough for the output monitor, and only for it
    for p in tmp_path.rglob("arrays.npz"):
        p.unlink()
    assert cli(["--model", "mA", "--monitor", "output"], tmp_path, exp, over).returncode == 0
    r = cli(["--model", "mA", "--monitor", "probe"], tmp_path, exp, over)
    assert r.returncode != 0 and "needs the hidden states" in r.stderr


def _edit(p: Path, f):
    recs = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
    recs = [r for r in map(f, recs, range(len(recs))) if r is not None]
    p.write_text("\n".join(map(json.dumps, recs)) + "\n", encoding="utf-8")


@pytest.mark.parametrize("fault,message", [
    (lambda r, i: r if i < 32 else None, "smoke merge"),
    (lambda r, i: r | {"operator": "fastv"}, "belong to another"),
    (lambda r, i: r | {"question": "other?"}, "question, image or gold"),
    (lambda r, i: r | {"n_vis_kept": 100}, "nominal number of tokens"),
    (lambda r, i: r | {"error": "x"} if i < 50 else r, "rows with an error"),
    (lambda r, i: r | {"failure": 1 - r["failure"]}, "disagree")])
def test_wrong_cells_are_refused(tmp_path, fault, message):
    pre = PRE | {"n_items": {"gqa": 500}}
    exp = make_files(tmp_path, "mA", seed=0)
    _edit(tmp_path / "mA" / "gqa__pool__b0500" / "merged" / "records.jsonl", fault)
    with pytest.raises(BadCell, match=message):
        Cache(tmp_path / "mA", exp, pre)
    assert len(check_model(tmp_path / "mA", exp, pre)["problems"]) == 1


def test_copied_cells_are_refused_but_saturated_confidences_are_not(tmp_path):
    """Qwen3-VL at 50%: 13 to 17% of the first-token probabilities round to the same float32 as at full budget."""
    pre = PRE | {"n_items": {"gqa": 500}}
    exp = make_files(tmp_path, "mA", seed=0)
    cell, full = (tmp_path / "mA" / f"gqa__{c}" / "merged" / "records.jsonl" for c in ("pool__b0500", "identity__b1000"))
    first = {r["item_id"]: r for r in map(json.loads, full.read_text(encoding="utf-8").splitlines())}
    _edit(cell, lambda r, i: r | {"first_tok_prob": first[r["item_id"]]["first_tok_prob"]})
    assert check_model(tmp_path / "mA", exp, pre)["problems"] == []
    _edit(cell, lambda r, i: r | {k: first[r["item_id"]].get(k) for k in SIGNALS})
    with pytest.raises(BadCell, match="copied or uncompressed"):
        Cache(tmp_path / "mA", exp, pre)


def test_items_stay_aligned_when_one_configuration_lost_some(tmp_path):
    """An item that failed in one cell is dropped everywhere; records and hidden states still belong together."""
    exp = make_files(tmp_path, "mA", seed=0)
    d = tmp_path / "mA" / "gqa__pool__b0500" / "merged"
    _edit(d / "records.jsonl", lambda r, i: r | {"error": "x"} if i in (3, 77) else r)
    for p in (tmp_path / "mA").glob("*/merged/arrays.npz"):  # write each item's own tag into its hidden state
        with np.load(p) as z:
            a = {k: z[k] for k in z.files}
        a["hid_last"] = a["hid_last"].astype(np.float32)  # as merge.py writes it
        a["hid_last"][:, 0, 0] = [hash_tag(str(i), p.parent.parent.name) for i in a["item_ids"]]
        a["ok"] = np.array([not (p.parent == d and i in (3, 77)) for i in range(500)])
        np.savez(p, **a)
    D = Cache(tmp_path / "mA", exp, PRE | {"min_group_rows": 20})
    assert D.n_dropped == 2 and "gqa:00003" not in D.item_ids and D.X.shape[:2] == (3, 1998)
    for c, (op, b) in enumerate(D.cfgs):  # labels and features sit on their own item and configuration
        recs = {}
        for t in D.tasks:
            p = tmp_path / "mA" / cell_name({"task": t, "operator": op, "budget": b}) / "merged" / "records.jsonl"
            recs |= {q["item_id"]: q for q in map(json.loads, p.read_text(encoding="utf-8").splitlines())}
        assert D.y[c].tolist() == [recs[i]["failure"] for i in D.item_ids]
        gqa = D.task == "gqa"
        conf = np.array([recs[i]["first_tok_prob"] for i in D.item_ids])
        assert any(np.allclose(col[gqa], conf[gqa]) for col in D.X[c].T)
    for rows in (D.dev, ~D.dev):
        H = D.hidden(rows, 0)
        ids = [i for i, k in zip(D.item_ids, rows, strict=True) if k]
        for c, (op, b) in enumerate(D.cfgs):
            want = [hash_tag(i, cell_name({"task": i.split(":")[0], "operator": op, "budget": b})) for i in ids]
            assert np.allclose(H[c, :, 0], want)


def hash_tag(item: str, cell: str) -> float:
    return float(sum(ord(ch) * (k + 1) for k, ch in enumerate(item + cell)) % 9973 + 1)


# ------------------------------------------------------------------------- verdict rules
def stats(gap, info=(0, 0), drift=(0, 0)):
    s = lambda lo, hi: {"point": (lo + hi) / 2, "lower": lo, "upper": hi}
    return {"gap": s(*gap), "info_minus_rest": s(*info), "drift_fpr": s(*drift)}


@pytest.mark.parametrize("s,verdict", [
    (stats((0.04, 0.10), info=(0.01, 0.05)), "information"), (stats((0.04, 0.10), info=(-0.05, -0.01)), "direction + mix"),
    (stats((0.04, 0.10), info=(-0.02, 0.02)), "mixed"), (stats((-0.01, 0.02), drift=(0.08, 0.12)), "threshold"),
    (stats((-0.01, 0.02), drift=(-0.12, -0.08)), "threshold"), (stats((-0.01, 0.02), drift=(-0.01, 0.02)), "no degradation"),
    (stats((-0.02, 0.10)), "unclear"), (stats((-0.01, 0.02), drift=(0.01, 0.07)), "unclear")])
def test_regime_verdicts(s, verdict):
    assert an.regime_verdict(s, PRE) == verdict


@pytest.mark.parametrize("v,p2,g2", [
    ([("threshold", "information")] * 2 + [("unclear", "unclear")], "SUPPORTED", "PASS"),
    ([("threshold", "information"), ("direction + mix", "information"), ("mixed", "mixed")], "SUPPORTED", "FAIL"),
    ([("information", "information")] * 3, "REFUTED", "PASS"),
    ([("threshold", "threshold")] * 3, "PARTLY", "PASS"),
    ([("no degradation", "unclear")] * 3, "NOT", "FAIL")])
def test_decision_over_models(v, p2, g2):
    pre = PRE | {"models": ["a", "b", "c"]}
    res = {m: {"regimes": {"moderate": {"verdict": x}, "severe": {"verdict": z}}} for m, (x, z) in zip("abc", v, strict=True)}
    d = an.decide(res, pre)
    assert d["P2"].startswith(p2) and d["G2"] == g2
    assert an.decide({"a": res["a"]}, pre)["P2"].startswith("INCOMPLETE")
