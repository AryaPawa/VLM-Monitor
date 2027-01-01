"""Fair comparison: planted worlds in which the hidden state knows the error, only the question, or nothing; files that do not belong
together are refused; the control sees the question and never the answer key."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from cra.exp2 import monitors as exp2
from cra.exp2.data import Cache
from cra.exp4 import monitors as exp4
from cra.exp4.analyze import PREREG_YAML as EXP4_YAML
from cra.fair import compare as fc
from cra.fair.question import QuestionCache, choose_question_strength, question_columns
from cra.runner.run_cells import cell_name
from cra.utils.config import load_yaml
from tests.fake_results import write_cell

REPO = Path(__file__).resolve().parents[1]
ENV = os.environ | {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
TASKS = ("answerability", "pope_adv")
CFGS = [("identity", 1.0), ("a", 0.5), ("b", 0.5), ("a", 0.25), ("b", 0.25), ("a", 0.111), ("b", 0.111)]
SMALL = {"probe_pca": 8, "hidden_C_grid": [1e-3, 1e-1], "output_C_grid": [0.1, 1.0], "m4_C_grid": [1e-2, 1e-1], "min_failures_per_fit": 20, "n_items": {},
         "min_group_rows": 20, "n_splits": 30, "n_boot_populations": 10, "n_splits_per_boot": 5, "n_boot": 300, "models": ["mA", "mB"]}
OVER = lambda path: (p := load_yaml(path)) | {"question_share_grid": [1.0, 0.01, 0.0001]} | {k: v for k, v in SMALL.items() if k in p}
WORDS = "red blue green big old new left right near far".split()


def make_files(root: Path, model: str, knows: str, seed: int = 0, n: int = 2400) -> dict:
    """knows = what the hidden state carries beyond the confidence: 'error' (a cause of failures that nobody else sees), 'question' (the
    word "tiny", which makes a question hard and stands in the middle of it), or 'nothing'."""
    exp = {"name": "exp1", "seed": 1, "cells": [{"task": t, "operator": o, "budget": b} for t in TASKS for o, b in CFGS]}
    base = {}
    for j, t in enumerate(TASKS):
        rng = np.random.default_rng([seed, j])
        base[t] = (rng.normal(size=(n, 2)), rng.random(n) < 0.5, rng.integers(0, len(WORDS), (n, 2)), rng.random(n))
    for j, c in enumerate(exp["cells"]):
        rng, t, kept = np.random.default_rng([seed, 9, j]), c["task"], round(100 * c["budget"])
        x, tiny, w, u = base[t]
        cause = {"error": 2.5 * x[:, 1], "question": 3.5 * (tiny - 0.5), "nothing": 0 * u}[knows]
        fail = u < 1 / (1 + np.exp(1.0 - 1.2 * x[:, 0] - cause))
        conf = 1 / (1 + np.exp(-1 + x[:, 0] + 0.3 * rng.normal(size=n)))
        recs = []
        for i in range(n):
            gold = ["yes", "no"][i % 2]
            pred, a = ({"yes": "no", "no": "yes"}[gold] if fail[i] else gold), WORDS[w[i, 0]]
            q = f"is the {a} {'tiny' if tiny[i] else 'huge'} one {WORDS[w[i, 1]]}?"
            refused = t == "answerability" and i % 9 == 0
            recs.append({"item_id": f"{t}:{i:05d}", "task": t, "cluster_id": f"{t}:c{i // 2}", "model": model, "operator": c["operator"], "budget": c["budget"],
                         "question": q, "gold": [gold], "pred": pred, "pred_norm": pred, "correct": bool(not fail[i]), "abstained": refused,
                         "failure": int(fail[i]), "failure_type": ("abst" if refused else "wrong") if fail[i] else "none",
                         "first_tok_prob": float(conf[i]), "min_tok_prob": float(conf[i]), "mean_tok_logprob": float(np.log(conf[i])),
                         "first_entropy": float(-np.log(conf[i])), "p_yes": 0.4, "p_no": 0.5, "n_gen_tokens": 2, "n_vis_full": 100, "n_vis_kept": kept,
                         "seq_len": 20 + len(q.split()) + kept, "meta": {"object": a, "state": gold, "polarity": gold}, "answerable": True, "error": None})
        H = rng.normal(size=(n, 2, 16))
        H[:, 1, 0] += 3 * {"error": x[:, 1], "question": 2.0 * tiny - 1, "nothing": 0 * u}[knows]
        write_cell(root / model / cell_name(c), recs, H, [np.zeros(0)] * n, [np.zeros(4)] * n)
    return exp


def four_alarms(mdir: Path, exp: dict) -> tuple[dict, dict, dict]:
    """What the three commands leave behind, without the files in between."""
    S, pre = {v: {} for v in fc.VERSIONS}, {"exp2": OVER(fc.EXP2_YAML), "exp4": OVER(EXP4_YAML)}
    for recipe in ("output", "fusion"):
        D = Cache(mdir, exp, pre["exp2"])
        a = exp2.cross_fit(D, recipe, exp2.choose(D, recipe))
        S["refit"][recipe], S["frozen"][recipe] = a["refit"], a["frozen"]
        S["m4_budget"][recipe] = exp4.cross_fit(Cache(mdir, exp, pre["exp4"]), recipe)[0]["m4_budget"]
    for e in pre:
        out, _ = fc.fit_question_alarms(mdir, exp, pre[e], e)
        for k in (k for k in out if "/" in k):
            S[k.split("/")[1]][k.split("/")[0]] = out[k]
    return S, {k: out[k] for k in fc.ALIGNED}, OVER(fc.PREREG_YAML)


@pytest.mark.parametrize("knows,expected", [("error", fc.HELPS), ("question", fc.KNOWS), ("nothing", fc.NO_HELP)])
def test_planted_worlds_get_the_right_verdict(tmp_path, knows, expected):
    exp = make_files(tmp_path, "mA", knows)
    S, A, pre = four_alarms(tmp_path / "mA", exp)
    r = fc.compare(S, A, pre)
    for v, x in r["all"].items():
        g = {p: round(s["point"], 3) for p, s in x["regimes"]["severe"]["gain"].items()}
        assert x["verdict"] == expected, (v, g)
        m = x["regimes"]["severe"]["missed"]
        for p, (w, h) in fc.PAIRS.items():  # the gain is the difference of the two printed miss rates
            assert abs(m[w]["point"] - m[h]["point"] - x["regimes"]["severe"]["gain"][p]["point"]) < 1e-12
    if knows == "question":  # the control does its job: it sees what the hidden state knew
        assert r["all"]["refit"]["regimes"]["severe"]["gain"]["answer"]["point"] > 0.1
    if knows == "error":  # a question that says nothing must not hide what the hidden state knows
        a, q = (r["all"]["refit"]["regimes"]["severe"]["gain"][p]["point"] for p in fc.PAIRS)
        assert q > 0.8 * a > 0.08
    full = r["all"]["refit"]["regimes"]["full"]
    assert full == r["all"]["frozen"]["regimes"]["full"] and full["gain_minus_full"]["answer"]["point"] == 0
    c = fc.certificates(S, A, pre, OVER(EXP4_YAML) | {"n_labels": [100, 200]})
    gain = c["within task"]["m4_budget"]["gain"]
    assert (gain["answer"]["200"]["point"] > 0.02) == (knows != "nothing") and (gain["answer + question"]["200"]["point"] > 0.02) == (knows == "error")


def test_the_miss_rate_matches_a_direct_count():
    rng = np.random.default_rng(0)
    task, y = np.repeat(["a", "b"], 300), rng.integers(0, 2, 600)
    s = rng.normal(size=600) + y
    m, f = fc.missed(s, y, task, np.ones((1, 600), np.float32), 0.1)
    for j, t in enumerate(("a", "b")):
        ok, bad = s[(task == t) & (y == 0)], s[(task == t) & (y == 1)]
        thr = min(v for v in ok if (ok > v).mean() <= 0.1)
        assert m[0, j] == (bad <= thr).sum() and f[0, j] == bad.size


def test_the_control_sees_the_question_and_nothing_else(tmp_path):
    """Same columns whatever the gold answer or the answer key in `meta` says, the same in every configuration, and no budget in them."""
    exp = make_files(tmp_path, "mA", "nothing", n=400)
    pre = OVER(fc.EXP2_YAML)
    D, C = QuestionCache(tmp_path / "mA", exp, pre), Cache(tmp_path / "mA", exp, pre)
    k = D.n_columns["output"]
    assert np.array_equal(D.X[:, :, :k], C.X) and np.array_equal(D.y, C.y) and np.array_equal(D.dev, C.dev)
    q = D.X[:, :, -question_width(tmp_path, exp, pre):]
    assert all(np.array_equal(q[0], q[c]) for c in range(len(CFGS))) and q.shape[2] > 2 * len(WORDS)
    recs = [json.loads(l) for t in TASKS for l in open(tmp_path / "mA" / cell_name({"task": t, "operator": "identity", "budget": 1.0}) / "merged/records.jsonl", encoding="utf-8")]
    changed = [r | {"gold": ["x"], "failure": 1 - r["failure"], "answerable": False, "pred": "zzz", "meta": r["meta"] | {"state": "x", "polarity": "y"}} for r in recs]
    assert np.array_equal(question_columns(recs, 20), question_columns(changed, 20))


def test_the_dev_images_switch_useless_question_columns_off_and_useful_ones_on(tmp_path):
    for knows, share in (("nothing", {0.0001, 0.01}), ("question", {1.0, 0.01})):
        D = QuestionCache(tmp_path / knows / "mA", make_files(tmp_path / knows, "mA", knows, n=1200), OVER(fc.EXP2_YAML))
        r = choose_question_strength(D, lambda d: exp2.choose(d, "output"))
        k = D.n_columns["output"]
        assert r["question_share"] in share, r
        assert (D.weight[:k] == 1).all() and np.allclose(D.weight[k:] ** 2, r["question_share"]) and D.weight.size == D.X.shape[2]


def question_width(root, exp, pre) -> int:
    recs = [json.loads(l) for t in TASKS for l in open(root / "mA" / cell_name({"task": t, "operator": "identity", "budget": 1.0}) / "merged/records.jsonl", encoding="utf-8")]
    return question_columns(recs, int(pre["min_group_rows"])).shape[1]


def g(a, b):
    return {p: {"point": x[1], "lower": x[0], "upper": x[2]} for p, x in zip(fc.PAIRS, (a, b), strict=True)}


@pytest.mark.parametrize("gains,word", [(g((.02, .05, .08), (.01, .04, .07)), fc.HELPS), (g((.02, .05, .08), (-.01, .01, .02)), fc.KNOWS), (g((.02, .05, .08), (-.01, .02, .05)), fc.UNCLEAR),
                                        (g((-.01, .01, .02), (.01, .04, .07)), fc.NO_HELP), (g((-.01, .04, .08), (.01, .04, .07)), fc.UNCLEAR), (g((.005, .02, .05), (.01, .04, .07)), fc.UNCLEAR),
                                        (g((-.05, -.03, -.01), (-.05, -.03, -.01)), fc.NO_HELP)])
def test_verdict_rules(gains, word):
    assert fc.verdict(gains, load_yaml(fc.PREREG_YAML)) == word


def test_every_model_keeps_its_own_verdict_and_a_missing_one_is_named():
    pre = load_yaml(fc.PREREG_YAML)
    res = lambda *w: {m: {"comparison": {p: {v: {"verdict": x} for v in fc.VERSIONS} for p in fc.POPULATIONS}} for m, x in zip(pre["models"], w)}
    d = lambda *w: fc.decide(res(*w), pre)["all/refit"]
    assert d(fc.HELPS, fc.UNCLEAR, fc.KNOWS) == {"per_model": dict(zip(pre["models"], (fc.HELPS, fc.UNCLEAR, fc.KNOWS))), "missing": []}
    assert d(fc.HELPS, fc.HELPS)["missing"] == pre["models"][2:]


def cli(mod, args, root, status="COMMITTED test"):
    (root / "p.md").write_text(f"Status: {status}\n", encoding="utf-8")
    over = SMALL | {"n_boot": 50, "n_splits": 10, "n_splits_refit": 2, "n_boot_populations": 3, "n_splits_per_boot": 2, "n_splits_per_boot_refit": 1, "refit_dev_draws": 2, "n_labels": [100, 200],
                    "n_decide": [100, 200]}
    return subprocess.run([sys.executable, "-m", mod, *args, "--exp", str(root / "exp.yaml"), "--results-dir", str(root), "--prereg-md", str(root / "p.md"),
                           "--test-overrides", json.dumps(over)], cwd=REPO, env=ENV, capture_output=True, text=True, encoding="utf-8")


def test_end_to_end_from_files_to_decision(tmp_path):
    for i, m in enumerate(SMALL["models"]):
        exp = make_files(tmp_path, m, "error", seed=i, n=600)
    (tmp_path / "exp.yaml").write_text(yaml.safe_dump(exp), encoding="utf-8")
    fair = lambda *a, **k: cli("cra.fair.compare", a, tmp_path, **k)
    r = fair("--model", "mA", "--fit", "exp2", status="DRAFT")
    assert r.returncode != 0 and "not committed" in r.stderr and not (tmp_path / "analysis").exists()
    for m in SMALL["models"]:
        for e in ("exp2", "exp4"):
            r = fair("--model", m, "--fit", e)
            assert r.returncode == 0, r.stderr[-3000:]
            if m == "mA" and e == "exp2":
                r = fair("--model", m)
                assert r.returncode != 0 and "run first: python -m cra.exp2.analyze --model mA --monitor output" in r.stderr
            for k in ("output", "fusion"):
                r = cli(f"cra.{e}.analyze", ["--model", m, "--monitor", k], tmp_path)
                assert r.returncode == 0, r.stderr[-3000:]
        r = fair("--model", m)
        assert r.returncode == 0, r.stderr[-3000:]
    r = fair("--decide")
    assert r.returncode == 0, r.stderr[-3000:]
    d = json.loads((tmp_path / "analysis/fair/Fair_decision.json").read_text(encoding="utf-8"))
    assert set(d) == {f"{p}/{v}" for p in fc.POPULATIONS for v in fc.VERSIONS} and "nan" not in r.stdout and "MISSING" not in r.stdout
    # scores from before a label correction are not compared with scores from after it
    p = tmp_path / "analysis/exp2/exp2_mA_output_scores.npz"
    Z = dict(np.load(p))
    Z["y"][1, 0] ^= 1
    np.savez(p, **Z)
    r = fair("--model", "mA")
    assert r.returncode != 0 and "differ in ['y']" in r.stderr
