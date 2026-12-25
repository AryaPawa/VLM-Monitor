"""Corrected G0 check: it must refuse the old shortcut, find a real signal, and tell question knowledge apart."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cra.analysis import g0_corrected as gc
from cra.analysis.bootstrap import StratifiedWeightedAUROC, cluster_weights
from cra.runner.run_cells import cell_name
from cra.utils.config import load_yaml
from tests.fake_results import write_cell

REPO = Path(__file__).resolve().parents[1]
ENV = os.environ | {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}  # small data: threads only cost time
OBJECTS = [f"thing{i}" for i in range(12)]
DIM, LAYERS = 24, 2
FAST = {"models": ["mA", "mB"], "min_models": 2, "n_boot": 400, "probe_pca": 16, "hidden_C_grid": [1e-4, 1e-2], "output_C_grid": [0.1, 1.0],
        "min_group_rows": 20, "a_min_failures": 100, "b_min_failures": 60, "n_items": {}, "g0_published": {}}


def sig(x):
    return 1 / (1 + np.exp(-x))


def make_model(root: Path, model: str, exp: dict, scenario: str, seed: int, n: int = 1300) -> None:
    """scenario: what the hidden state holds besides noise and a copy of the output.
      answer    the answer (yes / no) and the confidence, nothing else        -> must NOT pass
      evidence  whether the model is wrong, beyond the output                 -> must pass
      question  only the object that is asked about, and objects differ in how often a "no" is wrong -> shortcut"""
    rng = np.random.default_rng(seed)
    obj = rng.integers(0, len(OBJECTS), n)
    prior = np.linspace(0.08, 0.92, len(OBJECTS))[obj] if scenario == "question" else np.full(n, 0.5)
    gold = rng.random(n) < prior
    code = np.random.default_rng(1).normal(size=(len(OBJECTS), DIM - 6)) * 2
    for c in exp["cells"]:
        task, op, full = c["task"], c["operator"], float(c["budget"]) == 1.0
        u = rng.normal(size=n)  # what only the hidden state can know
        z = rng.normal(size=n)  # what the output shows
        if task == "pope_adv":
            kept = np.where(gold, rng.choice([0.0, 0.1, 0.9], n), np.nan) if not full else np.where(gold, 1.0, np.nan)
            p_fail = sig(-2.2 + (2.5 * gold if not full else 1.0) + 0.7 * z + 1.6 * u * (scenario == "evidence"))
            y = (rng.random(n) < p_fail).astype(int)
            says_yes = gold ^ (y == 1)
            ans = np.where(says_yes, "yes", "no")
        else:
            kept = np.full(n, np.nan)
            y = (rng.random(n) < sig(-0.8 + 0.9 * z + 1.6 * u * (scenario == "evidence"))).astype(int)
            says_yes, ans = np.zeros(n, bool), np.full(n, "red")
        conf = sig(1.0 - z + rng.normal(scale=0.5, size=n))
        H = rng.normal(size=(n, LAYERS, DIM))
        H[:, 1, 0] += 6.0 * says_yes
        H[:, 1, 1] += 2.0 * z
        if scenario == "evidence":
            H[:, 1, 2] += 3.0 * u
        if scenario == "question" and task == "pope_adv":
            H[:, 1, 6:] += code[obj]
        recs = [{"item_id": f"{task}:{i:05d}", "task": task, "cluster_id": f"{task}:c{i // 2}", "model": model, "operator": op,
                 "budget": float(c["budget"]), "question": f"Is there a {OBJECTS[obj[i]]} in the image?" if task == "pope_adv" else "What color is it?",
                 "pred": str(ans[i]), "pred_norm": str(ans[i]), "abstained": False, "failure": int(y[i]),
                 "failure_type": "wrong" if y[i] else "none", "first_tok_prob": float(conf[i]), "min_tok_prob": float(conf[i]),
                 "mean_tok_logprob": float(np.log(conf[i])), "first_entropy": float(-np.log(conf[i])),
                 "p_yes": float(0.5 + (0.5 if says_yes[i] else -0.5) * conf[i]), "p_no": float(0.5 - (0.5 if says_yes[i] else -0.5) * conf[i]),
                 "n_gen_tokens": 2, "n_vis_full": 16, "seq_len": 40, "obj_kept_frac": None if np.isnan(kept[i]) else float(kept[i]),
                 "meta": {"object": OBJECTS[obj[i]], "polarity": "yes" if gold[i] else "no"} if task == "pope_adv" else {}, "error": None}
                for i in range(n)]
        att = [np.full((3, 16), 1 / 16)] * n if full else [np.zeros(0)] * n
        write_cell(root / model / cell_name(c), recs, H, att, [np.zeros(16)] * n)


def run(args, over, tmp, ok=True):
    md = tmp / "prereg.md"
    md.write_text("Status: COMMITTED test\n", encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", *args, "--prereg-md", str(md), "--test-overrides", json.dumps(over)], cwd=REPO,
                       capture_output=True, text=True, encoding="utf-8", env=ENV)
    assert (r.returncode == 0) == ok, r.stdout[-3000:] + r.stderr[-3000:]
    return r


@pytest.mark.parametrize("scenario,a,b,overall", [("answer", ("NO-GO", "AMBIGUOUS"), ("NO-GO",), ("FAIL", "AMBIGUOUS")),
                                                 ("evidence", ("GO",), ("GO",), ("PASS",)),
                                                 ("question", ("NO-GO", "AMBIGUOUS", "SHORTCUT"), ("SHORTCUT",), ("FAIL", "AMBIGUOUS"))])
def test_verdict_on_planted_worlds(tmp_path, scenario, a, b, overall):
    exp = load_yaml("configs/g0.yaml")
    for i, m in enumerate(FAST["models"]):
        make_model(tmp_path, m, exp, scenario, seed=5 + i)
        run(["cra.analysis.g0_corrected", "--model", m, "--results-dir", str(tmp_path)], FAST, tmp_path)
    run(["cra.analysis.g0_corrected", "--decide", "--results-dir", str(tmp_path)], FAST, tmp_path)
    adir = tmp_path / "analysis" / "g0c"
    d = json.loads((adir / "G0c_decision.json").read_text(encoding="utf-8"))
    assert d["A"]["status"].split(" ")[0] in a, (adir / "G0c_decision.md").read_text(encoding="utf-8")
    assert d["B"]["status"].split(" ")[0] in b, (adir / "G0c_decision.md").read_text(encoding="utf-8")
    assert d["G0c"] in overall
    r = json.loads((adir / "g0c_mA.json").read_text(encoding="utf-8"))
    assert r["B"]["answer_only_auroc"] == {"pool": 0.5, "fastv": 0.5, "random": 0.5}  # one answer class: nothing to read off


def test_old_g0b_is_fooled_by_the_answer_and_arrays_are_checked(tmp_path):
    """The flaw this check corrects: in a world where the hidden state holds only the answer, G0's P0b shows a large gain."""
    exp = load_yaml("configs/g0.yaml")
    make_model(tmp_path, "mA", exp, "answer", seed=5)
    r = subprocess.run([sys.executable, "-m", "cra.analysis.g0", "--exp", "configs/g0.yaml", "--model", "mA", "--results-dir",
                        str(tmp_path), "--n-boot", "50"], cwd=REPO, capture_output=True, text=True, encoding="utf-8", env=ENV)
    assert r.returncode == 0, r.stderr[-3000:]
    g0 = json.loads((tmp_path / "analysis" / "mA" / "g0_mA.json").read_text(encoding="utf-8"))
    assert g0["g0b"]["bootstrap"]["M2f_fusion - M1f_output_fusion"]["point"] > 0.15
    # the same G0 numbers are recomputed from the arrays; a wrong array set is refused before anything new is scored
    s, ch = g0["g0a"]["summary"], g0["g0a"]["choices"]
    ref = {k: s[k]["auroc_stratified"] for k in ("M1f_output_fusion", "M2f_fusion", "M2_probe")}
    ref |= {"layer": ch["layer_index"], "C": ch["C_probe"], "C_f": ch["C_fusion"], "C_o": ch["C_output_fusion"]}
    over = FAST | {"probe_pca": 256, "g0_published": {"mA": ref}}
    pre = load_yaml(gc.PREREG_YAML) | over
    cells = [gc.Cell(tmp_path / "mA" / cell_name(c), None) for c in gc.cells_of(exp, pre)[0]]
    recs = [r for c in cells for r in c.recs]
    A = gc.Part(recs, np.concatenate([c.H for c in cells]), gc.recs_task(recs), pre)
    assert gc.reproduce_g0(A, pre, "mA")["largest_difference"] < 1e-6
    A.H = A.H[::-1].copy()
    with pytest.raises(SystemExit, match="not reproduced"):
        gc.reproduce_g0(A, pre, "mA")


def test_refuses_draft_smoke_and_missing_arrays(tmp_path):
    exp = load_yaml("configs/g0.yaml")
    make_model(tmp_path, "mA", exp, "answer", seed=1, n=60)
    args = ["cra.analysis.g0_corrected", "--model", "mA", "--results-dir", str(tmp_path)]
    assert "expected 2684" in run(args, FAST | {"n_items": {"pope_adv": 2684}}, tmp_path, ok=False).stderr
    (tmp_path / "draft.md").write_text("Status: DRAFT\n", encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", *args, "--prereg-md", str(tmp_path / "draft.md"), "--test-overrides", json.dumps(FAST)],
                       cwd=REPO, capture_output=True, text=True, encoding="utf-8", env=ENV)
    assert r.returncode != 0 and "not committed" in r.stderr
    # the export holds everything the check reads
    run(["cra.analysis.g0_corrected", "--export", str(tmp_path / "small"), "--results-dir", str(tmp_path)], FAST | {"models": ["mA"]}, tmp_path)
    n = len(list((tmp_path / "small").rglob("arrays.npz")))
    assert n == 6
    a, b = (gc.Cell(root / "mA" / "pope_adv__pool__b0111", None) for root in (tmp_path, tmp_path / "small"))
    assert a.recs == b.recs and np.array_equal(a.H, b.H)
    for p in (tmp_path / "mA").rglob("arrays.npz"):
        p.unlink()
    assert "needs the hidden states" in run(args, FAST, tmp_path, ok=False).stderr


def test_statistics_and_penalties():
    rng = np.random.default_rng(0)
    y, st = rng.integers(0, 2, 300), np.repeat(["a", "b", "c"], 100)
    s, cl = np.round(rng.normal(size=300) + y, 1), np.array([f"i{i % 50}" for i in range(300)])
    W = cluster_weights(cl, np.repeat("t", 300), 40, 3)
    f = StratifiedWeightedAUROC(y, s, st)
    assert np.allclose(gc.boot_auroc(y, s, st, W, chunk=7), [f(w) for w in W])
    # two_penalties is the logistic model with separate L2 penalties: check the stationarity of its objective
    from scipy.optimize import minimize
    Z, X = rng.normal(size=(300, 3)), rng.normal(size=(300, 2))
    def loss(w):
        m = Z @ w[:3] + X @ w[3:5] + w[5]
        return np.logaddexp(0, -(2 * y - 1) * m).sum() + w[:3] @ w[:3] / (2 * 0.01) + w[3:5] @ w[3:5] / 2
    w = minimize(loss, np.zeros(6), tol=1e-10).x
    assert np.allclose(gc.two_penalties(Z, X, y, Z, X, 0.01, 1.0), sig(Z @ w[:3] + X @ w[3:5] + w[5]), atol=2e-3)


def test_features_never_use_the_gold_label():
    base = {"task": "pope_adv", "abstained": False, "pred_norm": "no", "pred": "no", "question": "Is there a cat in the image?", "p_yes": 0.1,
            "p_no": 0.9, "first_tok_prob": 0.9, "min_tok_prob": 0.9, "mean_tok_logprob": -0.1, "first_entropy": 0.3, "n_gen_tokens": 2,
            "seq_len": 50, "n_vis_full": 576}
    recs = [base | {"first_tok_prob": 0.5 + i / 100, "meta": {"object": "cat" if i % 2 else "dog", "polarity": "yes", "state": "x"},
                    "gold": ["yes"], "failure": 1, "correct": False, "obj_kept_frac": 0.1} for i in range(40)]
    alt = [r | {"meta": r["meta"] | {"polarity": "no", "state": "y"}, "gold": ["no"], "failure": 0, "correct": True, "obj_kept_frac": None,
                "failure_type": "none"} for r in recs]
    f, g = (gc.features(r, np.array(["pool"] * 40), 10) for r in (recs, alt))
    for k in ("lin", "tree"):
        for t in gc.TIERS:
            assert np.array_equal(f[k][t], g[k][t])
    # the answer word is an input of both sides, so "the hidden state knows the answer" is never a gain
    words = [base | {"task": "gqa", "pred_norm": ("left", "right")[i % 2], "p_yes": None, "p_no": None} for i in range(40)]
    out = gc.features(words, np.array(["gqa"] * 40), 10)["tree"]["output"]
    assert any(abs(np.corrcoef(c, np.arange(40) % 2)[0, 1]) > 0.99 for c in out.T)
    assert f["tree"]["visible"].shape[1] > f["tree"]["output"].shape[1]
    assert gc.signed_log_odds(base) < 0 < gc.signed_log_odds(base | {"p_yes": 0.9, "p_no": 0.1, "pred_norm": "yes"})
