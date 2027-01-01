"""Experiment 3: it must find a planted loss signal, refuse what only the answer or the question can explain, and check the random draws."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cra.analysis.metrics import stratified_auroc
from cra.exp3 import analyze as a3
from cra.exp3 import data as d3
from cra.runner.run_cells import cell_name
from cra.utils.config import load_yaml
from tests.fake_exp3 import make_model

REPO = Path(__file__).resolve().parents[1]
ENV = os.environ | {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
FAST = {"models": ["mA"], "n_boot": 300, "probe_pca": 16, "hidden_C_grid": [1e-4, 1e-2], "output_C_grid": [0.1, 1.0], "n_items": {}, "min_group_rows": 20,
        "chance_draws": 500}


def run(args, over, tmp, ok=True, status="COMMITTED test"):
    md = tmp / "prereg.md"
    md.write_text(f"Status: {status}\n", encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "cra.exp3.analyze", *args, "--results-dir", str(tmp), "--prereg-md", str(md), "--test-overrides",
                        json.dumps(over)], cwd=REPO, capture_output=True, text=True, encoding="utf-8", env=ENV)
    assert (r.returncode == 0) == ok, r.stdout[-3000:] + r.stderr[-3000:]
    return r


@pytest.mark.parametrize("world,one,two,p3", [("nothing", ("no",), ("no", "unclear"), ("not supported", "unclear")),
                                              ("question", ("no",), ("no", "unclear"), ("not supported", "unclear")),
                                              ("memory", ("yes", "no", "unclear"), ("yes", "no", "unclear"), None),
                                              ("evidence", ("yes",), ("yes",), ("supported",))])
def test_planted_worlds(tmp_path, world, one, two, p3):
    pre = load_yaml(a3.PREREG_YAML) | FAST
    make_model(tmp_path, "mA", pre, world, seed=3, n=1300)
    run(["--check"], FAST, tmp_path)
    run(["--model", "mA"], FAST, tmp_path)
    run(["--decide"], FAST, tmp_path)
    adir = tmp_path / "analysis" / "exp3"
    v = json.loads((adir / "Exp3_decision.json").read_text(encoding="utf-8"))["per_model"]["mA"]
    md = (adir / "Exp3_decision.md").read_text(encoding="utf-8")
    assert v["missed_or_absent"] in one and v["unlucky_or_lucky"] in two and (p3 is None or v["P3"] in p3), md
    r = json.loads((adir / "exp3_mA.json").read_text(encoding="utf-8"))
    guard = r["draws"]["before_pruning"]
    assert guard["lower"] < 0.03 and abs(guard["point"]) < 0.06  # the draw cannot be known before it is made
    assert v["trace_of_the_loss"] == ("yes" if world == "evidence" else "not shown"), md
    if world == "memory":  # knowing how visible the object was + the answer does tell something about the draw: a real trap
        assert max(g["point"] for g in r["draws"]["main"]["gain"].values()) > 0.03, md
    if world == "question":  # the trap is real: without the control, the same hidden state looks like a discovery
        assert r["missed"]["part_kept"]["gain"]["output"]["point"] > 0.05
    # every reported AUROC can be recomputed from the saved scores
    z = np.load(adir / "exp3_mA_scores.npz")
    m = ~z["missed_dev"] & ((z["missed_y"] == 0) | ((z["missed_kept"] > 0) & (z["missed_kept"] <= 0.75)))
    got = stratified_auroc(z["missed_y"][m], z["missed_score_visible/hid*"][m], z["missed_config"][m])
    assert abs(got - r["missed"]["part_kept"]["auroc"]["visible/hid*"]) < 1e-9


def test_refuses_draft_and_wrong_files(tmp_path):
    pre = load_yaml(a3.PREREG_YAML) | FAST
    make_model(tmp_path, "mA", pre, "nothing", seed=1, n=120)
    assert "not committed" in run(["--model", "mA"], FAST, tmp_path, ok=False, status="DRAFT").stderr
    assert "expected 2684" in run(["--check"], FAST | {"n_items": {"pope_adv": 2684}}, tmp_path, ok=False).stdout
    # masks that do not belong to the recorded draws
    p = tmp_path / "mA" / cell_name({"task": "pope_adv", "operator": "random", "budget": 0.25}) / "merged" / "arrays.npz"
    with np.load(p) as f:
        arrays = {k: f[k] for k in f.files}
    arrays["rg_cov"] = arrays["rg_cov"][::-1].copy()
    np.savez(p, **arrays)
    assert "do not follow from the mask and the seed" in run(["--model", "mA"], FAST, tmp_path, ok=False).stderr
    p.unlink()
    assert "no arrays.npz" in run(["--model", "mA"], FAST, tmp_path, ok=False).stderr


def test_the_chance_of_bad_luck_is_the_share_of_unlucky_draws():
    pre = load_yaml(a3.PREREG_YAML)
    rng = np.random.default_rng(0)
    for m, b in ((1, 0.25), (3, 0.111), (12, 0.25), (4, 0.5)):
        cov = np.zeros(64)
        cov[5:5 + m] = np.linspace(1.0, 0.5, m) if m != 4 else 1.0
        o = np.array([int(d3.outcome(np.array(d3.drawn_share(cov, f"x{i}", b)), b, pre)) for i in range(4000)])  # the real seeds and the real rule
        assert abs((o == 1).sum() / (o >= 0).sum() - d3.chance_unlucky(cov, b, pre, rng)) < 0.04
    assert d3.outcome(np.array([0.0, 0.125, 0.2, 0.25, 1.0]), 0.25, pre).tolist() == [1, 1, -1, 0, 0]


def gain(point, lower, upper):
    return {"point": point, "lower": lower, "upper": upper}


def result(one, new, two, before=(0.0, -0.02, 0.02), beyond=(0.1, 0.05, 0.15), n=500):
    r = lambda o, v: {"n_positive": n, "n_negative": n, "gain": {"output": gain(*o), "visible": gain(*v)}}
    return {"missed": {"part_kept": r(*one), "part_kept_unseen": r(*new), "gone": r(*one)}, "draws": {"main": r(*two), "before_pruning": gain(*before),
                                                                                             "beyond_before": {"output": gain(*beyond), "visible": gain(*beyond)}}}


def test_verdicts():
    pre = load_yaml(a3.PREREG_YAML)
    big, small, wide = (0.1, 0.07, 0.13), (0.01, 0.0, 0.02), (0.06, -0.01, 0.12)
    yes, no, shortcut, weak = (big, big), (small, small), (big, small), (wide, wide)
    f = lambda *a, **k: a3.verdicts(result(*a, **k), pre)
    assert f(yes, yes, yes) == {"missed_or_absent": "yes", "unlucky_or_lucky": "yes", "P3": "supported", "G3": True, "trace_of_the_loss": "yes", "limit": "does not hold"}
    assert f(yes, yes, yes, beyond=(0.03, 0.01, 0.05)) == f(yes, yes, yes) | {"trace_of_the_loss": "not shown"}
    assert f(shortcut, shortcut, no)["P3"] == "not supported" and f(shortcut, shortcut, no)["limit"] == "holds"
    assert f(yes, yes, no)["P3"] == f(shortcut, shortcut, yes)["P3"] == "partly supported"
    assert [f(yes, weak, no)[k] for k in ("missed_or_absent", "unlucky_or_lucky", "P3", "G3")] == ["unclear", "no", "unclear", False]
    assert f(yes, yes, yes, before=(0.08, 0.02, 0.1))["P3"] == "no decision"
    assert f(yes, yes, yes, n=100)["P3"] == "unclear"
