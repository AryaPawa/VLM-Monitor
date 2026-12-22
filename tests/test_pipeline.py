"""End-to-end CPU tests: runner (sharded, killed, resumed) -> merge, and analysis -> gate."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cra.utils.config import load_yaml
from tests.fake_results import make_fake_model
from tests.synthetic_data import make_data_dir

REPO = Path(__file__).resolve().parents[1]


def run(*args):
    r = subprocess.run([sys.executable, "-m", *args], cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r


@pytest.mark.parametrize("family", ["llava", "qwen3_vl"])
def test_runner_kill_resume_merge(tmp_path, family):
    data = make_data_dir(tmp_path / "data", n_per_task=10)
    res = tmp_path / "results"
    exp = "tests/e2e_exp.yaml"
    common = ["--exp", exp, "--model", f"tiny_{family}", "--tiny", family, "--device", "cpu",
              "--data-dir", str(data), "--results-dir", str(res)]
    # a partial run with 2 shards that stops after one chunk per cell (simulated kill) ...
    run("cra.runner.run_cells", *common, "--shard", "0", "--num-shards", "2", "--max-chunks", "1")
    # ... then a restart with a different shard count must finish every item exactly once
    for s in range(3):
        run("cra.runner.run_cells", *common, "--shard", str(s), "--num-shards", "3")
    run("cra.runner.merge", "--exp", exp, "--model", f"tiny_{family}", "--data-dir", str(data),
        "--results-dir", str(res))
    cells = load_yaml(REPO / exp)["cells"]
    from cra.runner.run_cells import cell_name

    for c in cells:
        if c.get("models") and f"tiny_{family}" not in c["models"]:
            assert not (res / f"tiny_{family}" / cell_name(c)).exists()  # cells restricted to other models
            continue
        mdir = res / f"tiny_{family}" / cell_name(c) / "merged"
        summary = json.loads((mdir / "summary.json").read_text(encoding="utf-8"))
        assert summary["n_missing"] == 0 and summary["n_duplicates_skipped"] == 0 and summary["n_errors"] == 0, summary
        recs = [json.loads(l) for l in open(mdir / "records.jsonl", encoding="utf-8")]
        assert len(recs) == 10 and len({r["item_id"] for r in recs}) == 10
        assert all(r.get("error") in (None, "") for r in recs)
        assert all(r["silent_failure"] == int(r["failure"] and r["failure_type"] != "abst") for r in recs)
        assert all(r["op_ms"] >= 0 for r in recs)  # operator time, recorded apart from encode and prefill
        if c["task"] == "textvqa":
            assert all(0.0 <= r["soft_acc"] <= 1.0 and r["correct"] == (r["soft_acc"] >= 0.5) for r in recs)
        if c["task"] == "pope_adv":
            yes = [r for r in recs if np.isfinite(r["obj_kept_frac"])]
            assert yes and all(abs(r["obj_tokens_left"] - r["obj_kept_frac"] * r["obj_area_tokens"]) < 1e-6 for r in yes)
        arr = np.load(mdir / "arrays.npz")
        assert arr["hid_last"].shape[0] == 10 and np.isfinite(arr["hid_last"].astype(np.float32)).all()
    # Exp 1 frontier tables: records only, every merged cell of this model gets a row
    run("cra.analysis.exp1_frontier", "--exp", exp, "--results-dir", str(res))
    with open(res / "analysis" / "exp1_frontier.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    mine = [c for c in cells if not c.get("models") or f"tiny_{family}" in c["models"]]
    assert sorted(r["cell"] for r in rows) == sorted(cell_name(c) for c in mine)
    for r in rows:
        assert int(r["n"]) == 10 and 0 <= float(r["acc"]) <= 100
        if r["operator"] == "identity":
            assert float(r["token_frac"]) == 1.0 and not float(r["new_fail"]) > 0  # nan when none is correct
        if r["operator"] in ("pool", "random", "divprune"):
            assert 0 < float(r["token_frac"]) < 1
    assert (res / "analysis" / "exp1_frontier.md").exists()


def _fake(root: Path, effect: bool, dem: bool = False):
    exp = load_yaml(REPO / "configs/g0.yaml")
    exp["name"] = "fake"
    for i, m in enumerate(["mA", "mB", "mC"]):
        make_fake_model(root, m, exp, effect=effect, n_per_task={"pope_adv": 400, "gqa": 400, "answerability": 300},
                        seed=10 + i)
    return exp


@pytest.mark.parametrize("effect,expect", [(True, ("GO", "AMBIGUOUS")), (False, ("NO-GO",))])
def test_g0_gate_recovers_planted_effect(tmp_path, effect, expect):
    """Planted hidden-state signal -> GO (or AMBIGUOUS at this small n); none -> NO-GO."""
    _fake(tmp_path, effect)
    for m in ["mA", "mB", "mC"]:
        run("cra.analysis.g0", "--exp", "configs/g0.yaml", "--model", m, "--results-dir", str(tmp_path),
            "--n-boot", "200")
    import re

    def prereg(comp):  # the committed thresholds with an explicit fusion comparator
        txt = re.sub(r"(?m)^fusion_comparator: .*$", f"fusion_comparator: {comp}",
                     (REPO / "prereg/G0_thresholds.yaml").read_text(encoding="utf-8"))
        (tmp_path / f"prereg_{comp}.yaml").write_text(txt, encoding="utf-8")
        return str(tmp_path / f"prereg_{comp}.yaml")

    run("cra.analysis.gate", "--exp", "configs/g0.yaml", "--models", "mA", "mB", "mC", "--results-dir", str(tmp_path),
        "--prereg", prereg("BEST_OUTPUT"))
    d = json.loads((tmp_path / "analysis" / "G0_decision.json").read_text(encoding="utf-8"))
    assert d["P0a"]["status"].split(" ")[0] in expect, d["P0a"]["status"]
    rows = d["P0a"]["per_model"].values()
    if effect:
        assert sum(m["fusion_pass"] for m in rows) >= 2
        # the planted signal lives only in the hidden state: fusion must beat output-only fusion
        assert all(m["fusion_minus_output_fusion"] > 0.02 for m in rows)
    else:
        assert all(abs(m["fusion_minus_output_fusion"]) < 0.03 for m in rows)
    # the stricter comparator (the committed choice) runs end to end and is recorded
    run("cra.analysis.gate", "--exp", "configs/g0.yaml", "--models", "mA", "mB", "mC", "--results-dir", str(tmp_path),
        "--prereg", prereg("M1f_output_fusion"))
    d2 = json.loads((tmp_path / "analysis" / "G0_decision.json").read_text(encoding="utf-8"))
    assert d2["fusion_comparator"] == "M1f_output_fusion"
    for m, r in d2["P0a"]["per_model"].items():
        assert r["fusion_delta"] == d["P0a"]["per_model"][m]["fusion_minus_output_fusion"]


def test_g0_power_counts_from_labels(tmp_path):
    _fake(tmp_path, effect=True)
    run("cra.analysis.g0_power", "--models", "mA", "missing_model", "--results-dir", str(tmp_path))
    res = json.loads((tmp_path / "analysis" / "g0_power.json").read_text(encoding="utf-8"))
    a = res["mA"]
    assert a["g0a_failures_main_total"] == sum(v["failures_main"] for v in a["g0a"].values())
    assert set(a["g0b"]) == {"pool", "fastv", "random"} and all(set(v) == {"pope_adv"} for v in a["g0b"].values())
    assert a["g0b_removed_evidence_failures_pooled"] > 0
    assert res["missing_model"]["g0a"]["gqa"] == "not merged" and not res["missing_model"]["g0b_powered"]
