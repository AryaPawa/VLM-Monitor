"""G0 power check from merged records only (labels and kept fractions, never a monitor score).

    python -m cra.analysis.g0_power --exp configs/g0.yaml --models llava15_7b qwen3vl_8b

Counts what the pre-registered G0 rules need, on the MAIN split (dev clusters removed, same
seeded split as cra.analysis.g0):
  G0a : failures at full budget, vs min_failures_per_model
  G0b : removed-evidence POPE items (obj_kept_frac <= removed_evidence_max_kept_frac) and their
        failures per operator and pooled, vs p0b_min_failures
Safe to run before the pre-registration is committed: it reads no monitor output, so it cannot
leak which monitor wins. Models whose cells are not merged yet are reported as such.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cra.analysis.crossfit import dev_mask
from cra.runner.run_cells import cell_name
from cra.utils.config import load_paths, load_yaml


def _records(path: Path) -> list[dict] | None:
    if not path.exists():
        return None
    return [r for r in (json.loads(l) for l in open(path, encoding="utf-8") if l.strip()) if not r.get("error")]


def model_power(results_dir: Path, model: str, exp: dict, pre: dict) -> dict:
    seed, frac = int(pre["seed"]), float(pre["dev_fraction"])
    thr, bud = float(pre["removed_evidence_max_kept_frac"]), float(pre["g0b_budget"])
    out: dict = {"model": model, "g0a": {}, "g0b": {}}
    n_fail_a = 0
    for c in exp["cells"]:
        recs = _records(results_dir / model / cell_name(c) / "merged" / "records.jsonl")
        is_a = c["operator"] == "identity" and float(c["budget"]) == 1.0
        is_b = (abs(float(c["budget"]) - bud) < 1e-9 and c["operator"] in pre["g0b_operators"]
                and c["task"] == "pope_adv")  # removed evidence is defined on POPE object masks only
        if not (is_a or is_b):
            continue
        if recs is None:
            if is_a:
                out["g0a"][c["task"]] = "not merged"
            else:
                out["g0b"].setdefault(c["operator"], {})[c["task"]] = "not merged"
            continue
        main = ~dev_mask([r["cluster_id"] for r in recs], frac, seed)
        rm = [r for r, m in zip(recs, main, strict=True) if m]
        if is_a:
            f = int(sum(r["failure"] for r in rm))
            n_fail_a += f
            out["g0a"][c["task"]] = {"items_main": len(rm), "failures_main": f}
        else:
            kept = np.array([np.nan if r.get("obj_kept_frac") is None else r["obj_kept_frac"] for r in rm], float)
            rem = ~np.isnan(kept) & (kept <= thr)
            y = np.array([r["failure"] for r in rm], int)
            out["g0b"].setdefault(c["operator"], {})[c["task"]] = {
                "items_main": len(rm), "with_object_mask": int((~np.isnan(kept)).sum()),
                "removed_evidence_items": int(rem.sum()), "removed_evidence_failures": int(y[rem].sum()),
                "removed_evidence_successes": int((1 - y[rem]).sum())}
    out["g0a_failures_main_total"] = n_fail_a
    out["min_failures_per_model"] = int(pre["min_failures_per_model"])
    out["g0a_powered"] = n_fail_a >= int(pre["min_failures_per_model"])
    pooled = sum(v["removed_evidence_failures"] for op in out["g0b"].values() for v in op.values()
                 if isinstance(v, dict))
    out["g0b_removed_evidence_failures_pooled"] = int(pooled)
    out["p0b_min_failures"] = int(pre["p0b_min_failures"])
    out["g0b_powered"] = pooled >= int(pre["p0b_min_failures"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="configs/g0.yaml")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--prereg", default="prereg/G0_thresholds.yaml")
    ap.add_argument("--results-dir", default=None)
    args = ap.parse_args()
    exp, pre = load_yaml(args.exp), load_yaml(args.prereg)
    results_dir = Path(args.results_dir) if args.results_dir else load_paths()["results_dir"] / exp["name"]
    res = {m: model_power(results_dir, m, exp, pre) for m in args.models}
    print(json.dumps(res, indent=2))
    out = results_dir / "analysis" / "g0_power.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
