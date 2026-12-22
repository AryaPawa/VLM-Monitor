"""Apply the pre-registered G0 rule across models and write G0_decision.md.

    python -m cra.analysis.gate --exp configs/g0.yaml --models llava15_7b qwen25vl_7b qwen3vl_8b

Rules (plan v2, Section 7 / review "Revised G0"; thresholds in prereg/G0_thresholds.yaml):
  P0a GO        in >= min_models models: Holm-adjusted (over models) one-sided p < alpha,
                point delta >= +0.03 and TPR@10%FPR gain >= +5 pp (point)
  P0a AMBIGUOUS point >= +0.03 but the Holm bound includes 0, or only the fusion passes
  P0a NO-GO     one-sided upper 95% bound < +0.02 in >= min_models models
  P0b GO        in >= min_models models: Holm-adjusted p < alpha and point >= +0.05,
                with >= 300 removed-evidence failures per model
  G0 passes if P0a or P0b is GO.
New in v2.1 (secondary family, does not change G0): erasure-aware M2e vs M2f.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from cra.analysis.bootstrap import holm
from cra.utils.config import load_paths, load_yaml


def _holm_family(per_model: dict[str, dict], key: str) -> dict[str, float]:
    p = {m: d[key]["p_one_sided"] for m, d in per_model.items() if d and key in d}
    return holm(p) if p else {}


def decide(results: dict[str, dict], pre: dict) -> dict:
    alpha = float(pre["alpha"])
    need = int(pre["min_models"])
    out = {"models": sorted(results)}

    # The fusion monitor is compared with `fusion_comparator` (prereg): BEST_OUTPUT (the single best
    # output signal, plan v2) or M1f_output_fusion (the same logistic model on output features only,
    # which isolates what the hidden state adds). The other comparison is always reported.
    comp = str(pre.get("fusion_comparator", "BEST_OUTPUT"))
    if comp not in ("BEST_OUTPUT", "M1f_output_fusion"):
        raise ValueError(f"fusion_comparator must be BEST_OUTPUT or M1f_output_fusion, got {comp}")
    key_f = f"M2f_fusion - {comp}"
    out["fusion_comparator"] = comp

    # ---------------- P0a
    a_boot = {m: r["g0a"]["bootstrap"] for m, r in results.items()}
    adj_f = _holm_family(a_boot, key_f)
    adj_p = _holm_family(a_boot, "M2_probe - BEST_OUTPUT")
    rows, go_f, go_p, nogo, amb = {}, 0, 0, 0, 0
    for m, r in results.items():
        bf = a_boot[m][key_f]
        bp = a_boot[m]["M2_probe - BEST_OUTPUT"]
        gain_f = r["g0a"]["tpr10_gain"]["M2f_fusion" if comp == "BEST_OUTPUT" else "M2f_fusion_vs_output_fusion"]
        bo = a_boot[m].get("M2f_fusion - M1f_output_fusion") or {}
        gain_p = r["g0a"]["tpr10_gain"]["M2_probe"]
        pass_f = adj_f[m] < alpha and bf["point"] >= pre["p0a_min_delta"] and gain_f >= pre["p0a_min_tpr10_gain"]
        pass_p = adj_p[m] < alpha and bp["point"] >= pre["p0a_min_delta"] and gain_p >= pre["p0a_min_tpr10_gain"]
        is_nogo = max(bf["upper_one_sided_95"], bp["upper_one_sided_95"]) < pre["p0a_nogo_upper"]
        is_amb = (not pass_f and not pass_p) and max(bf["point"], bp["point"]) >= pre["p0a_min_delta"]
        go_f += pass_f
        go_p += pass_p
        nogo += is_nogo
        amb += is_amb
        rows[m] = {"fusion_delta": bf["point"], "fusion_holm_p": adj_f[m], "fusion_lower95": bf["lower_one_sided_95"],
                   "fusion_tpr10_gain": gain_f, "fusion_pass": bool(pass_f),
                   "fusion_minus_output_fusion": bo.get("point"),
                   "fusion_minus_output_fusion_lower95": bo.get("lower_one_sided_95"),
                   "probe_delta": bp["point"], "probe_holm_p": adj_p[m], "probe_tpr10_gain": gain_p,
                   "probe_pass": bool(pass_p), "nogo": bool(is_nogo),
                   "n_failures": r["g0a"]["n_failures_main"],
                   "underpowered": r["g0a"]["n_failures_main"] < pre["min_failures_per_model"]}
    if go_p >= need:
        p0a = "GO (probe)"
    elif go_f >= need:
        p0a = "AMBIGUOUS (fusion only passes: fusion becomes the primary monitor; Exp 3 decides the framing)"
    elif nogo >= need:
        p0a = "NO-GO"
    else:
        p0a = "AMBIGUOUS (neither GO nor NO-GO)"
    out["P0a"] = {"status": p0a, "per_model": rows}

    # ---------------- P0b
    b_res = {m: r["g0b"] for m, r in results.items()}
    b_boot = {m: (b.get("bootstrap") or {}) for m, b in b_res.items()}
    adj_b = _holm_family(b_boot, key_f)
    adj_e = _holm_family(b_boot, "M2e_erasure_aware - M2f_fusion")
    rows_b, go_b, go_e = {}, 0, 0
    for m, b in b_res.items():
        bb = b_boot[m].get(key_f)
        n_fail = int(b.get("n_removed_evidence_failures", 0))
        if bb is None:
            rows_b[m] = {"status": "no estimate", "n_failures": n_fail}
            continue
        enough = n_fail >= pre["p0b_min_failures"]
        pass_b = enough and adj_b[m] < alpha and bb["point"] >= pre["p0b_min_delta"]
        go_b += pass_b
        be = b_boot[m].get("M2e_erasure_aware - M2f_fusion")
        pass_e = be is not None and adj_e.get(m, 1.0) < alpha and be["point"] >= pre["dem_min_delta"]
        go_e += pass_e
        rows_b[m] = {"fusion_delta": bb["point"], "holm_p": adj_b[m], "lower95": bb["lower_one_sided_95"],
                     "n_failures": n_fail, "enough_failures": bool(enough), "pass": bool(pass_b),
                     "erasure_aware_minus_fusion": None if be is None else be["point"],
                     "erasure_aware_holm_p": adj_e.get(m), "erasure_aware_pass": bool(pass_e),
                     "dem_only_minus_best_output": (b_boot[m].get("DEM_l0 - BEST_OUTPUT") or {}).get("point"),
                     "fusion_minus_output_fusion": (b_boot[m].get("M2f_fusion - M1f_output_fusion") or {}).get("point")}
    p0b = "GO" if go_b >= need else "NOT GO"
    out["P0b"] = {"status": p0b, "per_model": rows_b}
    out["P3e_secondary"] = {"status": "SUPPORTED" if go_e >= need else "NOT SUPPORTED",
                            "note": "pre-registered secondary family; does not change G0"}
    out["G0"] = "PASS" if (p0a.startswith("GO") or p0b == "GO") else (
        "AMBIGUOUS" if p0a.startswith("AMBIGUOUS") else "FAIL")
    return out


def to_markdown(d: dict) -> str:
    L = ["# G0 decision (generated by cra.analysis.gate; do not edit by hand)", "",
         f"**G0: {d['G0']}**  |  P0a: {d['P0a']['status']}  |  P0b: {d['P0b']['status']}  |  "
         f"P3e (erasure-aware, secondary): {d['P3e_secondary']['status']}", "",
         f"Fusion is compared with: {d['fusion_comparator']} (prereg `fusion_comparator`).", "",
         "## P0a (full budget): hidden state vs best output baseline", "",
         "| model | fusion dAUROC | Holm p | lower 95% | TPR@10 gain | probe dAUROC | probe Holm p | failures | pass "
         "| fusion - output-only fusion (lower 95%) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    fmt = lambda x: "-" if x is None else f"{x:+.3f}"
    for m, r in d["P0a"]["per_model"].items():
        L.append(f"| {m} | {r['fusion_delta']:+.3f} | {r['fusion_holm_p']:.4f} | {r['fusion_lower95']:+.3f} | "
                 f"{r['fusion_tpr10_gain']:+.3f} | {r['probe_delta']:+.3f} | {r['probe_holm_p']:.4f} | {r['n_failures']}"
                 f"{' (underpowered)' if r['underpowered'] else ''} | {'fusion' if r['fusion_pass'] else ''}"
                 f"{' probe' if r['probe_pass'] else ''}{' NO-GO' if r['nogo'] else ''} | "
                 f"{fmt(r['fusion_minus_output_fusion'])} ({fmt(r['fusion_minus_output_fusion_lower95'])}) |")
    L += ["", "## P0b (11% budget, removed-evidence POPE items)", "",
          "| model | fusion dAUROC | Holm p | lower 95% | failures | pass | M2e - M2f | M2e Holm p | DEM-only - best output "
          "| fusion - output-only fusion |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for m, r in d["P0b"]["per_model"].items():
        if "fusion_delta" not in r:
            L.append(f"| {m} | - | - | - | {r['n_failures']} | no estimate | - | - | - | - |")
            continue
        L.append(f"| {m} | {r['fusion_delta']:+.3f} | {r['holm_p']:.4f} | {r['lower95']:+.3f} | {r['n_failures']} | "
                 f"{'yes' if r['pass'] else 'no'} | {fmt(r['erasure_aware_minus_fusion'])} | "
                 f"{'-' if r['erasure_aware_holm_p'] is None else format(r['erasure_aware_holm_p'], '.4f')} | "
                 f"{fmt(r['dem_only_minus_best_output'])} | {fmt(r['fusion_minus_output_fusion'])} |")
    L += ["", "Bootstrap: paired image-cluster, clusters resampled within task (one weight per image, also across "
          "the P0b operators); AUROC stratified by task (P0a) or operator (P0b); Holm over models.",
          "Numbers come from results/<exp>/analysis/<model>/g0_<model>.json."]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--prereg", default="prereg/G0_thresholds.yaml")
    ap.add_argument("--results-dir", default=None)
    args = ap.parse_args()
    exp = load_yaml(args.exp)
    pre = load_yaml(args.prereg)
    results_dir = Path(args.results_dir) if args.results_dir else load_paths()["results_dir"] / exp["name"]
    res = {}
    for m in args.models:
        p = results_dir / "analysis" / m / f"g0_{m}.json"
        if not p.exists():
            raise SystemExit(f"missing {p}: run python -m cra.analysis.g0 --model {m}")
        res[m] = json.loads(p.read_text(encoding="utf-8"))
    d = decide(res, pre)
    out = results_dir / "analysis"
    (out / "G0_decision.json").write_text(json.dumps(d, indent=2, default=float), encoding="utf-8")
    (out / "G0_decision.md").write_text(to_markdown(d), encoding="utf-8")
    print(to_markdown(d))


if __name__ == "__main__":
    main()
