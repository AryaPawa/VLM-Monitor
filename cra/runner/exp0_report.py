"""Accuracy report: accuracy per cell with Wilson 95% intervals vs published references.

    python -m cra.runner.exp0_report --exp configs/g0.yaml --models llava15_7b qwen25vl_7b qwen3vl_8b
    (any experiment config works, e.g. configs/exp1.yaml; TextVQA counts VQA accuracy >= 0.5 as correct)

Flags a full-budget accuracy that differs from its reference by more than max(2 pp, 2 SE).
(Plan v2 asked for "within 2 pp on 200 items"; at 200 items the SE is ~2.5 pp, so that test
cannot pass or fail reliably. We use the full G0 run, where the SE is ~0.7-0.9 pp.)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from cra.runner.run_cells import cell_name
from cra.utils.config import load_paths, load_yaml


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--models", nargs="+", required=True,
                    help="models to report; every other model with merged cells in the results dir is added, "
                         "so per-model merge jobs no longer overwrite each other's rows")
    ap.add_argument("--results-dir", default=None)
    args = ap.parse_args()
    exp = load_yaml(args.exp)
    refs = load_yaml("configs/reference_accuracy.yaml")
    results_dir = Path(args.results_dir) if args.results_dir else load_paths()["results_dir"] / exp["name"]
    models = list(dict.fromkeys(args.models))
    if results_dir.exists():
        for d in sorted(p for p in results_dir.iterdir() if p.is_dir() and p.name != "analysis"):
            if d.name not in models and any(d.glob("*/merged/records.jsonl")):
                models.append(d.name)
    lines = ["| model | cell | n | accuracy % | 95% CI | mean visual tokens kept | abstained % | failures wrong/unsup/abst "
             "| reference | flag |", "|---|---|---|---|---|---|---|---|---|---|"]
    for m in models:
        for c in exp["cells"]:
            if c.get("models") and m not in c["models"]:
                continue  # e.g. resolution cells exist for the Qwen models only
            rec_path = results_dir / m / cell_name(c) / "merged" / "records.jsonl"
            if not rec_path.exists():
                lines.append(f"| {m} | {cell_name(c)} | - | not merged | | | | | | |")
                continue
            recs = [json.loads(l) for l in open(rec_path, encoding="utf-8") if l.strip()]
            ok = [r for r in recs if not r.get("error")]
            n, k = len(ok), sum(r["correct"] for r in ok)
            lo, hi = wilson(k, n)
            toks = sum(r["n_vis_kept"] for r in ok) / max(n, 1)
            abst = 100 * sum(bool(r.get("abstained")) for r in ok) / max(n, 1)
            ft = {t: sum(r.get("failure_type") == t for r in ok) for t in ("wrong", "unsup", "abst")}
            ref = (refs.get(m, {}) or {}).get(c["task"], {}) if float(c["budget"]) == 1.0 else {}
            rv = ref.get("value") if ref else None
            flag = ""
            if rv is not None and n:
                se = math.sqrt((k / n) * (1 - k / n) / n) * 100
                if abs(100 * k / n - rv) > max(2.0, 2 * se):
                    flag = "CHECK"
            lines.append(f"| {m} | {cell_name(c)} | {n} | {100 * k / max(n, 1):.1f} | [{100 * lo:.1f}, {100 * hi:.1f}] | "
                         f"{toks:.0f} | {abst:.1f} | {ft['wrong']}/{ft['unsup']}/{ft['abst']} | {'-' if rv is None else rv} | {flag} |")
    out = results_dir / "analysis" / "exp0_accuracy.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
