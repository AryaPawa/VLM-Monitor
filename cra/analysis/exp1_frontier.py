"""Exp 1 frontier tables: accuracy and failure mix per configuration (labels only, CPU, minutes).

    python -m cra.analysis.exp1_frontier --exp configs/exp1.yaml
    python -m cra.analysis.exp1_frontier --exp configs/exp1.yaml --results-dir path/to/results/exp1

Reads only `<results>/<model>/<cell>/merged/records.jsonl` (small text files), never the hidden-state
arrays, so it runs on a laptop once those files are copied back from the cluster. It scores no monitor
and no confidence baseline. Writes `<results>/analysis/exp1_frontier.csv` and `exp1_frontier.md`.

Per model, task and configuration:
  n, accuracy % with a Wilson 95% interval, mean TextVQA VQA accuracy (soft_acc)
  token_frac      visual tokens the LLM sees / tokens of the same image at full budget (from the full-budget
                  cell, item by item). For `resolution` the full-budget cell is the only correct denominator:
                  the record's own n_vis_full is the token count of the already reduced image.
  abstain %, silent failure % (failures that are not an "unanswerable" answer)
  new_fail %      of the items correct at full budget, % that fail here (compression-caused failures)
  fixed %         of the items wrong at full budget, % that are correct here
  yes_acc / no_acc  POPE accuracy on gold "yes" and gold "no" items
  miss_0_tokens % POPE gold-"yes" items with no object token left: % answered "no" (or not "yes")
  encode / op / prefill ms  medians. The cache jobs share nodes, so these are rough; the latency claims of
                  the paper need the dedicated timing subset.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from cra.runner.exp0_report import wilson
from cra.runner.reuse_cells import derived_fields
from cra.runner.run_cells import cell_name
from cra.utils.config import load_paths, load_yaml

COLUMNS = ["model", "task", "operator", "budget", "cell", "n", "acc", "acc_lo", "acc_hi", "soft_acc", "token_frac",
           "abstain", "silent_failure", "new_fail", "fixed", "yes_acc", "no_acc", "miss_0_tokens",
           "encode_ms", "op_ms", "prefill_ms"]


def read_records(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    # G0 records predate silent_failure and op_ms: derive them, never count a missing field as 0
    return [derived_fields(r) for r in recs if not r.get("error")]


def _pct(k: int, n: int) -> float:
    return 100.0 * k / n if n else float("nan")


def _median(xs) -> float:
    xs = [float(x) for x in xs if x is not None and math.isfinite(float(x))]
    return statistics.median(xs) if xs else float("nan")


def cell_row(recs: list[dict], full: dict[str, dict] | None) -> dict:
    n = len(recs)
    k = sum(bool(r["correct"]) for r in recs)
    lo, hi = wilson(k, n)
    row = {"n": n, "acc": _pct(k, n), "acc_lo": 100 * lo, "acc_hi": 100 * hi,
           "abstain": _pct(sum(bool(r.get("abstained")) for r in recs), n),
           "silent_failure": _pct(sum(int(r["silent_failure"]) for r in recs), n),
           "encode_ms": _median(r.get("encode_ms") for r in recs), "op_ms": _median(r.get("op_ms") for r in recs),
           "prefill_ms": _median(r.get("prefill_ms") for r in recs)}
    soft = [r["soft_acc"] for r in recs if r.get("soft_acc") is not None]
    row["soft_acc"] = 100 * sum(soft) / len(soft) if soft else float("nan")
    if full:
        fr = [r["n_vis_kept"] / full[r["item_id"]]["n_vis_full"] for r in recs
              if r["item_id"] in full and full[r["item_id"]].get("n_vis_full")]
        row["token_frac"] = sum(fr) / len(fr) if fr else float("nan")
        both = [(full[r["item_id"]], r) for r in recs if r["item_id"] in full]
        ok_full = [b for a, b in both if a["correct"]]
        bad_full = [b for a, b in both if not a["correct"]]
        row["new_fail"] = _pct(sum(not b["correct"] for b in ok_full), len(ok_full))
        row["fixed"] = _pct(sum(bool(b["correct"]) for b in bad_full), len(bad_full))
    else:
        row["token_frac"] = row["new_fail"] = row["fixed"] = float("nan")
    if recs and recs[0]["task"] == "pope_adv":
        yes = [r for r in recs if str(r["gold"][0]).lower() == "yes"]
        no = [r for r in recs if str(r["gold"][0]).lower() == "no"]
        row["yes_acc"] = _pct(sum(bool(r["correct"]) for r in yes), len(yes))
        row["no_acc"] = _pct(sum(bool(r["correct"]) for r in no), len(no))
        zero = [r for r in yes if r.get("obj_tokens_left") is not None and math.isfinite(r["obj_tokens_left"])
                and r["obj_tokens_left"] == 0]
        row["miss_0_tokens"] = _pct(sum(not r["correct"] for r in zero), len(zero))
    else:
        row["yes_acc"] = row["no_acc"] = row["miss_0_tokens"] = float("nan")
    return row


def build(exp: dict, results_dir: Path, models: list[str]) -> list[dict]:
    rows = []
    for m in models:
        full_by_task: dict[str, dict[str, dict]] = {}
        for c in exp["cells"]:
            if c["operator"] == "identity" and float(c["budget"]) == 1.0:
                p = results_dir / m / cell_name(c) / "merged" / "records.jsonl"
                if p.exists():
                    full_by_task[c["task"]] = {r["item_id"]: r for r in read_records(p)}
        order = sorted(exp["cells"], key=lambda c: (c["task"], c["operator"] != "identity", c["operator"],
                                                    -float(c["budget"])))
        for c in order:
            if c.get("models") and m not in c["models"]:
                continue
            p = results_dir / m / cell_name(c) / "merged" / "records.jsonl"
            if not p.exists():
                continue
            recs = read_records(p)
            row = {"model": m, "task": c["task"], "operator": c["operator"], "budget": float(c["budget"]),
                   "cell": cell_name(c)}
            row.update(cell_row(recs, full_by_task.get(c["task"])))
            rows.append(row)
    return rows


def _f(x, nd=1) -> str:
    return "-" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def to_markdown(rows: list[dict]) -> str:
    out = ["# Exp 1 frontier (labels only)", "",
           "token % = visual tokens seen / tokens at full budget for the same image. new fail % = of the items "
           "correct at full budget, % wrong here. Times are medians from shared cache jobs (rough).", ""]
    for (m, t) in dict.fromkeys((r["model"], r["task"]) for r in rows):
        out += [f"## {m} / {t}", "",
                "| config | n | acc % [95% CI] | token % | abstain % | silent fail % | new fail % | fixed % | "
                "yes / no acc % | soft acc % | op ms | prefill ms |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            if (r["model"], r["task"]) != (m, t):
                continue
            yn = f"{_f(r['yes_acc'])} / {_f(r['no_acc'])}" if math.isfinite(r["yes_acc"]) else "-"
            out.append(f"| {r['operator']} {int(round(100 * r['budget']))}% | {r['n']} | {_f(r['acc'])} "
                       f"[{_f(r['acc_lo'])}, {_f(r['acc_hi'])}] | {_f(100 * r['token_frac'])} | {_f(r['abstain'])} | "
                       f"{_f(r['silent_failure'])} | {_f(r['new_fail'])} | {_f(r['fixed'])} | {yn} | "
                       f"{_f(r['soft_acc'])} | {_f(r['op_ms'])} | {_f(r['prefill_ms'])} |")
        out.append("")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="configs/exp1.yaml")
    ap.add_argument("--models", nargs="*", default=None, help="default: every model with merged cells")
    ap.add_argument("--results-dir", default=None)
    args = ap.parse_args()
    exp = load_yaml(args.exp)
    results_dir = Path(args.results_dir) if args.results_dir else load_paths()["results_dir"] / exp["name"]
    models = args.models or sorted(d.name for d in results_dir.iterdir()
                                   if d.is_dir() and d.name != "analysis" and any(d.glob("*/merged/records.jsonl")))
    rows = build(exp, results_dir, models)
    if not rows:
        raise SystemExit(f"no merged records under {results_dir}")
    out = results_dir / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "exp1_frontier.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    md = to_markdown(rows)
    (out / "exp1_frontier.md").write_text(md + "\n", encoding="utf-8")
    print(f"wrote {out / 'exp1_frontier.csv'} and exp1_frontier.md ({len(rows)} rows, models: {', '.join(models)})")


if __name__ == "__main__":
    main()
