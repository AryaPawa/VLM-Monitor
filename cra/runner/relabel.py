"""Score saved answers again with the current rules of cra.data.tasks, without running a model.

Until 1 Jan 2027 `_number` did not read a fraction. 314 of the 2,000 answerability questions (PlotQA) store the true
answer as one ("444/25" for 17.76), so every answer to them was marked wrong, although the registered rule is a 5%
numeric tolerance. The answers themselves are saved, so the labels can be corrected on a CPU:

    python -m cra.runner.relabel --results-dir <results>/exp1            # only counts what would change
    python -m cra.runner.relabel --results-dir <results>/exp1 --write    # changes records.jsonl, keeps the old file

Run it once on the results of G0 and of Exp 1, then run the analyses again. A second run changes nothing. Merging a
cell again brings the old labels back: then relabel it again. Hidden states (arrays.npz) hold no labels.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from cra.data.tasks import Item, score_answer

LABELS = ("correct", "failure", "failure_type", "silent_failure")
BACKUP = "records_before_relabel.jsonl"


def rescore(r: dict) -> dict:
    """The record with the labels that run_cells would give this answer today."""
    item = Item(r["item_id"], r["task"], "", r["question"], r["gold"], r["answerable"], r["cluster_id"])
    sc = score_answer(item, r["pred"], r["task"] == "answerability")  # the only prompt that offers "unanswerable"
    return r | {"correct": bool(sc.correct), "failure": int(sc.failure), "failure_type": sc.failure_type,
                "silent_failure": int(sc.failure and sc.failure_type != "abst")}


def relabel_cell(merged: Path, write: bool) -> Counter:
    """Changes of one cell as {(task, old failure type, new failure type): count}."""
    path = merged / "records.jsonl"
    with open(path, encoding="utf-8") as f:
        old = [json.loads(line) for line in f if line.strip()]
    new = [r if r.get("error") else rescore(r) for r in old]
    changes = Counter((a["task"], a["failure_type"], b["failure_type"]) for a, b in zip(old, new, strict=True)
                      if not a.get("error") and any(a.get(k, b[k]) != b[k] for k in LABELS))
    unexpected = {c: n for c, n in changes.items() if c != ("answerability", "wrong", "none")}
    if unexpected:  # the fix can only turn a wrong number into a right one: anything else means other rules or files
        raise ValueError(f"{path}: unexpected label changes {unexpected}")
    if write and changes:
        if not (merged / BACKUP).exists():
            (merged / BACKUP).write_bytes(path.read_bytes())
        tmp = merged / "records.tmp.jsonl"
        with open(tmp, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in new)
        tmp.replace(path)
        if (merged / "summary.json").exists():
            s, ok = json.loads((merged / "summary.json").read_text(encoding="utf-8")), [r for r in new if not r.get("error")]
            s |= {"accuracy": float(np.mean([r["correct"] for r in ok])), "n_failures": sum(r["failure"] for r in ok),
                  "n_relabelled": sum(changes.values())}
            (merged / "summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    return changes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True, help="results of one experiment, e.g. results/exp1")
    ap.add_argument("--write", action="store_true", help="change the files (default: only count)")
    args = ap.parse_args()
    cells = sorted(Path(args.results_dir).glob("*/*/merged/records.jsonl"))
    if not cells:
        sys.exit(f"no <model>/<cell>/merged/records.jsonl under {args.results_dir}")
    total = 0
    for p in cells:
        n = sum(relabel_cell(p.parent, args.write).values())
        total += n
        if n:
            print(f"{p.parts[-4]}/{p.parts[-3]}: {n} answers were marked wrong and are right")
    print(f"{total} labels in {len(cells)} cells {'changed' if args.write else 'would change (nothing written; add --write)'}")


if __name__ == "__main__":
    main()
