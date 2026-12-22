"""Merge committed chunks of every cell into one records.jsonl + arrays.npz per cell.

    python -m cra.runner.merge --exp configs/g0.yaml --model qwen25vl_7b [--allow-incomplete]

Rows are de-duplicated by item_id (first committed wins) and sorted by item_id, so the
output is identical however many shards or restarts produced it. A cell is "complete"
when every manifest item is present; incomplete cells fail unless --allow-incomplete.
A cell where more than 2% of items raised an error also fails: a smoke shard has too few items per
cell for the runner's own error check, so this is what stops a broken cell before the full run.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from cra.runner.run_cells import MAX_ERROR_RATE, cell_name, load_items
from cra.utils.chunkstore import ChunkStore, pack_ragged, unpack_ragged
from cra.utils.config import load_paths, load_yaml
from cra.utils.logging import log
from cra.utils.seeding import stable_int

RAGGED = ("attn", "resid", "cov", "kept")
DENSE = ("hid_last", "hid_ans", "hid_vis", "ok")


def merge_cell(cell_dir: Path, expected_ids: list[str] | None, num_shards: int | None = None) -> dict:
    store = ChunkStore(cell_dir)
    rows: dict[str, dict] = {}
    dense: dict[str, dict[str, np.ndarray]] = {k: {} for k in DENSE}
    ragged: dict[str, dict[str, np.ndarray]] = {k: {} for k in RAGGED}
    n_dup = 0
    for recs, arrays in store.iter_chunks():
        rg = {k: unpack_ragged(arrays[f"rg_{k}"], arrays[f"rg_{k}__off"]) for k in RAGGED}
        for i, r in enumerate(recs):
            iid = r["item_id"]
            if iid in rows:
                n_dup += 1
                continue
            rows[iid] = r
            for k in DENSE:
                dense[k][iid] = arrays[k][i]
            for k in RAGGED:
                ragged[k][iid] = rg[k][i]
    ids = sorted(rows)
    # An errored item is stored as zeros; when its whole chunk failed (e.g. a bad image alone in a shard's last
    # chunk) the writer could not know the hidden size and used width 1. Give such rows the cell's real shape.
    for k in DENSE:
        good = next((dense[k][i] for i in ids if not rows[i].get("error")), None)
        for i in ids:
            if good is not None and rows[i].get("error") and dense[k][i].shape != good.shape:
                dense[k][i] = np.zeros_like(good)
    missing = sorted(set(expected_ids or []) - set(ids))
    out_arrays = {k: np.stack([dense[k][i] for i in ids]) if ids else np.zeros(0) for k in DENSE}
    for k in RAGGED:
        flat, off = pack_ragged([ragged[k][i] for i in ids], ragged[k][ids[0]].dtype if ids else np.float16)
        out_arrays[f"rg_{k}"], out_arrays[f"rg_{k}__off"] = flat, off
    merged = cell_dir / "merged"
    merged.mkdir(exist_ok=True)
    tmp = merged / "arrays.tmp.npz"
    with open(tmp, "wb") as f:
        np.savez(f, item_ids=np.array(ids), **out_arrays)
    tmp.replace(merged / "arrays.npz")
    with open(merged / "records.tmp.jsonl", "w", encoding="utf-8") as f:
        for i in ids:
            f.write(json.dumps(rows[i], ensure_ascii=False) + "\n")
    (merged / "records.tmp.jsonl").replace(merged / "records.jsonl")
    ok = [r for r in rows.values() if not r.get("error")]
    summary = {
        "cell": cell_dir.name, "n_rows": len(ids), "n_errors": len(ids) - len(ok), "n_duplicates_skipped": n_dup,
        "n_missing": len(missing), "missing_examples": missing[:5],
        # which `--shard i` (of --num-shards) owns the missing items: rerun exactly those jobs
        "missing_by_shard": ({str(k): v for k, v in sorted(Counter(
            stable_int("shard", i) % num_shards for i in missing).items())} if num_shards and missing else {}),
        "accuracy": float(np.mean([r["correct"] for r in ok])) if ok else None,
        "n_failures": int(sum(r["failure"] for r in ok)),
    }
    (merged / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--allow-incomplete", action="store_true")
    ap.add_argument("--limit-per-cell", type=int, default=None)
    ap.add_argument("--num-shards", type=int, default=None,
                    help="shard count of the GPU jobs: missing items are then reported per owning shard")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--results-dir", default=None)
    args = ap.parse_args()
    exp = load_yaml(args.exp)
    paths = load_paths()
    data_dir = Path(args.data_dir) if args.data_dir else paths["data_dir"]
    results_dir = Path(args.results_dir) if args.results_dir else paths["results_dir"] / exp["name"]
    items_by_task = load_items(exp, data_dir)
    bad, broken = [], []
    for cell in exp["cells"]:
        if cell.get("models") and args.model not in cell["models"]:
            continue
        cdir = results_dir / args.model / cell_name(cell)
        if not cdir.exists():
            bad.append(cell_name(cell))
            log("cell_missing", cell=cell_name(cell))
            continue
        items = items_by_task[cell["task"]]
        if args.limit_per_cell is not None:
            items = items[: args.limit_per_cell]
        s = merge_cell(cdir, [it.item_id for it in items], args.num_shards)
        log("cell_merged", model=args.model, **s)
        if s["n_missing"] > 0:
            bad.append(cell_name(cell))
        if s["n_errors"] > MAX_ERROR_RATE * max(s["n_rows"], 1):
            broken.append(f"{cell_name(cell)} ({s['n_errors']}/{s['n_rows']})")
    if broken:
        raise SystemExit(f"cells with item errors for {args.model}: {broken}. See the item_error lines in the shard "
                         "logs. Errored items count as done: after fixing the cause, delete those cell folders and rerun")
    if bad and not args.allow_incomplete:
        raise SystemExit(f"incomplete cells for {args.model}: {bad} (rerun the GPU job; it resumes)")


if __name__ == "__main__":
    main()
