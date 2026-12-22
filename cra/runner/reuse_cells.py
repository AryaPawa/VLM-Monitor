"""Reuse committed G0 chunks in a later experiment instead of recomputing them on the GPU.

    python -m cra.runner.reuse_cells --src configs/g0.yaml --dst configs/exp1.yaml --model qwen3vl_8b

Exp 1 contains every G0 cell (full budget on the three G0 tasks; pooling, FastV and random at 11%).
Those cells are computed identically in both experiments: same manifests, prompts, decoding,
captured layers and FastV layer, and the random operator's choice depends only on the item. Copying
them saves 12 of each model's Exp 1 cells.

A cell is reused only if the two experiments agree on everything that changes its output:
  task, operator, budget, the task's abstain option and max_new_tokens, the captured hidden and
  attention layers, fastv_K and the seed. Any difference -> the cell is left for the GPU job.
A destination cell that holds chunks a GPU job wrote is left alone; rerunning this command after
an interruption copies only the chunks still missing.

Arrays are hard-linked (copied if the filesystem refuses). Records are rewritten with the fields
that later code added and that are pure functions of the record (silent_failure, soft_acc,
obj_tokens_left), so reused and recomputed cells read the same. The chunk-store commit protocol is
kept: arrays first, then the records file, which is the commit marker.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from pathlib import Path

from cra.runner.run_cells import cell_name
from cra.utils.chunkstore import ChunkStore, _fsync_file
from cra.utils.config import load_paths, load_yaml
from cra.utils.logging import log


def _key(cell: dict) -> tuple[str, str, int]:
    return cell["task"], cell["operator"], int(round(float(cell["budget"]) * 1000))


def cell_settings(exp: dict, cell: dict) -> dict:
    """Everything outside the code that determines what a cell's GPU job writes."""
    t = cell["task"]
    return {
        "key": _key(cell),
        "abstain": bool(exp["abstain_option"][t]),
        "max_new_tokens": int(exp["generation"]["max_new_tokens"][t]),
        "hidden_layers_frac": [float(x) for x in exp["capture"]["hidden_layers_frac"]],
        "attn_layers": [str(x) for x in exp["capture"]["attn_layers"]],
        "fastv_K": int(exp.get("fastv_K", 2)),
        "seed": int(exp["seed"]),
    }


def reusable_cells(src: dict, dst: dict, model: str | None = None) -> list[tuple[dict, dict]]:
    """(src cell, dst cell) pairs whose outputs are identical; dst cells with extras need src extras."""
    by_key = {_key(c): c for c in src["cells"]}
    pairs = []
    for c in dst["cells"]:
        if model is not None and c.get("models") and model not in c["models"]:
            continue
        s = by_key.get(_key(c))
        if s is None or (model is not None and s.get("models") and model not in s["models"]):
            continue
        if cell_settings(src, s) != cell_settings(dst, c):
            continue
        if c.get("extras") and not s.get("extras"):
            continue
        pairs.append((s, c))
    return pairs


def derived_fields(rec: dict) -> dict:
    """Fields added after G0 that follow from the record alone (see run_cells.Worker.process)."""
    if rec.get("error"):
        return rec
    out = dict(rec)
    out.setdefault("silent_failure", int(bool(rec["failure"]) and rec.get("failure_type") != "abst"))
    out.setdefault("soft_acc", None)
    out.setdefault("op_ms", float("nan"))  # G0 did not time the operator on its own
    if "obj_tokens_left" not in out:
        k, a = rec.get("obj_kept_frac"), rec.get("obj_area_tokens")
        ok = isinstance(k, (int, float)) and isinstance(a, (int, float)) and math.isfinite(k) and math.isfinite(a)
        out["obj_tokens_left"] = k * a if ok else float("nan")
    return out


def _link_or_copy(src: Path, dst: Path) -> None:
    tmp = dst.with_name(dst.name.replace(".npz", ".tmp.npz"))
    try:
        os.link(src, tmp)
    except OSError:
        shutil.copy2(src, tmp)
        _fsync_file(tmp)
    os.replace(tmp, dst)


def copy_cell(src_dir: Path, dst_dir: Path) -> dict:
    src, dst = ChunkStore(src_dir), ChunkStore(dst_dir)
    chunks = src.committed_chunks()
    if not chunks:
        return {"status": "skipped_source_empty", "chunks": 0, "items": 0}
    have = {p.name for p in dst.committed_chunks()}
    if have - {p.name for p in chunks}:  # chunks a GPU job wrote: never mix sources inside a cell
        return {"status": "skipped_destination_has_other_chunks", "chunks": 0, "items": 0}
    n_items = 0
    for p in chunks:
        if p.name in have:  # copied by an earlier, interrupted run of this command
            continue
        recs = [derived_fields(r) for r in ChunkStore._read_jsonl(p)]
        _link_or_copy(p.with_suffix(".npz"), dst.chunk_dir / p.with_suffix(".npz").name)
        tmp = dst.chunk_dir / p.name.replace(".jsonl", ".tmp.jsonl")
        with open(tmp, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False, allow_nan=True) + "\n")
        _fsync_file(tmp)
        os.replace(tmp, dst.chunk_dir / p.name)  # commit point
        n_items += len(recs)
    return {"status": "reused", "chunks": len(chunks) - len(have), "items": n_items}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="experiment whose committed chunks are reused (e.g. configs/g0.yaml)")
    ap.add_argument("--dst", required=True, help="experiment that receives them (e.g. configs/exp1.yaml)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--src-results-dir", default=None)
    ap.add_argument("--dst-results-dir", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    src, dst = load_yaml(args.src), load_yaml(args.dst)
    root = load_paths()["results_dir"]
    src_dir = Path(args.src_results_dir) if args.src_results_dir else root / src["name"]
    dst_dir = Path(args.dst_results_dir) if args.dst_results_dir else root / dst["name"]
    pairs = reusable_cells(src, dst, args.model)
    log("reuse_plan", model=args.model, src=src["name"], dst=dst["name"], n_cells=len(pairs),
        cells=[cell_name(c) for _, c in pairs])
    if args.dry_run:
        return
    for s, c in pairs:
        res = copy_cell(src_dir / args.model / cell_name(s), dst_dir / args.model / cell_name(c))
        log("cell_reused", model=args.model, cell=cell_name(c), **res)


if __name__ == "__main__":
    main()
