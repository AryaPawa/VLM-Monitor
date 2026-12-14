"""Crash-safe, resumable storage of per-item results.

Each work cell (model x task x compression config) owns a directory:

    <cell_dir>/chunks/chunk-<tag>.npz     arrays for the items of one chunk
    <cell_dir>/chunks/chunk-<tag>.jsonl   one JSON record per item (the commit marker)

A chunk is committed only when its .jsonl exists; the .npz is always renamed into place
first, and both are written to temporary names and fsync'ed before the atomic rename.
A job that is killed mid-chunk therefore loses at most one chunk of work, and a rerun
skips every item that appears in a committed chunk, whatever shard count wrote it.
"""
from __future__ import annotations

import json
import os
import secrets
import time
from pathlib import Path
from typing import Iterable

import numpy as np

RAGGED_PREFIX = "rg_"  # ragged arrays: rg_<name> (flat values) and rg_<name>__off (offsets)


def _fsync_file(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def pack_ragged(arrays: list[np.ndarray], dtype) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate a list of arrays (any shape, flattened) and return (flat, offsets)."""
    offsets = np.zeros(len(arrays) + 1, dtype=np.int64)
    for i, a in enumerate(arrays):
        offsets[i + 1] = offsets[i] + int(np.asarray(a).size)
    if offsets[-1] == 0:
        flat = np.zeros(0, dtype=dtype)
    else:
        flat = np.concatenate([np.asarray(a, dtype=dtype).reshape(-1) for a in arrays])
    return flat, offsets


def unpack_ragged(flat: np.ndarray, offsets: np.ndarray) -> list[np.ndarray]:
    return [flat[offsets[i] : offsets[i + 1]] for i in range(len(offsets) - 1)]


class ChunkStore:
    def __init__(self, cell_dir: str | Path):
        self.cell_dir = Path(cell_dir)
        self.chunk_dir = self.cell_dir / "chunks"
        self.chunk_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ reading
    def committed_chunks(self) -> list[Path]:
        """Committed chunk tags, sorted by name (tags start with a timestamp)."""
        out = []
        for p in sorted(self.chunk_dir.glob("chunk-*.jsonl")):
            if p.with_suffix(".npz").exists():
                out.append(p)
        return out

    def done_ids(self) -> set[str]:
        done: set[str] = set()
        for p in self.committed_chunks():
            for rec in self._read_jsonl(p):
                done.add(rec["item_id"])
        return done

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict]:
        out = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
        return out

    def iter_chunks(self) -> Iterable[tuple[list[dict], dict[str, np.ndarray]]]:
        for p in self.committed_chunks():
            recs = self._read_jsonl(p)
            with np.load(p.with_suffix(".npz"), allow_pickle=False) as z:
                arrays = {k: z[k] for k in z.files}
            yield recs, arrays

    def cleanup_tmp(self) -> int:
        """Remove temporary files left by a killed writer. Returns the number removed."""
        n = 0
        for p in self.chunk_dir.glob("*.tmp*"):
            try:
                p.unlink()
                n += 1
            except FileNotFoundError:
                pass
        # an .npz without its .jsonl is an uncommitted chunk: remove it as well
        for p in self.chunk_dir.glob("chunk-*.npz"):
            if not p.with_suffix(".jsonl").exists():
                p.unlink(missing_ok=True)
                n += 1
        return n

    # ------------------------------------------------------------------ writing
    def write_chunk(self, records: list[dict], arrays: dict[str, np.ndarray], shard: int) -> Path:
        if not records:
            raise ValueError("refusing to write an empty chunk")
        ids = [r["item_id"] for r in records]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate item_id inside one chunk")
        for k, a in arrays.items():
            if not k.startswith(RAGGED_PREFIX) and a.shape[:1] != (len(records),):
                raise ValueError(f"array {k} has leading dim {a.shape[:1]}, expected {len(records)}")
        tag = f"{time.time_ns():020d}-s{shard:02d}-{secrets.token_hex(4)}"
        npz_final = self.chunk_dir / f"chunk-{tag}.npz"
        jsonl_final = self.chunk_dir / f"chunk-{tag}.jsonl"
        npz_tmp = self.chunk_dir / f"chunk-{tag}.tmp.npz"
        jsonl_tmp = self.chunk_dir / f"chunk-{tag}.tmp.jsonl"

        with open(npz_tmp, "wb") as f:
            np.savez(f, **arrays)
        _fsync_file(npz_tmp)
        with open(jsonl_tmp, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False, allow_nan=True) + "\n")
        _fsync_file(jsonl_tmp)
        os.replace(npz_tmp, npz_final)
        os.replace(jsonl_tmp, jsonl_final)  # commit point
        return jsonl_final
