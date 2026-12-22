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
    # Windows: fsync (_commit) needs a handle opened for writing; POSIX accepts a read-only one
    fd = os.open(path, os.O_RDWR if os.name == "nt" else os.O_RDONLY)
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
        """Committed chunk tags, sorted by name (tags start with a timestamp).

        "chunk-*.jsonl" also matches another writer's in-flight "chunk-<tag>.tmp.jsonl"
        (whose ".tmp.npz" partner exists for a moment), which may be half written: skip those."""
        out = []
        for p in sorted(self.chunk_dir.glob("chunk-*.jsonl")):
            if ".tmp" in p.name:
                continue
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

    def cleanup_tmp(self, shard: int | None = None, min_age_s: float = 0.0) -> int:
        """Remove files left by a KILLED writer. Returns the number removed.

        Shards of one cell run concurrently (one SLURM job per GPU), so a shard must only touch
        its own files: another shard's ".tmp" files are in flight, and its ".npz" without a
        ".jsonl" is the normal state between its two renames. Deleting them crashed LLaVA G0
        shard 2 on 15 Dec (FileNotFoundError in _fsync_file) and can silently drop a chunk.
        With `shard` given, only files tagged "-sNN-" for that shard are removed (a rerun of the
        same shard index is the only writer that can own them). shard=None removes everything
        and is only safe when no other writer can be running on this cell.
        min_age_s > 0 also spares files modified in the last min_age_s seconds, in case a second
        job with the same shard index is still writing (a leftover file is harmless: it is never
        counted as committed)."""
        tag = None if shard is None else f"-s{int(shard):02d}-"
        now = time.time()

        def mine(p: Path) -> bool:
            if tag is not None and tag not in p.name:
                return False
            try:
                return now - p.stat().st_mtime >= min_age_s
            except FileNotFoundError:
                return False
        n = 0
        for p in self.chunk_dir.glob("*.tmp*"):
            if not mine(p):
                continue
            try:
                p.unlink()
                n += 1
            except FileNotFoundError:
                pass
        # an .npz without its .jsonl is an uncommitted chunk of a killed writer: remove it as well
        for p in self.chunk_dir.glob("chunk-*.npz"):
            if ".tmp" in p.name or not mine(p):
                continue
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
