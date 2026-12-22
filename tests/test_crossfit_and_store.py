import numpy as np
import pytest

from cra.analysis.crossfit import assign_folds, check_disjoint, dev_mask
from cra.utils.chunkstore import ChunkStore, pack_ragged, unpack_ragged


def test_folds_are_image_disjoint_and_balanced():
    rng = np.random.default_rng(0)
    clusters = np.array([f"img{i // 3}" for i in range(900)])
    y = rng.integers(0, 2, 900)
    strata = np.array(["pope", "gqa", "ans"])[np.arange(900) % 3]
    folds = assign_folds(clusters, y, strata, 5, 1)
    check_disjoint(clusters, folds)
    sizes = np.bincount(folds)
    assert sizes.min() > 0.7 * sizes.max()


def test_dev_mask_is_cluster_level_and_stable():
    clusters = np.array([f"c{i // 4}" for i in range(4000)])
    d1, d2 = dev_mask(clusters, 0.2, 7), dev_mask(clusters, 0.2, 7)
    assert (d1 == d2).all()
    for c in np.unique(clusters)[:50]:
        assert np.unique(d1[clusters == c]).size == 1
    assert 0.15 < d1.mean() < 0.25


def test_ragged_roundtrip():
    arrs = [np.arange(3), np.zeros(0), np.arange(5) * 2.0]
    flat, off = pack_ragged(arrs, np.float32)
    back = unpack_ragged(flat, off)
    assert [list(a) for a in back] == [list(np.asarray(a, np.float32)) for a in arrs]


def test_chunkstore_commit_resume_and_tmp_cleanup(tmp_path):
    st = ChunkStore(tmp_path / "cell")
    recs = [{"item_id": f"i{k}"} for k in range(3)]
    st.write_chunk(recs, {"x": np.zeros((3, 2))}, shard=0)
    # simulate a writer killed after the npz rename but before the jsonl commit
    (st.chunk_dir / "chunk-99999999999999999999-s01-dead.npz").write_bytes(b"partial")
    (st.chunk_dir / "chunk-x.tmp.jsonl").write_text("garbage", encoding="utf-8")
    assert st.done_ids() == {"i0", "i1", "i2"}
    removed = st.cleanup_tmp()
    assert removed == 2
    st.write_chunk([{"item_id": "i3"}], {"x": np.zeros((1, 2))}, shard=1)
    assert st.done_ids() == {"i0", "i1", "i2", "i3"}
    n = sum(len(r) for r, _ in st.iter_chunks())
    assert n == 4


def test_chunkstore_rejects_bad_chunks(tmp_path):
    st = ChunkStore(tmp_path / "c")
    with pytest.raises(ValueError):
        st.write_chunk([{"item_id": "a"}, {"item_id": "a"}], {"x": np.zeros((2, 1))}, 0)
    with pytest.raises(ValueError):
        st.write_chunk([{"item_id": "a"}], {"x": np.zeros((2, 1))}, 0)


def test_cleanup_only_touches_own_shard(tmp_path):
    """15 Dec Quartz crash: a shard starting a cell deleted another live shard's tmp files."""
    st = ChunkStore(tmp_path / "cell")
    st.write_chunk([{"item_id": "a"}], {"x": np.zeros((1, 2))}, shard=0)
    d = st.chunk_dir
    # shard 0 is mid-write: both tmp files exist, the jsonl only half written ...
    (d / "chunk-00000000000000000002-s00-live.tmp.npz").write_bytes(b"npz in flight")
    (d / "chunk-00000000000000000002-s00-live.tmp.jsonl").write_text('{"item_id": "b"}\n{"item_', encoding="utf-8")
    # ... and another shard-0 chunk sits between its npz rename and its jsonl commit
    (d / "chunk-00000000000000000003-s00-mid.npz").write_bytes(b"renamed npz")
    # files of a killed shard-1 writer
    (d / "chunk-00000000000000000004-s01-dead.tmp.jsonl").write_text("x", encoding="utf-8")
    (d / "chunk-00000000000000000005-s01-dead.npz").write_bytes(b"x")
    # an in-flight tmp pair is never a committed chunk (and is not parsed)
    assert st.done_ids() == {"a"}
    assert st.cleanup_tmp(shard=1) == 2
    assert (d / "chunk-00000000000000000002-s00-live.tmp.npz").exists()
    assert (d / "chunk-00000000000000000002-s00-live.tmp.jsonl").exists()
    assert (d / "chunk-00000000000000000003-s00-mid.npz").exists()
    assert sum(len(r) for r, _ in st.iter_chunks()) == 1


def _writer(cell_dir, shard, n_chunks):
    st = ChunkStore(cell_dir)
    for c in range(n_chunks):
        st.write_chunk([{"item_id": f"s{shard}-c{c}-{k}"} for k in range(4)], {"x": np.zeros((4, 64))}, shard)


def _restarter(cell_dir, shard, n_loops):
    st = ChunkStore(cell_dir)
    for _ in range(n_loops):  # a shard that keeps (re)starting the same cell
        st.cleanup_tmp(shard)
        st.done_ids()


def test_concurrent_shards_do_not_interfere(tmp_path):
    import multiprocessing as mp

    cell = tmp_path / "cell"
    ChunkStore(cell)
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_writer, args=(cell, s, 60)) for s in (0, 1)]
    procs.append(ctx.Process(target=_restarter, args=(cell, 2, 3000)))
    for p in procs:
        p.start()
    for p in procs:
        p.join(120)
    assert [p.exitcode for p in procs] == [0, 0, 0]
    st = ChunkStore(cell)
    assert len(st.done_ids()) == 2 * 60 * 4


def test_cleanup_spares_fresh_files_of_a_duplicate_job(tmp_path):
    import os
    import time

    st = ChunkStore(tmp_path / "cell")
    old = st.chunk_dir / "chunk-00000000000000000001-s03-dead.tmp.npz"
    new = st.chunk_dir / "chunk-00000000000000000002-s03-live.tmp.npz"
    old.write_bytes(b"x")
    new.write_bytes(b"x")
    t = time.time() - 3600
    os.utime(old, (t, t))
    assert st.cleanup_tmp(shard=3, min_age_s=600) == 1
    assert not old.exists() and new.exists()
