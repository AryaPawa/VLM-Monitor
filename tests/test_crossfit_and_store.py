import json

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
    (st.chunk_dir / "chunk-x.tmp.jsonl").write_text("garbage")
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
