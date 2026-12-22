import numpy as np
import torch

from cra.analysis.dem import dem_features
from cra.data.tasks import Item, is_abstention, normalize_answer, parse_yes_no, relaxed_match, score_answer
from cra.models.operators import apply_operator, divprune_indices, keep_count, pool_cells
from cra.models.token_grid import kept_fraction


def _it(task, answers, answerable=True):
    return Item("x", task, "img.png", "q", answers, answerable, "c")


def test_normalisation_and_parsing():
    assert normalize_answer("The Red car.") == "red car"
    assert normalize_answer("Two") == "2"
    assert parse_yes_no("Yes, there is a cat.") == "yes"
    assert parse_yes_no("There is no cat") == "no"
    assert parse_yes_no("maybe") == "other"
    assert relaxed_match("3.1", "3.0") and not relaxed_match("3.5", "3.0")
    assert is_abstention("Unanswerable.") and not is_abstention("red")


def test_scoring_failure_types():
    assert score_answer(_it("pope_adv", ["yes"]), "No", False).failure_type == "wrong"
    assert score_answer(_it("gqa", ["left"]), "Left.", False).correct
    ans = _it("answerability", ["2"])
    assert score_answer(ans, "unanswerable", True).failure_type == "abst"
    assert score_answer(ans, "two", True).correct
    un = _it("answerability", ["<UNANSWERABLE>"], answerable=False)
    assert score_answer(un, "3", True).failure_type == "unsup"
    assert score_answer(un, "Unanswerable", True).correct


def _vis(n=36, d=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, d, generator=g)


def test_random_is_nested_and_deterministic():
    v = _vis()
    pos = torch.arange(100, 136)
    a = apply_operator("random", v, None, pos, (6, 6), 0.25, "item-1")
    b = apply_operator("random", v, None, pos, (6, 6), 0.5, "item-1")
    a2 = apply_operator("random", v, None, pos, (6, 6), 0.25, "item-1")
    assert set(a.kept_orig.tolist()) <= set(b.kept_orig.tolist())
    assert a.kept_orig.tolist() == a2.kept_orig.tolist()
    assert a.vis.shape[0] == keep_count(0.25, 36)
    assert (a.pos == pos[a.kept_orig]).all()  # original positions are kept
    assert a.resid.sum() == 36 - a.vis.shape[0]


def test_pool_cells_and_positions_3d():
    cells = pool_cells(4, 5, 2, 2)  # ragged right edge
    assert len(cells) == 2 * 3
    assert sorted(m for c, _ in cells for m in c) == list(range(20))
    v = _vis(20)
    pos3 = torch.stack([torch.zeros(20, dtype=torch.long), torch.arange(20) // 5, torch.arange(20) % 5]) + 7
    r = apply_operator("pool", v, [v * 2], pos3, (4, 5), 0.25, "i")
    assert r.vis.shape[0] == 6 and r.deepstack[0].shape[0] == 6
    assert torch.allclose(r.vis[0], v[[0, 1, 5, 6]].mean(0))
    assert torch.allclose(r.deepstack[0][0], (2 * v)[[0, 1, 5, 6]].mean(0))
    assert r.pos.shape == (3, 6)
    assert ((r.resid >= 0) & (r.resid <= 1)).all()


def test_divprune_picks_one_per_cluster():
    centres = torch.eye(4) * 10
    pts = torch.cat([centres[i] + 0.01 * torch.randn(5, 4) for i in range(4)])
    idx = divprune_indices(pts, 4)
    assert sorted((idx // 5).tolist()) == [0, 1, 2, 3]


def test_divprune_never_picks_a_token_twice():
    # many identical tokens (e.g. a flat region): once the distinct ones are used up, every remaining
    # distance is 0 and the greedy step used to return an already-picked index
    torch.manual_seed(0)
    x = torch.randn(64, 16)
    x[20:] = x[20]
    for k in (21, 40, 64):
        idx = divprune_indices(x, k)
        assert len(set(idx.tolist())) == k
    r = apply_operator("divprune", x, None, torch.arange(64), (8, 8), 0.5, "i")
    assert r.vis.shape[0] == 32 and len(set(r.kept_orig.tolist())) == 32 and r.resid.sum() == 32


def test_fastv_spec_and_identity():
    v = _vis()
    r = apply_operator("fastv", v, None, torch.arange(36), (6, 6), 0.111, "i", K=2)
    assert r.fastv.K == 2 and r.fastv.keep_k == 4 and r.vis.shape[0] == 36
    full = apply_operator("random", v, None, torch.arange(36), (6, 6), 1.0, "i")
    assert full.vis.shape[0] == 36 and full.resid.sum() == 0


def test_kept_fraction_and_dem():
    cov = np.zeros(36, np.float32)
    cov[[0, 1, 6, 7]] = 1.0  # object fills one 2x2 pooled cell
    resid = np.ones(36, np.float32)
    resid[[0, 1]] = 0
    assert kept_fraction(cov, resid, "random") == 0.5
    assert kept_fraction(cov, resid, "pool", pool_cells=pool_cells(6, 6, 2, 2)) == 1.0
    assert kept_fraction(cov, resid, "pool", pool_cells=pool_cells(6, 6, 3, 3)) == 0.0  # diluted
    attn = np.zeros((3, 36))
    attn[:, 0] = 0.3
    attn[:, 10] = 0.1
    f = dem_features(attn, resid)
    assert abs(f[0] - 0.1 / 0.4) < 1e-12 and abs(f[4] - 0.4) < 1e-12


def test_numbers_with_separators_and_bools():
    from cra.data.download import parse_bool
    from cra.data.tasks import relaxed_match

    assert relaxed_match("1,000", "1000") and relaxed_match("1,020", "1000") and not relaxed_match("1,100", "1000")
    assert relaxed_match("45%", "45") and relaxed_match("$3.5", "3.5") and relaxed_match("two", "2")
    assert not relaxed_match("1 2", "12")
    assert parse_bool("False") is False and parse_bool("true") is True and parse_bool(0) is False
    import pytest
    with pytest.raises(ValueError):
        parse_bool("maybe")
