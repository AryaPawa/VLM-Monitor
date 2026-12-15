import numpy as np
from sklearn.metrics import roc_auc_score

from cra.analysis.bootstrap import StratifiedWeightedAUROC, WeightedAUROC, cluster_weights, holm, summarize_delta
from cra.analysis.metrics import augrc, auroc, delong_paired, stratified_auroc, threshold_at_fpr, tpr_at_fpr


def test_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    s = np.round(rng.normal(size=500) + y, 1)  # many ties
    assert abs(auroc(y, s) - roc_auc_score(y, s)) < 1e-12


def test_weighted_auroc_equals_duplication():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200)
    s = np.round(rng.normal(size=200) + 0.5 * y, 1)
    w = rng.integers(0, 4, 200)
    rep = np.repeat(np.arange(200), w)
    assert abs(WeightedAUROC(y, s)(w) - auroc(y[rep], s[rep])) < 1e-12
    assert abs(WeightedAUROC(y, s)(np.ones(200)) - auroc(y, s)) < 1e-12


def test_stratified_auroc_ignores_cross_task_pairs():
    # task A scores are all shifted by +100: a pooled AUROC would be distorted, stratified is not
    y = np.array([1, 0, 1, 0, 1, 0, 0, 1])
    s = np.array([2.0, 1.0, 0.5, 1.5, 102.0, 101.0, 100.0, 103.0])
    g = np.array(["B"] * 4 + ["A"] * 4)
    a_b = auroc(y[:4], s[:4])
    a_a = auroc(y[4:], s[4:])
    assert abs(stratified_auroc(y, s, g) - (a_a * 4 + a_b * 4) / 8) < 1e-12
    assert abs(StratifiedWeightedAUROC(y, s, g)(np.ones(8)) - stratified_auroc(y, s, g)) < 1e-12


def test_threshold_and_tpr_at_fpr():
    y = np.array([0] * 10 + [1] * 4)
    s = np.array(list(range(10)) + [8.5, 9.5, 3.5, 20])
    t = threshold_at_fpr(y, s, 0.10)  # at most 1 of 10 negatives above t
    assert ((s[y == 0] > t).mean()) <= 0.10
    assert tpr_at_fpr(y, s, 0.10) == 0.75  # 8.5, 9.5 and 20 exceed t = 8


def test_augrc_perfect_and_worst():
    y = np.array([0, 0, 0, 1, 1])
    perfect = augrc(y, np.array([0, 1, 2, 3, 4]))  # failures accepted last
    worst = augrc(y, np.array([4, 3, 2, 1, 0]))
    assert perfect < worst
    # perfect: cumulative failures accepted = [0,0,0,1,2] / 5 -> mean = 3/25
    assert abs(perfect - 3 / 25) < 1e-12


def test_delong_detects_difference_and_null():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 2000)
    good = y + rng.normal(scale=0.8, size=2000)
    bad = y + rng.normal(scale=2.0, size=2000)
    assert delong_paired(y, good, bad)["p_two_sided"] < 1e-6
    same = delong_paired(y, good, good + 1e-9 * rng.normal(size=2000))
    assert same["p_two_sided"] > 0.5


def test_cluster_weights_keep_strata_sizes_in_clusters():
    clusters = np.array(["a", "a", "b", "c", "c", "c", "d"])
    strata = np.array(["x", "x", "x", "y", "y", "y", "y"])
    W = cluster_weights(clusters, strata, 50, 0)
    # within a cluster every item gets the same weight
    assert (W[:, 0] == W[:, 1]).all() and (W[:, 3] == W[:, 4]).all() and (W[:, 4] == W[:, 5]).all()
    # stratum x has 2 clusters -> 2 cluster draws -> total items drawn equals sum over drawn clusters
    tot_x = W[:, :3].sum(1)
    assert set(np.unique(tot_x)).issubset({2.0, 3.0, 4.0})


def test_bootstrap_p_value_calibrated_under_null():
    # under no true difference the one-sided p should not be systematically tiny
    rng = np.random.default_rng(3)
    ps = []
    for rep in range(20):
        n = 400
        y = rng.integers(0, 2, n)
        a = y + rng.normal(scale=1.5, size=n)
        b = y + rng.normal(scale=1.5, size=n)
        cl = np.arange(n) // 2
        st = np.zeros(n)
        W = cluster_weights(cl, st, 200, rep)
        fa, fb = StratifiedWeightedAUROC(y, a, st), StratifiedWeightedAUROC(y, b, st)
        d = np.array([fa(w) - fb(w) for w in W])
        ps.append(summarize_delta(auroc(y, a) - auroc(y, b), d)["p_one_sided"])
    assert np.mean(np.array(ps) < 0.05) <= 0.2


def test_holm():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert abs(adj["a"] - 0.03) < 1e-12 and abs(adj["c"] - 0.06) < 1e-12 and abs(adj["b"] - 0.06) < 1e-12


def test_cluster_spanning_strata_is_rejected_and_task_resampling_is_joint():
    import pytest
    from cra.analysis.bootstrap import cluster_weights

    clusters = np.array(["a", "a", "b", "b"])
    ops = np.array(["pool", "fastv", "pool", "fastv"])
    with pytest.raises(ValueError):
        cluster_weights(clusters, ops, 10, 0)
    W = cluster_weights(clusters, np.array(["pope"] * 4), 200, 0)
    assert np.all(W[:, 0] == W[:, 1]) and np.all(W[:, 2] == W[:, 3])  # same image, same weight


def test_fusion_keeps_low_dim_features_through_pca():
    from cra.analysis.metrics import auroc
    from cra.analysis.monitors import fit_predict

    rng = np.random.default_rng(0)
    n, d = 1200, 400
    y = rng.integers(0, 2, n)
    H = rng.normal(size=(n, d)) * 5.0  # high-variance hidden block with no signal
    conf = y + rng.normal(scale=0.5, size=n)  # one informative output feature
    X = np.column_stack([H, conf])
    tr, te = np.arange(n) < 900, np.arange(n) >= 900
    s = fit_predict(X[tr], y[tr], X[te], 1.0, n_pca=8, n_hidden=d)
    assert auroc(y[te], s) > 0.9  # PCA on everything would discard `conf`
