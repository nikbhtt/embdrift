import numpy as np

from embdrift import metrics as M


def test_identical_sets_show_no_drift(corpus):
    _, _, v, _ = corpus
    assert M.self_similarity(v, v)["median"] > 0.9999
    assert M.neighbour_overlap(v, v)["churn"] == 0.0
    assert M.centroid_shift(v, v)["ratio"] < 1e-9
    assert M.mmd(v, v.copy(), n_perm=50)["p_value"] > 0.5


def test_rotation_keeps_neighbours_but_breaks_self_similarity(corpus):
    rng, _, v, _ = corpus
    q, _ = np.linalg.qr(rng.normal(size=(32, 32)))
    r = v @ q
    # a new model can keep the same neighbourhoods while living in a different space,
    # which is why neighbour churn alone cannot catch a model swap
    assert M.neighbour_overlap(v, r)["churn"] < 0.01
    assert M.self_similarity(v, r)["median"] < 0.5


def test_mmd_detects_a_new_cluster(corpus):
    rng, _, v, _ = corpus
    new = rng.normal(size=32) * 1.5 + 0.6 * rng.normal(size=(100, 32))
    res = M.mmd(v, np.vstack([v, new]), n_perm=100)
    assert res["p_value"] < 0.05 and res["mmd2"] > 0
