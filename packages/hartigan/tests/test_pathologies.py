# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Degenerate inputs, numerical extremes, and robustness guards.

The shared testkit (hartigan_testkit.tests.test_pathologies, run on every
``hartigan.*`` adapter by the gate) covers duplicates, ties, k = 1, k = n,
non-finite, integer, sparse and Fortran input, constant features, scales and
offsets from explicit initial partitions.  The cases here add what it does
not reach: the estimator's own initialisation (k-means++ and the repair of
empty or duplicate centres) on degenerate data, float32 at extreme scales,
weights, copy_x, verbose output, callbacks and the run history."""

import warnings

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from conftest import ALL_ALGOS, EXACT_ALGOS, WEIGHTED_ALGOS, blobs
from hartigan import HartiganKMeans, is_hartigan_stable
from hartigan import reference as ref
from hartigan._dispatch import core


def _fit(X, k, algo, **kw):
    kw.setdefault("random_state", 0)
    return HartiganKMeans(k, algorithm=algo, **kw).fit(X)


def _check_partition(km, n, k):
    assert km.labels_.shape == (n,)
    assert np.bincount(km.labels_, minlength=k).min() >= 1  # never an empty cluster
    assert np.all(np.isfinite(km.cluster_centers_))
    assert np.isfinite(km.inertia_) and km.inertia_ >= 0


@pytest.mark.parametrize("algo", ALL_ALGOS)
def test_all_duplicates(algo):
    X = np.ones((50, 3))
    km = _fit(X, 4, algo)
    _check_partition(km, 50, 4)
    assert km.inertia_ == 0.0
    assert km.hartigan_stable_


@pytest.mark.parametrize("algo", ALL_ALGOS)
def test_k_greater_than_distinct_points(algo):
    X = np.repeat(np.array([[0.0, 0.0], [5.0, 5.0], [9.0, 0.0]]), 10, axis=0)
    km = _fit(X, 6, algo)
    _check_partition(km, 30, 6)
    assert km.inertia_ == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("algo", ALL_ALGOS)
def test_k_equals_n(algo):
    X = np.random.default_rng(0).normal(size=(12, 3))
    km = _fit(X, 12, algo)
    assert sorted(km.labels_.tolist()) == list(range(12))
    assert km.inertia_ == 0.0
    np.testing.assert_allclose(km.cluster_centers_[km.labels_], X)


@pytest.mark.parametrize("algo", ALL_ALGOS)
def test_k_equals_n_with_duplicates(algo):
    X = np.array([[0.0], [0.0], [1.0], [1.0], [2.0]])
    km = _fit(X, 5, algo)
    _check_partition(km, 5, 5)


@pytest.mark.parametrize("algo", ALL_ALGOS)
def test_duplicate_initial_centers_repaired(algo, X_blobs):
    init = np.repeat(X_blobs[:1], 4, axis=0)  # all centers identical -> 3 empty clusters
    km = _fit(X_blobs, 4, algo, init=init)
    _check_partition(km, len(X_blobs), 4)
    if algo in EXACT_ALGOS:
        assert km.hartigan_stable_


def test_refill_empty_moves_farthest_points():
    X = np.array([[0.0], [0.1], [0.2], [10.0], [10.1]])
    lab = np.zeros(5, dtype=np.int32)
    moved = core.refill_empty(X, None, lab, 3, 1, 0)
    assert moved == 2
    assert np.bincount(lab, minlength=3).min() == 1
    # cluster 1 gets the farthest point (10.1); then cluster 0 (mean 2.575)
    # gives its farthest point (10.0) to cluster 2
    assert lab.tolist() == [0, 0, 0, 2, 1]


def test_singletons_never_move():
    """A point alone in its cluster has an infinite removal cost."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 2))
    for algo in ["sequential", "hartigan-wong", "hogwild", "smartigan", "smartigan*"]:
        lab = np.zeros(40, dtype=np.int32)
        lab[7] = 1  # point 7 alone in cluster 1, sitting inside cluster 0
        lab[20:] = 2
        params = dict(algorithm=algo, order="reshuffle", max_iter=50)
        core.run(X, None, lab, 3, None, params, None)
        assert np.bincount(lab, minlength=3).min() >= 1


def test_nan_weights_rejected(X_blobs):
    w = np.ones(len(X_blobs))
    w[0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        HartiganKMeans(3).fit(X_blobs, sample_weight=w)
    w[0] = -1
    with pytest.raises(ValueError, match="Negative"):
        HartiganKMeans(3).fit(X_blobs, sample_weight=w)
    with pytest.raises(ValueError, match="shape"):
        HartiganKMeans(3).fit(X_blobs, sample_weight=w[:-1])


def test_complex_rejected(X_blobs):
    with pytest.raises(ValueError, match="[Cc]omplex"):
        HartiganKMeans(2).fit(X_blobs + 1j)


@pytest.mark.parametrize("algo", ALL_ALGOS)
@pytest.mark.parametrize("scale", [1e-30, 1e-10, 1e10, 1e30])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_scale_invariance(algo, scale, dtype):
    X = blobs(n=300, d=3, k=4, seed=2)
    base = _fit(X.astype(dtype), 4, algo)
    km = _fit((X * scale).astype(dtype), 4, algo)
    _check_partition(km, 300, 4)
    # Hartigan decisions are scale invariant (up to rounding at exact ties).
    assert np.mean(km.labels_ == base.labels_) > 0.99
    assert km.inertia_ == pytest.approx(base.inertia_ * scale**2, rel=1e-4)


@pytest.mark.parametrize("algo", ALL_ALGOS)
def test_large_offset(algo):
    X = blobs(n=300, d=3, k=4, seed=2)
    base = _fit(X, 4, algo)
    km = _fit(X + 1e8, 4, algo)
    np.testing.assert_array_equal(km.labels_, base.labels_)


@pytest.mark.parametrize("dtype", [np.int8, np.int32, np.int64, np.uint16, bool])
def test_integer_and_bool_input(dtype):
    X = (blobs(n=200, d=3, k=3, sep=10) * 3).astype(dtype)
    km = HartiganKMeans(3, random_state=0).fit(X)
    assert km.cluster_centers_.dtype == np.float64
    assert km.hartigan_stable_


def test_copy_x_false_restores_data(X_blobs):
    X = X_blobs.copy()
    km = HartiganKMeans(4, copy_x=False, random_state=0).fit(X)
    np.testing.assert_allclose(X, X_blobs, rtol=1e-12, atol=1e-12)
    km2 = HartiganKMeans(4, random_state=0).fit(X_blobs)
    np.testing.assert_array_equal(km.labels_, km2.labels_)


def test_input_not_modified(X_blobs):
    X = X_blobs.copy()
    w = np.ones(len(X))
    HartiganKMeans(4, random_state=0).fit(X, sample_weight=w)
    np.testing.assert_array_equal(X, X_blobs)
    np.testing.assert_array_equal(w, 1.0)


# --------------------------- input layouts -----------------------------------
@pytest.mark.parametrize("algo", ["sequential", "hogwild", "hartigan-wong", "hartigan-wong-r"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_readonly_and_fortran_inputs(algo, dtype):
    X = np.random.default_rng(0).normal(size=(400, 5)).astype(dtype)
    ref = HartiganKMeans(6, algorithm=algo, random_state=0).fit(X)
    ro = X.copy()
    ro.setflags(write=False)
    for Y in (ro, np.asfortranarray(X), X[:, ::-1][:, ::-1]):
        km = HartiganKMeans(6, algorithm=algo, random_state=0).fit(Y)
        np.testing.assert_array_equal(km.labels_, ref.labels_)
        assert km.inertia_ == ref.inertia_


def test_core_accepts_readonly_buffers():
    X = np.random.default_rng(1).normal(size=(200, 3))
    X.setflags(write=False)
    lab = (np.arange(200) % 4).astype(np.int32)
    C, info = core.run(X, None, lab, 4, None, {"algorithm": "sequential"})
    assert info["hartigan_stable"]
    C2 = np.ascontiguousarray(C)
    C2.setflags(write=False)
    core.assign_nearest(X, C2, 2)
    core.pairwise_sqdist(X, C2, 2)
    core.kmeans_plusplus(X, None, 4, 0, 2, 2)


def test_core_rejects_non_contiguous_input():
    X = np.asfortranarray(np.random.default_rng(1).normal(size=(50, 3)))
    with pytest.raises(TypeError, match="incompatible function arguments"):
        core.run(X, None, np.zeros(50, np.int32), 2, None, {})


# --------------------------- sample weights ----------------------------------
@pytest.mark.parametrize("algo", WEIGHTED_ALGOS)
def test_zero_weights_are_ignored(algo, X_blobs):
    w = np.ones(len(X_blobs))
    w[::3] = 0.0
    km = HartiganKMeans(4, algorithm=algo, random_state=0, init="random_partition").fit(
        X_blobs, sample_weight=w
    )
    keep = w > 0
    km2 = HartiganKMeans(4, algorithm=algo, random_state=0, init="random_partition").fit(
        X_blobs[keep]
    )
    np.testing.assert_array_equal(km.labels_[keep], km2.labels_)
    np.testing.assert_allclose(km.cluster_centers_, km2.cluster_centers_)
    # zero-weight samples get their nearest center
    np.testing.assert_array_equal(km.labels_[~keep], km.predict(X_blobs[~keep]))


def _interleave_zero_weights(X, w, seed):
    """X with zero-weight rows inserted at random places (copies of rows,
    midpoints, a value far from the data), the weights, the positive mask."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    Z = np.concatenate([X[rng.integers(0, n, 3)], (X[:2] + X[1:3]) / 2, np.full((1, d), 1e20)])
    at = np.sort(rng.integers(0, n + 1, len(Z)))
    wz = np.insert(np.ones(n) if w is None else w, at, 0.0)
    return np.insert(X, at, Z.astype(X.dtype), axis=0), wz, wz > 0


def _assert_same_fit(a, b, pos, Xz):
    """``a`` (fitted with zero weights) equals ``b`` (fitted on the
    positive-weight rows); the zero-weight rows get their nearest centre."""
    np.testing.assert_array_equal(a.labels_[pos], b.labels_)
    np.testing.assert_array_equal(a.cluster_centers_, b.cluster_centers_)
    assert a.inertia_ == b.inertia_
    assert a.n_iter_ == b.n_iter_
    assert a.hartigan_stable_ == b.hartigan_stable_
    np.testing.assert_array_equal(a.labels_[~pos], a.predict(Xz[~pos]))


def test_zero_weight_row_does_not_move_the_centring_offset():
    """Ties decided by the rounding of the centring offset: a zero-weight
    row must not change it (the offset is the mean of the positive rows)."""
    x = np.array([0.0, 0.0, 1.0, 1.0, 2.0, 1.0])[:, None]
    w = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0])
    for dtype in (np.float64, np.float32):
        for algo in ("sequential", "hogwild"):
            kw = {"init": x[[0, 4]], "n_init": 1, "order": "index", "random_state": 1}
            km5 = HartiganKMeans(2, algorithm=algo, n_threads=1, **kw)
            km6 = HartiganKMeans(2, algorithm=algo, n_threads=1, **kw)
            a = km5.fit(x[:5].astype(dtype), sample_weight=w[:5])
            b = km6.fit(x.astype(dtype), sample_weight=w)
            np.testing.assert_array_equal(b.labels_[:5], a.labels_)
            assert b.inertia_ == a.inertia_


@pytest.mark.parametrize("algo", WEIGHTED_ALGOS)
@pytest.mark.parametrize("order", ["index", "reshuffle"])
@pytest.mark.parametrize("center", [True, False])
@pytest.mark.parametrize("weights", ["unit", "positive"])
def test_zero_weight_rows_are_removed_rows(algo, order, center, weights):
    """Interleaved zero-weight rows (duplicates, midpoints, 1e20) change
    nothing: the fit equals that of the positive-weight rows alone, on tied
    integer data (where rounding of the centring offset or the choice of the
    weighted code paths would decide ties), with copy_x True and False."""
    for seed in range(3):
        rng = np.random.default_rng(seed)
        X = rng.integers(0, 4, size=(14, 2)).astype(float)
        w = np.ones(14) if weights == "unit" else rng.integers(1, 4, 14).astype(float)
        Xz, wz, pos = _interleave_zero_weights(X, w, seed)
        X0 = Xz.copy()
        for init, n_init in (("random", 2), ("k-means++", 1), (X[[0, 5, 9]], 1)):
            kw = {"algorithm": algo, "init": init, "n_init": n_init, "order": order}
            kw.update(center=center, random_state=seed, n_threads=1)
            b = HartiganKMeans(3, **kw).fit(X, sample_weight=w)
            for copy_x in (True, False):
                a = HartiganKMeans(3, copy_x=copy_x, **kw).fit(Xz, sample_weight=wz)
                _assert_same_fit(a, b, pos, Xz)
                np.testing.assert_array_equal(Xz, X0)  # never modified


@pytest.mark.parametrize("algo", ["hartigan-wong", "hartigan-wong-r", "hartigan-wong-1979"])
def test_hartigan_wong_presets_fit_the_positive_rows(algo):
    """Weights 0 and 1: the Hartigan-Wong presets run on exactly the
    positive-weight rows (the same result as fitting them alone)."""
    rng = np.random.default_rng(5)
    X = np.round(blobs(n=60, d=2, k=4, sep=4.0, seed=5) * 2)
    Xz, wz, pos = _interleave_zero_weights(X, None, 5)
    init = X[[0, 1, 2, 3]] + rng.uniform(0.1, 0.4, size=(4, 2))  # distinct centres
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the 1979 preset's risk warning, R's warnings
        for kw in ({"init": init}, {"init": "random", "n_init": 3}):
            a = HartiganKMeans(4, algorithm=algo, random_state=2, **kw).fit(Xz, sample_weight=wz)
            b = HartiganKMeans(4, algorithm=algo, random_state=2, **kw).fit(X)
            _assert_same_fit(a, b, pos, Xz)
            for key in ("ifault", "iter", "withinss", "tot_withinss", "restarts"):
                assert a.fit_info_.get(key) == b.fit_info_.get(key), key
    with pytest.raises(ValueError, match="non-uniform sample weights"):
        HartiganKMeans(4, algorithm=algo).fit(Xz, sample_weight=wz * 2.0)


def test_zero_weights_keep_the_uniform_random_sampler():
    """Weights 1 and 0 select the unweighted draws of init="random": the
    same initial rows as without weights (no centring involved)."""
    x = np.array([0.0, 1.0, 4.0, 5.0, 10.0])[:, None]
    kw = {"init": "random", "order": "index", "center": False, "n_init": 1, "n_threads": 1}
    for seed in range(12):
        a = HartiganKMeans(2, random_state=seed, **kw).fit(x)
        b = HartiganKMeans(2, random_state=seed, **kw).fit(
            np.vstack([x, [[0.0]]]), sample_weight=[1, 1, 1, 1, 1, 0]
        )
        np.testing.assert_array_equal(b.labels_[:5], a.labels_)
        assert b.inertia_ == a.inertia_


def test_score_and_final_assignment_ignore_zero_weight_rows():
    """A zero-weight row at 1e200 (squared distance inf) adds nothing to
    score() or to inertia_ after the final assignment step."""
    x = np.array([0.0, 1.0, 4.0, 5.0, 10.0])[:, None]
    km = HartiganKMeans(2, init=x[[0, 4]], order="index", random_state=1).fit(x)
    far = np.vstack([x, [[1e200]]])
    assert km.score(far, sample_weight=[1, 1, 1, 1, 1, 0]) == km.score(x) == -17.0
    w = np.array([2.0, 1.0, 1.0, 3.0, 1.0])
    assert km.score(far, sample_weight=[*w, 0.0]) == km.score(x, sample_weight=w)
    # a stop away from a fixed point: the final assignment relabels samples
    X = blobs(n=200, d=2, k=6, sep=1.0, seed=3)
    Xz = np.vstack([X, [[1e200, 0.0]]])
    kw = {"algorithm": "smartigan", "init": "random_partition", "random_state": 0, "max_iter": 1}
    for wx in (np.ones(200), np.random.default_rng(0).uniform(0.5, 2.0, 200)):
        a = HartiganKMeans(6, **kw).fit(Xz, sample_weight=[*wx, 0.0])
        b = HartiganKMeans(6, **kw).fit(X, sample_weight=wx)
        assert a.fit_info_["n_relabelled"] == b.fit_info_["n_relabelled"] > 0
        assert a.inertia_ == b.inertia_
        np.testing.assert_array_equal(a.labels_[:200], b.labels_)


def test_kmeans_plusplus_leaves_out_zero_weight_samples():
    from hartigan import kmeans_plusplus

    x = np.array([0.0, 1.0, 2.0, 3.0, 1e200])[:, None]
    _, ix = kmeans_plusplus(x, 3, sample_weight=[1, 1, 1, 1, 0], random_state=1)
    _, ref_ix = kmeans_plusplus(x[:4], 3, random_state=1)
    np.testing.assert_array_equal(ix, ref_ix)
    x = np.array([1e200, 0.0, 1.0, 2.0, 1e200, 3.0])[:, None]
    w = np.array([0.0, 2.0, 1.0, 1.0, 0.0, 2.0])
    pos = w > 0
    for seed in range(20):
        centers, ix = kmeans_plusplus(x, 3, sample_weight=w, random_state=seed)
        ref, ref_ix = kmeans_plusplus(x[pos], 3, sample_weight=w[pos], random_state=seed)
        np.testing.assert_array_equal(ix, np.flatnonzero(pos)[ref_ix])
        np.testing.assert_array_equal(centers, ref)


def test_weights_respected_by_centers():
    X = np.array([[0.0], [1.0], [10.0], [11.0]])
    w = np.array([1.0, 3.0, 1.0, 1.0])
    km = HartiganKMeans(2, random_state=0).fit(X, sample_weight=w)
    centers = np.sort(km.cluster_centers_.ravel())
    np.testing.assert_allclose(centers, [0.75, 10.5])
    assert km.inertia_ == pytest.approx(1 * 0.75**2 + 3 * 0.25**2 + 2 * 0.25)


def test_too_few_positive_weights():
    X = np.arange(10.0)[:, None]
    w = np.zeros(10)
    w[:2] = 1
    with pytest.raises(ValueError, match="non-zero sample_weight"):
        HartiganKMeans(3).fit(X, sample_weight=w)


def test_scalar_weight(X_blobs):
    a = HartiganKMeans(3, random_state=0).fit(X_blobs, sample_weight=2.0)
    b = HartiganKMeans(3, random_state=0).fit(X_blobs)
    np.testing.assert_array_equal(a.labels_, b.labels_)


def test_extreme_weight_ratios():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 2))
    w = 10.0 ** rng.uniform(-8, 8, 300)
    km = HartiganKMeans(5, algorithm="sequential", random_state=0).fit(X, sample_weight=w)
    assert km.hartigan_stable_
    assert np.bincount(km.labels_, minlength=5).min() >= 1


def test_random_init_with_weights_whose_sum_overflows():
    """init="random" draws rows with probabilities w / sum(w): weights whose
    sum overflows draw the rows of the same weights scaled by a power of two
    (and ordinary weights keep their draws)."""
    from hartigan._kmeans import _init_labels
    from hartigan._random import Streams, root_sequence

    X = blobs(n=40, d=2, k=3, seed=6)
    w = np.random.default_rng(6).uniform(0.5, 4.0, 40)
    for seed in range(5):
        got = [
            _init_labels(X, ww, 3, "random", Streams(root_sequence(seed), 0), 1, np.zeros(2), None)[
                1
            ]
            for ww in (w, w * 2.0**1020)
        ]
        np.testing.assert_array_equal(got[0], got[1])
        rows = np.random.default_rng(Streams(root_sequence(seed), 0).seq("init"))
        idx = rows.choice(40, size=3, replace=False, p=w / w.sum())
        np.testing.assert_array_equal(got[0], X[np.sort(idx)])


# --------------------------- shapes ------------------------------------------
@pytest.mark.parametrize("algo", ["sequential", "hartigan-wong", "hogwild", "smartigan*"])
def test_wide_data(algo):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(10, 100_000)).astype(np.float32)
    km = _fit(X, 3, algo)
    _check_partition(km, 10, 3)
    assert km.hartigan_stable_


@pytest.mark.slow
@pytest.mark.parametrize("algo", ["sequential", "hartigan-wong", "hogwild"])
def test_tall_data(algo):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1_000_000, 2))
    km = _fit(X, 8, algo)
    _check_partition(km, 1_000_000, 8)
    assert km.hartigan_stable_


@pytest.mark.slow
def test_hartigan_wong_large_n_quick_transfer_cap_then_robust():
    """On 1e6 points R's flavour hits the quick-transfer step cap (R's
    well-known 'Quick-TRANSfer stage steps exceeded maximum (= 50 n)'); the
    default ``"hartigan-wong"`` preset ends at a verified fixed point."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1_000_000, 2))
    with pytest.warns(ConvergenceWarning, match="Quick-TRANSfer"):
        raw = _fit(X, 8, "hartigan-wong-r")
    assert raw.fit_info_["stop_reason"] == "quick_transfer_cap"
    assert raw.fit_info_["ifault"] == 4
    assert not raw.converged_
    rob = _fit(X, 8, "hartigan-wong")
    assert rob.hartigan_stable_ and rob.converged_
    assert rob.inertia_ <= raw.inertia_ * (1 + 1e-9)


def test_single_feature_and_single_sample_cluster():
    X = np.array([[0.0], [0.0], [0.0], [100.0]])
    km = HartiganKMeans(2, random_state=0).fit(X)
    assert km.inertia_ == 0.0


# --------------------------- ties and termination guards ---------------------
@pytest.mark.parametrize("algo", ALL_ALGOS)
@pytest.mark.parametrize("tie_tol", [0.0, 1e-12])
def test_exact_ties_terminate(algo, tie_tol):
    # Symmetric configurations with many exactly tied transfer tests.
    g = np.array([[i, j] for i in range(6) for j in range(6)], dtype=float)
    X = np.vstack([g, g, -g])
    km = HartiganKMeans(
        4, algorithm=algo, tie_tol=tie_tol, init="random_partition", random_state=0, max_iter=1000
    ).fit(X)
    _check_partition(km, len(X), 4)
    if algo != "smartigan":
        assert km.converged_


def test_hartigan_wong_qtran_cap_guard():
    X = blobs(n=3000, d=2, k=30, sep=0.5, seed=4)
    lab = (np.arange(3000) % 30).astype(np.int32)
    params = dict(algorithm="hartigan-wong", order="index", qtran_cap=10, finish="certify")
    _, info = core.run(X, None, lab.copy(), 30, None, params, None)
    assert info["stop_reason"] == "quick_transfer_cap" and not info["converged"]
    assert not info["hartigan_stable"]
    _, info = core.run(X, None, lab.copy(), 30, None, dict(params, finish="polish"), None)
    assert info["converged"] and info["hartigan_stable"] and info["n_polish"] >= 1


def test_hogwild_full_batch_does_not_cycle_forever():
    """p -> 1 is a full-batch Hartigan step, which can oscillate; the pass
    budget and the exact polish still give a Hartigan fixed point."""
    X = blobs(n=500, d=2, k=10, sep=0.7, seed=9)
    km = HartiganKMeans(
        10, algorithm="hogwild", batch_fraction=1.0, max_iter=50, random_state=0
    ).fit(X)
    assert km.converged_ and km.hartigan_stable_
    assert km.fit_info_["n_passes"] <= 50
    with pytest.warns(ConvergenceWarning):
        km2 = HartiganKMeans(
            10,
            algorithm="hogwild",
            batch_fraction=1.0,
            max_iter=5,
            finish="certify",
            random_state=0,
        ).fit(X)
    assert km2.fit_info_["n_passes"] == 5
    assert np.bincount(km2.labels_, minlength=10).min() >= 1  # hold-outs: never empty


def test_float32_hartigan_wong_terminates_in_hard_regime():
    """Hartigan-Wong in float32 arithmetic can cycle (rounding makes a transfer
    and its reverse both look improving).  Here arithmetic is float64 and the
    default ``"hartigan-wong"`` preset has the rigorous transfer test, a step
    cap and cycle detection, so it terminates even on float32 data with tiny margins."""
    rng = np.random.default_rng(0)
    n, d = 400, 2000
    X = rng.normal(size=(n, d)) + 0.05 * rng.normal(size=(2, d))[rng.integers(0, 2, n)]
    X = X.astype(np.float32)
    km = HartiganKMeans(2, algorithm="hartigan-wong", init="random_partition", random_state=0).fit(
        X
    )
    assert km.converged_ and km.hartigan_stable_
    km16 = HartiganKMeans(
        16, algorithm="hartigan-wong", init="random_partition", random_state=0
    ).fit(X)
    assert km16.converged_


def test_interrupt_like_callback_abort(X_blobs):
    calls = []

    def cb(*a):
        calls.append(a)
        if len(calls) == 2:
            raise KeyboardInterrupt

    lab = (np.arange(len(X_blobs)) % 7).astype(np.int32)
    with pytest.raises(KeyboardInterrupt):
        core.run(X_blobs, None, lab, 7, None, {"algorithm": "sequential"}, cb)
    assert len(calls) == 2


def test_check_function_agrees_on_unconverged():
    X = blobs(n=200, d=2, k=6, sep=0.5, seed=1)
    lab = (np.arange(200) % 6).astype(np.int32)
    assert not is_hartigan_stable(X, lab)
    assert ref.hartigan_violations(X, lab).any()


def test_read_only_input_with_copy_x_false(X_blobs):
    X = X_blobs.copy()
    X.setflags(write=False)
    km = HartiganKMeans(4, copy_x=False, random_state=0).fit(X)
    np.testing.assert_array_equal(X, X_blobs)
    assert km.hartigan_stable_


def test_verbose_hogwild_prints_na_for_untracked_sse(capsys, X_blobs):
    HartiganKMeans(3, algorithm="hogwild", verbose=1, random_state=0).fit(X_blobs)
    assert "SSE=n/a" in capsys.readouterr().out


def _signed_zeros_case():  # signed zeros, smartigan*
    X = np.random.default_rng(279 + 10**6).choice([0.0, -0.0, 1.0], size=(20, 1))
    return X, None, dict(algorithm="smartigan*", init="random", order="index",
                         engine="pointwise", max_iter=10, random_state=279)  # fmt: skip


def _huge_scale_case():  # 1e150-scale integers, zero weights
    rng = np.random.default_rng(5288 + 10**6)
    X = np.clip(np.round(rng.normal(size=(200, 2)) * 1e150), -1e9, 1e9).astype(np.int64)
    w = rng.uniform(0.1, 3, size=200)
    w[rng.random(200) < 0.3] = 0.0
    X = X.astype(np.float64) * np.where(rng.random((200, 1)) < 0.5, 1e30, 1.0)
    return X, w, dict(algorithm="sequential", max_iter=2, engine="pointwise", random_state=5288)


@pytest.mark.parametrize("case", [_signed_zeros_case, _huge_scale_case])
def test_history_sse_is_never_negative(case):
    """The incrementally tracked SSE must not drift below 0 by rounding
    (signed zeros; 1e30-scale data)."""
    X, w, kw = case()
    km = HartiganKMeans(5, **kw).fit(X, sample_weight=w)
    h = np.asarray(km.fit_info_["history_sse"], dtype=float)
    assert not np.any(h[~np.isnan(h)] < 0.0)
