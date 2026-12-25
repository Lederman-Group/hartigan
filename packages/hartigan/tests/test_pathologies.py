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
