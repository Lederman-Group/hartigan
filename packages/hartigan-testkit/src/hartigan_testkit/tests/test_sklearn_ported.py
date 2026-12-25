# SPDX-License-Identifier: MIT AND BSD-3-Clause
# Ported from scikit-learn 1.9.1, sklearn/cluster/tests/test_k_means.py.
#
# Original code: Copyright (c) 2007-2026 The scikit-learn developers.
# All rights reserved.  Licensed under the BSD 3-Clause License; the full text
# is in LICENSES/scikit-learn-BSD-3-Clause.txt of the hartigan-testkit
# distribution.
# Modifications (adaptation to the hartigan-testkit adapter interface and to
# Hartigan-type algorithms): Copyright (c) 2026, Roy R. Lederman, MIT.
#
# Every test runs against the scikit-learn compatible estimator returned by
# ``adapter.make_estimator(**KMeans_params)``.  The mapping original test ->
# ported / adapted / not applicable is in TESTS_PORTED.md; adaptations are
# marked "ADAPTED:" below.  Tests needing sparse input, sample weights or
# specific estimator features skip through capabilities.
"""Ported scikit-learn KMeans tests."""

from __future__ import annotations

import re
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import clone
from sklearn.datasets import make_blobs
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import pairwise_distances
from sklearn.metrics.cluster import v_measure_score
from sklearn.metrics.pairwise import euclidean_distances

from hartigan_testkit import Unsupported, require, require_feature
from hartigan_testkit.reference import sequential_hartigan

pytestmark = pytest.mark.hk_sklearn_port

# non centered, sparse centers to check the
centers = np.array(
    [
        [0.0, 5.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 4.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 5.0, 1.0],
    ]
)
n_samples = 100
n_clusters, n_features = centers.shape
X, true_labels = make_blobs(n_samples=n_samples, centers=centers, cluster_std=1.0, random_state=42)


def _csr(X_):
    sp = pytest.importorskip("scipy.sparse")
    return sp.csr_matrix(X_)


DATA = ["dense", "sparse"]


def _container(adapter, kind, X_, dtype=None):
    """ADAPTED: sparse containers only for adapters declaring ``sparse``."""
    X_ = np.asarray(X_, dtype=dtype)
    if kind == "dense":
        return X_
    require(adapter, "sparse")
    return _csr(X_)


def _est(adapter, **params):
    require(adapter, "estimator")
    try:
        return adapter.make_estimator(**params)
    except Unsupported as exc:
        pytest.skip(f"[hk-skip {adapter.id} unsupported] {exc}")


# ---------------------------------------------------------------------------
@pytest.mark.parametrize("array_constr", DATA)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_kmeans_results(hk_adapter, array_constr, dtype):
    # Checks that KMeans works as intended on toy dataset by comparing with
    # expected results computed by hand.
    # ADAPTED: the toy partition is also a Hartigan fixed point (moving
    # [0.5, 0] costs 0.9125 - 0.1875 > 0), so the expected values are the same;
    # the iteration count is algorithm specific (Lloyd: 2) -> only <= 2 for
    # sequential (non mini-batch) algorithms.
    require(hk_adapter, "sample_weight")
    X_ = _container(hk_adapter, array_constr, [[0, 0], [0.5, 0], [0.5, 1], [1, 1]], dtype)
    sample_weight = [3, 1, 1, 3]
    init_centers = np.array([[0, 0], [1, 1]], dtype=dtype)

    expected_labels = [0, 0, 1, 1]
    expected_inertia = 0.375
    expected_centers = np.array([[0.125, 0], [0.875, 1]], dtype=dtype)

    kmeans = _est(hk_adapter, n_clusters=2, n_init=1, init=init_centers)
    kmeans.fit(X_, sample_weight=sample_weight)

    assert_array_equal(kmeans.labels_, expected_labels)
    assert_allclose(kmeans.inertia_, expected_inertia)
    assert_allclose(kmeans.cluster_centers_, expected_centers)
    if hk_adapter.capabilities.sequential_class is not None:
        assert 1 <= kmeans.n_iter_ <= 2


@pytest.mark.parametrize("array_constr", DATA)
def test_kmeans_relocated_clusters(hk_adapter, array_constr):
    # check that empty clusters are relocated as expected
    # ADAPTED: relocation is a capability (R-like implementations raise);
    # iteration count not checked (algorithm specific).
    X_ = _container(hk_adapter, array_constr, [[0, 0], [0.5, 0], [0.5, 1], [1, 1]])

    # second center too far from others points will be empty at first iter
    init_centers = np.array([[0.5, 0.5], [3, 3]])

    kmeans = _est(hk_adapter, n_clusters=2, n_init=1, init=init_centers)
    if hk_adapter.capabilities.empty_init_cluster == "error":
        with pytest.raises(ValueError):
            kmeans.fit(X_)
        return
    kmeans.fit(X_)

    expected_inertia = 0.25
    assert_allclose(kmeans.inertia_, expected_inertia)

    # There are two acceptable ways of relocating clusters in this example, the output
    # depends on how the argpartition strategy breaks ties. We accept both outputs.
    try:
        expected_labels = [0, 0, 1, 1]
        expected_centers = [[0.25, 0], [0.75, 1]]
        assert_array_equal(kmeans.labels_, expected_labels)
        assert_allclose(kmeans.cluster_centers_, expected_centers)
    except AssertionError:
        expected_labels = [1, 1, 0, 0]
        expected_centers = [[0.75, 1.0], [0.25, 0.0]]
        assert_array_equal(kmeans.labels_, expected_labels)
        assert_allclose(kmeans.cluster_centers_, expected_centers)


def test_kmeans_convergence(hk_adapter, global_random_seed):
    # Check that KMeans stops when convergence is reached when tol=0. (#16075)
    rnd = np.random.RandomState(global_random_seed)
    X_ = rnd.normal(size=(5000, 10))
    max_iter = 300

    km = _est(
        hk_adapter,
        n_clusters=5,
        random_state=global_random_seed,
        n_init=1,
        tol=0,
        max_iter=max_iter,
    ).fit(X_)

    assert km.n_iter_ < max_iter


def _check_fitted_model(km):
    # check that the number of clusters centers and distinct labels match
    # the expectation
    centers_ = km.cluster_centers_
    assert centers_.shape == (n_clusters, n_features)

    labels = km.labels_
    assert np.unique(labels).shape[0] == n_clusters

    # check that the labels assignment are perfect (up to a permutation)
    assert_allclose(v_measure_score(true_labels, labels), 1.0)
    assert km.inertia_ > 0.0


_INITS = ["random", "k-means++", centers.copy(), lambda X, k, random_state: centers.copy()]
_INIT_FEATURE = {0: "init_random", 1: "init_kmeans++", 2: None, 3: "init_callable"}


@pytest.mark.parametrize("input_data", DATA)
@pytest.mark.parametrize(
    "init_idx", [0, 1, 2, 3], ids=["random", "k-means++", "ndarray", "callable"]
)
def test_all_init(hk_adapter, input_data, init_idx):
    # Check KMeans with all possible init.
    init = _INITS[init_idx]
    feat = _INIT_FEATURE[init_idx]
    if feat:
        require_feature(hk_adapter, feat)
    n_init = 10 if isinstance(init, str) else 1
    if n_init > 1:
        require_feature(hk_adapter, "n_init")
    km = _est(hk_adapter, init=init, n_clusters=n_clusters, random_state=42, n_init=n_init).fit(
        _container(hk_adapter, input_data, X)
    )
    _check_fitted_model(km)


def test_fortran_aligned_data(hk_adapter, global_random_seed):
    # Check that KMeans works with fortran-aligned data.
    X_fortran = np.asfortranarray(X)
    centers_fortran = np.asfortranarray(centers)

    km_c = _est(
        hk_adapter,
        n_clusters=n_clusters,
        init=centers,
        n_init=1,
        random_state=global_random_seed,
    ).fit(X)
    km_f = _est(
        hk_adapter,
        n_clusters=n_clusters,
        init=centers_fortran,
        n_init=1,
        random_state=global_random_seed,
    ).fit(X_fortran)
    assert_allclose(km_c.cluster_centers_, km_f.cluster_centers_)
    assert_array_equal(km_c.labels_, km_f.labels_)


@pytest.mark.parametrize("tol", [1e-2, 0])
def test_kmeans_verbose(hk_adapter, tol, capsys):
    # Check verbose mode of KMeans for better coverage.
    # ADAPTED: the message format is implementation specific (scikit-learn
    # prints "Initialization complete" / "Iteration N, inertia"); only check
    # that progress is printed.
    require_feature(hk_adapter, "verbose", "init_random")
    X_ = np.random.RandomState(0).normal(size=(5000, 10))

    _est(
        hk_adapter,
        n_clusters=n_clusters,
        random_state=42,
        init="random",
        n_init=1,
        tol=tol,
        verbose=1,
    ).fit(X_)

    captured = capsys.readouterr()
    assert re.search(r"[Ii]teration", captured.out)


def test_warning_n_init_precomputed_centers(hk_adapter):
    # Check that a warning is raised when n_init > 1 and an array is passed for
    # the init parameter.
    require_feature(hk_adapter, "n_init")
    with pytest.warns(
        RuntimeWarning,
        match="Explicit initial center position passed: performing only one init",
    ):
        _est(hk_adapter, init=centers, n_clusters=n_clusters, n_init=10).fit(X)


def test_kmeans_copyx(hk_adapter):
    # Check that copy_x=False returns nearly equal X after de-centering.
    require_feature(hk_adapter, "copy_x")
    my_X = X.copy()
    km = _est(hk_adapter, copy_x=False, n_clusters=n_clusters, random_state=42)
    km.fit(my_X)
    _check_fitted_model(km)

    # check that my_X is de-centered
    assert_allclose(my_X, X)


def test_score_max_iter(hk_adapter, global_random_seed):
    # Check that fitting KMeans with more iterations gives better score
    # ADAPTED: ">=" instead of ">" -- an exact Hartigan run can already be at
    # a fixed point after one iteration, and multi-phase engines (exact polish
    # after mini-batch passes) finish regardless of max_iter.
    require_feature(hk_adapter, "score")
    X_ = np.random.RandomState(global_random_seed).randn(100, 10)

    km1 = _est(hk_adapter, n_init=1, random_state=global_random_seed, max_iter=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        s1 = km1.fit(X_).score(X_)
    km2 = _est(hk_adapter, n_init=1, random_state=global_random_seed, max_iter=10)
    s2 = km2.fit(X_).score(X_)
    assert s2 >= s1


@pytest.mark.parametrize("array_constr", DATA)
@pytest.mark.parametrize("max_iter", [2, 100])
@pytest.mark.parametrize("global_dtype", [np.float32, np.float64])
def test_kmeans_predict(hk_adapter, array_constr, max_iter, global_dtype, global_random_seed):
    # Check the predict method and the equivalence between fit.predict and
    # fit_predict.
    # ADAPTED: scikit-learn ends every fit with an assignment step, so
    # labels_ == predict(X) even when max_iter is hit.  Adapters declaring
    # ``final_assignment`` must do the same; for the others (e.g. R's
    # Hartigan-Wong, whose ``cluster`` is the algorithm's partition) the check
    # is restricted to converged fits (a Hartigan partition is Lloyd-stable
    # only at a fixed point).
    require_feature(hk_adapter, "predict", "fit_predict", "init_random", "n_init")
    X_, _ = make_blobs(n_samples=200, n_features=10, centers=10, random_state=global_random_seed)
    X_ = _container(hk_adapter, array_constr, X_, dtype=global_dtype)

    km = _est(
        hk_adapter,
        n_clusters=10,
        init="random",
        n_init=10,
        max_iter=max_iter,
        random_state=global_random_seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        km.fit(X_)
    labels = km.labels_

    # re-predict labels for training set using predict
    pred = km.predict(X_)
    if hk_adapter.capabilities.final_assignment or getattr(km, "converged_", True):
        assert_array_equal(pred, labels)

    # re-predict labels for training set using fit_predict
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        pred = km.fit_predict(X_)
    assert_array_equal(pred, labels)

    # predict centroid labels
    pred = km.predict(km.cluster_centers_)
    assert_array_equal(pred, np.arange(10))


def test_dense_sparse(hk_adapter, global_random_seed):
    # Check that the results are the same for dense and sparse input.
    require(hk_adapter, "sparse", "sample_weight")
    sample_weight = np.random.RandomState(global_random_seed).random_sample((n_samples,))
    km_dense = _est(hk_adapter, n_clusters=n_clusters, random_state=global_random_seed, n_init=1)
    km_dense.fit(X, sample_weight=sample_weight)
    km_sparse = _est(hk_adapter, n_clusters=n_clusters, random_state=global_random_seed, n_init=1)
    km_sparse.fit(_csr(X), sample_weight=sample_weight)

    assert_array_equal(km_dense.labels_, km_sparse.labels_)
    assert_allclose(km_dense.cluster_centers_, km_sparse.cluster_centers_)


@pytest.mark.parametrize("init_idx", [0, 1, 2], ids=["random", "k-means++", "ndarray"])
def test_predict_dense_sparse(hk_adapter, init_idx):
    # check that models trained on sparse input also works for dense input at
    # predict time and vice versa.
    require(hk_adapter, "sparse")
    init = _INITS[init_idx]
    n_init = 10 if isinstance(init, str) else 1
    km = _est(hk_adapter, n_clusters=n_clusters, init=init, n_init=n_init, random_state=0)

    km.fit(_csr(X))
    assert_array_equal(km.predict(X), km.labels_)

    km.fit(X)
    assert_array_equal(km.predict(_csr(X)), km.labels_)


@pytest.mark.parametrize("array_constr", DATA)
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("init", ["k-means++", "ndarray"])
def test_integer_input(hk_adapter, array_constr, dtype, init, global_random_seed):
    # Check that KMeans works with integer input.
    require_feature(hk_adapter, "int_input_float64")
    X_dense = np.array([[0, 0], [10, 10], [12, 9], [-1, 1], [2, 0], [8, 10]])
    X_ = _container(hk_adapter, array_constr, X_dense, dtype=dtype)

    n_init = 1 if init == "ndarray" else 10
    if n_init > 1:
        require_feature(hk_adapter, "n_init", "init_kmeans++")
    init = X_dense[:2] if init == "ndarray" else init

    km = _est(hk_adapter, n_clusters=2, init=init, n_init=n_init, random_state=global_random_seed)
    km.fit(X_)

    # Internally integer input should be converted to float64
    assert km.cluster_centers_.dtype == np.float64

    expected_labels = [0, 1, 1, 0, 0, 1]
    assert_allclose(v_measure_score(km.labels_, expected_labels), 1.0)


def test_transform(hk_adapter, global_random_seed):
    # Check the transform method
    require_feature(hk_adapter, "transform")
    km = _est(hk_adapter, n_clusters=n_clusters, random_state=global_random_seed).fit(X)

    # Transorfming cluster_centers_ should return the pairwise distances
    # between centers
    Xt = km.transform(km.cluster_centers_)
    assert_allclose(Xt, pairwise_distances(km.cluster_centers_))
    # In particular, diagonal must be 0
    assert_array_equal(Xt.diagonal(), np.zeros(n_clusters))

    # Transforming X should return the pairwise distances between X and the
    # centers
    Xt = km.transform(X)
    assert_allclose(Xt, pairwise_distances(X, km.cluster_centers_))


def test_fit_transform(hk_adapter, global_random_seed):
    # Check equivalence between fit.transform and fit_transform
    require_feature(hk_adapter, "transform", "fit_transform")
    X1 = _est(hk_adapter, random_state=global_random_seed, n_init=1).fit(X).transform(X)
    X2 = _est(hk_adapter, random_state=global_random_seed, n_init=1).fit_transform(X)
    assert_allclose(X1, X2)


def test_n_init(hk_adapter, global_random_seed):
    # Check that increasing the number of init increases the quality
    require_feature(hk_adapter, "n_init", "init_random")
    previous_inertia = np.inf
    for n_init in [1, 5, 10]:
        # set max_iter=1 to avoid finding the global minimum and get the same
        # inertia each time
        km = _est(
            hk_adapter,
            n_clusters=n_clusters,
            init="random",
            n_init=n_init,
            random_state=global_random_seed,
            max_iter=1,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            km.fit(X)
        # ADAPTED: relative slack for summation-order rounding (thread-count dependent
        # reductions in some implementations)
        assert km.inertia_ <= previous_inertia * (1 + 1e-9)
        previous_inertia = km.inertia_  # ADAPTED: the original never updates it


def test_k_means_function(hk_adapter, global_random_seed):
    # test calling the k_means function directly
    # ADAPTED: functional APIs are implementation specific; the same checks
    # are applied to estimator.fit (what k_means wraps in scikit-learn).
    km = _est(hk_adapter, n_clusters=n_clusters, random_state=global_random_seed).fit(
        X, sample_weight=None
    )
    cluster_centers, labels, inertia = km.cluster_centers_, km.labels_, km.inertia_

    assert cluster_centers.shape == (n_clusters, n_features)
    assert np.unique(labels).shape[0] == n_clusters

    # check that the labels assignment are perfect (up to a permutation)
    assert_allclose(v_measure_score(true_labels, labels), 1.0)
    assert inertia > 0.0


@pytest.mark.parametrize("input_data", DATA)
def test_float_precision(hk_adapter, input_data, global_random_seed):
    # Check that the results are the same for single and double precision.
    require(hk_adapter, "float32", "float32_preserved")
    km = _est(hk_adapter, n_init=1, random_state=global_random_seed)

    inertia = {}
    Xt = {}
    centers_ = {}
    labels = {}

    for dtype in [np.float64, np.float32]:
        X_ = _container(hk_adapter, input_data, X, dtype=dtype)
        km.fit(X_)

        inertia[dtype] = km.inertia_
        if "transform" in hk_adapter.capabilities.estimator_features:
            Xt[dtype] = km.transform(X_)
        centers_[dtype] = km.cluster_centers_
        labels[dtype] = km.labels_

        # dtype of cluster centers has to be the dtype of the input data
        assert km.cluster_centers_.dtype == dtype

    # compare arrays with low precision since the difference between 32 and
    # 64 bit comes from an accumulation of rounding errors.
    rtol = 1e-4
    assert_allclose(inertia[np.float32], inertia[np.float64], rtol=rtol)
    if Xt:
        assert_allclose(Xt[np.float32], Xt[np.float64], atol=Xt[np.float64].max() * rtol)
    assert_allclose(
        centers_[np.float32], centers_[np.float64], atol=centers_[np.float64].max() * rtol
    )
    assert_array_equal(labels[np.float32], labels[np.float64])


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.float32, np.float64])
def test_centers_not_mutated(hk_adapter, dtype):
    # Check that KMeans won't mutate the user provided init centers silently
    # even if input data and init centers have the same type.
    X_new_type = X.astype(dtype, copy=False)
    centers_new_type = centers.astype(dtype, copy=False)

    km = _est(hk_adapter, init=centers_new_type, n_clusters=n_clusters, n_init=1)
    km.fit(X_new_type)

    assert not np.may_share_memory(km.cluster_centers_, centers_new_type)


@pytest.mark.parametrize("input_data", DATA)
def test_kmeans_init_fitted_centers(hk_adapter, input_data):
    # Check that starting fitting from a local optimum shouldn't change the
    # solution
    # ADAPTED: only for methods whose restart from a converged solution keeps
    # it (capability restart_is_fixed_point); Smartigan's relaxed schedule
    # accepts SSE-increasing transfers and can leave a poor local optimum
    require(hk_adapter, "restart_is_fixed_point")
    X_ = _container(hk_adapter, input_data, X)
    km1 = _est(hk_adapter, n_clusters=n_clusters).fit(X_)
    km2 = _est(hk_adapter, n_clusters=n_clusters, init=km1.cluster_centers_, n_init=1).fit(X_)

    assert_allclose(km1.cluster_centers_, km2.cluster_centers_)


def test_kmeans_warns_less_centers_than_unique_points(hk_adapter, global_random_seed):
    # Check KMeans when the number of found clusters is smaller than expected
    # ADAPTED: scikit-learn's Lloyd can end with an empty cluster and warns
    # "Number of distinct clusters (3) found smaller than n_clusters (4)".
    # Hartigan methods never empty a cluster: with k = n = 4 every sample is
    # its own cluster (the duplicated point occupies two clusters at the same
    # location).  Exact adapters must return 4 non-empty clusters and inertia
    # 0; others must at least not fail.
    X_ = np.asarray([[0, 0], [0, 1], [1, 0], [1, 0]])  # last point is duplicated
    km = _est(hk_adapter, n_clusters=4, random_state=global_random_seed)
    if hk_adapter.capabilities.k_equals_n == "error":  # e.g. R's Hartigan-Wong
        with pytest.raises(ValueError):
            km.fit(X_)
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        km.fit(X_)
    if hk_adapter.capabilities.exact:
        assert set(km.labels_) == set(range(4))
        assert km.inertia_ == 0.0
    else:
        assert set(km.labels_) <= set(range(4))


def test_unit_weights_vs_no_weights(hk_adapter, global_random_seed):
    # Check that not passing sample weights should be equivalent to passing
    # sample weights all equal to one.
    sample_weight = np.ones(n_samples)

    km = _est(hk_adapter, n_clusters=n_clusters, random_state=global_random_seed, n_init=1)
    km_none = clone(km).fit(X, sample_weight=None)
    km_ones = clone(km).fit(X, sample_weight=sample_weight)

    assert_array_equal(km_none.labels_, km_ones.labels_)
    assert_allclose(km_none.cluster_centers_, km_ones.cluster_centers_)


def test_scaled_weights(hk_adapter, global_random_seed):
    # Check that scaling all sample weights by a common factor
    # shouldn't change the result
    require(hk_adapter, "sample_weight")
    sample_weight = np.random.RandomState(global_random_seed).uniform(size=n_samples)

    km = _est(hk_adapter, n_clusters=n_clusters, random_state=global_random_seed, n_init=1)
    km_orig = clone(km).fit(X, sample_weight=sample_weight)
    km_scaled = clone(km).fit(X, sample_weight=0.5 * sample_weight)

    assert_array_equal(km_orig.labels_, km_scaled.labels_)
    assert_allclose(km_orig.cluster_centers_, km_scaled.cluster_centers_)


def test_kmeans_iter_attribute(hk_adapter):
    # Regression test on bad n_iter_ value. Previous bug n_iter_ was one off
    # it's right value (#11340).
    # ADAPTED from test_kmeans_elkan_iter_attribute (any algorithm, not elkan);
    # only for adapters whose n_iter never exceeds max_iter.
    require(hk_adapter, "n_iter_le_max_iter")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        km = _est(hk_adapter, max_iter=1).fit(X)
    assert km.n_iter_ == 1


@pytest.mark.parametrize("array_constr", DATA)
def test_kmeans_empty_cluster_relocated(hk_adapter, array_constr):
    # check that empty clusters are correctly relocated when using sample
    # weights (#13486)
    require(hk_adapter, "sample_weight", empty_init_cluster="repair")
    X_ = _container(hk_adapter, array_constr, [[-1], [1]])
    sample_weight = [1.9, 0.1]
    init = np.array([[-1], [10]])

    km = _est(hk_adapter, n_clusters=2, init=init, n_init=1)
    km.fit(X_, sample_weight=sample_weight)

    assert len(set(km.labels_)) == 2
    assert_allclose(km.cluster_centers_, [[-1], [1]])


def test_result_equal_in_diff_n_threads(hk_adapter, global_random_seed):
    # Check that KMeans gives the same results in parallel mode than in
    # sequential mode.
    # ADAPTED: threads are controlled through the estimator's ``n_threads``
    # parameter instead of threadpoolctl's OpenMP limits (implementations need
    # not use OpenMP).
    require_feature(hk_adapter, "n_threads")
    rnd = np.random.RandomState(global_random_seed)
    X_ = rnd.normal(size=(50, 10))

    result_1 = (
        _est(hk_adapter, n_clusters=n_clusters, random_state=global_random_seed, n_threads=1)
        .fit(X_)
        .labels_
    )
    result_2 = (
        _est(hk_adapter, n_clusters=n_clusters, random_state=global_random_seed, n_threads=2)
        .fit(X_)
        .labels_
    )
    assert_array_equal(result_1, result_2)


@pytest.mark.parametrize("array_constr", DATA)
def test_k_means_1_iteration(hk_adapter, array_constr, global_random_seed):
    # check the results after a single iteration by comparing against a pure
    # python implementation.
    # ADAPTED: the pure-Python implementation is the testkit's reference
    # sequential Hartigan (one sweep in index order) instead of one Lloyd
    # E-M-E step; applies to adapters of the "sequential" class.
    require(hk_adapter, orders="index")
    require(hk_adapter, sequential_class="sequential")
    X_ = np.random.RandomState(global_random_seed).uniform(size=(100, 5))
    init_centers = X_[:5]

    lab0 = np.argmin(((X_[:, None, :] - init_centers[None]) ** 2).sum(-1), axis=1)
    py = sequential_hartigan(X_, lab0, 5, order="index", max_iter=1)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        cy_kmeans = _est(
            hk_adapter, n_clusters=5, n_init=1, init=init_centers, max_iter=1, order="index"
        ).fit(_container(hk_adapter, array_constr, X_))

    expected = np.asarray(py["labels"])
    if hk_adapter.capabilities.final_assignment and not getattr(
        cy_kmeans, "hartigan_stable_", False
    ):
        # scikit-learn's final assignment step after the max_iter stop (as the
        # original test, which compares against one E-M-E step)
        D = ((X_[:, None, :] - np.asarray(py["centers"])[None]) ** 2).sum(-1)
        own = D[np.arange(len(X_)), expected]
        expected = np.where(D.min(axis=1) < own, D.argmin(axis=1), expected)
    assert_array_equal(expected, cy_kmeans.labels_)
    assert_allclose(py["centers"], cy_kmeans.cluster_centers_)


def test_sample_weight_unchanged(hk_adapter):
    # Check that sample_weight is not modified in place by KMeans (#17204)
    require(hk_adapter, "sample_weight")
    X_ = np.array([[1], [2], [4]])
    sample_weight = np.array([0.5, 0.2, 0.3])
    _est(hk_adapter, n_clusters=2, random_state=0).fit(X_, sample_weight=sample_weight)

    assert_array_equal(sample_weight, np.array([0.5, 0.2, 0.3]))


@pytest.mark.parametrize(
    "param, match",
    [
        ({"n_clusters": n_samples + 1}, r"n_samples.* should be >= n_clusters"),
        (
            {"init": X[:2]},
            r"The shape of the initial centers .* does not match "
            r"the number of clusters",
        ),
        (
            {"init": lambda X_, k, random_state: X_[:2]},
            r"The shape of the initial centers .* does not match "
            r"the number of clusters",
        ),
        (
            {"init": X[:8, :2]},
            r"The shape of the initial centers .* does not match "
            r"the number of features of the data",
        ),
        (
            {"init": lambda X_, k, random_state: X_[:8, :2]},
            r"The shape of the initial centers .* does not match "
            r"the number of features of the data",
        ),
    ],
)
def test_wrong_params(hk_adapter, param, match):
    # Check that error are raised with clear error message when wrong values
    # are passed for the parameters
    # Set n_init=1 by default to avoid warning with precomputed init
    if callable(param.get("init")):
        require_feature(hk_adapter, "init_callable")
    km = _est(hk_adapter, n_init=1)
    with pytest.raises(ValueError, match=match):
        km.set_params(**param).fit(X)


@pytest.mark.parametrize("input_data", DATA)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_kmeans_plusplus_output(hk_adapter, input_data, dtype, global_random_seed):
    # Check for the correct number of seeds and all positive values
    require_feature(hk_adapter, "kmeans_plusplus")
    data = _container(hk_adapter, input_data, X).astype(dtype)
    centers_, indices = hk_adapter.kmeans_plusplus(
        data, n_clusters, random_state=global_random_seed
    )

    # Check there are the correct number of indices and that all indices are
    # positive and within the number of samples
    assert indices.shape[0] == n_clusters
    assert (indices >= 0).all()
    assert (indices <= data.shape[0]).all()

    # Check for the correct number of seeds and that they are bound by the data
    assert centers_.shape[0] == n_clusters
    assert (centers_.max(axis=0) <= data.max(axis=0)).all()
    assert (centers_.min(axis=0) >= data.min(axis=0)).all()

    # Check that indices correspond to reported centers
    assert_allclose(X[indices].astype(dtype), centers_)


def test_kmeans_plusplus_dataorder(hk_adapter, global_random_seed):
    # Check that memory layout does not effect result
    require_feature(hk_adapter, "kmeans_plusplus")
    centers_c, _ = hk_adapter.kmeans_plusplus(X, n_clusters, random_state=global_random_seed)

    X_fortran = np.asfortranarray(X)

    centers_fortran, _ = hk_adapter.kmeans_plusplus(
        X_fortran, n_clusters, random_state=global_random_seed
    )

    assert_allclose(centers_c, centers_fortran)


@pytest.mark.parametrize(
    "kwargs", ({"init": np.str_("k-means++")}, {"init": [[0, 0], [1, 1]], "n_init": 1})
)
def test_kmeans_with_array_like_or_np_scalar_init(hk_adapter, kwargs):
    """Check that init works with numpy scalar strings.

    Non-regression test for #21964.
    """
    if isinstance(kwargs["init"], str):
        require_feature(hk_adapter, "init_kmeans++")
    X_ = np.asarray([[0, 0], [0.5, 0], [0.5, 1], [1, 1]], dtype=np.float64)

    clustering = _est(hk_adapter, n_clusters=2, **kwargs)
    # Does not raise
    clustering.fit(X_)


def test_feature_names_out(hk_adapter):
    """Check `feature_names_out`."""
    # ADAPTED: the prefix is the estimator's lower-cased class name.
    require_feature(hk_adapter, "feature_names_out")
    kmeans = _est(hk_adapter)
    kmeans.fit(X)
    class_name = type(kmeans).__name__.lower()
    n_clusters_ = kmeans.cluster_centers_.shape[0]

    names_out = kmeans.get_feature_names_out()
    assert_array_equal([f"{class_name}{i}" for i in range(n_clusters_)], names_out)


@pytest.mark.parametrize("csr", [False, True], ids=["dense", "sparse"])
def test_predict_does_not_change_cluster_centers(hk_adapter, csr):
    """Check that predict does not change cluster centers.

    Non-regression test for gh-24253.
    """
    require_feature(hk_adapter, "predict", "fit_predict")
    from sklearn.utils._testing import create_memmap_backed_data

    X_, _ = make_blobs(n_samples=200, n_features=10, centers=10, random_state=0)
    if csr:
        require(hk_adapter, "sparse")
        X_ = _csr(X_)

    kmeans = _est(hk_adapter)
    y_pred1 = kmeans.fit_predict(X_)
    # Make cluster_centers readonly
    kmeans.cluster_centers_ = create_memmap_backed_data(kmeans.cluster_centers_)
    kmeans.labels_ = create_memmap_backed_data(kmeans.labels_)

    y_pred2 = kmeans.predict(X_)
    assert_array_equal(y_pred1, y_pred2)


def test_sample_weight_init(hk_adapter, global_random_seed):
    """Check that sample weight is used during init.

    ADAPTED: through the public ``kmeans_plusplus`` (scikit-learn calls the
    private ``_init_centroids``; its "random" branch has no public analogue).
    """
    require_feature(hk_adapter, "kmeans_plusplus")
    rng = np.random.RandomState(global_random_seed)
    X_, _ = make_blobs(n_samples=200, n_features=10, centers=10, random_state=global_random_seed)
    clusters_weighted, _ = hk_adapter.kmeans_plusplus(
        X_,
        5,
        sample_weight=rng.uniform(size=X_.shape[0]),
        random_state=np.random.RandomState(global_random_seed),
    )
    clusters, _ = hk_adapter.kmeans_plusplus(
        X_,
        5,
        sample_weight=np.ones(X_.shape[0]),
        random_state=np.random.RandomState(global_random_seed),
    )
    with pytest.raises(AssertionError):
        assert_allclose(clusters_weighted, clusters)


def test_sample_weight_zero(hk_adapter, global_random_seed):
    """Check that if sample weight is 0, this sample won't be chosen.

    ADAPTED: through the public ``kmeans_plusplus`` (see above).
    """
    require_feature(hk_adapter, "kmeans_plusplus")
    rng = np.random.RandomState(global_random_seed)
    X_, _ = make_blobs(n_samples=100, n_features=5, centers=5, random_state=global_random_seed)
    sample_weight = rng.uniform(size=X_.shape[0])
    sample_weight[::2] = 0

    clusters_weighted, _ = hk_adapter.kmeans_plusplus(
        X_,
        10,
        sample_weight=sample_weight,
        random_state=np.random.RandomState(global_random_seed),
    )
    # No center should be one of the 0 sample weight point
    # (i.e. be at a distance=0 from it)
    d = euclidean_distances(X_[::2], clusters_weighted)
    assert not np.any(np.isclose(d, 0))


@pytest.mark.parametrize("array_constr", DATA)
def test_relocating_with_duplicates(hk_adapter, array_constr):
    """Check that kmeans stops when there are more centers than non-duplicate samples

    Non-regression test for issue:
    https://github.com/scikit-learn/scikit-learn/issues/28055

    ADAPTED: the initial centres contain a duplicate, so one initial cluster
    is empty.  scikit-learn warns about 4 distinct clusters and stops after
    one iteration.  Hartigan implementations either refuse duplicated/empty
    initial centres (capabilities) or repair the empty cluster; with k = n
    every sample then forms its own cluster (inertia 0) and the run must
    terminate quickly.
    """
    X_ = np.array([[0, 0], [1, 1], [1, 1], [1, 0], [0, 1]])
    cap = hk_adapter.capabilities
    km = _est(hk_adapter, n_clusters=5, init=X_)
    if "error" in (cap.duplicate_init_centers, cap.empty_init_cluster, cap.k_equals_n):
        with pytest.raises(ValueError):
            km.fit(_container(hk_adapter, array_constr, X_))
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        km.fit(_container(hk_adapter, array_constr, X_))
    if cap.exact:
        assert km.inertia_ == 0.0
        assert km.n_iter_ <= 2
