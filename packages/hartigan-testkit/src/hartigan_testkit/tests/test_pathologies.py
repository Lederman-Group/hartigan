# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Edge cases and pathological inputs.

Expected behaviour that differs legitimately between implementations is
declared through capabilities (``k_equals_n``, ``empty_init_cluster``,
``duplicate_init_centers``, ``float32_*``, ``sparse`` ...), never guessed.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from hartigan_testkit import fit_checked, require
from hartigan_testkit._testutil import init_kwargs, make_data
from hartigan_testkit.checks import TIE_RTOL_F32, fixed_point_violations, hartigan_violations, sse
from hartigan_testkit.datasets import duplicates, gaussian_mixture, integer_grid

pytestmark = pytest.mark.hk_pathology


def _quiet(adapter, X, k, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit_checked(adapter, X, k, **kw)


# ---------------------------------------------------------------------------
# duplicates, ties
# ---------------------------------------------------------------------------
def test_duplicate_rows(hk_adapter):
    X, _ = duplicates(60, 3, 5, seed=11)
    res = _quiet(hk_adapter, X, 5, max_iter=500, **init_kwargs(hk_adapter, X, 5, 0))
    if hk_adapter.capabilities.exact:
        assert res["converged"]
        assert not fixed_point_violations(hk_adapter.capabilities, X, res["labels"], 5).any()


def test_all_points_identical(hk_adapter):
    X = np.full((20, 3), 2.5)
    cap = hk_adapter.capabilities
    if cap.init_labels:
        kw = {"init_labels": np.arange(20) % 3}
    else:
        kw = {"init_centers": X[:3]}
        if cap.duplicate_init_centers == "error":
            with pytest.raises(ValueError):
                hk_adapter.fit(X, 3, **kw)
            return
    res = _quiet(hk_adapter, X, 3, **kw)
    assert res["inertia"] == 0.0
    np.testing.assert_array_equal(res["centers"], np.full((3, 3), 2.5))


def test_exact_tie_does_not_move(hk_adapter):
    """X = [-1, 0, 1], clusters {-1, 0}, {1}: moving 0 changes the SSE by
    exactly 0 (1/2 - 1/2, all values exact in binary), so a strict-improvement
    rule must keep it."""
    require(hk_adapter, "exact", "strict_improvement")
    X = np.array([[-1.0], [0.0], [1.0]])
    cap = hk_adapter.capabilities
    kw = (
        {"init_labels": np.array([0, 0, 1])}
        if cap.init_labels
        else {"init_centers": np.array([[-0.5], [1.0]])}
    )
    res = _quiet(hk_adapter, X, 2, **kw)
    np.testing.assert_array_equal(res["labels"], [0, 0, 1])
    assert res["converged"]
    assert res["inertia"] == 0.5


def test_split_duplicates_stay(hk_adapter):
    """Four identical points split 2/2: every transfer has gain exactly 0."""
    require(hk_adapter, "init_labels", "strict_improvement")
    X = np.zeros((4, 2))
    res = _quiet(hk_adapter, X, 2, init_labels=np.array([0, 0, 1, 1]))
    np.testing.assert_array_equal(res["labels"], [0, 0, 1, 1])
    assert res["converged"]


def test_integer_lattice_ties(hk_adapter):
    X, _ = integer_grid(6, 2, reps=1, seed=2)
    for s in range(3):
        res = _quiet(hk_adapter, X, 4, max_iter=500, **init_kwargs(hk_adapter, X, 4, s))
        if hk_adapter.capabilities.exact:
            assert res["converged"]
            assert not fixed_point_violations(hk_adapter.capabilities, X, res["labels"], 4).any()


# ---------------------------------------------------------------------------
# k extremes
# ---------------------------------------------------------------------------
def test_k1(hk_adapter):
    require(hk_adapter, "k1")
    X = make_data(1, 50, 3)
    res = _quiet(hk_adapter, X, 1, **init_kwargs(hk_adapter, X, 1, 0))
    assert np.all(res["labels"] == 0)
    np.testing.assert_allclose(res["centers"][0], X.mean(axis=0), rtol=1e-12, atol=1e-12)
    assert res["inertia"] == pytest.approx(float(((X - X.mean(0)) ** 2).sum()), rel=1e-12)


def test_k_equals_n(hk_adapter):
    X = make_data(2, 12, 2)
    kw = (
        {"init_centers": X.copy()}
        if hk_adapter.capabilities.init_centers
        else {"init_labels": np.arange(12)}
    )
    if hk_adapter.capabilities.k_equals_n == "error":
        with pytest.raises(ValueError):
            hk_adapter.fit(X, 12, **kw)
        return
    res = _quiet(hk_adapter, X, 12, **kw)
    assert sorted(res["labels"].tolist()) == list(range(12))
    assert res["inertia"] == pytest.approx(0.0, abs=1e-24)


def test_k_greater_than_distinct_points(hk_adapter):
    """3 distinct points (each 4 times), k = 5: valid partition, no crash."""
    X = np.repeat(np.array([[0.0, 0.0], [5.0, 0.0], [0.0, 7.0]]), 4, axis=0)
    cap = hk_adapter.capabilities
    if cap.init_labels:
        kw = {"init_labels": np.arange(12) % 5}
    elif cap.random_init:
        kw = {"random_state": 0}
    else:
        pytest.skip(f"[hk-skip {hk_adapter.id} capability] init_labels or random_init")
    try:
        res = _quiet(hk_adapter, X, 5, **kw)
    except ValueError:
        if "init_labels" in kw:
            raise
        return  # refusing k > #distinct with a random init is acceptable (R does)
    assert res["labels"].shape == (12,)
    if cap.exact and "init_labels" in kw:
        assert not fixed_point_violations(hk_adapter.capabilities, X, res["labels"], 5).any()


def test_invalid_k(hk_adapter):
    X = make_data(3, 10, 2)
    with pytest.raises(ValueError):
        hk_adapter.fit(
            X, 11, random_state=0
        ) if hk_adapter.capabilities.random_init else hk_adapter.fit(
            X, 11, init_centers=np.vstack([X, X[:1] + 1])
        )


# ---------------------------------------------------------------------------
# input validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_rejected(hk_adapter, bad):
    X = make_data(4, 30, 3)
    X[7, 1] = bad
    kw = init_kwargs(hk_adapter, make_data(4, 30, 3), 3, 0)
    with pytest.raises(ValueError):
        hk_adapter.fit(X, 3, **kw)


def test_integer_input(hk_adapter):
    X = np.array([[0, 0], [10, 10], [12, 9], [-1, 1], [2, 0], [8, 10]], dtype=np.int64)
    kw = (
        {"init_labels": np.array([0, 1, 0, 1, 0, 1])}
        if hk_adapter.capabilities.init_labels
        else {"init_centers": X[:2].astype(float)}
    )
    res = _quiet(hk_adapter, X, 2, **kw)
    lab = res["labels"]
    assert lab[0] == lab[3] == lab[4] and lab[1] == lab[2] == lab[5] and lab[0] != lab[1]


def test_sparse_input(hk_adapter):
    sp = pytest.importorskip("scipy.sparse")
    X = make_data(5, 60, 4)
    X[X < 0] = 0
    Xs = sp.csr_matrix(X)
    kw = {"init_centers": X[:3].copy()}
    if not hk_adapter.capabilities.init_centers:
        pytest.skip(f"[hk-skip {hk_adapter.id} capability] init_centers")
    if not hk_adapter.capabilities.sparse:
        with pytest.raises((TypeError, ValueError)):
            hk_adapter.fit(Xs, 3, **kw)
        return
    rd = _quiet(hk_adapter, X, 3, **kw)
    rs = _quiet(hk_adapter, Xs, 3, **kw)
    np.testing.assert_array_equal(rd["labels"], rs["labels"])


def test_input_not_modified_and_readonly(hk_adapter):
    X = make_data(6, 80, 3)
    X0 = X.copy()
    X.setflags(write=False)
    kw = init_kwargs(hk_adapter, X0, 3, 0)
    _quiet(hk_adapter, X, 3, **kw)
    np.testing.assert_array_equal(X, X0)


# ---------------------------------------------------------------------------
# layouts, dtypes, scales
# ---------------------------------------------------------------------------
def test_fortran_order(hk_adapter):
    require(hk_adapter, "deterministic")
    X = make_data(7, 150, 5)
    kw = init_kwargs(hk_adapter, X, 4, 1)
    rc = _quiet(hk_adapter, X, 4, random_state=0, **kw)
    rf = _quiet(hk_adapter, np.asfortranarray(X), 4, random_state=0, **kw)
    np.testing.assert_array_equal(rc["labels"], rf["labels"])
    np.testing.assert_array_equal(rc["centers"], rf["centers"])


def test_float32(hk_adapter):
    require(hk_adapter, "float32")
    X64, _ = gaussian_mixture(300, 6, 4, seed=3, float32_exact=True)
    X32 = X64.astype(np.float32)
    kw = init_kwargs(hk_adapter, X64, 4, 2)
    r32 = _quiet(hk_adapter, X32, 4, random_state=0, max_iter=500, **kw)
    r64 = _quiet(hk_adapter, X64, 4, random_state=0, max_iter=500, **kw)
    cap = hk_adapter.capabilities
    if cap.float32_preserved:
        assert np.asarray(r32["centers"]).dtype == np.float32
    if cap.float32_as_float64:
        np.testing.assert_array_equal(r32["labels"], r64["labels"])
        assert r32["n_iter"] == r64["n_iter"]
    assert r32["inertia"] == pytest.approx(r64["inertia"], rel=1e-4)
    if cap.exact and r32["converged"]:
        assert not hartigan_violations(X64, r32["labels"], 4, rtol=TIE_RTOL_F32).any()


def test_constant_features(hk_adapter):
    """Constant columns contribute exactly 0 to every distance."""
    require(hk_adapter, "deterministic")
    X = make_data(8, 120, 3)
    Xc = np.hstack([X[:, :1], np.full((120, 1), 7.0), X[:, 1:], np.full((120, 2), -3.0)])
    kw = init_kwargs(hk_adapter, X, 4, 0)
    kwc = dict(kw)
    if "init_centers" in kw:
        C = kw["init_centers"]
        kwc["init_centers"] = np.hstack(
            [C[:, :1], np.full((4, 1), 7.0), C[:, 1:], np.full((4, 2), -3.0)]
        )
    r = _quiet(hk_adapter, X, 4, random_state=0, **kw)
    rc = _quiet(hk_adapter, Xc, 4, random_state=0, **kwc)
    np.testing.assert_array_equal(r["labels"], rc["labels"])
    np.testing.assert_allclose(rc["centers"][:, 1], 7.0)


@pytest.mark.parametrize("scale", [2.0**-60, 2.0**60])
def test_power_of_two_scale_invariance(hk_adapter, scale):
    """Scaling by a power of two is exact: decisions must be identical."""
    require(hk_adapter, "deterministic")
    X = make_data(9, 150, 3)
    kw = init_kwargs(hk_adapter, X, 4, 0)
    kws = {k: (v * scale if k == "init_centers" else v) for k, v in kw.items()}
    r = _quiet(hk_adapter, X, 4, random_state=0, **kw)
    rs = _quiet(hk_adapter, X * scale, 4, random_state=0, **kws)
    np.testing.assert_array_equal(r["labels"], rs["labels"])
    assert rs["inertia"] == pytest.approx(r["inertia"] * scale**2, rel=1e-12)


@pytest.mark.parametrize(("scale", "offset"), [(1e-20, 0.0), (1e20, 0.0), (1.0, 1e6)])
def test_extreme_scale_and_offset(hk_adapter, scale, offset):
    X = make_data(10, 150, 3) * scale + offset
    res = _quiet(hk_adapter, X, 4, max_iter=500, **init_kwargs(hk_adapter, X, 4, 0))
    assert np.isfinite(res["inertia"])
    if hk_adapter.capabilities.exact and res["converged"]:
        assert not fixed_point_violations(hk_adapter.capabilities, X, res["labels"], 4).any()


# ---------------------------------------------------------------------------
# iteration cap
# ---------------------------------------------------------------------------
def test_max_iter_hit(hk_adapter):
    X, _ = gaussian_mixture(600, 2, 6, seed=1)
    cap = hk_adapter.capabilities
    if cap.init_labels:
        kw = {"init_labels": np.random.default_rng(0).permutation(600) % 6}
    else:  # six initial centres taken from one corner of the data
        idx = np.argsort(X[:, 0])[:6]
        kw = {"init_centers": X[idx]}
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        res = fit_checked(hk_adapter, X, 6, max_iter=1, **kw)
    if cap.reports_converged:
        assert not res["converged"]
    if cap.n_iter_le_max_iter:
        assert res["n_iter"] == 1
    if cap.max_iter_warning:
        from sklearn.exceptions import ConvergenceWarning

        assert any(issubclass(w.category, ConvergenceWarning) for w in rec)
    full = _quiet(hk_adapter, X, 6, max_iter=500, **kw)
    if cap.monotone:
        assert full["inertia"] <= res["inertia"] * (1 + 1e-12)


# ---------------------------------------------------------------------------
# initial centres
# ---------------------------------------------------------------------------
def test_empty_initial_cluster(hk_adapter):
    require(hk_adapter, "init_centers")
    X = make_data(11, 100, 2)
    C = np.vstack([X[:3], [[1e3, 1e3]]])
    if hk_adapter.capabilities.empty_init_cluster == "error":
        with pytest.raises(ValueError):
            hk_adapter.fit(X, 4, init_centers=C)
        return
    res = _quiet(hk_adapter, X, 4, init_centers=C)
    used = np.unique(res["labels"]).size
    assert used == 4 if hk_adapter.capabilities.empty_init_cluster == "repair" else used >= 3


def test_duplicate_initial_centres(hk_adapter):
    require(hk_adapter, "init_centers")
    X = make_data(12, 100, 2)
    C = np.vstack([X[:2], X[:1]])
    if hk_adapter.capabilities.duplicate_init_centers == "error":
        with pytest.raises(ValueError):
            hk_adapter.fit(X, 3, init_centers=C)
        return
    res = _quiet(hk_adapter, X, 3, init_centers=C)
    assert res["labels"].shape == (100,)
    if hk_adapter.capabilities.exact:
        assert sse(X, res["labels"], 3) == pytest.approx(res["inertia"], rel=1e-9)


def test_wrong_center_shape(hk_adapter):
    require(hk_adapter, "init_centers")
    X = make_data(13, 50, 3)
    with pytest.raises(ValueError):
        hk_adapter.fit(X, 3, init_centers=X[:2])
    with pytest.raises(ValueError):
        hk_adapter.fit(X, 3, init_centers=X[:3, :2])
