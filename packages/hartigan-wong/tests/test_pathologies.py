# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Pathological inputs: duplicates, exact ties, k extremes, singletons,
constant columns, extreme scales, denormals, larger problems."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from hartigan_wong import FLAVOURS, HartiganWongError, kmeans_hw

from spec_model import run_model


def _quiet(*a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return kmeans_hw(*a, **kw)


def _check(res, X, k):
    lab = res.cluster
    assert lab.min() >= 0 and lab.max() < k
    assert np.bincount(lab, minlength=k).min() >= 1
    np.testing.assert_array_equal(np.bincount(lab, minlength=k), res.size)
    assert np.isfinite(res.centers).all() and np.isfinite(res.tot_withinss)


@pytest.mark.parametrize("flavour", list(FLAVOURS))
def test_duplicate_rows(flavour):
    rng = np.random.default_rng(1)
    base = rng.normal(size=(15, 3))
    X = base[rng.integers(0, 15, 90)]
    Z = base[:5]
    res = _quiet(X, Z, 100, flavour=flavour)
    _check(res, X, 5)
    m = run_model(
        X,
        Z,
        100,
        live=FLAVOURS[flavour].live_sets,
        cap=FLAVOURS[flavour].cap_steps(90),
        safety=FLAVOURS[flavour].safety_steps(90),
        dtype=np.float32 if flavour == "1979-f32" else np.float64,
    )
    np.testing.assert_array_equal(res.cluster, m["labels"])


def test_initial_assignment_ties_go_to_lowest_index():
    """[HW-4]: points equidistant from several centres go to the lowest
    index (and the second-nearest is the next lowest)."""
    X = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0], [1.0, 1.0], [5.0, 5.0]])
    Z = np.array([[0.0, 0.0], [2.0, 2.0], [2.0, 0.0], [0.0, 2.0]])
    o = run_model(X, Z, 1)
    from hartigan_wong.engine import run

    e = run(X, Z, 1)
    np.testing.assert_array_equal(e["labels"], o["labels"])


def test_all_points_identical():
    X = np.full((20, 3), 2.5)
    with pytest.raises(HartiganWongError, match="not distinct"):
        kmeans_hw(X, X[:3])
    # distinct centres, but every point is nearest to the first: empty clusters
    with pytest.raises(HartiganWongError, match="empty cluster"):
        kmeans_hw(X, np.array([[2.5, 2.5, 2.5], [9.0, 9.0, 9.0]]))


def test_k_equals_n_minus_1_and_singletons():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(8, 2))
    res = kmeans_hw(X, X[:7])
    _check(res, X, 7)
    assert sorted(res.size.tolist()) == [1, 1, 1, 1, 1, 1, 2]
    # singleton clusters never lose their point
    Y = np.vstack([rng.normal(size=(30, 2)), [[50.0, 50.0]], [[-50.0, 50.0]]])
    r = kmeans_hw(Y, np.vstack([Y[:2], [[50.0, 50.0]], [[-50.0, 50.0]]]), 50)
    assert r.size[2] == 1 and r.size[3] == 1 and r.ifault == 0


def test_k_equals_n_and_more():
    X = np.arange(12.0).reshape(6, 2)
    with pytest.raises(HartiganWongError, match="between 1 and nrow"):
        kmeans_hw(X, X.copy())
    with pytest.raises(HartiganWongError, match="more cluster centers than data points"):
        kmeans_hw(X, np.arange(14.0).reshape(7, 2))


def test_k1_single_point():
    r = kmeans_hw(np.array([[3.0, 4.0]]), np.array([[0.0, 0.0]]))
    assert r.cluster.tolist() == [0] and r.tot_withinss == 0.0 and r.iter == 1


def test_constant_columns_change_nothing():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(120, 3)) + 3 * rng.integers(0, 3, size=(120, 1))
    Xc = np.hstack([X[:, :1], np.full((120, 1), 7.0), X[:, 1:], np.full((120, 2), -3.0)])
    C = X[[0, 40, 80, 100]]
    Cc = Xc[[0, 40, 80, 100]]
    r, rc = kmeans_hw(X, C, 50), kmeans_hw(Xc, Cc, 50)
    np.testing.assert_array_equal(r.cluster, rc.cluster)
    assert r.iter == rc.iter
    np.testing.assert_array_equal(rc.centers[:, 1], 7.0)
    assert r.tot_withinss == rc.tot_withinss


@pytest.mark.parametrize("scale", [2.0**-500, 2.0**-60, 2.0**60, 2.0**400])
def test_power_of_two_scaling_is_exact(scale):
    """Scaling by a power of two is exact in binary floating point (no
    overflow/underflow here): every decision and every bit scales."""
    rng = np.random.default_rng(5)
    X = rng.normal(size=(150, 3)) + 2 * rng.integers(0, 4, size=(150, 1))
    C = X[[0, 50, 100, 149]]
    r, rs = kmeans_hw(X, C, 50), kmeans_hw(X * scale, C * scale, 50)
    np.testing.assert_array_equal(r.cluster, rs.cluster)
    assert r.iter == rs.iter
    np.testing.assert_array_equal(r.centers * scale, rs.centers)
    np.testing.assert_array_equal(r.withinss * scale**2, rs.withinss)


@pytest.mark.parametrize(
    ("scale", "offset"), [(1e-150, 0.0), (1e150, 0.0), (1.0, 1e8), (1e-6, 1e6)]
)
def test_extreme_scales_and_offsets(scale, offset):
    rng = np.random.default_rng(6)
    X = (rng.normal(size=(200, 2)) + 3 * rng.integers(0, 3, size=(200, 1))) * scale + offset
    C = X[[0, 70, 140]]
    for fl in ("r", "1979", "burkardt"):
        res = _quiet(X, C, 100, flavour=fl)
        _check(res, X, 3)
        m = run_model(
            X,
            C,
            100,
            live=FLAVOURS[fl].live_sets,
            cap=FLAVOURS[fl].cap_steps(200),
            safety=FLAVOURS[fl].safety_steps(200),
        )
        np.testing.assert_array_equal(res.cluster, m["labels"])
        assert res.iter == m["iter"]


def test_denormals_and_signed_zeros():
    """Squares of subnormal differences underflow to 0, which creates exact
    ties; the engine must follow IEEE arithmetic exactly like the model."""
    from hartigan_wong.engine import run

    tiny = np.nextafter(0.0, 1.0)  # smallest subnormal
    X = np.array(
        [
            [0.0],
            [-0.0],
            [tiny],
            [2 * tiny],
            [1e-310],
            [-1e-310],
            [3e-310],
            [1e-160],
            [3e-160],
            [1.0],
        ]
    )
    for Z in (
        np.array([[0.0], [1e-310], [1.0]]),
        np.array([[-0.0], [3e-160], [1.0]]),
        np.array([[1e-160], [0.0], [1.0]]),
    ):
        e = run(X, Z, 20, True, 1, 50 * len(X), 0)
        m = run_model(X, Z, 20, cap=50 * len(X))
        assert e["fault"] == m["fault"]
        np.testing.assert_array_equal(e["labels"], m["labels"])
        if e["fault"] != 1:
            np.testing.assert_array_equal(e["centers"], m["centers"])
            np.testing.assert_array_equal(e["withinss"], m["withinss"])


def test_overflowing_distances_do_not_crash():
    """Squared distances overflow to +inf (|x| ~ 1e200): the run must end
    without crashing; results follow IEEE arithmetic like R's."""
    X = np.array([[0.0], [1e200], [2e200], [-1e200], [5.0], [6.0]])
    res = _quiet(X, X[[0, 1, 3]], 10)
    assert res.cluster.shape == (6,)


def test_collinear_and_high_dimensional():
    rng = np.random.default_rng(7)
    t = rng.normal(size=(300, 1))
    X = t @ rng.normal(size=(1, 5))
    res = kmeans_hw(X, X[[0, 100, 200]], 50)
    _check(res, X, 3)
    Y = rng.normal(size=(12, 20000))
    r = kmeans_hw(Y, Y[:3], 20)
    _check(r, Y, 3)


def test_many_clusters_live_sets():
    rng = np.random.default_rng(8)
    X = rng.normal(size=(2000, 4)) + 8 * rng.integers(0, 6, size=(2000, 4))
    Z = X[rng.choice(2000, 120, replace=False)]
    for fl in FLAVOURS:
        res = _quiet(X, Z, 30, flavour=fl)
        _check(res, X, 120)


@pytest.mark.slow
def test_smoke_n_1e5():
    rng = np.random.default_rng(9)
    X = rng.normal(size=(100_000, 5)) + 6 * rng.integers(0, 10, size=(100_000, 1))
    Z = X[rng.choice(100_000, 25, replace=False)]
    res = _quiet(X, Z, 50)
    _check(res, X, 25)
    # R itself reaches its quick-transfer cap (50 m) in iteration 1 here
    # (checked with live R: identical labels and ifault 4)
    assert res.ifault in (0, 2, 4)
    r32 = _quiet(X, Z, 50, flavour="1979-f32")
    _check(r32, X, 25)


def test_cycling_near_duplicates_terminate_in_every_flavour():
    from test_switch_matrix import CYCLING_X as X

    for fl in FLAVOURS:
        try:
            res = _quiet(X, X[:3], 50, flavour=fl)
        except HartiganWongError:
            assert fl == "1979-f32"  # collapses to duplicates in binary32
            continue
        assert res.ifault in (4, 5)
    q0 = FLAVOURS["1979"].replace(quick_transfer=False)
    assert _quiet(X, X[:3], 20, flavour=q0).ifault in (0, 2)


def test_permuting_centres_permutes_labels():
    rng = np.random.default_rng(10)
    X = rng.normal(size=(150, 2)) + 3 * rng.integers(0, 4, size=(150, 1))
    C = X[[3, 50, 100, 140]]
    perm = np.array([2, 0, 3, 1])
    r1 = kmeans_hw(X, C, 50)
    r2 = kmeans_hw(X, C[perm], 50)
    # generic data: the same partition (scan order differs only on ties)
    np.testing.assert_array_equal(perm[r2.cluster], r1.cluster)
