# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Public API: input validation and conversion, R wrapper semantics, random
starts, the result object, flavours and the low-level engine."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import hartigan_wong
from hartigan_wong import (
    FLAVOURS,
    ConvergenceWarning,
    Flavour,
    HartiganWongError,
    KMeansHWResult,
    kmeans_hw,
)
from hartigan_wong.engine import LIVE_EXACT, run


def _data(seed=0, m=60, d=3):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(m, d)) + 4 * rng.integers(0, 3, size=(m, 1))


# ---------------------------------------------------------------------------
# input validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_rejected(bad):
    X = _data()
    X[3, 1] = bad
    with pytest.raises(ValueError, match="NaN or infinite"):
        kmeans_hw(X, X[:3])
    with pytest.raises(ValueError, match="centers contains NaN"):
        kmeans_hw(_data(), np.where(np.eye(3, dtype=bool), bad, 0.0))


@pytest.mark.parametrize(
    "bad",
    [np.array(["a", "b"]), np.array([1 + 2j, 3j]), np.array([object(), object()])],
    ids=["str", "complex", "object"],
)
def test_bad_dtypes(bad):
    with pytest.raises(TypeError):
        kmeans_hw(bad, 2)


def test_sparse_rejected():
    sp = pytest.importorskip("scipy.sparse")
    with pytest.raises(TypeError, match="sparse"):
        kmeans_hw(sp.csr_matrix(np.eye(4)), 2)


def test_shapes():
    X = _data()
    with pytest.raises(ValueError, match="2-D"):
        kmeans_hw(X[None], 2)
    with pytest.raises(ValueError, match="same number of columns"):
        kmeans_hw(X, X[:3, :2])
    with pytest.raises(ValueError):
        kmeans_hw(np.zeros((0, 3)), 2)
    with pytest.raises(ValueError):
        kmeans_hw(np.zeros((5, 0)), 2)
    with pytest.raises(ValueError, match="at least one row"):
        kmeans_hw(X, np.zeros((0, 3)))
    with pytest.raises(ValueError, match="columns"):
        kmeans_hw(X, X[:3, :2], flavour="1979")


def test_iter_max_validation():
    X = _data()
    with pytest.raises(ValueError, match="'iter.max' must be positive"):
        kmeans_hw(X, X[:3], 0)
    with pytest.raises(ValueError, match="positive"):
        kmeans_hw(X, X[:3], 0, flavour="1979")
    with pytest.raises(TypeError):
        kmeans_hw(X, X[:3], 2.5)
    with pytest.raises(TypeError):
        kmeans_hw(X, X[:3], True)
    assert kmeans_hw(X, X[:3], np.int32(5)).iter_max == 5


def test_r_wrapper_check_order():
    """R checks (observed black-box): duplicated centres, then more centres
    than points, then iter.max, then the column count."""
    X = np.array([[0.0], [1.0], [3.0]])
    with pytest.raises(HartiganWongError, match="^initial centers are not distinct$"):
        kmeans_hw(X, np.array([[0.0], [0.0], [1.0], [2.0]]), 0)
    with pytest.raises(HartiganWongError, match="^more cluster centers than data points$"):
        kmeans_hw(X, np.array([[0.0], [1.0], [3.0], [4.0]]), 0)
    with pytest.raises(ValueError, match="^'iter.max' must be positive$"):
        kmeans_hw(X, np.array([[0.0, 0.0], [1.0, 1.0]]), 0)
    with pytest.raises(ValueError, match="^must have same number of columns in 'x' and 'centers'$"):
        kmeans_hw(X, np.array([[0.0, 0.0], [1.0, 1.0]]))
    with pytest.raises(
        HartiganWongError, match="^number of cluster centres must lie between 1 and nrow"
    ) as exc:
        kmeans_hw(X, X.copy())
    assert exc.value.ifault == 3
    with pytest.raises(HartiganWongError, match="^empty cluster: try a better") as exc:
        kmeans_hw(X, np.array([[0.0], [100.0]]))
    assert exc.value.ifault == 1


def test_fortran_wrapper_faults():
    X = np.array([[0.0], [1.0], [3.0]])
    for fl in ("1979", "1979-f32", "burkardt"):
        with pytest.raises(HartiganWongError, match="ifault 3") as exc:
            kmeans_hw(X, X[:1], flavour=fl)
        assert exc.value.ifault == 3
        with pytest.raises(HartiganWongError, match="ifault 3"):
            kmeans_hw(X, X.copy(), flavour=fl)
        # duplicated centres: the later copy never gets a point (ties go to
        # the lower index) -> ifault 1
        with pytest.raises(HartiganWongError, match="ifault 1") as exc:
            kmeans_hw(X, np.array([[0.0], [0.0]]), flavour=fl)
        assert exc.value.ifault == 1
        with pytest.raises(HartiganWongError, match="ifault 1"):
            kmeans_hw(X, np.array([[0.0], [100.0]]), flavour=fl)


# ---------------------------------------------------------------------------
# conversions and layouts
# ---------------------------------------------------------------------------
def test_dtypes_and_layouts_give_identical_results():
    X = _data(1, 80, 4)
    C = X[[0, 20, 40, 60]]
    ref = kmeans_hw(X, C)
    variants = [
        np.asfortranarray(X),
        np.repeat(X, 2, axis=1)[:, ::2],  # non-contiguous view
        X.astype(np.float32).astype(np.float64),
    ]
    for Xv in variants[:2]:
        r = kmeans_hw(Xv, C)
        np.testing.assert_array_equal(r.cluster, ref.cluster)
        np.testing.assert_array_equal(r.centers, ref.centers)
        assert r.tot_withinss == ref.tot_withinss
    # float32 input is converted exactly to float64 (R flavour)
    X32 = X.astype(np.float32)
    r32 = kmeans_hw(X32, C.astype(np.float32))
    r64 = kmeans_hw(variants[2], C.astype(np.float32).astype(np.float64))
    np.testing.assert_array_equal(r32.cluster, r64.cluster)
    np.testing.assert_array_equal(r32.centers, r64.centers)
    assert r32.centers.dtype == np.float64


def test_readonly_input_not_modified():
    X = _data(2)
    C = X[:3].copy()
    X0, C0 = X.copy(), C.copy()
    X.setflags(write=False)
    C.setflags(write=False)
    kmeans_hw(X, C)
    np.testing.assert_array_equal(X, X0)
    np.testing.assert_array_equal(C, C0)


def test_memmap_input(tmp_path):
    X = _data(3)
    mm = np.memmap(tmp_path / "x.dat", dtype=np.float64, mode="w+", shape=X.shape)
    mm[:] = X
    np.testing.assert_array_equal(kmeans_hw(mm, X[:3]).cluster, kmeans_hw(X, X[:3]).cluster)


def test_integer_bool_and_list_input():
    X = np.array([[0, 0], [10, 10], [12, 9], [-1, 1], [2, 0], [8, 10]], dtype=np.int64)
    r = kmeans_hw(X, X[:2])
    assert r.cluster.tolist() == [0, 1, 1, 0, 0, 1]
    r2 = kmeans_hw(X.tolist(), X[:2].tolist())
    np.testing.assert_array_equal(r.cluster, r2.cluster)
    B = np.array([[0, 0], [0, 1], [1, 1], [1, 1], [0, 0], [1, 0]], dtype=bool)
    rb = kmeans_hw(B, B[[0, 2]])
    rf = kmeans_hw(B.astype(np.float64), B[[0, 2]].astype(np.float64))
    np.testing.assert_array_equal(rb.cluster, rf.cluster)
    f16 = kmeans_hw(X.astype(np.float16), X[:2].astype(np.float16))
    np.testing.assert_array_equal(f16.cluster, r.cluster)


def test_one_dimensional_input_is_one_column():
    x = np.array([0.0, 1.0, 3.0, 10.0, 11.0, 13.0])
    r = kmeans_hw(x, np.array([0.0, 10.0]))
    assert r.centers.shape == (2, 1)
    assert r.cluster.tolist() == [0, 0, 0, 1, 1, 1]


# ---------------------------------------------------------------------------
# random starts
# ---------------------------------------------------------------------------
def test_integer_centers_draw_distinct_rows():
    X = np.repeat(np.array([[0.0, 0.0], [5.0, 0.0], [0.0, 7.0], [9.0, 9.0]]), 5, axis=0)
    for seed in range(20):
        r = kmeans_hw(X, 4, random_state=seed)
        assert sorted(np.bincount(r.cluster).tolist()) == [5, 5, 5, 5]
    a = kmeans_hw(X, 3, random_state=7)
    b = kmeans_hw(X, 3, random_state=np.random.default_rng(7))
    np.testing.assert_array_equal(a.cluster, b.cluster)
    with pytest.raises(HartiganWongError, match="more cluster centers than distinct data points"):
        kmeans_hw(X, 5, random_state=0)
    with pytest.raises(HartiganWongError, match="between 1 and nrow"):
        kmeans_hw(X, 0)
    with pytest.raises(HartiganWongError, match="between 1 and nrow"):
        kmeans_hw(X, 21)


def test_integer_centers_k1_and_numpy_int():
    X = _data(4)
    r = kmeans_hw(X, np.int64(1), random_state=0)
    assert r.ifault is None and r.iter == 1 and (r.cluster == 0).all()


# ---------------------------------------------------------------------------
# k = 1 (R: one cluster; the published program: ifault 3)
# ---------------------------------------------------------------------------
def test_k1_r_semantics():
    X = _data(5)
    r = kmeans_hw(X, X[:1])
    assert (r.cluster == 0).all() and r.size.tolist() == [len(X)]
    assert r.iter == 1 and r.ifault is None and r.converged
    np.testing.assert_allclose(r.centers[0], X.mean(0), rtol=1e-14)
    assert r.tot_withinss == r.withinss[0]
    assert r.betweenss == pytest.approx(0.0, abs=1e-9 * r.totss)
    assert r.stop_reason == "converged"


# ---------------------------------------------------------------------------
# warnings and the iteration convention
# ---------------------------------------------------------------------------
def test_iteration_limit_warning_and_iter():
    X = _data(6, 300, 2)
    C = X[np.argsort(X[:, 0])[:6]]
    with pytest.warns(ConvergenceWarning, match="^did not converge in 1 iteration$"):
        r = kmeans_hw(X, C, 1)
    assert r.ifault == 2 and r.iter == 2 and r.n_iter == 1 and not r.converged
    assert r.stop_reason == "max_iter"
    with pytest.warns(ConvergenceWarning, match="^did not converge in 1 iteration$"):
        r79 = kmeans_hw(X, C, 1, flavour="1979")
    assert r79.ifault == 2 and r79.iter == 1
    np.testing.assert_array_equal(r79.cluster, r.cluster)
    with pytest.warns(ConvergenceWarning, match="in 2 iterations$"):
        kmeans_hw(X, C, 2)


def test_cap_and_safety_warnings():
    from test_switch_matrix import CYCLING_X as X

    with pytest.warns(
        ConvergenceWarning, match=r"^Quick-TRANSfer stage steps exceeded maximum \(= 400\)$"
    ):
        r = kmeans_hw(X, X[:3], 10)
    # the first quick-transfer stage ends; the second one reaches 50 m = 400
    assert r.ifault == 4 and r.iter == 2 and r.stop_reason == "quick_transfer_cap"
    with pytest.warns(ConvergenceWarning, match="safety limit of 8000 steps"):
        r = kmeans_hw(X, X[:3], 10, flavour="1979")
    assert r.ifault == 5 and r.stop_reason == "quick_transfer_safety_limit"
    assert r.info["safety_limit"] == 8000 and r.info["qtran_cap"] is None
    fl = FLAVOURS["1979"].replace(safety_limit=50)
    with pytest.warns(ConvergenceWarning, match="safety limit of 50 steps"):
        assert kmeans_hw(X, X[:3], 10, flavour=fl).ifault == 5
    fl = FLAVOURS["r"].replace(qtran_cap=17)
    with pytest.warns(ConvergenceWarning, match=r"\(= 17\)"):
        assert kmeans_hw(X, X[:3], 10, flavour=fl).info["n_quick_visits"] == 16


def test_no_warning_on_convergence():
    X = _data(7)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = kmeans_hw(X, X[[0, 30, 59]], 50)
    assert r.ifault == 0 and r.converged


# ---------------------------------------------------------------------------
# result object
# ---------------------------------------------------------------------------
def test_result_fields():
    X = _data(8)
    r = kmeans_hw(X, X[[0, 30, 59]])
    assert isinstance(r, KMeansHWResult)
    assert r.cluster.dtype == np.int64 and r.size.dtype == np.int64
    assert r.flavour is FLAVOURS["r"]
    assert r.tot_withinss == pytest.approx(r.withinss.sum(), rel=1e-15)
    assert r.betweenss == r.totss - r.tot_withinss
    assert r.totss == pytest.approx(((X - X.mean(0)) ** 2).sum(), rel=1e-13)
    assert "KMeansHWResult(flavour='r'" in repr(r)
    with pytest.raises(AttributeError):
        r.iter = 3  # frozen
    assert set(r.info) >= {"n_optimal_transfers", "n_quick_transfers", "n_quick_stages"}


# ---------------------------------------------------------------------------
# flavours
# ---------------------------------------------------------------------------
def test_flavour_validation():
    with pytest.raises(ValueError, match="flavour must be one of"):
        kmeans_hw(_data(), 2, flavour="R")
    with pytest.raises(ValueError):
        Flavour("x", live_sets="exactly")
    with pytest.raises(ValueError):
        Flavour("x", qtran_cap=0)
    with pytest.raises(ValueError):
        Flavour("x", qtran_cap=True)
    with pytest.raises(ValueError):
        Flavour("x", qtran_cap="R")
    with pytest.raises(ValueError):
        Flavour("x", precision="float16")
    with pytest.raises(ValueError):
        Flavour("x", wrapper="sklearn")
    with pytest.raises(ValueError):
        Flavour("x", safety_limit=-1)
    with pytest.raises(TypeError):
        Flavour("x", quick_transfer=1)
    assert Flavour("x", qtran_cap=np.int64(5)).cap_steps(10) == 5
    # spec [HW-17]: R's cap min(2^31 - 1, 50 m); S = min(2^31 - 1, 1000 m)
    # with every cap setting while the quick-transfer stage is on
    assert FLAVOURS["r"].cap_steps(10) == 500 and FLAVOURS["r"].safety_steps(10) == 10000
    assert FLAVOURS["1979"].cap_steps(10) == 0 and FLAVOURS["1979"].safety_steps(10) == 10000
    assert Flavour("x", qtran_cap=20000).safety_steps(10) == 10000
    assert Flavour("x", quick_transfer=False, qtran_cap=None).safety_steps(10) == 0
    assert Flavour("x", quick_transfer=False).cap_steps(10) == 0
    assert Flavour("x", qtran_cap=None, safety_limit=None).safety_steps(10) == 0
    assert FLAVOURS["r"].cap_steps(10**8) == 2**31 - 1
    assert FLAVOURS["r"].safety_steps(10**8) == 2**31 - 1
    for bad in (2**62 + 1, 2**70):
        with pytest.raises(ValueError, match="2\\*\\*62"):
            Flavour("x", qtran_cap=bad)
        with pytest.raises(ValueError, match="2\\*\\*62"):
            Flavour("x", safety_limit=bad)
    assert Flavour("x", qtran_cap=2**62).cap_steps(10) == 2**62


def test_flavour_variant_keys():
    assert Flavour("x", quick_transfer=False, qtran_cap="r").variant_key() == (
        "qt=0,live=exact,cap=none,prec=f64"
    )
    assert Flavour("x", qtran_cap=9).variant_key() == "qt=1,live=exact,cap=int,prec=f64"


def test_float32_flavour_rejects_values_beyond_float32_range():
    X = _data(12)
    X[0, 0] = 1e39
    with pytest.raises(ValueError, match="float32 range"):
        kmeans_hw(X, X[[1, 30, 59]], flavour="1979-f32")
    assert kmeans_hw(X, X[[1, 30, 59]], flavour="1979").ifault in (0, 2)


def test_float32_flavour_outputs():
    X = _data(9)
    r = kmeans_hw(X, X[[0, 30, 59]], flavour="1979-f32")
    assert r.centers.dtype == np.float32 and r.withinss.dtype == np.float32
    assert r.ifault == 0
    r64 = kmeans_hw(X, X[[0, 30, 59]], flavour="1979")
    np.testing.assert_allclose(r.centers, r64.centers, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# low-level engine
# ---------------------------------------------------------------------------
def test_engine_run_contract():
    X = _data(10)
    C = X[[0, 30, 59]].copy()
    C0 = C.copy()
    o = run(X, C, 10)
    np.testing.assert_array_equal(C, C0)  # centres not modified
    assert o["fault"] == 0 and o["labels"].dtype == np.int64
    o32 = run(X.astype(np.float32), C.astype(np.float32), 10)
    assert o32["centers"].dtype == np.float32
    with pytest.raises((TypeError, ValueError)):
        run(X, C.astype(np.float32), 10)  # mixed dtypes
    with pytest.raises(ValueError):
        run(np.asfortranarray(X), C, 10)  # not C-contiguous
    with pytest.raises(ValueError):
        run(X, C, 0)
    with pytest.raises(ValueError):
        run(X, C[:, :2].copy(), 10)
    with pytest.raises(ValueError):
        run(X, C, 10, live_sets=7)
    with pytest.raises(ValueError):
        run(X, C, 10, qtran_cap=-1)
    with pytest.raises(ValueError):
        run(X, np.zeros((0, 3)), 10)
    assert run(X, C[:1].copy(), 10)["fault"] == 3
    assert run(X[:3].copy(), X[:3].copy(), 10)["fault"] == 3
    f1 = run(X, np.vstack([C, C[:1]]), 10)
    assert f1["fault"] == 1 and f1["labels"] is not None and f1["centers"] is None


def test_engine_live_codes_and_counters():
    X = _data(11, 200, 2)
    C = X[:6].copy()
    o = run(X, C, 50, True, LIVE_EXACT, 0, 0)
    assert o["n_optimal_visits"] <= o["iter"] * len(X)
    assert o["n_quick_stages"] in (o["iter"] - 1, o["iter"])
    assert o["n_optimal_transfers"] + o["n_quick_transfers"] >= 0


def test_version_consistency():
    from importlib.metadata import version

    assert hartigan_wong.__version__ == version("hartigan-wong")
    assert hartigan_wong._engine.kernels_vectorized() in (True, False)


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_engine_history_is_observation_only(fast, dtype):
    """``history=True`` (used by ``hartigan``'s developer API) reports the
    transfers of every iteration and changes nothing else."""
    X = _data(5, 300, 3).astype(dtype)
    C = X[:7].copy()
    for iter_max, cap in [(1, 0), (2, 0), (50, 0), (50, 40)]:
        a = run(X, C, iter_max, True, LIVE_EXACT, cap, 0, fast_distances=fast)
        b = run(X, C, iter_max, True, LIVE_EXACT, cap, 0, fast_distances=fast, history=True)
        assert "history" not in a
        h = b.pop("history")
        for key in a:
            if isinstance(a[key], np.ndarray):
                np.testing.assert_array_equal(a[key], b[key])
            else:
                assert a[key] == b[key], key
        assert h.dtype == np.int64 and len(h) == b["iter"]
        assert h.sum() == b["n_optimal_transfers"] + b["n_quick_transfers"]
    assert len(run(X, np.vstack([C, C[:1]]), 10, history=True)["history"]) == 0


def test_engine_exports_long_double_sum_and_version():
    """``hartigan`` 0.1 requires ``hartigan-wong`` 0.1: ``history=``, the public
    ``engine.long_double_sum`` and float32 rows with ``mu=``."""
    from importlib.metadata import version

    import hartigan_wong
    from hartigan_wong import engine

    assert hartigan_wong.__version__ == version("hartigan-wong")
    assert hartigan_wong.__version__.startswith("0.1.")
    assert "long_double_sum" in engine.__all__
    a = np.array([1e16, 1.0, -1e16, 1.0])
    s = engine.long_double_sum(a)
    # Where long double is binary64, the expectation is the plain left-to-right
    # double accumulation; Python's sum() of floats is compensated (3.12+).
    plain = 0.0
    for v in a.tolist():
        plain += v
    assert s == (2.0 if engine.long_double_digits() > 53 else plain)
