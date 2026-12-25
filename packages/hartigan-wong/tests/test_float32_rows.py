# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""float32 data without a float64 copy.

The binary64 flavours read float32 rows as fl(fl64(x_j) - mu_j) inside the
engine (``mu`` = 0 for :func:`kmeans_hw`: fl64(x) is exact, R's
``as.double``).  Every output must be bitwise that of the run on the float64
copy, and the peak memory must stay a small fraction of the input.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import tracemalloc

import numpy as np
import pytest

from hartigan_wong import FLAVOURS, kmeans_hw
from hartigan_wong import _engine as E

SIMD = ["scalar", "sse2/neon", "avx2", "avx512"]


def _same_run(a, b):
    assert a["fault"] == b["fault"] and a["iter"] == b["iter"]
    assert a["fast"] == b["fast"]
    for key in ("labels", "size", "history"):
        if a.get(key) is None:
            assert b.get(key) is None
        else:
            np.testing.assert_array_equal(a[key], b[key])
    for key in ("centers", "withinss"):
        if a[key] is None:
            assert b[key] is None
        else:
            assert a[key].dtype == b[key].dtype == np.float64
            assert a[key].tobytes() == b[key].tobytes()
    for key in (
        "n_optimal_transfers",
        "n_quick_transfers",
        "n_optimal_visits",
        "n_quick_visits",
        "n_quick_stages",
    ):
        assert a[key] == b[key]


def _data(kind, m, d, seed):
    rng = np.random.default_rng([11, seed])
    if kind == "normal":
        X = rng.normal(size=(m, d))
    elif kind == "lattice":  # many exact ties
        X = rng.integers(0, 3, size=(m, d)) + 1e3
    else:  # large offset: cancellation in x - c
        X = rng.normal(size=(m, d)) * 1e4 + 5e4
    return X.astype(np.float32)


@pytest.fixture
def all_simd_levels():
    old = E.simd_level()
    yield [lv for lv in SIMD if E.set_simd_level(lv) == lv]
    E.set_simd_level(old)


# shapes: exact lanes only (small d), fast single distances (d >= 64), fast
# scans (d >= 128), remainders of every vector width, wide lane blocks (k > 16)
SHAPES = [
    (500, 2, 3),
    (700, 7, 12),
    (500, 33, 9),
    (400, 64, 40),
    (300, 131, 5),
    (250, 600, 20),
    (150, 1030, 3),
    (300, 16, 70),
]


@pytest.mark.parametrize(("m", "d", "k"), SHAPES)
@pytest.mark.parametrize("kind", ["normal", "lattice", "offset"])
def test_engine_float32_rows_equal_float64_copy(m, d, k, kind, all_simd_levels):
    X = _data(kind, m, d, m + d + k)
    rng = np.random.default_rng(m * d)
    for lv in all_simd_levels:
        E.set_simd_level(lv)
        for mu in (None, X.astype(np.float64).mean(axis=0)):
            X64 = X.astype(np.float64) if mu is None else X.astype(np.float64) - mu
            C = X64[rng.choice(m, k, replace=False)].copy()
            for fd in ("auto", True, False, "single"):
                for scale in (1.0, 1e6):  # 1e6: forces the exact fallbacks
                    a = E.run(
                        X64,
                        C,
                        40,
                        True,
                        1,
                        0,
                        0,
                        fast_distances=fd,
                        fast_error_scale=scale,
                        history=True,
                    )
                    b = E.run(
                        X,
                        C,
                        40,
                        True,
                        1,
                        0,
                        0,
                        fast_distances=fd,
                        fast_error_scale=scale,
                        history=True,
                        mu=mu,
                    )
                    _same_run(a, b)


@pytest.mark.parametrize("live", [E.LIVE_OFF, E.LIVE_EXACT, E.LIVE_BURKARDT])
def test_engine_float32_rows_switches_and_faults(live):
    X = _data("lattice", 600, 5, 1)
    X64 = X.astype(np.float64)
    for C in (X64[[0, 1, 2, 3]].copy(), X64[[0, 0, 5, 9]].copy()):  # 2nd: fault 1
        for quick, cap in ((True, 0), (False, 0), (True, 7)):
            a = E.run(X64, C, 25, quick, live, cap, 0, history=True)
            b = E.run(X, C, 25, quick, live, cap, 0, history=True)
            _same_run(a, b)
    a = E.run(X64, X64[:600].copy(), 5)  # k = m: fault 3
    b = E.run(X, X64[:600].copy(), 5)
    assert a["fault"] == b["fault"] == 3


def test_engine_float32_rows_small_scratch():
    """The coordinate-major final sums in several column groups."""
    X = _data("normal", 900, 40, 3)
    X64 = X.astype(np.float64)
    C = X64[:6].copy()
    old = E._set_scratch_bytes(1)
    try:
        a = E.run(X64, C, 20)
        b = E.run(X, C, 20)
    finally:
        E._set_scratch_bytes(old)
    _same_run(a, b)
    assert E.run(X, C, 20)["withinss"].tobytes() == b["withinss"].tobytes()


def test_engine_mixed_dtypes_and_mu_rules():
    X = _data("normal", 50, 3, 4)
    C64 = X[:3].astype(np.float64)
    with pytest.raises(TypeError, match="float64 but centers are float32"):
        E.run(X.astype(np.float64), C64.astype(np.float32), 5)
    with pytest.raises(ValueError, match="mu is only accepted"):
        E.run(X.astype(np.float64), C64, 5, mu=np.zeros(3))
    with pytest.raises(ValueError, match="mu is only accepted"):
        E.run(X, C64.astype(np.float32), 5, mu=np.zeros(3))
    with pytest.raises(ValueError, match="mu must have shape"):
        E.run(X, C64, 5, mu=np.zeros(4))
    # mu = 0 is the same as no mu (x - 0 is exact, also for -0)
    X[0, 0] = -0.0
    _same_run(E.run(X, C64, 5, history=True), E.run(X, C64, 5, history=True, mu=np.zeros(3)))


def test_single_cluster_and_totss_read_float32():
    X = _data("offset", 1000, 37, 5)
    c1, w1 = E.single_cluster_r(X.astype(np.float64))
    c2, w2 = E.single_cluster_r(X, precision=np.float64)
    assert c1.tobytes() == c2.tobytes() and w1.tobytes() == w2.tobytes()
    c3, w3 = E.single_cluster_r(X)
    assert c3.dtype == w3.dtype == np.float32
    with pytest.raises(TypeError):
        E.single_cluster_r(X.astype(np.float64), precision=np.float32)
    assert E.column_major_sq_sum_r(X) == E.column_major_sq_sum_r(X.astype(np.float64))


def _same_result(a, b):
    np.testing.assert_array_equal(a.cluster, b.cluster)
    assert a.centers.dtype == b.centers.dtype
    assert a.centers.tobytes() == b.centers.tobytes()
    assert a.withinss.tobytes() == b.withinss.tobytes()
    for f in ("totss", "tot_withinss", "betweenss", "iter", "ifault"):
        assert getattr(a, f) == getattr(b, f), f
    np.testing.assert_array_equal(a.size, b.size)
    assert a.info == b.info


@pytest.mark.parametrize("flavour", sorted(FLAVOURS))
@pytest.mark.parametrize(("m", "d", "k"), [(400, 3, 5), (300, 70, 4), (200, 140, 9), (300, 4, 1)])
def test_kmeans_hw_float32_input_equals_float64_copy(flavour, m, d, k):
    X = _data("offset" if d < 100 else "normal", m, d, 7 + k)
    C = X[np.random.default_rng(k).choice(m, k, replace=False)]
    if k == 1 and FLAVOURS[flavour].wrapper != "r":
        return  # k = 1 is ifault 3 there
    with np.errstate(all="ignore"):
        a = kmeans_hw(X, C, 30, flavour=flavour)
        b = kmeans_hw(X.astype(np.float64), C.astype(np.float64), 30, flavour=flavour)
    _same_result(a, b)
    # an integer k draws the same rows
    if k > 1:
        a = kmeans_hw(X, k, 30, flavour=flavour, random_state=3)
        b = kmeans_hw(X.astype(np.float64), k, 30, flavour=flavour, random_state=3)
        _same_result(a, b)


def test_kmeans_hw_float32_non_contiguous_and_readonly():
    X = _data("normal", 300, 6, 9)
    ref = kmeans_hw(X, X[:4])
    Xr = X.copy()
    Xr.setflags(write=False)
    _same_result(kmeans_hw(Xr, X[:4]), ref)
    _same_result(kmeans_hw(np.asfortranarray(X), X[:4]), ref)
    _same_result(kmeans_hw(np.repeat(X, 2, axis=1)[:, ::2], X[:4]), ref)
    Xn = X.copy()
    Xn[3, 2] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        kmeans_hw(Xn, X[:4])


# ---------------------------------------------------------------------------
# peak memory
# ---------------------------------------------------------------------------
#: allowance per point: labels, second-nearest, removal-cost revision (int64),
#: removal-cost interval (2 x float64), the coordinate-major scratch (one
#: float64 column) and the R wrapper's per-point arrays
PER_POINT = 64
SLACK = 1 << 20


def _bound(X):
    return X.nbytes // 4 + PER_POINT * X.shape[0] + SLACK


@pytest.mark.parametrize("flavour", sorted(FLAVOURS))
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("d", [2, 64])
def test_peak_memory_tracemalloc(flavour, dtype, d):
    """NumPy allocations during a run (tracemalloc): no copy of the data --
    at most a quarter of the input besides per-point arrays.  The binary32
    flavour converts float64 input to a float32 copy (half the input; the
    published program computes in binary32) -- that one case is allowed."""
    m = 60000
    X = np.random.default_rng(0).standard_normal((m, d), dtype=dtype)
    C = X[:: m // 8][:8].copy()
    kmeans_hw(X[:500], C, 2, flavour=flavour)  # warm-up
    tracemalloc.start()
    try:
        with np.errstate(all="ignore"):
            kmeans_hw(X, C, 3, flavour=flavour)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    bound = _bound(X)
    if FLAVOURS[flavour].precision == "float32" and dtype == np.float64:
        bound += X.nbytes // 2
    assert peak < bound, (peak, bound, X.nbytes)


_RSS_SCRIPT = textwrap.dedent(
    """
    import sys, warnings
    import numpy as np
    from hartigan_wong import kmeans_hw

    def hwm():
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024

    dtype = np.dtype(sys.argv[1])
    m, d = int(sys.argv[2]), int(sys.argv[3])
    X = np.random.default_rng(0).standard_normal((m, d), dtype=dtype)
    C = X[:: m // 8][:8].copy()
    warnings.simplefilter("ignore")
    kmeans_hw(X[:1000], C, 2)  # warm-up
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")  # reset VmHWM to the current RSS
    except OSError:
        print("skip")
        sys.exit(0)
    base = hwm()
    kmeans_hw(X, C, 3)
    print(hwm() - base, X.nbytes)
    """
)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="VmHWM: Linux only")
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_peak_rss(dtype):
    """Peak resident memory of a run (C allocations included), in a fresh
    process: per-point state only, nothing proportional to the input -- the
    coordinate-major final sums reuse the run's dead per-point arrays, and
    totss gathers at most 32 bytes per row."""
    m, d = 400000, 64
    out = subprocess.run(
        [sys.executable, "-c", _RSS_SCRIPT, dtype, str(m), str(d)],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "HARTIGAN_WONG_SIMD": ""},
    )
    if out.stdout.strip() == "skip":
        pytest.skip("cannot reset VmHWM (/proc/self/clear_refs)")
    extra, nbytes = map(int, out.stdout.split())
    bound = 48 * m + (8 << 20)
    assert extra < bound, (extra, bound, nbytes)
