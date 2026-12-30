# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Peak-memory regression tests: no algorithm copies the
data.  float32 input is read as fl(fl64(x) - mu) by every engine (Cython
core, both Hartigan-Wong engines); float64 input is centred in place with
``copy_x=False`` and copied once (the documented centring copy) with
``copy_x=True``.

Bounds: ``EXTRA_X * X.nbytes + PER_POINT * n + SLACK`` -- a quarter of the
input for the coordinate-major final sums of the Hartigan-Wong engines (a
column group of at most 25% of the input), per-point arrays (labels, bounds,
removal costs, sample weights, k-means++ distances) and constant scratch.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import tracemalloc
import warnings

import numpy as np
import pytest

from hartigan import HartiganKMeans

ALGOS = [
    {"algorithm": "sequential"},
    {"algorithm": "sequential", "engine": "pointwise"},
    {"algorithm": "sequential", "relocate": True},
    {"algorithm": "hartigan-wong"},
    {"algorithm": "hartigan-wong-r"},
    {"algorithm": "hartigan-wong-1979"},
    {"algorithm": "hogwild"},
    {"algorithm": "hogwild", "finish": "polish"},
    {"algorithm": "smartigan"},
    {"algorithm": "smartigan*"},
]
IDS = [",".join(f"{k}={v}" for k, v in a.items()) for a in ALGOS]

EXTRA_X = 0.25
#: tracemalloc (NumPy allocations only) / resident memory, bytes per point
PER_POINT_TRACED = 160
PER_POINT_RSS = 256
SLACK_TRACED = 6 << 20
SLACK_RSS = 24 << 20


def _data(n, d, dtype):
    X = np.random.default_rng(0).standard_normal((n, d), dtype=dtype)
    X += 3.0  # off-centre: the centring is exercised
    return X


def _est(kw, copy_x):
    return HartiganKMeans(
        16, n_init=1, max_iter=4, random_state=0, copy_x=copy_x, n_threads=2, **kw
    )


@pytest.mark.parametrize("kw", ALGOS, ids=IDS)
@pytest.mark.parametrize(
    ("dtype", "copy_x"), [(np.float32, True), (np.float64, False), (np.float64, True)]
)
@pytest.mark.parametrize("d", [8, 64])
def test_peak_memory_tracemalloc(kw, dtype, copy_x, d):
    n = 40000
    X = _data(n, d, dtype)
    X0 = X.copy() if not copy_x else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _est(kw, copy_x).fit(X[:2000])  # warm-up (imports, thread team)
        tracemalloc.start()
        try:
            _est(kw, copy_x).fit(X)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    bound = EXTRA_X * X.nbytes + PER_POINT_TRACED * n + SLACK_TRACED
    if dtype == np.float64 and copy_x:
        bound += X.nbytes  # the documented centred copy
    assert peak < bound, (peak, bound, X.nbytes)
    if X0 is not None:  # copy_x=False: centred in place and restored
        np.testing.assert_allclose(X, X0, rtol=0, atol=1e-12)


_RSS_SCRIPT = textwrap.dedent(
    """
    import json, sys, warnings
    import numpy as np
    from hartigan import HartiganKMeans

    def hwm():
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024

    kw = json.loads(sys.argv[1])
    dtype = np.dtype(sys.argv[2])
    n, d, copy_x = int(sys.argv[3]), int(sys.argv[4]), sys.argv[5] == "1"
    X = np.random.default_rng(0).standard_normal((n, d), dtype=dtype)
    X += 3.0
    warnings.simplefilter("ignore")
    est = lambda: HartiganKMeans(16, n_init=1, max_iter=4, random_state=0, copy_x=copy_x,
                                 n_threads=2, **kw)
    est().fit(X[:2000])  # warm-up
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")  # reset VmHWM to the current RSS
    base = hwm()
    est().fit(X)
    print(hwm() - base, X.nbytes)
    """
)


def _rss_extra(kw, dtype, n, d, copy_x):
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            _RSS_SCRIPT,
            json.dumps(kw),
            np.dtype(dtype).name,
            str(n),
            str(d),
            "1" if copy_x else "0",
        ],
        capture_output=True,
        text=True,
        check=True,
        env=dict(os.environ),
    )
    return tuple(map(int, out.stdout.split()))


linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="VmHWM: Linux only")


def _check_rss(kw, dtype, copy_x, n=200000, d=128):
    extra, nbytes = _rss_extra(kw, dtype, n, d, copy_x)
    bound = EXTRA_X * nbytes + PER_POINT_RSS * n + SLACK_RSS
    if np.dtype(dtype) == np.float64 and copy_x:
        bound += nbytes
    assert extra < bound, (extra, bound, nbytes)


@linux_only
@pytest.mark.parametrize("kw", [ALGOS[0], ALGOS[3], ALGOS[4]], ids=[IDS[0], IDS[3], IDS[4]])
def test_peak_rss_float32(kw):
    """Resident memory (C allocations included) in a fresh process (a float64
    copy of the data would be twice the input: far above the bound)."""
    _check_rss(kw, np.float32, True)


@linux_only
@pytest.mark.slow
@pytest.mark.parametrize("kw", ALGOS, ids=IDS)
@pytest.mark.parametrize(
    ("dtype", "copy_x"), [(np.float32, True), (np.float64, False), (np.float64, True)]
)
def test_peak_rss_every_algorithm(kw, dtype, copy_x):
    _check_rss(kw, dtype, copy_x)


@pytest.mark.parametrize(
    ("dtype", "kw", "writeable"),
    [
        (np.float64, {}, True),
        (np.float64, {"copy_x": False, "center": False}, True),
        (np.float32, {"copy_x": False}, True),
        (np.float64, {"copy_x": False}, False),
    ],
)
def test_callable_init_is_called_when_its_restart_starts(dtype, kw, writeable):
    """X not centred in place (copy_x=True, no centring, float32, read-only
    X): a callable init is called when its restart starts, so one array of
    initial centres is held at a time (not n_init of them)."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(24, 4096)).astype(dtype)
    X.setflags(write=writeable)
    k = 16

    def init(x, k, random_state):
        return x[random_state.choice(len(x), k, replace=False)]

    def peak(n_init):
        km = HartiganKMeans(
            k, init=init, n_init=n_init, max_iter=2, random_state=0, n_threads=1, **kw
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            km.fit(X)  # warm-up
            tracemalloc.start()
            try:
                km.fit(X)
                return tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()

    one = k * X.shape[1] * 8  # bytes of one array of initial centres
    assert peak(16) - peak(2) < 4 * one


def test_score_with_a_zero_weight_does_not_copy_X():
    """A zero weight in score: no copy of X (of its positive-weight rows)."""
    X = np.random.default_rng(0).normal(size=(16384, 256))
    km = HartiganKMeans(8, n_init=1, max_iter=2, random_state=0, n_threads=1).fit(X[:512])
    w = np.ones(len(X))
    w[0] = 0.0
    km.score(X, sample_weight=w)  # warm-up
    tracemalloc.start()
    try:
        km.score(X, sample_weight=w)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < X.nbytes / 8


def test_score_of_perfectly_fitted_wide_data():
    """SSE exactly 0 (every row equals its centre), wide rows: score checks
    the rows against their centres in small blocks, not in a copy of X."""
    X = np.zeros((128, 8192))
    km = HartiganKMeans(2, n_init=1, random_state=0, n_threads=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        km.fit(X)
    km.score(X)  # warm-up
    tracemalloc.start()
    try:
        assert km.score(X) == 0.0 == km.score(X, sample_weight=np.ones(len(X)))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < X.nbytes / 4


@pytest.mark.parametrize("shape", [(128, 8192), (4096, 256)])
@pytest.mark.parametrize("weighted", [False, True])
def test_fit_of_perfectly_fitted_data(shape, weighted):
    """Every row at its centre (the float filter of the exact check decides
    nothing): the exact check reads the rows in small blocks, not in copies
    of X."""
    X = np.zeros(shape)
    w = np.ones(shape[0]) if weighted else None
    km = HartiganKMeans(2, n_init=1, random_state=0, n_threads=1, center=False, copy_x=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        km.fit(X, sample_weight=w)  # warm-up
        tracemalloc.start()
        try:
            km.fit(X, sample_weight=w)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    assert km.hartigan_stable_
    assert peak < EXTRA_X * X.nbytes + PER_POINT_TRACED * shape[0] + SLACK_TRACED


def test_perfect_fit_with_a_centre_per_row():
    """Every row its own centre (inertia 0, n = k = 2048): the SSE of the
    returned partition reads each row against its own centre, not a matrix
    of rows by centres (32 MiB here)."""
    X = np.arange(2048.0)[:, None]
    km = HartiganKMeans(len(X), init=X, n_init=1, center=False, copy_x=False, n_threads=1)
    km.fit(X)  # warm-up
    tracemalloc.start()
    try:
        km.fit(X)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert km.inertia_ == 0.0
    assert peak < 2 * 2**20


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_own_sqdist_matches_the_pairwise_kernel(dtype):
    """``_own_sqdist`` gives, bit for bit, the pairwise kernel's distance of
    each row to its own centre (rows at their centre, rows off it, labels
    in any order, more rows than one block)."""
    from hartigan._dispatch import core
    from hartigan._kmeans import _own_sqdist

    rng = np.random.default_rng(0)
    for n, d, k in [(5000, 3, 7), (300, 40, 300), (64, 1, 2)]:
        C = rng.standard_normal((k, d)).astype(dtype).astype(np.float64)
        labels = rng.integers(0, k, n).astype(np.int32)
        X = (C[labels] + (rng.random((n, 1)) < 0.5) * rng.standard_normal((n, d))).astype(dtype)
        C = np.ascontiguousarray(C)
        want = np.asarray(core.pairwise_sqdist(X, C, 1))[np.arange(n), labels]
        got = _own_sqdist(X, C, labels, 1)
        assert np.array_equal(got, want)
        assert (got == 0).any() and (got > 0).any()


@pytest.mark.parametrize("method", ["score", "transform"])
def test_exact_matches_of_wide_rows_need_no_rational_copy(method):
    """Rows equal to their centres (squared distance exactly 0), wide rows:
    score and transform recognise them without rational copies of the
    centres."""
    C = np.zeros((16, 8192))
    C[:, 0] = np.arange(len(C))
    X = C[np.arange(128) % len(C)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        km = HartiganKMeans(
            len(C), init=C.copy(), n_init=1, random_state=0, n_threads=1, center=False
        ).fit(X)
    f = getattr(km, method)
    f(X)  # warm-up
    tracemalloc.start()
    try:
        got = f(X)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    if method == "score":
        assert got == 0.0
    else:
        assert np.array_equal(got, np.abs(X[:, :1] - km.cluster_centers_[:, 0]))
    assert peak < X.nbytes / 4
