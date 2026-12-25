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
