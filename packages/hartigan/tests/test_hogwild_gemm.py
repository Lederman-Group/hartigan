# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""``hogwild_engine="gemm"``: the screen's bound is sound, and whole runs are
bit-identical to ``hogwild_engine="direct"`` (same draws, transfers, labels,
iterations and returned values; only the engines' work counters differ)."""

import os
import warnings

import numpy as np
import pytest
from hartigan_testkit.datasets import DATASETS

from hartigan import HartiganKMeans, _dispatch
from hartigan._kmeans import resolve_hogwild_engine
from hartigan.backends import CPUBackend

N_DIFF = int(os.environ.get("HK_GEMM_DIFF_N", "80"))

#: not part of the result: the engines' work counters, the engine itself,
#: the batched polish's drift certificates (d >= 4096; they start from the
#: engine's bounds) and its switches to pointwise on a loaded machine
_DIAGNOSTICS = {"n_skip_live", "n_skip_bound", "n_partial", "n_full", "hogwild_engine"}
_DIAGNOSTICS |= {"n_certified", "n_engine_fallbacks"}
_DIAGNOSTICS |= {"phases", "summary"}  # wall times; the engine's name


# ---------------------------------------------------------------- the bound
def _relevant_pruned(X, k, labels, w=None, shifted=True, mu=None):
    """Per screen precision: (clusters removed although the transfer test
    would evaluate them, mean candidates per screened point)."""
    core = _dispatch.core
    rows = X if X.dtype == np.float64 else X.astype(np.float64) - (0.0 if mu is None else mu)
    out = {}
    for f64 in (False, True):
        keep, bound, C = core.gemm_screen(X, w, labels, k, shifted, f64, mu)
        D = core.pairwise_sqdist(np.ascontiguousarray(rows), C, 1)  # the core's distances
        screened = ~np.isnan(bound).all(1)
        out[f64] = (int(((bound > D) & (keep == 0)).sum()), keep[screened].sum(1).mean())
    return out


def _partition(n, k, seed):
    r = np.random.default_rng(seed)
    labels = r.integers(k, size=n).astype(np.int32)
    labels[r.permutation(n)[:k]] = np.arange(k, dtype=np.int32)
    return labels


def _mixture(n, d, k, seed, scale=1.0, offset=0.0, noise=1.0):
    r = np.random.default_rng(seed)
    C = r.normal(size=(k, d)) * 2.0
    lab = r.integers(k, size=n)
    return np.ascontiguousarray((C[lab] + noise * r.normal(size=(n, d))) * scale + offset), lab


@pytest.mark.parametrize(
    ("n", "d", "k", "scale", "offset", "shifted"),
    [
        (400, 2000, 8, 1.0, 0.0, True),
        (400, 2000, 8, 1.0, 1e4, False),  # float32 cancellation: |x| >> |x - c|
        (200, 20000, 4, 1.0, 1e3, False),  # large d and an offset
        (300, 64, 150, 1.0, 1e6, False),  # k >= n / 2, offset
        (300, 32, 6, 1e-20, 0.0, True),  # extreme scales: float32 range
        (300, 32, 6, 1e20, 0.0, True),
    ],
)
def test_bound_is_sound(n, d, k, scale, offset, shifted):
    """No cluster that the transfer test would evaluate (computed distance
    below its abandoning bound) is removed, by either screen; with the
    core's state from labels that are a near-tie everywhere (random)."""
    X, _ = _mixture(n, d, k, 1, scale, offset)
    if shifted:
        X = np.ascontiguousarray(X - X.mean(0))
    for seed in range(2):
        labels = _partition(n, k, seed)
        res = _relevant_pruned(X, k, labels, shifted=shifted)
        assert res[False][0] == 0 and res[True][0] == 0, res
        X32 = X.astype(np.float32)  # float32 rows read as fl64(x) - mu
        mu = X32.astype(np.float64).mean(0) if shifted else None
        res = _relevant_pruned(X32, k, labels, shifted=shifted, mu=mu)
        assert res[False][0] == 0 and res[True][0] == 0, res


@pytest.mark.parametrize("kind", ["uniform", "integer", "void"])
def test_bound_is_sound_with_weights(kind):
    X, _ = _mixture(500, 300, 12, 2)
    X = np.ascontiguousarray(X - X.mean(0))
    r = np.random.default_rng(3)
    w = {
        "uniform": r.uniform(0.1, 3.0, 500),
        "integer": r.integers(1, 4, 500).astype(float),
        "void": 10.0 ** r.uniform(-30, 3, 500),  # some error bounds are void
    }[kind]
    res = _relevant_pruned(X, 12, _partition(500, 12, 4), w=w)
    assert res[False][0] == 0 and res[True][0] == 0, res


def test_bound_with_ties_and_duplicates():
    r = np.random.default_rng(5)
    X = r.integers(0, 3, size=(300, 4)).astype(np.float64)
    X = np.ascontiguousarray(np.concatenate([X, X[:100]]) - 1.0)
    res = _relevant_pruned(X, 9, _partition(400, 9, 6))
    assert res[False][0] == 0 and res[True][0] == 0, res


def test_bound_at_the_float64_range_limits():
    """Nothing non-finite removes a cluster: squared norms near the float64
    maximum (the float64 screen's q + t overflows) and data below 2^-1024
    (sigma would overflow)."""
    r = np.random.default_rng(6)
    n, d, k = 200, 64, 12
    a = 2.0**511.5 / np.sqrt(d)
    C = r.normal(size=(k, d)) * a * 3e-14
    X = np.ascontiguousarray(a + C[r.integers(k, size=n)] + r.normal(size=(n, d)) * a * 1e-14)
    res = _relevant_pruned(X, k, _partition(n, k, 1), shifted=False)
    assert res[False][0] == 0 and res[True][0] == 0, res
    for scale in (1e-310, 1e-315):
        X = np.ascontiguousarray(r.normal(size=(300, 2)) * scale)
        res = _relevant_pruned(X, 11, _partition(300, 11, 2), shifted=False)
        assert res[False][0] == 0 and res[True][0] == 0, res
    for offset, spread in ((1e160, 1e120), (1e200, 1e140)):  # sigma clamped at 2^-511
        X = np.ascontiguousarray(offset + r.normal(size=(300, 8)) * spread)
        res = _relevant_pruned(X, 11, _partition(300, 11, 3), shifted=False)
        assert res[False][0] == 0 and res[True][0] == 0, res


def test_bound_with_tiny_distances_and_weights():
    """Distances near the subnormal range with weights: SH / w and the
    core's own roundings of its abandoning bound are not whole ulps (a
    cluster at D = 0.993 x the bound must not be removed)."""
    W, w2, wl, y = (
        334.21744189409907,
        319.421066093333,
        0.052407259221733074,
        1.4313168425485046e-159,
    )
    X = np.array([[0.0], [0.0], [y]])
    w = np.array([W, w2, wl])
    labels = np.array([0, 0, 1], np.int32)
    res = _relevant_pruned(X, 2, labels, w=w, shifted=False)
    assert res[False][0] == 0 and res[True][0] == 0, res
    r = np.random.default_rng(0)
    for _ in range(40):  # y just inside the abandoning bound of cluster 1 for point 0
        W, rho, wl = 10.0 ** r.uniform(2, 12), r.uniform(1.0, 3.0), 10.0 ** r.uniform(-3, 0)
        w = np.array([W, W / rho, wl])
        bound = _dispatch.core.gemm_screen(
            np.array([[0.0], [0.0], [1e-157]]), w, labels, 2, False, False, None
        )[1][0, 1]
        for m in np.linspace(0.97, 1.0, 13):
            X = np.array([[0.0], [0.0], [np.sqrt(bound * m)]])
            res = _relevant_pruned(X, 2, labels, w=w, shifted=False)
            assert res[False][0] == 0 and res[True][0] == 0, (W, rho, wl, m, res)


def test_screen_prunes():
    """At a good partition of separated clusters the screens leave about
    the clusters that the transfer test evaluates (not every cluster)."""
    X, lab = _mixture(2000, 256, 40, 7, noise=0.5)
    X = np.ascontiguousarray(X - X.mean(0))
    res = _relevant_pruned(X, 40, lab.astype(np.int32))
    assert res[False][0] == 0 and res[True][0] == 0
    assert res[False][1] < 2 and res[True][1] < 2, res


# ---------------------------------------------------------------- whole runs
def _problem(seed: int):
    """``(X, w, labels, k, mu, params)``: a random hogwild run of the backend
    API; data kinds, weights, shapes and parameters vary with the seed."""
    r = np.random.default_rng(seed)
    n = int(r.integers(4, 1500))
    d = int(r.choice([1, 2, 3, 8, 17, 64, 129, 300, 1000, 2500]))
    k = int(r.integers(2, max(3, min(n, 60))))
    if seed % 10 == 9:  # d > 4096 (the batched polish's drift certificates), few points
        n, d = int(r.integers(4, 14)), 6000
        k = int(r.integers(2, n))
    if seed % 11 == 0:
        k = max(2, n // 2 + int(r.integers(0, max(1, n // 2))))  # k >= n / 2
    elif seed % 13 == 0:
        k = 2
    kind = seed % 6
    C = r.normal(size=(k, d)) * r.choice([0.5, 2.0, 6.0])
    X = C[r.integers(k, size=n)] + r.normal(size=(n, d))
    if kind == 1:  # integers: ties, duplicates
        X = np.clip(np.round(X * 4 + 40), 0, 255)
    elif kind == 2:  # an offset far from the origin (with and without centring)
        X = X + 1e4
    elif kind == 3:  # few distinct rows
        X = X[r.integers(min(n, 5), size=n)]
    elif kind == 4:  # extreme scales
        X = X * 10.0 ** r.choice([-20, -5, 5, 20])
    dtype = np.float32 if seed % 2 else np.float64
    X = np.ascontiguousarray(X.astype(dtype))
    w = None
    if seed % 3 == 0:
        w = [
            r.uniform(0.1, 3.0, n),
            r.integers(1, 4, n).astype(float),
            10.0 ** r.uniform(-30, 3, n),
        ][seed % 9 // 3]
    shifted = bool(seed % 7 != 0)
    mu = None
    if dtype == np.float32:
        mu = X.astype(np.float64).mean(0) if shifted else np.zeros(d)
    elif shifted:
        X = np.ascontiguousarray(X - X.mean(0))
    params = {
        "algorithm": "hogwild",
        "max_iter": int(r.choice([3, 50, 300])),
        "hogwild_key": int(r.integers(2**63)),
        "order_key": int(r.integers(2**63)),
        "shifted": shifted,
        "finish": str(r.choice(["certify", "polish"])),
        "batch_fraction": float(r.choice([0.1, 0.5, 0.75, 1.0])),
        "patience": int(r.choice([0, 0, 1, 4])),
        "tie_tol": float(r.choice([0.0, 0.0, 1e-6])),
        "track_sse": bool(seed % 4 == 0),
        "n_threads": int(r.choice([1, 2, 3])),
        "tol": float(r.choice([0.0, 0.0, 0.0, 1e-3])),
        "stall_fraction": float(r.choice([0.0, 0.0, 0.02])),
    }
    labels = r.integers(k, size=n).astype(np.int32)
    labels[r.permutation(n)[:k]] = np.arange(k, dtype=np.int32)
    return X, w, labels, k, mu, params


def _mismatches(a, b) -> list[str]:
    """Fields in which two backend results differ (bit for bit)."""
    out = [f for f in a.info if f not in _DIAGNOSTICS and not _same(a.info[f], b.info.get(f))]
    for f in ("labels", "centers", "inertia", "n_iter", "converged", "hartigan_stable"):
        if not _same(getattr(a, f), getattr(b, f)):
            out.append(f)
    return out


def _same(u, v) -> bool:
    return np.array_equal(np.asarray(u), np.asarray(v), equal_nan=np.asarray(u).dtype.kind == "f")


def _run(X, w, labels, k, mu, params, engine):
    return CPUBackend().run(X, w, labels.copy(), k, dict(params, hogwild_engine=engine), mu=mu)


@pytest.mark.parametrize("seed", range(N_DIFF))
def test_identical_to_direct(seed):
    X, w, labels, k, mu, params = _problem(seed)
    a = _run(X, w, labels, k, mu, params, "direct")
    b = _run(X, w, labels, k, mu, params, "gemm")
    assert not _mismatches(a, b)


def test_identical_on_an_early_polish():
    """Many transfers in the exact polish after the passes (finish="polish",
    patience 1): the engine leaves valid per-point bookkeeping behind."""
    for seed in range(6):
        X, w, labels, k, mu, params = _problem(seed)
        params.update(finish="polish", patience=1, batch_fraction=0.1, max_iter=300)
        a = _run(X, w, labels, k, mu, params, "direct")
        b = _run(X, w, labels, k, mu, params, "gemm")
        assert not _mismatches(a, b), seed


def test_identical_at_the_float64_range_limits():
    """Uncentred data with squared norms near the float64 maximum (some
    distances finite, the float64 screen's q + t not; estimator) and data
    below 2^-1024 (backend API)."""
    r = np.random.default_rng(0)
    n, d, k = 400, 256, 16
    a = 2.0**511.5 / np.sqrt(d)
    C = r.normal(size=(k, d)) * a * 3e-14
    X = np.ascontiguousarray(a + C[r.integers(k, size=n)] + r.normal(size=(n, d)) * a * 1e-14)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # an inf inertia_
        fits = [
            _fits(X, None, e, n_threads=1, n_init=1, center=False, n_clusters=k, random_state=4)
            for e in ("direct", "gemm")
        ]
    assert _same_fit(*fits)
    X = np.ascontiguousarray(np.r_[np.linspace(1, 2, 20), -np.linspace(1, 2, 20)][:, None] * 1e-310)
    labels = (X[:, 0] < 0).astype(np.int32)
    params = {"algorithm": "hogwild", "max_iter": 50, "hogwild_key": 1, "order_key": 2}
    params.update(shifted=False, finish="certify", batch_fraction=1.0, patience=1, n_threads=1)
    params.update(tie_tol=0.0, tol=0.0, stall_fraction=0.0)
    a, b = (_run(X, None, labels, 2, None, params, e) for e in ("direct", "gemm"))
    assert not _mismatches(a, b)
    # tiny distances with weights (gemm must not certify a partition that is not)
    X = np.array([[0.0], [0.0], [1.4313168425485046e-159]])
    w = np.array([334.21744189409907, 319.421066093333, 0.052407259221733074])
    labels = np.array([0, 0, 1], np.int32)
    a, b = (_run(X, w, labels, 2, None, params, e) for e in ("direct", "gemm"))
    assert not _mismatches(a, b)


def test_overflowing_inertia_is_inf():
    """Finite distances and per-cluster SSEs whose sum overflows: inertia_
    is inf (with a warning), for both engines."""
    s = np.sqrt(6e306)
    X = np.repeat([-s, s, 3 * s, 5 * s], 10)[:, None]
    for engine in ("direct", "gemm"):
        with pytest.warns(RuntimeWarning, match="inertia_ overflows"):
            km = HartiganKMeans(
                2,
                algorithm="hogwild",
                hogwild_engine=engine,
                init=np.array([[0.0], [4 * s]]),
                n_init=1,
                center=False,
                random_state=0,
            ).fit(X)
        assert km.inertia_ == np.inf and np.array_equal(km.labels_, np.repeat([0, 1], 20))


def _fits(X, w, engine, n_threads=2, **kw):
    kw = dict(dict(n_clusters=8, random_state=0, n_init=2), **kw)
    km = HartiganKMeans(algorithm="hogwild", hogwild_engine=engine, n_threads=n_threads, **kw)
    return km.fit(X, sample_weight=w)


def _same_fit(a, b, ignore=()) -> bool:
    keys = set(a.fit_info_) - _DIAGNOSTICS - set(ignore)
    return (
        np.array_equal(a.labels_, b.labels_)
        and np.array_equal(a.cluster_centers_, b.cluster_centers_)
        and a.inertia_ == b.inertia_
        and a.n_iter_ == b.n_iter_
        and a.converged_ == b.converged_
        and a.hartigan_stable_ == b.hartigan_stable_
        and all(_same(a.fit_info_[f], b.fit_info_[f]) for f in keys)
    )


@pytest.mark.parametrize("name", sorted(DATASETS))
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_identical_on_testkit_datasets(name, dtype):
    """The testkit's named datasets through the estimator (k-means++ seeds,
    centring, weights, both finishes)."""
    ds = DATASETS[name]
    X = ds.load()[0].astype(dtype)
    w = np.random.default_rng(0).uniform(0.5, 2.0, len(X))
    for finish, weights in (("certify", None), ("polish", w)):
        a = _fits(X, weights, "direct", n_clusters=ds.k, finish=finish)
        b = _fits(X, weights, "gemm", n_clusters=ds.k, finish=finish)
        assert _same_fit(a, b), (finish, weights is None)
        assert (a.fit_info_["hogwild_engine"], b.fit_info_["hogwild_engine"]) == ("direct", "gemm")


def test_threads_do_not_change_results():
    X, _ = _mixture(3000, 200, 24, 8, noise=3.0)
    fits = [_fits(X, None, "gemm", n_threads=t, n_clusters=24) for t in (1, 2, 5)]
    fits.append(_fits(X, None, "direct", n_threads=3, n_clusters=24))
    # the thread count, and the sequential engine it selects ("auto")
    assert all(_same_fit(fits[0], f, ignore=("n_threads", "engine")) for f in fits[1:])


def test_blas_runs_on_one_thread():
    """During a fit, SciPy's BLAS is limited to one thread per call (the
    native pool's workers call it concurrently), where threadpoolctl can
    control it (not Apple's Accelerate, SciPy's BLAS on macOS)."""
    import scipy.linalg.cython_blas  # noqa: F401  (loads SciPy's BLAS)
    from threadpoolctl import threadpool_info

    if not [i for i in threadpool_info() if i["user_api"] == "blas"]:
        pytest.skip("threadpoolctl controls no BLAS library here")
    seen = []

    def cb(phase, it, moves, sse):
        seen.extend(i["num_threads"] for i in threadpool_info() if i["user_api"] == "blas")

    X, w, labels, k, mu, params = _problem(5)
    CPUBackend().run(X, w, labels, k, dict(params, hogwild_engine="gemm"), callback=cb, mu=mu)
    assert seen and set(seen) == {1}


def test_overlapping_fits_restore_blas_threads():
    """The process-wide limit is reference-counted: after overlapping gemm
    fits in two Python threads, BLAS has its original thread count."""
    import threading
    import time

    from threadpoolctl import threadpool_info

    def blas():
        return [i["num_threads"] for i in threadpool_info() if i["user_api"] == "blas"]

    before = blas()
    r = np.random.default_rng(0)
    Xa, Xb = r.normal(size=(20000, 64)), r.normal(size=(3000, 64))

    def fit(X):
        HartiganKMeans(
            40, algorithm="hogwild", hogwild_engine="gemm", random_state=0, n_threads=2
        ).fit(X)

    ta = threading.Thread(target=fit, args=(Xa,))
    ta.start()
    time.sleep(0.2)
    tb = threading.Thread(target=fit, args=(Xb,))
    tb.start()
    ta.join()
    tb.join()
    assert blas() == before


def test_missing_scipy_blas():
    """A clear error if SciPy's BLAS capsules are missing (simulated in a
    fresh interpreter: the pointers are bound once per process)."""
    import subprocess
    import sys

    code = (
        "import sys, types, numpy as np; from hartigan import HartiganKMeans\n"
        "fake = types.ModuleType('scipy.linalg.cython_blas'); fake.__pyx_capi__ = {}\n"
        "sys.modules['scipy.linalg.cython_blas'] = fake\n"
        "X = np.random.default_rng(0).normal(size=(300, 5))\n"
        "HartiganKMeans(4, algorithm='hogwild', hogwild_engine='gemm').fit(X)\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode != 0 and "needs SciPy's BLAS" in res.stderr, res.stderr[-500:]


# ---------------------------------------------------------------- API
def test_api():
    X, _ = _mixture(200, 10, 4, 9)
    with pytest.raises(ValueError, match="hogwild_engine"):
        HartiganKMeans(4, hogwild_engine="blas").fit(X)
    assert HartiganKMeans(4, random_state=0).fit(X).fit_info_["hogwild_engine"] is None
    km = HartiganKMeans(4, algorithm="hogwild", hogwild_engine="auto", random_state=0).fit(X)
    assert km.fit_info_["hogwild_engine"] == "direct"


def test_auto_rule():
    """A fixed rule on the shape: the number of clusters."""
    assert resolve_hogwild_engine("auto", 32) == "gemm"
    assert resolve_hogwild_engine("auto", 31) == "direct"
    assert resolve_hogwild_engine("direct", 10**4) == "direct"
    assert resolve_hogwild_engine("gemm", 2) == "gemm"
