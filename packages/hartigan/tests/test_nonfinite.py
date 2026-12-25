# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Overflowing squared distances (DESIGN.md 3.2).

From data scales of about 1e154 squared distances and costs overflow
float64.  An infinite (or NaN) distance, cost or bound proves nothing: a
point whose rigorous test meets one that no finite comparison excludes is
undecided and decided exactly, and no transfer is certified against an
infinite threshold.  Then ``hartigan_stable_`` agrees with the exact check,
the search stops within ``max_iter``, and ``converged_`` /
``stop_reason`` describe the returned partition, for every algorithm and
engine, also where only some distances overflow.
"""

import numpy as np
import pytest

from hartigan import HartiganKMeans, hartigan_violations
from hartigan import reference as ref
from hartigan._dispatch import core
from hartigan._exact import ExactPartition

KINDS = ("1e154", "1e200", "1e300", "rows", "far", "dims")
CONFIGS = [
    ("sequential", {}),
    ("sequential", {"engine": "pointwise"}),
    ("hogwild", {"hogwild_engine": "direct"}),
    ("hogwild", {"hogwild_engine": "gemm"}),
    ("smartigan", {}),
    ("smartigan*", {}),
    ("hartigan-wong", {}),
    ("hartigan-wong-r", {}),
    ("hartigan-wong-1979", {}),
]
FIXED_POINT = ("sequential", "hogwild", "smartigan*", "hartigan-wong")
# overflowing inertia_ / numpy reductions; centring, ConvergenceWarning, HW-1979
pytestmark = [
    pytest.mark.filterwarnings("ignore::RuntimeWarning"),
    pytest.mark.filterwarnings("ignore::UserWarning"),
]


def _data(kind, seed, n=240, d=6, k=5):
    """Blobs at an overflowing scale ("1e154", "1e200", "1e300"), or mixed:
    a quarter of the rows at 1e160 ("rows"), one far group ("far"), one
    coordinate at 1e154 ("dims") -- only some distances overflow."""
    r = np.random.default_rng(seed)
    X = r.normal(size=(k, d))[r.integers(k, size=n)] * 3 + r.normal(size=(n, d))
    if kind == "rows":
        return X * np.where(r.random((n, 1)) < 0.25, 1e160, 1.0)
    if kind == "far":
        X[: n // 5] += 1e155
        return X
    if kind == "dims":
        X[:, 0] *= 1e154
        return X
    return X * float(kind)


def _weights(seed, n, weighted):
    return np.random.default_rng(seed + 99).uniform(0.1, 3.0, n) if weighted else None


def _exact_stable(X, w, labels, k):
    if np.bincount(labels, minlength=k).min() == 0:
        return False
    return not ExactPartition(X, labels, k, w).violations().any()


def _half_case():
    """Point 0 sits in a pair (removal factor 2, cost 1.6e308); the singleton
    at -1.58e154 takes it at cost (1.58e154)^2 / 2 = 1.25e308, although the
    squared distance overflows and so does the abandoning bound."""
    L = np.sqrt(8e307)
    X = np.array([[0.0], [2 * L], [-1.58e154]])
    return X, np.array([0, 0, 1], np.int32), np.array([[L], [-1.58e154]])


@pytest.mark.parametrize("kind", KINDS)
def test_classification_sound_at_overflow(kind):
    """Codes 0 (certainly stable) and 1 (certainly improvable) agree with the
    exact check, for random partitions and the search's own fixed points."""
    k = 5
    for seed in range(3):
        X = _data(kind, seed)
        for weighted in (False, True):
            w = _weights(seed, len(X), weighted)
            r = np.random.default_rng(seed)
            lab = r.integers(k, size=len(X)).astype(np.int32)
            lab[:k] = np.arange(k)
            fixed = lab.copy()
            core.run(X, w, fixed, k, None, {"algorithm": "sequential", "shifted": True}, None, None)
            for labels in (lab, fixed):
                if np.bincount(labels, minlength=k).min() == 0:
                    continue
                viol = ExactPartition(X, labels, k, w).violations()
                for shifted in (True, False):
                    codes = np.asarray(core.hartigan_classify(X, w, labels, k, shifted, 2))
                    assert not viol[codes == 0].any(), (kind, seed, weighted, shifted)
                    assert viol[codes == 1].all(), (kind, seed, weighted, shifted)


def test_overflowing_distance_with_finite_cost():
    """An overflowed squared distance next to a finite own cost: the point is
    undecided (not certainly stable), and every algorithm moves it."""
    X, lab, C0 = _half_case()
    assert ExactPartition(X, lab, 2).violations().tolist() == [True, False, False]
    for shifted in (True, False):
        assert np.asarray(core.hartigan_classify(X, None, lab, 2, shifted, 1))[0] == 2
        assert ref.hartigan_classify(X, lab, None, shifted)[0] == 2
    for algo in FIXED_POINT:
        km = HartiganKMeans(2, algorithm=algo, init=C0, n_init=1, random_state=0).fit(X)
        assert km.labels_.tolist() == [1, 0, 1] and km.hartigan_stable_, algo


@pytest.mark.parametrize("kind", ["1e200", "1e300", "rows"])
def test_reference_matches_core_at_overflow(kind):
    k = 5
    X = _data(kind, 0)
    lab = np.random.default_rng(1).integers(k, size=len(X)).astype(np.int32)
    lab[:k] = np.arange(k)
    for w in (None, _weights(0, len(X), True)):
        for shifted in (True, False):
            c_core = np.asarray(core.hartigan_classify(X, w, lab, k, shifted, 2))
            np.testing.assert_array_equal(c_core, ref.hartigan_classify(X, lab, w, shifted))


def _id(v):
    return "-".join(map(str, v.values())) if isinstance(v, dict) else v


@pytest.mark.parametrize(("algo", "kw"), CONFIGS, ids=_id)
def test_estimator_at_overflow(algo, kw):
    """hartigan_stable_ equals the exact check; the search stops within
    max_iter; a fixed-point algorithm reports converged_ only at an exact
    fixed point."""
    k = 5
    for kind in KINDS:
        X = _data(kind, 1)
        for weighted in (False, True):
            if weighted and algo.startswith("hartigan-wong"):
                continue
            w = _weights(1, len(X), weighted)
            for max_iter in (1, 10, 300):
                km = HartiganKMeans(
                    k, algorithm=algo, max_iter=max_iter, n_init=1, random_state=1, **kw
                ).fit(X, sample_weight=w)
                case = (kind, weighted, max_iter, km.fit_info_["stop_reason"])
                stable = _exact_stable(X, w, km.labels_, k)
                assert km.hartigan_stable_ == stable, case
                assert km.n_iter_ <= max_iter, case
                if algo in FIXED_POINT and km.converged_:
                    assert stable or km.fit_info_["stop_reason"] == "tol", case
                if km.fit_info_["stop_reason"] == "max_iter":
                    assert not km.converged_, case


# the engines' fit_info_ entries that must agree ("restarts" and the SSE
# history depend on the engine's summation order)
_SAME = ("undecided", "stop_reason", "final_check", "hartigan_stable", "search_stable")


def _agree(res, case):
    a, b = res
    assert np.array_equal(a.labels_, b.labels_), case
    assert a.n_iter_ == b.n_iter_, case
    assert a.hartigan_stable_ == b.hartigan_stable_, case
    fa, fb = a.fit_info_, b.fit_info_
    for key in sorted(fa):
        if key.startswith("n_") or key in _SAME:
            va, vb = fa[key], fb[key]
            same = np.array_equal(va, vb) if isinstance(va, np.ndarray) else va == vb
            assert same, (*case, key, va, vb)


@pytest.mark.parametrize("kind", KINDS)
def test_engines_agree_at_overflow(kind):
    """The engines of one algorithm return the same result and counters
    (speed only)."""
    k = 5
    X = _data(kind, 2)
    for weighted in (False, True):
        w = _weights(2, len(X), weighted)
        for algo, key, engines in (
            ("sequential", "engine", ("batched", "pointwise")),
            ("hogwild", "hogwild_engine", ("direct", "gemm")),
        ):
            res = [
                HartiganKMeans(k, algorithm=algo, n_init=1, random_state=2, **{key: e}).fit(
                    X, sample_weight=w
                )
                for e in engines
            ]
            _agree(res, (algo, kind, weighted))


def _gemm_infinite_bound_case():
    """Point 0 sits at L = sqrt(1.5e308) from its cluster's centroid 0 (cost
    bound SH finite, 1.67e308); cluster 1 is at -1.4e154: the squared
    distance overflows, and so does transfer_test's abandoning bound."""
    L = np.sqrt(1.5e308)
    X = np.array([[L]] + [[-L / 9]] * 9 + [[-1.4e154]] * 10)
    return X, np.array([0] * 10 + [1] * 10, np.int32), np.array([[0.0], [-1.4e154]])


def test_gemm_screen_keeps_clusters_of_infinite_bounds():
    """The gemm engine's screen keeps every cluster for which the direct
    engine's abandoning bound is infinite: the same undecided point and the
    same counters."""
    X, lab, C0 = _gemm_infinite_bound_case()
    assert not ExactPartition(X, lab, 2).violations().any()
    assert np.asarray(core.hartigan_classify(X, None, lab, 2, True, 1))[0] == 2
    keep, bound, _ = core.gemm_screen(X, None, lab, 2, True, False)
    assert bound[0, 1] == np.inf and keep[0, 1]
    res = [
        HartiganKMeans(
            2, algorithm="hogwild", hogwild_engine=e, init=C0, n_init=1, random_state=0
        ).fit(X)
        for e in ("direct", "gemm")
    ]
    _agree(res, ("gemm-inf",))
    assert res[0].labels_.tolist() == lab.tolist() and res[0].hartigan_stable_
    assert res[0].fit_info_["undecided"].tolist() == [0]


def _gemm_infinite_bound_case_weighted():
    """Weights 100: point 0 at 9 m from its cluster's centroid 0, clusters 1
    and 2 at -+2^513 (squared distances overflow).  m is the smallest 44-bit
    value (exact sums, mean 0) at which transfer_test's numerator
    fl(SH kAbandon) overflows: SH is finite and SH / w far below the
    overflow threshold, but the abandoning bounds are infinite."""
    R = 2.0**513
    w = np.full(30, 100.0)
    lab = np.array([0] * 10 + [1] * 10 + [2] * 10, np.int32)

    def data(m):
        m = np.ldexp(np.floor(np.ldexp(m, -460)), 460)  # 44-bit mantissa
        return np.array([[9 * m]] + [[-m]] * 9 + [[-R]] * 10 + [[R]] * 10)

    lo, hi = 1e151, 1e153  # the bound is finite at lo, infinite at hi
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        _, bound, _ = core.gemm_screen(data(mid), w, lab, 3, True, False)
        lo, hi = (mid, hi) if np.isfinite(bound[0, 1]) else (lo, mid)
    X = data(hi)
    assert X.sum() == 0.0
    return X, w, lab, np.array([[0.0], [-R], [R]])


def test_gemm_screen_keeps_clusters_of_infinite_bounds_weighted():
    """With weights the row's check also covers the overflow of
    transfer_test's fl(SH kAbandon), which can happen while SH / w is
    small: the same undecided point and counters as the direct engine."""
    X, w, lab, C0 = _gemm_infinite_bound_case_weighted()
    assert not ExactPartition(X, lab, 3, w).violations().any()
    assert np.asarray(core.hartigan_classify(X, w, lab, 3, True, 1))[0] == 2
    for f64 in (False, True):
        keep, bound, _ = core.gemm_screen(X, w, lab, 3, True, f64)
        assert (bound[0, 1:] == np.inf).all() and keep[0, 1:].all(), f64
    res = [
        HartiganKMeans(
            3, algorithm="hogwild", hogwild_engine=e, init=C0, n_init=1, random_state=0
        ).fit(X, sample_weight=w)
        for e in ("direct", "gemm")
    ]
    _agree(res, ("gemm-inf-w",))
    assert res[0].labels_.tolist() == lab.tolist() and res[0].hartigan_stable_
    assert res[0].fit_info_["undecided"].tolist() == [0]


@pytest.mark.parametrize("weighted", [False, True])
def test_sums_overflow(weighted):
    """Coordinates near 1.5e307: the clusters' sums overflow (the core's
    centroids are NaN), the exact check computes its float view from exact
    sums, and the answers are those of the same data scaled by 2^-1000 (an
    exact scaling: every exact comparison is the same)."""
    k = 5
    X = _data("1.5e307", 0)
    assert np.isfinite(X).all()
    w = _weights(0, len(X), weighted)
    _, _, C = core.gemm_screen(X, w, np.arange(len(X), dtype=np.int32) % k, k, True, False)
    assert np.isnan(C).any()
    small = np.ldexp(X, -1000)
    r = np.random.default_rng(0)
    lab = r.integers(k, size=len(X)).astype(np.int32)
    lab[:k] = np.arange(k)
    truth = ExactPartition(small, lab, k, w).violations()
    assert truth.any()
    np.testing.assert_array_equal(ExactPartition(X, lab, k, w).violations(), truth)
    for exact in (False, True):
        got = hartigan_violations(X, lab, sample_weight=w, exact=exact)
        np.testing.assert_array_equal(got, truth)
    codes = np.asarray(core.hartigan_classify(X, w, lab, k, True, 1))
    assert not truth[codes == 0].any() and truth[codes == 1].all()
    for algo, kw in CONFIGS:
        if weighted and algo.startswith("hartigan-wong"):
            continue
        km = HartiganKMeans(k, algorithm=algo, n_init=1, random_state=0, **kw)
        km.fit(X, sample_weight=w)
        stable = not ExactPartition(small, km.labels_, k, w).violations().any()
        assert km.hartigan_stable_ == stable, (algo, kw)
    # the total weight's float view overflows too
    big = np.full(len(X), 1e308)
    np.testing.assert_array_equal(
        ExactPartition(X, lab, k, big).violations(),
        ExactPartition(small, lab, k, np.ldexp(big, -100)).violations(),
    )
