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

import math
import warnings
from fractions import Fraction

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


def _fraction_mean_sse(X, w):
    """Correctly rounded mean and SSE about it (rows of X), in rational
    arithmetic; the SSE is inf beyond the float range."""
    F = [[Fraction(float(x)) for x in row] for row in X]
    wf = [Fraction(float(v)) for v in w]
    W = sum(wf)
    c = [
        float(sum(wi * row[q] for wi, row in zip(wf, F, strict=True)) / W) for q in range(len(F[0]))
    ]
    s = sum(
        wi * sum((row[q] - Fraction(c[q])) ** 2 for q in range(len(c)))
        for wi, row in zip(wf, F, strict=True)
    )
    try:
        return np.array(c), float(s)
    except OverflowError:
        return np.array(c), math.inf


@pytest.mark.parametrize("copy_x", [True, False])
def test_centring_cannot_overflow(copy_x):
    """|x - mean| overflows only in a column holding |x| >= 2**1022: such a
    column keeps offset 0 (RuntimeWarning) and X is never changed to inf;
    copy_x True and False give the same results."""
    cases = [
        (np.array([[1.7e308], [-1.7e308], [-1.7e308]]), np.zeros((1, 1))),
        (np.array([[-1.7e308, 1.0], [1.7e308, 2.0], [-1.7e308, 3.0], [1.7e308, 5.0],
                   [-1.7e308, 8.0]]), np.array([[-1.7e308, 0.0], [1.7e308, 0.0]])),
    ]  # fmt: skip
    for X, init in cases:
        x0 = X.copy()
        fits = []
        for cx in (True, copy_x):
            with pytest.warns(RuntimeWarning, match="are not centred"):
                fits.append(
                    HartiganKMeans(
                        len(init), init=init, random_state=2, copy_x=cx, n_threads=1
                    ).fit(X)
                )
            np.testing.assert_array_equal(X, x0)
        a, b = fits
        np.testing.assert_array_equal(a.labels_, b.labels_)
        np.testing.assert_array_equal(a.cluster_centers_, b.cluster_centers_)
        assert a.inertia_ == b.inertia_
        assert np.isfinite(a.cluster_centers_).all()
        sse = []
        for j in range(len(init)):
            rows = X[a.labels_ == j]
            c, s = _fraction_mean_sse(rows, np.ones(len(rows)))
            np.testing.assert_array_equal(a.cluster_centers_[j], c)
            sse.append(s)
        assert a.inertia_ == math.fsum(sse)  # first case: inf (2.3e308 squared), second: 30.5


@pytest.mark.parametrize(
    ("value", "weight"),
    [(1e308, None), (2.0, [1e308, 1e308]), (1e200, [1e120, 1e120]), (0.0, [1e308] * 3)],
)
def test_moments_of_identical_rows_at_the_float_limits(value, weight):
    """Identical rows: the centre is the value itself and the SSE 0, also when
    the sums of the rows, of the weights or their products overflow."""
    n = 2 if weight is None else len(weight)
    X = np.full((n, 1), value)
    for init in (X[:1].copy(), "random"):
        km = HartiganKMeans(1, init=init, n_init=1, random_state=2, n_threads=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # |x| >= 2**1022: not centred
            km.fit(X, sample_weight=weight)
        assert km.cluster_centers_.item() == value
        assert km.inertia_ == 0.0
        assert km.score(X, sample_weight=weight) == 0.0


def test_moments_recomputed_exactly_when_a_sum_overflows():
    """A cluster whose float sums overflow (mean) or whose squared distances
    overflow although the weighted SSE does not: the returned centre and SSE
    are the correctly rounded exact ones."""
    cases = [
        (np.array([[1.7e308], [1.7e308], [1.7e308]]), None),
        (np.array([[0.0, 1.0], [0.0, 3.0], [1e160, 2.0]]), np.array([1.0, 1.0, 1e-300])),
        (np.array([[3.0], [1e170], [-1e170]]), np.array([2.0, 1e-200, 1e-200])),
    ]
    for X, w in cases:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            km = HartiganKMeans(1, init=X[:1].copy(), random_state=0, n_threads=1).fit(
                X, sample_weight=w
            )
        c, sse = _fraction_mean_sse(X, np.ones(len(X)) if w is None else w)
        np.testing.assert_array_equal(km.cluster_centers_[0], c)
        assert km.inertia_ == sse and math.isfinite(sse)


@pytest.mark.parametrize("seed", range(20))
def test_exact_moments_match_fractions(seed):
    """hartigan._exact.exact_moments: the correctly rounded mean and SSE."""
    from hartigan._exact import exact_moments

    r = np.random.default_rng(seed)
    n, d = int(r.integers(1, 6)), int(r.integers(1, 3))
    X = r.normal(size=(n, d)) * 10.0 ** r.integers(-300, 300, size=d)
    w = None if seed % 2 else 10.0 ** r.uniform(-300, 300, n)
    c, sse = exact_moments(X, w)
    want_c, want_sse = _fraction_mean_sse(X, np.ones(n) if w is None else w)
    np.testing.assert_array_equal(c, want_c)
    assert sse == want_sse


WEIGHTED = ["sequential", "hogwild", "smartigan", "smartigan*"]


@pytest.mark.parametrize("algo", WEIGHTED)
def test_moments_keep_small_weights_beside_huge_ones(algo):
    """Normal weights 2**900 and 2**-200, finite float64 sums: the small
    weight's contribution is kept (centre 2**-1000, SSE 1)."""
    X = np.array([[0.0], [2.0**100]])
    w = [2.0**900, 2.0**-200]
    km = HartiganKMeans(1, algorithm=algo, n_init=1, random_state=0, n_threads=1)
    km.fit(X, sample_weight=w)
    assert km.cluster_centers_.item() == 2.0**-1000
    assert km.inertia_ == 1.0 == -km.score(X, sample_weight=w)


def test_moments_of_tiny_values_with_equal_weights():
    """A subnormal squared distance times weight 4: SSE 2**-1071, not 0."""
    X = np.array([[0.0], [2.0**-536]])
    km = HartiganKMeans(1, n_init=1, random_state=0, n_threads=1).fit(X, sample_weight=[4.0, 4.0])
    assert km.inertia_ == 2.0**-1071


@pytest.mark.parametrize(
    ("X", "w"),
    [
        ([[0.3], [0.3]], [5e-324, 5e-324]),
        ([[0.3], [0.3]], [1e-310, 3e-310]),
        ([[0.3], [0.7]], [5e-324, 1e-323]),
        ([[0.3], [0.7], [0.1]], [2.0**-1000, 2.0**-1074, 2.0**-1050]),
    ],
)
def test_moments_with_tiny_weights(X, w):
    """Subnormal or tiny weights: products with the data do not underflow
    (the weights are scaled up by a power of two): the centre is the exact
    one, the SSE too (here below the float range: 0)."""
    X = np.array(X)
    km = HartiganKMeans(1, n_init=1, random_state=0, n_threads=1).fit(X, sample_weight=w)
    c, sse = _fraction_mean_sse(X, np.array(w))
    np.testing.assert_array_equal(km.cluster_centers_[0], c)
    assert km.inertia_ == sse


@pytest.mark.parametrize("order", [[2, 3], [3, 2]])
def test_restart_selection_with_weights_far_apart(order):
    """Two restarts with SSE 4 and 1 (weights 2**900 and 2**-200): both are
    recorded as such and the lower one is returned, in either order."""
    X = np.array([0.0, 0.0, 1.0, -2.0])[:, None] * 2.0**100
    w = np.array([2.0**900, 2.0**900, 2.0**-200, 2.0**-200])
    rows = iter(order)

    def start(x, k, random_state):
        return x[[0, next(rows)]]

    km = HartiganKMeans(
        2, init=start, n_init=2, center=False, order="index", random_state=0, n_threads=1
    ).fit(X, sample_weight=w)
    assert sorted(r["inertia"] for r in km.fit_info_["restarts"]) == [1.0, 4.0]
    assert km.inertia_ == 1.0 == -km.score(X, sample_weight=w)
    assert km.labels_.tolist() == [0, 0, 0, 1]


@pytest.mark.parametrize(
    "w",
    [
        [2.0**1000, 2.0**-74],  # probability 2**-1074: representable
        [1.0, 5e-324],
        [2.0**1023, 2.0**-60],  # probability rounds to 0
        [2.0**1023, 2.0**1023],  # the sum overflows
    ],
)
def test_random_init_can_draw_every_positive_weight_row(w):
    X = np.array([[0.0], [1.0]])
    km = HartiganKMeans(2, init="random", n_init=1, random_state=0, n_threads=1)
    km.fit(X, sample_weight=w)
    assert sorted(km.labels_.tolist()) == [0, 1]


def test_score_with_overflowing_squared_distances():
    """Squared distances 1e400 times weights 1e-200: score is the finite
    weighted SSE, as inertia_."""
    X = np.array([[-1e200], [1e200]])
    w = [1e-200, 1e-200]
    km = HartiganKMeans(1, n_init=1, random_state=0, n_threads=1).fit(X, sample_weight=w)
    want = float(sum(Fraction(v) ** 2 * Fraction(1e-200) for v in (-1e200, 1e200)))
    assert km.inertia_ == want == -km.score(X, sample_weight=w)


def test_exact_moments_checks_its_weights():
    from hartigan._exact import exact_moments

    X = [[1.0], [2.0]]
    for w in ([1.0], [2.0, -1.0], [np.inf, 1.0], [[1.0, 1.0]]):
        with pytest.raises(ValueError, match="sample_weight"):
            exact_moments(X, w)


@pytest.mark.parametrize(
    ("v", "heavy", "light"),
    [
        (0.25, 2.0, 2.0**-1074),
        (0.25, 0.25, 2.0**-1074),
        (2.0**-54, 0.25, 2.0**-1022),
        (0.25, 2.0, 2.0**-1022),
    ],
)
def test_moments_of_a_cluster_of_tiny_weights_beside_heavier_ones(v, heavy, light):
    """Rows 0 (weight ``heavy``) and ``v`` (weight ``light``), twice each,
    in two clusters: the light cluster's weights are scaled up on their own,
    so its centre is ``v``, not 0."""
    X = np.array([[0.0], [v]] * 2)
    w = [heavy, light] * 2
    km = HartiganKMeans(2, n_init=1, random_state=0, n_threads=1).fit(X, sample_weight=w)
    assert sorted(km.cluster_centers_.ravel().tolist()) == [0.0, v]
    assert km.inertia_ == 0.0
    assert km.predict(X).tolist() == km.labels_.tolist()


@pytest.mark.parametrize(
    ("x", "weight"),
    [(2.0**-536, 2.0**1023), (2.0**-600, 2.0**1000), (2.0**-540, 2.0**-1074)],
)
def test_sse_of_squared_distances_below_the_float_range(x, weight):
    """Squared distances below the normal range times huge (or tiny)
    weights: the SSE is the exact one (2**-50, 2**-201; 0), as is score."""
    X = np.array([[0.0], [x]])
    w = np.array([weight, weight])
    km = HartiganKMeans(1, n_init=1, random_state=0, n_threads=1).fit(X, sample_weight=w)
    c, sse = _fraction_mean_sse(X, w)
    np.testing.assert_array_equal(km.cluster_centers_[0], c)
    assert km.inertia_ == sse == -km.score(X, sample_weight=w)


@pytest.mark.parametrize(
    ("vals", "w"),
    [
        ([2.0**512, 2.0**-538], [2.0**-1074, 2.0**1023]),
        ([2.0**512, 0.0], [2.0**-1074, 2.0**1023]),
        ([2.0**512, 2.0**-538], [0.0, 2.0**1023]),
        ([2.0**-538, 2.0**-538], [2.0**1023, 2.0**1023]),
    ],
)
def test_score_with_terms_beyond_and_below_the_float_range(vals, w):
    """One squared distance beyond the float range, one below it (times a
    huge weight): score is the exact weighted SSE."""
    km = HartiganKMeans(1, n_init=1, random_state=0, n_threads=1).fit(np.zeros((2, 1)))
    want = float(sum(Fraction(x) ** 2 * Fraction(q) for x, q in zip(vals, w, strict=True)))
    assert -km.score(np.array(vals)[:, None], sample_weight=w) == want


def test_inertia_is_the_sse_of_the_returned_labels_beyond_the_float_range():
    """Squared distances beyond the float range after the final assignment:
    the labels are the exact nearest centres (as predict), inertia_ is the
    SSE of those labels, and the restart with the lower SSE of its labels is
    returned."""
    M = 2.0**600
    X = (M * np.arange(6.0))[:, None]
    w = np.full(6, 1 / M)
    for n_init in (1, 2):
        km = HartiganKMeans(
            2,
            algorithm="sequential",
            init="random_partition",
            n_init=n_init,
            max_iter=1,
            random_state=13,
            n_threads=1,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            km.fit(X, sample_weight=w)
        C = [Fraction(c) for c in km.cluster_centers_[:, 0]]
        cost = sum(
            (Fraction(x) - C[q]) ** 2 / Fraction(M)
            for x, q in zip(X[:, 0], km.labels_, strict=True)
        )
        assert math.isclose(km.inertia_, float(cost), rel_tol=1e-14)  # compensated sums
        assert km.inertia_ == min(r["inertia"] for r in km.fit_info_["restarts"])
        assert km.labels_.tolist() == km.predict(X).tolist() == [0, 0, 0, 1, 1, 1]
        # every restart's SSE is finite: the costs of its labels, 20/3 M and 10 M
        got = [r["inertia"] / M for r in km.fit_info_["restarts"]]
        want = [20 / 3, 10.0][:n_init]
        assert all(math.isclose(g, v, rel_tol=1e-14) for g, v in zip(got, want, strict=True))


def test_random_rows_draw_ordinary_weights_as_numpy():
    """Ordinary weights: the draws of ``choice(..., replace=False, p)``, as in
    0.1.0a1."""
    from hartigan._kmeans import _random_rows

    w = np.random.default_rng(1).uniform(0.1, 3.0, size=50)
    for seed in range(20):
        got = _random_rows(np.random.default_rng(seed), w, 50, 7)
        want = np.random.default_rng(seed).choice(50, size=7, replace=False, p=w / w.sum())
        assert got.tolist() == want.tolist()


@pytest.mark.parametrize(
    ("w", "p_last"),
    [
        ([2.0**1000, 2.0**-73, 2.0**-400], 0.0),  # 2**-327 after the first draw
        ([1.0, 3 * 2.0**-1074, 2.0**-1074], 0.25),  # probabilities below the float range
        ([2.0**1023, 2.0**1023, 2.0**1022], 7 / 15),  # the sum overflows
    ],
)
def test_random_rows_draw_in_proportion_beyond_the_float_range(w, p_last):
    """Two rows drawn one after another in proportion to the weights of the
    rows left: how often the last row is drawn (4000 seeded draws; about 5
    standard deviations of tolerance)."""
    from hartigan._kmeans import _random_rows

    w = np.array(w)
    n = 4000
    hits = sum(2 in _random_rows(np.random.default_rng(s), w, 3, 2).tolist() for s in range(n))
    assert abs(hits / n - p_last) <= 5 * math.sqrt(p_last * (1 - p_last) / n)


def test_random_init_with_underflow_trapping():
    """Ordinary weights: init="random" does not underflow (np.errstate
    under="raise" does not raise)."""
    with np.errstate(under="raise"):
        km = HartiganKMeans(2, init="random", n_init=1, random_state=0, n_threads=1)
        km.fit(np.array([[0.0], [1.0]]), sample_weight=[1.0, 2.0])
    assert sorted(km.labels_.tolist()) == [0, 1]


@pytest.mark.parametrize("e", [0, 600, -600])
def test_nearest_centres_beyond_and_below_the_float_range(e):
    """Distances of ordinary size whose squares overflow (2**600) or fall
    below the float range (2**-600): predict, the labels of zero-weight
    rows, transform and score are those of exact arithmetic."""
    s = 2.0**e
    X = (s * np.array([0.0, 3.0, 1.0, 2.0]))[:, None]
    km = HartiganKMeans(2, init=X[:2].copy(), n_init=1, n_threads=1)
    km.fit(X, sample_weight=[1.0, 1.0, 0.0, 0.0])
    q = X[2:]
    dist = np.abs(q - km.cluster_centers_[:, 0])  # exact: small multiples of s
    assert sorted(km.cluster_centers_[:, 0] / s) == [0.0, 3.0]
    near = dist.argmin(axis=1).tolist()
    assert km.predict(q).tolist() == near == km.labels_[2:].tolist()
    assert np.array_equal(km.transform(q), dist)
    assert -km.score(q, sample_weight=[1 / s, 1 / s]) == 2.0 * s


def test_kmeans_plusplus_does_not_depend_on_the_scale():
    """k-means++ is invariant under scaling the weights or the data by
    powers of two: the same draws where the weight sum overflows (2**1023
    each) or squared distances overflow (2**600) or fall below the float
    range (2**-600)."""
    from hartigan import kmeans_plusplus

    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    w = rng.uniform(0.5, 2.0, size=40)
    one, big = np.ones(40), np.full(40, 2.0**1023)
    for seed in range(8):

        def draw(X_, w_, seed=seed):
            return kmeans_plusplus(X_, 4, sample_weight=w_, random_state=seed, n_threads=1)[1]

        want = draw(X, w)
        for Xs, ws in [
            (X, w * 2.0**1000),
            (X * 2.0**600, w),
            (X * 2.0**-600, w),
            (X * 2.0**-600, w * 2.0**1000),
        ]:
            assert draw(Xs, ws).tolist() == want.tolist()
        assert draw(X, big).tolist() == draw(X, one).tolist()


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(
    "shape", [(1, 1), (7, 5), (1000, 1), (1001, 3), (2048, 4), (4099, 8), (600, 1500), (3000, 32)]
)
def test_column_range_is_the_maximum_and_minimum_of_each_column(shape, dtype):
    """k-means++ reads the column ranges over rows of about 1024 values (a
    view of several rows side by side): the values of ``max``/``min`` down
    the columns, also with the extremes of the float range, signed zeros and
    for a non-contiguous array."""
    from hartigan._kmeans import _column_range

    rng = np.random.default_rng(shape[0] * 31 + shape[1])
    X = rng.standard_normal(shape).astype(dtype)
    info = np.finfo(dtype)
    special = np.array([info.max, -info.max, info.tiny / 4, -info.tiny / 4, 0.0, -0.0], dtype)
    X.flat[rng.choice(X.size, size=min(X.size, 6), replace=False)] = special[: min(X.size, 6)]
    for A in (X, X[::-1], np.asfortranarray(X)):
        hi, lo = _column_range(A)
        assert hi.dtype == lo.dtype == dtype
        assert np.array_equal(hi, A.max(axis=0)) and np.array_equal(lo, A.min(axis=0))


@pytest.mark.parametrize("e", [0, 600, -600])
def test_kmeans_plusplus_seeds_a_new_location(e):
    """Two locations, two rows each, weights 1/s: the second seed is the
    other location (the only one with positive distance), also where the
    squared distance overflows or falls below the float range."""
    from hartigan import kmeans_plusplus

    s = 2.0**e
    X = (np.array([0.0, 0.0, 1.0, 1.0]) * s)[:, None]
    for seed in range(16):
        centres, _ = kmeans_plusplus(
            X, 2, sample_weight=[1 / s] * 4, random_state=seed, n_threads=1
        )
        assert sorted(centres[:, 0].tolist()) == [0.0, s]


@pytest.mark.parametrize(
    ("x", "w"),
    [
        ([0.0, 1.0, 2.0], [2.0**1023, 2.0**1023, 2.0**-100]),
        ([0.25, 1.25], [2.0**-1074, 2.0**-1074]),
    ],
)
def test_public_methods_with_underflow_trapping(x, w):
    """Weights at both ends of the float range: fit, predict, transform,
    score, kmeans_plusplus and hartigan_violations do not raise under
    np.errstate(under="raise") (results below the float range are expected
    and handled), and give what they give without it."""
    from hartigan import kmeans_plusplus

    X = np.array(x)[:, None]

    def run():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            km = HartiganKMeans(2, n_init=2, random_state=0, n_threads=1).fit(X, sample_weight=w)
        return (
            km.labels_.tolist(),
            km.inertia_,
            km.predict(X).tolist(),
            km.transform(X).tolist(),
            km.score(X, sample_weight=w),
            kmeans_plusplus(X, 2, sample_weight=w, random_state=0, n_threads=1)[1].tolist(),
            hartigan_violations(X, km.labels_, sample_weight=w, exact=True).tolist(),
        )

    want = run()
    with np.errstate(under="raise"):
        assert run() == want


@pytest.mark.parametrize(
    ("X", "w"),
    [
        ([[0.0], [1.0]], [2.0**600, 2.0**-600]),  # weight ratio beyond the float range
        ([[2.0**600, 0.0], [2.0**600, 1.0]], None),  # a large constant column
        ([[0.0], [1.0], [2.0**600]], None),  # squared distances 1 and 2**1200
        ([[0.0], [2.0**-600]], [2.0**600, 2.0**600]),  # a squared distance 2**-1200
    ],
)
def test_kmeans_plusplus_seeds_every_location_with_positive_potential(X, w):
    """Every row left has a positive potential: k-means++ with k = n seeds
    every row (scaling by powers of two only where the potentials would
    leave the float range; no positive weight lost to it)."""
    from hartigan import kmeans_plusplus

    X = np.array(X)
    for seed in range(8):
        centres, idx = kmeans_plusplus(X, len(X), sample_weight=w, random_state=seed, n_threads=1)
        assert sorted(idx.tolist()) == list(range(len(X)))
        assert np.array_equal(centres, X[idx])


def test_kmeans_plusplus_potentials_beyond_the_float_range_in_proportion():
    """After the first seed (the weight 2**300), the two other rows have
    equal potentials (1 and 2**-900 * 2**900): the second seed is either,
    about equally often."""
    from hartigan import kmeans_plusplus

    X = np.array([0.0, 1.0, 2.0**450])[:, None]
    w = np.array([2.0**300, 1.0, 2.0**-900])
    second = [
        int(
            kmeans_plusplus(X, 2, sample_weight=w, random_state=s, n_threads=1, n_local_trials=1)[
                1
            ][1]
        )
        for s in range(400)
    ]
    assert 0 not in second
    assert abs(second.count(1) - 200) <= 5 * 10  # 5 standard deviations


@pytest.mark.parametrize("e", [-898, -890])
def test_refill_takes_the_largest_weighted_distance_beyond_the_float_range(e):
    """Two equal initial centres leave a cluster empty: the refill takes the
    row with the largest weighted squared distance (2**e * 2**900, more than
    1 * 1), whose weight is far below the others'."""
    X = np.array([0.0, 1.0, 2.0**450])[:, None]
    w = np.array([2.0**300, 1.0, 2.0**e])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        km = HartiganKMeans(
            2, init=X[[0, 0]], center=False, n_init=1, max_iter=1, random_state=0, n_threads=1
        ).fit(X, sample_weight=w)
    assert km.fit_info_["n_refilled"] == 1
    assert km.labels_[0] == km.labels_[1] != km.labels_[2]


@pytest.mark.parametrize(("n", "k", "seed"), [(4, 2, 2), (6, 2, 3), (6, 3, 2)])
def test_final_assignment_ties_below_the_float_range(n, k, seed):
    """Squared distances 2**-1200 round to 0: a row at one centre is not
    tied with another centre (the final assignment decides it exactly), so
    labels_ are the nearest centres and inertia_ their SSE."""
    M = 2.0**-600
    X = (np.arange(n, dtype=float) * M)[:, None]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        km = HartiganKMeans(
            k, init="random_partition", n_init=1, max_iter=1, random_state=seed, n_threads=1
        ).fit(X, sample_weight=np.full(n, 1 / M))
    c = [Fraction(v) / Fraction(M) for v in km.cluster_centers_[:, 0]]
    d2 = [[(i - v) ** 2 for v in c] for i in range(n)]
    nearest = [r.index(min(r)) for r in d2]
    assert km.labels_.tolist() == km.predict(X).tolist() == nearest
    assert math.isclose(km.inertia_ / M, float(sum(map(min, d2))), rel_tol=1e-14)


@pytest.mark.parametrize(
    ("weight", "scale"),
    [(2.0**-1074, 1.0), (1.0, 2.0**-537), (2.0**-1022, 2.0**-26)],
)
def test_restarts_ranked_by_the_total_rounded_once(weight, scale):
    """Cluster SSEs near the subnormal range: inertia_ is the total SSE
    rounded once (not the sum of each cluster's rounded SSE), so restarts
    are ranked by their rounded totals and the best is returned.  The
    starts give SSEs of 157/128 or 193/128 units of 2**-1074."""
    X = np.array([[-7, 0], [7, 0], [-12, 17], [12, 17]], dtype=float) / 16 * scale
    w = np.full(4, weight)

    def fit(rows):
        it = iter(rows)
        return HartiganKMeans(
            2,
            n_init=len(rows),
            order="index",
            init=lambda x, k, random_state: x[[0, next(it)]],
            center=False,
            random_state=0,
            n_threads=1,
        ).fit(X, sample_weight=w)

    def exact(km):
        C = [[Fraction(v) for v in c] for c in km.cluster_centers_]
        return Fraction(weight) * sum(
            (Fraction(a) - b) ** 2
            for x, j in zip(X, km.labels_, strict=True)
            for a, b in zip(x, C[j], strict=True)
        )

    single = {r: exact(fit([r])) for r in (1, 2)}
    assert {s / Fraction(2.0**-1074) for s in single.values()} <= {
        Fraction(157, 128),
        Fraction(193, 128),
    }
    for r in (1, 2):
        assert fit([r]).inertia_ == float(single[r])
    for rows in ([1, 2], [2, 1]):
        km = fit(rows)
        assert exact(km) == min(single.values())
        assert km.inertia_ == float(min(single.values()))
        got = [r["inertia"] for r in km.fit_info_["restarts"]]
        assert got == [float(single[r]) for r in rows]


def test_two_tiny_clusters_have_the_total_rounded_once():
    """Two clusters of SSE 2**-1075 each (each rounds to 0): inertia_ is
    their total, 2**-1074."""
    X = np.array([[0.0, 0.0], [0.0, 1.0], [20.0, 0.0], [20.0, 1.0]])
    km = HartiganKMeans(2, init=X[[0, 2]], n_init=1, center=False, random_state=0, n_threads=1).fit(
        X, sample_weight=np.full(4, 2.0**-1074)
    )
    assert km.inertia_ == 2.0**-1074 == -km.score(X, sample_weight=np.full(4, 2.0**-1074))


def test_callable_init_runs_with_the_callers_numpy_settings():
    """The underflow setting of fit does not reach the caller's own code: a
    callable init sees the caller's np.errstate, which fit leaves as it
    was."""
    seen = []

    def init(x, k, random_state):
        seen.append(np.geterr()["under"])
        return x[[0, 3]]

    with np.errstate(under="raise"):
        HartiganKMeans(2, init=init, n_init=1, random_state=0, n_threads=1).fit(
            np.arange(4.0)[:, None]
        )
        assert np.geterr()["under"] == "raise"
    assert seen == ["raise"]


def test_fit_inside_a_callable_init_records_its_own_callers_settings():
    """A fit called inside a callable init (the caller's code) passes the
    NumPy settings of its own caller to its own callable init; the outer
    callable init keeps those of the outer caller."""
    seen = []

    def inner(x, k, random_state):
        seen.append(np.geterr()["under"])
        return x[[0, 5]]

    def outer(x, k, random_state):
        with np.errstate(under="raise"):
            HartiganKMeans(2, init=inner, n_init=1, random_state=0, n_threads=1).fit(x)
        seen.append(np.geterr()["under"])
        return x[[0, 5]]

    with np.errstate(under="warn"):
        HartiganKMeans(2, init=outer, n_init=1, random_state=0, n_threads=1).fit(
            np.arange(6.0)[:, None]
        )
        assert np.geterr()["under"] == "warn"
    assert seen == ["raise", "warn"]


def test_fit_from_a_warning_handler_or_a_backend_records_its_own_callers_settings():
    """The caller's code that runs inside a fit (a warning handler, a
    registered backend's run; also later, in a context copied there) and
    starts another fit (fit_transform, hartigan_kmeans) passes it the NumPy
    settings in effect there: the inner callable init sees them, as in
    0.1.0a1 (not those of the outer caller)."""
    import contextvars

    from hartigan import _backends, hartigan_kmeans
    from hartigan.backends import CPUBackend, register_backend

    X = np.arange(6.0)[:, None]
    opts = {"n_init": 1, "random_state": 0, "n_threads": 1}
    seen, later = {}, []

    def nested(tag, method="fit"):
        def init(x, k, random_state):
            seen[tag] = np.geterr()["divide"]
            return x[[0, -1]]

        with np.errstate(all="raise"):
            if method == "hartigan_kmeans":
                hartigan_kmeans(X, 2, init=init, backend="cpu", **opts)
            else:
                getattr(HartiganKMeans(2, init=init, backend="cpu", **opts), method)(X)

    class Wrapped(CPUBackend):
        name = "test-reentry"

        def run(self, *args, **kwargs):
            nested("backend")
            nested("backend, hartigan_kmeans", "hartigan_kmeans")
            later.append(contextvars.copy_context())
            return super().run(*args, **kwargs)

    def handler(message, category, filename, lineno, file=None, line=None):
        if "copy_x=False" in str(message):
            nested("warning", "fit_transform")
            later.append(contextvars.copy_context())

    register_backend(Wrapped(), overwrite=True)
    try:
        with np.errstate(all="ignore"):
            HartiganKMeans(2, init=X[[0, -1]], backend="test-reentry", **opts).fit(X)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("always")
            warnings.showwarning = handler
            HartiganKMeans(2, copy_x=False, backend="cpu", **opts).fit(X.copy())
        for i, ctx in enumerate(later):
            ctx.run(nested, f"later {i}")
            ctx.run(nested, f"later {i}, hartigan_kmeans", "hartigan_kmeans")
    finally:
        _backends._registry.pop("test-reentry", None)
    assert set(seen) == {
        "backend",
        "backend, hartigan_kmeans",
        "warning",
        "later 0",
        "later 0, hartigan_kmeans",
        "later 1",
        "later 1, hartigan_kmeans",
    }
    assert set(seen.values()) == {"raise"}


@pytest.mark.parametrize("call", ["fit", "fit_predict", "fit_transform", "hartigan_kmeans"])
@pytest.mark.parametrize(("outer", "inner"), [("ignore", "raise"), ("raise", "ignore")])
def test_fit_from_a_compiled_backend_records_the_settings_in_effect_there(call, outer, inner):
    """A registered backend whose own code has no Python frames (compiled;
    here code that the stack attributes to the package stands in for it)
    and that starts a fit in its run passes the fit's callable init the
    NumPy settings in effect there, as in 0.1.0a1."""
    import os

    from hartigan import _backends, hartigan_kmeans
    from hartigan.backends import CPUBackend, register_backend

    X = np.arange(6.0)[:, None]
    seen = []

    def init(x, k, random_state):
        seen.append(np.geterr()["divide"])
        return x[[0, -1]]

    src = (
        "def run(self, *args, **kwargs):\n"
        "    with np.errstate(divide=INNER):\n"
        "        if CALL == 'hartigan_kmeans':\n"
        "            hartigan_kmeans(X, 2, init=init, backend='cpu', **OPTS)\n"
        "        else:\n"
        "            getattr(HartiganKMeans(2, init=init, backend='cpu', **OPTS), CALL)(X)\n"
        "    return CPUBackend.run(self, *args, **kwargs)\n"
    )
    opts = {"n_init": 1, "random_state": 0, "n_threads": 1}
    ns = {
        "np": np, "HartiganKMeans": HartiganKMeans, "hartigan_kmeans": hartigan_kmeans,
        "CPUBackend": CPUBackend, "X": X, "init": init, "OPTS": opts, "CALL": call, "INNER": inner,
    }  # fmt: skip
    path = os.path.join(_backends._PACKAGE_DIR, "_compiled_backend_stand_in.py")
    exec(compile(src, path, "exec"), ns)

    class Compiled(CPUBackend):
        name = "test-compiled-reentry"
        run = ns["run"]

    register_backend(Compiled(), overwrite=True)
    try:
        with np.errstate(divide=outer):
            HartiganKMeans(2, init=X[[0, -1]], backend="test-compiled-reentry", **opts).fit(X)
    finally:
        _backends._registry.pop("test-compiled-reentry", None)
    assert seen == [inner]


@pytest.mark.parametrize("method", ["fit", "fit_predict", "fit_transform"])
def test_callable_init_of_a_subclass_whose_fit_calls_the_base_fit(method):
    """A subclass whose fit calls HartiganKMeans.fit: its callable init gets
    the caller's NumPy settings also through fit_predict and fit_transform
    (an underflow raises under ``under="raise"``)."""

    class Forward(HartiganKMeans):
        def fit(self, X, y=None, sample_weight=None):
            return super().fit(X, y, sample_weight=sample_weight)

    def init(x, k, random_state):
        np.multiply(2.0**-800, 2.0**-800)
        return x[[0, -1]]

    est = Forward(2, init=init, n_init=1, random_state=0, n_threads=1)
    with np.errstate(under="raise"), pytest.raises(FloatingPointError):
        getattr(est, method)(np.arange(6.0)[:, None])


def test_code_of_the_caller_inside_a_fit_runs_with_underflow_ignored():
    """The caller's code that runs inside a fit other than a callable init
    (here a warning handler) runs with underflow ignored, the other settings
    the caller's; a fit started there passes those to its callable init."""
    X = np.arange(6.0)[:, None]
    seen = {}

    def handler(message, category, filename, lineno, file=None, line=None):
        if "copy_x=False" in str(message):
            seen["handler"] = np.geterr()

            def init(x, k, random_state):
                seen["init"] = np.geterr()
                return x[[0, -1]]

            HartiganKMeans(2, init=init, n_init=1, random_state=0, n_threads=1).fit(X)

    with np.errstate(all="raise"), warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = handler
        HartiganKMeans(2, copy_x=False, n_init=1, random_state=0, n_threads=1).fit(X.copy())
    want = {"divide": "raise", "over": "raise", "under": "ignore", "invalid": "raise"}
    assert seen == {"handler": want, "init": want}


@pytest.mark.parametrize("algorithm", ["sequential", "hogwild", "smartigan", "hartigan-wong"])
def test_refill_of_identical_rows_whose_sum_overflows(algorithm):
    """Three identical rows of 1e308 (not centred) and two clusters: the
    refill of the empty cluster, whose sums overflow, gives a partition of
    two non-empty clusters (before, a crash of the interpreter)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        km = HartiganKMeans(2, n_init=1, random_state=0, n_threads=1, algorithm=algorithm).fit(
            np.full((3, 1), 1e308)
        )
    assert sorted(np.bincount(km.labels_)) == [1, 2]
    assert km.cluster_centers_.tolist() == [[1e308], [1e308]]
    assert km.inertia_ == 0.0 and km.hartigan_stable_


def test_refill_choice_beyond_the_float_range_as_for_scaled_data():
    """The refill takes the row of largest cost from the cluster of largest
    SSE, as for the same data scaled down by 2**-8 (before, the cluster's
    sum overflowed and the interpreter crashed)."""
    X = np.array([[1e308], [0.9e308], [0.2e308], [-1e308]])
    init = np.array([[1e308], [1e308], [-1e308]])
    labels = []
    for s in (1.0, 2.0**-8):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            km = HartiganKMeans(3, init=init * s, n_init=1, random_state=0, n_threads=1).fit(X * s)
        assert km.fit_info_["n_refilled"] == 1
        labels.append(km.labels_.tolist())
    assert labels[0] == labels[1] == [0, 0, 1, 2]


def test_violation_whose_costs_overflow_is_found():
    """Both costs of moving row 0 to cluster 1 overflow float64 (removal
    8e309, insertion 5e308): the check finds the violation in both modes,
    and the fits move the row (before, ``inf >= inf`` excluded it and an
    unstable partition was reported stable)."""
    X = np.array([[1e152], [5e152], [0.0]])
    w = np.full(3, 1e5)
    lab = np.array([0, 0, 1], dtype=np.int32)
    x, c0, f = Fraction(1e152), (Fraction(1e152) + Fraction(5e152)) / 2, Fraction(1e5)
    assert f * 2 * f / f * (x - c0) ** 2 > f * f / (2 * f) * x**2 > 2**1024
    for exact in (True, False):
        got = hartigan_violations(X, lab, sample_weight=w, exact=exact)
        assert got.tolist() == [True, False, False]
    for algorithm in ("sequential", "hogwild", "smartigan*"):
        km = HartiganKMeans(
            2,
            algorithm=algorithm,
            init=np.array([[1.6e152], [0.0]]),
            n_init=1,
            random_state=0,
            n_threads=1,
        ).fit(X, sample_weight=w)
        assert km.hartigan_stable_ and km.labels_[0] == km.labels_[2] != km.labels_[1]
        assert not hartigan_violations(X, km.labels_, sample_weight=w, exact=True).any()


def test_violations_do_not_centre_columns_beyond_2_1022():
    """hartigan_violations leaves a column holding |x| >= 2**1022 uncentred,
    as a fit does: no overflow of x - mean (here -1.5e308 - 0.4e308), also
    under np.errstate(over="raise")."""
    X = np.array([[0.8e308], [0.8e308], [-1.5e308], [1.5e308]])
    lab = np.array([0, 1, 0, 1], dtype=np.int32)
    with np.errstate(over="raise"), warnings.catch_warnings():
        warnings.simplefilter("error")
        got = hartigan_violations(X, lab)
    assert (
        got.tolist()
        == hartigan_violations(X, lab, exact=True).tolist()
        == [True, False, False, False]
    )
