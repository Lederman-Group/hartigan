# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Costs that underflow (DESIGN.md 3.1).

With tiny or subnormal weights, or tiny data, factors, squared distances and
costs round to subnormals or to 0, where a relative error bound fails; the
rigorous test's absolute terms cover that.  With weights more than 2^53
apart a cluster's computed ``W_a - w`` can cancel to 0 although the cluster
has other members: the removal factor is then unknown, and the point is
undecided (not certainly stable).  The classification's codes 0 and 1 agree
with the textbook definition in rational arithmetic, the compiled core and
the pure-Python reference give the same codes, and ``hartigan_stable_`` /
``hartigan_violations`` are exact.
"""

import numpy as np
import pytest

from hartigan import HartiganKMeans, hartigan_violations, is_hartigan_stable
from hartigan import reference as ref
from hartigan._dispatch import core
from hartigan._exact import ExactPartition
from test_exact_fixed_point import brute_violations

# log10 ranges of the weights: subnormal, near the normal minimum, wide (the
# cancellation of W_a - w), tiny normal weights with tiny data
MODES = ((-323.5, -305.0), (-307.0, -290.0), (-320.0, 2.0), (-300.0, -280.0))


def _problem(seed):
    r = np.random.default_rng(seed)
    n, k, d = int(r.integers(5, 16)), int(r.integers(2, 4)), int(r.integers(1, 3))
    lo, hi = MODES[seed % len(MODES)]
    X = r.normal(size=(n, d)) * 10.0 ** r.uniform(-12, 1)
    w = 10.0 ** r.uniform(lo, hi, n)
    lab = r.integers(k, size=n).astype(np.int32)
    lab[:k] = np.arange(k)
    return X, w, lab, k


def _cancelling_pair():
    """Point 0 (weight 1) shares cluster 0 with a point of weight 1e-20:
    the computed W_0 - 1 is 0.  Exactly, its removal saves about 1e-16 and
    cluster 1 at 1e-9 takes it for 5e-19: a violation (point 1's too, by a
    relative 2e-11)."""
    X = np.array([[0.0], [100.0], [1e-9]])
    return X, np.array([1.0, 1e-20, 1.0]), np.array([0, 0, 1], np.int32), 2


def _subnormal_five():
    """Weights 5e-324 (DESIGN.md 3.1): every factor and cost is 0 or 2^-1074."""
    X = np.array([[0.0], [0.4], [0.01], [5.0], [5.1]])
    return X, np.full(5, 5e-324), np.array([0, 0, 1, 2, 2], np.int32), 3


def _check_codes(X, w, lab, k, case):
    truth = brute_violations(X, lab, k, w)
    np.testing.assert_array_equal(ExactPartition(X, lab, k, w).violations(), truth)
    for shifted in (True, False):
        codes = np.asarray(core.hartigan_classify(X, w, lab, k, shifted, 1))
        assert not truth[codes == 0].any(), (case, shifted, codes, truth)
        assert truth[codes == 1].all(), (case, shifted, codes, truth)
        np.testing.assert_array_equal(codes, ref.hartigan_classify(X, lab, w, shifted))
    for exact in (False, True):
        got = hartigan_violations(X, lab, sample_weight=w, exact=exact)
        np.testing.assert_array_equal(got, truth)
    return truth


@pytest.mark.parametrize("seed", range(80))
def test_classification_sound_with_tiny_weights(seed):
    X, w, lab, k = _problem(seed)
    _check_codes(X, w, lab, k, seed)


def test_cancelling_removal_is_undecided():
    X, w, lab, k = _cancelling_pair()
    assert _check_codes(X, w, lab, k, "pair").tolist() == [True, True, False]
    assert np.asarray(core.hartigan_classify(X, w, lab, k, True, 1))[0] == 2
    assert not is_hartigan_stable(X, lab, sample_weight=w)


def test_subnormal_weights():
    X, w, lab, k = _subnormal_five()
    assert _check_codes(X, w, lab, k, "five").tolist() == [True, True, False, False, False]
    assert not is_hartigan_stable(X, lab, sample_weight=w)


def _common_subnormal_weight():
    """Weights 5e-324 on 0, 10, 30: the common weight scales every SSE (50
    now, 200 or 450 after either possible move), so nothing improves; the
    insertion factor w W_b/(W_b + w) = 2^-1075 rounds to 0."""
    return np.array([[0.0], [10.0], [30.0]]), np.full(3, 5e-324), np.array([0, 0, 1]), 2


def _ratio_below_normal():
    """Weights 1e170, 1e170, 1e-200 on 0, 1e-40, 1e150: moving a heavy
    point to the light singleton costs about 1e-200 * 1e300 = 1e100, more
    than its removal saves (5e89); the ratio W_b/(W_b + w) ~ 1e-370 is not a
    normal number."""
    X = np.array([[0.0], [1e-40], [1e150]])
    return X, np.array([1e170, 1e170, 1e-200]), np.array([0, 0, 1]), 2


@pytest.mark.parametrize("case", [_common_subnormal_weight, _ratio_below_normal])
def test_factor_below_the_normal_range_is_decided_exactly(case):
    """A subnormal or zero weight factor (or ratio) has no relative error
    bound: the float filter of the exact checker leaves the sample undecided
    (it used to report an improving transfer), and the exact answer is that
    of rational arithmetic, in both modes."""
    X, w, lab, k = case()
    truth = brute_violations(X, lab, k, w)
    assert not truth.any()
    assert ExactPartition(X, lab, k, w).classify().tolist() != [1, 1, 0]
    for exact in (False, True):
        np.testing.assert_array_equal(
            hartigan_violations(X, lab, sample_weight=w, exact=exact), truth
        )
    assert is_hartigan_stable(X, lab, sample_weight=w, exact=True)


@pytest.mark.parametrize(
    "kw",
    [
        {"algorithm": "sequential"},
        {"algorithm": "sequential", "engine": "pointwise"},
        {"algorithm": "hogwild", "hogwild_engine": "direct"},
        {"algorithm": "hogwild", "hogwild_engine": "gemm"},
        {"algorithm": "smartigan"},
        {"algorithm": "smartigan*"},
    ],
    ids=lambda kw: "-".join(kw.values()),
)
def test_estimator_with_tiny_weights(kw):
    """``hartigan_stable_`` is exact for tiny weights and data, also after
    one or two iterations (partitions that are not fixed points)."""
    for seed in range(5):
        r = np.random.default_rng(seed)
        X = r.normal(size=(4, 2))[r.integers(4, size=60)] * 3 + r.normal(size=(60, 2))
        X = X * 10.0 ** r.uniform(-12, 1)
        for lo, hi in MODES:
            w = 10.0 ** r.uniform(lo, hi, len(X))
            for max_iter in (1, 2, 300):
                km = HartiganKMeans(4, n_init=1, random_state=seed, max_iter=max_iter, **kw)
                km.fit(X, sample_weight=w)
                stable = not ExactPartition(X, km.labels_, 4, w).violations().any()
                assert km.hartigan_stable_ == stable, (seed, lo, hi, max_iter)


@pytest.mark.parametrize("value", [0.25, 0.75, 3.0])
@pytest.mark.parametrize("weight", [5e-324, 1e-320, 2.0**-1022])
def test_moments_with_tiny_weights(value, weight):
    """Identical rows with tiny equal weights: the products w x no longer
    underflow (the weights are scaled by a power of two first), so the
    centre is the value itself and the SSE 0."""
    X = np.full((2, 1), value)
    km = HartiganKMeans(1, init=X[:1].copy(), random_state=1, n_threads=1)
    km.fit(X, sample_weight=np.full(2, weight))
    assert km.cluster_centers_.item() == value
    assert km.inertia_ == 0.0
