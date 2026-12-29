# SPDX-License-Identifier: MIT AND BSD-3-Clause
# Copyright (c) 2026, Roy R. Lederman, MIT.
# test_same_partition is ported from scikit-learn 1.9.1
# (sklearn/cluster/tests/test_k_means.py, test_is_same_clustering).  Original
# code: Copyright (c) 2007-2026 The scikit-learn developers.  All rights
# reserved.  Licensed under the BSD 3-Clause License; the full text is in
# LICENSES/scikit-learn-BSD-3-Clause.txt of the hartigan-testkit distribution.
from fractions import Fraction

import numpy as np
import pytest

from hartigan_testkit.checks import (
    centroids,
    hartigan_violations,
    is_hartigan_stable,
    lloyd_violations,
    same_partition,
    sse,
    transfer_deltas,
)


def test_exact_tie_is_not_a_violation():
    X = np.array([[-1.0], [0.0], [1.0]])
    delta, removal, _ = transfer_deltas(X, [0, 0, 1], 2)
    assert delta[1, 1] == 0.0  # 1/2 * 1 - 2 * 0.25
    assert removal[1] == 0.5
    assert is_hartigan_stable(X, [0, 0, 1])


def test_improving_transfer_detected_and_delta_exact():
    X = np.array([[0.0], [1.0], [10.0], [11.0], [2.0]])
    lab = np.array([0, 0, 1, 1, 1])  # 2.0 belongs with {0, 1}
    viol = hartigan_violations(X, lab)
    assert viol.tolist() == [False, False, False, False, True]
    delta, _, _ = transfer_deltas(X, lab)
    new = lab.copy()
    new[4] = 0
    assert sse(X, new) - sse(X, lab) == pytest.approx(delta[4, 0], rel=1e-12)


def test_weighted_delta_matches_sse_change():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 3))
    w = rng.uniform(0.5, 2, 30)
    lab = rng.permutation(30) % 4
    delta, _, _ = transfer_deltas(X, lab, 4, w)
    for i in range(30):
        for j in range(4):
            if j == lab[i]:
                continue
            new = lab.copy()
            new[i] = j
            assert sse(X, new, 4, w) - sse(X, lab, 4, w) == pytest.approx(
                delta[i, j], rel=1e-9, abs=1e-12
            )


def _fraction_violations(X, lab, k, w):
    """Textbook definition in rational arithmetic (1-d, tiny problems)."""
    x = [Fraction(float(v)) for v in np.ravel(X)]
    wf = [Fraction(float(v)) for v in w]
    W = [sum((wf[i] for i in range(len(x)) if lab[i] == j), Fraction(0)) for j in range(k)]
    S = [sum((wf[i] * x[i] for i in range(len(x)) if lab[i] == j), Fraction(0)) for j in range(k)]
    out = []
    for i in range(len(x)):
        a = lab[i]
        if W[a] - wf[i] <= 0:  # pinned
            out.append(False)
            continue
        stay = wf[i] * W[a] / (W[a] - wf[i]) * (x[i] - S[a] / W[a]) ** 2
        out.append(
            any(
                wf[i] * W[j] / (W[j] + wf[i]) * (x[i] - S[j] / W[j]) ** 2 < stay
                for j in range(k)
                if j != a
            )
        )
    return np.array(out)


@pytest.mark.parametrize(
    ("values", "weights"),
    [
        ([0.0, 10.0, 30.0], [5e-324] * 3),  # factors round to 0 or 2^-1074
        ([0.0, 1e-40, 1e150], [1e170, 1e170, 1e-200]),  # W_b/(W_b + w) below normal
        ([0.0, 1.0, 2.0], [1e308] * 3),  # a total weight beyond the float range
        ([0.0, 1.0, 2.0], [1e308, 1e308, 1.0]),
    ],
)
def test_weights_at_the_float_limits(values, weights):
    """Factors without a relative error bound (subnormal or zero) and
    totals beyond the float range leave the float filter undecided; the
    rational arithmetic decides."""
    X = np.array(values)[:, None]
    lab = np.array([0, 0, 1])
    want = _fraction_violations(X, lab, 2, weights)
    np.testing.assert_array_equal(hartigan_violations(X, lab, sample_weight=weights), want)


def test_singletons_are_pinned():
    X = np.array([[0.0], [5.0], [5.1]])
    assert not hartigan_violations(X, [0, 1, 1]).any()
    delta, _, _ = transfer_deltas(X, [0, 1, 1])
    assert np.isinf(delta[0, 1])


def test_hartigan_implies_lloyd_on_random_fixed_point():
    from hartigan_testkit.reference import sequential_hartigan

    rng = np.random.default_rng(3)
    X = rng.normal(size=(80, 2))
    r = sequential_hartigan(X, rng.permutation(80) % 5, 5)
    assert r["converged"]
    assert not hartigan_violations(X, r["labels"], 5).any()
    assert not lloyd_violations(X, r["labels"], k=5).any()


def test_lloyd_but_not_hartigan_stable_example():
    # {0, 2} and {3}: Lloyd-stable (2 is equidistant to the centres 1 and 3),
    # but moving 2 to the singleton {3} lowers the SSE by 1.5.
    X = np.array([[0.0], [2.0], [3.0]])
    lab = [0, 0, 1]
    assert not lloyd_violations(X, lab).any()
    delta, _, _ = transfer_deltas(X, lab)
    # removal of 2 from {0,2}: 2 * 1^2 = 2; insertion into {3}: 1/2 * 1 = 0.5
    assert delta[1, 1] == pytest.approx(-1.5)
    assert hartigan_violations(X, lab)[1]


def test_centroids_empty_cluster_nan():
    C = centroids(np.ones((3, 2)), [0, 0, 0], 2)
    assert np.all(np.isnan(C[1]))


def test_same_partition():
    # port of scikit-learn's test_is_same_clustering (BSD-3, see LICENSES/)
    labels1 = np.array([1, 0, 0, 1, 2, 0, 2, 1], dtype=np.int32)
    assert same_partition(labels1, labels1)
    labels2 = np.array([0, 2, 2, 0, 1, 2, 1, 0], dtype=np.int32)
    assert same_partition(labels1, labels2)
    labels3 = np.array([1, 0, 0, 2, 2, 0, 2, 1], dtype=np.int32)
    assert not same_partition(labels1, labels3)


def test_fixed_point_capability_selects_the_check():
    from types import SimpleNamespace

    from hartigan_testkit.checks import fixed_point_violations, float64_violations

    # 1-D, offset 1e8: {0, 2} and {3} shifted; moving 2 lowers the SSE by 1.5
    X = np.array([[0.0], [2.0], [3.0]]) + 1e8
    lab = [0, 0, 1]
    exact = SimpleNamespace(fixed_point="exact")
    flt = SimpleNamespace(fixed_point="float64")
    assert fixed_point_violations(exact, X, lab)[1]
    assert fixed_point_violations(flt, X, lab)[1] == float64_violations(X, lab)[1]


@pytest.mark.parametrize(
    ("X", "weight", "rtol", "want"),
    [
        ([1e152, 5e152, 0.0], 1e5, 0.0, [True, False, False]),
        ([1e151, 3e151, 2.4e151], 1e6, 0.0, [True, True, False]),
        ([1e151, 3e151, 2.4e151], 1e6, 0.9, [False, True, False]),
    ],
)
def test_costs_beyond_the_float_range(X, weight, rtol, want):
    """Removal and insertion costs that overflow float64 are decided
    exactly (weights 1e5 / 1e6: removal costs above 2**1024); before, an
    infinite bound excluded the first violation (``inf >= inf``) or
    reported a transfer that does not improve by the ``rtol`` share."""
    X = np.array(X)[:, None]
    w = np.full(3, weight)
    x, f = [Fraction(v) for v in X[:, 0]], Fraction(w[0])
    c0 = (x[0] + x[1]) / 2
    exact = [
        (f / 2 * (x[i] - x[2]) ** 2 < (1 - Fraction(rtol)) * 2 * f * (x[i] - c0) ** 2)
        for i in (0, 1)
    ]
    assert [*exact, False] == want
    assert hartigan_violations(X, [0, 0, 1], 2, sample_weight=w, rtol=rtol).tolist() == want
