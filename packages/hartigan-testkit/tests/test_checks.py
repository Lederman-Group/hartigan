# SPDX-License-Identifier: MIT AND BSD-3-Clause
# Copyright (c) 2026, Roy R. Lederman, MIT.
# test_same_partition is ported from scikit-learn 1.9.1
# (sklearn/cluster/tests/test_k_means.py, test_is_same_clustering).  Original
# code: Copyright (c) 2007-2026 The scikit-learn developers.  All rights
# reserved.  Licensed under the BSD 3-Clause License; the full text is in
# LICENSES/scikit-learn-BSD-3-Clause.txt of the hartigan-testkit distribution.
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
