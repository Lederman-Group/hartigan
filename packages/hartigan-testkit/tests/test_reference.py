# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
import numpy as np
import pytest

from hartigan_testkit.checks import hartigan_violations, sse
from hartigan_testkit.reference import lloyd, sequential_hartigan


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("order", ["index", "permutation", "reshuffle"])
def test_reference_ends_at_fixed_point(seed, order):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(60, 3)) + rng.integers(0, 3, (60, 1)) * 3
    lab0 = rng.permutation(60) % 4
    r = sequential_hartigan(X, lab0, 4, order=order, random_state=seed)
    assert r["converged"]
    assert not hartigan_violations(X, r["labels"], 4).any()
    assert r["inertia"] <= sse(X, lab0, 4)


def test_reference_monotone_in_max_iter():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(100, 2))
    lab0 = rng.permutation(100) % 6
    prev = sse(X, lab0, 6)
    for t in range(1, 8):
        r = sequential_hartigan(X, lab0, 6, max_iter=t)
        assert r["inertia"] <= prev + 1e-12
        prev = r["inertia"]


def test_reference_brute_force_one_sweep():
    """Index-order sweep == literally trying every transfer with exact SSEs."""
    rng = np.random.default_rng(2)
    X = rng.normal(size=(25, 2))
    lab = rng.permutation(25) % 3
    r = sequential_hartigan(X, lab, 3, max_iter=1, tie_tol=0.0)
    cur = lab.copy()
    for i in range(25):
        if np.sum(cur == cur[i]) == 1:
            continue
        base = sse(X, cur, 3)
        best, bj = 0.0, cur[i]
        for j in range(3):
            if j == cur[i]:
                continue
            t = cur.copy()
            t[i] = j
            gain = sse(X, t, 3) - base
            if gain < best - 1e-12:
                best, bj = gain, j
        cur[i] = bj
    np.testing.assert_array_equal(r["labels"], cur)


def test_lloyd_reference_converges():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(50, 2))
    r = lloyd(X, X[:3])
    assert r["converged"]
