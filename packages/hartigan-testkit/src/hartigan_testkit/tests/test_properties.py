# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Property-based tests (hypothesis).

Data are generated from a drawn seed and shape (generic Gaussian data, small
integers with many exact ties/duplicates, repeated rows) so that shrinking
still produces readable counterexamples (seed, n, d, k, kind).

Properties
----------
* converged results of *exact* adapters are Hartigan fixed points, verified
  exactly (rational arithmetic, see ``checks.py``);
* Hartigan-stable => Lloyd-stable (checked on the same results);
* reported inertia / centres are consistent with the labels;
* SSE is non-increasing in ``max_iter`` for ``monotone`` adapters
  (black-box: same initialisation, ``max_iter = 1, 2, 3, ...``), starting
  below the SSE of the initial partition;
* clusters are never emptied (every initial cluster stays non-empty);
* results do not depend on the number of threads (``threads`` adapters);
* power-of-two scaling of the weights leaves the result unchanged.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from hartigan_testkit import fit_checked, require
from hartigan_testkit._testutil import init_kwargs, make_data, n_distinct
from hartigan_testkit.checks import (
    centroids,
    fixed_point_violations,
    lloyd_violations,
    sse,
)

pytestmark = pytest.mark.hk_property


@st.composite
def problems(draw, n_max=40, d_max=4, k_max=6):
    seed = draw(st.integers(0, 2**31 - 1))
    kind = draw(st.sampled_from(["gauss", "gauss", "int", "dups"]))
    n = draw(st.integers(4, n_max))
    d = draw(st.integers(1, d_max))
    X = make_data(seed, n, d, kind)
    nd = n_distinct(X)
    assume(nd >= 2)
    k = draw(st.integers(2, max(2, min(k_max, nd, n - 1))))
    assume(k <= nd)
    init_seed = draw(st.integers(0, 1000))
    return X, k, init_seed


def _fit(adapter, X, k, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit_checked(adapter, X, k, **kw)


def _require_converged(adapter, X, res):
    """Implementations with the published strict floating-point tests
    (``fixed_point="float64"``: R, 1979) can transfer points back and forth
    on rounding-level gains when exact ties exist (integer data, duplicate
    rows) until ``max_iter``, as R does; such examples are discarded.
    Everything else must converge."""
    if not res["converged"] and adapter.capabilities.fixed_point == "float64":
        ties = bool(np.all(np.round(X) == X)) or n_distinct(X) < len(X)
        assume(not ties)
    assert res["converged"]


@given(problems())
def test_converged_is_hartigan_and_lloyd_fixed_point(hk_adapter, prob):
    require(hk_adapter, "exact")
    X, k, s = prob
    kw = init_kwargs(hk_adapter, X, k, s)
    res = _fit(hk_adapter, X, k, max_iter=500, **kw)
    _require_converged(hk_adapter, X, res)
    lab = res["labels"]
    viol = fixed_point_violations(hk_adapter.capabilities, X, lab, k)
    assert not viol.any(), f"improving transfers for samples {np.flatnonzero(viol)[:10]}"
    assert not lloyd_violations(X, lab, k=k).any(), "Hartigan-stable but not Lloyd-stable"


@given(problems())
def test_result_consistency_and_no_empty_cluster(hk_adapter, prob):
    X, k, s = prob
    kw = init_kwargs(hk_adapter, X, k, s)
    res = _fit(hk_adapter, X, k, **kw)
    lab = res["labels"]
    np.testing.assert_allclose(res["centers"], centroids(X, lab, k), rtol=1e-9, atol=1e-9)
    assert res["inertia"] == pytest.approx(sse(X, lab, k), rel=1e-9, abs=1e-9)
    if hk_adapter.capabilities.exact:
        assert np.bincount(lab, minlength=k).min() > 0, "a cluster became empty"


@given(problems(n_max=30))
def test_sse_nonincreasing_in_max_iter(hk_adapter, prob):
    require(hk_adapter, "monotone")
    X, k, s = prob
    kw = init_kwargs(hk_adapter, X, k, s)
    # initial SSE only for explicit partitions (nearest-centre ties are
    # implementation defined)
    lab0 = kw.get("init_labels")
    prev = np.inf if lab0 is None else sse(X, lab0, k)
    tol = 1e-10 * float(np.sum((X - X.mean(0)) ** 2)) + 1e-12
    for t in range(1, 6):
        res = _fit(hk_adapter, X, k, max_iter=t, random_state=0, **kw)
        assert res["inertia"] <= prev + tol, f"SSE increased at max_iter={t}"
        prev = res["inertia"]
        if res["converged"]:
            break


@given(problems(n_max=300, d_max=6, k_max=8))
def test_thread_count_invariance(hk_adapter, prob):
    require(hk_adapter, "threads")
    X, k, s = prob
    kw = init_kwargs(hk_adapter, X, k, s)
    r1 = _fit(hk_adapter, X, k, n_threads=1, random_state=3, **kw)
    r3 = _fit(hk_adapter, X, k, n_threads=3, random_state=3, **kw)
    np.testing.assert_array_equal(r1["labels"], r3["labels"])
    np.testing.assert_array_equal(r1["centers"], r3["centers"])
    assert r1["n_iter"] == r3["n_iter"]


@given(problems(), st.sampled_from(["permutation", "reshuffle"]))
def test_random_orders_end_at_fixed_points(hk_adapter, prob, order):
    require(hk_adapter, "exact", orders=order)
    X, k, s = prob
    res = _fit(
        hk_adapter,
        X,
        k,
        order=order,
        random_state=s,
        max_iter=500,
        **init_kwargs(hk_adapter, X, k, s),
    )
    _require_converged(hk_adapter, X, res)
    assert not fixed_point_violations(hk_adapter.capabilities, X, res["labels"], k).any()


@given(problems(), st.integers(0, 2**31 - 1))
def test_weighted_fixed_point_and_weight_scaling(hk_adapter, prob, wseed):
    require(hk_adapter, "sample_weight", "exact", "deterministic")
    X, k, s = prob
    w = np.random.default_rng(wseed).uniform(0.25, 4.0, size=len(X))
    kw = init_kwargs(hk_adapter, X, k, s)
    res = _fit(hk_adapter, X, k, sample_weight=w, max_iter=500, random_state=0, **kw)
    assert res["converged"]
    assert not fixed_point_violations(hk_adapter.capabilities, X, res["labels"], k, w).any()
    assert res["inertia"] == pytest.approx(sse(X, res["labels"], k, w), rel=1e-9, abs=1e-9)
    # power-of-two scaling is exact in floating point -> identical decisions
    res2 = _fit(hk_adapter, X, k, sample_weight=w * 4.0, max_iter=500, random_state=0, **kw)
    np.testing.assert_array_equal(res["labels"], res2["labels"])


@given(problems())
def test_unit_weights_equal_no_weights(hk_adapter, prob):
    require(hk_adapter, "deterministic")
    X, k, s = prob
    kw = init_kwargs(hk_adapter, X, k, s)
    r0 = _fit(hk_adapter, X, k, random_state=0, **kw)
    r1 = _fit(hk_adapter, X, k, sample_weight=np.ones(len(X)), random_state=0, **kw)
    np.testing.assert_array_equal(r0["labels"], r1["labels"])
