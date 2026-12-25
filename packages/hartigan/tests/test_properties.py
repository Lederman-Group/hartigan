# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Property-based tests (hypothesis)."""

import numpy as np
from hypothesis import assume, given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from conftest import lloyd_stable
from hartigan import HartiganKMeans
from hartigan import reference as ref
from hartigan._dispatch import core

ALGOS = st.sampled_from(["sequential", "hartigan-wong", "hogwild", "smartigan*"])


@st.composite
def problems(draw, max_n=40, max_d=4, integer=False):
    n = draw(st.integers(2, max_n))
    d = draw(st.integers(1, max_d))
    k = draw(st.integers(1, min(n, 6)))
    if integer:  # many exact ties and duplicates
        elems = st.integers(-3, 3).map(float)
    else:
        elems = st.floats(-100, 100, allow_nan=False, allow_infinity=False, width=64)
    X = draw(hnp.arrays(np.float64, (n, d), elements=elems))
    return X, k


def _fit(X, k, algo, seed, **kw):
    return HartiganKMeans(k, algorithm=algo, random_state=seed, n_threads=2, **kw).fit(X)


@given(problems(), ALGOS, st.integers(0, 2**16), st.sampled_from(["k-means++", "random_partition"]))
def test_converged_result_is_hartigan_fixed_point(prob, algo, seed, init):
    X, k = prob
    km = _fit(X, k, algo, seed, init=init)
    assert np.bincount(km.labels_, minlength=k).min() >= 1
    assert km.converged_
    assert km.hartigan_stable_
    # independent exact verification: no single-point transfer lowers the SSE
    assert not ref.hartigan_violations(X, km.labels_).any()


@given(problems(integer=True), ALGOS, st.integers(0, 2**16))
def test_fixed_point_with_ties_and_duplicates(prob, algo, seed):
    X, k = prob
    km = _fit(X, k, algo, seed, init="random_partition")
    assert km.converged_ and km.hartigan_stable_
    assert not ref.hartigan_violations(X, km.labels_).any()


@given(problems(), ALGOS, st.integers(0, 2**16))
def test_hartigan_stable_implies_lloyd_stable(prob, algo, seed):
    X, k = prob
    km = _fit(X, k, algo, seed, init="random_partition")
    assume(km.hartigan_stable_)
    assert lloyd_stable(X, km.labels_, km.cluster_centers_.astype(np.float64), rtol=1e-9)


@given(
    problems(max_n=60),
    st.sampled_from(["pointwise", "batched"]),
    st.integers(0, 2**16),
    st.booleans(),
)
def test_sse_monotone_for_exact_variants(prob, engine, seed, weighted):
    X, k = prob
    n = len(X)
    assume(k >= 2 and n > k)
    rng = np.random.default_rng(seed)
    w = rng.uniform(0.1, 3, n) if weighted else None
    lab = (rng.permutation(n) % k).astype(np.int32)
    sse0 = ref.sse(X, lab, w)
    C, info = core.run(
        np.ascontiguousarray(X),
        w,
        lab,
        k,
        None,
        dict(algorithm="sequential", engine=engine, order_key=seed),
        None,
    )
    hist = [sse0, *info["history_sse"]]
    # absolute floor: rounding level of the SSE for data of this magnitude
    scale = max(sse0, 1e-12 * float((X**2).sum()), 1e-300)
    assert all(b <= a + 1e-9 * scale for a, b in zip(hist, hist[1:], strict=False))
    assert info["inertia"] <= sse0 + 1e-9 * scale
    # per-transfer monotonicity through the reference's per-epoch exact SSE
    rl, _, rinfo = ref.sequential_hartigan(X, (np.arange(n) % k), k, sample_weight=w)
    rh = rinfo["history_sse"]
    assert all(b <= a + 1e-9 * scale for a, b in zip(rh, rh[1:], strict=False))


@given(problems(max_n=30), st.integers(0, 2**16))
def test_hartigan_wong_monotone_and_matches_reference(prob, seed):
    X, k = prob
    n = len(X)
    assume(2 <= k < n)
    lab = (np.random.default_rng(seed).permutation(n) % k).astype(np.int32)
    sse0 = ref.sse(X, lab)
    lab_c = lab.copy()
    _, info = core.run(
        np.ascontiguousarray(X),
        None,
        lab_c,
        k,
        None,
        dict(
            algorithm="hartigan-wong",
            order="index",
            tie_tol=0.0,
            finish="certify",
            max_iter=300,
        ),
        None,
    )
    rl, _, rinfo = ref.hartigan_wong(X, lab, k, max_iter=300, quick_safety=1000 * n)
    np.testing.assert_array_equal(lab_c, rl)
    assert info["ifault"] == rinfo["ifault"] and info["iter"] == rinfo["iter"]
    assert info["inertia"] <= sse0 * (1 + 1e-9) + 1e-12 * float((X**2).sum())


@given(problems(max_n=50), st.integers(0, 2**16))
def test_sequential_reference_crosscheck_property(prob, seed):
    X, k = prob
    n = len(X)
    lab = (np.random.default_rng(seed).permutation(n) % k).astype(np.int32)
    lab_c = lab.copy()
    core.run(
        np.ascontiguousarray(X),
        None,
        lab_c,
        k,
        None,
        dict(algorithm="sequential", order="permutation", order_key=seed),
        None,
    )
    rl, _, _ = ref.sequential_hartigan(X, lab, k, order="permutation", order_key=seed)
    np.testing.assert_array_equal(lab_c, rl)
