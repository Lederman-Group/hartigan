# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Compiled algorithms reproduce the pure-Python reference decision for decision.

The reference (hartigan.reference) evaluates every transfer test in full with
NumPy; the compiled core uses live sets, Hamerly-type bounds, batched
certificates, early abandoning and multithreading.  All of these are exact, so
labels, iteration counts and centers must coincide.
"""

import numpy as np
import pytest

from hartigan import reference as ref
from hartigan._dispatch import core


def _problem(seed, n_max=150, d_max=6, k_max=8, weighted=False):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(12, n_max))
    d = int(rng.integers(1, d_max))
    k = int(rng.integers(2, min(k_max, n // 2)))
    centers = rng.normal(size=(k, d)) * rng.uniform(0.5, 3)
    X = centers[rng.integers(0, k, n)] + rng.normal(size=(n, d))
    lab0 = (rng.permutation(n) % k).astype(np.int32)
    w = rng.uniform(0.2, 3.0, n) if weighted else None
    return X, w, lab0, k


def _run(X, w, lab0, k, params, init_centers=None):
    lab = lab0.copy()
    C, info = core.run(np.ascontiguousarray(X), w, lab, k, init_centers, params, None)
    return lab, np.asarray(C), info


SEEDS = range(12)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("order", ["index", "permutation", "reshuffle"])
@pytest.mark.parametrize("engine", ["pointwise", "batched"])
def test_exact_matches_reference(seed, order, engine):
    X, _, lab0, k = _problem(seed)
    prm = dict(algorithm="sequential", engine=engine, order=order, order_key=seed + 1)
    lab, C, info = _run(X, None, lab0, k, prm)
    rl, rc, rinfo = ref.sequential_hartigan(X, lab0, k, order=order, order_key=seed + 1)
    np.testing.assert_array_equal(lab, rl)
    assert info["n_iter"] == rinfo["n_iter"]
    assert info["converged"] and info["hartigan_stable"]
    np.testing.assert_allclose(C, rc, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("engine", ["pointwise", "batched"])
def test_exact_weighted_matches_reference(seed, engine):
    X, w, lab0, k = _problem(seed, weighted=True)
    prm = dict(algorithm="sequential", engine=engine, order="reshuffle", order_key=seed)
    lab, C, info = _run(X, w, lab0, k, prm)
    rl, rc, rinfo = ref.sequential_hartigan(
        X, lab0, k, sample_weight=w, order="reshuffle", order_key=seed
    )
    np.testing.assert_array_equal(lab, rl)
    assert info["n_iter"] == rinfo["n_iter"]
    np.testing.assert_allclose(C, rc, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("bmax", [64, 128, 4096])
def test_batched_multi_batch_matches_pointwise(seed, bmax):
    """Many batches per epoch with certificates and ambiguous points."""
    rng = np.random.default_rng(seed)
    n, d, k = 1500, 3, 12
    X = rng.normal(size=(k, d))[rng.integers(0, k, n)] * 2 + rng.normal(size=(n, d))
    lab0 = (rng.permutation(n) % k).astype(np.int32)
    lb, Cb, ib = _run(
        X,
        None,
        lab0,
        k,
        dict(
            algorithm="sequential",
            engine="batched",
            order_key=4,
            batch_min=64,
            batch_max=bmax,
            n_threads=3,
            team_min_work=1,  # every block on the team (speculative pass)
        ),
    )
    lo, Co, io = _run(
        X, None, lab0, k, dict(algorithm="sequential", engine="pointwise", order_key=4)
    )
    np.testing.assert_array_equal(lb, lo)
    assert ib["n_iter"] == io["n_iter"]
    np.testing.assert_array_equal(Cb, Co)  # bitwise: same arithmetic


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("cert_min_d", [0, None])
def test_batched_shrinking_blocks_match_pointwise(seed, dtype, cert_min_d):
    """Many transfers per block at high d (unstructured data) shrink
    the blocks from the default to batch_min and back; drift certificates and
    exact re-evaluations after transfers decide every point as the pointwise
    engine does.  ``cert_min_d=0`` forces the drift certificate on (by
    default it is tried from d = 4096 on only)."""
    rng = np.random.default_rng([4, seed])
    n, d, k = 2500, 200, 12
    X = rng.normal(size=(n, d)).astype(dtype)
    lab0 = (rng.permutation(n) % k).astype(np.int32)
    common = dict(algorithm="sequential", order="permutation", order_key=seed, max_iter=40)
    blk = dict(common, engine="batched", n_threads=4)
    if cert_min_d is not None:
        blk["cert_min_d"] = cert_min_d
    lb, Cb, ib = _run(X, None, lab0, k, blk)
    lo, Co, io = _run(X, None, lab0, k, dict(common, engine="pointwise", n_threads=1))
    np.testing.assert_array_equal(lb, lo)
    assert ib["n_iter"] == io["n_iter"]
    np.testing.assert_array_equal(Cb, Co)


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("weighted", [False, True])
def test_engine_switches_are_invisible(seed, dtype, weighted):
    """The batched engine may hand an epoch over to the
    pointwise engine at any block boundary and resume batched later (the
    adaptive fallback on worker participation).  ``engine_alternate`` forces
    such switches deterministically (pointwise every other epoch, a switch
    after 1-4 blocks otherwise); labels, centres, iteration counts, SSE and
    the stability verdict equal those of either engine alone."""
    rng = np.random.default_rng([7, seed])
    n = 2500
    d, k = [(2, 5), (8, 12), (40, 9), (130, 6)][seed % 4]
    X = (rng.normal(size=(k, d))[rng.integers(0, k, n)] + rng.normal(size=(n, d))).astype(dtype)
    w = rng.uniform(0.2, 3.0, n) if weighted else None
    lab0 = (rng.permutation(n) % k).astype(np.int32)
    common = dict(algorithm="sequential", order="reshuffle", order_key=seed, max_iter=60)
    blk = dict(common, engine="batched", n_threads=3, batch_min=64, batch_max=128, team_min_work=1)
    lp, Cp, ip = _run(X, w, lab0, k, dict(common, engine="pointwise", n_threads=1))
    for params in (
        blk,
        dict(blk, engine_alternate=True),
        dict(blk, engine_alternate=True, cert_min_d=0),
    ):
        lb, Cb, ib = _run(X, w, lab0, k, params)
        np.testing.assert_array_equal(lb, lp)
        np.testing.assert_array_equal(Cb, Cp)
        for key in ("n_iter", "n_moves", "inertia", "hartigan_stable", "n_undecided", "converged"):
            assert ib[key] == ip[key], key
    assert ib["n_engine_fallbacks"] > 0


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("star", [False, True])
@pytest.mark.parametrize("order", ["index", "permutation", "reshuffle"])
def test_smartigan_matches_reference(seed, star, order):
    X, w, lab0, k = _problem(seed, weighted=seed % 2 == 1)
    algo = "smartigan*" if star else "smartigan"
    params = dict(
        algorithm=algo,
        smartigan_key=seed,
        order_key=seed + 100,
        smartigan_sweeps=7,
        order=order,
        finish="polish",
    )
    lab, C, info = _run(X, w, lab0, k, params)
    rl, rc, rinfo = ref.smartigan(
        X,
        lab0,
        k,
        sample_weight=w,
        sweeps=7,
        smartigan_key=seed,
        order_key=seed + 100,
        star=star,
        order=order,
    )
    np.testing.assert_array_equal(lab, rl)
    assert info["n_iter"] == rinfo["n_iter"]
    if star:
        assert info["hartigan_stable"]


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("finish", ["polish", "certify"])
@pytest.mark.parametrize("p", [0.3, 0.75])
@pytest.mark.parametrize("order", ["index", "reshuffle"])
def test_hogwild_matches_reference(seed, finish, p, order):
    X, w, lab0, k = _problem(seed, weighted=seed % 3 == 0)
    params = dict(
        algorithm="hogwild",
        hogwild_key=seed,
        order_key=seed + 7,
        finish=finish,
        batch_fraction=p,
        n_threads=2,
        order=order,
    )
    lab, C, info = _run(X, w, lab0, k, params)
    rl, rc, rinfo = ref.hogwild(
        X,
        lab0,
        k,
        sample_weight=w,
        hogwild_key=seed,
        order_key=seed + 7,
        finish=finish,
        batch_fraction=p,
        order=order,
    )
    np.testing.assert_array_equal(lab, rl)
    assert info["n_iter"] == rinfo["n_iter"]
    assert info["n_passes"] == rinfo["n_passes"]


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("live", ["exact", "burkardt", "off"])
@pytest.mark.parametrize("order", ["index", "permutation", "reshuffle"])
def test_hartigan_wong_matches_reference(seed, live, order):
    """Partition start (labels) and centre start, all live-set tests and orders."""
    X, _, lab0, k = _problem(seed)
    params = dict(
        algorithm="hartigan-wong", order=order, order_key=seed, live_sets=live, finish="certify"
    )
    lab, C, info = _run(X, None, lab0, k, params)
    rl, rc, rinfo = ref.hartigan_wong(X, lab0, k, order=order, order_key=seed, live_sets=live)
    np.testing.assert_array_equal(lab, rl)
    np.testing.assert_array_equal(C, rc)
    assert (info["ifault"], info["iter"]) == (rinfo["ifault"], rinfo["iter"])
    Z = X[np.random.default_rng(seed).choice(len(X), k, replace=False)]
    lab, C, info = _run(X, None, lab0, k, params, init_centers=Z)
    rl, rc, rinfo = ref.hartigan_wong(
        X, None, k, init_centers=Z, order=order, order_key=seed, live_sets=live
    )
    if rinfo["ifault"] == 1:  # the core restarts from the refilled partition
        assert info["restarted"]
        return
    np.testing.assert_array_equal(lab, rl)
    np.testing.assert_array_equal(C, rc)
    assert (info["ifault"], info["iter"]) == (rinfo["ifault"], rinfo["iter"])


ALGOS = [
    dict(algorithm="sequential", engine="pointwise"),
    dict(algorithm="sequential", engine="batched"),
    dict(algorithm="hartigan-wong", hw_tie_tol=1e-12, hw_cycle_detection=True, qtran_cap=10**6),
    dict(algorithm="hogwild"),
    dict(algorithm="hogwild", finish="polish"),
    dict(algorithm="smartigan*"),
]


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("prm", ALGOS, ids=lambda p: "-".join(map(str, p.values())))
def test_float32_input_equals_float64_of_same_values(seed, prm):
    """float32 data is read in float64 (shifted by mu in float64): bit-identical
    to float64 input of the same values, centred in float64."""
    X, _, lab0, k = _problem(seed)
    X32 = (X * 3 + 100.0).astype(np.float32)  # offset: centring matters
    X64 = X32.astype(np.float64)
    mu = np.asarray(core.column_mean(X32, 2))
    np.testing.assert_array_equal(mu, np.asarray(core.column_mean(X64, 3)))
    prm = dict(prm, order_key=1, hogwild_key=2, smartigan_key=3, order="permutation")
    l32, C32, i32 = _run_mu(X32, lab0, k, prm, mu)
    l64, C64, i64 = _run(X64 - mu, None, lab0, k, prm)
    np.testing.assert_array_equal(l32, l64)
    np.testing.assert_array_equal(C32, C64)
    assert i32["n_iter"] == i64["n_iter"] and i32["inertia"] == i64["inertia"]


def _run_mu(X, lab0, k, params, mu):
    lab = lab0.copy()
    C, info = core.run(np.ascontiguousarray(X), None, lab, k, None, params, None, mu)
    return lab, np.asarray(C), info


@pytest.mark.parametrize("shifted", [False, True])
def test_classification_matches_reference(shifted):
    """The core's rigorous classification (0 / 1 / 2) equals the reference's,
    and its certain verdicts agree with the exact (rational) answer."""
    from hartigan._exact import exact_violations

    for seed in range(8):
        X, w, lab0, k = _problem(seed, weighted=seed % 2 == 0)
        c_core = np.asarray(core.hartigan_classify(np.ascontiguousarray(X), w, lab0, k, shifted, 2))
        c_ref = ref.hartigan_classify(X, lab0, w, shifted)
        np.testing.assert_array_equal(c_core, c_ref)
        exact = exact_violations(X, lab0, k, w)
        assert np.all(exact[c_core == 1]) and not np.any(exact[c_core == 0])
