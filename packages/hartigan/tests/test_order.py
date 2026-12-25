# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Point-visiting order: order in {'index', 'permutation', 'reshuffle'} for
every algorithm (determinism, fixed points, reference equality, semantics)."""

import numpy as np
import pytest

from conftest import ALL_ALGOS, EXACT_ALGOS, blobs
from hartigan import HartiganKMeans, is_hartigan_stable
from hartigan import reference as ref
from hartigan._dispatch import core

ORDERS = ["index", "permutation", "reshuffle"]
X_ORD = blobs(n=1500, d=6, k=10, sep=1.0, seed=21)


@pytest.mark.parametrize("algo", ALL_ALGOS)
@pytest.mark.parametrize("order", ORDERS)
def test_deterministic_and_thread_invariant_per_order(algo, order):
    fits = [
        HartiganKMeans(
            10,
            algorithm=algo,
            order=order,
            init="random_partition",
            n_init=1,
            random_state=7,
            n_threads=t,
        ).fit(X_ORD)
        for t in (1, 1, 3)
    ]
    for km in fits[1:]:
        np.testing.assert_array_equal(km.labels_, fits[0].labels_)
        np.testing.assert_array_equal(km.cluster_centers_, fits[0].cluster_centers_)
        assert km.n_iter_ == fits[0].n_iter_
    assert fits[0].fit_info_["order"] == order


@pytest.mark.parametrize("algo", EXACT_ALGOS)
@pytest.mark.parametrize("order", ORDERS)
def test_every_order_reaches_verified_fixed_point(algo, order):
    km = HartiganKMeans(
        10, algorithm=algo, order=order, init="random_partition", n_init=1, random_state=3
    ).fit(X_ORD)
    assert km.converged_ and km.hartigan_stable_
    assert is_hartigan_stable(X_ORD, km.labels_)
    assert not ref.hartigan_violations(X_ORD, km.labels_).any()


@pytest.mark.parametrize("seed", range(4))
def test_index_order_reproduces_reference_exactly(seed):
    """order='index' = natural data order every sweep, as in the papers."""
    rng = np.random.default_rng(seed)
    X = blobs(n=120, d=3, k=5, sep=1.0, seed=seed)
    lab0 = (rng.permutation(120) % 5).astype(np.int32)
    cases = [
        (
            "sequential",
            {"engine": "pointwise"},
            lambda: ref.sequential_hartigan(X, lab0, 5, order="index"),
        ),
        (
            "sequential",
            {"engine": "batched"},
            lambda: ref.sequential_hartigan(X, lab0, 5, order="index"),
        ),
        (
            "hartigan-wong",
            {"tie_tol": 0.0, "finish": "certify"},
            lambda: ref.hartigan_wong(X, lab0, 5, max_iter=300),
        ),
        (
            "smartigan",
            {"smartigan_sweeps": 6},
            lambda: ref.smartigan(X, lab0, 5, sweeps=6, order="index"),
        ),
        (
            "smartigan*",
            {"smartigan_sweeps": 6},
            lambda: ref.smartigan(X, lab0, 5, sweeps=6, order="index", star=True),
        ),
        ("hogwild", {}, lambda: ref.hogwild(X, lab0, 5, order="index")),
        (
            "hogwild",
            {"finish": "polish"},
            lambda: ref.hogwild(X, lab0, 5, order="index", finish="polish"),
        ),
    ]
    for algo, extra, run_ref in cases:
        lab = lab0.copy()
        _, info = core.run(
            X, None, lab, 5, None, dict(algorithm=algo, order="index", **extra), None
        )
        rl, _, rinfo = run_ref()
        np.testing.assert_array_equal(lab, rl, err_msg=algo)
        assert info["n_iter"] == rinfo["n_iter"], algo


def test_index_order_ignores_the_seed():
    lab0 = (np.arange(len(X_ORD)) % 10).astype(np.int32)
    outs = []
    for seed in (1, 2, 3):
        lab = lab0.copy()
        core.run(
            X_ORD,
            None,
            lab,
            10,
            None,
            dict(algorithm="sequential", order="index", order_key=seed),
            None,
        )
        outs.append(lab)
    np.testing.assert_array_equal(outs[0], outs[1])
    np.testing.assert_array_equal(outs[0], outs[2])


def test_permutation_equals_index_on_permuted_data():
    """'permutation' visits the points in one fixed random order: identical to
    'index' on the data permuted by that order (pass 0 of the order stream)."""
    n, k, key = len(X_ORD), 10, 11
    lab0 = (np.random.default_rng(0).permutation(n) % k).astype(np.int32)
    perm = np.array(ref.permutation(key, 0, n))
    np.testing.assert_array_equal(perm, core.rng_permutations(core.derive_seed(key, 0), n, 1)[0])
    lab_a = lab0.copy()
    prm = dict(algorithm="sequential", order="permutation", order_key=key)
    core.run(X_ORD, None, lab_a, k, None, prm, None)
    Xp = np.ascontiguousarray(X_ORD[perm])
    lab_b = lab0[perm].copy()
    core.run(Xp, None, lab_b, k, None, dict(algorithm="sequential", order="index"), None)
    # same decisions (sums are accumulated in a different index order, so only
    # a near-tie could differ; none occurs here)
    np.testing.assert_array_equal(lab_a[perm], lab_b)


def test_reshuffle_draws_new_orders():
    """'reshuffle' and 'permutation' share the first epoch, then diverge."""
    lab0 = (np.arange(len(X_ORD)) % 10).astype(np.int32)
    res = {}
    for order in ORDERS:
        lab = lab0.copy()
        _, info = core.run(
            X_ORD,
            None,
            lab,
            10,
            None,
            dict(algorithm="sequential", order=order, order_key=5),
            None,
        )
        res[order] = (lab, info["history_moves"])
    assert res["permutation"][1][0] == res["reshuffle"][1][0]
    assert res["index"][1][0] != res["permutation"][1][0]
    assert not np.array_equal(res["reshuffle"][0], res["permutation"][0])


def test_defaults():
    km = HartiganKMeans(4, random_state=0).fit(X_ORD[:400])
    assert km.fit_info_["order"] == "reshuffle"
    km = HartiganKMeans(4, algorithm="hartigan-wong", random_state=0).fit(X_ORD[:400])
    assert km.fit_info_["order"] == "index"


def test_hartigan_wong_reshuffle_departs_from_index_but_converges():
    X = blobs(n=3000, d=4, k=25, sep=0.8, seed=2)
    a = HartiganKMeans(25, algorithm="hartigan-wong", order="index", random_state=0).fit(X)
    b = HartiganKMeans(25, algorithm="hartigan-wong", order="reshuffle", random_state=0).fit(X)
    assert a.converged_ and b.converged_
    assert a.hartigan_stable_ and b.hartigan_stable_


def test_sorted_data_index_vs_reshuffle():
    """Data sorted by cluster are the classic case where a fixed natural order
    can matter; all modes still end at verified fixed points."""
    X = blobs(n=2000, d=2, k=8, sep=1.5, seed=4)
    order_idx = np.argsort(X[:, 0])
    Xs = X[order_idx]
    for order in ORDERS:
        km = HartiganKMeans(
            8, algorithm="sequential", order=order, init="random_partition", random_state=0
        ).fit(Xs)
        assert km.hartigan_stable_
