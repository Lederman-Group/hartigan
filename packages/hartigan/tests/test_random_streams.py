# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""One public random_state -> independent SeedSequence child streams.

Reproducibility, independence of the streams (changing one aspect of a run
never shifts the draws of another) and thread-count invariance."""

import numpy as np
import pytest

from conftest import ALL_ALGOS, blobs
from hartigan import HartiganKMeans, kmeans_plusplus
from hartigan import reference as ref
from hartigan._dispatch import core
from hartigan._random import PURPOSES, Streams, root_sequence

X = blobs(n=600, d=5, k=8, sep=1.0, seed=31)


def _init_recorder():
    calls = []

    def init(X_, k, random_state):
        draws = random_state.randint(0, 2**31 - 1, size=4)
        calls.append(draws.tolist())
        return X_[np.sort(random_state.choice(len(X_), k, replace=False))]

    return init, calls


@pytest.mark.parametrize("algo", ALL_ALGOS)
def test_reproducible(algo):
    a = HartiganKMeans(8, algorithm=algo, init="random", n_init=3, random_state=5).fit(X)
    b = HartiganKMeans(8, algorithm=algo, init="random", n_init=3, random_state=5).fit(X)
    np.testing.assert_array_equal(a.labels_, b.labels_)
    np.testing.assert_array_equal(a.cluster_centers_, b.cluster_centers_)
    assert a.n_iter_ == b.n_iter_ and a.inertia_ == b.inertia_


def test_int_and_randomstate_equivalent():
    a = HartiganKMeans(8, init="random", random_state=42).fit(X)
    b = HartiganKMeans(8, init="random", random_state=np.random.RandomState(42)).fit(X)
    np.testing.assert_array_equal(a.labels_, b.labels_)
    assert a.fit_info_["random_state"]["entropy"] == b.fit_info_["random_state"]["entropy"]


def test_global_numpy_seed_controls_none():
    np.random.seed(3)  # noqa: NPY002 (the legacy global state is what None uses)
    a = HartiganKMeans(8, init="random", random_state=None).fit(X)
    np.random.seed(3)  # noqa: NPY002 (the legacy global state is what None uses)
    b = HartiganKMeans(8, init="random", random_state=None).fit(X)
    np.testing.assert_array_equal(a.labels_, b.labels_)


def test_seedsequence_and_generator_accepted():
    ss = np.random.SeedSequence(7)
    a = HartiganKMeans(8, random_state=ss).fit(X)
    b = HartiganKMeans(8, random_state=np.random.SeedSequence(7)).fit(X)
    np.testing.assert_array_equal(a.labels_, b.labels_)
    HartiganKMeans(8, random_state=np.random.default_rng(1)).fit(X)


@pytest.mark.parametrize(
    "seed",
    [
        np.random.SeedSequence(1, pool_size=8),
        np.random.SeedSequence(1, spawn_key=(3, 1), pool_size=16),
        np.random.SeedSequence(1),
        np.random.default_rng(4),
        None,
        11,
    ],
    ids=["pool8", "pool16-spawned", "seedsequence", "generator", "none", "int"],
)
def test_recorded_seed_replays_the_fit(seed):
    """numpy.random.SeedSequence(**fit_info_["random_state"]) gives the same
    streams (the pool size of the root included) and so the same fit."""
    x = np.array([0.0, 1.0, 4.0, 5.0, 10.0])[:, None]
    kw = {"init": "random", "n_init": 1, "order": "index", "n_threads": 1}
    a = HartiganKMeans(2, random_state=seed, **kw).fit(x)
    record = a.fit_info_["random_state"]
    assert set(record) == {"entropy", "spawn_key", "pool_size"}
    b = HartiganKMeans(2, random_state=np.random.SeedSequence(**record), **kw).fit(x)
    np.testing.assert_array_equal(a.labels_, b.labels_)
    assert a.inertia_ == b.inertia_
    assert b.fit_info_["random_state"] == record
    big = HartiganKMeans(8, init="random", n_init=3, random_state=seed).fit(X)
    again = HartiganKMeans(8, init="random", n_init=3).set_params(
        random_state=np.random.SeedSequence(**big.fit_info_["random_state"])
    )
    np.testing.assert_array_equal(again.fit(X).labels_, big.labels_)


def test_child_streams_are_distinct_and_keyed():
    st = Streams(root_sequence(0), 0)
    keys = {p: st.key(p) for p in PURPOSES}
    assert len(set(keys.values())) == len(PURPOSES)
    assert Streams(root_sequence(0), 1).key("init") != keys["init"]
    assert st.key("order", 1) != st.key("order", 0)
    # derived per-pass seeds are a pure function of (key, counter)
    for key, c in [(0, 0), (keys["order"], 3), (2**64 - 1, 2**40)]:
        assert core.derive_seed(key, c) == ref.derive_seed(key, c)


@pytest.mark.parametrize(
    "change",
    [
        {"order": "index"},
        {"order": "permutation"},
        {"algorithm": "hogwild"},
        {"algorithm": "hogwild", "batch_fraction": 0.3},
        {"algorithm": "smartigan*"},
        {"algorithm": "hartigan-wong"},
        {"relocate": True},
        {"engine": "pointwise"},
        {"max_iter": 2},
        {"n_threads": 3},
    ],
    ids=lambda d: ",".join(f"{k}={v}" for k, v in d.items()),
)
def test_init_draws_independent_of_other_options(change):
    """The init stream of every restart is the same whatever else changes."""
    init, base = _init_recorder()
    HartiganKMeans(8, init=init, n_init=3, random_state=11).fit(X)
    init2, other = _init_recorder()
    HartiganKMeans(8, init=init2, n_init=3, random_state=11, **change).fit(X)
    assert base == other
    assert len({tuple(c) for c in base}) == 3  # restarts draw from different streams


def test_restart_streams_prefix_stable():
    """Restart r draws the same with n_init=1 and n_init=4 (spawn keys)."""
    one = HartiganKMeans(8, init="random", n_init=1, random_state=2).fit(X)
    four = HartiganKMeans(8, init="random", n_init=4, random_state=2).fit(X)
    assert four.fit_info_["restarts"][0] == one.fit_info_["restarts"][0]
    assert four.inertia_ <= one.inertia_


def test_hogwild_batches_independent_of_order():
    """order only affects the polish phase: the hogwild passes are identical."""
    kw = dict(algorithm="hogwild", finish="polish", init="random_partition", random_state=4)
    a = HartiganKMeans(8, order="index", **kw).fit(X)
    b = HartiganKMeans(8, order="reshuffle", **kw).fit(X)
    pa = [
        m
        for m, ph in zip(a.fit_info_["history_moves"], a.fit_info_["history_phase"], strict=True)
        if ph == "hogwild"
    ]
    pb = [
        m
        for m, ph in zip(b.fit_info_["history_moves"], b.fit_info_["history_phase"], strict=True)
        if ph == "hogwild"
    ]
    assert pa == pb and len(pa) > 0


def test_order_stream_independent_of_init_method():
    """Pass p of the order stream depends only on (key, p)."""
    key = Streams(root_sequence(9), 0).key("order", 0)
    perms = core.rng_permutations(core.derive_seed(key, 2), 50, 1)[0]
    assert perms.tolist() == ref.permutation(key, 2, 50)


@pytest.mark.parametrize("algo", ALL_ALGOS)
@pytest.mark.parametrize("relocate", [False, True])
def test_thread_invariance(algo, relocate):
    if relocate and algo in ("smartigan",):
        pytest.skip("relocate is not available for plain smartigan")
    outs = [
        HartiganKMeans(
            8,
            algorithm=algo,
            relocate=relocate,
            init="random",
            n_init=2,
            random_state=1,
            n_threads=t,
        ).fit(X)
        for t in (1, 2, 4)
    ]
    for km in outs[1:]:
        np.testing.assert_array_equal(km.labels_, outs[0].labels_)
        np.testing.assert_array_equal(km.cluster_centers_, outs[0].cluster_centers_)
        assert km.n_iter_ == outs[0].n_iter_ and km.inertia_ == outs[0].inertia_


def test_kmeans_plusplus_uses_restart0_init_stream():
    a, ia = kmeans_plusplus(X, 5, random_state=3)
    b, ib = kmeans_plusplus(X, 5, random_state=np.random.RandomState(3))
    np.testing.assert_array_equal(ia, ib)
