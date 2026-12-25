# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Empty clusters never persist: deterministic, seeded refill for every
algorithm (duplicate seeds from k-means++/random rows, duplicate explicit
centres)."""

import numpy as np
import pytest

from conftest import ALL_ALGOS
from hartigan import HartiganKMeans
from hartigan._dispatch import core

ALGOS = [*ALL_ALGOS, "hartigan-wong"]


def _dup_data(seed=0, n_distinct=6, copies=30, d=3):
    rng = np.random.default_rng(seed)
    P = rng.normal(size=(n_distinct, d)) * 5
    return np.repeat(P, copies, axis=0) + 0.0


@pytest.mark.parametrize("algo", ALL_ALGOS)
@pytest.mark.parametrize("init", ["k-means++", "random"])
def test_duplicate_rows_as_seeds(algo, init):
    """k > number of distinct rows: seeding must pick duplicates; every
    cluster is non-empty afterwards and the fit is exact (inertia 0)."""
    X = _dup_data()
    for seed in range(5):
        km = HartiganKMeans(9, algorithm=algo, init=init, n_init=1, random_state=seed).fit(X)
        assert np.bincount(km.labels_, minlength=9).min() >= 1
        if algo != "smartigan" and init == "k-means++":
            # k-means++ covers every distinct row before duplicating one
            assert km.inertia_ == pytest.approx(0.0, abs=1e-9)
        if algo != "smartigan" and init == "random":
            # random rows can leave two distinct rows in one cluster (a seeding
            # error, a Hartigan fixed point); relocation repairs it
            kr = HartiganKMeans(
                9, algorithm=algo, init=init, n_init=1, random_state=seed, relocate=True
            ).fit(X)
            assert kr.inertia_ == pytest.approx(0.0, abs=1e-9)
            assert np.bincount(kr.labels_, minlength=9).min() >= 1


@pytest.mark.parametrize("algo", ALGOS)
def test_explicit_duplicate_centres(algo):
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(size=(50, 2)) + c for c in ([0, 0], [8, 0], [0, 8])])
    C = np.array([[0.0, 0.0], [0.0, 0.0], [8.0, 0.0], [8.0, 0.0]])  # 2 duplicated centres
    km = HartiganKMeans(4, algorithm=algo, init=C, random_state=0).fit(X)
    assert np.bincount(km.labels_, minlength=4).min() >= 1
    if algo != "smartigan":
        assert km.hartigan_stable_


def test_r_presets_keep_r_errors():
    X = np.random.default_rng(0).normal(size=(40, 2))
    C = np.vstack([X[:2], X[:1]])
    with pytest.raises(ValueError, match="distinct"):
        HartiganKMeans(3, algorithm="hartigan-wong-r", init=C).fit(X)


def test_refill_rule_and_seeded_ties():
    # cluster 0 holds everything; the largest-SSE cluster gives its farthest point
    X = np.array([[0.0], [1.0], [2.0], [9.0]])
    lab = np.zeros(4, dtype=np.int32)
    assert core.refill_empty(X, None, lab, 2, 1, 0) == 1
    assert lab.tolist() == [0, 0, 0, 1]
    # all points identical: ties broken by the seeded stream, deterministically
    Y = np.ones((20, 2))
    outs = set()
    for key in range(6):
        lab = np.zeros(20, dtype=np.int32)
        core.refill_empty(Y, None, lab, 3, 1, key)
        lab2 = np.zeros(20, dtype=np.int32)
        core.refill_empty(Y, None, lab2, 3, 1, key)
        assert lab.tolist() == lab2.tolist()
        assert np.bincount(lab, minlength=3).min() == 1
        outs.add(tuple(lab))
    assert len(outs) > 1  # the key matters for exact ties


def test_refill_weighted_prefers_heavy_cost():
    # sklearn's test_kmeans_empty_cluster_relocated situation
    X = np.array([[-1.0], [1.0]])
    km = HartiganKMeans(2, init=np.array([[-1.0], [10.0]]), n_init=1).fit(
        X, sample_weight=[1.9, 0.1]
    )
    np.testing.assert_allclose(sorted(km.cluster_centers_.ravel()), [-1.0, 1.0])
    assert km.fit_info_["n_refilled"] == 1
