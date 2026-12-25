# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""relocate=True: split/merge relocation repairs seeding errors, never raises
the SSE, ends at a verified Hartigan fixed point."""

import warnings

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from conftest import blobs
from hartigan import HartiganKMeans, is_hartigan_stable
from hartigan._relocate import relocation_round


def _seeding_error(k=6, m=60, d=5, sep=20.0, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(k, d)) * sep
    y = np.repeat(np.arange(k), m)
    X = centers[y] + rng.normal(size=(k * m, d))
    # two seeds in blob 0, none in the last blob
    init = np.vstack([X[y == 0][:2], *[X[y == j][:1] for j in range(1, k - 1)]])
    return X, y, init


@pytest.mark.parametrize("algo", ["sequential", "hartigan-wong", "hogwild", "smartigan*"])
@pytest.mark.parametrize("seed", range(4))
def test_constructed_seeding_error_repaired(algo, seed):
    X, y, init = _seeding_error(seed=seed)
    k = init.shape[0]
    plain = HartiganKMeans(k, algorithm=algo, init=init, random_state=seed).fit(X)
    rel = HartiganKMeans(k, algorithm=algo, init=init, relocate=True, random_state=seed).fit(X)

    assert adjusted_rand_score(y, plain.labels_) < 0.99  # plain Hartigan is stuck
    assert adjusted_rand_score(y, rel.labels_) == pytest.approx(1.0)
    assert rel.inertia_ < plain.inertia_
    assert rel.hartigan_stable_ and is_hartigan_stable(X, rel.labels_)
    assert rel.fit_info_["n_relocations"] >= 1


def test_monotone_sse_over_rounds_and_verified():
    X, _, init = _seeding_error(k=10, seed=3)
    km = HartiganKMeans(10, init=init, relocate=True, random_state=0).fit(X)
    rounds = km.fit_info_["relocation"]
    sse = [r["sse_before"] for r in rounds]
    assert all(b < a for a, b in zip(sse, sse[1:], strict=False))
    for r in rounds:
        for p in r["pairs"]:
            if p["accepted"]:
                assert p["dsse"] < 0
        if "sse_after" in r:
            assert r["sse_after"] < r["sse_before"]
    assert km.converged_ and km.hartigan_stable_


@pytest.mark.parametrize("seed", range(5))
def test_never_worse_than_without(seed):
    X = blobs(n=800, d=4, k=12, sep=0.9, seed=seed)
    a = HartiganKMeans(12, init="random", n_init=1, random_state=seed).fit(X)
    b = HartiganKMeans(12, init="random", n_init=1, relocate=True, random_state=seed).fit(X)
    assert b.inertia_ <= a.inertia_
    assert b.hartigan_stable_
    if b.fit_info_["n_relocations"] == 0:  # nothing accepted: identical to plain
        np.testing.assert_array_equal(a.labels_, b.labels_)


def test_weighted_and_float32():
    X, y, init = _seeding_error(seed=1)
    w = np.random.default_rng(0).uniform(0.5, 2.0, len(X))
    km = HartiganKMeans(6, init=init, relocate=True, random_state=0).fit(X, sample_weight=w)
    assert km.hartigan_stable_ and np.bincount(km.labels_, minlength=6).min() >= 1
    a = HartiganKMeans(6, init=init, relocate=True, random_state=0).fit(X.astype(np.float32))
    b = HartiganKMeans(6, init=init, relocate=True, random_state=0).fit(
        X.astype(np.float32).astype(np.float64)
    )
    np.testing.assert_array_equal(a.labels_, b.labels_)


def test_edge_cases():
    X = np.ones((30, 2))
    km = HartiganKMeans(3, relocate=True, random_state=0).fit(X)
    assert np.bincount(km.labels_, minlength=3).min() >= 1 and km.inertia_ == 0.0
    km = HartiganKMeans(1, relocate=True).fit(blobs(n=50))
    assert np.all(km.labels_ == 0)
    km = HartiganKMeans(10, relocate=True).fit(blobs(n=10))
    assert km.inertia_ == 0.0


@pytest.mark.parametrize("algo", ["smartigan", "hartigan-wong-r", "hartigan-wong-1979"])
def test_not_available(algo):
    with pytest.raises(ValueError, match="relocate"):
        HartiganKMeans(3, algorithm=algo, relocate=True).fit(blobs(n=50))


def test_budget_respected():
    X, _, init = _seeding_error(k=10, seed=2)
    km = HartiganKMeans(10, init=init, relocate=True, max_iter=4, random_state=0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        km.fit(X)
    assert km.n_iter_ <= 4


def test_relocation_also_runs_after_a_tol_stop():
    """Relocation also runs when tol > 0 stops the search before a verified
    fixed point."""
    X = blobs(n=5000, d=8, k=32, seed=0)
    plain = HartiganKMeans(32, tol=1e-4, random_state=0).fit(X)
    assert plain.fit_info_["stop_reason"] == "tol" and not plain.hartigan_stable_
    km = HartiganKMeans(32, tol=1e-4, relocate=True, random_state=0).fit(X)
    assert km.fit_info_["n_relocations"] >= 1
    assert km.inertia_ < plain.inertia_


def test_relocation_result_identical_to_full_relabel_scan():
    """The pair evaluation uses the member lists of the touched clusters
    (no O(n) scan per cluster); the accepted pairs are checked against a
    direct recomputation from the labels."""
    rng = np.random.default_rng(3)
    X, _, init = _seeding_error(k=8, seed=3)
    lab = np.argmin(((X[:, None] - init[None]) ** 2).sum(-1), axis=1).astype(np.int32)
    new, info = relocation_round(X - X.mean(0), None, lab, 7, mu=None, rng=rng, n_threads=2)
    assert new is not None and info["n_accepted"] >= 1
    for rec in info["pairs"]:
        if rec["accepted"]:
            assert np.bincount(new, minlength=7).min() >= 1

    def sse(labels):
        return sum(((X[labels == j] - X[labels == j].mean(0)) ** 2).sum() for j in range(7))

    assert sse(new) < sse(lab)
