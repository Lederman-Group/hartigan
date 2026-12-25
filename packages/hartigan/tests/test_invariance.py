# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Determinism guarantees: results are bit-identical for any thread count,
for both sequential engines and for every compiled ISA variant (the one home
of the thread-count invariance tests; the shared testkit adds a property test
per adapter)."""

import numpy as np
import pytest

from conftest import ALL_ALGOS, blobs
from hartigan import HartiganKMeans, kmeans_plusplus
from hartigan._dispatch import available_variants, get_variant

X_BIG = blobs(n=6000, d=40, k=12, sep=1.2, seed=11)


@pytest.mark.parametrize("algo", ALL_ALGOS)
@pytest.mark.parametrize("init", ["k-means++", "random_partition"])
def test_thread_count_invariance(algo, init):
    ref = None
    for t in [1, 2, 3, 4, 7]:
        km = HartiganKMeans(
            12, algorithm=algo, init=init, n_init=1, n_threads=t, random_state=3
        ).fit(X_BIG)
        out = (km.labels_.copy(), km.cluster_centers_.copy(), km.inertia_, km.n_iter_)
        if ref is None:
            ref = out
        else:
            np.testing.assert_array_equal(out[0], ref[0])
            np.testing.assert_array_equal(out[1], ref[1])  # bitwise
            assert out[2] == ref[2] and out[3] == ref[3]


def test_kmeanspp_thread_invariance():
    a = kmeans_plusplus(X_BIG, 20, random_state=1, n_threads=1)
    for t in [2, 5]:
        b = kmeans_plusplus(X_BIG, 20, random_state=1, n_threads=t)
        np.testing.assert_array_equal(a[1], b[1])
        np.testing.assert_array_equal(a[0], b[0])


@pytest.mark.skipif(len(available_variants()) < 2, reason="single ISA variant on this machine")
@pytest.mark.parametrize("algo", ALL_ALGOS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_isa_variant_invariance(algo, dtype):
    X = np.ascontiguousarray(X_BIG[:3000].astype(dtype))
    lab0 = (np.random.default_rng(0).permutation(3000) % 9).astype(np.int32)
    order = "reshuffle"
    results = []
    for v in available_variants():
        core = get_variant(v)
        lab = lab0.copy()
        mu = np.asarray(core.column_mean(X, 2)) if dtype == np.float32 else None
        prm = dict(
            algorithm=algo, order=order, order_key=5, hogwild_key=6, smartigan_key=7, n_threads=2
        )
        C, info = core.run(X, None, lab, 9, None, prm, None, mu)
        centers, idx = core.kmeans_plusplus(X, None, 9, 7, 4, 2, mu)
        D = core.pairwise_sqdist(X, np.asarray(C), 2)
        results.append((v, lab, np.asarray(C), info["inertia"], idx, np.asarray(D)))
    for v, lab, C, inertia, idx, D in results[1:]:
        np.testing.assert_array_equal(lab, results[0][1], err_msg=v)
        np.testing.assert_array_equal(C, results[0][2], err_msg=v)
        assert inertia == results[0][3]
        np.testing.assert_array_equal(idx, results[0][4])
        np.testing.assert_array_equal(D, results[0][5])


def test_env_override_of_variant(monkeypatch):
    import importlib
    import subprocess
    import sys

    code = "import hartigan._dispatch as d; print(d.core.variant)"
    env = dict(**__import__("os").environ, HARTIGAN_ARCH="baseline")
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "_core_baseline"
    importlib.import_module("hartigan")


@pytest.mark.slow
def test_thread_counts_identical_with_parallel_phases():
    """Problems large enough for the team phases (block evaluation, hogwild
    rounds, kmeans++ trials) to run in parallel."""
    rng = np.random.default_rng(5)
    X = np.concatenate([rng.normal(size=(60_000, 5)), rng.normal(size=(60_000, 5)) * 3 + 2])
    for algo in ("sequential", "hogwild", "smartigan*"):
        ref = HartiganKMeans(24, algorithm=algo, n_init=1, random_state=2, n_threads=1).fit(X)
        for nt in (2, 4, 7):
            km = HartiganKMeans(24, algorithm=algo, n_init=1, random_state=2, n_threads=nt).fit(X)
            np.testing.assert_array_equal(km.labels_, ref.labels_)
            np.testing.assert_array_equal(km.cluster_centers_, ref.cluster_centers_)
            assert km.n_iter_ == ref.n_iter_ and km.inertia_ == ref.inertia_


def test_bound_skips_are_active_and_exact():
    """The Hamerly-type bounds skip most visits of a converging run, and the
    result equals the pointwise run without any acceleration-dependent
    difference (same labels with 1 and 4 threads, batched and pointwise)."""
    # unstructured data: ~130 epochs (well-separated clusters converge in one
    # epoch, before any bound exists)
    X = np.ascontiguousarray(np.random.default_rng(0).normal(size=(20000, 8)))
    runs = [
        HartiganKMeans(12, engine=e, n_threads=t, random_state=0, n_init=1).fit(X)
        for e, t in (("pointwise", 1), ("batched", 1), ("batched", 4))
    ]
    info = runs[0].fit_info_
    visits = 20000 * runs[0].n_iter_
    assert runs[0].n_iter_ > 20
    assert info["n_skip_bound"] > visits // 2
    assert info["n_full"] < visits // 2
    for km in runs[1:]:
        assert km.n_iter_ == runs[0].n_iter_
        assert km.fit_info_["n_skip_bound"] > visits // 2
        np.testing.assert_array_equal(km.labels_, runs[0].labels_)
        np.testing.assert_array_equal(km.cluster_centers_, runs[0].cluster_centers_)
