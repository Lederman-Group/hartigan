# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""n_iter_ <= max_iter for every algorithm and phase; labels_ == predict(X)
after a max_iter stop (scikit-learn's final assignment step)."""

import warnings

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from conftest import ALL_ALGOS, blobs
from hartigan import HartiganKMeans, is_hartigan_stable

X = blobs(n=1500, d=3, k=20, sep=0.8, seed=13)
VARIANTS = [
    *[{"algorithm": a} for a in ALL_ALGOS],
    {"algorithm": "hartigan-wong-r"},
    {"algorithm": "hartigan-wong-1979"},
    {"algorithm": "hogwild", "finish": "polish"},
    {"algorithm": "sequential", "engine": "pointwise"},
    {"algorithm": "sequential", "relocate": True},
    {"algorithm": "hogwild", "relocate": True},
    {"algorithm": "smartigan*", "smartigan_sweeps": 3},
    {"algorithm": "sequential", "tol": 1e-3},
    {"algorithm": "hogwild", "tol": 1e-3},
    {"algorithm": "hogwild", "stall_fraction": 0.01},
    {"algorithm": "hogwild", "finish": "polish", "stall_fraction": 0.01, "relocate": True},
    {"algorithm": "hartigan-wong", "relocate": True},
]
IDS = [",".join(f"{k}={v}" for k, v in v.items()) for v in VARIANTS]


@pytest.mark.parametrize("kw", VARIANTS, ids=IDS)
@pytest.mark.parametrize("max_iter", [1, 2, 3, 5, 300])
def test_n_iter_within_budget(kw, max_iter):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", (ConvergenceWarning, UserWarning))
        km = HartiganKMeans(
            20, init="random_partition", n_init=1, max_iter=max_iter, random_state=0, **kw
        ).fit(X)
    assert 1 <= km.n_iter_ <= max_iter
    if km.algorithm_ not in ("hartigan-wong-r", "hartigan-wong-1979"):
        np.testing.assert_array_equal(km.predict(X), km.labels_)
        resid = X - km.cluster_centers_[km.labels_]
        assert km.inertia_ == pytest.approx(float((resid**2).sum()), rel=1e-10)
    if not km.hartigan_stable_ and km.algorithm_ not in ("hartigan-wong-r", "hartigan-wong-1979"):
        assert "n_relabelled" in km.fit_info_


def test_max_iter_stop_relabels_like_sklearn():
    with pytest.warns(ConvergenceWarning):
        km = HartiganKMeans(20, init="random_partition", n_init=1, max_iter=1, random_state=0).fit(
            X
        )
    assert not km.hartigan_stable_
    assert km.fit_info_["n_relabelled"] > 0
    np.testing.assert_array_equal(km.predict(X), km.labels_)


def test_r_preset_keeps_r_partition_after_max_iter():
    """hartigan-wong-r returns R's `cluster` (documented exception)."""
    C = X[:20]
    with pytest.warns(ConvergenceWarning):
        km = HartiganKMeans(
            20, algorithm="hartigan-wong-r", init=C, max_iter=1, random_state=0
        ).fit(X)
    assert km.fit_info_["ifault"] == 2 and km.fit_info_["iter"] == 2 and km.n_iter_ == 1
    assert km.fit_info_["n_relabelled"] == 0
    # labels_ are the partition whose means are cluster_centers_
    for j in range(20):
        np.testing.assert_allclose(km.cluster_centers_[j], X[km.labels_ == j].mean(0))


def test_hogwild_certificates_not_counted():
    km = HartiganKMeans(20, algorithm="hogwild", random_state=0).fit(X)
    info = km.fit_info_
    assert km.converged_ and info["stop_reason"] == "certified"
    assert km.n_iter_ == info["n_passes"] and info["n_certificates"] >= 1


def test_polish_uses_remaining_budget():
    km = HartiganKMeans(
        20, algorithm="hogwild", finish="polish", init="random_partition", random_state=0
    ).fit(X)
    info = km.fit_info_
    assert km.n_iter_ == info["n_passes"] + info["n_polish"] <= 300


def test_hogwild_stagnation_exit_converges_at_large_n():
    """At large n the tail moves a handful of points per pass and
    the paper's zero-move patience rule is rarely met; the opt-in stagnation
    exit ends the passes and exact epochs finish within the budget (both
    finishes)."""

    rng = np.random.default_rng(0)
    C = rng.normal(scale=4, size=(64, 8))
    X = (C[rng.integers(0, 64, 200_000)] + rng.normal(size=(200_000, 8))).astype(np.float32)
    for finish in ("certify", "polish"):
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # no ConvergenceWarning
            km = HartiganKMeans(
                64, algorithm="hogwild", finish=finish, random_state=0, max_iter=300,
                stall_fraction=1e-5,
            ).fit(X)  # fmt: skip
        assert km.converged_ and km.hartigan_stable_ and km.n_iter_ < 300
        assert km.fit_info_["hogwild_stalled"]


def test_stability_describes_the_returned_labels():
    """A max_iter stop whose final assignment step relabels points: the
    search's partition is not a fixed point (``search_stable``), the
    returned labels are (``hartigan_stable_``, checked exactly) -- the
    seed-6 example below; and over many seeds the two always mean what
    they say."""
    seen = False
    for seed in range(150):
        x = np.random.default_rng(seed).integers(-10, 11, (10, 2)).astype(float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            km = HartiganKMeans(3, random_state=seed, max_iter=1, n_threads=1).fit(x)
        info = km.fit_info_
        assert km.hartigan_stable_ == is_hartigan_stable(x, km.labels_, exact=True), seed
        if not info["n_relabelled"]:
            assert km.hartigan_stable_ == info["search_stable"], seed
        elif km.hartigan_stable_ and not info["search_stable"]:
            seen = True
            assert not km.converged_
    assert seen


def test_hogwild_tol_rule():
    """tol stops hogwild's passes when the transfers of the last
    ``patience`` passes lowered the SSE (as predicted against each pass-start
    state) by at most tol * SSE; tol=0 is the paper's loop, and the default
    never stalls."""
    kw = dict(algorithm="hogwild", init="random_partition", n_init=1, random_state=0)
    exact = HartiganKMeans(20, **kw).fit(X)
    assert exact.fit_info_["stop_reason"] == "certified"
    assert not exact.fit_info_["hogwild_stalled"]
    iters = []
    for tol in (1e-2, 1e-3, 1e-4):
        km = HartiganKMeans(20, tol=tol, **kw).fit(X)
        assert km.fit_info_["stop_reason"] == "tol" and km.converged_, tol
        assert km.n_iter_ == km.fit_info_["n_passes"] < exact.n_iter_
        iters.append(km.n_iter_)
    assert iters == sorted(iters)  # a smaller tol never stops earlier


@pytest.mark.parametrize("algo", [*ALL_ALGOS, "hartigan-wong-r", "hartigan-wong-1979"])
def test_max_iter_auto(algo):
    """max_iter="auto": 10 for "hartigan-wong-r" (R's default iter.max), 300
    otherwise; fit_info_["max_iter"] records the value used."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", (ConvergenceWarning, UserWarning))
        km = HartiganKMeans(20, algorithm=algo, n_init=1, random_state=0).fit(X)
        assert km.fit_info_["max_iter"] == (10 if algo == "hartigan-wong-r" else 300)
        assert km.n_iter_ <= km.fit_info_["max_iter"]
        km = HartiganKMeans(20, algorithm=algo, n_init=1, random_state=0, max_iter=7).fit(X)
        assert km.fit_info_["max_iter"] == 7 and km.n_iter_ <= 7


@pytest.mark.parametrize("bad", [0, "10", None, 2.5, True])
def test_max_iter_validation(bad):
    with pytest.raises(ValueError, match="max_iter"):
        HartiganKMeans(3, max_iter=bad).fit(X)
