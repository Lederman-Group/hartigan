# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Precision policy: float64 decisions and sums for every exact variant,
float32 input used as stored (no float64 copy), centres in the input dtype,
scale-aware tie tolerance."""

import tracemalloc
import warnings
from fractions import Fraction

import numpy as np
import pytest

from conftest import blobs
from hartigan import HartiganKMeans

ALGOS = [
    {"algorithm": "sequential"},
    {"algorithm": "sequential", "engine": "pointwise"},
    {"algorithm": "hartigan-wong"},
    {"algorithm": "hartigan-wong-r"},
    {"algorithm": "hogwild"},
    {"algorithm": "hogwild", "finish": "polish"},
    {"algorithm": "smartigan"},
    {"algorithm": "smartigan*"},
    {"algorithm": "sequential", "relocate": True},
]
IDS = [",".join(f"{k}={v}" for k, v in a.items()) for a in ALGOS]


@pytest.mark.parametrize("kw", ALGOS, ids=IDS)
@pytest.mark.parametrize("offset", [0.0, 1e4])
def test_float32_bit_identical_to_float64_of_same_values(kw, offset):
    X32 = (blobs(n=700, d=24, k=9, sep=0.7, seed=3) * 10 + offset).astype(np.float32)
    X64 = X32.astype(np.float64)
    a = HartiganKMeans(9, init="random", n_init=2, random_state=1, **kw).fit(X32)
    b = HartiganKMeans(9, init="random", n_init=2, random_state=1, **kw).fit(X64)
    np.testing.assert_array_equal(a.labels_, b.labels_)
    assert a.n_iter_ == b.n_iter_
    if a.fit_info_["n_relabelled"] == 0:
        assert a.inertia_ == b.inertia_  # float64 arithmetic in both cases
    else:  # final assignment step: distances to the centres in the input dtype
        assert a.inertia_ == pytest.approx(b.inertia_, rel=1e-6)
    assert a.cluster_centers_.dtype == np.float32 and b.cluster_centers_.dtype == np.float64
    np.testing.assert_array_equal(a.cluster_centers_, b.cluster_centers_.astype(np.float32))


def test_float32_not_copied_or_modified():
    X = blobs(n=20000, d=50, k=10, seed=2).astype(np.float32)
    X.setflags(write=False)
    before = X.copy()
    HartiganKMeans(10, n_init=1, random_state=0, n_threads=1).fit(X)  # warm-up
    tracemalloc.start()
    HartiganKMeans(10, n_init=1, random_state=0, n_threads=1).fit(X)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    np.testing.assert_array_equal(X, before)
    # a float64 copy would be 8 MB, a float32 copy 4 MB; allow small arrays only
    assert peak < X.nbytes / 2, peak


def test_float64_copy_x_false_restores():
    X = blobs(n=500, d=4, k=5, seed=1) + 1e3
    X0 = X.copy()
    with pytest.warns(UserWarning, match="copy_x=False: X is centred in place"):
        a = HartiganKMeans(5, random_state=0, copy_x=False).fit(X)
    np.testing.assert_allclose(X, X0, rtol=0, atol=1e-9)
    b = HartiganKMeans(5, random_state=0).fit(X0)
    np.testing.assert_array_equal(a.labels_, b.labels_)


def test_integer_input_gives_float64_centres():
    X = np.round(blobs(n=200, d=3, k=4, seed=0) * 10).astype(np.int64)
    km = HartiganKMeans(4, random_state=0).fit(X)
    assert km.cluster_centers_.dtype == np.float64


@pytest.mark.parametrize("kw", ALGOS[:6], ids=IDS[:6])
@pytest.mark.parametrize("scale", [2.0**-40, 2.0**40, 3.7e-9, 6.1e11])
def test_tie_tol_is_scale_aware(kw, scale):
    """The test threshold scales with the data: rescaling X gives the same
    partition (powers of two: exactly; other factors: on generic data)."""
    X = blobs(n=600, d=5, k=7, sep=0.8, seed=8)
    a = HartiganKMeans(7, init="random_partition", random_state=3, **kw).fit(X)
    b = HartiganKMeans(7, init="random_partition", random_state=3, **kw).fit(X * scale)
    np.testing.assert_array_equal(a.labels_, b.labels_)
    assert a.n_iter_ == b.n_iter_


def test_float32_identity_scope_with_zero_weights():
    """The partition of the positive-weight samples is
    bit-identical for float32 and float64 input; zero-weight samples (and
    final-assignment relabels) are labelled like predict(), against the
    returned centres -- which are float32 for float32 input -- so they may
    differ between the dtypes."""
    rng = np.random.default_rng(1804)
    X64 = rng.integers(0, 3, size=(700, 1)).astype(np.float64) + rng.normal(size=(700, 1)) * 0.3
    X32 = X64.astype(np.float32)
    X64 = X32.astype(np.float64)
    w = rng.uniform(0.1, 3, size=700)
    w[rng.random(700) < 0.3] = 0.0
    a = HartiganKMeans(20, random_state=0).fit(X32, sample_weight=w)
    b = HartiganKMeans(20, random_state=0).fit(X64, sample_weight=w)
    pos = w > 0
    assert a.hartigan_stable_ and b.hartigan_stable_
    np.testing.assert_array_equal(a.labels_[pos], b.labels_[pos])
    np.testing.assert_array_equal(a.labels_[~pos], a.predict(X32[~pos]))
    np.testing.assert_array_equal(b.labels_[~pos], b.predict(X64[~pos]))


# --- returned moments in the original coordinates ---------------------------
CENTRING_ALGOS = ["sequential", "hartigan-wong", "hogwild", "smartigan", "smartigan*"]


@pytest.mark.parametrize("algo", CENTRING_ALGOS)
@pytest.mark.parametrize(("dtype", "far"), [(np.float64, 1e20), (np.float32, 1e18)])
def test_moments_survive_centring_that_merges_values(algo, dtype, far):
    """0, 1, 2, 3 next to 1e20: centring maps the four small values to one
    double; the moments are computed from the original X all the same."""
    X = np.array([0.0, 1.0, 2.0, 3.0, far], dtype=dtype)[:, None]
    init = np.array([[0.0], [far]])
    with pytest.warns(UserWarning, match="centring merges distinct values"):
        km = HartiganKMeans(2, init=init, algorithm=algo, n_threads=1).fit(X)
    np.testing.assert_array_equal(km.labels_, [0, 0, 0, 0, 1])
    assert km.cluster_centers_[0, 0] == 1.5 and km.cluster_centers_[1, 0] == dtype(far)
    assert km.inertia_ == 5.0
    assert km.score(X) == -5.0
    assert km.hartigan_stable_


def test_two_close_values_far_from_zero():
    """1e20 and 1e20 + 2**20 next to -1e35: the centring offset (-2.5e34)
    rounds both to the same double; their cluster's moments stay exact."""
    a, b = 1e20, 1e20 + 2.0**20
    X = np.array([a, b, -1e35, -1e35 + 2.0**70])[:, None]
    with pytest.warns(UserWarning, match="centring merges"):
        km = HartiganKMeans(2, init=X[[0, 2]], n_threads=1).fit(X)
    np.testing.assert_array_equal(km.labels_, [0, 0, 1, 1])
    assert km.cluster_centers_[0, 0] == (a + b) / 2
    assert km.inertia_ == 2 * 2.0**38 + 2 * 2.0**138


def test_no_merge_warning_for_ordinary_offsets():
    X = blobs(n=300, d=3, k=4, seed=2) + 1e6
    X[:5] = 0.0  # zeros are exact after centring
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        HartiganKMeans(4, random_state=0).fit(X)


@pytest.mark.parametrize("algo", ["hartigan-wong-r", "hartigan-wong-1979"])
def test_reference_presets_reject_center_true(algo):
    X = blobs(n=60, d=2, k=3, seed=0)
    with pytest.raises(ValueError, match="algorithm='hartigan-wong'"):
        HartiganKMeans(3, algorithm=algo, center=True, init=X[:3]).fit(X)
    for center in ("auto", False):  # raw coordinates
        km = HartiganKMeans(3, algorithm=algo, center=center, init=X[:3]).fit(X)
        assert km.fit_info_["hartigan_wong"]["center"] is False


def test_robust_hartigan_wong_withinss_in_original_coordinates():
    X = blobs(n=200, d=2, k=3, seed=4) + 1e8
    km = HartiganKMeans(3, algorithm="hartigan-wong", init=X[:3]).fit(X)
    w = [((X[km.labels_ == j] - km.cluster_centers_[j]) ** 2).sum() for j in range(3)]
    np.testing.assert_allclose(km.fit_info_["withinss"], w, rtol=1e-12)
    assert km.fit_info_["tot_withinss"] == pytest.approx(km.inertia_, rel=1e-15)


def _exact_means(X, labels, k):
    rows = [[Fraction(float(v)) for v in x] for x in X]
    means = []
    for j in range(k):
        m = [r for r, lab in zip(rows, labels, strict=True) if lab == j]
        means.append([sum(col) / len(m) for col in zip(*m, strict=True)])
    return rows, means


def _d2(a, b):
    return sum((u - v) ** 2 for u, v in zip(a, b, strict=True))


def test_float32_values_of_each_attribute():
    """For float32 data the partition and inertia_ use the exact / float64
    means, cluster_centers_ holds them rounded to float32, and predict /
    score use the rounded centres; float64 input of the same values gives
    one set of centres."""
    # one cluster: mean 2**24 + 1, rounded to 2**24 in float32
    X = np.array([[2.0**24], [2.0**24 + 2]], dtype=np.float32)
    a = HartiganKMeans(1, n_init=1, random_state=0).fit(X)
    assert a.cluster_centers_.dtype == np.float32
    assert a.cluster_centers_[0, 0] == 2.0**24
    assert a.inertia_ == 2.0 and -a.score(X) == 4.0
    b = HartiganKMeans(1, n_init=1, random_state=0).fit(X.astype(np.float64))
    assert b.cluster_centers_[0, 0] == 2.0**24 + 1
    assert b.inertia_ == -b.score(X.astype(np.float64)) == 2.0

    # a verified fixed point whose rounded centres move sample 2 to cluster 0
    X = (np.float32(2.0**24) + np.array([[6, 4], [4, 8], [2, 6], [0, 4]])).astype(np.float32)
    k = 2
    a = HartiganKMeans(k, init=X[:2], n_init=1).fit(X)
    rows, means = _exact_means(X, a.labels_, k)
    sizes = np.bincount(a.labels_, minlength=k)
    for x, lab in zip(rows, a.labels_, strict=True):  # Hartigan stable, exactly
        own = Fraction(int(sizes[lab]), int(sizes[lab]) - 1) * _d2(x, means[lab])
        for j in range(k):
            if j != lab:
                assert own <= Fraction(int(sizes[j]), int(sizes[j]) + 1) * _d2(x, means[j])
    assert a.hartigan_stable_
    assert a.inertia_ == sum(_d2(x, means[lab]) for x, lab in zip(rows, a.labels_, strict=True))
    want = np.array([[np.float32(float(v)) for v in m] for m in means], dtype=np.float32)
    np.testing.assert_array_equal(a.cluster_centers_, want)
    C = [[Fraction(float(v)) for v in c] for c in a.cluster_centers_]
    nearest = [min(range(k), key=lambda j, x=x: (_d2(x, C[j]), j)) for x in rows]
    np.testing.assert_array_equal(a.predict(X), nearest)
    assert -a.score(X) == sum(_d2(x, C[j]) for x, j in zip(rows, nearest, strict=True))
    assert list(a.predict(X)) != list(a.labels_)  # the documented discrepancy
    assert -a.score(X) > a.inertia_

    b = HartiganKMeans(k, init=X[:2].astype(np.float64), n_init=1).fit(X.astype(np.float64))
    np.testing.assert_array_equal(b.labels_, a.labels_)
    np.testing.assert_array_equal(b.predict(X.astype(np.float64)), b.labels_)
    assert b.inertia_ == -b.score(X.astype(np.float64)) == a.inertia_
