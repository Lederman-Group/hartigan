# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Exact fixed-point guarantees.

* The exact checker (:mod:`hartigan._exact`) agrees with a brute-force
  :class:`fractions.Fraction` implementation.
* Far-apart groups (centred) and large offsets with ``center=False``, where
  a tie tolerance scaled by ``||x||^2`` would stop early at a non-fixed point
  while reporting ``hartigan_stable_=True``: every exact algorithm ends at an
  exactly verified fixed point, and ``hartigan_stable_`` agrees with the exact
  check for every algorithm (including ``"hartigan-wong-r"``).
* Rounding-level improvements are applied in exact arithmetic (resumption).
"""

import warnings
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from conftest import EXACT_ALGOS
from hartigan import HartiganKMeans, hartigan_violations, is_hartigan_stable
from hartigan._exact import exact_violations


def brute_violations(X, lab, k, w=None):
    """Textbook definition in rational arithmetic (slow; tiny problems)."""
    n, d = X.shape
    w = np.ones(n) if w is None else w
    wf = [Fraction(float(v)) for v in w]
    W = [sum((wf[i] for i in range(n) if lab[i] == j and w[i] > 0), Fraction(0)) for j in range(k)]
    S = [
        [
            sum(
                (wf[i] * Fraction(float(X[i, q])) for i in range(n) if lab[i] == j and w[i] > 0),
                Fraction(0),
            )
            for q in range(d)
        ]
        for j in range(k)
    ]
    out = np.zeros(n, dtype=bool)
    for i in range(n):
        a = lab[i]
        if wf[i] == 0 or W[a] - wf[i] <= 0:
            continue

        def dist(j, i=i):
            return sum(
                ((Fraction(float(X[i, q])) - S[j][q] / W[j]) ** 2 for q in range(d)), Fraction(0)
            )

        stay = wf[i] * W[a] / (W[a] - wf[i]) * dist(a)
        for j in range(k):
            if j != a:
                cost = Fraction(0) if W[j] == 0 else wf[i] * W[j] / (W[j] + wf[i]) * dist(j)
                if cost < stay:
                    out[i] = True
                    break
    return out


@pytest.mark.parametrize("seed", range(60))
def test_exact_checker_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    n, d = int(rng.integers(3, 18)), int(rng.integers(1, 4))
    k = int(rng.integers(2, min(n, 5) + 1))
    kind = seed % 5
    if kind == 0:
        X = rng.normal(size=(n, d))
    elif kind == 1:
        X = rng.integers(0, 3, size=(n, d)).astype(float)  # exact ties, duplicates
    elif kind == 2:
        X = rng.normal(size=(n, d)) + 1e8
    elif kind == 3:
        X = rng.normal(size=(n, d)) * 10.0 ** int(rng.integers(-300, 300))
    else:
        X = np.repeat(rng.normal(size=(n, d)), 2, axis=0)[:n]
    lab = rng.integers(0, k, n)
    w = None if seed % 3 else rng.choice([0.0, 0.5, 1.0, 3.0, 1e-9], size=n)
    np.testing.assert_array_equal(exact_violations(X, lab, k, w), brute_violations(X, lab, k, w))


def groups(sep, seed=0, n=400, d=5):
    """Two groups of N(0, I) points at +-sep along every axis."""
    rng = np.random.default_rng(seed)
    return np.vstack([rng.normal(size=(n, d)) + sep, rng.normal(size=(n, d)) - sep])


def _fit(X, k, algo, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return HartiganKMeans(k, algorithm=algo, random_state=0, n_threads=1, **kw).fit(X)


@pytest.mark.parametrize("algo", EXACT_ALGOS)
@pytest.mark.parametrize("sep", [1e3, 1e5, 1e6, 1e7])
def test_far_apart_groups_reach_exact_fixed_points(algo, sep):
    """A tie tolerance scaled by ||x||^2 would stop these runs after one
    iteration, far from a fixed point."""
    X = groups(sep)
    km = _fit(X, 8, algo)
    assert km.converged_ and km.hartigan_stable_
    assert not exact_violations(X, km.labels_).any()
    ref = _fit(groups(1e3), 8, algo)
    assert km.inertia_ <= ref.inertia_ * 1.02  # no early stop at a poor point
    if algo in ("sequential", "hartigan-wong"):
        assert km.n_iter_ > 2


@pytest.mark.parametrize("algo", [*EXACT_ALGOS, "hartigan-wong-r", "hartigan-wong-1979"])
@pytest.mark.parametrize("offset", [1e4, 1e6, 1e8])
def test_offsets_without_centring(algo, offset):
    """Large offsets with center=False (the default of the R presets)."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(500, 5)) + offset
    kw = {} if algo.startswith("hartigan-wong-") else {"center": False}
    km = _fit(X, 8, algo, **kw)
    viol = exact_violations(X, km.labels_)
    assert km.hartigan_stable_ == (not viol.any())
    if algo in EXACT_ALGOS:
        assert km.converged_ and km.hartigan_stable_
        assert km.inertia_ < 1300


@pytest.mark.parametrize("algo", EXACT_ALGOS)
@pytest.mark.parametrize("offset", [0.0, 1e3, 1e6])
def test_translation_does_not_change_the_partition(algo, offset):
    """Metamorphic: with centring, a large common offset changes only rounding."""
    X = groups(3.0, seed=4, n=150, d=3)
    a = _fit(X, 6, algo)
    b = _fit(X + offset, 6, algo)
    np.testing.assert_array_equal(a.labels_, b.labels_)
    assert b.hartigan_stable_ and not exact_violations(X + offset, b.labels_).any()


@pytest.mark.parametrize(
    ("seed", "n", "d", "k", "dtype"), [(1190, 20, 7, 5, "int"), (6384, 60, 2, 5, "float64")]
)
def test_hartigan_wong_r_stability_flag_is_exact(seed, n, d, k, dtype):
    """hartigan-wong-r, max_iter=1, offset data (small integer and float
    problems): hartigan_stable_ must agree with the exact check."""
    rng = np.random.default_rng(seed + 10**6)
    X = rng.normal(size=(n, d)) + 1e8
    if dtype == "int":
        X = np.clip(np.round(X), -1e9, 1e9).astype(np.int64)
    km = _fit(X, k, "hartigan-wong-r", init="random_partition", order="reshuffle", max_iter=1)
    viol = exact_violations(np.asarray(X, dtype=np.float64), km.labels_)
    assert km.hartigan_stable_ == (not viol.any())


def test_rounding_level_improvement_is_applied_exactly():
    """Raw coordinates near 2^45 (center=False): some improving transfers have
    gains far below the rounding error of the computed costs.  The engine
    leaves them undecided; the exact check finds them, applies them in rational
    arithmetic and resumes, ending at an exactly verified fixed point."""
    rng = np.random.default_rng(5)
    n, d, k = int(rng.integers(6, 30)), int(rng.integers(1, 3)), int(rng.integers(2, 4))
    assert (n, d, k) == (22, 2, 2)
    X = rng.integers(0, 40, size=(n, d)).astype(float) * 0.25 + 2.0**45
    km = _fit(X, 2, "sequential", init="random_partition", center=False)
    km_seed = HartiganKMeans(
        2, init="random_partition", random_state=5, center=False, n_threads=1
    ).fit(X)
    for m in (km, km_seed):
        assert m.converged_ and m.hartigan_stable_
        assert not exact_violations(X, m.labels_).any()
    assert km_seed.fit_info_["n_exact_moves"] >= 1


#: a, a+h, a+2h and a far point (one decimal): with {a}, {a+h, a+2h}, {far}
#: moving a+h to {a} ties exactly in real arithmetic; the values that
#: copy_x=False restores ((x - m) + m) can break the tie either way
RESTORED_TIES = [
    [-1.2, -1.1, -1.0, 3.4],
    [-1.0, -0.8, -0.6, 2.8],
    [-1.0, -0.9, -0.8, 3.6],
    [-0.9, -0.6, -0.3, 2.1],
    [-0.6, -0.4, -0.2, 2.4],
    [-2.0, -1.8, -1.6, 1.6],
    [-1.6, -1.3, -1.0, 2.6],
    [-1.1, -0.9, -0.7, 2.9],
]


@pytest.mark.parametrize("algo", [*EXACT_ALGOS, "smartigan"])
@pytest.mark.parametrize("values", RESTORED_TIES)
def test_copy_x_false_certifies_the_restored_X(algo, values):
    """X centred in place and restored: hartigan_stable_ is decided for the
    restored X (rational arithmetic here), and the algorithms that promise a
    fixed point end at one of the restored X."""
    X = np.array(values)[:, None]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # copy_x=False: centred in place
        km = HartiganKMeans(
            3, algorithm=algo, init=X[[0, 1, 3]].copy(), n_init=1, random_state=0,
            n_threads=1, copy_x=False,
        ).fit(X)  # fmt: skip
    assert np.bincount(km.labels_, minlength=3).min() > 0
    assert km.hartigan_stable_ == (not brute_violations(X, km.labels_, 3).any())
    if algo in EXACT_ALGOS:
        assert km.hartigan_stable_ and km.converged_
        assert km.fit_info_["search_stable"]


def _restored_fit(values, algo, max_iter, copy_x, **kw):
    X = np.array(values)[:, None]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # copy_x=False, ConvergenceWarning
        return HartiganKMeans(
            3, algorithm=algo, init=X[[0, 1, 3]].copy(), n_init=1, random_state=0,
            n_threads=1, copy_x=copy_x, max_iter=max_iter, order="index", **kw,
        ).fit(X)  # fmt: skip


STATUS_ALGOS = ["sequential", "hogwild", "smartigan*", "smartigan"]


@pytest.mark.parametrize("copy_x", [True, False])
@pytest.mark.parametrize("max_iter", [1, 2, 30])
@pytest.mark.parametrize("algo", STATUS_ALGOS)
@pytest.mark.parametrize("values", RESTORED_TIES)
def test_status_follows_the_stopping_rules(values, algo, max_iter, copy_x):
    """converged_, stop_reason and fit_info_ agree with the exact certificate
    by the documented stopping rules (class Notes), also when it is decided
    on the restored X (copy_x=False) or settles undecided points."""
    km = _restored_fit(values, algo, max_iter, copy_x)
    info = km.fit_info_
    assert info["converged"] == km.converged_
    assert info["hartigan_stable"] == info["search_stable"] == km.hartigan_stable_
    stop = info["stop_reason"]
    if algo == "smartigan":
        assert km.converged_ == km.hartigan_stable_
    elif stop in ("max_iter", "max_iter_at_fixed_point"):
        assert km.converged_ == km.hartigan_stable_ == (stop == "max_iter_at_fixed_point")
    else:
        assert stop in ("converged", "certified") and km.converged_ and km.hartigan_stable_


def test_status_on_the_restored_X():
    km = _restored_fit([-1.0, -0.5, 0.0, 1.2], "smartigan", 1, False)
    assert km.hartigan_stable_ and km.converged_
    km = _restored_fit([-1.5, -1.0, -0.5, 1.2], "sequential", 1, False)
    assert km.hartigan_stable_ and km.converged_
    assert km.fit_info_["stop_reason"] == "max_iter_at_fixed_point"
    km = _restored_fit([-1.2, -1.1, -1.0, 3.4], "sequential", 1, False)
    assert not (km.hartigan_stable_ or km.converged_ or km.fit_info_["converged"])
    assert km.fit_info_["stop_reason"] == "max_iter"


def test_verbose_reports_the_restart_after_the_restored_check(capsys):
    """With copy_x=False the "done" line of a restart comes after its
    verification (and resumption) on the restored X."""
    km = _restored_fit([-1.2, -1.1, -1.0, 3.4], "sequential", 30, False, verbose=True)
    lines = [ln for ln in capsys.readouterr().out.splitlines() if "init 0:" in ln]
    assert "done" in lines[-1] and f"n_iter={km.n_iter_}" in lines[-1]
    assert sum("done" in ln for ln in lines) == 1


def test_is_hartigan_stable_exact_modes_agree():
    rng = np.random.default_rng(7)
    for t in range(20):
        X = rng.integers(0, 4, size=(25, 2)).astype(float) + (1e7 if t % 2 else 0.0)
        lab = rng.integers(0, 3, 25)
        if np.bincount(lab, minlength=3).min() == 0:
            continue
        a = hartigan_violations(X, lab)
        b = hartigan_violations(X, lab, exact=True)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a, brute_violations(X, lab, 3))
        assert is_hartigan_stable(X, lab) == is_hartigan_stable(X, lab, exact=True) == (not a.any())


@st.composite
def offset_problems(draw):
    """Offsets 1e3..1e8, mixed feature scales and clustered structure."""
    seed = draw(st.integers(0, 2**31 - 1))
    rng = np.random.default_rng(seed)
    n = draw(st.integers(6, 60))
    d = draw(st.integers(1, 4))
    k = draw(st.integers(2, 5))
    sep = draw(st.sampled_from([0.5, 3.0, 1e3]))
    C = rng.normal(size=(k, d)) * sep
    X = C[rng.integers(0, k, n)] + rng.normal(size=(n, d))
    X = X * (10.0 ** rng.integers(-3, 4, size=d))
    X = X + draw(st.sampled_from([0.0, 1e3, 1e6, 1e8]))
    return X, k, draw(st.booleans())


@settings(max_examples=60, deadline=None)
@given(offset_problems(), st.sampled_from(EXACT_ALGOS), st.integers(0, 2**16))
def test_offset_structured_data_ends_at_exact_fixed_points(prob, algo, seed):
    X, k, center = prob
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        km = HartiganKMeans(k, algorithm=algo, random_state=seed, center=center, n_threads=2).fit(X)
    assert km.converged_ and km.hartigan_stable_
    assert not exact_violations(X, km.labels_).any()
