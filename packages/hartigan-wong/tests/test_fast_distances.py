# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Certified fast distances and SIMD levels: the engine's
results must not depend on them -- labels, iterations, faults, centres and
withinss identical bit for bit to the exact-only engine (and to the literal
spec model), for every switch, precision and SIMD level; the exact fallback
for comparisons the intervals cannot decide is exercised explicitly."""

from __future__ import annotations

import numpy as np
import pytest

from hartigan_wong import _engine
from hartigan_wong.engine import run

from conftest import make_problem
from spec_model import run_model

LEVELS = ["scalar", "sse2/neon", "avx2", "avx512"]


def _supported_levels():
    old = _engine.simd_level()
    out = []
    for lv in LEVELS:
        if _engine.set_simd_level(lv) == lv:
            out.append(lv)
    _engine.set_simd_level(old)
    return out


@pytest.fixture
def restore_level():
    old = _engine.simd_level()
    yield
    _engine.set_simd_level(old)


def _same(a, b):
    assert a["fault"] == b["fault"]
    assert a["iter"] == b["iter"]
    for f in ("labels", "centers", "withinss"):
        if a[f] is None or b[f] is None:
            assert a[f] is None and b[f] is None
        else:
            np.testing.assert_array_equal(a[f], b[f])
            assert a[f].dtype == b[f].dtype


def _problems(seed, n):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        kind = rng.choice(["gauss", "int", "dups", "neardup", "scale", "huge", "tiny"])
        m = int(rng.integers(6, 120))
        d = int(rng.choice([1, 3, 9, 33, 70, 129, 300]))
        if kind in ("gauss", "int", "dups", "neardup"):
            X = make_problem(rng, kind, m, d)
        else:
            X = rng.normal(size=(m, d))
            X *= {
                "scale": 10.0 ** rng.uniform(-100, 100, size=d),
                "huge": 10.0 ** rng.uniform(150, 307),  # squares overflow
                "tiny": 10.0 ** rng.uniform(-320, -160),  # subnormal terms
            }[kind]
        k = int(rng.integers(2, min(m - 1, 30) + 1))
        Z = X[rng.choice(m, k, replace=False)].copy()
        yield kind, X, Z, int(rng.choice([1, 2, 5, 30]))


SWITCHES = [
    dict(quick_transfer=True, live_sets=_engine.LIVE_EXACT),
    dict(quick_transfer=True, live_sets=_engine.LIVE_BURKARDT),
    dict(quick_transfer=True, live_sets=_engine.LIVE_OFF),
    dict(quick_transfer=False, live_sets=_engine.LIVE_EXACT),
]


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("seed", [0, 1])
def test_fast_modes_and_levels_identical(dtype, seed, restore_level):
    levels = _supported_levels()
    for _kind, X, Z, it in _problems(seed, 40):
        with np.errstate(all="ignore"):
            Xp = np.ascontiguousarray(X, dtype=dtype)
            Zp = np.ascontiguousarray(Z, dtype=dtype)
        m = Xp.shape[0]
        for sw in SWITCHES:
            kw = dict(sw, qtran_cap=50 * m if sw["quick_transfer"] else 0, safety_limit=1000 * m)
            _engine.set_simd_level("scalar")
            ref = run(Xp, Zp, it, fast_distances=False, **kw)
            for lv in levels:
                _engine.set_simd_level(lv)
                for fast in (False, "single", True, "auto"):
                    _same(ref, run(Xp, Zp, it, fast_distances=fast, **kw))


def test_forced_exact_fallback(restore_level):
    """Widening the certified intervals by 1e12 leaves almost no comparison
    decidable: the exact fallback makes the decisions -- same results."""
    rng = np.random.default_rng(5)
    n_und = n_exact = 0
    for _ in range(20):
        X = make_problem(rng, "gauss", 80, 40)
        Z = X[rng.choice(80, 6, replace=False)].copy()
        ref = run(X, Z, 20, fast_distances=False, qtran_cap=4000)
        for scale in (1e3, 1e12):
            o = run(X, Z, 20, fast_distances=True, fast_error_scale=scale, qtran_cap=4000)
            _same(ref, o)
            assert o["fast"]["used"]
            n_und += o["fast"]["n_undecided"]
            n_exact += o["fast"]["n_exact"]
    assert n_und > 1000 and n_exact > 1000


def test_natural_fallback_on_exact_ties():
    """Integer data has exact distance ties: some comparisons are undecided by
    the intervals even at the default width, and are resolved exactly."""
    rng = np.random.default_rng(6)
    n_und = 0
    for _ in range(20):
        X = rng.integers(0, 3, size=(60, 64)).astype(float)
        Z = np.unique(X, axis=0)[:7]
        ref = run(X, Z, 30, fast_distances=False, qtran_cap=3000)
        o = run(X, Z, 30, fast_distances=True, qtran_cap=3000)
        _same(ref, o)
        n_und += o["fast"]["n_undecided"]
    assert n_und > 0


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_fast_engine_matches_spec_model(dtype):
    rng = np.random.default_rng(7)
    for _ in range(12):
        kind = rng.choice(["gauss", "int", "neardup"])
        X = make_problem(rng, kind, int(rng.integers(8, 30)), int(rng.choice([2, 20, 70])))
        m = X.shape[0]
        k = int(rng.integers(2, min(m - 1, 6) + 1))
        Z = X[rng.choice(m, k, replace=False)].copy()
        Xp, Zp = X.astype(dtype), Z.astype(dtype)
        if len(np.unique(Zp, axis=0)) < k:
            continue
        o = run(Xp, Zp, 10, fast_distances=True, qtran_cap=50 * m, safety_limit=1000 * m)
        md = run_model(
            Xp, Zp, 10, quick=True, live="exact", cap=50 * m, safety=1000 * m, dtype=dtype
        )
        assert (o["fault"], o["iter"]) == (md["fault"], md["iter"])
        if md["labels"] is not None:
            np.testing.assert_array_equal(o["labels"], md["labels"])
        if md["centers"] is not None:
            np.testing.assert_array_equal(o["centers"], md["centers"])
            np.testing.assert_array_equal(o["withinss"], md["withinss"])


def test_simd_level_api(restore_level):
    assert _engine.simd_level() in LEVELS
    assert _engine.set_simd_level("scalar") == "scalar"
    assert _engine.set_simd_level(None) in LEVELS
    with pytest.raises(ValueError):
        _engine.set_simd_level("avx1024")
    with pytest.raises(ValueError):
        run(np.zeros((4, 2)), np.eye(2), 1, fast_distances="sometimes")
    with pytest.raises(ValueError):
        run(np.zeros((4, 2)), np.eye(2), 1, fast_error_scale=0.5)


def test_fast_auto_thresholds():
    X = np.random.default_rng(8).normal(size=(50, 200))
    o = run(X, X[:3].copy(), 5)
    assert o["fast"]["used"]
    o = run(X[:, :10].copy(), X[:3, :10].copy(), 5)
    assert not o["fast"]["used"]
