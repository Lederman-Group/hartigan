# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Every switch combination: bit-equality with a literal model of the
specification (``spec_model.py``) on small random problems, termination and
result properties on larger ones, and -- when the run-only oracle builds are
available -- bit-equality with the oracle on random problems.

The other two switch matrices use other oracles: hartigan's
``tests/hw_switch_matrix.py`` (fixture inputs, through ``hartigan._dev``) and
the testkit's ``hw[...]`` adapters (``hartigan_testkit.hw_variants``)."""

from __future__ import annotations

import itertools
import warnings
import zlib

import numpy as np
import pytest

from hartigan_wong import ConvergenceWarning, Flavour, HartiganWongError, kmeans_hw
from hartigan_wong.engine import LIVE_BURKARDT, LIVE_EXACT, LIVE_OFF, run

from conftest import make_problem, oracle_available
from spec_model import run_model

LIVE = {"exact": LIVE_EXACT, "burkardt": LIVE_BURKARDT, "off": LIVE_OFF}
KINDS = ("gauss", "int", "dups", "neardup")
COMBOS = list(
    itertools.product(
        (True, False),  # quick_transfer
        ("exact", "burkardt", "off"),  # live_sets
        (None, "r", 1, 2, "m", "3m"),  # qtran_cap ("m": m steps)
        ("float64", "float32"),  # precision
    )
)


def _cap(cap, m):
    if cap == "m":
        return m
    if cap == "3m":
        return 3 * m
    return cap


def _ids(c):
    qt, live, cap, prec = c
    return f"qt{int(qt)}-{live}-cap{cap}-{prec[-2:]}"


@pytest.mark.parametrize("combo", COMBOS, ids=[_ids(c) for c in COMBOS])
def test_engine_equals_spec_model(combo):
    qt, live, cap, prec = combo
    dt = np.float64 if prec == "float64" else np.float32
    rng = np.random.default_rng(zlib.crc32(_ids(combo).encode()))
    for trial in range(24):
        kind = KINDS[trial % 4]
        m = int(rng.integers(4, 26))
        d = int(rng.integers(1, 4))
        X = make_problem(rng, kind, m, d)
        k = int(rng.integers(2, min(m - 1, 8) + 1))
        Z = X[rng.choice(m, k, replace=False)]
        iter_max = int(rng.integers(1, 7))
        c = _cap(cap, m)
        c = 50 * m if c == "r" else (c or 0)
        safety = 0 if (c or not qt) else 40 * m  # uncapped stages need a stop here
        a = run(
            np.ascontiguousarray(X, dtype=dt),
            np.ascontiguousarray(Z, dtype=dt),
            iter_max,
            qt,
            LIVE[live],
            c,
            safety,
        )
        b = run_model(X, Z, iter_max, quick=qt, live=live, cap=c, safety=safety, dtype=dt)
        ctx = f"trial {trial} ({kind}, m={m}, d={d}, k={k}, iter_max={iter_max})"
        assert a["fault"] == b["fault"], ctx
        if a["fault"] == 3:
            continue
        np.testing.assert_array_equal(a["labels"], b["labels"], err_msg=ctx)
        if a["fault"] == 1:
            continue
        assert a["iter"] == b["iter"], ctx
        np.testing.assert_array_equal(a["centers"], b["centers"], err_msg=ctx)
        np.testing.assert_array_equal(a["withinss"], b["withinss"], err_msg=ctx)


@pytest.mark.parametrize("combo", COMBOS, ids=[_ids(c) for c in COMBOS])
def test_termination_and_properties(combo):
    qt, live, cap, prec = combo
    rng = np.random.default_rng(1000 + COMBOS.index(combo))
    for trial in range(6):
        kind = KINDS[trial % 4]
        m = int(rng.integers(40, 400))
        d = int(rng.integers(1, 6))
        X = make_problem(rng, kind, m, d)
        nd = len(np.unique(X, axis=0))
        k = int(rng.integers(2, max(3, min(12, nd))))
        Z = np.unique(X, axis=0)[rng.choice(nd, min(k, nd), replace=False)]
        k = len(Z)
        if k < 2:
            continue
        fl = Flavour(
            "t",
            quick_transfer=qt,
            live_sets=live,
            qtran_cap=_cap(cap, m),
            precision=prec,
            wrapper="fortran",
        )
        iter_max = 30
        try:
            with warnings.catch_warnings(record=True) as rec:
                warnings.simplefilter("always")
                res = kmeans_hw(X, Z, iter_max, flavour=fl)
        except HartiganWongError as exc:  # empty initial cluster (ties, f32)
            assert exc.ifault == 1
            continue
        lab = res.cluster
        assert lab.shape == (m,) and lab.min() >= 0 and lab.max() < k
        np.testing.assert_array_equal(np.bincount(lab, minlength=k), res.size)
        assert res.size.min() >= 1, "a cluster became empty"
        assert 1 <= res.iter <= iter_max
        assert res.ifault in (0, 2, 4, 5)
        if res.ifault == 4:
            assert fl.qtran_cap is not None
        if res.ifault == 5:
            assert fl.qtran_cap is None and qt
        assert (res.ifault != 0) == bool(rec)
        assert all(issubclass(w.category, ConvergenceWarning) for w in rec)
        Xw = X.astype(np.float32).astype(np.float64) if prec == "float32" else X
        cen = np.array([Xw[lab == l].mean(0) for l in range(k)])
        tol = 1e-5 if prec == "float32" else 1e-12
        np.testing.assert_allclose(res.centers, cen, rtol=tol, atol=tol * np.abs(Xw).max())
        sse = float(((Xw - cen[lab]) ** 2).sum())
        assert res.tot_withinss == pytest.approx(
            sse, rel=1e-4 if prec == "float32" else 1e-9, abs=1e-9 * float((Xw**2).sum()) + 1e-300
        )
        if res.ifault == 0 and prec == "float64" and live != "burkardt" and kind != "neardup":
            float64_violations = pytest.importorskip("hartigan_testkit.checks").float64_violations

            assert not float64_violations(X, lab, k).any()


#: 8 near-duplicate points (all within 2 ulp of 1e4) whose uncapped
#: quick-transfer stage moves points back and forth forever on rounding-level
#: gains (FLAVOURS.md D1), from centres = the first 3 rows
CYCLING_X = np.array(
    [
        [9999.999999999998, 10000.0],
        [10000.0, 10000.0],
        [10000.0, 10000.000000000002],
        [10000.0, 9999.999999999998],
        [10000.0, 10000.0],
        [10000.000000000002, 10000.0],
        [10000.0, 9999.999999999998],
        [10000.000000000002, 10000.0],
    ]
)


def test_quick_stage_cap_semantics():
    """[HW-17]: with cap C, a stage processes at most C - 1 quick visits and
    the run stops in the current iteration with fault 4."""
    X = CYCLING_X
    Z = X[:3]
    for C in (1, 2, 5, 31):
        o = run(X, Z, 10, True, LIVE_EXACT, C, 0)
        assert o["fault"] == 4
        assert o["n_quick_stages"] == o["iter"] == 1
        assert o["n_quick_visits"] == C - 1
    # a larger cap lets the first stage end; the second one hits it
    o = run(X, Z, 10, True, LIVE_EXACT, 200, 0)
    assert o["fault"] == 4 and o["n_quick_stages"] == o["iter"] == 2
    assert 200 - 1 < o["n_quick_visits"] < 2 * (200 - 1)
    # the same input never ends its quick stage without a cap: safety stop
    o = run(X, Z, 10, True, LIVE_EXACT, 0, 20)
    assert o["fault"] == 5 and o["n_quick_visits"] == 19 and o["iter"] == 1
    o = run(X, Z, 10, True, LIVE_EXACT, 0, 1000 * len(X))
    assert o["fault"] == 5
    # the cap takes precedence over the safety limit when both are reached
    o = run(X, Z, 10, True, LIVE_EXACT, 5, 5)
    assert o["fault"] == 4


def test_k2_stops_after_first_quick_stage():
    """[HW-15] (quick transfer on) vs [HW-18] (off: no k = 2 stop)."""
    rng = np.random.default_rng(2)
    X = rng.normal(size=(200, 2))
    Z = X[:2]
    on = run(X, Z, 50, True, LIVE_EXACT, 0, 0)
    assert on["fault"] == 0 and on["iter"] == 1 and on["n_quick_stages"] == 1
    off = run(X, Z, 50, False, LIVE_EXACT, 0, 0)
    assert off["fault"] == 0 and off["n_quick_stages"] == 0


def test_convergence_window_counts_mid_pass():
    """[HW-11]: a pass without transfers ends the run where m transfer-free
    optimal visits are complete (possibly mid-pass)."""
    X = np.array([[0.0], [0.1], [5.0], [5.1], [10.0], [10.1]])
    o = run(X, X[[0, 2, 4]], 10, True, LIVE_EXACT, 0, 0)
    assert o["fault"] == 0 and o["iter"] == 1
    assert o["n_optimal_visits"] == 6 and o["n_quick_visits"] == 0
    # one transfer at point 1 (index 0) of pass 1: converge after visit m + 0
    X2 = np.array([[0.0], [4.0], [5.0], [5.1], [10.0], [10.1]])
    o2 = run(X2, np.array([[4.0], [4.5], [10.0]]), 10, False, LIVE_EXACT, 0, 0)
    b = run_model(X2, np.array([[4.0], [4.5], [10.0]]), 10, quick=False)
    assert (o2["fault"], o2["iter"]) == (b["fault"], b["iter"])
    np.testing.assert_array_equal(o2["labels"], b["labels"])


# ---------------------------------------------------------------------------
# differential testing against the run-only oracle builds (black box)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not oracle_available(), reason="oracle builds not available")
@pytest.mark.parametrize("seed", range(4))
def test_random_problems_vs_oracle(seed):
    from hartigan_testkit.builtin_adapters import OracleHWAdapter
    from hartigan_testkit.hw_variants import VARIANTS

    from hartigan_wong._testkit_adapters import _variant_flavour

    rng = np.random.default_rng(seed)
    n_cmp = 0
    for trial in range(30):
        kind = KINDS[trial % 4]
        m = int(rng.integers(10, 300))
        d = int(rng.integers(1, 8))
        X = make_problem(rng, kind, m, d)
        nd = len(np.unique(X, axis=0))
        if nd < 3:
            continue
        k = int(rng.integers(2, min(15, nd - 1) + 1))
        Z = np.unique(X, axis=0)[rng.choice(nd, k, replace=False)]
        iter_max = int(rng.choice([1, 2, 3, 10, 50]))
        for v in VARIANTS:
            ora = OracleHWAdapter(v)
            try:
                o = ora.fit(X, k, init_centers=Z, max_iter=iter_max)
            except ValueError as exc:
                with pytest.raises(HartiganWongError):
                    kmeans_hw(X, Z, iter_max, flavour=_variant_flavour(v))
                assert "ifault" in str(exc)
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = kmeans_hw(X, Z, iter_max, flavour=_variant_flavour(v))
            ctx = f"seed {seed} trial {trial} {v['file']}"
            assert res.ifault == o["info"]["ifault"], ctx
            assert res.n_iter == o["n_iter"], ctx
            np.testing.assert_array_equal(res.cluster, o["labels"], err_msg=ctx)
            n_cmp += 1
    assert n_cmp > 100
