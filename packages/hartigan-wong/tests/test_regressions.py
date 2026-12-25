# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Regression tests for specific edge cases."""

from __future__ import annotations

import numpy as np
import pytest

from hartigan_wong import _engine, kmeans_hw
from hartigan_wong.engine import run


def test_readonly_buffers_accepted():
    """Read-only arrays (``setflags(write=False)``, read-only memmaps,
    broadcast views) are accepted: the engine's typed memoryviews are
    ``const``."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3))
    C = X[:3].copy()
    X.setflags(write=False)
    C.setflags(write=False)
    o = run(X, C, 10)
    assert o["fault"] == 0
    assert kmeans_hw(X, C).ifault == 0
    X32 = X.astype(np.float32)
    X32.setflags(write=False)
    assert run(X32, C.astype(np.float32), 10)["fault"] == 0
    assert _engine.column_major_sq_sum_r(X) > 0
    assert _engine.single_cluster_r(X)[1][0] > 0
    w = np.ones(3)
    w.setflags(write=False)
    assert _engine.long_double_sum(w) == 3.0


def test_float32_flavour_rejects_values_beyond_float32_range():
    """The ``1979-f32`` flavour rejects finite binary64 inputs beyond the
    binary32 range (they would round to ``inf``) with a ValueError; values
    representable in binary32 are accepted."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 2))
    X[3, 1] = -4e38
    with pytest.raises(ValueError, match="float32 range"):
        kmeans_hw(X, X[[0, 20]], flavour="1979-f32")
    X[3, 1] = 3e38  # representable in binary32: accepted
    assert kmeans_hw(X, X[[0, 20]], flavour="1979-f32").ifault in (0, 2)


def test_live_r_requires_jsonlite(tmp_path):
    """Test infrastructure: an ``Rscript`` without ``jsonlite`` (or one that
    fails or does not exist) is not used for the live tests, which are then
    skipped; a failing R batch raises an error that shows R's stderr."""
    import os
    import sys

    from conftest import r_has_jsonlite
    from r_batch import run_r_batch

    if sys.platform == "win32":
        pytest.skip("shell-script stand-ins for Rscript")
    fake = {}
    for name, body in [
        ("no", 'echo "FALSE"'),
        ("yes", 'echo "TRUE"'),
        ("bad", "echo boom >&2; exit 1"),
    ]:
        p = tmp_path / f"Rscript_{name}"
        p.write_text(f"#!/bin/sh\n{body}\n")
        os.chmod(p, 0o755)
        fake[name] = str(p)
    assert not r_has_jsonlite(fake["no"])
    assert r_has_jsonlite(fake["yes"])
    assert not r_has_jsonlite(fake["bad"])
    assert not r_has_jsonlite(str(tmp_path / "missing"))
    X = np.arange(12.0).reshape(6, 2)
    with pytest.raises(RuntimeError, match="boom"):
        run_r_batch(fake["bad"], [{"X": X, "centers": X[:2], "iter_max": 10}], str(tmp_path))


# ---------------------------------------------------------------------------
# further edge cases
# ---------------------------------------------------------------------------
def _quiet_fit(*args, **kw):
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return kmeans_hw(*args, **kw)


def test_safety_limit_with_every_cap():
    """Spec [HW-17]: ``safety_limit="auto"`` is
    S = min(2**31 - 1, 1000 m) with *every* cap setting.  An integer cap
    C > S stops with fault 5 at S, C <= S with fault 4 (the cap wins the tie
    C = S)."""
    from hartigan_wong import Flavour

    from test_switch_matrix import CYCLING_X as X

    m = len(X)
    S = 1000 * m
    for cap, fault in [(S - 1, 4), (S, 4), (S + 1, 5), (2 * S, 5), (10**12, 5)]:
        r = _quiet_fit(X, X[:3], 10, flavour=Flavour("x", qtran_cap=cap, wrapper="fortran"))
        assert r.info["safety_limit"] == S, cap
        assert r.ifault == fault, cap
    for cap in (None, "r"):
        assert Flavour("x", qtran_cap=cap).safety_steps(m) == S
    assert Flavour("x", quick_transfer=False).safety_steps(m) == 0
    # an explicit integer / None safety limit is used as given (outside the
    # conformance domain); the cap still wins a tie
    fl = Flavour("x", qtran_cap=S + 5, safety_limit=S + 5, wrapper="fortran")
    assert _quiet_fit(X, X[:3], 10, flavour=fl).ifault == 4
    fl = Flavour("x", qtran_cap=S + 5, safety_limit=None, wrapper="fortran")
    assert _quiet_fit(X, X[:3], 10, flavour=fl).ifault == 4


def _hw_oracle():
    import importlib
    import sys

    d = pytest.importorskip("hartigan_testkit.fixtures").oracle_dir()
    if d is None:
        pytest.skip("run-only oracle not available ($HK_ORACLE_DIR)")
    sys.path.insert(0, str(d))
    try:
        mod = importlib.import_module("hw_oracle")
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"oracle adapter not importable: {exc}")
    finally:
        sys.path.remove(str(d))
    return mod


def test_integer_caps_around_safety_limit_vs_oracle():
    """The safety limit against the run-only oracle build (black box, S = 1000 m):
    integer caps around S give the oracle's fault, iteration count and labels."""

    from hartigan_wong import Flavour

    ora = _hw_oracle()
    try:
        from hartigan_testkit.fixtures import load_hw_case

        c = load_hw_case("min_qtran_cap")
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"fixture not available: {exc}")
    m = len(c.X)
    S = 1000 * m
    n = 0
    for cap in (1, 2, S // 2, S - 1, S, S + 1, 2 * S):
        try:
            o = ora.run_as136(c.X, c.init_centers, 10, cap=cap, safety=1000)
        except Exception as exc:  # pragma: no cover - environment dependent
            pytest.skip(f"oracle build not runnable: {exc}")
        r = _quiet_fit(
            c.X, c.init_centers, 10, flavour=Flavour("x", qtran_cap=cap, wrapper="fortran")
        )
        assert (r.ifault, r.iter) == (o["ifault"], o["niter"]), cap
        np.testing.assert_array_equal(r.cluster, np.asarray(o["labels"]), err_msg=str(cap))
        n += o["ifault"] == 5
    assert n == 2  # S + 1 and 2 S


def test_r_cap_clamped_to_int_max():
    """Spec [HW-17]: R's cap is min(2**31 - 1, 50 m) and the
    safety limit min(2**31 - 1, 1000 m) (R stores them in a C int)."""
    from hartigan_wong import FLAVOURS

    fl = FLAVOURS["r"]
    assert fl.cap_steps(42_949_672) == 2_147_483_600
    assert fl.cap_steps(42_949_673) == 2**31 - 1
    assert fl.cap_steps(10**9) == 2**31 - 1
    assert fl.safety_steps(2_147_483) == 2_147_483_000
    assert fl.safety_steps(2_147_484) == 2**31 - 1
    assert FLAVOURS["1979"].cap_steps(10**9) == 0
    assert FLAVOURS["1979"].safety_steps(10**9) == 2**31 - 1


def test_final_sums_independent_of_scratch_budget():
    """The final sums (withinss, totss) go through a bounded
    column-group buffer; any budget (down to one cache line of columns per
    pass) gives the same bits."""
    rng = np.random.default_rng(11)
    X = rng.normal(size=(3000, 37)) * 10.0 ** rng.uniform(-3, 3, size=37)
    Z = X[[0, 1000, 2000, 2999]].copy()
    ref = kmeans_hw(X, Z)
    ref32 = kmeans_hw(X, Z, flavour="1979-f32")
    old = _engine._set_scratch_bytes(1)
    try:
        for nbytes in (1, 3000 * 8 * 9, 3000 * 8 * 36):
            _engine._set_scratch_bytes(nbytes)
            r = kmeans_hw(X, Z)
            assert r.totss == ref.totss and r.tot_withinss == ref.tot_withinss
            np.testing.assert_array_equal(r.withinss, ref.withinss)
            assert _engine.column_major_sq_sum_r(X) == ref.totss
            r32 = kmeans_hw(X, Z, flavour="1979-f32")
            np.testing.assert_array_equal(r32.withinss, ref32.withinss)
    finally:
        _engine._set_scratch_bytes(old)


@pytest.mark.filterwarnings("ignore::hartigan_wong.ConvergenceWarning")
def test_no_full_size_temporaries():
    """Input checking and the final sums allocate no full-size
    temporary for C-contiguous float64 input (NumPy reports its allocations
    to tracemalloc)."""
    import tracemalloc

    X = np.random.default_rng(12).normal(size=(100_000, 64))
    Z = X[:3].copy()
    old = _engine._set_scratch_bytes(1 << 20)
    try:
        for XX, extra in ((X, 0.0), (np.asfortranarray(X), 1.0), (X.astype(np.float32), 1.0)):
            tracemalloc.start()
            try:
                kmeans_hw(XX, Z, 3, flavour="1979")
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            # per-point state (about 9 m words = X.nbytes / 7) plus the 1 MiB
            # buffer; a non-float64-C input adds exactly its converted copy
            assert peak < (extra + 0.25) * X.nbytes, (XX.dtype, peak)
    finally:
        _engine._set_scratch_bytes(old)


def test_argument_types():
    """Datetime / timedelta / complex / object input rejected
    (TypeError), huge integer arguments give ValueError (not OverflowError),
    a legacy ``RandomState`` is accepted, k = 1 in binary32 works."""

    from hartigan_wong import Flavour

    X = np.random.default_rng(13).normal(size=(40, 2))
    for bad in (
        np.arange(6).astype("timedelta64[s]"),
        np.arange(6).astype("datetime64[D]"),
        np.ones((6, 2), complex),
        np.array([[1.0, "a"]], dtype=object),
    ):
        with pytest.raises(TypeError):
            kmeans_hw(bad, 2)
        with pytest.raises(TypeError):
            kmeans_hw(X, bad)
    with pytest.raises(ValueError):
        kmeans_hw(X, X[:3], 2**62 + 1)
    with pytest.raises(ValueError):
        kmeans_hw(X, 10**30)
    with pytest.raises(ValueError):
        Flavour("x", qtran_cap=2**62 + 1)
    with pytest.raises(ValueError):
        Flavour("x", safety_limit=10**30)
    a = kmeans_hw(X, 3, random_state=np.random.RandomState(4))
    b = kmeans_hw(X, 3, random_state=np.random.RandomState(4))
    np.testing.assert_array_equal(a.cluster, b.cluster)
    with pytest.raises(TypeError, match="random_state"):
        kmeans_hw(X, 3, random_state="seed")
    r = kmeans_hw(X, X[:1], flavour=_flavour_r_f32())
    assert r.centers.dtype == np.float32 and r.iter == 1 and r.ifault is None


def _flavour_r_f32():
    from hartigan_wong import FLAVOURS

    return FLAVOURS["r"].replace(name="r-f32", precision="float32")


def test_fast_distances_with_infinite_partial_sums():
    """Data near 1e200: every squared distance overflows to +inf.  The
    certified fast kernel abandons a candidate only on a finite partial sum,
    so no candidate is dropped and the results equal the exact engine's."""
    rng = np.random.default_rng(14)
    X = rng.normal(size=(60, 100)) * 1e200
    Z = X[:5].copy()
    a = run(X, Z, 10, fast_distances=False, qtran_cap=3000)
    b = run(X, Z, 10, fast_distances=True, qtran_cap=3000)
    assert (a["fault"], a["iter"]) == (b["fault"], b["iter"])
    np.testing.assert_array_equal(a["labels"], b["labels"])
    np.testing.assert_array_equal(a["centers"], b["centers"])


def test_duplicate_centres_check_signed_zero():
    """The R wrapper's "initial centers are not distinct" check: -0 equals
    +0, as in R's ``duplicated`` (black box); centres one ulp apart are
    distinct."""

    from hartigan_wong import HartiganWongError

    X = np.array([[0.0, 1.0], [1.5, 2.0], [3.0, 3.0], [4.0, 4.0]])
    with pytest.raises(HartiganWongError, match="not distinct"):
        kmeans_hw(X, np.array([[0.0, 1.0], [-0.0, 1.0]]))
    r = kmeans_hw(X, np.array([[1.0, 1.0], [1.0 + 2.0**-50, 1.0]]), 5)
    assert r.size.sum() == 4


def test_all_finite_every_position():
    """The finiteness scan (four accumulators, early exit) finds a NaN/inf at
    every position, including the remainder and across the exit stride."""
    for n in (1, 2, 3, 4, 5, 7, 8, 9, 16385, 16390):
        for dt in (np.float64, np.float32):
            a = np.ones(n, dt)
            assert _engine.all_finite(a)
            for pos in {0, n // 2, n - 1, max(0, n - 4)}:
                for bad in (np.nan, np.inf, -np.inf):
                    b = a.copy()
                    b[pos] = bad
                    assert not _engine.all_finite(b), (n, dt, pos, bad)
