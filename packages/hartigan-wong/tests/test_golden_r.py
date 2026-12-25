# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Golden tests: ``kmeans_hw(flavour="r")`` vs the stored outputs of R's
``stats::kmeans(algorithm = "Hartigan-Wong")`` (``fixtures/r_kmeans``), bit
for bit: labels, centres, withinss, size, iter, ifault, warnings and error
messages on every platform; tot.withinss and totss bit for bit where this
build's ``long double`` is the x87 format the fixtures were made with, else
within the tolerance of spec [HW-27] (see ``conftest.py``)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from hartigan_wong import ConvergenceWarning, HartiganWongError, kmeans_hw

from conftest import HAVE_FIXTURES, LDBL_X87, check_summaries, needs_fixtures

pytestmark = needs_fixtures


def _hw_runs():
    if not HAVE_FIXTURES:
        return []
    from hartigan_testkit.fixtures import load_manifest

    man = load_manifest()["cases"]
    return [
        (name, j)
        for name, c in man.items()
        for j, r in enumerate(c["runs"])
        if r["algorithm"] == "Hartigan-Wong"
    ]


RUNS = _hw_runs()


@pytest.mark.parametrize("exact", [None, False], ids=["platform", "tolerance"])
@pytest.mark.parametrize(("case", "j"), RUNS, ids=[f"{c}-r{j}" for c, j in RUNS])
def test_r_fixture_bit_for_bit(case, j, exact):
    """``exact=None``: the summaries as this platform allows (bit for bit on
    x87); ``exact=False``: the tolerance check every platform can use."""
    from hartigan_testkit.fixtures import load_case, load_manifest

    c = load_case(case)
    r = c.runs[j]
    meta = load_manifest()["cases"][case]["runs"][j]
    if r.error is not None:
        with pytest.raises(HartiganWongError) as exc:
            kmeans_hw(c.X, c.init_centers, r.iter_max)
        assert str(exc.value) == r.error
        return
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        res = kmeans_hw(c.X, c.init_centers, r.iter_max)
    assert [str(w.message) for w in rec] == r.warnings
    assert all(issubclass(w.category, ConvergenceWarning) for w in rec)
    np.testing.assert_array_equal(res.cluster, r.labels)
    np.testing.assert_array_equal(res.centers, r.centers)  # bit for bit
    np.testing.assert_array_equal(res.withinss, r.withinss)
    np.testing.assert_array_equal(res.size, r.size)
    check_summaries(res, meta["totss"], float.fromhex(meta["tot_withinss_hex"]), exact)
    assert res.iter == r.iter
    assert res.ifault == r.ifault
    assert res.converged == r.converged
    assert res.n_iter == r.expected_n_iter
    assert res.cluster.dtype == np.int64
    assert res.centers.dtype == np.float64


def test_binary64_accumulation_within_tolerance():
    """What a binary64 ``long double`` build (MSVC, macOS arm64) computes for
    [HW-27] -- plain double sums in the same orders -- is within the
    tolerance of the x87 fixture values (the platform rule of the golden
    tests is therefore satisfiable there)."""
    from hartigan_testkit.fixtures import load_case, load_manifest

    n = 0
    for case, j in RUNS:
        meta = load_manifest()["cases"][case]["runs"][j]
        if "totss" not in meta or meta.get("error"):
            continue
        c = load_case(case)
        X = c.X if c.X.ndim == 2 else c.X.reshape(-1, 1)
        mu = np.add.accumulate(X, axis=0)[-1] / X.shape[0]
        e = ((X - mu) ** 2).T.ravel()
        totss = np.add.accumulate(e)[-1]
        tot = np.add.accumulate(np.asarray(c.runs[j].withinss, float))[-1]
        assert totss == pytest.approx(meta["totss"], rel=1e-12, abs=0)
        assert tot == pytest.approx(float.fromhex(meta["tot_withinss_hex"]), rel=1e-12, abs=0)
        n += 1
    assert n >= 40


def test_platform_long_double_reported():
    from hartigan_wong import _engine

    assert _engine.long_double_digits() in (53, 64, 106, 113)
    assert (_engine.long_double_digits() == 64) is LDBL_X87


def test_all_r_runs_covered():
    """46 Hartigan-Wong runs: 42 completed (incl. 2 with ifault 4 and 3 with
    ifault 2), 1 with k = 1, 3 R errors."""
    assert len(RUNS) == 46


@pytest.mark.parametrize(
    "name",
    [
        "min_k1",
        "min_k_equals_n",
        "min_dup_centers",
        "min_empty_cluster",
        "min_qtran_cap",
        "min_iter_cap",
        "min_live_burkardt",
        "min_live_off",
        "min_qt_off",
        "min_prec_f32",
        "min_success_ifault",
    ],
)
def test_minimal_inputs_r_runs(name):
    """The R results stored with the minimal difference inputs of
    ``fixtures/FLAVOURS.md`` (D1-D9)."""
    from hartigan_testkit.fixtures import load_hw_case

    c = load_hw_case(name)
    rr = [e for e in c.extra if e["variant"] == "R"]
    assert rr
    for e in rr:
        if e["error"]:
            with pytest.raises(HartiganWongError) as exc:
                kmeans_hw(c.X, c.init_centers, e["iter_max"])
            # stored through the testkit's R adapter, which prefixes "R kmeans: "
            assert str(exc.value) == e["error"].removeprefix("R kmeans: ")
            continue
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            res = kmeans_hw(c.X, c.init_centers, e["iter_max"])
        assert res.cluster.tolist() == e["labels"]
        assert res.iter == e["iter"]
        assert res.ifault == e["ifault"]
        assert [str(w.message) for w in rec] == e["warnings"]
