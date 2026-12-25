# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Integrity of the R oracle fixtures (independent of any implementation)."""

import hashlib

import numpy as np
import pytest

from hartigan_testkit.checks import centroids, hartigan_violations, lloyd_violations, sse
from hartigan_testkit.fixtures import (
    hw_flavour_cases,
    load_case,
    load_hw_case,
    load_manifest,
    oracle_cases,
)
from hartigan_testkit.hw_variants import NAMED, VARIANTS, parse_variant, variant_key

CASES = oracle_cases()
pytestmark = pytest.mark.skipif(not CASES, reason="fixtures not found")


def test_manifest_metadata():
    man = load_manifest()
    assert man["format_version"] == 1
    assert man["label_base"] == 0
    assert man["R"]["R_version"].startswith("R version 4.")
    assert "sessionInfo" in man["R"] and "stats" in man["R"]["sessionInfo"]
    assert len(CASES) >= 40


@pytest.mark.parametrize("name", CASES)
def test_case_consistency(name):
    c = load_case(name)
    m = c.meta
    assert c.X.shape == (m["n"], m["d"]) and c.init_centers.shape == (c.k, m["d"])
    assert hashlib.sha256(np.ascontiguousarray(c.X).tobytes()).hexdigest() == m["x_sha256"]
    for r in c.runs:
        if r.error is not None:
            assert r.labels is None
            continue
        assert r.labels.min() >= 0 and r.labels.max() < c.k
        np.testing.assert_array_equal(np.bincount(r.labels, minlength=c.k), r.size)
        nz = r.size > 0
        np.testing.assert_allclose(
            r.centers[nz],
            centroids(c.X, r.labels, c.k)[nz],
            rtol=1e-12,
            atol=1e-12 * np.abs(c.X).max(),
        )
        assert r.tot_withinss == pytest.approx(sse(c.X, r.labels, c.k), rel=1e-9, abs=1e-20)
        assert np.sum(r.withinss) == pytest.approx(r.tot_withinss, rel=1e-12)
        if r.algorithm == "Hartigan-Wong" and r.converged and c.k > 1:
            # R's converged Hartigan-Wong results are Hartigan fixed points
            assert not hartigan_violations(c.X, r.labels, c.k).any()
        if r.algorithm == "Lloyd" and r.converged and not r.warnings:
            assert not lloyd_violations(c.X, r.labels, r.centers).any()


def test_documented_r_behaviour_is_recorded():
    """The special R paths the README documents are present in the data."""
    man = load_manifest()["cases"]
    hw = {n: c["runs"][0] for n, c in man.items()}
    assert "empty cluster" in hw["empty_cluster_err"]["error"]
    assert "must lie between 1 and nrow" in hw["k_equals_n_err"]["error"]
    assert "not distinct" in hw["dup_centers_err"]["error"]
    assert any(
        r["ifault"] == 4 and "Quick-TRANSfer" in r["warnings"][0]
        for c in man.values()
        for r in c["runs"]
        if r.get("ifault") == 4
    )
    it1 = man["iris_k3_s0_iter1"]["runs"][0]
    assert it1["ifault"] == 2 and it1["iter"] == 2 and "did not converge" in it1["warnings"][0]
    assert hw["faithful_k2_s0"]["iter"] == 1  # K = 2: a single OPTRA + QTRAN pass


# ---------------------------------------------------------------------------

HW_CASES = hw_flavour_cases()


def test_parse_variant():
    assert parse_variant("hartigan.hw[qt=1,live=exact,cap=r]") == NAMED["r"]
    assert parse_variant("burkardt") == "qt=1,live=burkardt,cap=none,prec=f64"
    assert parse_variant("qt=0,live=off,cap=r") == "qt=0,live=off,cap=none,prec=f64"
    assert len({variant_key(v) for v in VARIANTS}) == 10
    with pytest.raises(ValueError):
        parse_variant("qt=1,live=sometimes,cap=r")


@pytest.mark.skipif(not HW_CASES, reason="hw_flavours fixtures not found")
def test_hw_r_switches_equal_r_fixtures():
    """The oracle build with R's switches reproduces every completed R run."""
    n = 0
    for name in HW_CASES:
        c = load_hw_case(name)
        if c.source != "r_kmeans":
            continue
        rc = load_case(name)
        for r in rc.runs:
            if r.algorithm != "Hartigan-Wong" or r.error is not None or rc.k == 1:
                continue
            fr = next(f for f in c.runs if f.variant == NAMED["r"] and f.iter_max == r.iter_max)
            np.testing.assert_array_equal(fr.labels, r.labels)
            assert fr.niter == r.expected_n_iter and fr.ifault == (r.ifault or 0)
            n += 1
    assert n == 42


@pytest.mark.skipif(not HW_CASES, reason="hw_flavours fixtures not found")
def test_hw_minimal_cases_documented_differences():
    c = load_hw_case("min_live_burkardt")
    by = {f.variant: f for f in c.runs}
    ex, bk = by[NAMED["r"]], by["qt=1,live=burkardt,cap=r,prec=f64"]
    assert not np.array_equal(ex.labels, bk.labels)
    assert not hartigan_violations(c.X, ex.labels, c.k).any()
    assert hartigan_violations(c.X, bk.labels, c.k).any()  # D3: not a fixed point
    q = {f.variant: f for f in load_hw_case("min_qtran_cap").runs}
    assert q[NAMED["r"]].ifault == 4 and q[NAMED["as136_f64"]].ifault == 5
    r_runs = [e for e in load_hw_case("min_qtran_cap").extra if e["variant"] == "R"]
    assert r_runs and r_runs[0].get("ifault") in (4, None)
