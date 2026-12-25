# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""R oracle tests: compare against stored ``stats::kmeans`` results.

* ``test_r_hartigan_wong`` -- adapters declaring ``r_compatible`` must
  reproduce R's Hartigan-Wong labels (label j = cluster of initial centre j),
  iteration count (testkit convention: ``min(R iter, iter.max)``),
  convergence (``ifault == 0``), centres and total within-SS.  Runs where R hit
  the quick-transfer step cap (ifault 4, a rounding-level phenomenon) need the
  extra capability ``r_compatible_qtran_cap``.  Runs where R stops with an
  error must raise ``ValueError`` if the adapter declares the same policy.
* ``test_r_inputs_fixed_point`` -- every exact adapter, started from R's
  initial centres on every oracle dataset, must end at a verified Hartigan
  fixed point (real data, ties, duplicates, high-d, many clusters).
* ``test_r_lloyd`` -- Lloyd adapters (e.g. ``sklearn.lloyd``) must reproduce
  R's Lloyd labels where R reported no warning.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from hartigan_testkit import fit_checked, require
from hartigan_testkit.checks import fixed_point_violations, lloyd_violations
from hartigan_testkit.fixtures import load_case, load_manifest, oracle_cases

pytestmark = pytest.mark.hk_oracle

CASES = oracle_cases()


def _runs(algorithm: str) -> list[tuple[str, int]]:
    if not CASES:
        return []
    man = load_manifest()["cases"]
    return [
        (name, j)
        for name in CASES
        for j, r in enumerate(man[name]["runs"])
        if r["algorithm"] == algorithm
    ]


HW = _runs("Hartigan-Wong")
LLOYD = _runs("Lloyd")
_ids = [f"{c}-r{j}" for c, j in HW]

_ERROR_POLICY = [  # (substring of R's message, capability, value meaning "errors like R")
    ("empty cluster", "empty_init_cluster", "error"),
    ("must lie between 1 and nrow", "k_equals_n", "error"),
    ("not distinct", "duplicate_init_centers", "error"),
]


def _mismatch(a: np.ndarray, b: np.ndarray) -> str:
    bad = np.flatnonzero(a != b)
    return f"{len(bad)} of {len(a)} labels differ (first indices {bad[:10].tolist()})"


@pytest.mark.skipif(not HW, reason="R oracle fixtures not found")
@pytest.mark.parametrize(("case", "run_idx"), HW, ids=_ids)
def test_r_hartigan_wong(hk_adapter, case, run_idx):
    require(hk_adapter, "r_compatible")
    c = load_case(case)
    r = c.runs[run_idx]
    kw = dict(init_centers=c.init_centers, max_iter=r.iter_max, order="index")
    if r.error is not None:
        for needle, cap, val in _ERROR_POLICY:
            if needle in r.error:
                require(hk_adapter, **{cap: val})
                with pytest.raises(ValueError):
                    hk_adapter.fit(c.X, c.k, **kw)
                return
        pytest.fail(f"unclassified R error: {r.error}")
    if r.ifault == 4:
        require(hk_adapter, "r_compatible_qtran_cap")
    if c.k == 1:
        require(hk_adapter, "k1")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = fit_checked(hk_adapter, c.X, c.k, **kw)
    assert np.array_equal(res["labels"], r.labels), _mismatch(res["labels"], r.labels)
    scale = float(np.abs(c.X).max())
    np.testing.assert_allclose(res["centers"], r.centers, rtol=1e-9, atol=1e-12 * scale)
    assert res["inertia"] == pytest.approx(r.tot_withinss, rel=1e-9, abs=1e-12 * scale**2)
    if c.k > 1:  # k = 1: R silently runs MacQueen; iteration counts not comparable
        assert res["n_iter"] == r.expected_n_iter, f"R iter={r.iter} (ifault={r.ifault})"
        assert res["converged"] == r.converged, f"R ifault={r.ifault}, warnings={r.warnings}"


_FP = (
    [
        (c, j)
        for c, j in HW
        if load_manifest()["cases"][c]["runs"][j]["error"] is None
        and load_manifest()["cases"][c]["runs"][j]["iter_max"] >= 10
    ]
    if HW
    else []
)


@pytest.mark.skipif(not _FP, reason="R oracle fixtures not found")
@pytest.mark.parametrize("case", sorted({c for c, _ in _FP}))
def test_r_inputs_fixed_point(hk_adapter, case):
    require(hk_adapter, "exact")
    c = load_case(case)
    if c.k == 1:
        require(hk_adapter, "k1")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = fit_checked(hk_adapter, c.X, c.k, init_centers=c.init_centers, max_iter=300)
    if not res["converged"]:
        # legitimate only for a step cap of the algorithm itself (e.g. R's
        # quick-transfer cap on rounding-level near-duplicates), or -- on the
        # rounding-dominated near-duplicate inputs -- for adapters declaring
        # that they cycle on rounding-level transfers until max_iter
        # (capability may_cycle_on_near_duplicates; FLAVOURS.md D1: the
        # optimal-transfer stage alone, qt=0)
        cycling = (
            hk_adapter.capabilities.may_cycle_on_near_duplicates
            and "near_duplicates" in c.tags
            and res.get("stop_reason") == "max_iter"
        )
        if not cycling:
            assert res.get("stop_reason") not in (None, "converged", "max_iter"), res.get(
                "stop_reason"
            )
        pytest.skip(f"[hk-skip {hk_adapter.id} not-converged] {res.get('stop_reason')}")
    viol = fixed_point_violations(hk_adapter.capabilities, c.X, res["labels"], c.k)
    assert not viol.any(), f"{viol.sum()} samples have an improving transfer"
    assert not lloyd_violations(c.X, res["labels"], k=c.k).any()
    # Not a theorem (different local optima are possible): only report.
    hw = next(
        (
            r
            for r in c.runs
            if r.algorithm == "Hartigan-Wong" and r.error is None and r.iter_max >= 10
        ),
        None,
    )
    if hw is not None:
        rel = (res["inertia"] - hw.tot_withinss) / max(hw.tot_withinss, 1e-300)
        print(f"{case}: inertia relative to R Hartigan-Wong: {rel:+.3e}")


@pytest.mark.skipif(not LLOYD, reason="R oracle fixtures not found")
def test_r_lloyd(hk_adapter):
    """All R Lloyd runs without warnings (no empty cluster, no iteration cap)."""
    if hk_adapter.algorithm != "lloyd":
        pytest.skip(f"[hk-skip {hk_adapter.id} capability] algorithm=lloyd")
    bad, n = [], 0
    for case, j in LLOYD:
        c = load_case(case)
        r = c.runs[j]
        if r.error is not None or r.warnings or "near_duplicates" in c.tags:
            continue  # near-duplicates: rounding-dominated (GEMM vs direct distances)
        n += 1
        res = fit_checked(hk_adapter, c.X, c.k, init_centers=c.init_centers, max_iter=r.iter_max)
        if not np.array_equal(res["labels"], r.labels):
            bad.append(f"{case}: {_mismatch(res['labels'], r.labels)}")
    assert n > 0
    assert not bad, "\n".join(bad)
