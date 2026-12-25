# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Golden tests: every switch combination vs the flavour fixtures
(``fixtures/hw_flavours``: the published 1979 program with the switches of
``FLAVOURS.md``, run as an oracle), on all R-fixture inputs and the minimal
difference inputs.  Labels, iteration index, fault code and the final
centres must be identical (bit for bit, binary64 and binary32)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from hartigan_wong import FLAVOURS, Flavour, HartiganWongError, kmeans_hw

from conftest import HAVE_FIXTURES, needs_fixtures

pytestmark = needs_fixtures


def _variants():
    if not HAVE_FIXTURES:
        return []
    from hartigan_testkit.hw_variants import VARIANTS, variant_key

    return [variant_key(v) for v in VARIANTS]


def flavour_for(key: str) -> Flavour:
    kv = dict(p.split("=") for p in key.split(","))
    return Flavour(
        name=f"hw[{key}]",
        quick_transfer=kv["qt"] == "1",
        live_sets=kv["live"],
        qtran_cap="r" if kv["cap"] == "r" else None,
        precision="float64" if kv["prec"] == "f64" else "float32",
        wrapper="fortran",
    )


@pytest.mark.parametrize("key", _variants())
def test_flavour_fixtures(key):
    from hartigan_testkit.fixtures import hw_flavour_cases, load_hw_case

    fl = flavour_for(key)
    n_runs = 0
    for name in hw_flavour_cases():
        c = load_hw_case(name)
        for r in c.runs:
            if r.variant != key:
                continue
            n_runs += 1
            ctx = f"{name}/iter_max={r.iter_max}"
            if r.ifault in (1, 3):
                with pytest.raises(HartiganWongError) as exc:
                    kmeans_hw(c.X, c.init_centers, r.iter_max, flavour=fl)
                assert exc.value.ifault == r.ifault, ctx
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = kmeans_hw(c.X, c.init_centers, r.iter_max, flavour=fl)
            # ifault 5 = the oracle's safety stop after 1000 m quick-transfer
            # steps; the flavour's default safety limit is the same
            assert res.ifault == r.ifault, ctx
            assert res.iter == r.niter, ctx
            np.testing.assert_array_equal(res.cluster, r.labels, err_msg=ctx)
            np.testing.assert_array_equal(
                res.centers, r.centers.astype(res.centers.dtype), err_msg=ctx
            )
            assert res.centers.dtype == (np.float32 if "f32" in key else np.float64)
    assert n_runs >= 50


def test_named_flavours_map_to_fixture_keys():
    assert FLAVOURS["r"].variant_key() == "qt=1,live=exact,cap=r,prec=f64"
    assert FLAVOURS["1979"].variant_key() == "qt=1,live=exact,cap=none,prec=f64"
    assert FLAVOURS["1979-f32"].variant_key() == "qt=1,live=exact,cap=none,prec=f32"
    assert FLAVOURS["burkardt"].variant_key() == "qt=1,live=burkardt,cap=none,prec=f64"


@pytest.mark.parametrize("name", ["1979", "1979-f32", "burkardt"])
def test_named_flavours_on_fixtures(name):
    """The named presets reproduce their fixture runs (through the name)."""
    from hartigan_testkit.fixtures import hw_flavour_cases, load_hw_case

    key = FLAVOURS[name].variant_key()
    for case in hw_flavour_cases():
        c = load_hw_case(case)
        for r in c.runs:
            if r.variant != key or r.ifault in (1, 3):
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = kmeans_hw(c.X, c.init_centers, r.iter_max, flavour=name)
            assert (res.ifault, res.iter) == (r.ifault, r.niter), case
            np.testing.assert_array_equal(res.cluster, r.labels)


def test_pristine_burkardt_faults():
    """Unmodified Burkardt build (where it terminated): same fault code as
    the Burkardt flavour."""
    from hartigan_testkit.fixtures import hw_flavour_cases, load_hw_case

    n = 0
    for case in hw_flavour_cases():
        c = load_hw_case(case)
        for e in c.extra:
            if e["variant"] != "pristine_burkardt" or e.get("timed_out"):
                continue
            n += 1
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = kmeans_hw(c.X, c.init_centers, e["iter_max"], flavour="burkardt")
                fault = res.ifault
            except HartiganWongError as exc:
                fault = exc.ifault
            assert fault == e["ifault"], case
    assert n > 40


def test_success_ifault_normalised():
    """D9: the published program returns IFAULT = 3 on success; this package
    reports 0 (documented)."""
    from hartigan_testkit.fixtures import load_hw_case

    c = load_hw_case("min_success_ifault")
    for r in c.runs:
        if r.variant == "qt=1,live=exact,cap=none,prec=f32":
            res = kmeans_hw(c.X, c.init_centers, r.iter_max, flavour="1979-f32")
            assert res.ifault == 0 == r.ifault
