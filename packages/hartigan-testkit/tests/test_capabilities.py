# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Capability defaults that gate test relaxations."""

from hartigan_testkit.adapter import Capabilities


def test_near_duplicate_cycling_exemption_is_opt_in():
    assert Capabilities().may_cycle_on_near_duplicates is False


def test_only_optimal_transfer_only_variants_declare_it():
    from hartigan_testkit.registry import discover_adapters

    adapters = discover_adapters().values()
    declared = [a.id for a in adapters if a.capabilities.may_cycle_on_near_duplicates]
    assert all("qt=0" in i for i in declared), declared


def test_hartigan_wong_variants_declare_their_documented_guarantees():
    """FLAVOURS.md: Burkardt's live-set test can converge at a partition that
    is not a Hartigan fixed point (D3); binary32 decisions are not exact and
    can merge near-duplicate initial centres (D1).  Every adapter of a switch
    combination, the run-only oracle builds included, declares ``exact`` and
    ``monotone`` accordingly (no more, so that no test fails on documented
    behaviour; no less, so that no general test is skipped needlessly)."""
    from hartigan_testkit.hw_variants import VARIANTS, variant_key
    from hartigan_testkit.registry import discover_adapters

    variants = {variant_key(v): v for v in VARIANTS}
    adapters = [a for a in discover_adapters().values() if a.capabilities.hw_variants]
    assert sum(a.id.startswith("oracle.hw[") for a in adapters) == len(VARIANTS)
    for a in adapters:
        for key in a.capabilities.hw_variants:
            v = variants[key]
            f64 = v["prec"] == "f64"
            assert a.capabilities.exact == (f64 and v["live"] != "burkardt"), (a.id, key)
            assert a.capabilities.monotone == f64, (a.id, key)
