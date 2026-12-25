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
