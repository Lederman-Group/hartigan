# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
import pytest

from hartigan_testkit import ORDERS, Unsupported, discover_adapters, select_adapters
from hartigan_testkit.builtin_adapters import ReferenceSequentialAdapter

pytest_plugins = ["pytester"]


def test_builtin_adapters_discovered():
    reg = discover_adapters()
    assert {"reference.sequential", "sklearn.lloyd", "r.hartigan_wong"} <= set(reg)


def test_select_patterns():
    assert [a.id for a in select_adapters("reference.sequential")] == ["reference.sequential"]
    ids = {a.id for a in select_adapters("default")}
    assert "reference.sequential" in ids and "sklearn.lloyd" not in ids
    assert {a.id for a in select_adapters("r.*")} >= {"r.hartigan_wong", "r.lloyd"}
    got = select_adapters("hartigan_testkit.builtin_adapters:ReferenceSequentialAdapter")
    assert got[0].id == "reference.sequential"
    with pytest.raises(ValueError, match="unknown adapter"):
        select_adapters("nope")
    with pytest.raises(ValueError, match="matches no adapter"):
        select_adapters("nope.*")


def test_adapter_rejects_unsupported():
    a = ReferenceSequentialAdapter()
    import numpy as np

    X = np.random.default_rng(0).normal(size=(10, 2))
    with pytest.raises(Unsupported):
        a.fit(X, 2, n_threads=2)
    with pytest.raises(ValueError):
        a.fit(X, 2, order="bogus")
    assert set(a.capabilities.orders) == set(ORDERS)


def test_plugin_parametrises_and_summarises(pytester):
    pytester.makepyfile(
        """
        from hartigan_testkit import require
        def test_a(hk_adapter):
            require(hk_adapter, "sparse")
        def test_b(hk_adapter):
            assert hk_adapter.id
        """
    )
    res = pytester.runpytest("--hk-impl", "reference.sequential", "-p", "no:cacheprovider")
    res.assert_outcomes(passed=1, skipped=1)
    res.stdout.fnmatch_lines(
        ["*hartigan-testkit summary*", "*reference.sequential: capability: sparse: 1*"]
    )


def test_list_adapters(pytester):
    res = pytester.runpytest("--hk-list-adapters")
    assert res.ret == 0
    res.stdout.fnmatch_lines(["*reference.sequential*"])
