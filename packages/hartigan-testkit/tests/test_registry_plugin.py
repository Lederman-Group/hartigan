# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
import json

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


def test_report_counts_the_adapters_a_test_runs(pytester, tmp_path):
    """--hk-report counts a test for the adapters it runs: not for an
    unrelated parameter that merely contains an adapter id, and for both
    adapters of a pair."""
    pytester.makepyfile(
        test_counts="""
        import pytest
        def test_runs(hk_adapter):
            assert hk_adapter.id
        @pytest.mark.parametrize("name", ["reference.sequential", "x-reference.sequential"])
        def test_unrelated(name):
            assert name
        def test_pair(hk_adapter_pair):
            assert hk_adapter_pair is None or len(hk_adapter_pair) == 2
        """
    )
    path = tmp_path / "report.json"
    rec = pytester.inline_run(
        "--hk-impl", "reference.sequential", "-p", "no:cacheprovider", f"--hk-report={path}"
    )
    expected: dict[str, int] = {}
    for rep in rec.getreports("pytest_runtest_logreport"):
        if rep.when != "call":
            continue
        param = rep.nodeid.partition("[")[2].rstrip("]")
        if "::test_runs[" in rep.nodeid:
            ids = [param]
        elif "::test_pair[" in rep.nodeid and param != "no-pair":
            ids = param.split("~")
        else:
            ids = []
        for aid in ids:
            expected[aid] = expected.get(aid, 0) + 1
    assert expected.get("reference.sequential", 0) >= 1
    data = json.loads(path.read_text())
    counts = {aid: sum(c.values()) for aid, c in data["outcomes"].items()}
    assert counts == expected


def test_report_counts_each_adapter_once_and_describes_it(pytester, tmp_path):
    """A test with both an adapter and a pair counts each of its adapters
    once; the report describes every counted adapter (also a pair's peer
    that was not selected); a run without adapter results, or without the
    terminal plugin, replaces an earlier report."""
    pytester.makepyfile(
        test_both="""
        def test_both(hk_adapter, hk_adapter_pair):
            assert hk_adapter.id
        def test_plain():
            pass
        """
    )
    path = tmp_path / "report.json"
    args = ("--hk-impl", "reference.sequential", "-p", "no:cacheprovider", f"--hk-report={path}")
    rec = pytester.inline_run(*args)
    expected: dict[str, int] = {}
    for rep in rec.getreports("pytest_runtest_logreport"):
        if "::test_both[" not in rep.nodeid or not (rep.when == "call" or rep.outcome != "passed"):
            continue
        ids = set()
        for part in rep.nodeid.partition("[")[2].rstrip("]").split("-", 1):
            if part != "no-pair":
                ids.update(part.split("~"))
        for aid in ids:
            expected[aid] = expected.get(aid, 0) + 1
    assert expected.get("reference.sequential", 0) >= 1
    data = json.loads(path.read_text())
    counts = {aid: sum(c.values()) for aid, c in data["outcomes"].items()}
    assert counts == expected
    assert set(data["adapters"]) >= set(counts)
    assert all(data["adapters"][a]["package"] for a in counts)

    rec = pytester.inline_run(*args, "-k", "test_plain")
    rec.assertoutcome(passed=1)
    assert json.loads(path.read_text())["outcomes"] == {}

    path.write_text("{}")  # also without the terminal plugin
    rec = pytester.inline_run(*args, "-p", "no:terminal")
    assert json.loads(path.read_text())["outcomes"] == data["outcomes"]


def test_report_counts_setup_and_teardown_errors(pytester, tmp_path):
    """An error in a test's setup or teardown counts as ``error``, as in
    pytest's summary (a test whose teardown fails also counts its call
    outcome)."""
    pytester.makepyfile(
        test_err="""
        import pytest
        @pytest.fixture
        def broken_setup():
            raise RuntimeError("setup")
        @pytest.fixture
        def broken_teardown():
            yield
            raise RuntimeError("teardown")
        def test_setup(hk_adapter, broken_setup):
            pass
        def test_teardown(hk_adapter, broken_teardown):
            pass
        @pytest.mark.skip(reason="not here")
        def test_skipped(hk_adapter):
            pass
        """
    )
    path = tmp_path / "report.json"
    rec = pytester.inline_run(
        "--hk-impl", "reference.sequential", "-p", "no:cacheprovider", f"--hk-report={path}"
    )
    rec.assertoutcome(passed=1, skipped=1, failed=2)  # the two errors
    assert json.loads(path.read_text())["outcomes"] == {
        "reference.sequential": {
            "test_err.py:error": 2,
            "test_err.py:passed": 1,
            "test_err.py:skipped": 1,
        }
    }


def test_report_counts_profile_skips_for_the_adapters(pytester, tmp_path):
    """A test skipped by the profile (hk_nightly) is listed under the
    skips of its adapter, as in its outcomes (before, under "-", which is
    not an adapter)."""
    pytester.makepyfile(
        test_prof="""
        import pytest
        @pytest.mark.hk_nightly
        def test_nightly(hk_adapter):
            pass
        """
    )
    path = tmp_path / "report.json"
    rec = pytester.inline_run(
        "--hk-impl", "reference.sequential", "-p", "no:cacheprovider", f"--hk-report={path}"
    )
    rec.assertoutcome(skipped=1)
    data = json.loads(path.read_text())
    assert data["outcomes"] == {"reference.sequential": {"test_prof.py:skipped": 1}}
    assert data["skips"] == {
        "reference.sequential": {"profile: hk_nightly test (use --hk-profile nightly)": 1}
    }


def test_report_attributes_a_pair_skip_to_both_adapters(pytester, tmp_path):
    """A skip of a pair as a whole (``[hk-skip a~b ...]``) is listed under
    the skips of both adapters, as in their outcomes (before, under
    ``a~b``, which is not an adapter)."""
    pytester.makepyfile(
        demo_adapters="""
        from copy import copy
        from dataclasses import replace
        from hartigan_testkit.registry import get_adapter
        peers = []
        for aid, centres in (("demo.centers", True), ("demo.labels", False)):
            a = copy(get_adapter("reference.sequential"))
            a.id = aid
            caps = a.capabilities
            a.capabilities = replace(
                caps, sequential_class="demo", init_centers=centres, init_labels=not centres
            )
            peers.append(a)
        """,
        test_pairs="""
        import pytest
        def test_pair(hk_adapter_pair):
            a, b = hk_adapter_pair
            pytest.skip(f"[hk-skip {a.id}~{b.id} capability] no common explicit initialisation")
        """,
    )
    pytester.syspathinsert()
    path = tmp_path / "report.json"
    rec = pytester.inline_run(
        "--hk-impl", "demo_adapters:peers", "-p", "no:cacheprovider", f"--hk-report={path}"
    )
    rec.assertoutcome(skipped=1)
    data = json.loads(path.read_text())
    ids = {"demo.centers", "demo.labels"}
    assert data["outcomes"] == {aid: {"test_pairs.py:skipped": 1} for aid in ids}
    assert data["skips"] == {
        aid: {"capability: no common explicit initialisation": 1} for aid in ids
    }
    assert set(data["adapters"]) == ids


def test_report_after_a_failed_selection(pytester, tmp_path):
    """A failed adapter selection keeps the run's outcome (a collection
    error for a test with an adapter) and replaces an earlier report with
    one that records the error (before, a second error at the end of the
    run left the earlier report in place)."""
    pytester.makepyfile(
        test_used="""
        def test_used(hk_adapter):
            pass
        """,
        test_plain="""
        def test_plain():
            pass
        """,
    )
    path = tmp_path / "report.json"
    args = ("-p", "no:cacheprovider", f"--hk-report={path}")
    res = pytester.runpytest("--hk-impl", "reference.sequential", *args)
    assert res.ret == pytest.ExitCode.OK
    assert "error" not in json.loads(path.read_text())
    for files, ret in (((), pytest.ExitCode.INTERRUPTED), (("test_plain.py",), pytest.ExitCode.OK)):
        path.write_text('{"old": true}')
        res = pytester.runpytest("--hk-impl", "typo.sequential", *args, *files)
        assert res.ret == ret
        data = json.loads(path.read_text())
        assert "typo.sequential" in data["error"]
        assert data["outcomes"] == data["adapters"] == {} and "old" not in data
