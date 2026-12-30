# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""pytest plugin (auto-loaded through the ``pytest11`` entry point).

Options
-------
``--hk-impl SPEC``        adapters to test (repeatable / comma separated; ids,
                          globs, ``default``, or ``module:attr``); falls back to
                          ``$HK_IMPL``, then ``default``.
``--hk-list-adapters``    print the discovered adapters and their capability
                          matrix, then exit.
``--hk-fixtures-dir DIR`` location of the R oracle fixtures.
``--hk-report FILE``      write per-adapter pass/fail/skip counts (JSON).

Fixtures / parametrisation
--------------------------
* a test requesting ``hk_adapter`` runs once per selected adapter (test id =
  adapter id);
* ``hk_adapter_pair`` runs once per pair of adapters sharing a
  ``sequential_class`` (at least one of them selected).

Use :func:`hartigan_testkit.require` inside tests to skip on missing
capabilities; the terminal summary lists those skips per adapter.

Run the conformance suite with::

    pytest --pyargs hartigan_testkit.tests --hk-impl 'hartigan.*'
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from itertools import combinations
from typing import Any

import pytest

from .adapter import Adapter
from .registry import discover_adapters, load_errors, select_adapters

_SKIP_RE = re.compile(r"\[hk-skip (?P<adapter>\S+) (?P<kind>[\w-]+)\] (?P<what>.*)")
_KEY = pytest.StashKey[dict]()
_CONFIG: pytest.Config | None = None


#: Test layers.  Every conformance module carries
#: exactly one layer marker; new layers are added here and as a module
#: ``hartigan_testkit/tests/test_<layer>.py`` -- no other change needed.
LAYERS = {
    "hk_contract": "adapter contract / result structure",
    "hk_oracle": "R oracle fixture tests (layer 1)",
    "hk_cross": "cross-implementation / differential agreement (layer 2)",
    "hk_property": "property-based (hypothesis) tests (layer 3)",
    "hk_metamorphic": "metamorphic invariances (layer 4)",
    "hk_pathology": "edge cases and pathological inputs (layer 5)",
    "hk_numerical": "numerical stress (layer 6)",
    "hk_determinism": "determinism and concurrency (layer 7)",
    "hk_sklearn_port": "tests ported from scikit-learn's test_k_means.py",
    "hk_quality": "statistical quality regression",
}
#: ``hk_nightly`` tests (long Hypothesis runs, huge inputs, ...) only run with
#: ``--hk-profile nightly``; the PR profile is the default.
PROFILES = ("pr", "nightly")
HYPOTHESIS_PROFILE = {"pr": "hk-ci", "nightly": "hk-thorough"}


def pytest_addoption(parser: pytest.Parser) -> None:
    g = parser.getgroup("hartigan-testkit")
    g.addoption(
        "--hk-profile",
        default=None,
        choices=PROFILES,
        help="pr (default; fast layers) or nightly (adds hk_nightly tests, "
        "longer hypothesis runs); also $HK_PROFILE",
    )
    g.addoption(
        "--hk-impl",
        action="append",
        default=None,
        metavar="SPEC",
        help="adapters to test: ids, globs, 'default', or module:attr (comma separated)",
    )
    g.addoption(
        "--hk-list-adapters",
        action="store_true",
        default=False,
        help="list discovered hartigan-testkit adapters with capabilities and exit",
    )
    g.addoption(
        "--hk-fixtures-dir",
        default=None,
        metavar="DIR",
        help="directory of the R oracle fixtures (contains manifest.json)",
    )
    g.addoption(
        "--hk-report", default=None, metavar="FILE", help="write per-adapter outcome counts as JSON"
    )


def pytest_configure(config: pytest.Config) -> None:
    for name, doc in LAYERS.items():
        config.addinivalue_line("markers", f"{name}: {doc}")
    config.addinivalue_line("markers", "hk_nightly: long-running; only with --hk-profile nightly")
    profile = config.getoption("--hk-profile") or os.environ.get("HK_PROFILE") or "pr"
    if profile not in PROFILES:
        raise pytest.UsageError(f"unknown hartigan-testkit profile {profile!r}")
    config.option.hk_profile = profile
    os.environ.setdefault("HK_HYPOTHESIS_PROFILE", HYPOTHESIS_PROFILE[profile])
    d = config.getoption("--hk-fixtures-dir")
    if d:
        os.environ["HARTIGAN_TESTKIT_FIXTURES"] = str(d)
    global _CONFIG
    _CONFIG = config
    config.stash[_KEY] = {"outcomes": defaultdict(Counter), "skips": defaultdict(Counter)}


def pytest_cmdline_main(config: pytest.Config) -> int | None:
    if not config.getoption("--hk-list-adapters"):
        return None
    reg = discover_adapters()
    print(f"hartigan-testkit adapters ({len(reg)}):")
    for a in reg.values():
        ok, why = a.available()
        flag = "default" if a.default_selected else "on request"
        print(
            f"\n  {a.id:28s} [{a.algorithm}; {a.package}; {flag}]"
            f"{'' if ok else '  UNAVAILABLE: ' + why}"
        )
        if a.description:
            print(f"      {a.description}")
        caps = a.capabilities.as_dict()
        for key, val in caps.items():
            print(f"      {key:24s} {val}")
    for ep, err in load_errors().items():
        print(f"\n  entry point {ep!r} FAILED: {err}")
    return 0


def selected_adapters(config: pytest.Config) -> list[Adapter]:
    st = config.stash[_KEY]
    if "selection_error" in st:  # not retried (e.g. an adapter's import)
        raise st["selection_error"]
    if "selected" not in st:
        spec = config.getoption("--hk-impl") or os.environ.get("HK_IMPL") or None
        try:
            st["selected"] = select_adapters(spec)
        except Exception as exc:
            st["selection_error"] = exc
            raise
    return st["selected"]


def _pairs(config: pytest.Config) -> list[tuple[Adapter, Adapter]]:
    sel = selected_adapters(config)
    pool = {a.id: a for a in sel}
    for a in discover_adapters().values():
        if a.default_selected:
            pool.setdefault(a.id, a)
    sel_ids = {a.id for a in sel}
    out = []
    for a, b in combinations(sorted(pool.values(), key=lambda x: x.id), 2):
        ca, cb = a.capabilities.sequential_class, b.capabilities.sequential_class
        if ca is not None and ca == cb and (a.id in sel_ids or b.id in sel_ids):
            out.append((a, b))
    return out


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.option.hk_profile == "nightly":
        return
    skip = pytest.mark.skip(reason="[hk-skip - profile] hk_nightly test (use --hk-profile nightly)")
    for item in items:
        if item.get_closest_marker("hk_nightly") is not None:
            item.add_marker(skip)


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "hk_adapter" in metafunc.fixturenames:
        adapters = selected_adapters(metafunc.config)
        metafunc.parametrize("hk_adapter", adapters, ids=[a.id for a in adapters])
    if "hk_adapter_pair" in metafunc.fixturenames:
        pairs = _pairs(metafunc.config)
        if pairs:
            metafunc.parametrize("hk_adapter_pair", pairs, ids=[f"{a.id}~{b.id}" for a, b in pairs])
        else:
            metafunc.parametrize("hk_adapter_pair", [None], ids=["no-pair"])


@pytest.fixture(autouse=True)
def _hk_availability(request: pytest.FixtureRequest) -> None:
    cs = getattr(request.node, "callspec", None)
    if cs is None:
        return
    cands = []
    if "hk_adapter" in cs.params:
        cands.append(cs.params["hk_adapter"])
    pair = cs.params.get("hk_adapter_pair")
    if "hk_adapter_pair" in cs.params:
        if pair is None:
            pytest.skip("[hk-skip - pair] no two selected adapters share a sequential_class")
        cands.extend(pair)
    for a in cands:
        ok, why = a.available()
        if not ok:
            pytest.skip(f"[hk-skip {a.id} unavailable] {why}")


def _adapter_ids(item: pytest.Item) -> list[str]:
    """The adapters a test runs, each once: its ``hk_adapter`` parameter
    and both members of its ``hk_adapter_pair`` parameter (none for other
    tests)."""
    cs = getattr(item, "callspec", None)
    if cs is None:
        return []
    ids = []
    if cs.params.get("hk_adapter") is not None:
        ids.append(cs.params["hk_adapter"].id)
    if cs.params.get("hk_adapter_pair") is not None:
        ids.extend(a.id for a in cs.params["hk_adapter_pair"])
    return list(dict.fromkeys(ids))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: Any) -> Any:
    outcome = yield
    # carried by the report (pytest-xdist sends it to the controller)
    outcome.get_result().hk_adapters = _adapter_ids(item)


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """Counts a test's call outcome, a skip (or xfail) in its setup, and an
    error in its setup or teardown as ``error`` (as pytest's summary: a test
    whose teardown fails also counts its call outcome)."""
    error = report.when in ("setup", "teardown") and report.failed
    if not (report.when == "call" or error or (report.when == "setup" and report.skipped)):
        return
    cfg = _CONFIG
    if cfg is None or _KEY not in cfg.stash:
        return
    st = cfg.stash[_KEY]
    aids = getattr(report, "hk_adapters", None)
    if not aids:
        return
    outcome = "error" if error else report.outcome
    if hasattr(report, "wasxfail"):
        outcome = "xfailed" if report.skipped else "xpassed"
    mod = report.nodeid.split("::")[0].rsplit("/", 1)[-1]
    for aid in aids:  # a pair test counts for both of its adapters
        st["outcomes"][aid][(mod, outcome)] += 1
    if report.skipped and isinstance(report.longrepr, tuple):
        msg = str(report.longrepr[2])
        msg = msg.removeprefix("Skipped: ")
        m = _SKIP_RE.search(msg)
        if m:  # "-": not about one adapter (e.g. the profile): the test's adapters;
            named = m.group("adapter")  # "a~b": both adapters of a pair
            for aid in aids if named == "-" else named.split("~"):
                st["skips"][aid][f"{m.group('kind')}: {m.group('what')}"] += 1
        else:
            for aid in aids:
                st["skips"][aid][msg[:100]] += 1


def pytest_terminal_summary(terminalreporter: Any, exitstatus: int, config: pytest.Config) -> None:
    st = config.stash.get(_KEY, None)
    if st is None:
        return
    if st["outcomes"]:
        tr = terminalreporter
        tr.section("hartigan-testkit summary")
        for aid in sorted(st["outcomes"]):
            tot: Counter = Counter()
            for (_, oc), n in st["outcomes"][aid].items():
                tot[oc] += n
            tr.write_line(f"{aid}: " + ", ".join(f"{n} {oc}" for oc, n in sorted(tot.items())))
        if any(st["skips"].values()):
            tr.write_line("")
            tr.write_line("skips by adapter (capability / reason: count):")
            for aid in sorted(st["skips"]):
                for why, n in st["skips"][aid].most_common():
                    tr.write_line(f"  {aid}: {why}: {n}")


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """``--hk-report``: written for every run (also one without adapter
    results, or without the terminal plugin), by the controller only under
    pytest-xdist."""
    config = session.config
    st = config.stash.get(_KEY, None)
    path = config.getoption("--hk-report")
    if st is not None and path and not hasattr(config, "workerinput"):
        _write_report(path, config, st)


def _write_report(path: str, config: pytest.Config, st: dict) -> None:
    """The ``--hk-report`` JSON: outcome and skip counts by adapter, and the
    package, algorithm and versions of every selected or counted adapter
    (a pair test also counts for a peer that was not selected).  A failed
    adapter selection is recorded under ``error``; the run reports it."""
    error = None
    try:
        adapters = {a.id: a for a in selected_adapters(config)}
    except Exception as exc:
        adapters, error = {}, f"adapter selection failed: {exc}"
    if any(aid not in adapters for aid in st["outcomes"]):
        reg = discover_adapters()
        for aid in st["outcomes"]:
            if aid not in adapters and aid in reg:
                adapters[aid] = reg[aid]
    data = {
        "outcomes": {
            a: {f"{m}:{o}": n for (m, o), n in c.items()} for a, c in st["outcomes"].items()
        },
        "skips": {a: dict(c) for a, c in st["skips"].items()},
        "adapters": {
            aid: {
                "package": a.package,
                "algorithm": a.algorithm,
                "versions": _safe_versions(a),
            }
            for aid, a in adapters.items()
        },
    }
    if error is not None:
        data["error"] = error
    with open(path, "w") as fh:
        json.dump(data, fh, indent=1, sort_keys=True)


def _safe_versions(a: Adapter) -> dict[str, str]:
    try:
        return a.versions()
    except Exception as exc:
        return {"error": str(exc)}
