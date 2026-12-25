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
    if "selected" not in st:
        spec = config.getoption("--hk-impl") or os.environ.get("HK_IMPL") or None
        st["selected"] = select_adapters(spec)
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


def _adapter_of(item_or_report: Any) -> str | None:
    """The adapter id inside the parameter part of a node id (longest match;
    ids may contain brackets and commas)."""
    last = getattr(item_or_report, "nodeid", "").split("::")[-1]
    if "[" not in last:
        return None
    params = last[last.index("[") + 1 : -1]
    best = None
    for aid in discover_adapters():
        if aid in params and (best is None or len(aid) > len(best)):
            best = aid
    return best


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    if report.when != "call" and not (report.when == "setup" and report.outcome != "passed"):
        return
    cfg = _CONFIG
    if cfg is None or _KEY not in cfg.stash:
        return
    st = cfg.stash[_KEY]
    aid = _adapter_of(report)
    if aid is None:
        return
    outcome = report.outcome
    if hasattr(report, "wasxfail"):
        outcome = "xfailed" if report.skipped else "xpassed"
    mod = report.nodeid.split("::")[0].rsplit("/", 1)[-1]
    st["outcomes"][aid][(mod, outcome)] += 1
    if report.skipped and isinstance(report.longrepr, tuple):
        msg = str(report.longrepr[2])
        msg = msg.removeprefix("Skipped: ")
        m = _SKIP_RE.search(msg)
        if m:
            st["skips"][m.group("adapter")][f"{m.group('kind')}: {m.group('what')}"] += 1
        else:
            st["skips"][aid][msg[:100]] += 1


def pytest_terminal_summary(terminalreporter: Any, exitstatus: int, config: pytest.Config) -> None:
    st = config.stash.get(_KEY, None)
    if not st or not st["outcomes"]:
        return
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
    path = config.getoption("--hk-report")
    if path:
        data = {
            "outcomes": {
                a: {f"{m}:{o}": n for (m, o), n in c.items()} for a, c in st["outcomes"].items()
            },
            "skips": {a: dict(c) for a, c in st["skips"].items()},
            "adapters": {
                a.id: {
                    "package": a.package,
                    "algorithm": a.algorithm,
                    "versions": _safe_versions(a),
                }
                for a in selected_adapters(config)
            },
        }
        with open(path, "w") as fh:
            json.dump(data, fh, indent=1, sort_keys=True)


def _safe_versions(a: Adapter) -> dict[str, str]:
    try:
        return a.versions()
    except Exception as exc:
        return {"error": str(exc)}
