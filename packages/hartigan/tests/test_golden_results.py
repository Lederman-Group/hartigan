# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Golden results: ``labels_`` (hash), ``n_iter_``, ``inertia_`` (bit for
bit), ``stop_reason`` and ``hartigan_stable_`` of ``HartiganKMeans`` on
small fixed problems (``tests/data/make_golden_results.py``).  Any change of
a result must be deliberate."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parent / "data"
SCRIPT = DATA / "make_golden_results.py"
HOW = (
    "If the change is deliberate, regenerate the file with "
    "`python tests/data/make_golden_results.py --update` and add an entry under "
    '"Changes that affect results" in CHANGELOG.md.'
)


def _load():
    spec = importlib.util.spec_from_file_location("make_golden_results", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


golden = _load() if SCRIPT.is_file() else None
pytestmark = pytest.mark.skipif(
    golden is None or not golden.GOLDEN.is_file(), reason="golden results not available"
)
CASES = [] if golden is None else golden.CASES


def test_cases_match_the_file():
    assert sorted(golden.load()) == sorted(c["id"] for c in CASES), HOW


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden_result(case):
    if str(case["params"].get("algorithm", "")).startswith("hartigan-wong"):
        # the presets choose among restarts by R's tot.withinss, summed in the
        # C long double of the build (hartigan-wong README, "Platforms"); the
        # file was recorded with the x87 format (64-bit significand)
        from hartigan_wong import engine

        if engine.long_double_digits() != 64:
            pytest.skip("recorded with a 64-bit long double significand")
    expected = golden.load().get(case["id"])
    got = golden.result(case)
    assert got == expected, f"results of case {case['id']!r} changed: {expected} -> {got}. {HOW}"
