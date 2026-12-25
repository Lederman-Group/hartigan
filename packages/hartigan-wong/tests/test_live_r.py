# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Live comparison with R (skipped when no ``Rscript`` with ``jsonlite`` is found): a
fresh random battery, every field bit for bit (``r_batch.compare``).  A
larger battery: ``benchmarks/r_battery.py``."""

from __future__ import annotations

import os

import numpy as np
import pytest

from conftest import live_rscript
from r_batch import compare, random_problem, run_r_batch

RSCRIPT = live_rscript()
pytestmark = [
    pytest.mark.live_r,
    pytest.mark.skipif(
        RSCRIPT is None, reason="Rscript with jsonlite not available (set HK_RSCRIPT)"
    ),
]


def _check(problems):
    outs = run_r_batch(RSCRIPT, problems, tmpdir=os.environ.get("TMPDIR"))
    bad = []
    for i, (p, r) in enumerate(zip(problems, outs, strict=True)):
        diffs = compare(p, r)
        if diffs:
            bad.append(
                f"problem {i} ({p['kind']}, X {p['X'].shape}, k={len(p['centers'])}, "
                f"iter_max={p['iter_max']}): {diffs}"
            )
    assert not bad, "\n".join(bad)


def test_random_battery_small():
    rng = np.random.default_rng(20261212)
    _check([random_problem(rng) for _ in range(60)])


def test_random_battery_high_dimensional():
    """d >= 64: the certified fast distances against live R."""
    rng = np.random.default_rng(20261213)
    _check([random_problem(rng, "highd") for _ in range(12)])


def test_wrapper_cases():
    X = np.array([[0.0, 1.0], [1.0, 0.0], [3.0, 3.0], [4.0, 4.0], [10.0, 0.0]])
    probs = [
        {"X": X, "centers": X[[0, 0, 2]], "iter_max": 10, "kind": "dup centres"},
        {"X": X, "centers": X.copy(), "iter_max": 10, "kind": "k = m"},
        {
            "X": X,
            "centers": np.array([[0.0, 0.5], [99.0, 99.0]]),
            "iter_max": 10,
            "kind": "empty cluster",
        },
        {"X": X, "centers": X[[2]], "iter_max": 10, "kind": "k = 1"},
        {"X": X, "centers": X[[0, 4]], "iter_max": 1, "kind": "iter.max 1"},
    ]
    _check(probs)


def test_quick_transfer_cap_live():
    from test_switch_matrix import CYCLING_X

    _check([{"X": CYCLING_X, "centers": CYCLING_X[:3], "iter_max": 10, "kind": "cycling"}])
