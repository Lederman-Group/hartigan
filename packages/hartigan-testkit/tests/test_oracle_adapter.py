# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""How the run-only AS 136 adapters report results, with a stand-in for the
oracle runner (runs without the oracle builds)."""

import numpy as np
import pytest

from hartigan_testkit import validate_result
from hartigan_testkit.builtin_adapters import OracleHWAdapter
from hartigan_testkit.checks import centroids, sse
from hartigan_testkit.hw_variants import VARIANTS

X = np.array([[0.1, 1.0], [0.2, 1.3], [0.4, 0.7], [10.1, -2.0], [10.3, -2.2]])
LABELS = np.array([0, 0, 0, 1, 1])
MEANS = centroids(X, LABELS, 2)


class _Runner:
    """Stands in for the oracle runner: a fixed partition with its centres in
    the run's precision (a binary32 run reports single-precision centres)."""

    @staticmethod
    def run_as136(X, C0, max_iter, *, prec, **switches):
        C = MEANS.astype(np.float32) if prec == "f32" else MEANS.copy()
        return {"labels": LABELS.copy(), "centers": C, "niter": 2, "ifault": 0}


@pytest.mark.parametrize("v", VARIANTS, ids=[v["file"] for v in VARIANTS])
def test_results_are_float64_means_of_the_labels(v, monkeypatch):
    """Every switch combination reports the float64 means of its labels and
    the SSE about them; a binary32 run keeps the program's own centres in
    ``info["program_centers"]``."""
    assert not np.array_equal(MEANS.astype(np.float32), MEANS)  # the case matters
    a = OracleHWAdapter(v)
    monkeypatch.setattr(a, "_mod", lambda: _Runner)
    res = a.fit(X, 2, init_centers=X[[0, 3]], max_iter=10)
    validate_result(res, X.shape[0], 2, X.shape[1], max_iter=10)
    assert res["centers"].dtype == np.float64
    np.testing.assert_array_equal(res["centers"], MEANS)
    assert res["inertia"] == pytest.approx(sse(X, LABELS, 2), rel=1e-15)
    if v["prec"] == "f64":
        assert "program_centers" not in res["info"]
    else:
        np.testing.assert_array_equal(res["info"]["program_centers"], MEANS.astype(np.float32))
