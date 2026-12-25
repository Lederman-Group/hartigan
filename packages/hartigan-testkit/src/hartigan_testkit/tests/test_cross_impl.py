# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Cross-implementation agreement.

Adapters that declare the same ``sequential_class`` promise identical
decisions for ``order="index"`` from the same initial partition, so their
labels must agree exactly on generic data (no near-ties: the generated data
are continuous Gaussian mixtures).  Pairs are formed among the selected
adapters plus all default adapters (e.g. ``reference.sequential``), so testing a
single implementation still compares it against the reference.

Iteration counts are compared with a tolerance of one sweep: implementations
may legitimately spend one extra quiet sweep after an exact recomputation of
the centroids (documented in the README).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from hartigan_testkit import fit_checked
from hartigan_testkit.datasets import gaussian_mixture, init_centers_from_rows

pytestmark = pytest.mark.hk_cross

PROBLEMS = [  # (n, d, k, center_scale, seed)
    (60, 2, 3, 2.0, 0),
    (200, 3, 5, 1.0, 1),
    (300, 8, 6, 0.7, 2),
    (400, 20, 10, 0.5, 3),
    (250, 64, 4, 0.2, 4),
    (500, 2, 12, 3.0, 5),
]


def _init(a, b, X, k, seed):
    ca, cb = a.capabilities, b.capabilities
    if ca.init_labels and cb.init_labels:
        rng = np.random.default_rng(seed)
        return {"init_labels": (rng.permutation(len(X)) % k).astype(np.int64)}
    if ca.init_centers and cb.init_centers:
        return {"init_centers": init_centers_from_rows(X, k, seed)[0]}
    pytest.skip(f"[hk-skip {a.id}~{b.id} capability] no common explicit initialisation")


@pytest.mark.parametrize("prob", PROBLEMS, ids=[f"n{p[0]}-d{p[1]}-k{p[2]}" for p in PROBLEMS])
@pytest.mark.parametrize("init_seed", [0, 1])
def test_same_order_same_labels(hk_adapter_pair, prob, init_seed):
    a, b = hk_adapter_pair
    n, d, k, cs, seed = prob
    X, _ = gaussian_mixture(n, d, k, center_scale=cs, seed=seed)
    kw = _init(a, b, X, k, init_seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ra = fit_checked(a, X, k, order="index", max_iter=1000, **kw)
        rb = fit_checked(b, X, k, order="index", max_iter=1000, **kw)
    diff = np.flatnonzero(ra["labels"] != rb["labels"])
    assert diff.size == 0, f"{diff.size} labels differ between {a.id} and {b.id}"
    assert abs(ra["n_iter"] - rb["n_iter"]) <= 1, (ra["n_iter"], rb["n_iter"])
    assert ra["converged"] == rb["converged"]
    np.testing.assert_allclose(ra["centers"], rb["centers"], rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("init_seed", [0, 1, 2])
def test_same_order_same_labels_from_centres(hk_adapter_pair, init_seed):
    """The same comparison through the ``init_centers`` path (as R uses)."""
    a, b = hk_adapter_pair
    if not (a.capabilities.init_centers and b.capabilities.init_centers):
        pytest.skip(f"[hk-skip {a.id}~{b.id} capability] init_centers")
    X, _ = gaussian_mixture(400, 5, 6, center_scale=1.0, seed=10 + init_seed)
    C = init_centers_from_rows(X, 6, init_seed)[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ra = fit_checked(a, X, 6, init_centers=C, order="index", max_iter=1000)
        rb = fit_checked(b, X, 6, init_centers=C, order="index", max_iter=1000)
    np.testing.assert_array_equal(ra["labels"], rb["labels"])
