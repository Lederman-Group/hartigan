# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Adapter contract: result structure, determinism, parameter validation."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from hartigan_testkit import ORDERS, Unsupported, fit_checked, require
from hartigan_testkit._testutil import init_kwargs, make_data
from hartigan_testkit.checks import centroids, sse

pytestmark = pytest.mark.hk_contract


def test_result_structure(hk_adapter):
    X = make_data(0, 120, 3)
    res = fit_checked(hk_adapter, X, 4, **init_kwargs(hk_adapter, X, 4, 0))
    assert res["labels"].shape == (120,)
    assert np.unique(res["labels"]).size == 4
    np.testing.assert_allclose(
        res["centers"], centroids(X, res["labels"], 4), rtol=1e-9, atol=1e-10
    )
    assert res["inertia"] == pytest.approx(sse(X, res["labels"], 4), rel=1e-9)


def test_labels_refer_to_initial_centres(hk_adapter):
    """Label j is the cluster seeded by initial centre j: permuting the initial
    centres permutes the labels."""
    require(hk_adapter, "init_centers", "deterministic")
    X = make_data(1, 150, 2)
    kw = init_kwargs(hk_adapter, X, 4, 3, prefer="centers")
    C = kw["init_centers"]
    perm = np.array([2, 0, 3, 1])
    r1 = fit_checked(hk_adapter, X, 4, init_centers=C)
    r2 = fit_checked(hk_adapter, X, 4, init_centers=C[perm])
    # cluster j of the second run was seeded by original centre perm[j]
    np.testing.assert_array_equal(perm[r2["labels"]], r1["labels"])


def test_unseeded_calls_repeat(hk_adapter):
    """A ``deterministic`` adapter maps ``random_state=None`` to a fixed seed:
    two unseeded fits (random initialisation, and through the estimator)
    agree."""
    require(hk_adapter, "deterministic", "random_init")
    X = make_data(4, 150, 3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r1 = fit_checked(hk_adapter, X, 4)
        r2 = fit_checked(hk_adapter, X, 4)
    np.testing.assert_array_equal(r1["labels"], r2["labels"])
    np.testing.assert_array_equal(r1["centers"], r2["centers"])
    for order in ("permutation", "reshuffle"):  # random visiting orders
        if order not in hk_adapter.capabilities.orders:
            continue
        kw = init_kwargs(hk_adapter, X, 4, 1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            o1 = fit_checked(hk_adapter, X, 4, order=order, **kw)
            o2 = fit_checked(hk_adapter, X, 4, order=order, **kw)
        np.testing.assert_array_equal(o1["labels"], o2["labels"], err_msg=order)
        assert o1["n_iter"] == o2["n_iter"], order
    if hk_adapter.capabilities.estimator:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            e1 = hk_adapter.make_estimator(n_clusters=4).fit(X)
            e2 = hk_adapter.make_estimator(n_clusters=4).fit(X)
        np.testing.assert_array_equal(e1.labels_, e2.labels_)
        np.testing.assert_array_equal(e1.cluster_centers_, e2.cluster_centers_)


@pytest.mark.parametrize("order", ORDERS)
def test_deterministic(hk_adapter, order):
    require(hk_adapter, "deterministic", orders=order)
    X = make_data(2, 200, 4)
    kw = init_kwargs(hk_adapter, X, 5, 1)
    r1 = fit_checked(hk_adapter, X, 5, order=order, random_state=7, **kw)
    r2 = fit_checked(hk_adapter, X, 5, order=order, random_state=7, **kw)
    np.testing.assert_array_equal(r1["labels"], r2["labels"])
    np.testing.assert_array_equal(r1["centers"], r2["centers"])
    assert r1["n_iter"] == r2["n_iter"]


def test_random_init(hk_adapter):
    require(hk_adapter, "random_init")
    X = make_data(3, 150, 3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = fit_checked(hk_adapter, X, 3, random_state=0)
    assert np.unique(res["labels"]).size == 3


def test_unknown_order_rejected(hk_adapter):
    X = make_data(4, 30, 2)
    with pytest.raises(ValueError, match="order"):
        hk_adapter.fit(X, 2, order="sideways", **init_kwargs(hk_adapter, X, 2, 0))


def test_unsupported_orders_raise_unsupported(hk_adapter):
    missing = [o for o in ORDERS if o not in hk_adapter.capabilities.orders]
    if not missing:
        pytest.skip("adapter supports every order")
    X = make_data(5, 30, 2)
    with pytest.raises(Unsupported):
        hk_adapter.fit(X, 2, order=missing[0], **init_kwargs(hk_adapter, X, 2, 0))


def test_init_centers_and_labels_exclusive(hk_adapter):
    X = make_data(6, 30, 2)
    with pytest.raises(ValueError):
        hk_adapter.fit(X, 2, init_centers=X[:2], init_labels=np.arange(30) % 2)


def test_versions_reported(hk_adapter):
    v = hk_adapter.versions()
    assert isinstance(v, dict)
    assert all(isinstance(a, str) and isinstance(b, str) for a, b in v.items())
