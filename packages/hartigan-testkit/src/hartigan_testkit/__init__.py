# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""hartigan-testkit: implementation-agnostic conformance tests for Hartigan-type
k-means implementations (adapters, R oracle fixtures, ported scikit-learn
KMeans tests, property tests) and a shared benchmark harness.

Quick use::

    pytest --pyargs hartigan_testkit.tests --hk-impl 'hartigan.*'
    pytest --hk-list-adapters
"""

from __future__ import annotations

from typing import Any

from . import checks, datasets
from .adapter import ORDERS, Adapter, Capabilities, FitResult, Unsupported, validate_result
from .registry import ENTRY_POINT_GROUP, discover_adapters, get_adapter, select_adapters

__version__ = "0.1.0a1"

__all__ = [
    "ENTRY_POINT_GROUP",
    "ORDERS",
    "Adapter",
    "Capabilities",
    "FitResult",
    "Unsupported",
    "__version__",
    "checks",
    "datasets",
    "discover_adapters",
    "fit_checked",
    "get_adapter",
    "require",
    "select_adapters",
    "validate_result",
]


def require(adapter: Adapter, *caps: str, **values: Any) -> None:
    """Skip the current test unless ``adapter`` has every boolean capability in
    ``caps`` and every capability ``name == value`` in ``values``.  The skip
    reason has the machine-readable form ``[hk-skip <id> capability] <name>``,
    aggregated in the plugin's terminal summary."""
    import pytest

    c = adapter.capabilities
    for name in caps:
        if not hasattr(c, name):
            raise AttributeError(f"unknown capability {name!r}")
        if not getattr(c, name):
            pytest.skip(f"[hk-skip {adapter.id} capability] {name}")
    for name, val in values.items():
        have = getattr(c, name)
        ok = val in have if isinstance(have, (tuple, frozenset, set)) else have == val
        if not ok:
            pytest.skip(f"[hk-skip {adapter.id} capability] {name}={val!r} (has {have!r})")


def require_feature(adapter: Adapter, *features: str) -> None:
    """Skip unless the adapter's estimator supports all ``features``."""
    import pytest

    require(adapter, "estimator")
    missing = [f for f in features if f not in adapter.capabilities.estimator_features]
    if missing:
        pytest.skip(f"[hk-skip {adapter.id} capability] estimator feature {', '.join(missing)}")


def fit_checked(adapter: Adapter, X: Any, k: int, **kw: Any) -> FitResult:
    """``adapter.fit`` + structural validation; ``Unsupported`` becomes a skip."""
    import numpy as np
    import pytest

    try:
        res = adapter.fit(X, k, **kw)
    except Unsupported as exc:
        pytest.skip(f"[hk-skip {adapter.id} unsupported] {exc}")
    shape = np.shape(X)
    return validate_result(
        res, shape[0], k, shape[1], kw.get("max_iter", 300), adapter.capabilities.n_iter_le_max_iter
    )
