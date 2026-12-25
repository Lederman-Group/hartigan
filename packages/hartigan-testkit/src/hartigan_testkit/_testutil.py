# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Helpers shared by the conformance test modules."""

from __future__ import annotations

from typing import Any

import numpy as np

from .adapter import Adapter
from .datasets import init_centers_from_rows


def make_data(seed: int, n: int, d: int, kind: str = "gauss") -> np.ndarray:
    """Small datasets of different flavours: ``gauss`` (generic positions),
    ``int`` (small integers: many exact ties and duplicates), ``dups``
    (Gaussian rows repeated)."""
    rng = np.random.default_rng(seed)
    if kind == "gauss":
        k0 = int(rng.integers(1, 6))
        means = rng.normal(scale=rng.uniform(0.5, 4.0), size=(k0, d))
        return means[rng.integers(0, k0, n)] + rng.normal(size=(n, d))
    if kind == "int":
        return rng.integers(0, 4, size=(n, d)).astype(np.float64)
    if kind == "dups":
        base = rng.normal(size=(max(2, n // 3), d))
        return base[rng.integers(0, len(base), n)]
    raise ValueError(kind)


def n_distinct(X: np.ndarray) -> int:
    return len(np.unique(X, axis=0))


def random_partition(n: int, k: int, seed: int) -> np.ndarray:
    """Balanced random labels with every cluster non-empty."""
    rng = np.random.default_rng(seed)
    return (rng.permutation(n) % k).astype(np.int64)


def init_kwargs(
    adapter: Adapter, X: np.ndarray, k: int, seed: int, prefer: str = "labels"
) -> dict[str, Any]:
    """An explicit initialisation the adapter accepts: a random partition
    (``init_labels``) if supported and preferred, else ``k`` distinct data rows
    (``init_centers``)."""
    cap = adapter.capabilities
    if prefer == "labels" and cap.init_labels:
        return {"init_labels": random_partition(len(X), k, seed)}
    if cap.init_centers:
        C, _ = init_centers_from_rows(X, k, seed)
        return {"init_centers": C}
    if cap.init_labels:
        return {"init_labels": random_partition(len(X), k, seed)}
    return {"random_state": seed}
