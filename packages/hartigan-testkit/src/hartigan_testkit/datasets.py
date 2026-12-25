# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Reproducible synthetic datasets shared by the conformance tests, the R oracle
fixture generator and the benchmark harness.

Every generator is a pure function of its arguments (NumPy ``default_rng``
streams, PCG64), returns ``(X, y_true)`` with ``X`` float64 and C-contiguous,
and never depends on global state.  ``float32_exact=True`` rounds the data to
float32-representable values (still returned as float64), so that a float32
copy of the data holds *exactly* the same numbers -- this lets float32/float64
comparisons and the R oracle (which is double precision only) share inputs.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "DATASETS",
    "Dataset",
    "duplicates",
    "gaussian_mixture",
    "get_dataset",
    "init_centers_from_rows",
    "integer_grid",
    "near_duplicates",
    "poisson_counts",
]


def _finish(X: np.ndarray, y: np.ndarray, float32_exact: bool) -> tuple[np.ndarray, np.ndarray]:
    if float32_exact:
        X = X.astype(np.float32).astype(np.float64)
    return np.ascontiguousarray(X, dtype=np.float64), np.asarray(y, dtype=np.int64)


def gaussian_mixture(
    n: int,
    d: int,
    k: int,
    *,
    center_scale: float = 5.0,
    noise: float = 1.0,
    seed: int = 0,
    weights: np.ndarray | None = None,
    float32_exact: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Isotropic Gaussian mixture.

    Means are ``N(0, center_scale^2 I_d)``, noise ``N(0, noise^2 I_d)``.  With
    ``center_scale`` of order ``noise`` and large ``d`` this is the weakly
    separated high-dimensional regime (pairwise mean distance
    ``~ center_scale * sqrt(2 d)`` vs noise norm ``~ noise * sqrt(d)``).
    """
    rng = np.random.default_rng(seed)
    means = rng.normal(scale=center_scale, size=(k, d))
    p = None if weights is None else np.asarray(weights, float) / np.sum(weights)
    y = rng.choice(k, size=n, p=p)
    X = means[y] + rng.normal(scale=noise, size=(n, d))
    return _finish(X, y, float32_exact)


def duplicates(
    n_unique: int, d: int, k: int, *, max_rep: int = 5, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian mixture in which every row is repeated 1..max_rep times
    (exact duplicates), rows shuffled."""
    base, yb = gaussian_mixture(n_unique, d, k, center_scale=3.0, seed=seed)
    rng = np.random.default_rng(seed + 1)
    reps = rng.integers(1, max_rep + 1, size=n_unique)
    idx = np.repeat(np.arange(n_unique), reps)
    rng.shuffle(idx)
    return _finish(base[idx], yb[idx], False)


def near_duplicates(
    n: int,
    d: int,
    n_base: int,
    *,
    offset: float = 1e4,
    eps: float = 1e-12,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """``n`` copies of ``n_base`` base points, translated by ``offset`` and
    perturbed by ``eps``-sized noise: transfer gains are at the rounding level
    (this is the situation in which R's quick-transfer stage can cycle)."""
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n_base, d))
    y = rng.integers(0, n_base, size=n)
    X = base[y] + offset + rng.normal(scale=eps, size=(n, d))
    return _finish(X, y, False)


def integer_grid(
    side: int, d: int, *, reps: int = 1, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """All points of the integer lattice ``{0..side-1}^d`` (each ``reps`` times),
    shuffled: many exactly tied distances and transfer costs."""
    grids = np.meshgrid(*[np.arange(side)] * d, indexing="ij")
    P = np.stack([g.ravel() for g in grids], axis=1).astype(np.float64)
    P = np.repeat(P, reps, axis=0)
    rng = np.random.default_rng(seed)
    rng.shuffle(P)
    return _finish(P, np.zeros(len(P), dtype=np.int64), False)


def poisson_counts(
    n: int, d: int, k: int, *, scale: float = 6.0, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Integer count data: Poisson with cluster-specific rates."""
    rng = np.random.default_rng(seed)
    rates = rng.gamma(2.0, scale / 2.0, size=(k, d))
    y = rng.integers(0, k, size=n)
    X = rng.poisson(rates[y]).astype(np.float64)
    return _finish(X, y, False)


def init_centers_from_rows(X: np.ndarray, k: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """``k`` *distinct* rows of ``X`` chosen uniformly without replacement
    (rows with duplicate values are drawn among the unique rows), in the order
    drawn.  Returns ``(centers, row_indices)``."""
    rng = np.random.default_rng(seed)
    _, first = np.unique(X, axis=0, return_index=True)
    first = np.sort(first)
    if len(first) < k:
        raise ValueError(f"only {len(first)} distinct rows, need k={k}")
    idx = first[rng.choice(len(first), size=k, replace=False)]
    return X[idx].copy(), idx


@dataclass(frozen=True)
class Dataset:
    """A named, parameterised dataset recipe (used by tests and benchmarks)."""

    name: str
    make: Callable[..., tuple[np.ndarray, np.ndarray]]
    kwargs: dict[str, Any]
    k: int
    tags: tuple[str, ...] = ()

    def load(self) -> tuple[np.ndarray, np.ndarray]:
        return self.make(**self.kwargs)


#: Small/medium named datasets used by the conformance tests and the benchmark
#: smoke run.
DATASETS: dict[str, Dataset] = {
    ds.name: ds
    for ds in [
        Dataset("blobs_2d", gaussian_mixture, dict(n=600, d=2, k=6, seed=1), 6, ("lowd",)),
        Dataset(
            "overlap_5d", gaussian_mixture, dict(n=1000, d=5, k=3, center_scale=1.0, seed=2), 3
        ),
        Dataset(
            "highd_200",
            gaussian_mixture,
            dict(n=1000, d=200, k=8, center_scale=0.25, seed=3, float32_exact=True),
            8,
            ("highd",),
        ),
        Dataset(
            "many_k50",
            gaussian_mixture,
            dict(n=3000, d=8, k=50, center_scale=3.0, seed=4),
            50,
            ("manyk",),
        ),
        Dataset("dups", duplicates, dict(n_unique=150, d=3, k=7, seed=5), 7, ("duplicates",)),
        Dataset("grid_ties", integer_grid, dict(side=5, d=2, reps=2, seed=6), 4, ("ties",)),
        Dataset("poisson", poisson_counts, dict(n=400, d=6, k=5, seed=7), 5, ("integer",)),
    ]
}


def get_dataset(name: str) -> tuple[np.ndarray, np.ndarray, int]:
    """``(X, y_true, k)`` of a named dataset."""
    ds = DATASETS[name]
    X, y = ds.load()
    return X, y, ds.k
