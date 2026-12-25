# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Seeded random problems and the comparison of two backend results."""

from __future__ import annotations

import numpy as np
from hartigan.backends import CPUBackend


def make_problem(seed: int, n_max: int = 1500, k_max: int = 48):
    """``(X, w, labels, k, mu, params)``: a random hogwild run of the backend
    API (data kinds, weights, sizes and parameters vary with the seed)."""
    r = np.random.default_rng(seed)
    n = int(r.integers(4, n_max))
    d = int(r.choice([1, 2, 3, 8, 16, 17, 31, 64, 100, 129, 200]))
    k = int(r.integers(2, max(3, min(n, k_max))))
    kind = seed % 5
    C = r.normal(size=(k, d)) * r.choice([0.5, 2.0, 6.0])
    X = C[r.integers(k, size=n)] + r.normal(size=(n, d))
    if kind == 1:  # integer data: ties, duplicates, uint8 storage
        X = np.clip(np.round(X * 4 + 40), 0, 255)
    elif kind == 2:  # an offset far from the origin
        X = X + 1e3
    elif kind == 3:  # few distinct rows
        X = X[r.integers(min(n, 5), size=n)]
    elif kind == 4:  # extreme scales (float32 squares overflow / underflow)
        X = X * 10.0 ** r.choice([-20, -5, 5, 20])
    dtype = np.float32 if seed % 2 else np.float64
    X = np.ascontiguousarray(X.astype(dtype))
    w = None
    if seed % 3 == 0:
        w = [
            r.uniform(0.1, 3.0, n),
            r.integers(1, 4, n).astype(float),
            10.0 ** r.uniform(-30, 3, n),
        ][seed % 9 // 3]  # last: void error bounds
    shifted = bool(seed % 7 != 0)
    mu = None
    if dtype == np.float32 and shifted:
        mu = X.astype(np.float64).mean(0)
    elif dtype == np.float64 and shifted:
        X = np.ascontiguousarray(X - X.mean(0))
    labels = r.integers(k, size=n).astype(np.int32)
    labels[r.permutation(n)[:k]] = np.arange(k, dtype=np.int32)
    params = {
        "algorithm": "hogwild",
        "max_iter": int(r.choice([3, 50, 300])),
        "hogwild_key": int(r.integers(2**63)),
        "order_key": int(r.integers(2**63)),
        "shifted": shifted,
        "finish": str(r.choice(["certify", "polish"])),
        "batch_fraction": float(r.choice([0.1, 0.5, 0.75, 1.0])),
        "patience": int(r.choice([0, 0, 1, 4])),
        "tie_tol": float(r.choice([0.0, 0.0, 1e-6])),
        "track_sse": bool(seed % 4 == 0),
        "n_threads": 2,
        "tol": float(r.choice([0.0, 0.0, 0.0, 1e-3])),
        "stall_fraction": float(r.choice([0.0, 0.0, 0.02])),
    }
    return X, w, labels, k, mu, params


_FIELDS = (
    "n_iter", "n_moves", "converged", "hartigan_stable", "n_violations", "n_undecided",
    "hogwild_stalled", "stop_reason", "n_passes", "n_polish", "n_certificates",
    "history_moves", "history_phase",
)  # fmt: skip


def mismatches(a, b) -> list[str]:
    """Fields in which the results ``a`` (CPU) and ``b`` differ (bit for bit)."""
    out = [f for f in _FIELDS if a.info[f] != b.info[f]]
    if not np.array_equal(a.labels, b.labels):
        out.append("labels")
    if not np.array_equal(a.centers, b.centers):
        out.append("centers")
    if not (a.inertia == b.inertia and a.n_iter == b.n_iter and a.converged == b.converged):
        out.append("result")
    if not np.array_equal(a.info["undecided"], b.info["undecided"]):
        out.append("undecided")
    if not np.array_equal(a.info["history_sse"], b.info["history_sse"], equal_nan=True):
        out.append("history_sse")
    return out


def compare(backend, seed: int, polish: bool = False, **kw) -> list[str]:
    """Mismatches of ``backend`` against the CPU backend on problem ``seed``;
    ``polish``: an early polish with many transfers (and the ``tol`` rule)."""
    X, w, labels, k, mu, params = make_problem(seed, **kw)
    if polish:
        params.update(finish="polish", patience=1, batch_fraction=0.1, max_iter=300,
                      tol=1e-4 if seed % 3 == 0 else 0.0)  # fmt: skip
    a = CPUBackend().run(X, w, labels.copy(), k, params, mu=mu)
    b = backend.run(X, w, labels.copy(), k, params, mu=mu)
    return mismatches(a, b)
