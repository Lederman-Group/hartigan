# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Nearest centres on the device: bit-identical to the core's assign_nearest,
on exact ties, near ties and special values included."""

import os

import numpy as np
import pytest
from hartigan._dispatch import builtin_core as core

from _problems import make_problem
from conftest import engines

N_CPU = int(os.environ.get("HK_GPU_ASSIGN_N", "60"))
N_GPU = int(os.environ.get("HK_GPU_ASSIGN_N_GPU", "300"))


def make_case(seed: int):
    """``(X, C, mu)``: data of :func:`make_problem`, adversarial centres."""
    X, _, _, k, mu, _ = make_problem(seed, n_max=3000)
    r = np.random.default_rng(seed + 12345)
    n, d = X.shape
    k = int(r.choice([1, 2, k, 129, 300]))
    kind = seed % 6
    Xr = X.astype(np.float64) - (0.0 if mu is None else mu)
    C = Xr[r.integers(n, size=k)] + r.normal(size=(k, d)) * r.choice([0.0, 1e-3, 1.0])
    if kind == 1:  # duplicated centres: exact ties between distinct indices
        C = C[r.integers(max(1, k // 3), size=k)]
    elif kind == 2:  # small-integer data and centres: many exact ties
        X = r.integers(0, 3, size=(n, d)).astype(X.dtype)
        C = r.integers(0, 3, size=(k, d)).astype(float) - (0.0 if mu is None else mu)
    elif kind == 3:  # near ties: centres 1 ulp apart
        C = np.nextafter(C[np.zeros(k, int)], r.choice([-np.inf, np.inf], size=(k, d)))
    elif kind == 4:  # special values: NaN, inf, overflowing distances
        X = X.copy()
        big = 3e38 if X.dtype == np.float32 else 1e300
        for v in (np.nan, np.inf, -np.inf, big):
            X[r.integers(n, size=max(1, n // 50)), r.integers(d)] = v
        C[r.integers(k)] *= 1e30
    return np.ascontiguousarray(X), np.ascontiguousarray(C), mu


def _check(gpu: bool, count: int):
    for name, be in engines(gpu):
        be.options["assign_work"] = 0
        for seed in range(count):
            X, C, mu = make_case(seed)
            lab, md, _ = core.assign_nearest(X, C, 1, False, mu)
            got = be.assign_nearest(X, C, mu=mu)
            assert np.array_equal(got[0], lab), (name, seed)
            assert np.array_equal(got[1], md), (name, seed)


def test_assign_matches_core():
    _check(False, N_CPU)


@pytest.mark.gpu
def test_assign_matches_core_gpu():
    _check(True, N_GPU)


def test_small_problems_use_the_core():
    be = engines(False)[0][1]
    X, C, mu = make_case(0)
    assert be.assign_nearest(X[:10], C, mu=mu) is None
