# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
import os

import numpy as np
import pytest
from hypothesis import HealthCheck, settings

settings.register_profile(
    "ci", max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)
settings.register_profile(
    "thorough", max_examples=500, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))

EXACT_ALGOS = ["sequential", "hartigan-wong", "hogwild", "smartigan*"]
ALL_ALGOS = [*EXACT_ALGOS, "smartigan"]
WEIGHTED_ALGOS = ["sequential", "hogwild", "smartigan", "smartigan*"]


def blobs(n=300, d=4, k=5, sep=3.0, seed=0, dtype=np.float64):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(k, d)) * sep
    X = centers[rng.integers(0, k, n)] + rng.normal(size=(n, d))
    return X.astype(dtype)


@pytest.fixture
def X_blobs():
    return blobs()


def lloyd_stable(X, labels, centers, rtol=1e-9):
    """Every point is (weakly, up to rounding) nearest to its own centroid."""
    D = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
    own = D[np.arange(len(X)), labels]
    atol = 1e-12 * float((X**2).sum(1).max()) + 1e-300
    return bool(np.all(own <= D.min(axis=1) * (1 + rtol) + atol))
