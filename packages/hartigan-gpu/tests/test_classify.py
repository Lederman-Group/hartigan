# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""The backend's ``hartigan_classify`` (hartigan's verification of the
returned labels on the device): bit-identical to the core's classification,
for weights (tiny ones: void error bounds), float32 rows, special values and
both the every-cluster and the screened kernels."""

import os

import numpy as np
import pytest
from hartigan._dispatch import builtin_core as core

from _problems import make_problem
from conftest import engines

N_CPU = int(os.environ.get("HK_GPU_CLASSIFY_N", "40"))
N_GPU = int(os.environ.get("HK_GPU_CLASSIFY_N_GPU", "200"))


def make_case(seed: int):
    """``(X, w, labels, k, mu, shifted)``: a problem of :func:`make_problem`
    with a random partition or the core's fixed point from it (rows with NaN
    or inf for some seeds)."""
    X, w, labels, k, mu, params = make_problem(seed, n_max=3000)
    shifted = bool(params["shifted"])
    r = np.random.default_rng(seed + 777)
    n, d = X.shape
    if seed % 7 == 5:  # special values: NaN and inf coordinates
        X = X.copy()
        for v in (np.nan, np.inf):
            X[r.integers(n, size=max(1, n // 100)), r.integers(d)] = v
    labels = np.ascontiguousarray(labels, dtype=np.int32)
    if seed % 2 and np.all(np.isfinite(X)):
        core.run(X, w, labels, k, None, dict(params, algorithm="sequential"), None, mu)
    return np.ascontiguousarray(X), w, labels, k, mu, shifted


def _check(gpu: bool, count: int):
    seen = set()
    for name, be in engines(gpu):
        be.options["assign_work"] = 0
        for seed in range(count):
            X, w, labels, k, mu, shifted = make_case(seed)
            if not 1 < k < len(X) or np.bincount(labels, minlength=k).min() == 0:
                continue
            ref = np.asarray(core.hartigan_classify(X, w, labels, k, shifted, 1, mu))
            got = be.hartigan_classify(X, w, labels, k, shifted=shifted, mu=mu, n_threads=1)
            assert got.dtype == np.uint8 and np.array_equal(got, ref), (
                name, seed, np.flatnonzero(got != ref)[:10],
            )  # fmt: skip
            seen.update(np.unique(ref).tolist())
    assert seen == {0, 1, 2}  # every code occurred


def test_classify_matches_core():
    _check(False, N_CPU)


@pytest.mark.gpu
def test_classify_matches_core_gpu():
    _check(True, N_GPU)


def test_declines_and_errors():
    be = engines(False)[0][1]
    X, w, labels, k, mu, shifted = make_case(2)
    kw = {"shifted": shifted, "mu": mu, "n_threads": 1}
    assert be.hartigan_classify(X[:10], None, labels[:10] % 2, 2, **kw) is None  # small work
    be.options["assign_work"] = 0
    assert be.hartigan_classify(X, w, np.zeros(len(X), np.int32), 1, **kw) is None  # k = 1
    lab = np.zeros(len(X), np.int32)
    lab[0] = 2
    with pytest.raises(ValueError, match="empty cluster"):
        be.hartigan_classify(X, w, lab, 3, **kw)


def _final_check_case(device, kernels, monkeypatch):
    """A fit whose final assignment relabels samples: the backend classifies
    them, the front end walks the same chunks, so the record (but ``by``) and
    the results are the CPU backend's."""
    import warnings

    from hartigan import HartiganKMeans
    from hartigan import _kmeans as K
    from hartigan.backends import register_backend

    from hartigan_gpu import CUDABackend

    monkeypatch.setattr(K, "CHECK_CHUNK", 64)
    be = CUDABackend(name="cuda-classify", device=device, kernels=kernels)
    be.options["assign_work"] = 0
    register_backend(be, overwrite=True)
    for seed in range(4):
        r = np.random.default_rng(seed)
        X = r.normal(size=(3000, 8)).astype(np.float32 if seed % 2 else np.float64)
        w = r.uniform(0.5, 2.0, 3000) if seed >= 2 else None
        fits = []
        for backend in ("cpu", "cuda-classify"):
            km = HartiganKMeans(16, algorithm="hogwild", max_iter=1, random_state=seed,
                                backend=backend)  # fmt: skip
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # ConvergenceWarning
                fits.append(km.fit(X, sample_weight=w))
        a, b = fits
        assert a.fit_info_["n_relabelled"] > 0, seed
        assert b.fit_info_["final_check"] == dict(a.fit_info_["final_check"], by=be.device)
        assert np.array_equal(a.labels_, b.labels_) and a.n_iter_ == b.n_iter_, seed
        assert a.hartigan_stable_ == b.hartigan_stable_ and a.inertia_ == b.inertia_, seed
        assert a.fit_info_["stop_reason"] == b.fit_info_["stop_reason"], seed
        assert any(
            p["phase"] == "exact check" and p["device"] == be.device for p in b.fit_info_["phases"]
        )


def test_final_check_on_the_backend(monkeypatch):
    _final_check_case("cpu", "torch", monkeypatch)


@pytest.mark.gpu
def test_final_check_on_the_backend_gpu(monkeypatch):
    from conftest import KERNELS

    _final_check_case("cuda", KERNELS, monkeypatch)
