# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Whole runs: bit-identical to the CPU backend's hogwild."""

import os
import warnings

import numpy as np
import pytest
from hartigan import HartiganKMeans
from hartigan.backends import CPUBackend, register_backend

from _problems import compare, make_problem
from conftest import KERNELS, engines
from hartigan_gpu import CUDABackend

N_CPU = int(os.environ.get("HK_GPU_DIFF_N", "30"))
N_GPU = int(os.environ.get("HK_GPU_DIFF_N_GPU", "200"))


def _differential(gpu, count, **kw):
    for name, be in engines(gpu):
        bad = {s: m for s in range(count) if (m := compare(be, s, **kw))}
        assert not bad, (name, bad)


def test_differential():
    _differential(False, N_CPU)


@pytest.mark.gpu
def test_differential_gpu():
    _differential(True, N_GPU)


@pytest.mark.gpu
def test_differential_gpu_many_clusters():
    """Larger k: the screen and the candidate kernel (k > SMALL_K)."""
    _differential(True, max(1, N_GPU // 4), n_max=6000, k_max=700)


def test_polish():
    """The exact polish on the device (many transfers; tol rule)."""
    be = engines(False)[0][1]
    assert not {s: m for s in range(N_CPU // 2) if (m := compare(be, s, polish=True, n_max=300))}


@pytest.mark.gpu
def test_polish_gpu():
    for name, be in engines(True):
        bad = {s: m for s in range(N_GPU // 4) if (m := compare(be, s, polish=True, n_max=5000))}
        assert not bad, (name, bad)


@pytest.mark.gpu
@pytest.mark.parametrize("k", [16, 200])
def test_one_host_synchronisation_per_pass(k):
    """The pass loop waits for the device once per pass (the counts and the
    number of moves): 8 more passes, 8 more synchronising operations."""
    import torch

    rng = np.random.default_rng(k)
    X = rng.standard_normal((40000, 24))
    lab = rng.integers(0, k, len(X)).astype(np.int32)
    params = {"algorithm": "hogwild", "tol": 0.0, "finish": "certify"}
    be = CUDABackend(kernels="triton")

    def syncs(passes):
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            torch.cuda.set_sync_debug_mode("warn")
            try:
                res = be.run(X, None, lab.copy(), k, dict(params, max_iter=passes))
            finally:
                torch.cuda.set_sync_debug_mode(0)
        assert res.n_iter == passes and res.info["n_polish"] == 0
        return sum("synchroniz" in str(r.message) for r in rec)

    syncs(2)  # compilation
    assert syncs(12) - syncs(4) == 8


def _variants(device, kernels):
    """Storage formats and streamed placement (several chunks)."""
    out = []
    for storage in (None, "uint8", "float16", "float32", "float64"):
        out.append(CUDABackend(device=device, kernels=kernels, storage=storage))
    be = CUDABackend(device=device, kernels=kernels, placement="streamed")
    be.options["chunk_rows"] = 2048  # private: chunk size of the streamed placement
    out.append(be)
    small = CUDABackend(device=device, kernels=kernels)
    small.options["block_bytes"] = 1  # private: smallest decision blocks
    out.append(small)
    return out


def _compare_or_refused(be, seed, n_max):
    """``compare``; ``None`` if the explicit storage is refused as lossy."""
    try:
        return compare(be, seed, n_max=n_max)
    except ValueError as e:
        err = str(e)
    assert "lossless" in err and be.options["storage"] in ("uint8", "float16", "float32")
    return None


@pytest.mark.parametrize("seed", [1, 5, 6, 11])
def test_storage_and_placement(seed):
    for be in _variants("cpu", "torch"):
        res = _compare_or_refused(be, seed, 6000)
        assert not res, (be, seed)
        assert res is not None or seed != 11  # byte values: every storage holds them


@pytest.mark.gpu
@pytest.mark.parametrize("seed", range(12))
def test_storage_and_placement_gpu(seed):
    for be in _variants("cuda", KERNELS):
        assert not _compare_or_refused(be, seed, 20000), (be, seed)


def _estimator_case(device, kernels, precision="auto"):
    be = CUDABackend(name="cuda-test", device=device, kernels=kernels, precision=precision)
    be.options["assign_work"] = 0  # private: initial and final assignment on the device
    register_backend(be, overwrite=True)
    r = np.random.default_rng(3)
    X = r.normal(size=(1200, 6)) + r.normal(size=(9, 6))[r.integers(9, size=1200)] * 4
    w = r.integers(0, 3, size=1200).astype(float)  # zero weights are removed first
    cases = ({}, {"finish": "polish"}, {"n_init": 3, "init": "random"}, {"relocate": True},
             {"sample_weight": w}, {"dtype": np.float32}, {"max_iter": 2})  # fmt: skip
    for kw in map(dict, cases):
        sw = kw.pop("sample_weight", None)
        Xk = X.astype(kw.pop("dtype", np.float64))
        fits = []
        for backend in ("cpu", "cuda-test"):
            km = HartiganKMeans(9, algorithm="hogwild", backend=backend, random_state=7, **kw)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # max_iter=2: ConvergenceWarning
                fits.append(km.fit(Xk, sample_weight=sw))
        a, b = fits
        assert b.backend_ == "cuda-test"
        assert b.fit_info_["gpu"]["screen_tiles"] is None  # PyTorch kernels or k <= SMALL_K
        assert np.array_equal(a.labels_, b.labels_), kw
        assert np.array_equal(a.cluster_centers_, b.cluster_centers_), kw
        assert a.inertia_ == b.inertia_ and a.n_iter_ == b.n_iter_, kw
        assert a.hartigan_stable_ == b.hartigan_stable_ and a.converged_ == b.converged_, kw


def test_estimator():
    _estimator_case("cpu", "torch")


@pytest.mark.gpu
def test_estimator_gpu():
    _estimator_case("cuda", KERNELS, "bf16")


def test_callback_and_history():
    X, w, labels, k, mu, params = make_problem(4)
    params = dict(params, finish="polish", max_iter=300, patience=2)
    got = []
    be = engines(False)[0][1]
    res = be.run(X, w, labels, k, params, mu=mu, callback=lambda *a: got.append(a))
    assert [g[0] for g in got] == res.info["history_phase"]
    assert [g[2] for g in got] == res.info["history_moves"]
    assert set(res.info["history_phase"]) <= {"hogwild", "polish"}

    def stop(phase, it, moves, sse):
        if it == 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        be.run(X, w, labels, k, params, mu=mu, callback=stop)


def test_trivial_problems():
    be = engines(False)[0][1]
    for seed in (0, 1):
        X, w, labels, k, mu, params = make_problem(seed)
        n = len(X)
        for kk, lab in ((1, np.zeros(n, np.int32)), (n, np.arange(n, dtype=np.int32))):
            a = CPUBackend().run(X, w, lab, kk, params, mu=mu)
            b = be.run(X, w, lab, kk, params, mu=mu)
            assert np.array_equal(a.labels, b.labels) and a.inertia == b.inertia


def test_draws_when_the_batch_drawn_ahead_is_rejected(monkeypatch):
    """The batch masks drawn ahead assume one output per held-out rank; when
    the ranks used another number the mask is drawn again (forced here)."""
    from hartigan_gpu import _hogwild

    init = _hogwild._Draws.__init__

    def reject_all(self, *args):
        init(self, *args)
        self.held = 0  # no pass matches: every mask is drawn again

    monkeypatch.setattr(_hogwild._Draws, "__init__", reject_all)
    be = engines(False)[0][1]
    assert not [s for s in range(6) if compare(be, s)]


def _overflow_case(device, kernels):
    """Squared distances that overflow (all or some): ``hartigan_stable_``
    is the exact check's, and the run equals the CPU backend's."""
    from hartigan._exact import ExactPartition

    be = CUDABackend(name="cuda-test", device=device, kernels=kernels, precision="bf16")
    be.options["assign_work"] = 0
    register_backend(be, overwrite=True)
    for seed, (scale, k) in enumerate([(1e154, 5), (1e200, 40), (1e300, 5), (None, 40)]):
        r = np.random.default_rng(seed)
        X = r.normal(size=(k, 6))[r.integers(k, size=400)] * 3 + r.normal(size=(400, 6))
        X = X * (scale or np.where(r.random((400, 1)) < 0.25, 1e160, 1.0))
        w = r.uniform(0.1, 3.0, 400) if seed % 2 else None
        for max_iter in (1, 10, 300):
            fits = []
            for backend in ("cpu", "cuda-test"):
                km = HartiganKMeans(k, algorithm="hogwild", backend=backend, max_iter=max_iter,
                                    random_state=seed)  # fmt: skip
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")  # overflow, ConvergenceWarning
                    fits.append(km.fit(X, sample_weight=w))
            a, b = fits
            case = (seed, max_iter, b.fit_info_["stop_reason"])
            assert b.backend_ == "cuda-test"
            stable = np.bincount(b.labels_, minlength=k).min() > 0 and not (
                ExactPartition(X, b.labels_, k, w).violations().any()
            )
            assert b.hartigan_stable_ == stable and b.n_iter_ <= max_iter, case
            assert not b.converged_ or stable, case
            assert np.array_equal(a.labels_, b.labels_), case
            assert a.n_iter_ == b.n_iter_ and a.hartigan_stable_ == b.hartigan_stable_, case
            assert a.converged_ == b.converged_, case


def test_overflow():
    _overflow_case("cpu", "torch")


@pytest.mark.gpu
def test_overflow_gpu():
    _overflow_case("cuda", KERNELS)


def _huge_weights_case(device, kernels):
    """Weights from 1e250 to 1e307 (removal factors and cost bounds
    overflow), alone or mixed with ordinary ones: the run equals the CPU
    backend's, final check included."""
    be = CUDABackend(name="cuda-test", device=device, kernels=kernels, precision="bf16")
    be.options["assign_work"] = 0
    register_backend(be, overwrite=True)
    for seed, (k, mixed) in enumerate([(3, False), (40, False), (5, True), (40, True)]):
        r = np.random.default_rng(seed)
        X = r.normal(size=(k, 3))[r.integers(k, size=300)] * 3 + r.normal(size=(300, 3))
        w = 10.0 ** r.uniform(250, 307, 300)
        if mixed:
            w = np.where(r.random(300) < 0.5, w, r.uniform(0.1, 3.0, 300))
        fits = []
        for backend in ("cpu", "cuda-test"):
            km = HartiganKMeans(k, algorithm="hogwild", backend=backend, random_state=seed)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # overflow, ConvergenceWarning
                fits.append(km.fit(X, sample_weight=w))
        a, b = fits
        case = (seed, k, mixed, b.fit_info_["stop_reason"])
        assert b.backend_ == "cuda-test"
        assert np.array_equal(a.labels_, b.labels_), case
        assert a.n_iter_ == b.n_iter_ and a.hartigan_stable_ == b.hartigan_stable_, case
        assert a.converged_ == b.converged_, case
        assert a.fit_info_["final_check"] == b.fit_info_["final_check"], case


def test_huge_weights():
    _huge_weights_case("cpu", "torch")


@pytest.mark.gpu
def test_huge_weights_gpu():
    _huge_weights_case("cuda", KERNELS)
    if KERNELS == "triton":
        _huge_weights_case("cuda", "torch")
