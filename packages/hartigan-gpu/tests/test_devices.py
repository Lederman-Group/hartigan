# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""A backend on a CUDA device other than the current one, and the caller's
CUDA state (current device, peak-memory counter) after a fit."""

import numpy as np
import pytest
from hartigan import HartiganKMeans
from hartigan._dispatch import builtin_core as core
from hartigan.backends import register_backend

from conftest import CUDA, KERNELS
from hartigan_gpu import CUDABackend

torch = pytest.importorskip("torch")
TWO_DEVICES = CUDA and torch.cuda.device_count() >= 2


@pytest.fixture
def device_0_current():
    """Device 0 is the current device during the test; restored afterwards."""
    before = torch.cuda.current_device()
    torch.cuda.set_device(0)
    yield
    torch.cuda.set_device(before)


def _kernels():
    return sorted({KERNELS, "torch"})


@pytest.mark.gpu
@pytest.mark.skipif(not TWO_DEVICES, reason="needs two CUDA devices")
@pytest.mark.parametrize("kernels", _kernels())
@pytest.mark.parametrize("weighted", [False, True])
def test_fit_on_a_device_that_is_not_current(device_0_current, kernels, weighted):
    """``device="cuda:1"`` while device 0 is current: the fit runs on device 1,
    gives the CPU backend's result and leaves device 0 current."""
    from hartigan import _backends

    r = np.random.default_rng(909)
    X = r.normal(size=(949, 8)).astype(np.float32)
    w = r.uniform(0.5, 2.0, size=len(X)) if weighted else None
    name = f"test-cuda1-{kernels}"
    register_backend(CUDABackend(name=name, device="cuda:1", kernels=kernels))
    kw = dict(algorithm="hogwild", init=X[:5].copy(), n_init=1, n_threads=2,
              random_state=302, max_iter=4)  # fmt: skip
    n_alloc = [torch.cuda.memory_stats(i).get("allocation.all.allocated", 0) for i in (0, 1)]
    try:
        got = HartiganKMeans(5, backend=name, **kw).fit(X, sample_weight=w)
    finally:
        _backends._registry.pop(name, None)
    after = [torch.cuda.memory_stats(i).get("allocation.all.allocated", 0) for i in (0, 1)]
    ref = HartiganKMeans(5, backend="cpu", **kw).fit(X, sample_weight=w)
    assert torch.cuda.current_device() == 0
    assert got.backend_ == name
    assert after[1] > n_alloc[1]  # the work ran on device 1 ...
    assert after[0] == n_alloc[0]  # ... and nothing on device 0
    assert np.array_equal(got.labels_, ref.labels_)
    assert np.array_equal(got.cluster_centers_, ref.cluster_centers_)
    assert got.inertia_ == ref.inertia_


@pytest.mark.gpu
@pytest.mark.skipif(not TWO_DEVICES, reason="needs two CUDA devices")
@pytest.mark.parametrize("kernels", _kernels())
def test_assign_and_classify_on_a_device_that_is_not_current(device_0_current, kernels):
    """The final assignment and the classification of the returned labels on
    ``cuda:1`` while device 0 is current: bit for bit the core's results."""
    be = CUDABackend(device="cuda:1", kernels=kernels)
    be.options["assign_work"] = 0  # run on the device whatever the size
    r = np.random.default_rng(5)
    X = r.normal(size=(2000, 16))
    C = X[r.choice(len(X), 40, replace=False)]
    lab, md, _ = core.assign_nearest(X, C, 1, False, None)
    got = be.assign_nearest(X, C)
    assert torch.cuda.current_device() == 0
    assert np.array_equal(got[0], lab) and np.array_equal(got[1], md)
    labels = np.ascontiguousarray(lab, dtype=np.int32)
    k = int(labels.max()) + 1
    ref = np.asarray(core.hartigan_classify(X, None, labels, k, False, 1, None))
    codes = be.hartigan_classify(X, None, labels, k, shifted=False, n_threads=1)
    assert torch.cuda.current_device() == 0
    assert np.array_equal(codes, ref)


@pytest.mark.gpu
def test_fit_keeps_the_peak_memory_counter():
    """A fit does not reset PyTorch's peak-memory counter of the device (the
    caller's own measurement); the fit reports the counter's value."""
    big = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
    del big
    before = torch.cuda.max_memory_allocated()
    assert before >= 64 << 20
    X = np.random.default_rng(1).normal(size=(500, 4)).astype(np.float32)
    km = HartiganKMeans(4, algorithm="hogwild", backend="cuda", init=X[:4].copy(),
                        n_init=1, random_state=0).fit(X)  # fmt: skip
    after = torch.cuda.max_memory_allocated()
    assert after >= before
    assert before <= km.fit_info_["gpu"]["peak_memory_bytes"] <= after
