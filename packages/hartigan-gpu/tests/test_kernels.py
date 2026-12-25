# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""The exact kernels against the CPU core, and Triton against PyTorch."""

import importlib.util
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import torch
from hartigan._dispatch import builtin_core as core

from conftest import KERNELS
from hartigan_gpu import _ops
from hartigan_gpu._decide import _up32
from hartigan_gpu._ops import round_tf32


@pytest.mark.parametrize("d", [1, 7, 16, 33, 128, 129, 300])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sqdist_matches_core(d, dtype):
    r = np.random.default_rng(d)
    X = (r.normal(size=(60, d)) * 10.0 ** r.integers(-3, 4, size=d)).astype(dtype)
    C = r.normal(size=(9, d)) * 3
    ref = core.pairwise_sqdist(X, C, 1)
    i, j = np.meshgrid(np.arange(60), np.arange(9), indexing="ij")
    got = _ops.sqdist(torch.from_numpy(X), None, torch.from_numpy(i.ravel()),
                      torch.from_numpy(C), torch.from_numpy(j.ravel()))  # fmt: skip
    assert np.array_equal(got.numpy(), ref.ravel())


def test_scan_is_sequential_two_sum():
    r = np.random.default_rng(1)
    X = r.normal(size=(40, 5)) * 1e8
    w = r.uniform(0.5, 2, size=40)
    S = torch.zeros(3, 5, dtype=torch.float64)
    Slo = torch.zeros_like(S)
    ev = torch.tensor([3, 1, 7, 2, 5, 9, 0])
    ptr = torch.tensor([0, 4, 6, 7])
    cl = torch.tensor([2, 0, 1])
    neg = torch.tensor([False, True, False, False, True, False, False])
    _ops.scan(torch.from_numpy(X), None, torch.from_numpy(w), ev, neg, ptr, cl, S, Slo)
    for s, c in enumerate(cl.tolist()):
        hi = np.zeros(5)
        lo = np.zeros(5)
        for e in range(ptr[s], ptr[s + 1]):
            v = w[ev[e]] * X[ev[e]] * (-1.0 if neg[e] else 1.0)
            t = hi + v
            bb = t - hi
            lo = lo + ((hi - (t - bb)) + (v - bb))
            hi = t
        assert np.array_equal(S[c].numpy(), hi) and np.array_equal(Slo[c].numpy(), lo)


def test_chunk_sums():
    v = torch.rand(5000, dtype=torch.float64)
    ref = [np.add.accumulate(v[i : i + 2048].numpy())[-1] for i in range(0, 5000, 2048)]
    assert np.array_equal(_ops.chunk_sums(v).numpy(), ref)


def test_state_bounds_are_the_cores():
    """``st_set_bounds`` (``_core_state.pxi``) in scalar float64, every
    operation rounded once, against ``State``: perturbed sums, an empty
    cluster, NaN sums; unweighted, weighted and tiny weights."""
    from hartigan_gpu._data import DeviceData
    from hartigan_gpu._state import State

    r = np.random.default_rng(0)
    u = 2.0**-53
    for t in range(8):
        n, d, k = 120, (1, 3, 17, 1100)[t % 4], 6
        w = (None, r.uniform(0.1, 3, n), None, 10.0 ** r.uniform(-30, 3, n))[t % 4]
        X = r.normal(size=(n, d)) * 10.0 ** r.integers(-5, 5)
        lab = r.integers(0, k, n).astype(np.int32)
        lab[:k] = np.arange(k)
        st = State(DeviceData(X, w, None, torch.device("cpu")), lab, k, True, _ops, 4096)
        st.S += torch.from_numpy(r.normal(size=(k, d)) * 1e-3)
        st.cnt[k - 1] = 0
        if t >= 4:
            st.S[1, 0] = math.nan
        st.refresh()
        sc = st.sc
        W, cnt, C = st.W.tolist(), st.cnt.tolist(), st.C.numpy()
        for j in range(k - 1):
            a = np.abs(C[j])
            cmax = float(np.max(np.where(np.isnan(a), 0.0, a)))  # hkc_absmax ignores NaN
            Wj, rf = W[j], 16.0 * u
            if not st.weighted:
                r_ = 3.0 * u * cmax + sc.mu2n * sc.Pm / Wj
            else:
                dW = u * Wj + sc.mu2n * sc.wmax
                if not dW <= 0.25 * Wj:
                    assert math.isinf(st.rho[j]) and math.isinf(st.abq[j])
                    continue
                r_ = (4.0 * u * cmax + (sc.mu2n * sc.Pm + u * float(cnt[j]) * sc.Pm) / Wj
                      + cmax * sc.mu2n * sc.wmax / Wj) / (1.0 - dW / Wj)  # fmt: skip
                rf = rf + 2.0 * dW / Wj
            rho = sc.sqd * (r_ + sc.shift_term) * (1.0 + 2.0**-10)
            ins1 = 1.0 * (Wj / (Wj + 1.0))
            ref = (rho, rf, ins1, sc.kAbandon / (ins1 * (1.0 - rf)),
                   (rho * rho / 2.0**-30 + sc.tiny) * sc.kAbandon)  # fmt: skip
            got = (st.rho[j], st.rfi[j], st.ins1[j], st.abq[j], st.abc[j])
            for x, y in zip(ref, got, strict=True):
                assert np.array_equal(np.float64(x), y.numpy(), equal_nan=True), (t, j, x, float(y))


def test_rounding_helpers():
    x = torch.randn(10000, dtype=torch.float32) * 1e3
    y = round_tf32(x)
    assert torch.all((y.view(torch.int32) & 0x1FFF) == 0)
    # nearest: no TF32 value strictly between x and y
    ulp = torch.ldexp(torch.ones_like(x), torch.frexp(y)[1] - 11)
    assert torch.all((y.double() - x.double()).abs() <= ulp.double() / 2)
    z = torch.randn(1000, dtype=torch.float64)
    u = _up32(z)
    assert torch.all(u.double() >= z)
    assert torch.all(torch.nextafter(u, torch.tensor(-np.inf)).double() < z)


_INTERP = r"""
import torch
from hartigan_gpu import _ops, _triton
torch.manual_seed(0)
for d in (1, 5, 16, 17, 130):
    for dt in (torch.float32, torch.float64, torch.uint8):
        n, k = 50, 7
        rows = (torch.rand(n, d) * 100).to(dt) if dt == torch.uint8 else torch.randn(n, d, dtype=dt)
        mu = torch.randn(d, dtype=torch.float64) if dt != torch.float64 else None
        C = torch.randn(k, d, dtype=torch.float64)
        ri, ci = torch.randint(0, n, (40,)), torch.randint(0, k, (40,))
        assert torch.equal(_ops.sqdist(rows, mu, ri, C, ci), _triton.sqdist(rows, mu, ri, C, ci))
        ev = torch.randperm(n)[:30]
        cl, o = torch.sort(torch.randint(0, k, (30,)), stable=True)
        ev = ev[o]
        u, c = torch.unique_consecutive(cl, return_counts=True)
        ptr = torch.cat([torch.zeros(1, dtype=torch.int64), torch.cumsum(c, 0)])
        neg = torch.rand(30) < 0.5
        for wts in (None, torch.rand(n, dtype=torch.float64) + 0.5):
            S1 = torch.randn(k, d, dtype=torch.float64)
            L1 = torch.randn(k, d, dtype=torch.float64) * 1e-17
            S2, L2 = S1.clone(), L1.clone()
            _ops.scan(rows, mu, wts, ev, neg, ptr, u, S1, L1)
            _triton.scan(rows, mu, wts, ev, neg, ptr, u, S2, L2)
            assert torch.equal(S1, S2) and torch.equal(L1, L2)
v = torch.rand(5000, dtype=torch.float64)
assert torch.equal(_ops.chunk_sums(v), _triton.chunk_sums(v))
for prec in ("tf32", "fp32"):  # the interpreter has no bfloat16
    rows, mu = torch.randn(40, 70) * 10, torch.randn(70, dtype=torch.float64)
    ri = torch.randint(0, 40, (25,))
    a, b = _ops.operands(rows, mu, ri, 96, prec), _triton.operands(rows, mu, ri, 96, prec)
    assert torch.equal(a[0], b[0])
    assert all(torch.allclose(u, v, rtol=1e-12) for u, v in zip(a[1:], b[1:], strict=True))
"""


_INTERP_DECIDE = r"""
import sys
sys.path.insert(0, sys.argv[1])
from _problems import compare
from hartigan_gpu import CUDABackend
for prec in ("fp32", "tf32"):  # the interpreter has no bfloat16
    be = CUDABackend(device="cpu", kernels="triton", precision=prec)
    for seed in (0, 1, 3, 9):  # k <= SMALL_K and k > SMALL_K; weights; float32
        assert not compare(be, seed, n_max=200), (prec, seed)
    for seed in (0, 1):  # the polish on the device
        assert not compare(be, seed, polish=True, n_max=200), (prec, seed)
"""


def _interpreter():
    """Skip unless Triton's CPU interpreter works with the installed versions
    (seen: Triton 3.2 lacks interpreter ops, Triton 3.4-3.6 fail with NumPy >= 2.4,
    Triton 3.9 rejects scalar load masks; 3.7 works with NumPy 2.4 and 2.5)."""
    triton = pytest.importorskip("triton")
    tv = tuple(int(p) for p in triton.__version__.split(".")[:2])
    nv = tuple(int(p) for p in np.__version__.split(".")[:2])
    if tv < (3, 4) or tv >= (3, 9) or (tv < (3, 7) and nv >= (2, 4)):
        pytest.skip(f"Triton {triton.__version__} interpreter with NumPy {np.__version__}")


@pytest.mark.slow
def test_triton_fused_decisions_interpreted():
    """Whole runs with the fused Triton decisions (CPU interpreter) equal the CPU backend's."""
    _interpreter()
    env = dict(os.environ, TRITON_INTERPRET="1")
    here = os.path.dirname(__file__)
    subprocess.run(
        [sys.executable, "-W", "ignore", "-c", _INTERP_DECIDE, here], check=True, env=env
    )


@pytest.mark.slow
def test_triton_exact_kernels_interpreted():
    """Triton's exact kernels equal the PyTorch ones (CPU interpreter)."""
    _interpreter()
    env = dict(os.environ, TRITON_INTERPRET="1")
    subprocess.run([sys.executable, "-c", _INTERP], check=True, env=env)


@pytest.mark.gpu
@pytest.mark.parametrize("dt", [torch.float32, torch.float64, torch.uint8, torch.bfloat16])
def test_triton_exact_kernels_gpu(dt):
    if KERNELS != "triton":
        pytest.skip("Triton is not used on this device")
    from hartigan_gpu import _triton

    g = torch.Generator().manual_seed(0)
    for d in (1, 5, 16, 17, 128, 130, 513):
        n, k = 3000, 37
        x = torch.randn(n, d, generator=g) * 30
        rows = (x.abs().round().clamp(0, 255) if dt == torch.uint8 else x).to(dt).cuda()
        mu = torch.randn(d, dtype=torch.float64) if dt != torch.float64 else None
        mu = None if mu is None else mu.cuda()
        C = torch.randn(k, d, dtype=torch.float64, generator=g).cuda()
        ri = torch.randint(0, n, (5000,), generator=g).cuda()
        ci = torch.randint(0, k, (5000,), generator=g).cuda()
        assert torch.equal(_ops.sqdist(rows, mu, ri, C, ci), _triton.sqdist(rows, mu, ri, C, ci))
        lab = torch.randint(0, k, (n,), generator=g).cuda()
        ev = torch.argsort(lab, stable=True)
        cl, c = torch.unique_consecutive(lab[ev], return_counts=True)
        ptr = torch.cat([torch.zeros(1, dtype=torch.int64, device="cuda"), torch.cumsum(c, 0)])
        neg = (torch.rand(n, generator=g) < 0.3).cuda()
        S1 = torch.randn(k, d, dtype=torch.float64, generator=g).cuda() * 1e3
        L1 = torch.zeros_like(S1)
        S2, L2 = S1.clone(), L1.clone()
        _ops.scan(rows, mu, None, ev, neg, ptr, cl, S1, L1)
        _triton.scan(rows, mu, None, ev, neg, ptr, cl, S2, L2)
        assert torch.equal(S1, S2) and torch.equal(L1, L2)
        for prec in ("bf16", "tf32", "fp32"):
            L = -(-d // 32) * 32
            a, b = _ops.operands(rows, mu, ri, L, prec), _triton.operands(rows, mu, ri, L, prec)
            assert torch.equal(a[0], b[0])
            assert all(torch.allclose(u, v, rtol=1e-12) for u, v in zip(a[1:], b[1:], strict=True))
    v = torch.rand(10**6 + 7, dtype=torch.float64, generator=g).cuda()
    assert torch.equal(_ops.chunk_sums(v), _triton.chunk_sums(v))


if importlib.util.find_spec("triton") is not None:
    import triton
    import triton.language as tl

    @triton.jit
    def _div_sqrt_kernel(A, B, Q, S, n, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        a = tl.load(A + i, mask=i < n)
        b = tl.load(B + i, mask=i < n)
        tl.store(Q + i, a / b, mask=i < n)
        tl.store(S + i, tl.sqrt(a), mask=i < n)


def test_screen_tuning_skips_only_unusable_configurations(monkeypatch):
    """``_tune`` and ``_first_usable`` skip a tile configuration the device
    cannot compile or run (devices with less shared memory than an A100 cannot
    run every entry) and let every other error through, and the last one if
    nothing fits; ``screen_tiles`` reports the choice."""
    pytest.importorskip("triton")
    from triton.runtime.errors import OutOfResources

    from hartigan_gpu import _triton

    def no_resources(cfg):
        raise OutOfResources(114688, 101376, "shared memory")

    def broken(cfg):
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    launched = []

    def small_device(cfg):  # the first two entries do not fit
        launched.append(cfg)
        if cfg in _triton._CFGS[:2]:
            no_resources(cfg)

    assert _triton._first_usable(small_device) == _triton._CFGS[2]
    assert launched == list(_triton._CFGS[:3])
    for f in (_triton._tune, _triton._first_usable):
        with pytest.raises(OutOfResources):
            f(no_resources)
        with pytest.raises(RuntimeError, match="illegal memory access"):
            f(broken)
    monkeypatch.setattr(_triton, "_TUNED", {})
    monkeypatch.setattr(_triton, "_USABLE", {})
    Wh = torch.zeros(128, 32)
    key = (str(Wh.device), 128, 32, torch.bfloat16, Wh.dtype, "fp32", False)
    assert _triton.screen_tiles(Wh, "fp32") == "BM=64, BN=64, num_warps=4, num_stages=2"
    _triton._USABLE[(*key[:-1], True)] = _triton._CFGS[4]  # the nearest-centre screen: not reported
    assert _triton.screen_tiles(Wh, "fp32") == "BM=64, BN=64, num_warps=4, num_stages=2"
    _triton._USABLE[key] = _triton._CFGS[2]
    assert _triton.screen_tiles(Wh, "fp32") == "BM=128, BN=128, num_warps=8, num_stages=2"
    _triton._TUNED[key] = _triton._CFGS[1]
    assert _triton.screen_tiles(Wh, "fp32") == "BM=128, BN=64, num_warps=4, num_stages=2 (timed)"


@pytest.mark.gpu
def test_triton_float64_division_and_sqrt_are_ieee():
    """The fused kernels rely on IEEE float64 ``/`` and ``tl.sqrt``."""
    if KERNELS != "triton":
        pytest.skip("Triton is not used on this device")
    g = torch.Generator().manual_seed(0)
    n = 10**6
    e = torch.randint(-1070, 1020, (n,), generator=g)
    a = torch.ldexp(torch.rand(n, dtype=torch.float64, generator=g), e).cuda()
    b = torch.ldexp(torch.rand(n, dtype=torch.float64, generator=g), e.flip(0) // 20).cuda()
    q, s = torch.empty_like(a), torch.empty_like(a)
    _div_sqrt_kernel[(triton.cdiv(n, 1024),)](a, b, q, s, n, BLOCK=1024)
    assert torch.equal(q, a / b) and torch.equal(s, torch.sqrt(a))
