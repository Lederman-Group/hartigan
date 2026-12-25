# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Decisions: the classification of the CPU core, and the screen's soundness."""

import numpy as np
import pytest
import torch
from hartigan._dispatch import builtin_core as core
from hartigan._exact import ExactPartition

from conftest import KERNELS
from hartigan_gpu import _ops
from hartigan_gpu._data import DeviceData
from hartigan_gpu._decide import Screen, _bound, _up32, decide
from hartigan_gpu._ops import ldx
from hartigan_gpu._state import State


def _kernels(device):
    if device == "cuda" and KERNELS == "triton":
        from hartigan_gpu import _triton

        return _triton
    return _ops


def _partitions(seed):
    """A problem and two partitions: random, and a CPU fixed point."""
    r = np.random.default_rng(seed)
    n = int(r.integers(30, 900))
    d = int(r.choice([1, 2, 5, 16, 40, 130]))
    k = int(r.integers(2, 25))
    X = r.normal(size=(n, d)) + r.normal(size=(k, d))[r.integers(k, size=n)] * 3
    if seed % 3 == 0:
        X = np.round(X * 2)  # ties and duplicates: undecided points
    if seed % 4 == 1:
        X = X[r.integers(max(2, n // 4), size=n)]
    if seed % 6 == 3:  # few small integers: exact ties
        X = r.integers(0, 4, size=(min(n, 60), min(d, 2))).astype(np.float64)
        n = X.shape[0]
    X = X.astype(np.float32 if seed % 2 else np.float64)
    w = r.uniform(0.2, 3.0, n) if seed % 5 == 0 else None
    mu = X.astype(np.float64).mean(0) if X.dtype == np.float32 else None
    if mu is None:
        X = X - X.mean(0)
    lab = r.integers(k, size=n).astype(np.int32)
    lab[:k] = np.arange(k)
    fixed = lab.copy()  # core.run: the final partition, in place
    core.run(X, w, fixed, k, None, {"algorithm": "sequential", "shifted": True}, None, mu)
    return X, w, mu, k, [lab, fixed]


def _codes(X, w, mu, labels, k, device, prec, block=97, ops=None):
    ops = ops or _kernels(device)
    data = DeviceData(X, w, mu, torch.device(device))
    st = State(data, labels, k, True, ops, 4096)
    scr = Screen(st, prec, ops.screen)
    out = []
    for lo, hi, rows in data.chunks():
        for b0 in range(0, hi - lo, block):
            ri = torch.arange(b0, min(hi - lo, b0 + block), device=device)
            a, to, und, _ = decide(st, scr, rows, lo, ri, 1.0, True)
            out.append(torch.where(to != a, 1, torch.where(und, 2, 0)))
    return torch.cat(out).cpu().numpy().astype(np.uint8)


def _check_classify(seeds, device, precs):
    seen = set()
    for seed in seeds:
        X, w, mu, k, parts = _partitions(seed)
        for lab in parts:
            ref = core.hartigan_classify(X, w, lab, k, True, 1, mu)
            seen.update(np.unique(ref).tolist())
            for prec in precs:
                got = _codes(X, w, mu, lab, k, device, prec)
                assert np.array_equal(got, ref), (seed, prec, np.flatnonzero(got != ref)[:10])
    assert seen == {0, 1, 2}  # every code occurred


def test_classify_matches_core():
    _check_classify(range(24), "cpu", ["bf16", "fp32"])


@pytest.mark.gpu
def test_classify_matches_core_gpu():
    _check_classify(range(120), "cuda", ["bf16", "tf32", "fp32"])


def _check_sound(device, prec, seeds, scale=1.0):
    """Every pair with exact screen cost <= T' is a candidate (T': per row,
    the third smallest cost -- many pairs right at the threshold).
    ``scale``: tiny data, whose screen values underflow float32."""
    ops = _kernels(device)
    for seed in seeds:
        r = np.random.default_rng(seed)
        n, d, k = 700, int(r.choice([2, 31, 128, 300, 1000])), int(r.integers(3, 300))
        X = r.normal(size=(n, d)) * r.choice([1.0, 100.0]) + r.choice([0.0, 50.0])
        X = (X * scale).astype(np.float32)
        lab = r.integers(k, size=n).astype(np.int32)
        lab[:k] = np.arange(k)
        data = DeviceData(X, None, X.astype(np.float64).mean(0), torch.device(device))
        st = State(data, lab, k, True, ops, 4096)
        scr = Screen(st, prec, ops.screen)
        rows = next(data.chunks())[2]
        xc = ldx(rows, data.mu)
        xp, q, en, xhn = ops.operands(rows, data.mu, torch.arange(n, device=device), scr.L, prec)
        E = _bound(scr, q, en, xhn)
        psi = st.W / (st.W + 1.0)
        c = psi[None, :] * ((xc[:, None, :] - st.C[None, :, :]) ** 2).sum(2)
        own = st.labels.long()
        c[torch.arange(n, device=device), own] = np.inf
        Tp = torch.kthvalue(c, 3, dim=1).values
        rr, jj = scr.fn(xp, scr.Wh, q.to(torch.float32), scr.psi, scr.t,
                        _up32((Tp * (1 + 1e-12) + E) * (1 + 2**-40)), own.int(), prec)  # fmt: skip
        got = torch.zeros(n, k, dtype=torch.bool, device=device)
        got[rr, jj] = True
        need = c <= Tp[:, None]
        assert not (need & ~got).any(), (seed, prec)
        assert need.sum() >= 3 * n


@pytest.mark.parametrize("prec", ["bf16", "tf32", "fp32"])
def test_screen_sound(prec):
    _check_sound("cpu", prec, range(6))


@pytest.mark.gpu
@pytest.mark.parametrize("prec", ["bf16", "tf32", "fp32"])
def test_screen_sound_gpu(prec):
    _check_sound("cuda", prec, range(40))


# ---- data so small that the screen's float32 values underflow --------------
_TINY = (2.0**-56, 2.0**-64, 2.0**-72, 2.0**-76, 2.0**-80)


@pytest.mark.parametrize("prec", ["bf16", "tf32", "fp32"])
def test_screen_sound_tiny(prec):
    """The bound's absolute term ``A`` covers float32 underflow (gradual on
    the CPU; tensor cores may flush): without it, needed clusters of data at
    ``2^-72`` to ``2^-80`` would be pruned."""
    for scale in _TINY:
        _check_sound("cpu", prec, range(4), scale)


@pytest.mark.gpu
@pytest.mark.parametrize("prec", ["bf16", "tf32", "fp32"])
def test_screen_sound_tiny_gpu(prec):
    for scale in _TINY:
        _check_sound("cuda", prec, range(12), scale)


def _check_classify_tiny(seeds, device, precs):
    """The classification of tiny centred data (``2^-56`` to ``2^-78``:
    screen values below float32's normal range) is the core's."""
    for seed in seeds:
        r = np.random.default_rng(seed)
        n, d, k = int(r.integers(100, 600)), int(r.choice([2, 5, 16, 40])), int(r.integers(3, 40))
        scale = 2.0 ** -int(r.choice([56, 64, 70, 72, 74, 76, 78]))
        X = r.normal(size=(n, d)) + r.normal(size=(k, d))[r.integers(k, size=n)] * 3
        if seed % 3 == 0:  # ties and duplicates
            X = np.round(X * 2)
        X = X * scale
        X = X - X.mean(0)
        w = r.uniform(0.2, 3.0, n) if seed % 4 == 0 else None
        lab = r.integers(k, size=n).astype(np.int32)
        lab[:k] = np.arange(k)
        fixed = lab.copy()
        core.run(X, w, fixed, k, None, {"algorithm": "sequential", "shifted": True}, None, None)
        for part in (lab, fixed):
            if np.bincount(part, minlength=k).min() == 0:
                continue
            ref = core.hartigan_classify(X, w, part, k, True, 1, None)
            for prec in precs:
                got = _codes(X, w, None, part, k, device, prec)
                assert np.array_equal(got, ref), (seed, prec, np.flatnonzero(got != ref)[:10])


def test_classify_tiny():
    _check_classify_tiny(range(40), "cpu", ["bf16", "fp32"])


@pytest.mark.gpu
def test_classify_tiny_gpu():
    _check_classify_tiny(range(120), "cuda", ["bf16", "tf32", "fp32"])


# log10 ranges of tiny weights: subnormal, near the normal minimum, wide
# (W_a - w cancels), tiny normal weights (with tiny data: costs underflow)
_TINY_W = ((-323.5, -305.0), (-307.0, -290.0), (-320.0, 2.0), (-300.0, -280.0))


def _check_classify_tiny_weights(seeds, device, precs):
    """Tiny and subnormal weights, weights more than 2^53 apart: the codes
    are the core's (absolute terms of the costs, DESIGN.md 3), and codes 0
    and 1 agree with the exact check."""
    cases = [  # the core's tests (test_underflow.py): W_a - w cancels; w = 5e-324
        (np.array([[0.0], [100.0], [1e-9]]), np.array([1.0, 1e-20, 1.0]), np.array([0, 0, 1]), 2),
        (np.array([[0.0], [0.4], [0.01], [5.0], [5.1]]), np.full(5, 5e-324),
         np.array([0, 0, 1, 2, 2]), 3),
    ]  # fmt: skip
    for seed in seeds:
        r = np.random.default_rng(seed)
        n, d, k = int(r.integers(60, 300)), int(r.choice([1, 2, 6])), int(r.choice([3, 5, 40]))
        X = r.normal(size=(k, d))[r.integers(k, size=n)] * 3 + r.normal(size=(n, d))
        X = X * 10.0 ** r.uniform(-12, 1)
        lo, hi = _TINY_W[seed % len(_TINY_W)]
        lab = r.integers(k, size=n)
        lab[:k] = np.arange(k)
        cases.append((X, 10.0 ** r.uniform(lo, hi, n), lab, k))
    for c, (X, w, lab, k) in enumerate(cases):
        lab = lab.astype(np.int32)
        ref = core.hartigan_classify(X, w, lab, k, True, 1, None)
        viol = ExactPartition(X, lab, k, w).violations()
        assert not viol[ref == 0].any() and viol[ref == 1].all(), c
        for prec in precs:
            got = _codes(X, w, None, lab, k, device, prec)
            assert np.array_equal(got, ref), (c, prec, np.flatnonzero(got != ref)[:10])


def test_classify_tiny_weights():
    _check_classify_tiny_weights(range(16), "cpu", ["bf16", "fp32"])


@pytest.mark.gpu
def test_classify_tiny_weights_gpu():
    _check_classify_tiny_weights(range(64), "cuda", ["bf16", "tf32", "fp32"])


def _overflow_data(kind, r, n, d, k):
    """Blobs whose squared distances overflow float64: all ("1e154",
    "1e200", "1e300") or some -- a quarter of the rows at 1e160 ("rows"),
    one far group ("far"), one coordinate at 1e154 ("dims")."""
    X = r.normal(size=(k, d))[r.integers(k, size=n)] * 3 + r.normal(size=(n, d))
    if kind == "rows":
        return X * np.where(r.random((n, 1)) < 0.25, 1e160, 1.0)
    if kind == "far":
        X[: n // 5] += 1e155
        return X
    if kind == "dims":
        X[:, 0] *= 1e154
        return X
    return X * float(kind)


def _check_classify_overflow(seeds, device, precs):
    """The classification where squared distances overflow (an infinite
    distance, cost or bound decides nothing: undecided) is the core's."""
    kinds = ("1e154", "1e200", "1e300", "rows", "far", "dims")
    for seed in seeds:
        r = np.random.default_rng(seed)
        n, d = int(r.integers(100, 400)), int(r.choice([2, 6, 40]))
        k = int(r.choice([5, 40]))  # the fused kernels: every cluster / the screen
        X = _overflow_data(kinds[seed % len(kinds)], r, n, d, k)
        w = r.uniform(0.1, 3.0, n) if seed % 4 >= 2 else None
        lab = r.integers(k, size=n).astype(np.int32)
        lab[:k] = np.arange(k)
        fixed = lab.copy()
        core.run(X, w, fixed, k, None, {"algorithm": "sequential", "shifted": True}, None, None)
        for part in (lab, fixed):
            if np.bincount(part, minlength=k).min() == 0:
                continue
            ref = core.hartigan_classify(X, w, part, k, True, 1, None)
            for prec in precs:
                got = _codes(X, w, None, part, k, device, prec)
                assert np.array_equal(got, ref), (seed, prec, np.flatnonzero(got != ref)[:10])


def test_classify_overflow():
    _check_classify_overflow(range(12), "cpu", ["bf16"])


def _check_classify_nan(seeds, device, precs):
    """Rows with NaN / inf coordinates (NaN centroids): the scales and error
    radii ignore NaN as the core's maxima do, and the codes are the core's."""
    for seed in seeds:
        r = np.random.default_rng(seed)
        n, d, k = int(r.integers(100, 500)), int(r.choice([2, 7, 40])), int(r.choice([4, 40]))
        X = r.normal(size=(k, d))[r.integers(k, size=n)] * 3 + r.normal(size=(n, d))
        for v in (np.nan, np.inf, -np.inf)[: 1 + seed % 3]:
            X[r.integers(n, size=max(1, n // 60)), r.integers(d)] = v
        X = X.astype(np.float32 if seed % 2 else np.float64)
        w = r.uniform(0.1, 3.0, n) if seed % 4 >= 2 else None
        lab = r.integers(k, size=n).astype(np.int32)
        lab[:k] = np.arange(k)
        mu = np.zeros(d) if X.dtype == np.float32 else None
        ref = core.hartigan_classify(X, w, lab, k, True, 1, mu)
        for prec in precs:
            got = _codes(X, w, mu, lab, k, device, prec)
            assert np.array_equal(got, ref), (seed, prec, np.flatnonzero(got != ref)[:10])


def test_classify_nan():
    _check_classify_nan(range(12), "cpu", ["bf16"])


@pytest.mark.gpu
def test_classify_nan_gpu():
    _check_classify_nan(range(36), "cuda", ["bf16", "tf32", "fp32"])


@pytest.mark.gpu
def test_classify_overflow_gpu():
    _check_classify_overflow(range(48), "cuda", ["bf16", "tf32", "fp32"])


def _check_classify_huge_weights(seeds, device, precs):
    """Weights from 1e250 to 1e307, alone or mixed with ordinary ones: the
    removal factors and cost bounds overflow (thr = inf allows nothing, a
    float32 threshold inf would pass the screen's padding columns j >= k),
    and the codes are the core's.  On the GPU also with the PyTorch kernels
    (their screen and candidates)."""
    kernels = [_kernels(device)] + ([_ops] if _kernels(device) is not _ops else [])
    for seed in seeds:
        r = np.random.default_rng(seed)
        n, d = int(r.integers(6, 300)), int(r.choice([1, 2, 3, 40]))
        k = int(r.choice([2, 3, 5, 40]))  # 40: the fused kernels' screen
        n = max(n, 2 * k)
        X = r.normal(size=(k, d))[r.integers(k, size=n)] * 3 + r.normal(size=(n, d))
        X = X * 10.0 ** r.uniform(-3, 3, size=(n, 1) if seed % 2 else 1)
        w = 10.0 ** r.uniform(250, 307, n)
        if seed % 3 == 2:  # mixed with ordinary weights
            w = np.where(r.random(n) < 0.5, w, r.uniform(0.1, 3.0, n))
        lab = r.integers(k, size=n).astype(np.int32)
        lab[:k] = np.arange(k)
        fixed = lab.copy()
        core.run(X, w, fixed, k, None, {"algorithm": "sequential", "shifted": True}, None, None)
        for part in (lab, fixed):
            if np.bincount(part, minlength=k).min() == 0:
                continue
            ref = core.hartigan_classify(X, w, part, k, True, 1, None)
            for ops in kernels:
                for prec in precs:
                    got = _codes(X, w, None, part, k, device, prec, ops=ops)
                    bad = np.flatnonzero(got != ref)[:10]
                    assert np.array_equal(got, ref), (seed, ops.__name__, prec, bad)


def test_classify_huge_weights():
    _check_classify_huge_weights(range(30), "cpu", ["bf16", "fp32"])


@pytest.mark.gpu
def test_classify_huge_weights_gpu():
    _check_classify_huge_weights(range(60), "cuda", ["bf16", "tf32", "fp32"])
