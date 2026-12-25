# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Storage: the input's format by default; an explicit one is checked on every
value (block by block), refused if any value would change."""

import numpy as np
import pytest
import torch

from conftest import CUDA
from hartigan_gpu import _data
from hartigan_gpu._data import STORAGES, choose_storage


def _fits(X: np.ndarray, dt: torch.dtype) -> bool:
    """One check of all values."""
    x = torch.from_numpy(X)
    if dt == torch.uint8:
        ok = bool(((x >= 0) & (x <= 255) & (x == torch.round(x))).all())
        return ok and not bool(torch.signbit(x).any())
    return bool((x.to(dt).to(x.dtype) == x).all())


def _inputs(seed: int) -> np.ndarray:
    with np.errstate(over="ignore"):  # overflow to inf is part of the test
        return _raw_inputs(seed)


def _raw_inputs(seed: int) -> np.ndarray:
    """Byte-valued, half/bfloat16-valued, float32-valued and general data,
    with an optional single counterexample anywhere (also in the last
    block)."""
    r = np.random.default_rng(seed)
    n, d = int(r.integers(1, 400)), int(r.integers(1, 70))
    kind = seed % 5
    X = r.integers(0, 256, size=(n, d)).astype(np.float64)
    if kind == 1:
        X = X.astype(np.float16).astype(np.float64) * r.choice([1.0, 1e-3, 1e3])
        X = (X * r.normal(size=X.shape)).astype(np.float16).astype(np.float64)
    elif kind == 2:
        X = (
            torch.from_numpy(r.normal(size=(n, d))).to(torch.bfloat16).double().numpy() * 2.0**100
        )  # beyond float16
    elif kind == 3:
        X = r.normal(size=(n, d)).astype(np.float32).astype(np.float64)
    elif kind == 4:
        X = r.normal(size=(n, d)) * 10.0 ** r.integers(-40, 40)
    odd = [-0.0, 0.5, 256.0, -1.0, np.nan, np.inf, 65520.0, 1e-8, 3.0e38, 1e300, 2.0**-149]
    if seed % 3:  # one counterexample (or harmless value) at a random place
        X.reshape(-1)[int(r.integers(X.size))] = r.choice(odd)
    return np.ascontiguousarray(X.astype(np.float32) if seed % 2 and kind != 4 else X)


def _check(x, X):
    assert choose_storage(x, None) == x.dtype
    for name, dt in STORAGES.items():
        if dt == x.dtype or _fits(X, dt):
            assert choose_storage(x, name) == dt
        else:
            with pytest.raises(ValueError, match="not lossless"):
                choose_storage(x, name)


@pytest.mark.parametrize("block", [1 << 22, 7])
def test_storage_is_the_input_format_or_checked_on_every_value(monkeypatch, block):
    monkeypatch.setattr(_data, "_BLOCK", block)
    for seed in range(300):
        X = _inputs(seed)
        _check(torch.from_numpy(X), X)


def test_bad_storage_name():
    with pytest.raises(ValueError, match="storage must be"):
        choose_storage(torch.zeros(2), "auto")


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA, reason="needs a CUDA device")
def test_storage_check_on_device(monkeypatch):
    monkeypatch.setattr(_data, "_BLOCK", 7)
    for seed in range(300):
        X = _inputs(seed)
        _check(torch.from_numpy(X).cuda(), X)
