# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
import importlib.util

import pytest

torch = pytest.importorskip("torch")

CUDA = torch.cuda.is_available()
# the GPU tests' kernels: Triton where the backend uses it by default (sm_80+
# with Triton installed), else the PyTorch kernels (e.g. V100, no Triton)
KERNELS = "torch"
if CUDA and importlib.util.find_spec("triton") is not None:
    from hartigan_gpu._hogwild import triton_auto

    KERNELS = "triton" if triton_auto(torch.device("cuda")) else "torch"


def pytest_collection_modifyitems(config, items):
    if CUDA:
        return
    skip = pytest.mark.skip(reason="needs a CUDA device")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)


def engines(gpu: bool):
    """Backend configurations under test: PyTorch on the CPU, or (``gpu``)
    the device's kernels in every precision (and the PyTorch ones in bf16)."""
    from hartigan_gpu import CUDABackend

    if not gpu:
        return [("cpu-torch", CUDABackend(device="cpu", kernels="torch"))]
    out = []
    for prec in ("bf16", "tf32", "fp32"):
        out.append((f"cuda-{KERNELS}-{prec}", CUDABackend(kernels=KERNELS, precision=prec)))
    if KERNELS == "triton":
        out.append(("cuda-torch-bf16", CUDABackend(kernels="torch", precision="bf16")))
    return out
