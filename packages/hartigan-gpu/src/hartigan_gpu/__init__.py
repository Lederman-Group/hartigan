# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""hartigan-gpu: a CUDA backend for :mod:`hartigan`.

Runs ``HartiganKMeans(algorithm="hogwild")`` (mini-batch Hartigan) on a GPU
with decisions identical to the CPU backend: same random draws, same
transfers, same partitions, bit for bit.  Installed, it registers the
backend ``"cuda"`` (entry point ``hartigan.backends``), which runs when
named or under the opt-in ``backend="auto"`` (``hartigan``'s default
``"cpu"`` never uses it)::

    from hartigan import HartiganKMeans

    km = HartiganKMeans(1024, algorithm="hogwild", backend="cuda").fit(X)

Importing this package does not import PyTorch; a run does.
"""

from ._backend import CUDABackend

__version__ = "0.1.0a1"
__all__ = ["CUDABackend", "__version__", "make_backend"]


def make_backend() -> CUDABackend:
    """The entry point of the ``hartigan.backends`` group."""
    return CUDABackend()
