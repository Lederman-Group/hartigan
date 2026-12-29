# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""The ``"cuda"`` backend object (no PyTorch import until a run)."""

from __future__ import annotations

import contextlib
import functools
import importlib.util
import sys
import time
from importlib import metadata

import numpy as np

_ASSIGN_WORK = 1 << 27  # n k d of the smallest assignment run on the device
_INSTALL = (
    "hartigan-gpu needs PyTorch >= 2.6 with CUDA: install it for your CUDA version from "
    "https://pytorch.org, or pip install 'hartigan-gpu[cuda]' for PyPI's default build"
)


#: the problem ``CUDABackend.describe()`` asks ``explain_preference`` about
_REFERENCE_PROBLEM = {
    "algorithm": "hogwild",
    "dtype": np.float32,
    "n_samples": 10**6,
    "n_features": 128,
    "n_clusters": 1024,
    "weighted": False,
}


def _on_device(device):
    """Make ``device`` the current CUDA device for the duration of a call (Triton
    kernels, CUDA events and ``torch.cuda.synchronize()`` act on the current
    device); the caller's current device is restored afterwards."""
    import torch

    dev = torch.device(device)
    return torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext()


def _cuda_ready() -> bool:
    """A CUDA device is usable (cheap when PyTorch is not installed)."""
    if importlib.util.find_spec("torch") is None:
        return False
    import torch

    return bool(torch.cuda.is_available())


def _sci(x: float) -> str:
    """``1.2e9`` for 1.2e+09 (two significant digits)."""
    return f"{x:.2g}".replace("e+0", "e").replace("e+", "e").replace("e-0", "e-")


@functools.cache
def _version_items() -> tuple[tuple[str, str | None], ...]:
    import torch

    from . import __version__

    triton = getattr(sys.modules.get("triton"), "__version__", None)
    if triton is None and importlib.util.find_spec("triton") is not None:
        for dist in ("triton", "pytorch-triton"):
            try:
                triton = metadata.version(dist)
                break
            except metadata.PackageNotFoundError:
                continue
    cuda = torch.version.cuda
    return (
        ("hartigan-gpu", str(__version__)),
        ("torch", str(torch.__version__)),  # a plain str, not torch's TorchVersion
        ("triton", None if triton is None else str(triton)),
        ("cuda", None if cuda is None else str(cuda)),  # PyTorch's CUDA runtime
    )


def _runtime(device) -> dict:
    """``fit_info_["gpu"]`` entries of the device and the software (plain
    Python values only: a fitted model loads without PyTorch)."""
    import torch

    dev = torch.device(device)
    cc = None
    if dev.type == "cuda":
        major, minor = torch.cuda.get_device_capability(dev)
        cc = f"{int(major)}.{int(minor)}"
    return {"compute_capability": cc, "versions": dict(_version_items())}


def _phases(info: dict, total: float, device: str) -> list[dict]:
    """Where a hogwild run's parts ran (``info["phases"]``, read by
    ``hartigan``): the device, and the CPU backend for the polish of
    streamed data and for ``k == 1`` / ``k == n``."""
    gpu = info.get("gpu")
    if not isinstance(gpu, dict):  # k == 1 or k == n: the CPU backend's exact phase
        return [{"device": "cpu", "time_s": total}]
    if gpu.get("placement") == "streamed" and info.get("n_polish"):
        on_device = min(float(gpu.get("time_s", total)), total)  # measured before the polish
        return [
            {"device": device, "time_s": on_device},
            {"phase": "polish", "device": "cpu", "time_s": total - on_device},
        ]
    return [{"device": device, "time_s": total}]


class CUDABackend:
    """``algorithm="hogwild"`` on a CUDA device, decisions identical to the
    CPU backend's.

    Options (keyword-only):

    * ``device`` -- a torch device (default ``"cuda"``: the current CUDA
      device); ``"cpu"`` runs the same code on PyTorch's CPU backend (slow,
      for testing);
    * ``storage`` -- format of the rows on the device: ``None`` (the
      input's, float32 or float64), or ``"uint8"``, ``"float16"``,
      ``"bfloat16"``, ``"float32"``, ``"float64"``, checked on every value
      (an error if any value would change).  The storage never changes a
      result, only memory and speed; the format used is reported in
      ``fit_info_["gpu"]["storage"]``;
    * ``precision`` -- the screen's arithmetic: ``"auto"``, ``"bf16"``,
      ``"tf32"``, ``"fp32"`` (decisions are identical; speed differs);
    * ``placement`` -- ``"auto"``, ``"resident"`` or ``"streamed"`` (rows in
      host memory, copied chunk by chunk);
    * ``kernels`` -- ``"auto"`` (Triton on CUDA devices of compute
      capability >= 8.0 if installed, else PyTorch), ``"triton"`` or ``"torch"``;
    * ``min_work`` -- the opt-in ``backend="auto"`` picks this backend only
      for problems with ``n_samples * n_clusters * n_features >= min_work``
      (and a CUDA device present); :meth:`explain_preference` says why or
      why not (``fit_info_["backend_choice"]``).

    A fit on this backend reports ``fit_info_["gpu"]``: ``device`` (its
    name), ``compute_capability`` (e.g. ``"8.0"``; ``None`` off CUDA),
    ``storage``, ``placement``, ``precision``, ``kernels``,
    ``screen_tiles``, ``screened_rows``, ``exact_pairs``, ``time_s`` (on the
    device), ``peak_memory_bytes`` (CUDA: PyTorch's peak allocated memory on
    the device in this process, ``torch.cuda.max_memory_allocated``; it is not
    reset by the fit, so call ``torch.cuda.reset_peak_memory_stats`` first to
    measure one fit) and ``versions``
    (``hartigan-gpu``, ``torch``, ``triton`` or ``None``, ``cuda``: PyTorch's
    CUDA runtime), all plain Python values; ``fit_info_["phases"]`` shows
    which parts of the fit ran on the CPU.

    Register a configured instance under another name to use it from
    :class:`hartigan.HartiganKMeans`::

        from hartigan.backends import register_backend
        from hartigan_gpu import CUDABackend

        register_backend(CUDABackend(name="cuda-tf32", precision="tf32"))
        HartiganKMeans(8, algorithm="hogwild", backend="cuda-tf32")
    """

    priority = 10
    interface_version = 1  # hartigan.backends.BACKEND_INTERFACE implemented

    def __init__(
        self,
        *,
        name: str = "cuda",
        device: str = "cuda",
        storage: str | None = None,
        precision: str = "auto",
        placement: str = "auto",
        kernels: str = "auto",
        min_work: float = 2.0**33,
    ) -> None:
        self.name = name
        self.min_work = float(min_work)
        self.options = {
            "device": device,
            "storage": storage,
            "precision": precision,
            "placement": placement,
            "kernels": kernels,
        }

    @property
    def device(self) -> str:
        """Where this backend computes, for ``fit_info_["phases"]``:
        ``"cuda"``, or e.g. ``"cpu (PyTorch)"`` for ``device="cpu"``."""
        kind = str(self.options["device"]).split(":")[0]
        return kind if kind == "cuda" else f"{kind} (PyTorch)"

    def supports(self, *, algorithm, dtype, n_samples, n_features, n_clusters, weighted) -> bool:
        return algorithm == "hogwild" and np.dtype(dtype) in (np.float32, np.float64)

    def prefers(self, *, algorithm, dtype, n_samples, n_features, n_clusters, weighted) -> bool:
        """``backend="auto"``: large problems only, and only with a device."""
        work = float(n_samples) * float(n_clusters) * float(n_features)
        return work >= self.min_work and _cuda_ready()

    def explain_preference(
        self, *, algorithm, dtype, n_samples, n_features, n_clusters, weighted
    ) -> str:
        """Why ``backend="auto"`` takes this backend or not (the answers of
        :meth:`supports` and :meth:`prefers`; imports PyTorch only when
        :meth:`prefers` did)."""
        if algorithm != "hogwild":
            return f"runs algorithm='hogwild' only, not {algorithm!r}"
        if np.dtype(dtype) not in (np.float32, np.float64):
            return f"runs float32 and float64 data only, not {np.dtype(dtype).name}"
        work = float(n_samples) * float(n_clusters) * float(n_features)
        if work < self.min_work:
            return f"n*k*d = {_sci(work)} < min_work {_sci(self.min_work)}"
        size = f"n*k*d = {_sci(work)} >= min_work {_sci(self.min_work)}"
        if importlib.util.find_spec("torch") is None:
            return f"{size}, but PyTorch is not installed"
        if not _cuda_ready():
            return f"{size}, but no CUDA device is available (torch.cuda.is_available() is False)"
        return f"{size} and a CUDA device is available"

    def describe(self) -> dict:
        """For :func:`hartigan.show_config`: the options, the versions
        (``hartigan-gpu``, ``torch``, ``triton``, ``cuda``: PyTorch's CUDA
        runtime), the CUDA devices (name, compute capability, memory) and
        what ``backend="auto"`` decides for a reference problem (hogwild,
        float32, n = 10^6, d = 128, k = 1024).
        Imports PyTorch if it is installed; plain Python values only."""
        from . import __version__

        out: dict = {"options": dict(self.options), "min_work": self.min_work}
        if importlib.util.find_spec("torch") is None:
            out["versions"] = {"hartigan-gpu": str(__version__), "torch": None}
            out["devices"] = []
        else:
            import torch

            out["versions"] = dict(_version_items())
            out["devices"] = [
                {
                    "index": i,
                    "name": str(p.name),
                    "compute_capability": f"{int(p.major)}.{int(p.minor)}",
                    "memory_bytes": int(p.total_memory),
                }
                for i, p in (
                    (i, torch.cuda.get_device_properties(i))
                    for i in range(torch.cuda.device_count() if torch.cuda.is_available() else 0)
                )
            ]
        ref = _REFERENCE_PROBLEM
        out["auto_reference"] = {
            "problem": "algorithm='hogwild', float32, n=1e6, d=128, k=1024",
            "prefers": bool(self.prefers(**ref)),
            "note": self.explain_preference(**ref),
        }
        return out

    def run(self, X, sample_weight, labels, n_clusters, params, *, init_centers=None,
            callback=None, mu=None):  # fmt: skip
        from hartigan._backends import CPUBackend

        algorithm = params.get("algorithm")
        if algorithm == "sequential":  # exact resumption (hartigan._kmeans._exact_finish)
            t0 = time.perf_counter()
            res = CPUBackend().run(X, sample_weight, labels, n_clusters, params,
                                   init_centers=init_centers, callback=callback, mu=mu)  # fmt: skip
            res.info["phases"] = [{"device": "cpu", "time_s": time.perf_counter() - t0}]
            return res
        if algorithm != "hogwild":
            raise ValueError(f"backend {self.name!r} runs algorithm='hogwild' only")
        if importlib.util.find_spec("torch") is None:
            raise ImportError(_INSTALL)
        import torch

        if torch.device(self.options["device"]).type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                f"backend {self.name!r}: no CUDA device is available "
                "(torch.cuda.is_available() is False); use backend='cpu'"
            )
        from ._hogwild import hogwild

        lab = np.ascontiguousarray(labels, dtype=np.int32)
        t0 = time.perf_counter()
        with _on_device(self.options["device"]):
            res = hogwild(X, sample_weight, lab, int(n_clusters), dict(params), callback, mu,
                          self.options)  # fmt: skip
        total = time.perf_counter() - t0
        if isinstance(res.info.get("gpu"), dict):
            res.info["gpu"].update(_runtime(self.options["device"]))
        res.info["phases"] = _phases(res.info, total, self.device)
        return res

    def assign_nearest(self, X, C, *, mu=None, n_threads=None):
        """The core's ``assign_nearest`` (nearest centre, lowest index on
        ties, and its squared distance), bit for bit, on the device; ``None``
        (the core's) for problems of ``n k d < 2^27`` or without a device.
        ``hartigan`` uses it for the initial and the final assignment."""
        n, d = X.shape
        work = float(n) * float(C.shape[0]) * float(d)
        if n == 0 or d == 0 or work < self.options.get("assign_work", _ASSIGN_WORK):
            return None
        if importlib.util.find_spec("torch") is None:
            return None
        import torch

        if torch.device(self.options["device"]).type == "cuda" and not torch.cuda.is_available():
            return None
        from ._assign import assign_nearest

        with _on_device(self.options["device"]):
            return assign_nearest(X, C, mu, self.options)

    def hartigan_classify(self, X, sample_weight, labels, n_clusters, *, shifted, mu=None,
                          n_threads=None):  # fmt: skip
        """The core's ``hartigan_classify`` (per row: 0 certainly no improving
        transfer, 1 a certainly improving one, 2 undecided), bit for bit, on
        the device; ``None`` (the core's) for problems of ``n k d < 2^27``,
        ``k == 1`` or ``k == n``, or without a device.  ``hartigan`` uses it
        for the exact check of ``labels_`` after the final assignment."""
        n, d = X.shape
        k = int(n_clusters)
        work = float(n) * float(k) * float(d)
        if d == 0 or not 1 < k < n or work < self.options.get("assign_work", _ASSIGN_WORK):
            return None
        if importlib.util.find_spec("torch") is None:
            return None
        import torch

        if torch.device(self.options["device"]).type == "cuda" and not torch.cuda.is_available():
            return None
        lab = np.ascontiguousarray(labels, dtype=np.int32)
        if lab.shape != (n,) or lab.min() < 0 or lab.max() >= k:
            raise ValueError("labels: wrong length or out of range")
        if np.bincount(lab, minlength=k).min() == 0:
            raise ValueError("partition has an empty cluster")
        from ._decide import classify_rows

        with _on_device(self.options["device"]):
            return classify_rows(X, sample_weight, lab, k, bool(shifted), mu, self.options)

    def __repr__(self) -> str:
        opts = ", ".join(f"{k}={v!r}" for k, v in self.options.items())
        return f"CUDABackend(name={self.name!r}, {opts})"
