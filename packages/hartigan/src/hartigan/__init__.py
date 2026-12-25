# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""hartigan: Hartigan-type k-means with a scikit-learn compatible API.

The algorithms run in a compiled Cython/C core (:mod:`hartigan._dispatch`);
the Hartigan-Wong presets that reproduce R and the 1979 paper use the
clean-room engine of the ``hartigan-wong`` package.

Main entry points
-----------------
* :class:`HartiganKMeans` - scikit-learn estimator.
* :class:`HartiganVersionWarning` - a pickled model loaded by another version.
* :func:`hartigan_kmeans` - functional interface.
* :func:`kmeans_plusplus` - greedy k-means++ seeding.
* :func:`hartigan_violations`, :func:`is_hartigan_stable` - fixed-point checks.
* :mod:`hartigan.backends` - backend registry (extension point).
* :mod:`hartigan.reference` - slow pure-Python reference implementations.
"""

from __future__ import annotations

import logging
from typing import Any

from . import _threads
from ._kmeans import (
    ALGORITHMS,
    HartiganKMeans,
    HartiganVersionWarning,
    hartigan_kmeans,
    hartigan_violations,
    is_hartigan_stable,
    kmeans_plusplus,
)
from ._version import __version__

# threadpoolctl sees (and limits) the native thread pool
_threads.register_threadpoolctl()
# fits log to logging.getLogger("hartigan") (INFO: the backend; DEBUG: the
# resolved options); silent unless the application configures logging
logging.getLogger(__name__).addHandler(logging.NullHandler())

__all__ = [
    "ALGORITHMS",
    "HartiganKMeans",
    "HartiganVersionWarning",
    "__version__",
    "hartigan_kmeans",
    "hartigan_violations",
    "is_hartigan_stable",
    "kmeans_plusplus",
    "show_config",
]


def _backend_line(b: dict[str, Any]) -> str:
    """One printed line of ``show_config()["backends"]``."""
    line = f"{b['name']} (priority {b['priority']}, interface {b['interface']}"
    line += ")" if b["interface_ok"] else ": does not match this hartigan)"
    if "versions" in b:
        line += ": " + ", ".join(f"{k} {v}" for k, v in b["versions"].items())
    if "devices" in b:
        devs = [f"{d['name']} (compute capability {d['compute_capability']})" for d in b["devices"]]
        line += "; devices: " + (", ".join(devs) or "none")
    if "auto_reference" in b:
        ref = b["auto_reference"]
        line += f"; backend='auto' for {ref['problem']}: {ref['note']}"
    if "describe_error" in b:
        line += f"; describe() raised {b['describe_error']}"
    return line


def show_config() -> dict[str, object]:
    """Return (and print) build/runtime information useful in bug reports.

    Besides the compiled core, its threads and the environment variables
    that affect them, ``"backends"`` lists the registered backends in the
    order ``backend="auto"`` asks them (name, priority, backend interface
    and whether it matches this ``hartigan``, and what the backend's
    optional ``describe()`` reports: for ``hartigan-gpu`` the PyTorch,
    Triton and CUDA versions, the CUDA devices with their compute
    capability, and what ``backend="auto"`` decides for a reference
    problem), and ``"backend_load_errors"`` the entry points of the
    ``hartigan.backends`` group that failed to load.  Only a registered
    backend's ``describe()`` may import its libraries (PyTorch for
    ``hartigan-gpu``)."""
    import os
    import platform

    from . import _backends, _dispatch, _threads

    core = _dispatch.core
    info: dict[str, object] = {
        "version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "core": _dispatch.core_name(core),
        "variant": core.variant,
        "available_variants": _dispatch.available_variants(),
        "threading": _dispatch.builtin_core.threading_layer,
        "default_threads": _threads.default_threads(),
        "usable_cpus": _threads.cpu_count(),
        "threadpoolctl_controller": bool(_threads._registered),
        "wait_spin_rounds": _dispatch.builtin_core.wait_spin_rounds(),
        "cpu_features": dict(_dispatch._core_baseline.cpu_features()),
        "HARTIGAN_ARCH": os.environ.get("HARTIGAN_ARCH"),
        "HARTIGAN_NUM_THREADS": os.environ.get("HARTIGAN_NUM_THREADS"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "HARTIGAN_WAIT_POLICY": os.environ.get("HARTIGAN_WAIT_POLICY"),
        "OMP_WAIT_POLICY": os.environ.get("OMP_WAIT_POLICY"),
        "HARTIGAN_SPIN_ROUNDS": os.environ.get("HARTIGAN_SPIN_ROUNDS"),
    }
    _backends.list_backends()  # the entry points (records their load errors)
    backends = []
    for be in sorted(_backends._registry.values(), key=lambda b: -getattr(b, "priority", 0)):
        entry: dict[str, Any] = {
            "name": be.name,
            "priority": getattr(be, "priority", 0),
            "interface": getattr(be, "interface_version", None),
            "interface_ok": _backends._mismatch(be) is None,
        }
        describe = getattr(be, "describe", None)
        if callable(describe):
            try:
                entry.update(describe())
            except Exception as exc:  # third-party code: report, do not fail
                entry["describe_error"] = f"{type(exc).__name__}: {exc}"
        backends.append(entry)
    info["backends"] = backends
    info["backend_load_errors"] = dict(_backends._load_errors)
    for k, v in info.items():
        if k == "backends":
            for i, b in enumerate(backends):  # continuation lines under the first
                print(f"{k:>20}: {_backend_line(b)}" if i == 0 else f"{'':>22}{_backend_line(b)}")
        else:
            print(f"{k:>20}: {v}")
    return info
