# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Backend registry: the extension point for alternative compute engines.

A *backend* runs one Hartigan-type local search from a given initial partition.
Initialisation, input validation, centring, ``n_init`` restarts, zero-weight
handling and the scikit-learn API are backend independent and live in
:mod:`hartigan._kmeans`.

The built-in ``"cpu"`` backend wraps the compiled core (:mod:`hartigan._dispatch`).  Third-party
distributions (for instance ``hartigan-gpu``) can plug in by

* calling :func:`register_backend` at import time, or
* declaring an entry point in the ``"hartigan.backends"`` group whose object is
  a zero-argument callable returning a :class:`Backend` instance::

      [project.entry-points."hartigan.backends"]
      cuda = "hartigan_gpu:make_backend"

Every backend declares the version of this interface it implements
(``interface_version``, compared with :data:`BACKEND_INTERFACE`; see
``docs/backends.md``).  A backend of another version is never run: naming
it raises a ``ValueError``, ``"auto"`` skips it with a ``RuntimeWarning``.

Backends are selected with ``HartiganKMeans(backend=...)``: by name (the
default is ``"cpu"``), or with the opt-in ``"auto"``, which picks the
highest-``priority`` registered backend whose :meth:`Backend.supports` accepts
the problem and that does not decline it through the optional method
``prefers(**problem) -> bool`` (e.g. a GPU backend declining problems too
small to pay for the device), falling back to ``"cpu"``.  ``prefers`` is not
consulted when a backend is selected by name.  ``fit_info_["backend_choice"]``
records the choice: the backend requested, the one that ran, why, and (for
``"auto"``) what every registered backend answered; the optional method
``explain_preference(**problem) -> str`` gives a backend's own reason (e.g.
"n*k*d = 1.2e9 < min_work 8.6e9").

A backend may also provide ``assign_nearest(X, C, *, mu, n_threads)`` ->
``(labels, mindist)`` or ``None`` (declined): the core's
``assign_nearest`` (nearest centre, lowest index on ties, and its squared
distance), bit for bit.  The initial labels and the final assignment of a
fit on that backend then use it.  The optional attribute ``device`` (a
short label such as ``"cuda"``) names where the backend computes in
``fit_info_["phases"]`` (default: the backend's name), and a result's
``info["phases"]`` can split a run by device (``docs/backends.md``).  The
optional method ``describe() -> dict`` adds the backend's own information
(versions, devices) to :func:`hartigan.show_config`.
Optional members do not change :data:`BACKEND_INTERFACE`.
"""

from __future__ import annotations

import contextlib
import os
import sys
import threading
import warnings
from dataclasses import dataclass, field
from importlib import metadata
from typing import Any, Protocol, runtime_checkable

import numpy as np

from . import _threads

__all__ = [
    "BACKEND_INTERFACE",
    "Backend",
    "BackendResult",
    "CPUBackend",
    "get_backend",
    "list_backends",
    "register_backend",
]

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__)) + os.sep

#: Code that only passes a call on to the package: scikit-learn's wrapper of
#: ``transform`` and ``fit_transform`` (``set_output``).
_PASS_THROUGH = (os.sep + os.path.join("sklearn", "utils", "_set_output.py"),)


def _stacklevel() -> int:
    """``stacklevel`` for :func:`warnings.warn` in the function that calls
    this one: the first frame outside the package (the caller's code), however
    many of the package's frames, and of code that only passes the call on,
    lie between."""
    frame = sys._getframe(1)
    level = 1
    while frame.f_back is not None and (
        frame.f_code.co_filename.startswith(_PACKAGE_DIR)
        or frame.f_code.co_filename.endswith(_PASS_THROUGH)
    ):
        frame = frame.f_back
        level += 1
    return level


#: Version of the backend interface: the :class:`Backend` protocol, the
#: conventions of ``run`` (its arguments, ``params`` and result) and the core
#: functions for backends (docs/backends.md).  Incremented on any change.
BACKEND_INTERFACE = 1


@dataclass
class BackendResult:
    """Result of a single local-search run (centred coordinates)."""

    centers: np.ndarray  # (k, d) float64
    labels: np.ndarray  # (n,) int32
    inertia: float
    n_iter: int
    converged: bool
    hartigan_stable: bool
    info: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Backend(Protocol):
    """Protocol every backend implements."""

    name: str
    priority: int
    # also: ``interface_version: int``, the BACKEND_INTERFACE it implements (a
    # literal; checked at selection, not here, so that a stale plugin gets a
    # clear message)

    def supports(
        self,
        *,
        algorithm: str,
        dtype: np.dtype,
        n_samples: int,
        n_features: int,
        n_clusters: int,
        weighted: bool,
    ) -> bool:
        """Whether this backend can run the given configuration."""

    def run(
        self,
        X: np.ndarray,
        sample_weight: np.ndarray | None,
        labels: np.ndarray,
        n_clusters: int,
        params: dict[str, Any],
        *,
        init_centers: np.ndarray | None = None,
        callback: Any = None,
        mu: np.ndarray | None = None,
    ) -> BackendResult:
        """Run the local search from ``labels`` (int32, every cluster non-empty).

        ``init_centers`` ((k, d) float64, centred like ``X``) is passed for
        the Hartigan-Wong engine only (``params["algorithm"] ==
        "hartigan-wong"``, with the preset's switches in ``params``), which
        starts from the nearest and second-nearest initial centres;
        ``labels`` is then only a placeholder.

        ``X`` is C-contiguous float32/float64.  float64 data are already
        centred; float32 data are not copied: the (centred) coordinates of a
        row are ``float64(x) - mu`` (``mu``: (d,) float64, given for float32
        data only), formed in float64.  Weights are float64 and strictly
        positive (zero-weight samples were removed).  ``params`` holds the
        keys documented in :class:`CPUBackend`, including one 64-bit key per
        random stream (``order_key``, ``hogwild_key``, ``smartigan_key``,
        ``refill_key``; see :mod:`hartigan._random`) and the iteration budget
        ``max_iter`` (the result's ``n_iter`` must not exceed it).
        """


class CPUBackend:
    """The compiled multi-threaded backend (always available): the active core of
    :mod:`hartigan._dispatch` (the built-in Cython core; tests may swap it with ``using_core``).

    ``params`` keys: ``algorithm`` ("sequential", "hartigan-wong", "hogwild",
    "smartigan", "smartigan*"), ``engine`` ("batched", "pointwise"),
    ``hogwild_engine`` ("direct", "gemm"; default "direct"),
    ``order``, ``max_iter``, ``tol``, ``tie_tol``, ``n_threads``,
    ``batch_fraction``, ``patience``, ``finish`` ("certify", "polish"),
    ``smartigan_sweeps``, the stream keys ``order_key``, ``hogwild_key``,
    ``smartigan_key``, ``refill_key``, and the Hartigan-Wong switches
    (``quick_transfer``, ``live_sets``, ``qtran_cap``, ``hw_tie_tol``,
    ``hw_cycle_detection``, ``hw_empty_error``, ``hw_fast_distances``).
    """

    name = "cpu"
    priority = 0
    interface_version = BACKEND_INTERFACE
    algorithms = (
        "sequential",
        "hartigan-wong",
        "hartigan-wong-r",
        "hartigan-wong-1979",
        "hogwild",
        "smartigan",
        "smartigan*",
    )

    @property
    def _core(self):
        from . import _dispatch

        return _dispatch.core

    @property
    def variant(self) -> str:
        return str(self._core.variant)

    def supports(
        self,
        *,
        algorithm: str,
        dtype: np.dtype,
        n_samples: int,
        n_features: int,
        n_clusters: int,
        weighted: bool,
    ) -> bool:
        if algorithm not in self.algorithms:
            return False
        if algorithm.startswith("hartigan-wong") and weighted:
            return False
        return np.dtype(dtype) in (np.dtype(np.float32), np.dtype(np.float64))

    def run(
        self,
        X,
        sample_weight,
        labels,
        n_clusters,
        params,
        *,
        init_centers=None,
        callback=None,
        mu=None,
    ):
        lab = np.ascontiguousarray(labels, dtype=np.int32).copy()
        if init_centers is not None:
            init_centers = np.ascontiguousarray(init_centers, dtype=np.float64)
        if X.dtype == np.float32:
            d = X.shape[1]
            mu = np.zeros(d) if mu is None else np.ascontiguousarray(mu, dtype=np.float64)
        else:
            mu = None
        gemm = params.get("algorithm") == "hogwild" and params.get("hogwild_engine") == "gemm"
        with _threads.blas_single_thread() if gemm else contextlib.nullcontext():
            centers, info = self._core.run(
                X, sample_weight, lab, int(n_clusters), init_centers, dict(params), callback, mu
            )
        return BackendResult(
            centers=np.asarray(centers),
            labels=lab,
            inertia=float(info["inertia"]),
            n_iter=int(info["n_iter"]),
            converged=bool(info["converged"]),
            hartigan_stable=bool(info["hartigan_stable"]),
            info=dict(info),
        )


_lock = threading.RLock()  # re-entrant: entry-point factories register backends
_registry: dict[str, Backend] = {}
_entry_points_loaded = False
#: entry points of the group that failed to load: name -> error (reported in
#: ``fit_info_["backend_choice"]`` of ``backend="auto"`` fits)
_load_errors: dict[str, str] = {}


def register_backend(backend: Backend, *, overwrite: bool = False) -> None:
    """Register a backend instance under ``backend.name``."""
    if not isinstance(backend, Backend):
        raise TypeError("backend does not implement the hartigan Backend protocol")
    with _lock:
        if backend.name in _registry and not overwrite:
            raise ValueError(f"backend {backend.name!r} already registered")
        _registry[backend.name] = backend


def _load_entry_points() -> None:
    global _entry_points_loaded
    with _lock:  # other threads wait until every entry point is registered
        if _entry_points_loaded:
            return
        _entry_points_loaded = True
        for ep in metadata.entry_points(group="hartigan.backends"):
            if ep.name in _registry:
                continue
            try:
                factory = ep.load()
                register_backend(factory())
            except Exception as exc:  # depends on third-party code
                _load_errors[ep.name] = f"{type(exc).__name__}: {exc}"
                warnings.warn(
                    f"could not load hartigan backend {ep.name!r}: {exc}", stacklevel=_stacklevel()
                )


def _ensure_cpu() -> None:
    with _lock:  # check and register at once: concurrent first calls register it once
        if "cpu" not in _registry:
            register_backend(CPUBackend())


def list_backends() -> list[str]:
    """Names of all registered backends."""
    _ensure_cpu()
    _load_entry_points()
    return sorted(_registry)


def get_backend(name: str = "cpu") -> Backend:
    """Return the backend registered under ``name``."""
    _ensure_cpu()
    _load_entry_points()
    try:
        return _registry[name]
    except KeyError:
        raise ValueError(f"unknown backend {name!r}; available: {sorted(_registry)}") from None


def _mismatch(be: Any) -> str | None:
    """Why ``be`` cannot run with this hartigan (None: it can)."""
    version = getattr(be, "interface_version", None)
    if version == BACKEND_INTERFACE:
        return None
    return (
        f"backend {be.name!r} implements the hartigan backend interface {version}, "
        f"this hartigan implements {BACKEND_INTERFACE}: install versions of hartigan and "
        "of the backend's package that match"
    )


def select_backend(name: str, **problem: Any) -> Backend:
    """Resolve ``"auto"`` or a backend name for a concrete problem."""
    return _choose(name, problem)[0]


def choose_backend(name: str, **problem: Any) -> tuple[Backend, dict[str, Any]]:
    """:func:`select_backend` and the record of the choice
    (``fit_info_["backend_choice"]``): ``requested`` (the name or
    ``"auto"``), ``ran`` (the backend's name), ``reason`` (``"default"`` for
    ``"cpu"``, ``"requested by name"``, or why ``"auto"`` chose it) and
    ``considered``: for ``"auto"``, one dict per registered backend in the
    order tried (``name``, ``priority``, ``supports`` and ``prefers``: the
    answers, ``None`` when not asked or without ``prefers``, and a ``note``:
    the backend's ``explain_preference`` or why it was skipped), then the
    entry points that failed to load; empty for a backend named."""
    return _choose(name, problem)


def _note(be: Any, entry: dict[str, Any], problem: dict[str, Any]) -> str:
    """The ``note`` of a consulted backend: its optional
    ``explain_preference`` (errors reported, never raised), else the answers."""
    explain = getattr(be, "explain_preference", None)
    if explain is not None:
        try:
            return str(explain(**problem))
        except Exception as exc:  # a diagnostic must not break a fit
            return f"explain_preference raised {type(exc).__name__}: {exc}"
    if not entry["supports"]:
        return "does not support this problem"
    if entry["prefers"] is False:
        return "declines this problem (prefers)"
    return "accepts this problem"


def _choose(name: str, problem: dict[str, Any]) -> tuple[Backend, dict[str, Any]]:
    _ensure_cpu()
    _load_entry_points()
    if name != "auto":
        be = get_backend(name)
        why = _mismatch(be)
        if why:
            raise ValueError(why)
        if not be.supports(**problem):
            raise ValueError(f"backend {name!r} does not support this configuration: {problem}")
        reason = "default" if name == "cpu" else "requested by name"
        return be, {"requested": name, "ran": be.name, "reason": reason, "considered": []}
    considered: list[dict[str, Any]] = []
    chosen: Backend | None = None
    for be in sorted(_registry.values(), key=lambda b: -b.priority):
        entry: dict[str, Any] = {
            "name": str(be.name),
            "priority": int(be.priority),
            "supports": None,
            "prefers": None,
            "note": "",
        }
        considered.append(entry)
        if chosen is not None:
            entry["note"] = f"not asked: {chosen.name!r} (higher priority) runs the problem"
            continue
        why = _mismatch(be)
        if why:
            warnings.warn(why + "; it is skipped", RuntimeWarning, stacklevel=_stacklevel())
            entry["note"] = "skipped: " + why
            continue
        entry["supports"] = bool(be.supports(**problem))
        prefers = getattr(be, "prefers", None)
        if entry["supports"] and prefers is not None:
            entry["prefers"] = bool(prefers(**problem))
        entry["note"] = _note(be, entry, problem)
        if entry["supports"] and entry["prefers"] is not False:
            chosen = be
    for ep_name, err in sorted(_load_errors.items()):
        considered.append(
            {
                "name": ep_name,
                "priority": None,
                "supports": None,
                "prefers": None,
                "note": f"entry point failed to load: {err}",
            }
        )
    if chosen is None:
        raise ValueError(f"no backend supports this configuration: {problem}")
    passed = []
    for e in considered:
        if e["name"] == chosen.name:
            break
        passed.append(f"{e['name']}: {e['note']}")
    reason = "auto: the highest-priority backend that accepts the problem"
    if passed:
        reason += " (passed over: " + "; ".join(passed) + ")"
    return chosen, {
        "requested": "auto",
        "ran": chosen.name,
        "reason": reason,
        "considered": considered,
    }
