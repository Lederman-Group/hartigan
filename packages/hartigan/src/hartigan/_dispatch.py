# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Selection of the compiled core.

The pure-Python layer reaches compiled code only through ``_dispatch.core``
(``run``, ``kmeans_plusplus``, ``assign_nearest``, ``pairwise_sqdist``,
``refill_empty``, ``column_mean``, ``hartigan_classify``, the RNG hooks and
``variant``).  ``core`` is looked up at every call, so the core can be
switched:

* **The built-in core** (``"cython"``) is ``hartigan._core_<variant>``:
  ``_core.pyx`` compiled once per ISA level on x86-64 (baseline, x86-64-v3 =
  AVX2/FMA/BMI2, x86-64-v4 = AVX-512).  The best variant supported by the
  running CPU is imported; ``HARTIGAN_ARCH`` in {"baseline", "x86_64_v3",
  "x86_64_v4"} overrides it (falling back to the best available).  All
  variants give bit-identical results (no fused multiply-add contraction, no
  fast-math, fixed summation orders).
* :func:`using_core` switches to another core module for the calling
  thread only, so that another implementation of the same functions can run
  through the same Python layer (differential testing).
"""

from __future__ import annotations

import contextlib
import importlib
import os
import threading
from collections.abc import Iterator
from types import ModuleType
from typing import Any

from . import _core_baseline  # type: ignore[attr-defined]

_VARIANTS = ("x86_64_v4", "x86_64_v3")
BUILTIN = "cython"


def isa_variants(package: str = "hartigan") -> list[str]:
    """The compiled ISA variants ``<package>._core_<variant>`` usable on this
    machine, best first."""
    feats = _core_baseline.cpu_features()
    out = []
    for v in _VARIANTS:
        if not feats.get(v, False):
            continue
        try:
            importlib.import_module(f"{package}._core_{v}")
        except ImportError:
            continue
        out.append(v)
    out.append("baseline")
    return out


def load_variant(package: str = "hartigan", name: str | None = None) -> ModuleType:
    """``<package>._core_<name>``; ``name=None``: the variant requested by
    ``HARTIGAN_ARCH`` if available, else the best one."""
    avail = isa_variants(package)
    if name is None:
        req = os.environ.get("HARTIGAN_ARCH", "").strip().lower()
        name = req if req in avail else avail[0]
    elif name not in avail:
        raise ValueError(f"variant {name!r} not available on this machine")
    return importlib.import_module(f"{package}._core_{name}")


#: the built-in (Cython) core, best ISA variant
builtin_core: ModuleType = load_variant()

_tls = threading.local()


def available_variants() -> list[str]:
    """Names of the compiled ISA variants usable on this machine (best first)."""
    return isa_variants()


def get_variant(name: str) -> ModuleType:
    """Return a specific compiled variant of the built-in core (for testing)."""
    return load_variant("hartigan", name)


def __getattr__(name: str) -> Any:
    # ``core``: the calling thread's override (using_core) or the built-in core
    if name == "core":
        stack = getattr(_tls, "stack", None)
        return stack[-1] if stack else builtin_core
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@contextlib.contextmanager
def using_core(mod: ModuleType) -> Iterator[ModuleType]:
    """Run the block with the core module ``mod`` in the calling thread
    (nestable; other threads keep their core)::

        with using_core(other_core):
            HartiganKMeans(8).fit(X)     # runs on other_core
    """
    if not isinstance(mod, ModuleType) or not hasattr(mod, "run"):
        raise TypeError(f"not a hartigan core module: {mod!r}")
    stack = getattr(_tls, "stack", None)
    if stack is None:
        stack = _tls.stack = []
    stack.append(mod)
    try:
        yield mod
    finally:
        stack.pop()


def core_name(mod: ModuleType | None = None) -> str:
    """Name of a core module: ``"cython"`` for the built-in one, else its
    ``core_name`` attribute."""
    mod = mod if mod is not None else __getattr__("core")
    if mod.__name__.startswith("hartigan._core_"):
        return BUILTIN
    return str(getattr(mod, "core_name", mod.__name__))
