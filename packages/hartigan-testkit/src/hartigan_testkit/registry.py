# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Adapter discovery (entry points) and ``--hk-impl`` selection."""

from __future__ import annotations

import fnmatch
import importlib
import warnings
from collections.abc import Iterable
from importlib import metadata
from typing import Any

from .adapter import Adapter

__all__ = ["ENTRY_POINT_GROUP", "discover_adapters", "get_adapter", "select_adapters"]

ENTRY_POINT_GROUP = "hartigan_testkit.adapters"

_cache: dict[str, Adapter] | None = None
_load_errors: dict[str, str] = {}


def _as_list(obj: Any) -> list[Adapter]:
    if callable(obj) and not isinstance(obj, Adapter):
        obj = obj()
    if isinstance(obj, Adapter):
        return [obj]
    out = list(obj)
    for a in out:
        if not isinstance(a, Adapter):
            raise TypeError(f"{a!r} is not a hartigan_testkit.Adapter")
    return out


def discover_adapters(refresh: bool = False) -> dict[str, Adapter]:
    """All adapters registered in the ``hartigan_testkit.adapters`` entry-point
    group, by id.  Entry points that fail to load are reported with a warning
    (and in :func:`load_errors`), never silently dropped."""
    global _cache
    if _cache is not None and not refresh:
        return _cache
    found: dict[str, Adapter] = {}
    _load_errors.clear()
    for ep in metadata.entry_points(group=ENTRY_POINT_GROUP):
        try:
            adapters = _as_list(ep.load())
        except Exception as exc:
            _load_errors[ep.name] = f"{type(exc).__name__}: {exc}"
            warnings.warn(
                f"hartigan-testkit: could not load adapters from entry point "
                f"{ep.name!r} ({ep.value}): {exc}",
                stacklevel=2,
            )
            continue
        for a in adapters:
            if a.id in found:
                raise ValueError(f"duplicate adapter id {a.id!r} (entry point {ep.name!r})")
            found[a.id] = a
    _cache = dict(sorted(found.items()))
    return _cache


def load_errors() -> dict[str, str]:
    return dict(_load_errors)


def _load_path(spec: str) -> list[Adapter]:
    mod, _, attr = spec.partition(":")
    obj: Any = importlib.import_module(mod)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return _as_list(obj)


def _split(spec: str) -> list[str]:
    """Split on commas outside brackets (ids like ``x.hw[qt=1,live=exact,cap=r]``)."""
    out, depth, cur = [], 0, ""
    for ch in spec:
        depth += ch == "["
        depth -= ch == "]"
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    out.append(cur.strip())
    return [t for t in out if t]


def select_adapters(spec: str | Iterable[str] | None) -> list[Adapter]:
    """Resolve a selection.

    ``spec`` is a comma-separated string (or list) of tokens:

    * an adapter id (``hartigan.sequential_batched``),
    * a glob over ids (``hartigan.*``, ``*``),
    * ``default`` -- all adapters with ``default_selected=True``,
    * ``module:attribute`` -- an adapter, a list of adapters or a callable
      returning them (for adapters not registered as entry points).

    ``None``/empty means ``default``.
    """
    if spec is None:
        tokens = ["default"]
    elif isinstance(spec, str):
        tokens = _split(spec)
    else:
        tokens = [t for s in spec for t in _split(s)]
    if not tokens:
        tokens = ["default"]
    registry = discover_adapters()
    chosen: dict[str, Adapter] = {}
    for tok in tokens:
        if ":" in tok:
            for a in _load_path(tok):
                chosen.setdefault(a.id, a)
        elif tok in registry:
            chosen.setdefault(tok, registry[tok])
        elif tok == "default":
            for a in registry.values():
                if a.default_selected:
                    chosen.setdefault(a.id, a)
        elif any(ch in tok for ch in "*?["):
            hits = [a for i, a in registry.items() if fnmatch.fnmatchcase(i, tok)]
            if not hits:
                raise ValueError(
                    f"--hk-impl pattern {tok!r} matches no adapter; known: {sorted(registry)}"
                )
            for a in hits:
                chosen.setdefault(a.id, a)
        else:
            if tok not in registry:
                raise ValueError(f"unknown adapter {tok!r}; known: {sorted(registry)}")
            chosen.setdefault(tok, registry[tok])
    return list(chosen.values())


def get_adapter(adapter_id: str) -> Adapter:
    reg = discover_adapters()
    try:
        return reg[adapter_id]
    except KeyError:
        raise ValueError(f"unknown adapter {adapter_id!r}; known: {sorted(reg)}") from None
