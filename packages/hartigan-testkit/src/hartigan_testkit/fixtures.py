# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Loader for the R oracle fixtures (``fixtures/r_kmeans`` in the repository).

Location, in order:

1. ``$HARTIGAN_TESTKIT_FIXTURES`` (the ``r_kmeans`` directory, containing
   ``manifest.json``; the ``--hk-fixtures-dir`` pytest option sets it);
2. the copy bundled in the installed wheel/sdist
   (``hartigan_testkit/_fixtures/r_kmeans``, see ``setup.py``);
3. the repository checkout (``<repo>/fixtures/r_kmeans``, found by walking up
   from this file -- editable installs and CI).

The Hartigan-Wong flavour fixtures are the sibling directory ``hw_flavours``.
See ``fixtures/README.md`` for the format and what R does.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "FlavourCase",
    "FlavourRun",
    "OracleCase",
    "OracleRun",
    "fixtures_dir",
    "hw_flavour_cases",
    "load_case",
    "load_hw_case",
    "load_hw_manifest",
    "load_manifest",
    "oracle_cases",
    "oracle_dir",
]

ENV = "HARTIGAN_TESTKIT_FIXTURES"
#: directory of the ctypes runner ``hw_oracle.py`` of the run-only AS 136 /
#: ASA136 oracle builds (not distributed; the oracle adapters skip without it)
ORACLE_ENV = "HK_ORACLE_DIR"


def fixtures_dir(required: bool = True) -> Path | None:
    env = os.environ.get(ENV)
    if env:
        p = Path(env)
        if (p / "manifest.json").is_file():
            return p
        raise FileNotFoundError(f"${ENV}={env} does not contain manifest.json")
    here = Path(__file__).resolve()
    bundled = here.parent / "_fixtures" / "r_kmeans"
    if (bundled / "manifest.json").is_file():
        return bundled
    for parent in here.parents:
        cand = parent / "fixtures" / "r_kmeans"
        if (cand / "manifest.json").is_file():
            return cand
    if required:
        raise FileNotFoundError(
            "R oracle fixtures not found: not bundled with this installation and no "
            f"repository checkout; set ${ENV} to the fixtures/r_kmeans directory"
        )
    return None


def oracle_dir() -> Path | None:
    """``$HK_ORACLE_DIR`` if it contains ``hw_oracle.py``, else ``None``."""
    env = os.environ.get(ORACLE_ENV)
    if env and (Path(env) / "hw_oracle.py").is_file():
        return Path(env)
    return None


@dataclass
class OracleRun:
    algorithm: str
    iter_max: int
    error: str | None
    warnings: list[str]
    iter: int | None = None
    ifault: int | None = None
    tot_withinss: float | None = None
    labels: np.ndarray | None = None
    centers: np.ndarray | None = None
    withinss: np.ndarray | None = None
    size: np.ndarray | None = None

    @property
    def converged(self) -> bool:
        """R's notion: no ifault and ``iter <= iter.max``."""
        return self.error is None and self.ifault in (0, None) and (self.iter or 0) <= self.iter_max

    @property
    def expected_n_iter(self) -> int | None:
        """``iter`` in the testkit convention (R reports ``iter.max + 1`` when
        the iteration cap was hit)."""
        return None if self.iter is None else min(self.iter, self.iter_max)


@dataclass
class OracleCase:
    name: str
    description: str
    tags: list[str]
    X: np.ndarray
    init_centers: np.ndarray
    k: int
    runs: list[OracleRun] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def run(self, algorithm: str = "Hartigan-Wong", iter_max: int | None = None) -> OracleRun:
        for r in self.runs:
            if r.algorithm == algorithm and (iter_max is None or r.iter_max == iter_max):
                return r
        raise KeyError(f"{self.name}: no run {algorithm}/{iter_max}")


@cache
def load_manifest() -> dict[str, Any]:
    d = fixtures_dir()
    assert d is not None
    return json.loads((d / "manifest.json").read_text())


@cache
def _load_X(name: str) -> np.ndarray:
    d = fixtures_dir()
    assert d is not None
    meta = load_manifest()["cases"][name]
    if meta.get("x_from"):
        return _load_X(meta["x_from"])
    with np.load(d / f"{name}.npz") as z:
        X = np.ascontiguousarray(z["X"], dtype=np.float64)
    X.setflags(write=False)
    return X


def load_case(name: str) -> OracleCase:
    d = fixtures_dir()
    assert d is not None
    meta = load_manifest()["cases"][name]
    X = _load_X(name).copy()
    runs = []
    with np.load(d / f"{name}.npz") as z:
        C0 = z["init_centers"].copy()
        for j, r in enumerate(meta["runs"]):
            run = OracleRun(
                algorithm=r["algorithm"],
                iter_max=r["iter_max"],
                error=r["error"],
                warnings=list(r["warnings"]),
            )
            if r["error"] is None:
                run.iter, run.ifault = r["iter"], r["ifault"]
                run.tot_withinss = r["tot_withinss"]
                run.labels = z[f"r{j}_labels"].astype(np.int64)
                run.centers = z[f"r{j}_centers"].copy()
                run.withinss = z[f"r{j}_withinss"].copy()
                run.size = z[f"r{j}_size"].copy()
            runs.append(run)
    return OracleCase(
        name=name,
        description=meta["description"],
        tags=list(meta["tags"]),
        X=X,
        init_centers=C0,
        k=meta["k"],
        runs=runs,
        meta=meta,
    )


def oracle_cases(tag: str | None = None) -> list[str]:
    """Case names (optionally only those carrying ``tag``); empty if the
    fixtures are not available."""
    if fixtures_dir(required=False) is None:
        return []
    cases = load_manifest()["cases"]
    return [n for n, m in cases.items() if tag is None or tag in m["tags"]]


# ---------------------------------------------------------------------------
# Hartigan-Wong flavour fixtures (fixtures/hw_flavours, see FLAVOURS.md)
# ---------------------------------------------------------------------------
@dataclass
class FlavourRun:
    variant: str
    iter_max: int
    ifault: int | None
    niter: int | None
    labels: np.ndarray | None = None
    centers: np.ndarray | None = None
    tot_withinss: float | None = None

    @property
    def converged(self) -> bool:
        return self.ifault == 0


@dataclass
class FlavourCase:
    name: str
    source: str
    X: np.ndarray
    init_centers: np.ndarray
    k: int
    runs: list[FlavourRun]
    extra: list[dict[str, Any]]  # pristine Burkardt / R runs of minimal cases
    meta: dict[str, Any]


def hw_flavours_dir() -> Path | None:
    d = fixtures_dir(required=False)
    if d is None:
        return None
    p = d.parent / "hw_flavours"
    return p if (p / "manifest.json").is_file() else None


@cache
def load_hw_manifest() -> dict[str, Any]:
    d = hw_flavours_dir()
    if d is None:
        raise FileNotFoundError("fixtures/hw_flavours not found")
    return json.loads((d / "manifest.json").read_text())


def hw_flavour_cases() -> list[str]:
    return [] if hw_flavours_dir() is None else list(load_hw_manifest()["cases"])


def load_hw_case(name: str) -> FlavourCase:
    d = hw_flavours_dir()
    assert d is not None
    meta = load_hw_manifest()["cases"][name]
    runs, extra = [], []
    with np.load(d / f"{name}.npz") as z:
        if meta["source"] == "r_kmeans":
            rc = load_case(name)
            X, C = rc.X, rc.init_centers
        else:
            X, C = z["X"].copy(), z["init_centers"].copy()
        for r in meta["runs"]:
            if r["variant"] in ("pristine_burkardt", "R"):
                extra.append(r)
                continue
            fr = FlavourRun(
                variant=r["variant"],
                iter_max=r["iter_max"],
                ifault=r["ifault"],
                niter=r["niter"],
                tot_withinss=r.get("tot_withinss"),
            )
            if r.get("key"):
                fr.labels = z[r["key"] + "__labels"].astype(np.int64)
                fr.centers = z[r["key"] + "__centers"].copy()
            runs.append(fr)
    return FlavourCase(
        name=name,
        source=meta["source"],
        X=X,
        init_centers=C,
        k=int(meta["k"]),
        runs=runs,
        extra=extra,
        meta=meta,
    )
