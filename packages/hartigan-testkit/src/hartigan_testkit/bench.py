# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Minimal shared benchmark harness.

Every implementation is driven through its testkit adapter, on datasets from
:mod:`hartigan_testkit.datasets`, from the *same* explicit initial centres, so
timings and inertias are comparable.  One JSON record per (adapter, case,
threads, repeat) is produced::

    {"adapter", "package", "algorithm", "case", "dataset", "n", "d", "k",
     "init", "threads", "repeat", "time_sec", "internal_time_sec",
     "inertia", "n_iter", "converged", "versions", "machine", "timestamp"}

``internal_time_sec`` is the implementation's own timing when the adapter
reports one (R: the ``kmeans`` call without process start-up), else null.
Thread control: adapters with the ``threads`` capability get
``n_threads=<t>``; others run under ``threadpoolctl.threadpool_limits(t)``.
"""

from __future__ import annotations

import contextlib
import json
import os
import platform
import time
import warnings
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np

from .adapter import Adapter, Unsupported
from .datasets import DATASETS, init_centers_from_rows

__all__ = ["BenchCase", "dump_jsonl", "load_config", "machine_info", "run_bench", "summarize"]


@dataclass(frozen=True)
class BenchCase:
    """``dataset`` names an entry of :data:`hartigan_testkit.datasets.DATASETS`
    (or give ``make``/``kwargs`` of a generator); ``k`` defaults to the
    dataset's; initial centres are ``k`` distinct rows drawn with
    ``init_seed``."""

    name: str
    dataset: str
    k: int | None = None
    init_seed: int = 0
    max_iter: int = 300
    order: str | None = "index"
    options: dict[str, Any] = field(default_factory=dict)


def machine_info() -> dict[str, Any]:
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    affinity = getattr(os, "sched_getaffinity", None)
    return {
        "cpu_model": cpu,
        "cpu_count": os.cpu_count(),
        "cpus_available": len(affinity(0)) if affinity else os.cpu_count(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
    }


def load_config(path: str) -> list[BenchCase]:
    with open(path) as fh:
        cfg = json.load(fh)
    return [BenchCase(**c) for c in cfg["cases"]]


def _fit_once(
    adapter: Adapter, X: np.ndarray, k: int, C: np.ndarray, case: BenchCase, threads: int
) -> tuple[dict[str, Any], float]:
    kw: dict[str, Any] = dict(init_centers=C, max_iter=case.max_iter, **case.options)
    if case.order is not None and case.order in adapter.capabilities.orders:
        kw["order"] = case.order
    if adapter.capabilities.threads:
        kw["n_threads"] = threads
        ctx: Any = contextlib.nullcontext()
    else:
        from threadpoolctl import threadpool_limits

        ctx = threadpool_limits(limits=threads)
    with ctx, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t0 = time.perf_counter()
        res = adapter.fit(X, k, **kw)
        dt = time.perf_counter() - t0
    return dict(res), dt


def run_bench(
    adapters: Iterable[Adapter],
    cases: Iterable[BenchCase],
    *,
    threads: Iterable[int] = (1,),
    repeats: int = 3,
    log: Any = print,
) -> Iterator[dict[str, Any]]:
    """Yield one record per run (see module docstring)."""
    machine = machine_info()
    adapters = list(adapters)
    threads = tuple(threads)  # reused for every case and adapter
    versions = {a.id: a.versions() for a in adapters}
    for case in cases:
        X, _ = DATASETS[case.dataset].load()
        k = case.k or DATASETS[case.dataset].k
        C, _ = init_centers_from_rows(X, k, case.init_seed)
        for a in adapters:
            ok, why = a.available()
            if not ok:
                log(f"skip {a.id}: {why}")
                continue
            for t in threads:
                for rep in range(repeats):
                    try:
                        res, dt = _fit_once(a, X, k, C, case, t)
                    except Unsupported as exc:
                        log(f"skip {a.id} on {case.name}: {exc}")
                        break
                    info = res.get("info") or {}
                    rec = {
                        "adapter": a.id,
                        "package": a.package,
                        "algorithm": a.algorithm,
                        "case": case.name,
                        "dataset": case.dataset,
                        "n": int(X.shape[0]),
                        "d": int(X.shape[1]),
                        "k": int(k),
                        "init": f"rows(seed={case.init_seed})",
                        "max_iter": case.max_iter,
                        "options": case.options,
                        "threads": int(t),
                        "repeat": rep,
                        "time_sec": dt,
                        "internal_time_sec": info.get("elapsed_sec"),
                        "inertia": float(res["inertia"]),
                        "n_iter": int(res["n_iter"]),
                        "converged": bool(res["converged"]),
                        "versions": versions[a.id],
                        "machine": machine,
                        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    }
                    log(
                        f"{a.id:26s} {case.name:16s} t={t} rep={rep} "
                        f"{dt:8.4f}s inertia={rec['inertia']:.6g} n_iter={rec['n_iter']}"
                    )
                    yield rec


def summarize(records: Iterable[dict[str, Any]]) -> str:
    """Markdown table: median time, inertia (relative to the best per case),
    n_iter per (case, adapter, threads)."""
    recs = list(records)
    best: dict[str, float] = {}
    for r in recs:
        best[r["case"]] = min(best.get(r["case"], np.inf), r["inertia"])
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for r in recs:
        groups.setdefault((r["case"], r["adapter"], r["threads"]), []).append(r)
    lines = [
        "| case | adapter | threads | median time (s) | median internal (s) |"
        " inertia / best - 1 | n_iter | converged |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for (case, aid, t), rs in sorted(groups.items()):
        tm = float(np.median([r["time_sec"] for r in rs]))
        rel = rs[0]["inertia"] / best[case] - 1 if best[case] > 0 else 0.0
        it = [r["internal_time_sec"] for r in rs if r.get("internal_time_sec") is not None]
        its = f"{float(np.median(it)):.4f}" if it else "-"
        lines.append(
            f"| {case} | {aid} | {t} | {tm:.4f} | {its} | {rel:.2e} |"
            f" {rs[0]['n_iter']} | {rs[0]['converged']} |"
        )
    return "\n".join(lines)


def dump_jsonl(records: Iterable[dict[str, Any]], path: str) -> list[dict[str, Any]]:
    out = []
    with open(path, "w") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            out.append(r)
    return out
