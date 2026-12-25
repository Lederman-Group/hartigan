# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Developer API -- for testing and research only; unsupported; may change.

:func:`hartigan_wong` exposes the raw switches of the Hartigan-Wong engine
that the public algorithms ``"hartigan-wong"``, ``"hartigan-wong-r"`` and
``"hartigan-wong-1979"`` fix through frozen presets (:data:`PRESETS`).  See
``docs/developer.md`` for what each switch does and which combinations can
cycle or stop at a partition that is not a Hartigan fixed point (those emit a
``UserWarning``).
"""

from __future__ import annotations

import dataclasses
import numbers
from typing import Any

import numpy as np
from hartigan_wong._rules import R_ITER_MAX, R_MORE_CENTERS, R_NCOL
from sklearn.utils.validation import check_array

from . import _hw
from ._hw import LIVE_SETS, NAMES, PRESETS, HWConfig, HWPreset
from ._kmeans import _fit

__all__ = ["LIVE_SETS", "NAMES", "PRESETS", "HWConfig", "HWPreset", "hartigan_wong"]


def hartigan_wong(
    X: Any,
    k: int | None = None,
    centers: Any = None,
    *,
    labels: Any = None,
    max_iter: int = 10,
    quick_transfer: bool = True,
    live_sets: str = "exact",
    qtran_cap: Any = "r",
    tie_tol: Any = 0.0,
    cycle_detection: bool = False,
    finish: str = "certify",
    center: bool = False,
    errors: str = "repair",
    order: str = "index",
    seed: Any = 0,
    fast_distances: bool = True,
    n_threads: int = 1,
) -> dict[str, Any]:
    """Run the Hartigan-Wong engine with explicit switches.

    The defaults are the switches of ``"hartigan-wong-r"`` except
    ``errors="repair"``; ``hartigan_wong(X, k, C, **dataclasses.asdict(
    PRESETS[name].config))`` runs a public preset.

    Parameters
    ----------
    X : array of shape (n, d), float32 or float64 (accumulated in float64).
    k : number of clusters (default: ``len(centers)``).
    centers : initial centres (k, d); the published start (nearest and
        second-nearest centre).
    labels : alternatively an initial partition (extension: the second
        cluster of each point is the nearest other partition mean).
    max_iter : iteration limit (R's ``iter.max``).
    quick_transfer, live_sets, qtran_cap, tie_tol, cycle_detection, finish,
    center, errors, fast_distances : see :class:`hartigan._hw.HWConfig`.
    order : "index" (published), "permutation" or "reshuffle" (extensions).
    seed : ``random_state`` of the visiting orders and of the empty-cluster
        refill (restart 0 of :mod:`hartigan._random`).

    ``hartigan_stable`` is exact (the engine's rigorous classification; points
    it leaves undecided are decided in rational arithmetic on ``X``).

    Returns
    -------
    dict with ``labels`` (0-based; label j = cluster of initial centre j),
    ``centers``, ``inertia``, ``withinss``, ``tot_withinss``, ``size``,
    ``iter`` (R's convention), ``ifault`` (0, 2, 3, 4; 5 safety stop of a
    stage after ``min(2**31 - 1, 1000 n)`` steps, below the step cap if
    any; 6 cycle detected), ``n_iter``, ``converged``,
    ``hartigan_stable``, ``stop_reason``, ``restarted`` (fault 1 -> restart
    from the repaired partition), ``info``.
    """
    cfg = HWConfig(
        quick_transfer=quick_transfer,
        live_sets=live_sets,
        qtran_cap=qtran_cap,
        tie_tol=tie_tol,
        cycle_detection=cycle_detection,
        finish=finish,
        center=center,
        errors=errors,
        fast_distances=fast_distances,
    )
    _hw.validate(cfg)
    X = check_array(X, dtype=[np.float64, np.float32], order="C")
    n, d = X.shape
    if (centers is None) == (labels is None):
        raise ValueError("pass exactly one of centers / labels")
    C0 = None
    if centers is not None:
        C0 = check_array(centers, dtype=np.float64, input_name="centers")
        if C0.shape[1] != d:
            raise ValueError(R_NCOL)
        k = C0.shape[0] if k is None else int(k)
        if C0.shape[0] != k:
            raise ValueError(f"centers has {C0.shape[0]} rows, k = {k}")
    else:
        k = int(np.max(labels)) + 1 if k is None else int(k)
    if k > n:
        raise ValueError(R_MORE_CENTERS)
    if not isinstance(max_iter, numbers.Integral) or isinstance(max_iter, bool) or max_iter < 1:
        raise ValueError(R_ITER_MAX)
    res = _fit(
        X,
        k,
        algorithm="hartigan-wong",
        init="random_partition" if C0 is None else C0,
        init_labels=labels,
        n_init=1,
        max_iter=int(max_iter),
        order=order,
        finish=finish,
        center=bool(center),
        random_state=seed,
        n_threads=int(n_threads),
        backend="cpu",
        hw_config=cfg,
        _warn_name="hartigan._dev.hartigan_wong",
    )
    info = dict(res.info)
    info.update(hartigan_stable=res.hartigan_stable, converged=res.converged, n_iter=res.n_iter)
    return {
        "labels": res.labels.astype(np.int64),
        "centers": res.centers,
        "inertia": float(res.inertia),
        "withinss": np.asarray(info.get("withinss", [])),
        "tot_withinss": info.get("tot_withinss"),
        "size": np.bincount(res.labels, minlength=k),
        "iter": int(info.get("iter", 0)),
        "ifault": info.get("ifault"),
        "n_iter": int(res.n_iter),
        "converged": bool(res.converged),
        "hartigan_stable": bool(res.hartigan_stable),
        "stop_reason": str(info["stop_reason"]),
        "restarted": bool(info.get("restarted", False)),
        "config": dataclasses.asdict(cfg),
        "info": info,
    }
