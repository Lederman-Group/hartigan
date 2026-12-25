# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Hartigan-Wong algorithms of the Cython core.

The core's ``run(..., params={"algorithm": "hartigan-wong", ...})`` lands
here (from :func:`hartigan._core.run`).  Two engines:

* the engine of ``hartigan-wong`` (:func:`hartigan_wong.engine.run`, a
  clean-room implementation of ``specs/HARTIGAN_WONG_SPEC.md`` that
  reproduces R bit for bit on the tested fixtures) for the published algorithm: start from centres,
  index order, published strict tests, no cycle detection -- the presets
  ``"hartigan-wong-r"`` and ``"hartigan-wong-1979"``;
* :class:`hartigan._hwext.HWExt` whenever an extension is on: the
  rigorous transfer test, cycle detection, the ``permutation`` /
  ``reshuffle`` orders, a partition start (empty-cluster restart,
  relocation) -- the preset ``"hartigan-wong"`` and developer settings.

Both compute in binary64 on the engine coordinates; float32 input is read
element by element as ``fl(fl64(x) - mu)`` (the coordinates of the other
engines) without a float64 copy.

The switches arrive in the core parameter dict (the keys of
:func:`hartigan._hw.core_params`) and are
translated once, by :func:`engine_switches`, into the keyword arguments of
``HWExt`` (the names of :class:`hartigan._hw.HWConfig`).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from hartigan_wong._rules import LIVE_SETS, R_EMPTY, STOP_REASONS, safety_steps

_STOP = {**STOP_REASONS, 6: "cycle"}  # fault 6: cycle detection (extension)
_ORDERS = ("index", "permutation", "reshuffle")  # the core's order codes 0, 1, 2
#: the Hartigan-Wong counters of the core's info dict
COUNTERS = (
    "n_optimal_transfers",
    "n_quick_transfers",
    "n_quick_steps",
    "n_dist_fast",
    "n_dist_exact",
)


def engine_switches(params: dict[str, Any]) -> dict[str, Any]:
    """The Hartigan-Wong switches of a core parameter dict, validated, as
    keyword arguments of ``HWExt``."""
    live = params.get("live_sets", "exact")
    if live not in LIVE_SETS:
        raise ValueError("unknown live_sets: " + str(live))
    cap = int(params.get("qtran_cap", 0))
    if cap < 0:
        raise ValueError("qtran_cap must be >= 0")
    tie = float(params.get("hw_tie_tol", 0.0))
    if not 0.0 <= tie < 1.0:
        raise ValueError("hw_tie_tol must be in [0, 1)")
    return {
        "quick_transfer": bool(params.get("quick_transfer", True)),
        "live_sets": live,
        "qtran_cap": cap,
        "rigorous": bool(params.get("hw_rigorous", False)),
        "tie_tol": tie,
        "cycle_detection": bool(params.get("hw_cycle_detection", False)),
        "fast_distances": bool(params.get("hw_fast_distances", True)),
    }


def hwext_class(variant: str = "baseline") -> type:
    """``HWExt`` of the ``_hwext`` module compiled for the core's ISA variant
    (``_hwext`` = baseline; all variants make identical decisions)."""
    import importlib

    if variant != "baseline":
        try:
            return importlib.import_module(f"hartigan._hwext_{variant}").HWExt
        except ImportError:
            pass
    from ._hwext import HWExt

    return HWExt


def safety_limit(n: int) -> int:
    """The safety limit S = ``min(2**31 - 1, 1000 n)`` of every quick-transfer
    stage, whatever the step cap (spec [HW-17], as ``hartigan-wong``): the
    engines check the cap first, so a cap C <= S wins (fault 4) and S stops a
    stage with a larger cap or none (fault 5)."""
    return safety_steps(n)


def _engine_coords(X: np.ndarray, mu: np.ndarray | None) -> np.ndarray:
    if X.dtype == np.float64:
        return np.ascontiguousarray(X)
    # fl(fl64(x) - mu) with a single float64 temporary
    Xe = np.array(X, dtype=np.float64, order="C")
    if mu is not None:
        np.subtract(Xe, mu, out=Xe)
    return Xe


def _run_published(X, mu, C0, sw, safety, max_iter, R):
    """The published algorithm on ``hartigan_wong``'s engine.  Returns
    ``(labels, centers, withinss, counters, fault, iter, aborted)``; on
    fault 1 (an empty initial cluster) only ``labels`` (the initial
    assignment) and ``fault`` are meaningful."""
    from hartigan_wong import engine as hwe

    f32 = X.dtype == np.float32  # hartigan-wong reads fl(fl64(x) - mu)
    live = {"off": hwe.LIVE_OFF, "exact": hwe.LIVE_EXACT, "burkardt": hwe.LIVE_BURKARDT}
    r = hwe.run(
        X if f32 else _engine_coords(X, mu), np.ascontiguousarray(C0, dtype=np.float64),
        int(max_iter), sw["quick_transfer"], live[sw["live_sets"]], sw["qtran_cap"], safety,
        fast_distances="auto" if sw["fast_distances"] else False, history=True,
        mu=mu if f32 else None,
    )  # fmt: skip
    fault = int(r["fault"])
    if fault == 1:
        return np.asarray(r["labels"]), None, None, None, 1, 0, False
    aborted = False
    for j, mv in enumerate(r["history"]):
        if not R.py_epoch("hartigan-wong", j + 1, int(mv), math.nan):
            aborted = True
            break
    counters = {
        "n_optimal_transfers": int(r["n_optimal_transfers"]),
        "n_quick_transfers": int(r["n_quick_transfers"]),
        # the step that hit a limit counts (as in HWExt)
        "n_quick_steps": int(r["n_quick_visits"]) + (1 if fault in (4, 5) else 0),
        "n_dist_fast": int(r["fast"]["n_fast"]),
        "n_dist_exact": int(r["fast"]["n_exact"]),
    }
    return (
        np.asarray(r["labels"]), r["centers"], np.asarray(r["withinss"]),
        counters, fault, int(r["iter"]), aborted,
    )  # fmt: skip


def _run_extended(eng, max_iter, R):
    """Iterate a started ``HWExt`` engine.  Returns ``(fault, iter,
    aborted)``."""
    for j in range(1, int(max_iter) + 1):
        status, mv = eng.iterate()
        if not R.py_epoch("hartigan-wong", j, mv, math.nan):
            return 2, j, True
        if status is not None:
            return status, j, False
    return 2, int(max_iter), False


def hartigan_wong_run(
    X: np.ndarray,
    mu: np.ndarray | None,
    labels: np.ndarray,
    k: int,
    init_centers: np.ndarray | None,
    sw: dict[str, Any],
    empty_error: bool,
    order: int,
    order_key: int,
    refill_key: int,
    max_iter: int,
    n_threads: int,
    shifted: bool,
    R: Any,
    refill_empty: Any,
    variant: str = "baseline",
) -> tuple[np.ndarray, dict[str, Any]]:
    """One Hartigan-Wong run (1 < k < n) with the switches ``sw``
    (:func:`engine_switches`).  ``labels`` (int32) receives the final
    partition.  ``R``: the core's run record (``py_epoch`` reports one
    iteration); ``refill_empty``: the core's empty-cluster refill.  Returns
    ``(centers, info)``."""
    from hartigan_wong.engine import long_double_sum  # R's tot.withinss sum

    n = X.shape[0]
    safety = safety_limit(n)
    published = (
        not sw["rigorous"]
        and sw["tie_tol"] == 0.0
        and not sw["cycle_detection"]
        and order == 0
        and init_centers is not None
    )
    restarted = False
    start_labels = None
    if published:
        lab, centers, withinss, counters, fault, it, aborted = _run_published(
            X, mu, init_centers, sw, safety, max_iter, R
        )
        if fault == 1:
            start_labels = lab
        else:
            labels[:] = lab
    if not published or fault == 1:
        HWExt = hwext_class(variant)
        Xm = X if X.dtype == np.float32 else _engine_coords(X, mu)
        mu_e = mu if X.dtype == np.float32 else None
        opts = dict(
            sw, safety=safety, order=_ORDERS[order], order_key=int(order_key),
            shifted=bool(shifted),
        )  # fmt: skip
        eng = None
        if not published:
            eng = HWExt(Xm, k, mu_e, **opts)
            if init_centers is None:
                eng.start_from_labels(labels)
            elif not eng.start_from_centers(np.ascontiguousarray(init_centers, np.float64)):
                start_labels = eng.labels.copy()
                eng = None  # free the failed run's per-point state before the restart
        if eng is None:  # fault 1: an initial cluster is empty
            if empty_error:
                raise ValueError(R_EMPTY)
            restarted = True
            labels[:] = start_labels
            refill_empty(X, None, labels, k, n_threads, refill_key, mu)
            eng = HWExt(Xm, k, mu_e, **opts)
            eng.start_from_labels(labels)
        fault, it, aborted = _run_extended(eng, max_iter, R)
        labels[:] = eng.labels
        centers, withinss = eng.finish()
        counters = {key: eng.counters[key] for key in COUNTERS}
    if fault == 2:
        it = int(max_iter) + 1  # R's convention
    info = {
        "ifault": fault,
        "iter": it,
        "n_transfers": counters["n_optimal_transfers"] + counters["n_quick_transfers"],
        "stop_reason": "interrupted" if aborted else _STOP[fault],
        "restarted": restarted,
        "withinss": [float(w) for w in withinss],
        "tot_withinss": float(long_double_sum(np.ascontiguousarray(withinss))),
        **counters,
    }
    return np.asarray(centers, dtype=np.float64), info
