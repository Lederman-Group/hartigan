# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Hartigan-Wong: two engines, one set of switches, frozen versioned presets
(internal).

Two engines run the algorithm: the engine of ``hartigan_wong`` for the
published presets and ``_hwext.pyx`` for the robust preset and the developer
switches.  Both are clean-room implementations (see ``specs/CLEAN_ROOM.md``
in the repository) of ``specs/HARTIGAN_WONG_SPEC.md`` and are parameterised by the same handful
of switches (:class:`HWConfig`).  Each public algorithm name maps to a
*frozen* preset; a preset's behaviour never changes within a version (golden
tests pin ``hartigan-wong-r`` and ``hartigan-wong-1979`` to oracle fixtures).
The raw switches are reachable only through the developer API
:mod:`hartigan._dev`.
"""

from __future__ import annotations

import numbers
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from hartigan_wong import kmeans_hw
from hartigan_wong._rules import (
    LIVE_SETS,
    R_K_RANGE,
    R_NOT_DISTINCT,
    SAFETY_STEPS_PER_POINT,
    r_cap_exceeded,
    r_cap_steps,
    r_not_converged,
)


@dataclass(frozen=True)
class HWConfig:
    """Switches of the Hartigan-Wong engine.

    quick_transfer : run the quick-transfer stage after each optimal-transfer pass.
    live_sets : "exact" (1979), "burkardt" (Burkardt's ASA136: liveness of the
        running best cluster), "off" (test every cluster).
    qtran_cap : None (no cap), "r" (R's ``min(2**31 - 1, 50 * n_samples)``)
        or an int C: step cap of one quick-transfer stage (fault 4).
    tie_tol : 0.0 (the published strict tests), "rigorous" (a transfer is
        made only if it certainly lowers the exact SSE: the computed gain must
        exceed a rigorous bound on its rounding error, DESIGN.md §3.1; the
        estimator's ``tie_tol`` adds a relative margin), or a float in (0, 1)
        (developer experiments: the removal cost is lowered to
        ``(1 - tie_tol) r``; does not protect against rounding-level cycles).
    cycle_detection : stop (fault 6) when the partition recurs.
    finish : "certify" (return the engine's result) or "polish" (finish a
        result that is not a verified Hartigan fixed point by exact passes,
        within the remaining ``max_iter`` budget).
    center : run on centred data (changes rounding only).
    errors : "repair" (empty initial clusters are re-seeded, k = 1 / k = n
        give the trivial partition), "r" (R's wrapper errors and k = 1
        semantics) or "1979" (faults 1 and 3 of the published program are
        errors).
    """

    quick_transfer: bool = True
    live_sets: str = "exact"
    qtran_cap: Any = "r"
    tie_tol: Any = 0.0
    cycle_detection: bool = False
    finish: str = "certify"
    center: bool = False
    errors: str = "repair"
    fast_distances: bool = True


@dataclass(frozen=True)
class HWPreset:
    name: str
    version: int
    config: HWConfig
    description: str

    @property
    def id(self) -> str:
        return f"{self.name}/v{self.version}"


#: Public algorithm names -> frozen presets.  Never change a preset in place:
#: add a new version (and keep the golden tests of the old one).
PRESETS: dict[str, HWPreset] = {
    # the rigorous transfer test
    "hartigan-wong": HWPreset(
        "hartigan-wong",
        1,
        HWConfig(
            quick_transfer=True,
            live_sets="exact",
            qtran_cap="r",
            tie_tol="rigorous",
            cycle_detection=True,
            finish="polish",
            center=True,
            errors="repair",
        ),
        "Hartigan-Wong with the rigorous transfer test (only transfers that certainly "
        "lower the exact SSE), R's step cap as a safety net, cycle detection and an exact "
        "finish: ends at a verified Hartigan fixed point",
    ),
    "hartigan-wong-r": HWPreset(
        "hartigan-wong-r",
        1,
        HWConfig(
            quick_transfer=True,
            live_sets="exact",
            qtran_cap="r",
            tie_tol=0.0,
            cycle_detection=False,
            finish="certify",
            center=False,
            errors="r",
        ),
        "R's stats::kmeans(algorithm='Hartigan-Wong'), bit for bit",
    ),
    "hartigan-wong-1979": HWPreset(
        "hartigan-wong-1979",
        1,
        HWConfig(
            quick_transfer=True,
            live_sets="exact",
            qtran_cap=None,
            tie_tol=0.0,
            cycle_detection=False,
            finish="certify",
            center=False,
            errors="1979",
        ),
        "the published algorithm of Hartigan & Wong (1979) (binary64)",
    ),
}
NAMES = tuple(PRESETS)


def _tie(tie_tol: Any) -> float | str:
    """Validate a preset/switch ``tie_tol``: 0.0, a float in (0, 1) or
    "rigorous"."""
    msg = f"tie_tol must be 'rigorous' or a float in [0, 1); got {tie_tol!r}"
    if isinstance(tie_tol, str):
        if tie_tol != "rigorous":
            raise ValueError(msg)
        return tie_tol
    if isinstance(tie_tol, bool) or not isinstance(tie_tol, numbers.Real):
        raise ValueError(msg)
    t = float(tie_tol)
    if not 0.0 <= t < 1.0:
        raise ValueError(msg)
    return t


def tie_margin(tie_tol: Any) -> float:
    """The estimator's ``tie_tol``: 'auto' -> 0, no margin beyond the rigorous
    rounding-error bound of the transfer test (DESIGN.md §3.1); a float is an
    extra *relative* margin."""
    if isinstance(tie_tol, str):
        if tie_tol != "auto":
            raise ValueError(f"tie_tol must be 'auto' or a float in [0, 1); got {tie_tol!r}")
        return 0.0
    return float(tie_tol)


def validate(cfg: HWConfig) -> None:
    for key in ("quick_transfer", "cycle_detection", "center", "fast_distances"):
        v = getattr(cfg, key)
        if not isinstance(v, (bool, np.bool_)):
            raise ValueError(f"{key} must be a bool; got {v!r}")
    if cfg.live_sets not in LIVE_SETS:
        raise ValueError(f"live_sets must be one of {LIVE_SETS}; got {cfg.live_sets!r}")
    cap = cfg.qtran_cap
    if not (
        cap is None
        or (isinstance(cap, str) and cap == "r")
        or (isinstance(cap, numbers.Integral) and not isinstance(cap, bool) and int(cap) >= 1)
    ):
        raise ValueError(f"qtran_cap must be None, 'r' or an int >= 1; got {cap!r}")
    _tie(cfg.tie_tol)
    if cfg.finish not in ("certify", "polish"):
        raise ValueError(f"finish must be 'certify' or 'polish'; got {cfg.finish!r}")
    if cfg.errors not in ("repair", "r", "1979"):
        raise ValueError(f"errors must be 'repair', 'r' or '1979'; got {cfg.errors!r}")


def cap_steps(cfg: HWConfig, n_samples: int) -> int:
    """The step cap C (0: none)."""
    cap = cfg.qtran_cap
    if cap is None:
        return 0
    if isinstance(cap, str):
        return r_cap_steps(n_samples)
    return int(cap)


def core_params(cfg: HWConfig, n_samples: int, n_features: int, tie_tol: Any) -> dict[str, Any]:
    """Parameters of the compiled engine (``algorithm="hartigan-wong"``).
    ``tie_tol``: the estimator's (relative margin of the rigorous test)."""
    t = _tie(cfg.tie_tol)
    rigorous = t == "rigorous"
    return {
        "algorithm": "hartigan-wong",
        "quick_transfer": bool(cfg.quick_transfer),
        "live_sets": cfg.live_sets,
        "qtran_cap": cap_steps(cfg, n_samples),
        "hw_tie_tol": tie_margin(tie_tol) if rigorous else float(t),
        "hw_rigorous": rigorous,
        "hw_cycle_detection": bool(cfg.cycle_detection),
        "hw_fast_distances": bool(cfg.fast_distances),
        "hw_empty_error": cfg.errors != "repair",
        "finish": cfg.finish,
    }


def describe(cfg: HWConfig, n_samples: int, n_features: int, tie_tol: Any) -> dict[str, Any]:
    d = asdict(cfg)
    d["qtran_cap"] = cap_steps(cfg, n_samples) or None
    prm = core_params(cfg, n_samples, n_features, tie_tol)
    d["tie_tol"] = "rigorous" if prm["hw_rigorous"] else prm["hw_tie_tol"]
    d["margin"] = prm["hw_tie_tol"]
    return d


# ---------------------------------------------------------------------------
# Settings that can cycle or stop at a non-fixed point (developer guide)
# ---------------------------------------------------------------------------
def risks(cfg: HWConfig) -> list[str]:
    out = []
    if cfg.tie_tol != "rigorous" and not cfg.cycle_detection:
        if cfg.quick_transfer and cfg.qtran_cap is None:
            out.append(
                "the quick-transfer stage has no step cap and can cycle forever on "
                "rounding-level transfers (near-duplicate points); it is stopped by a safety "
                f"limit of {SAFETY_STEPS_PER_POINT} * n_samples steps"
            )
        if not cfg.quick_transfer:
            out.append(
                "optimal-transfer passes alone can move points back and forth on "
                "rounding-level transfers until max_iter (near-duplicate points)"
            )
        if cfg.live_sets == "off":
            out.append(
                "without live sets, transfers whose gain is a rounding-level tie can be "
                "repeated until max_iter (duplicate points)"
            )
    if cfg.live_sets == "burkardt" and cfg.finish != "polish":
        out.append(
            "Burkardt's live-set test can stop at a partition that is not a Hartigan fixed point"
        )
    return out


def count_duplicate_rows(X: np.ndarray) -> int:
    """Rows that exactly repeat an earlier row (64-bit row hashes, O(n d))."""
    if X.shape[0] < 2 or X.shape[1] == 0:
        return 0
    bits = np.ascontiguousarray(X).view(np.uint64 if X.dtype == np.float64 else np.uint32)
    mult = np.random.default_rng(12345).integers(1, 2**63, size=bits.shape[1], dtype=np.uint64)
    mult |= np.uint64(1)
    h = np.empty(bits.shape[0], dtype=np.uint64)
    rows = max(1, (1 << 19) // bits.shape[1])  # 4 MiB of uint64 temporaries per chunk
    with np.errstate(over="ignore"):
        for i0 in range(0, bits.shape[0], rows):
            blk = bits[i0 : i0 + rows].astype(np.uint64)
            blk ^= blk >> np.uint64(29)  # the low bits of floats are often all zero
            blk *= mult
            blk.sum(axis=1, dtype=np.uint64, out=h[i0 : i0 + rows])
    return int(X.shape[0] - np.unique(h).size)


def risk_message(who: str, risk_list: list[str], X: np.ndarray) -> str:
    ndup = count_duplicate_rows(X)
    return (
        f"{who}: "
        + "; ".join(risk_list)
        + (f". X has {ndup} exact duplicate rows, which makes this likely" if ndup else "")
        + ". algorithm='hartigan-wong' (robust) avoids this."
    )


def runtime_warning(info: dict[str, Any], max_iter: int, cap: int) -> str | None:
    """Warning after a run: R's text for faults 2 and 4; ours for 5 and 6."""
    f = info.get("ifault")
    if f == 2:
        return r_not_converged(max_iter)
    if f == 4:
        msg = r_cap_exceeded(cap)
    elif f == 5:
        msg = (
            "Hartigan-Wong: the quick-transfer stage did not end within the safety limit of "
            f"{SAFETY_STEPS_PER_POINT} * n_samples steps (below the step cap, if any): it "
            "cycles on rounding-level transfers"
        )
    elif f == 6:
        msg = (
            "Hartigan-Wong: cycle detected (the partition recurred after transfers with "
            "rounding-level gains); stopped"
        )
    else:
        return None
    if info.get("n_polish"):
        msg += "; finished by exact sequential passes"
    if info.get("converged") and info.get("hartigan_stable"):
        msg += "; the result is a verified Hartigan fixed point"
    return msg


def check_wrapper(errors: str, n: int, k: int, init_centers: np.ndarray | None) -> None:
    """R's wrapper errors ([HW-22]/[HW-23]) and the published fault 3."""
    if errors == "r":
        if init_centers is not None and len(np.unique(init_centers, axis=0)) < k:
            raise ValueError(R_NOT_DISTINCT)
        if k >= n and k > 1:  # k = 1 (MacQueen in R) also accepts a single row
            raise ValueError(R_K_RANGE)
    elif errors == "1979" and not 1 < k < n:
        raise ValueError(
            "Hartigan-Wong (1979): IFAULT = 3, the number of clusters must satisfy "
            "1 < k < n_samples"
        )


def r_k1_result(res: Any, X: np.ndarray) -> None:
    """R's result for k = 1, in place of the search's in ``res`` (a
    ``BackendResult``): R runs MacQueen's algorithm there (one cluster,
    ``iter = 1``, no Hartigan-Wong fault code: ``ifault`` is NULL).  The
    centre, ``withinss`` and ``tot.withinss`` (R's sums, bit for bit) are
    computed by the one-cluster path of :func:`hartigan_wong.kmeans_hw`.
    ``X``: the rows in the original coordinates."""
    r = kmeans_hw(X, X[:1], 1, flavour="r")  # k = 1 uses neither the centre nor iter_max
    tot = float(r.tot_withinss)
    res.centers = np.asarray(r.centers, dtype=np.float64)
    res.inertia = tot
    res.info.update(
        ifault=r.ifault,
        iter=int(r.iter),
        withinss=[float(v) for v in r.withinss],
        tot_withinss=tot,
        inertia=tot,
    )
