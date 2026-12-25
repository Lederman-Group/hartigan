# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Public functional API: :func:`kmeans_hw` and its result type."""

from __future__ import annotations

import numbers
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import _engine
from ._flavours import Flavour, resolve_flavour
from ._rules import (
    R_EMPTY,
    R_ITER_MAX,
    R_K_RANGE,
    R_MORE_CENTERS,
    R_NCOL,
    R_NOT_DISTINCT,
    STOP_REASONS,
    r_cap_exceeded,
    r_not_converged,
)

#: largest ``iter_max`` accepted (the engine counts in a signed 64-bit integer)
_MAX_ITER = 2**62
#: bytes of binary64 per chunk when converting large inputs (no full-size
#: temporaries besides the working copy)
_CHUNK_BYTES = 1 << 22

__all__ = [
    "ConvergenceWarning",
    "HartiganWongError",
    "KMeansHWResult",
    "kmeans_hw",
]

_LIVE_CODE = {
    "off": _engine.LIVE_OFF,
    "exact": _engine.LIVE_EXACT,
    "burkardt": _engine.LIVE_BURKARDT,
}


class HartiganWongError(ValueError):
    """The algorithm could not start (``ifault`` 1: an initial centre got no
    point; ``ifault`` 3: ``k`` out of range), or R's wrapper refused the input.
    ``ifault`` holds the fault code (``None`` for R's input checks)."""

    def __init__(self, message: str, ifault: int | None = None) -> None:
        super().__init__(message)
        self.ifault = ifault


class ConvergenceWarning(UserWarning):
    """The run stopped at the iteration limit (``ifault`` 2), the
    quick-transfer step cap (``ifault`` 4) or the safety limit (``ifault`` 5)."""


@dataclass(frozen=True, eq=False)
class KMeansHWResult:
    """Result of :func:`kmeans_hw`, with the fields of R's ``kmeans`` object.

    Attributes
    ----------
    cluster : ndarray of int64, shape (m,)
        Cluster of every point, **0-based** (R's ``cluster - 1``): cluster
        ``j`` is the one seeded by row ``j`` of the initial centres.
    centers : ndarray, shape (k, d)
        Cluster means, recomputed from the final partition (float64; float32
        for the binary32 flavour).
    totss : float
        Total sum of squares about the overall mean.
    withinss : ndarray, shape (k,)
        Within-cluster sums of squares.
    tot_withinss : float
        ``sum(withinss)``.
    betweenss : float
        ``totss - tot_withinss``.
    size : ndarray of int64, shape (k,)
        Number of points per cluster.
    iter : int
        Iterations.  R flavour: as R reports it, i.e. ``iter_max + 1`` when
        the iteration limit was reached (``ifault`` 2).  Other flavours: the
        index of the iteration in which the run stopped (``iter_max`` for
        ``ifault`` 2).
    ifault : int or None
        0 converged, 2 iteration limit, 4 quick-transfer step cap, 5 safety
        limit of a quick-transfer stage (never in R: R's cap comes first);
        ``None`` for ``k = 1`` in the R flavour (as R).
    flavour : Flavour
        The variant that produced the result.
    iter_max : int
        The iteration limit of the call.
    info : dict
        Diagnostics: numbers of optimal / quick transfers and visits, the
        step cap and safety limit used.
    """

    cluster: np.ndarray
    centers: np.ndarray
    totss: float
    withinss: np.ndarray
    tot_withinss: float
    betweenss: float
    size: np.ndarray
    iter: int
    ifault: int | None
    flavour: Flavour
    iter_max: int
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def converged(self) -> bool:
        """The algorithm's own convergence rule was met (``ifault`` 0, or the
        trivial ``k = 1`` result)."""
        return self.ifault in (0, None)

    @property
    def n_iter(self) -> int:
        """``min(iter, iter_max)`` (the convention of hartigan-testkit)."""
        return min(self.iter, self.iter_max)

    @property
    def stop_reason(self) -> str:
        return "converged" if self.ifault is None else STOP_REASONS[self.ifault]

    def __repr__(self) -> str:
        k, d = self.centers.shape
        return (
            f"KMeansHWResult(flavour={self.flavour.name!r}, m={self.cluster.shape[0]}, d={d}, "
            f"k={k}, iter={self.iter}, ifault={self.ifault}, "
            f"tot_withinss={self.tot_withinss!r})"
        )


# ---------------------------------------------------------------------------
# input handling
# ---------------------------------------------------------------------------
def _as_array(a: Any, what: str) -> np.ndarray:
    """``a`` as a real numeric 2-D array (any dtype/layout; 1-D = one column,
    as R's ``as.matrix``), without copying when possible."""
    if hasattr(a, "toarray") or type(a).__module__.startswith("scipy.sparse"):
        raise TypeError(f"{what}: sparse matrices are not supported; pass a dense array")
    arr = np.asarray(a)
    kind = arr.dtype.kind
    if kind == "c":
        raise TypeError(f"{what}: complex values are not supported")
    if kind not in "biuf":
        # object, str, bytes, void, datetime64 ('M') and timedelta64 ('m')
        raise TypeError(f"{what}: expected a real numeric array, got dtype {arr.dtype}")
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    elif arr.ndim != 2:
        raise ValueError(f"{what}: expected a 2-D array (or 1-D for one column), got {arr.ndim}-D")
    return arr


def _converted(arr: np.ndarray, what: str, dtype: type) -> np.ndarray:
    """A finite C-contiguous copy-or-view of the 2-D array ``arr`` in
    ``dtype`` (float64, or float32 via float64 = R's ``as.double`` followed by
    rounding to binary32).  Converts and checks in row chunks: no full-size
    temporary besides the result (the finiteness check runs in the engine)."""
    if arr.dtype == dtype and arr.flags.c_contiguous:
        out = arr
    else:
        out = np.empty(arr.shape, dtype=dtype)
        rows = max(1, _CHUNK_BYTES // (8 * max(arr.shape[1], 1)))
        with np.errstate(over="ignore"):
            for i0 in range(0, arr.shape[0], rows):
                block = arr[i0 : i0 + rows]
                if dtype is np.float32 and block.dtype != np.float32:
                    # as R: coerce to double first
                    block = block.astype(np.float64, copy=False)
                out[i0 : i0 + rows] = block
    if out.size and not _engine.all_finite(out.reshape(-1)):
        if dtype is np.float32 and _engine.all_finite(
            np.ascontiguousarray(arr, dtype=np.float64).reshape(-1)
        ):
            raise ValueError(
                f"{what} has values outside the float32 range (this flavour computes in binary32)"
            )
        raise ValueError(f"{what} contains NaN or infinite values")
    return out


def _data_rows(arr: np.ndarray) -> np.ndarray:
    """The data as the engine reads them: float32 input stays float32 (a
    view when C-contiguous; the engine reads fl64(x), which is exact, so
    this is R's ``as.double(x)`` without a binary64 copy); anything else is
    converted to binary64 by :func:`_converted`."""
    if arr.dtype == np.float32:
        out = np.ascontiguousarray(arr)
        if out.size and not _engine.all_finite(out.reshape(-1)):
            raise ValueError("X contains NaN or infinite values")
        return out
    return _converted(arr, "X", np.float64)


def _as_matrix(a: Any, what: str, dtype: type = np.float64) -> np.ndarray:
    """A finite C-contiguous 2-D copy-or-view of ``a`` in ``dtype``."""
    return _converted(_as_array(a, what), what, dtype)


def _random_centers(X: np.ndarray, k: int, random_state: Any) -> np.ndarray:
    """``k`` distinct rows of ``X``, drawn uniformly without replacement from
    the distinct rows (NumPy's random numbers; this does *not* reproduce R's
    RNG), as float64.  ``random_state``: None, an int, a ``numpy.random.Generator``, a
    ``BitGenerator``/``SeedSequence`` or a legacy ``numpy.random.RandomState``."""
    _, first = np.unique(X, axis=0, return_index=True)
    first.sort()
    if k > first.size:
        raise HartiganWongError("more cluster centers than distinct data points.")
    if isinstance(random_state, np.random.RandomState):
        pick = random_state.choice(first.size, size=k, replace=False)
    else:
        try:
            rng = np.random.default_rng(random_state)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                "random_state must be None, an int, a numpy.random.Generator, "
                f"BitGenerator, SeedSequence or RandomState; got {random_state!r}"
            ) from exc
        pick = rng.choice(first.size, size=k, replace=False)
    return np.array(X[first[pick]], dtype=np.float64, order="C")


def _has_duplicate_rows(C: np.ndarray) -> bool:
    """R's ``any(duplicated(centers))`` for finite centres (``-0 == +0``)."""
    rows = np.ascontiguousarray(C) + 0.0  # -0.0 + 0.0 = +0.0
    return len({r.tobytes() for r in rows}) < len(rows)


def _check_iter_max(iter_max: Any) -> int:
    if isinstance(iter_max, bool) or not isinstance(iter_max, numbers.Integral):
        raise TypeError(f"iter_max must be an integer; got {iter_max!r}")
    it = int(iter_max)
    if it > _MAX_ITER:
        raise ValueError(f"iter_max must be at most 2**62; got {it}")
    return it


# ---------------------------------------------------------------------------
# main entry point
# ---------------------------------------------------------------------------
def kmeans_hw(
    X: Any,
    centers: Any,
    iter_max: int = 10,
    *,
    flavour: str | Flavour = "r",
    random_state: Any = None,
) -> KMeansHWResult:
    """Hartigan-Wong k-means (Algorithm AS 136), clean-room implementation.

    With the default ``flavour="r"`` the result reproduces R's
    ``stats::kmeans(X, centers, iter.max = iter_max, algorithm =
    "Hartigan-Wong")`` bit for bit for a given matrix of initial centres:
    labels, centres, ``withinss``, ``iter``, ``ifault`` and the warnings.

    Parameters
    ----------
    X : array-like, shape (m, d) or (m,)
        Data (real numbers; integers and booleans are converted to float64,
        1-D input is one column).  NaN and infinite values are rejected.
    centers : array-like, shape (k, d), or int
        Initial centres (row ``j`` seeds cluster ``j``), or the number of
        clusters ``k``: then ``k`` distinct rows of ``X`` are drawn with
        ``numpy.random.default_rng(random_state)`` -- this does **not**
        reproduce R's random numbers.
    iter_max : int, default 10
        Maximum number of iterations (R's ``iter.max``; same default).
    flavour : {"r", "1979", "1979-f32", "burkardt"} or Flavour
        Variant (see :data:`hartigan_wong.FLAVOURS` and :class:`Flavour`).
    random_state : None, int, numpy.random.Generator or numpy.random.RandomState
        Only used when ``centers`` is an int.

    Returns
    -------
    KMeansHWResult

    Raises
    ------
    HartiganWongError (a ValueError)
        R flavour: non-distinct initial centres, more centres than points,
        ``k >= m`` (R: "number of cluster centres must lie between 1 and
        nrow(x)"), an initial centre without points ("empty cluster: try a
        better set of initial centers").  Other flavours: ``ifault`` 3
        (``k`` not in ``2..m-1``) and ``ifault`` 1 (empty initial cluster).
    ValueError, TypeError
        Invalid input (NaN/inf, shapes, dtypes, ``iter_max < 1``).

    Warns
    -----
    ConvergenceWarning
        R's messages: "did not converge in N iterations" (``ifault`` 2),
        "Quick-TRANSfer stage steps exceeded maximum (= C)" (``ifault`` 4);
        and the safety-limit stop of a quick-transfer stage (``ifault`` 5).
    """
    fl = resolve_flavour(flavour)
    Xa = _as_array(X, "X")
    m, d = Xa.shape
    if m < 1 or d < 1:
        raise ValueError(f"X must have at least one row and one column; got shape {Xa.shape}")
    iter_max = _check_iter_max(iter_max)
    work = np.float32 if fl.precision == "float32" else np.float64
    # the binary64 data (R's as.double) are needed for totss; float32 input
    # is read as fl64(x) directly (no copy), other input converted once; the
    # binary32 flavour converts the original input in chunks, without a
    # binary64 copy
    Xd = _data_rows(Xa)

    # ---- initial centres ----------------------------------------------------------
    if isinstance(centers, numbers.Integral) and not isinstance(centers, bool):
        k = int(centers)
        if k < 1 or k > m:
            raise HartiganWongError(
                R_K_RANGE
                if fl.wrapper == "r"
                else f"the number of clusters must lie between 1 and {m}; got {k}",
                ifault=3,
            )
        C0 = _random_centers(Xd, k, random_state)
    else:
        C0 = _as_matrix(centers, "centers")
        k = C0.shape[0]
        if k < 1:
            raise ValueError("centers must have at least one row")

    if fl.wrapper == "r":
        # R's checks, in R's order
        if _has_duplicate_rows(C0):
            raise HartiganWongError(R_NOT_DISTINCT)
        if m < k:
            raise HartiganWongError(R_MORE_CENTERS)
        if iter_max < 1:
            raise ValueError(R_ITER_MAX)
        if C0.shape[1] != d:
            raise ValueError(R_NCOL)
        if k == 1:
            return _single_cluster(Xd, Xa, fl, iter_max)
    else:
        if iter_max < 1:
            raise ValueError("iter_max must be positive")
        if C0.shape[1] != d:
            raise ValueError(f"X has {d} columns but centers has {C0.shape[1]}: they must be equal")

    # ---- run -----------------------------------------------------------------------------
    if work is np.float64:
        Xw, Cw = Xd, C0
    else:
        Xw = _converted(Xa, "X", np.float32)
        Cw = _converted(C0, "centers", np.float32)
    cap = fl.cap_steps(m)
    safety = fl.safety_steps(m)
    out = _engine.run(
        Xw,
        Cw,
        iter_max,
        quick_transfer=fl.quick_transfer,
        live_sets=_LIVE_CODE[fl.live_sets],
        qtran_cap=cap,
        safety_limit=safety,
    )
    fault = out["fault"]
    if fault == 3:
        raise HartiganWongError(
            R_K_RANGE
            if fl.wrapper == "r"
            else f"ifault 3: the number of clusters must satisfy 1 < k < m (k={k}, m={m})",
            ifault=3,
        )
    if fault == 1:
        raise HartiganWongError(
            R_EMPTY
            if fl.wrapper == "r"
            else "ifault 1: an initial centre is not the nearest centre of any point "
            "(empty cluster)",
            ifault=1,
        )

    it = out["iter"]
    if fault == 2:
        warnings.warn(r_not_converged(iter_max), ConvergenceWarning, stacklevel=2)
        if fl.wrapper == "r":
            it = iter_max + 1
    elif fault == 4:
        warnings.warn(r_cap_exceeded(cap), ConvergenceWarning, stacklevel=2)
    elif fault == 5:
        warnings.warn(
            f"the quick-transfer stage did not end within the safety limit of {safety} steps "
            "(it cycles on rounding-level transfers); stopped",
            ConvergenceWarning,
            stacklevel=2,
        )

    withinss = out["withinss"]
    tot = _engine.long_double_sum(np.ascontiguousarray(withinss, dtype=np.float64))
    totss = _engine.column_major_sq_sum_r(Xd)
    info = {
        "n_optimal_transfers": out["n_optimal_transfers"],
        "n_quick_transfers": out["n_quick_transfers"],
        "n_optimal_visits": out["n_optimal_visits"],
        "n_quick_visits": out["n_quick_visits"],
        "n_quick_stages": out["n_quick_stages"],
        "qtran_cap": cap or None,
        "safety_limit": safety or None,
    }
    return KMeansHWResult(
        cluster=out["labels"],
        centers=out["centers"],
        totss=totss,
        withinss=withinss,
        tot_withinss=tot,
        betweenss=totss - tot,
        size=out["size"],
        iter=int(it),
        ifault=int(fault),
        flavour=fl,
        iter_max=iter_max,
        info=info,
    )


def _single_cluster(X: np.ndarray, Xa: np.ndarray, fl: Flavour, iter_max: int) -> KMeansHWResult:
    """R's result for ``k = 1`` (R does not run Hartigan-Wong there; spec
    [HW-26]).  A binary32 flavour with R's wrapper computes the same formulas
    in binary32 on the data rounded to float32 (like its ``k >= 2`` runs)."""
    m = X.shape[0]
    if fl.precision == "float64":
        C, W = _engine.single_cluster_r(X, precision=np.float64)
    else:
        C, W = _engine.single_cluster_r(_converted(Xa, "X", np.float32))
    totss = _engine.column_major_sq_sum_r(X)
    tot = float(W[0])
    return KMeansHWResult(
        cluster=np.zeros(m, dtype=np.int64),
        centers=C,
        totss=totss,
        withinss=W,
        tot_withinss=tot,
        betweenss=totss - tot,
        size=np.array([m], dtype=np.int64),
        iter=1,
        ifault=None,
        flavour=fl,
        iter_max=iter_max,
        info={"k1": "single cluster (R runs MacQueen's algorithm for k = 1)"},
    )
