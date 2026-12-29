# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Implementation-independent verifiers (plain NumPy + exact rationals).

Hartigan fixed point
--------------------
For a partition with (weighted) cluster sizes ``W_j`` and means ``c_j``, moving
sample ``i`` (weight ``w``) from its cluster ``a`` to ``b != a`` changes the SSE
by exactly::

    delta_ib = w W_b/(W_b + w) ||x_i - c_b||^2  -  w W_a/(W_a - w) ||x_i - c_a||^2
               \\__________ insertion ________/    \\_________ removal _________/

(an empty cluster ``b`` has insertion cost 0).  The partition is a *Hartigan
fixed point* if no ``delta_ib < 0``.  Samples alone in their cluster (or the
only one with positive weight) are exempt (moving them would empty a
cluster; every algorithm in the suite keeps ``k`` clusters).

Exact decision (no tolerance)
-----------------------------
:func:`hartigan_violations` decides ``delta_ib < 0`` *exactly* for the data
as given (no centring): floats are dyadic rationals, cluster sums and means
are computed as :class:`fractions.Fraction`.  To keep this fast, a float64
filter classifies each (sample, cluster) pair first, using the correctly
rounded exact means and a rigorous per-coordinate bound on the rounding error
of the computed ``delta`` (see :func:`_filter`); only pairs within that bound
of zero are evaluated in rational arithmetic.  Exact ties are not violations.
This shares no tolerance model with any implementation under test.

Implementations computing in reduced precision (float32 arithmetic) may pass
``rtol`` (e.g. :data:`TIE_RTOL_F32`): a sample is then flagged only if the
exact gain exceeds ``rtol`` times its exact removal cost.

Lloyd fixed point
-----------------
Every sample's own centre is (weakly) nearest:
``||x_i - c_a||^2 <= min_j ||x_i - c_j||^2 * (1 + rtol) + atol``.
Hartigan-stable implies Lloyd-stable (the removal factor ``W_a/(W_a-w) > 1 >
W_b/(W_b+w)``), which the property tests check.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np

__all__ = [
    "FLOAT64_RTOL",
    "TIE_RTOL_F32",
    "centroids",
    "fixed_point_violations",
    "float64_violations",
    "hartigan_violations",
    "is_hartigan_stable",
    "lloyd_violations",
    "same_partition",
    "sq_distances",
    "sse",
    "transfer_deltas",
]

#: Relative slack for implementations that compute in float32 arithmetic.
TIE_RTOL_F32 = 1e-5
#: Rounding-level slack for implementations that decide with the published
#: strict float64 tests (capability ``fixed_point="float64"``).
FLOAT64_RTOL = 1e-9
_U = 2.0**-53
_TINY = 2.0**-1074
_NORMAL = 2.0**-1022  # smallest normal: below it no relative error bound holds


def _prep(
    X: Any, labels: Any, k: int | None, w: Any
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError("X must be 2-d")
    lab = np.asarray(labels).astype(np.int64)
    if lab.shape != (X.shape[0],):
        raise ValueError("labels must have shape (n_samples,)")
    if k is None:
        k = int(lab.max()) + 1 if lab.size else 0
    if lab.size and (lab.min() < 0 or lab.max() >= k):
        raise ValueError("labels outside 0..k-1")
    ww = np.ones(X.shape[0]) if w is None else np.asarray(w, dtype=np.float64)
    return X, lab, int(k), ww


def centroids(X: Any, labels: Any, k: int | None = None, sample_weight: Any = None) -> np.ndarray:
    """(Weighted) means of the clusters, float64; empty clusters give NaN rows."""
    X, lab, k, w = _prep(X, labels, k, sample_weight)
    W = np.bincount(lab, weights=w, minlength=k)
    S = np.zeros((k, X.shape[1]))
    np.add.at(S, lab, X * w[:, None])
    with np.errstate(invalid="ignore", divide="ignore"):
        return S / W[:, None]


def sq_distances(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances by direct differences (no GEMM expansion,
    hence no cancellation); (n, k) float64."""
    X = np.asarray(X, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)
    out = np.empty((X.shape[0], C.shape[0]))
    for j in range(C.shape[0]):
        diff = X - C[j]
        out[:, j] = np.einsum("ij,ij->i", diff, diff)
    return out


def sse(X: Any, labels: Any, k: int | None = None, sample_weight: Any = None) -> float:
    """(Weighted) SSE of a partition w.r.t. its own means."""
    X, lab, k, w = _prep(X, labels, k, sample_weight)
    C = centroids(X, lab, k, w)
    diff = X - C[lab]
    return float(np.dot(w, np.einsum("ij,ij->i", diff, diff)))


def transfer_deltas(
    X: Any, labels: Any, k: int | None = None, sample_weight: Any = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(delta, removal, scale)``: ``delta[i, j]`` = SSE change of moving
    sample ``i`` to cluster ``j`` (``0`` for its own cluster, ``+inf`` for
    pinned singletons), ``removal[i]`` = its removal cost and ``scale[i]`` =
    ``removal[i] + w_i ||x_i - xbar||^2`` (the tolerance scale).  Coordinates
    are centred first (translation invariance, better rounding)."""
    X, lab, k, w = _prep(X, labels, k, sample_weight)
    n = X.shape[0]
    xbar = np.average(X, axis=0, weights=w) if n else np.zeros(X.shape[1])
    Xc = X - xbar
    W = np.bincount(lab, weights=w, minlength=k)
    C = centroids(Xc, lab, k, w)
    C = np.where(np.isnan(C), 0.0, C)
    D = sq_distances(Xc, C)
    Wb = W[None, :]
    ins = w[:, None] * (Wb / (Wb + w[:, None])) * D
    ins[:, W == 0] = 0.0
    Wa = W[lab]
    rem_w = Wa - w
    with np.errstate(divide="ignore", invalid="ignore"):
        removal = np.where(rem_w > 0, w * (Wa / rem_w) * D[np.arange(n), lab], np.inf)
    delta = ins - removal[:, None]
    delta[np.arange(n), lab] = 0.0
    pinned = ~(rem_w > 0)
    delta[pinned] = np.inf
    delta[pinned, lab[pinned]] = 0.0
    scale = np.where(pinned, 0.0, removal) + w * np.einsum("ij,ij->i", Xc, Xc)
    return delta, removal, scale


def _fraction_sums(
    X: np.ndarray, lab: np.ndarray, k: int, w: np.ndarray
) -> tuple[list[Fraction], list[list[Fraction]]]:
    """Exact cluster weights and weighted coordinate sums (positive weights)."""
    d = X.shape[1]
    Wf = [Fraction(0)] * k
    Sf = [[Fraction(0)] * d for _ in range(k)]
    for j in range(k):
        m = np.flatnonzero((lab == j) & (w > 0))
        if m.size == 0:
            continue
        wq = [Fraction(float(v)) for v in w[m]]
        Wf[j] = sum(wq, Fraction(0))
        for q in range(d):
            Sf[j][q] = sum(
                (wi * Fraction(float(x)) for wi, x in zip(wq, X[m, q], strict=True)), Fraction(0)
            )
    return Wf, Sf


def _float_or_inf(v: Fraction) -> float:
    """``float(v)`` for ``v >= 0``, or ``inf`` beyond the float range."""
    try:
        return float(v)
    except OverflowError:
        return float("inf")


def _filter(
    X: np.ndarray, lab: np.ndarray, w: np.ndarray, C: np.ndarray, Wfl: np.ndarray, pinned: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Float64 transfer costs with rigorous error bounds.

    ``C`` are the correctly rounded exact means (``|C - c| <= u |C|``, plus a
    subnormal half-ulp) and ``Wfl`` the correctly rounded exact weights.  Per
    coordinate, ``t^ = fl(x - C)`` is within ``e = u|C| + u|t^| + tiny`` of the
    exact ``t``, so ``|t^2 - t^^2| <= e (2|t^| + e)``; the computed sum of the
    ``fl(t^^2)`` is within ``gamma_d`` of ``sum t^^2``; the computed factors
    are within ``6u`` of the exact ones (if they and the weight ratios are
    normal numbers; a subnormal or zero one is "unknown").  An infinite
    ``Wfl`` (a total weight beyond the float range) is "unknown" too.
    Returns ``(ins, e_ins, rem, e_rem)`` with ``|exact - computed| <= e``
    (doubled for the rounding of the bound itself); NaN/inf (overflow) means
    "unknown"."""
    n, d = X.shape
    k = C.shape[0]
    gam = d * _U / (1 - d * _U)
    ins = np.empty((n, k))
    eins = np.empty((n, k))
    with np.errstate(over="ignore", invalid="ignore", under="ignore", divide="ignore"):
        for j in range(k):
            t = X - C[j]
            at = np.abs(t)
            e = _U * np.abs(C[j]) + _U * at + 2 * _TINY
            D = np.einsum("ij,ij->i", t, t)
            errD = (e * (2 * at + e)).sum(axis=1) + gam * (t * t).sum(axis=1) + d * _TINY
            r = Wfl[j] / (Wfl[j] + w)
            f = w * r
            ins[:, j] = f * D
            eins[:, j] = 2.0 * (f * (errD + 7 * _U * D)) + 2 * _TINY
            eins[~((r >= _NORMAL) & (f >= _NORMAL)), j] = np.inf  # no relative bound
            if Wfl[j] == 0:
                ins[:, j] = 0.0
                eins[:, j] = 0.0
        Wa = Wfl[lab]
        remw = Wa - w
        ok = ~pinned & (remw > 8 * _U * Wa)
        fa = np.where(ok, w * (Wa / np.where(ok, remw, 1.0)), np.nan)
        fa[~(fa >= _NORMAL)] = np.nan  # subnormal or zero: no relative bound
        rf = 6 * _U + 4 * _U * Wa / np.where(ok, remw, 1.0)
        Ca = C[lab]
        t = X - Ca
        at = np.abs(t)
        e = _U * np.abs(Ca) + _U * at + 2 * _TINY
        Da = np.einsum("ij,ij->i", t, t)
        errDa = (e * (2 * at + e)).sum(axis=1) + gam * (t * t).sum(axis=1) + d * _TINY
        rem = fa * Da
        erem = 2.0 * (fa * (errDa + (rf + _U) * Da)) + 2 * _TINY
    return ins, eins, rem, erem


def hartigan_violations(
    X: Any,
    labels: Any,
    k: int | None = None,
    sample_weight: Any = None,
    rtol: float = 0.0,
) -> np.ndarray:
    """Boolean mask of samples having a strictly SSE-improving single transfer,
    decided exactly (``rtol = 0``), or improving by more than ``rtol`` times
    the removal cost."""
    X, lab, k, w = _prep(X, labels, k, sample_weight)
    n, d = X.shape
    if n == 0:
        return np.zeros(0, dtype=bool)
    if not np.all(np.isfinite(X)):
        raise ValueError("X must be finite")
    Wf, Sf = _fraction_sums(X, lab, k, w)
    npos = np.bincount(lab[w > 0], minlength=k)
    pinned = (w == 0) | (npos[lab] <= 1)
    C = np.array([[float(Sf[j][q] / Wf[j]) if Wf[j] else 0.0 for q in range(d)] for j in range(k)])
    C = C.reshape(k, d)
    Wfl = np.array([_float_or_inf(v) for v in Wf])  # inf: decided in rational arithmetic
    ins, eins, rem, erem = _filter(X, lab, w, C, Wfl, pinned)
    fac = 1.0 - rtol
    rows = np.arange(n)
    with np.errstate(invalid="ignore"):
        lo_thr = (rem - erem) * fac  # exact threshold >= lo_thr (rtol tiny vs. rounding)
        hi_thr = (rem + erem) * fac
        lo_ins = ins - eins
        # an overflowed (inf) lower bound is not a bound: undecided
        sure = (ins + eins < lo_thr[:, None]) & (lo_thr < np.inf)[:, None]
        maybe = ~((lo_ins >= hi_thr[:, None]) & (lo_ins < np.inf))
    sure[rows, lab] = False
    maybe[rows, lab] = False
    out = sure.any(axis=1)
    out[pinned] = False
    todo = np.flatnonzero(~out & ~pinned & maybe.any(axis=1))
    cache: dict[tuple[bytes, int, float], bool] = {}
    for i in todo:
        key = (X[i].tobytes(), int(lab[i]), float(w[i]))
        if key in cache:
            out[i] = cache[key]
            continue
        a = int(lab[i])
        wi = Fraction(float(w[i]))
        xi = [Fraction(float(v)) for v in X[i]]

        def dist(j: int, xi: list[Fraction] = xi) -> Fraction:
            return sum(((xq - Sf[j][q] / Wf[j]) ** 2 for q, xq in enumerate(xi)), Fraction(0))

        stay = wi * Wf[a] / (Wf[a] - wi) * dist(a)
        thr = stay * Fraction(fac)
        v = False
        for j in np.flatnonzero(maybe[i]):
            j = int(j)
            cost = Fraction(0) if Wf[j] == 0 else wi * Wf[j] / (Wf[j] + wi) * dist(j)
            if cost < thr:
                v = True
                break
        cache[key] = v
        out[i] = v
    return out


def is_hartigan_stable(X: Any, labels: Any, k: int | None = None, **kw: Any) -> bool:
    """True iff no sample has a strictly improving transfer (exact)."""
    return not bool(np.any(hartigan_violations(X, labels, k, **kw)))


def float64_violations(
    X: Any,
    labels: Any,
    k: int | None = None,
    sample_weight: Any = None,
    rtol: float = FLOAT64_RTOL,
) -> np.ndarray:
    """Relaxed check for implementations that decide with strict floating-point
    tests (R's Hartigan-Wong, the published 1979 program): flags sample ``i``
    only if its best transfer gain, computed in float64 from centred
    coordinates, exceeds ``rtol * (removal_i + w_i ||x_i - xbar||^2)``.  Such
    implementations can legitimately stop at a partition with a rounding-level
    improving transfer (their own decisions are rounded), so the exact
    :func:`hartigan_violations` does not apply to them."""
    delta, _, scale = transfer_deltas(X, labels, k, sample_weight)
    if delta.size == 0:
        return np.zeros(delta.shape[0], dtype=bool)
    return delta.min(axis=1) < -rtol * scale


def fixed_point_violations(
    capabilities: Any, X: Any, labels: Any, k: int | None = None, sample_weight: Any = None
) -> np.ndarray:
    """The fixed-point check an adapter promises (``Capabilities.fixed_point``)."""
    if getattr(capabilities, "fixed_point", "exact") == "float64":
        return float64_violations(X, labels, k, sample_weight)
    return hartigan_violations(X, labels, k, sample_weight)


def lloyd_violations(
    X: Any, labels: Any, centers: Any = None, k: int | None = None, rtol: float = 1e-9
) -> np.ndarray:
    """Samples whose own centre is not (weakly) the nearest one.  ``centers``
    default to the means of ``labels``."""
    X, lab, k, _ = _prep(X, labels, k, None)
    xbar = X.mean(axis=0) if X.shape[0] else np.zeros(X.shape[1])
    Xc = X - xbar
    C = centroids(Xc, lab, k) if centers is None else np.asarray(centers, np.float64) - xbar
    C = np.where(np.isnan(C), np.inf, C)
    D = sq_distances(Xc, C)
    own = D[np.arange(len(lab)), lab]
    atol = rtol * np.einsum("ij,ij->i", Xc, Xc) + 1e-300
    return own > D.min(axis=1) * (1 + rtol) + atol


def same_partition(a: Any, b: Any) -> bool:
    """True if two labelings define the same partition (up to renaming)."""
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return False
    pairs = set(zip(a.tolist(), b.tolist(), strict=True))
    return len(pairs) == len(set(a.tolist())) == len(set(b.tolist()))
