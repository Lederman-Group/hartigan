# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Exact verification of Hartigan fixed points (no compiled code).

A partition is a *Hartigan fixed point* if no single-point transfer strictly
lowers the (weighted) SSE.  Moving sample ``i`` (weight ``w``) from cluster
``a`` to ``b`` changes the SSE by exactly

    w W_b/(W_b + w) ||x - c_b||^2  -  w W_a/(W_a - w) ||x - c_a||^2.

This module decides the sign of that quantity *exactly*, for the data as given
(the caller's coordinates, no centring), with integer arithmetic:

* every float is a dyadic rational, so ``x = X 2^ex`` and ``w = omega 2^ew``
  with Python integers ``X``, ``omega`` (one common exponent per array);
* cluster sums ``S_j = sum omega X`` and weights ``Omega_j = sum omega`` are
  exact integers;
* ``W_j x - S_j = (Omega_j X - S_j) 2^(ex+ew)``, so the transfer is improving iff

      ||Omega_b X - S_b||^2 Omega_a (Omega_a - omega)
          <  ||Omega_a X - S_a||^2 Omega_b (Omega_b + omega)

  (all integers; an empty cluster ``b`` has insertion cost 0).

Exact evaluation of every (sample, cluster) pair costs O(n k d) big-integer
operations, so a float64 *filter* classifies the pairs first.  It uses
centroids from correctly rounded sums (``math.fsum``) and a rigorous bound on
the rounding error of every computed cost (derivation in DESIGN.md, "Exact
verification"); only samples with a pair whose computed gain is within that
bound of zero are decided exactly (exact integer sums of the clusters
involved are computed on demand).  A weight factor below the normal range
(tiny or subnormal weights) has no relative error bound: its pairs are
decided exactly too.  Exact ties (gain exactly 0) are not violations.

This code shares no tolerance model or arithmetic with the compiled engines;
it decides ``hartigan_stable_`` for the points the engine's own rigorous
classification leaves undecided, and implements
``is_hartigan_stable(..., exact=True)``.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

import numpy as np

__all__ = ["ExactPartition", "check_labels", "exact_moments", "exact_violations"]

_U = 2.0**-53  # unit roundoff of binary64
_TINY = 2.0**-1074  # smallest subnormal
_NORMAL = 2.0**-1022  # smallest normal: below it no relative error bound holds

_shift = np.frompyfunc(lambda a, s: a << s, 2, 1)


def check_labels(labels: Any, n: int, k: int | None = None) -> np.ndarray:
    """``labels`` checked before any conversion or allocation: an integer
    array (no booleans, no floats, even integral ones) of shape ``(n,)`` with
    values in ``0..k-1`` (``k=None``: ``0..n-1``).  Returns it as int64."""
    lab = np.asarray(labels)
    if lab.shape != (n,) or lab.dtype.kind not in "iu":
        raise ValueError("labels must be an integer array of shape (n_samples,)")
    hi = n if k is None else k
    if lab.size and (lab.min() < 0 or lab.max() >= hi):
        raise ValueError(f"labels must be in 0..{hi - 1}")
    return lab.astype(np.int64)


def _min_exponent(A: np.ndarray) -> int:
    """Exponent ``e`` such that every element of ``A`` is an integer multiple
    of ``2**e``.  In blocks of rows (a small fraction of ``A`` at a time)."""
    A = np.asarray(A)
    if A.size == 0:
        return 0
    flat = A.reshape(len(A), -1) if A.ndim > 1 else A.reshape(-1, 1)
    step = max(1, 8192 // max(1, flat.shape[1]))
    lo = None
    for b in range(0, len(flat), step):
        m, e = np.frexp(flat[b : b + step])
        nz = m != 0
        if nz.any():
            v = int(e[nz].min())
            lo = v if lo is None else min(lo, v)
    return lo - 53 if lo is not None else 0


def _to_int(A: np.ndarray, e0: int) -> np.ndarray:
    """``A / 2**e0`` as an object array of Python ints (exact)."""
    m, e = np.frexp(np.asarray(A, dtype=np.float64))
    M = np.ldexp(m, 53).astype(np.int64)  # exact 53-bit integer mantissas
    sh = np.where(M != 0, e.astype(np.int64) - 53 - e0, 0)
    if sh.size and sh.min() < 0:
        raise ValueError("exponent below the common exponent")
    return np.asarray(_shift(M.astype(object), sh.astype(object)), dtype=object).reshape(A.shape)


def _ratio_to_float(num: int, den: int, e: int) -> float:
    """Correctly rounded ``num / den * 2**e`` (``den > 0``)."""
    if e >= 0:
        return (num << e) / den
    return num / (den << -e)


class ExactPartition:
    """Statistics of a partition with exact transfer tests.

    ``X`` (n, d) finite floats (float32 values are exact in float64),
    ``labels`` in ``0..k-1``, optional non-negative weights.  Zero-weight
    samples do not contribute to the statistics and are never violations."""

    def __init__(self, X: Any, labels: Any, k: int, sample_weight: Any = None) -> None:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError("X must be 2-d")
        if not np.all(np.isfinite(X)):
            raise ValueError("exact verification needs finite values")
        self.X = np.ascontiguousarray(X)
        self.n, self.d = X.shape
        self.k = int(k)
        self.labels = check_labels(labels, self.n, self.k).copy()
        self.weighted = sample_weight is not None
        w = np.ones(self.n) if sample_weight is None else np.asarray(sample_weight, np.float64)
        if w.shape != (self.n,) or not np.all(np.isfinite(w)) or np.any(w < 0):
            raise ValueError("sample_weight must be finite, non-negative, shape (n_samples,)")
        self.w = w
        self.ex = _min_exponent(self.X)
        self.ew = _min_exponent(w)
        self._om = [int(v) for v in _to_int(w, self.ew)]  # exact weights / 2^ew
        self._exact: dict[int, tuple[int, np.ndarray]] = {}
        self.C = np.zeros((self.k, self.d))
        self.Wf = np.zeros(self.k)
        self.rho = np.zeros(self.k)
        for j in range(self.k):
            self._float_stats(j)

    def _members(self, j: int) -> np.ndarray:
        return np.flatnonzero((self.labels == j) & (self.w > 0))

    # -- float view: centroids from correctly rounded sums, error radius -------
    def _float_sums(self, m: np.ndarray) -> tuple[float, np.ndarray, np.ndarray | None] | None:
        """Weight, centroid and (weighted) the bound ``A`` of the products'
        rounding of members ``m`` from correctly rounded sums, or None if a
        value is beyond the float range.  In blocks of columns (about 64Ki
        values at a time, not a copy of the members' rows)."""
        d = self.d
        S = np.empty(d)
        A = np.empty(d) if self.weighted else None
        step = max(1, 65536 // len(m))
        try:
            with np.errstate(over="ignore", invalid="ignore"):
                for q0 in range(0, d, step):
                    P = self.X[m, q0 : q0 + step]
                    if A is not None:
                        P = P * self.w[m, None]  # products rounded: error <= u sum |P|
                        A[q0 : q0 + step] = np.abs(P).sum(axis=0) * (1 + (len(m) + 2) * _U)
                    S[q0 : q0 + step] = [math.fsum(P[:, q]) for q in range(P.shape[1])]
                W = math.fsum(self.w[m]) if self.weighted else float(len(m))
                c = S / W
        except (OverflowError, ValueError):  # fsum: an intermediate overflow (or inf - inf)
            return None
        if not (np.isfinite(c).all() and (A is None or np.isfinite(A).all())):
            return None
        return W, c, A

    def _float_stats(self, j: int) -> None:
        d = self.d
        if j in self._exact:  # exact sums known: correctly rounded centroid
            Om, S = self._exact[j]
            if Om == 0:
                self.C[j], self.Wf[j], self.rho[j] = 0.0, 0.0, 0.0
                return
            # a mean of finite values is finite; the total weight can overflow
            self.C[j] = [_ratio_to_float(int(s), Om, self.ex) for s in S]
            try:
                self.Wf[j] = _ratio_to_float(Om, 1, self.ew)
            except OverflowError:
                self.Wf[j] = math.inf  # the filter decides nothing with it
            with np.errstate(over="ignore"):
                r = 1.01 * _U * float(np.sqrt((self.C[j] ** 2).sum()))
            self.rho[j] = (r + math.sqrt(d) * _TINY) * 1.01
            return
        m = self._members(j)
        if m.size == 0:
            self.C[j], self.Wf[j], self.rho[j] = 0.0, 0.0, 0.0
            return
        sums = self._float_sums(m)
        if sums is None:  # beyond the float range: the centroid from exact sums
            self.exact_stats(j)
            self._float_stats(j)
            return
        W, c, A = sums
        self.C[j] = c
        self.Wf[j] = W
        with np.errstate(over="ignore"):  # an infinite radius decides nothing
            cn = float(np.sqrt((c * c).sum())) * 1.01
            if self.weighted:
                assert A is not None
                r = 3.03 * _U * cn + 1.01 * _U * float(np.sqrt((A * A).sum())) * 1.01 / W
            else:
                r = 2.02 * _U * cn
        self.rho[j] = (r + 2 * math.sqrt(d) * _TINY) * 1.01

    # -- exact statistics (on demand) -----------------------------------------
    def exact_stats(self, j: int) -> tuple[int, np.ndarray]:
        st = self._exact.get(j)
        if st is None:
            m = self._members(j)
            if m.size == 0:
                st = (0, np.zeros(self.d, dtype=object))
            else:  # in blocks of rows: a block of Python ints at a time, the same sums
                om = [self._om[i] for i in m]
                unit = all(v == 1 for v in om) and self.ew == 0
                S = np.zeros(self.d, dtype=object)
                step = max(1, 4096 // max(1, self.d))
                for b in range(0, len(m), step):
                    Xq = _to_int(self.X[m[b : b + step]], self.ex)
                    if not unit:
                        Xq = Xq * np.array(om[b : b + step], dtype=object)[:, None]
                    S = S + Xq.sum(axis=0)
                st = (len(m) if unit else int(sum(om)), S)
            self._exact[j] = st
        return st

    def _sq(self, Xi: np.ndarray, j: int) -> int:
        Om, S = self.exact_stats(j)
        diff = Om * Xi - S
        return int((diff * diff).sum())

    def exact_best(self, i: int, cands: Any = None) -> int:
        """Target of the best strictly improving transfer of ``i`` (lowest
        index among equal exact costs; only ``cands`` if given), or ``-1``."""
        a = int(self.labels[i])
        om = self._om[i]
        Oa, _ = self.exact_stats(a)
        if om == 0 or Oa - om <= 0:
            return -1
        Xi = _to_int(self.X[i : i + 1], self.ex)[0]
        stay = Fraction(self._sq(Xi, a), Oa * (Oa - om))
        best, to = stay, -1
        for j in range(self.k) if cands is None else sorted(int(c) for c in cands):
            if j == a:
                continue
            Oj, _ = self.exact_stats(j)
            c = Fraction(0) if Oj == 0 else Fraction(self._sq(Xi, j), Oj * (Oj + om))
            if c < best:
                best, to = c, j
        return to

    def move(self, i: int, b: int) -> None:
        """Apply the transfer of ``i`` to ``b`` (exact statistics of both
        clusters, and their float view)."""
        a = int(self.labels[i])
        if a == b:
            return
        om = self._om[i]
        Oa, Sa = self.exact_stats(a)
        Ob, Sb = self.exact_stats(b)
        if om > 0:
            v = _to_int(self.X[i : i + 1], self.ex)[0] * om
            self._exact[a] = (Oa - om, Sa - v)
            self._exact[b] = (Ob + om, Sb + v)
        self.labels[i] = b
        self._float_stats(a)
        self._float_stats(b)

    # -- float filter ----------------------------------------------------------
    def _filter(
        self, idx: np.ndarray, chunk: int | None = None
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """Codes for samples ``idx`` (0: certainly no improving transfer, 1:
        certainly one, 2: undecided) and, per undecided sample, the candidate
        clusters the filter could not exclude.  In chunks of rows (default:
        up to 2048, about 512 KiB of rows; the codes do not depend on it)."""
        if chunk is None:
            chunk = max(1, min(2048, 65536 // max(1, self.d)))
        out = np.zeros(len(idx), dtype=np.uint8)
        open_c: list[np.ndarray] = []
        d, k = self.d, self.k
        gam = d * _U / (1 - d * _U)
        npos = np.bincount(self.labels[self.w > 0], minlength=k)  # exact member counts
        for b0 in range(0, len(idx), chunk):
            ii = idx[b0 : b0 + chunk]
            nb = len(ii)
            rows = np.arange(nb)
            Xi = self.X[ii]
            w = self.w[ii]
            lab = self.labels[ii]
            with np.errstate(over="ignore", invalid="ignore", under="ignore", divide="ignore"):
                Dh = np.empty((nb, k))
                for j in range(k):
                    t = Xi - self.C[j]
                    Dh[:, j] = np.einsum("ij,ij->i", t, t)
                # rigorous bound on |D - Dh| (exact D = ||x - c_exact||^2)
                T = (Dh + d * _TINY) / (1 - gam)  # >= ||t_hat||^2
                r = self.rho[None, :] + _U * np.sqrt(T)
                errD = gam * T + 2 * np.sqrt(T) * r + r * r + d * _TINY
                Wa = self.Wf[lab]
                remW = Wa - w  # relative error <= u + u W_a / (W_a - w)
                pinned = (w == 0) | (npos[lab] <= 1)
                unsure = ~pinned & ~(remW > 4 * _U * Wa)  # removal factor not bounded
                ok = ~(pinned | unsure)
                fa = w * (Wa / np.where(ok, remW, 1.0))
                unsure |= ok & ~(fa >= _NORMAL)  # subnormal or zero: no relative bound
                rfa = 8 * _U + 4 * _U * Wa / np.where(ok, remW, 1.0)
                Wb = self.Wf[None, :]
                rb = Wb / (Wb + w[:, None])
                fb = w[:, None] * rb
                cost = fb * Dh
                ecost = 2.0 * (fb * (errD + 8 * _U * Dh)) + 2.0 * _TINY
                # a subnormal or zero ratio or factor: no relative bound, undecided
                ecost[~((rb >= _NORMAL) & (fb >= _NORMAL))] = np.inf
                da = Dh[rows, lab]
                ea = errD[rows, lab]
                stay = fa * da
                estay = 2.0 * (fa * (ea + rfa * da)) + 2.0 * _TINY
                empty = self.Wf == 0
                cost[:, empty] = 0.0
                ecost[:, empty] = 0.0
                cost[rows, lab] = np.inf
                ecost[rows, lab] = 0.0
                # a bound that overflowed (inf) decides nothing: an infinite
                # lower bound on the stay or the cost is not a bound
                lo_stay = (stay - estay)[:, None]
                lo_cost = cost - ecost
                imp = (cost + ecost < lo_stay) & (lo_stay < np.inf)
                maybe = ~((lo_cost >= (stay + estay)[:, None]) & (lo_cost < np.inf))  # NaN -> maybe
                maybe[rows, lab] = False
            sure_imp = imp.any(axis=1)
            code = np.where(sure_imp, 1, np.where(maybe.any(axis=1), 2, 0)).astype(np.uint8)
            code[unsure] = 2
            maybe[unsure] = True
            maybe[rows, lab] = False
            code[pinned] = 0
            out[b0 : b0 + nb] = code
            for p in np.flatnonzero(code == 2):
                open_c.append(np.flatnonzero(maybe[p]))
        return out, open_c

    def classify(self, idx: np.ndarray | None = None) -> np.ndarray:
        """Float-filter codes for samples ``idx`` (see :meth:`_filter`)."""
        idx = np.arange(self.n) if idx is None else np.asarray(idx, dtype=np.int64)
        return self._filter(idx)[0]

    def violations(self, idx: np.ndarray | None = None) -> np.ndarray:
        """Exact mask: does sample ``i`` have a strictly improving transfer?"""
        idx = np.arange(self.n) if idx is None else np.asarray(idx, dtype=np.int64)
        code, open_c = self._filter(idx)
        out = code == 1
        cache: dict[tuple[bytes, int, float], bool] = {}
        for p, cands in zip(np.flatnonzero(code == 2), open_c, strict=True):
            i = int(idx[p])
            key = (self.X[i].tobytes(), int(self.labels[i]), float(self.w[i]))
            v = cache.get(key)
            if v is None:
                v = self.exact_best(i, cands) >= 0
                cache[key] = v
            out[p] = v
        return out


def exact_moments(X: Any, sample_weight: Any = None) -> tuple[np.ndarray, float]:
    """Mean and SSE of the rows ``X`` (finite; optional non-negative weights
    with a positive total) in exact rational arithmetic: the correctly
    rounded mean ``c`` and the correctly rounded ``sum w ||x - c||^2`` about
    it (``inf`` beyond the float range)."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] == 0 or not np.all(np.isfinite(X)):
        raise ValueError("X must be a non-empty finite 2-d array")
    if sample_weight is None:
        ew, om = 0, np.ones(X.shape[0], dtype=object)
    else:
        w = np.asarray(sample_weight, dtype=np.float64)
        if w.shape != (X.shape[0],) or not np.all(np.isfinite(w)) or np.any(w < 0):
            raise ValueError("sample_weight must be finite, non-negative, one per row of X")
        ew = _min_exponent(w)
        om = _to_int(w, ew)
    total = int(om.sum())
    if total <= 0:
        raise ValueError("the total weight must be positive")
    ex = _min_exponent(X)
    S = (_to_int(X, ex) * om[:, None]).sum(axis=0)  # sum w x = S 2^(ex + ew)
    c = np.array([_ratio_to_float(int(v), total, ex) for v in S])  # a mean of finite values
    e = min(ex, _min_exponent(c))
    D = _to_int(X, e) - _to_int(c[None, :], e)  # x - c = D 2^e, exactly
    sq = int(((D * D).sum(axis=1) * om).sum())  # sum w ||x - c||^2 = sq 2^(2e + ew)
    try:
        sse = _ratio_to_float(sq, 1, 2 * e + ew)
    except OverflowError:
        sse = math.inf
    return c, sse


def exact_violations(
    X: Any, labels: Any, k: int | None = None, sample_weight: Any = None
) -> np.ndarray:
    """Boolean mask of samples with a strictly SSE-improving single transfer,
    decided exactly (see the module docstring)."""
    lab = check_labels(labels, len(X))
    if k is None:
        k = int(lab.max()) + 1 if lab.size else 0
    return ExactPartition(X, lab, k, sample_weight).violations()
