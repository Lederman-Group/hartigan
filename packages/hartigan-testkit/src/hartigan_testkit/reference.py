# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Slow, transparent pure-NumPy reference implementation of exact sequential
Hartigan k-means (single-point transfers, one sample at a time; called
"online" in parts of the literature).  It defines the ``"sequential"`` class
used by the cross-implementation agreement tests:

* A *sweep* visits the samples in the chosen order (``index``: 0..n-1;
  ``permutation``: one permutation drawn from ``numpy.random.default_rng(
  random_state)`` and reused; ``reshuffle``: a fresh permutation of the
  current order before every sweep).
* Sample ``i`` in cluster ``a`` is skipped if ``n_a == 1``.  Otherwise
  ``j*`` = lowest-index argmin over ``j != a`` of the insertion cost
  ``w W_j/(W_j+w) ||x_i - c_j||^2`` and ``i`` moves to ``j*`` iff
  ``insertion(j*) < (1 - tau) removal_i`` with
  ``removal_i = w W_a/(W_a-w) ||x_i - c_a||^2`` (``tau = tie_tol``,
  default ``0``: the textbook strict test).
* Every comparison is decided **exactly**: cluster sums and weights are kept
  as :class:`fractions.Fraction`; costs are computed in float64 from the
  correctly rounded means together with a rigorous error bound
  (:func:`hartigan_testkit.checks._filter`), and only comparisons the bound
  cannot decide are evaluated in rational arithmetic.  The result therefore
  does not depend on summation orders or coordinates (no centring needed),
  and the run cannot cycle.
* The run stops after a sweep without moves (``converged``) or after
  ``max_iter`` sweeps; ``n_iter`` counts sweeps *including* the final quiet one.

Implementations that decide with floating-point arithmetic agree with this
reference on generic data (their decisions can differ only for transfers
whose gain is within their rounding error of zero).  Permutation streams are
NumPy's and therefore differ from other implementations' RNGs: only
``order="index"`` is comparable across implementations.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np

from .checks import _filter, centroids, sq_distances

__all__ = ["lloyd", "sequential_hartigan"]


def sequential_hartigan(
    X: Any,
    labels: Any,
    k: int,
    *,
    sample_weight: Any = None,
    order: str = "index",
    max_iter: int = 300,
    random_state: int | None = None,
    tie_tol: float | None = None,
) -> dict[str, Any]:
    X = np.ascontiguousarray(X, dtype=np.float64)
    n, d = X.shape
    w = np.ones(n) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    tau = 0.0 if tie_tol is None else float(tie_tol)
    fac = Fraction(1.0 - tau)
    lab = np.array(labels, dtype=np.int64)
    if lab.shape != (n,) or lab.min() < 0 or lab.max() >= k:
        raise ValueError("invalid initial labels")
    cnt = np.bincount(lab, minlength=k)
    if np.any(cnt == 0):
        raise ValueError("initial partition has an empty cluster")
    Xf = [[Fraction(float(v)) for v in row] for row in X]
    wf = [Fraction(float(v)) for v in w]
    Wf = [Fraction(0)] * k
    Sf = [[Fraction(0)] * d for _ in range(k)]
    for i in range(n):
        a = int(lab[i])
        Wf[a] += wf[i]
        for q in range(d):
            Sf[a][q] += wf[i] * Xf[i][q]
    C = np.zeros((k, d))
    Wfl = np.zeros(k)

    def refresh(j: int) -> None:  # correctly rounded mean and weight
        C[j] = [float(Sf[j][q] / Wf[j]) for q in range(d)]
        Wfl[j] = float(Wf[j])

    for j in range(k):
        refresh(j)

    def exact_cost(i: int, j: int, removal: bool) -> Fraction:
        dist = sum(((Xf[i][q] - Sf[j][q] / Wf[j]) ** 2 for q in range(d)), Fraction(0))
        den = Wf[j] - wf[i] if removal else Wf[j] + wf[i]
        return wf[i] * Wf[j] / den * dist

    rng = np.random.default_rng(random_state)
    perm = np.arange(n)
    if order in ("permutation", "reshuffle"):
        perm = rng.permutation(n)
    elif order != "index":
        raise ValueError(f"unknown order {order!r}")
    n_iter, converged, moves_hist, n_exact = 0, False, [], 0
    for sweep in range(max_iter):
        if order == "reshuffle" and sweep > 0:
            rng.shuffle(perm)
        moves = 0
        for i in perm:
            i = int(i)
            a = int(lab[i])
            if cnt[a] <= 1:
                continue
            ins, eins, rem, erem = _filter(
                X[i : i + 1], lab[i : i + 1], w[i : i + 1], C, Wfl, np.zeros(1, dtype=bool)
            )
            ins, eins, rem, erem = ins[0], eins[0], float(rem[0]), float(erem[0])
            lo, hi = ins - eins, ins + eins
            lo[a] = hi[a] = np.inf
            ffac = float(fac)
            with np.errstate(invalid="ignore"):
                if bool(np.all(lo >= (rem + erem) * ffac)):
                    continue  # certainly no improving transfer
            # exact lowest-index argmin among the candidates that can be minimal
            cand = np.flatnonzero(~(lo > np.min(hi)))
            if len(cand) == 1 and np.isfinite(hi[cand[0]]):
                j = int(cand[0])
            else:
                n_exact += 1
                costs = {int(c): exact_cost(i, int(c), False) for c in cand}
                j = min(costs, key=lambda c: (costs[c], c))
            if hi[j] < (rem - erem) * ffac:
                move = True
            elif lo[j] >= (rem + erem) * ffac:
                move = False
            else:
                n_exact += 1
                move = exact_cost(i, j, False) < exact_cost(i, a, True) * fac
            if move:
                for q in range(d):
                    v = wf[i] * Xf[i][q]
                    Sf[a][q] -= v
                    Sf[j][q] += v
                Wf[a] -= wf[i]
                Wf[j] += wf[i]
                cnt[a] -= 1
                cnt[j] += 1
                refresh(a)
                refresh(j)
                lab[i] = j
                moves += 1
        n_iter += 1
        moves_hist.append(moves)
        if moves == 0:
            converged = True
            break
    diff = X - C[lab]
    inertia = float(np.dot(w, np.einsum("ij,ij->i", diff, diff)))
    return {
        "labels": lab,
        "centers": C.copy(),
        "n_iter": n_iter,
        "converged": converged,
        "inertia": inertia,
        "stop_reason": "converged" if converged else "max_iter",
        "info": {"moves": moves_hist, "tie_tol": tau, "n_exact": n_exact},
    }


def lloyd(
    X: Any, centers: Any, *, max_iter: int = 300, sample_weight: Any = None
) -> dict[str, Any]:
    """Plain Lloyd iterations from given centres (empty clusters keep their
    centre); stops when the assignment no longer changes."""
    X = np.asarray(X, dtype=np.float64)
    C = np.array(centers, dtype=np.float64)
    k = C.shape[0]
    w = np.ones(len(X)) if sample_weight is None else np.asarray(sample_weight, float)
    lab = np.argmin(sq_distances(X, C), axis=1)
    converged = False
    it = 0
    for it in range(1, max_iter + 1):  # noqa: B007
        newC = centroids(X, lab, k, w)
        C = np.where(np.isnan(newC), C, newC)
        new = np.argmin(sq_distances(X, C), axis=1)
        if np.array_equal(new, lab):
            converged = True
            break
        lab = new
    diff = X - C[lab]
    return {
        "labels": lab,
        "centers": C,
        "n_iter": it,
        "converged": converged,
        "inertia": float(np.dot(w, np.einsum("ij,ij->i", diff, diff))),
    }
