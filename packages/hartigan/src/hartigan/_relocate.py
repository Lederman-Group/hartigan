# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Split/merge relocation (``relocate=True``).

Single-point transfers cannot repair a *seeding error*: two centres in one
true cluster and one centre covering two clusters is often a Hartigan fixed
point.  A relocation round looks for pairs (remove cluster ``a``, split
cluster ``c`` into two) that lower the SSE, applies them only if the exactly
recomputed SSE of the touched clusters decreases, and hands the new
partition back to the local search, which ends at a certified Hartigan fixed
point again.  Rounds repeat until no pair improves the SSE.

One round (all arithmetic float64; ``w`` = sample weights):

* cluster statistics: weight ``W_c``, mean ``m_c``, ``SSE_c`` (two-pass);
* split candidates: the ``n_split = min(k, max(8, ceil(k/8)))`` clusters with
  the largest ``SSE_c`` (and >= 2 points).  2-means of each: top principal
  direction by power iteration (8 steps, started from the member farthest
  from the mean; on at most 65536 members sampled from the ``relocate``
  stream when the cluster is larger), split by sign, <= 10 weighted
  Lloyd steps; all members are then assigned to the nearer child centre and
  the gain ``G_c = SSE_c - SSE(child 1) - SSE(child 2)`` is computed exactly;
* removal candidates: the ``2 n_split`` clusters with the smallest merge
  cost ``W_a W_b / (W_a + W_b) ||m_a - m_b||^2`` (``b`` = nearest other
  centre); for each, the exact cost ``R_a`` of sending every member to its
  nearest other centre with the receivers' means updated
  (``sum_g [sum_i w_i ||x_i - m_g||^2 - ||u_g||^2 / (W_g + w(A_g))] - SSE_a``,
  ``u_g = sum_{i in A_g} w_i (x_i - m_g)``);
* pairing: splits by decreasing gain against removals by increasing cost,
  each cluster (and every receiver) used at most once per round, only if
  ``G_c - R_a > 0`` (at most 3 removals tried per split);
* apply each pair: members of ``a`` go to their receivers, ``c`` (plus what
  it received) is divided between ``c`` and ``a`` by the nearer child
  centre; the pair is kept only if the exact SSE of all touched clusters
  drops by more than ``1e-9`` times the total SSE (rounding-level gains are
  never accepted).

Memory: rows are converted to float64 per cluster (in chunks of 65536 rows),
never the whole data set.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import _dispatch

__all__ = ["relocation_round"]

_CHUNK = 1 << 16
_SAMPLE = 1 << 16
REL_MARGIN = 1e-9


class _Data:
    def __init__(self, X: np.ndarray, w: np.ndarray | None, mu: np.ndarray | None, threads: int):
        self.X, self.w, self.mu, self.threads = X, w, mu, threads
        self.d = X.shape[1]

    def rows(self, idx: np.ndarray) -> np.ndarray:
        R = self.X[idx].astype(np.float64)
        if self.mu is not None:
            R -= self.mu
        return R

    def wts(self, idx: np.ndarray) -> np.ndarray:
        return np.ones(len(idx)) if self.w is None else self.w[idx]

    def mean_sse(self, idx: np.ndarray) -> tuple[np.ndarray, float, float]:
        """(mean, total weight, SSE) of a set of rows (two-pass, chunked)."""
        d = self.d
        s = np.zeros(d)
        W = 0.0
        for b in range(0, len(idx), _CHUNK):
            sub = idx[b : b + _CHUNK]
            ww = self.wts(sub)
            s += ww @ self.rows(sub)
            W += float(ww.sum())
        m = s / W
        sse = 0.0
        for b in range(0, len(idx), _CHUNK):
            sub = idx[b : b + _CHUNK]
            D = self.rows(sub) - m
            sse += float(self.wts(sub) @ np.einsum("ij,ij->i", D, D))
        return m, W, sse

    def nearest(self, idx: np.ndarray, C: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Nearest of the rows ``C`` (lowest index on ties) and the distance."""
        Xs = np.ascontiguousarray(self.X[idx])
        lab, md, _ = _dispatch.core.assign_nearest(
            Xs, np.ascontiguousarray(C, dtype=np.float64), self.threads, False, self.mu
        )
        return np.asarray(lab), np.asarray(md)


def _sort_with_ties(items: list, key_index: int, scale: float, descending: bool) -> list:
    """Sort by ``item[0]``; values within ``1e-12 * scale`` of the first of a
    run count as ties, broken by the cluster index ``item[key_index]`` (so the
    order does not depend on rounding, e.g. of zero-padded feature sums)."""
    items = sorted(items, key=lambda t: -t[0] if descending else t[0])
    out: list = []
    i = 0
    while i < len(items):
        j = i + 1
        while j < len(items) and abs(items[j][0] - items[i][0]) <= 1e-12 * scale:
            j += 1
        out.extend(sorted(items[i:j], key=lambda t: t[key_index]))
        i = j
    return out


def _members(labels: np.ndarray, k: int) -> list[np.ndarray]:
    order = np.argsort(labels, kind="stable")
    bounds = np.searchsorted(labels[order], np.arange(k + 1))
    return [order[bounds[c] : bounds[c + 1]] for c in range(k)]


def _two_means(
    D: _Data, idx: np.ndarray, m: np.ndarray, rng: np.random.Generator
) -> np.ndarray | None:
    """Two child centres of the rows ``idx`` (mean ``m``) or None."""
    sample = idx if len(idx) <= _SAMPLE else np.sort(rng.choice(idx, _SAMPLE, replace=False))
    R = D.rows(sample) - m
    ws = D.wts(sample)
    # start: the sampled member farthest from the mean (deterministic and
    # invariant to permuting / appending constant features)
    v = R[int(np.argmax(np.einsum("ij,ij->i", R, R)))].copy()
    for _ in range(8):
        v = R.T @ (ws * (R @ v))
        nv = float(np.linalg.norm(v))
        if not nv > 0.0 or not math.isfinite(nv):
            return None
        v /= nv
    side = (R @ v) > 0.0
    if side.all() or not side.any():
        return None
    cent = None
    for _ in range(10):
        if side.all() or not side.any():
            break
        c0 = np.average(R[~side], axis=0, weights=ws[~side])
        c1 = np.average(R[side], axis=0, weights=ws[side])
        cent = np.vstack([c0, c1])
        d0 = np.einsum("ij,ij->i", R - c0, R - c0)
        d1 = np.einsum("ij,ij->i", R - c1, R - c1)
        new = d1 < d0
        if np.array_equal(new, side):
            break
        side = new
    return None if cent is None else cent + m


def relocation_round(
    X: np.ndarray,
    w: np.ndarray | None,
    labels: np.ndarray,
    k: int,
    *,
    mu: np.ndarray | None,
    rng: np.random.Generator,
    n_threads: int,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """One relocation round.  Returns (new labels or None, round info)."""
    info: dict[str, Any] = {"pairs": [], "n_candidates": 0}
    n = X.shape[0]
    if k < 2 or n <= k:
        return None, info
    D = _Data(X, w, mu, n_threads)
    mem = _members(labels, k)
    M = np.zeros((k, D.d))
    W = np.zeros(k)
    sse = np.zeros(k)
    for c in range(k):
        M[c], W[c], sse[c] = D.mean_sse(mem[c])
    total = float(sse.sum())
    info["sse_before"] = total
    if not total > 0.0:
        return None, info
    sizes = np.array([len(m) for m in mem])
    n_split = min(k, max(8, math.ceil(k / 8)))

    # ---- split candidates --------------------------------------------------
    splits = []
    for c in np.argsort(-sse, kind="stable")[:n_split]:
        c = int(c)
        if sizes[c] < 2 or not sse[c] > 0.0:
            continue
        cent = _two_means(D, mem[c], M[c], rng)
        if cent is None:
            continue
        side, _ = D.nearest(mem[c], cent)
        i0, i1 = mem[c][side == 0], mem[c][side == 1]
        if len(i0) == 0 or len(i1) == 0:
            continue
        g = sse[c] - D.mean_sse(i0)[2] - D.mean_sse(i1)[2]
        if g > 0.0:
            splits.append((g, c, cent))
    splits = _sort_with_ties(splits, 1, total, descending=True)

    # ---- removal candidates (merge-cost screen, then exact cost) ----------
    lab_cc, _, sec = _dispatch.core.assign_nearest(
        np.ascontiguousarray(M), np.ascontiguousarray(M), n_threads, True, None
    )
    lab_cc, sec = np.asarray(lab_cc), np.asarray(sec)
    other = np.where(lab_cc != np.arange(k), lab_cc, sec)
    dm = np.einsum("ij,ij->i", M - M[other], M - M[other])
    merge = W * W[other] / (W + W[other]) * dm
    removals = []
    for a in np.argsort(merge, kind="stable")[: 2 * n_split]:
        a = int(a)
        rest = np.array([j for j in range(k) if j != a])
        near, mind = D.nearest(mem[a], M[rest])
        recv = rest[near]
        wa = D.wts(mem[a])
        cost = -sse[a]
        for g in np.unique(recv):
            sel = recv == g
            ia = mem[a][sel]
            u = wa[sel] @ (D.rows(ia) - M[g])
            cost += float(wa[sel] @ mind[sel]) - float(u @ u) / (W[g] + float(wa[sel].sum()))
        removals.append((cost, a, recv))
    removals = _sort_with_ties(removals, 1, total, descending=False)
    info["n_candidates"] = len(splits) * len(removals)

    # ---- pairing and verified application ---------------------------------
    new = labels.copy()
    used: set[int] = set()
    accepted = 0
    for g, c, cent in splits:
        if c in used:
            continue
        attempts = 0
        for cost, a, recv in removals:
            if attempts >= 3:
                break
            if a == c or a in used or not g - cost > 0.0:
                continue
            receivers = {int(r) for r in np.unique(recv)}
            touched = {a, c} | receivers
            if touched & used:
                continue
            old = float(sum(sse[t] for t in touched))
            # Members of the touched clusters after the pair, from the member
            # lists (O(their size), not O(n) per cluster): earlier accepted
            # pairs only changed clusters in `used`, disjoint from `touched`,
            # so `new` still has the original members there.  Sorted index
            # arrays, as np.flatnonzero would give (same summation order).
            moved_to = {g: mem[a][recv == g] for g in receivers}
            pool = np.sort(np.concatenate([mem[c], moved_to.get(c, mem[c][:0])]))
            side, _ = D.nearest(pool, cent)
            after = {g: np.sort(np.concatenate([mem[g], moved_to[g]])) for g in receivers}
            after[c] = pool[side == 0]
            after[a] = pool[side == 1]
            ok = all(len(after[t]) > 0 for t in touched)
            new_sse = sum(D.mean_sse(after[t])[2] for t in touched) if ok else math.inf
            rec = {
                "split": c,
                "remove": a,
                "gain": float(g),
                "cost": float(cost),
                "dsse": float(new_sse - old),
                "accepted": bool(new_sse < old - REL_MARGIN * total),
            }
            info["pairs"].append(rec)
            attempts += 1
            if rec["accepted"]:
                new[mem[a]] = recv
                new[pool[side == 1]] = a
                used |= touched
                accepted += 1
                break
    info["n_accepted"] = accepted
    return (new if accepted else None), info
