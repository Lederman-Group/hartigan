# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""A slow, literal model of ``specs/HARTIGAN_WONG_SPEC.md`` (test helper;
[HW-17]: cap and safety limit both checked before every quick visit, the cap
first).

Written for the tests only, as directly as possible from the requirement
text, with a bookkeeping encoding different from the compiled engine's:

* every change is logged as ``(clock, cluster)`` events and the predicates
  *live* ([HW-7]), *recent* ([HW-13]), *converged* ([HW-11]) and *end of
  stage* ([HW-14] 4) are evaluated from the definitions by searching the logs;
* removal costs are recomputed at every use ([HW-2]);
* candidates are scanned one by one, distances are never abandoned.

Arithmetic uses NumPy scalars of the working dtype (``np.float64`` or
``np.float32``), so every operation is rounded as in the spec.  O(visits x
log) -- only for small problems.
"""

from __future__ import annotations

import numpy as np


def _delta(x, c, F):
    s = F(0)
    for xj, cj in zip(x, c, strict=True):
        t = F(xj - cj)
        s = F(s + F(t * t))
    return s


def run_model(X, Z, iter_max, *, quick=True, live="exact", cap=0, safety=0, dtype=np.float64):
    """Returns dict(fault, iter, labels, centers, withinss) like the engine
    (``labels`` 0-based; ``None`` entries for faults 1/3)."""
    F = np.dtype(dtype).type
    X = np.asarray(X, dtype=dtype)
    Z = np.asarray(Z, dtype=dtype)
    m, d = X.shape
    k = Z.shape[0]
    out = {"fault": None, "iter": 0, "labels": None, "centers": None, "withinss": None}
    if not 1 < k < m:
        out["fault"] = 3
        return out
    # [HW-4]
    p = np.zeros(m, dtype=np.int64)
    q = np.zeros(m, dtype=np.int64)
    for i in range(m):
        dist = [_delta(X[i], Z[l], F) for l in range(k)]
        pi = min(range(k), key=lambda l: (dist[l], l))
        qi = min((l for l in range(k) if l != pi), key=lambda l: (dist[l], l))
        p[i], q[i] = pi, qi
    # [HW-5]
    n = np.bincount(p, minlength=k).astype(np.int64)
    if (n == 0).any():
        out["fault"] = 1
        out["labels"] = p
        return out

    def means(lab):
        C = np.zeros((k, d), dtype=dtype)
        for i in range(m):
            for j in range(d):
                C[lab[i], j] = F(C[lab[i], j] + X[i, j])
        for l in range(k):
            for j in range(d):
                C[l, j] = F(C[l, j] / F(n[l]))
        return C

    C = means(p)

    def grow(l):
        return F(F(n[l]) / F(n[l] + 1))

    def shrink(l):
        return F(F(n[l]) / F(n[l] - 1))

    def removal(i):
        a = p[i]
        return F(_delta(X[i], C[a], F) * shrink(a))

    def transfer(i, a, b):
        x = X[i]
        na, nb = n[a], n[b]
        for j in range(d):
            C[a, j] = F(F(F(C[a, j] * F(na)) - x[j]) / F(na - 1))
            C[b, j] = F(F(F(C[b, j] * F(nb)) + x[j]) / F(nb + 1))
        n[a] -= 1
        n[b] += 1
        p[i], q[i] = b, a

    opt_changes = []  # (global optimal visit v, cluster)
    opt_moves = []  # global optimal visits with a transfer
    quick_log = []  # per stage: list of (t, cluster) changes
    quick_moves_between = []  # (after optimal visit v) quick transfers happened
    v = 0
    fault = 2
    it_exit = iter_max
    for it in range(1, iter_max + 1):
        pass_start = v
        prev_stage = quick_log[-1] if (quick and it > 1) else []
        converged = False
        for i in range(m):
            v += 1

            def is_live(l, v=v, it=it, prev_stage=prev_stage):
                if it == 1:
                    return True
                if any(c == l for _, c in prev_stage):
                    return True
                return any(c == l and v - m < u < v for u, c in opt_changes)

            a = p[i]
            if n[a] > 1:
                b = q[i]
                b0 = b
                R = F(_delta(X[i], C[b], F) * grow(b))
                a_live = is_live(a)
                for l in range(k):
                    if l in (a, b0):
                        continue
                    if live == "exact":
                        if not (a_live or is_live(l)):
                            continue
                    elif live == "burkardt" and not (a_live or is_live(b)):
                        continue
                    T = F(R / grow(l))
                    dl = _delta(X[i], C[l], F)
                    if dl < T:
                        R = F(dl * grow(l))
                        b = l
                if removal(i) <= R:
                    q[i] = b
                else:
                    transfer(i, a, b)
                    opt_changes.extend([(v, a), (v, b)])
                    opt_moves.append(v)
            # [HW-11]: last m optimal visits and the quick visits in between
            if v >= m:
                window = range(v - m + 1, v + 1)
                if not any(u in window for u in opt_moves) and not any(
                    after >= v - m + 1 and after < v for after in quick_moves_between
                ):
                    converged = True
            if converged:
                fault, it_exit = 0, it
                break
        if converged:
            break
        if not quick:
            continue
        # quick-transfer stage; w-clock: optimal visit of point i' -> i' (1-based)
        stage = []
        last_pass = [(u - pass_start, c) for u, c in opt_changes if u > pass_start]
        moves_t = []
        t = 0
        stopped = None
        while True:
            t += 1
            if cap and t >= cap:
                stopped = 4
                break
            if safety and t >= safety:
                stopped = 5
                break
            i = (t - 1) % m

            def recent(l, t=t, stage=stage, last_pass=last_pass):
                if any(c == l and t - tt < m for tt, c in stage):
                    return True
                return any(c == l and t < ip for ip, c in last_pass)

            a, b = p[i], q[i]
            if n[a] > 1 and (recent(a) or recent(b)):
                T = F(removal(i) / grow(b))
                if _delta(X[i], C[b], F) < T:
                    transfer(i, a, b)
                    stage.extend([(t, a), (t, b)])
                    moves_t.append(t)
                    quick_moves_between.append(v)
            if t >= m and not any(t - m + 1 <= u <= t for u in moves_t):
                break
        quick_log.append(stage)
        if stopped is not None:
            fault, it_exit = stopped, it
            break
        if k == 2:
            fault, it_exit = 0, it
            break
    n = np.bincount(p, minlength=k).astype(np.int64)
    C = means(p)
    W = np.zeros(k, dtype=dtype)
    for j in range(d):
        for i in range(m):
            t = F(X[i, j] - C[p[i], j])
            W[p[i]] = F(W[p[i]] + F(t * t))
    out.update(fault=fault, iter=it_exit, labels=p, centers=C, withinss=W)
    return out
