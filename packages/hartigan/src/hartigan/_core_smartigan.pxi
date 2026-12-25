# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
# _core.pyx part: Smartigan / Smartigan* (Clement & Steinerberger).

cdef void smartigan(St* s, Eng* E, const floating* X, const Prm* prm, _Run R,
                    bint star) except *:
    """Smartigan (Clement & Steinerberger): transfer to the best other
    cluster iff cost <= f(t) stay, f(t) = 3/2 - t / (2 N); optional exact
    polish (Smartigan*)."""
    cdef Py_ssize_t n = s.n
    cdef Py_ssize_t d = s.d
    cdef Py_ssize_t k = s.k
    cdef int N = prm.smartigan_sweeps if prm.smartigan_sweeps > 1 else 1
    cdef int sweeps = N if N < prm.max_iter else prm.max_iter
    cdef int t
    cdef Py_ssize_t p, i, a, j, to
    cdef double f, w, fa, stay, best, fac, bound, cost, sse
    cdef long long moves = 1, done = 0, eps = 0
    cdef OrderGen og
    cdef const int64_t* ordp
    cdef const floating* xi
    with nogil:
        st_recompute(s, X)
        sse = compute_sse(s, X)
    if og_init(&og, prm.order, prm.smartigan_key, n) != 0:
        raise MemoryError()
    try:
        for t in range(sweeps):
            with nogil:
                f = 1.5 - <double>t / (2.0 * <double>N)
                ordp = og_next(&og)
                moves = 0
                for p in range(n):
                    i = ordp[p]
                    a = s.labels[i]
                    w = _wt(s, i)
                    fa = removal_factor(s, a, w)
                    if fa == 0.0 or not (s.W[a] - w > 0.0):
                        continue    # pinned, or the removal cancels (fa INF)
                    xi = X + i * d
                    stay = fa * _dist(xi, s.mu, s.C + a * d, d, INF)
                    best = INF
                    to = -1
                    for j in range(k):
                        if j == a:
                            continue
                        fac = insertion_factor(s, j, w)
                        bound = (best / fac) * (1.0 + 1e-12)
                        cost = fac * _dist(xi, s.mu, s.C + j * d, d, bound)
                        if cost < best:
                            best = cost
                            to = j
                    if to >= 0 and best <= f * stay:
                        st_move(s, X, i, a, to)
                        sse = sse + (best - stay)
                        moves += 1
            R.n_iter += 1
            done += 1
            R.n_moves += moves
            with nogil:
                st_recompute(s, X)
            if not R.epoch("smartigan", t + 1, moves, sse):
                return
            if moves == 0:
                break
    finally:
        free(og.ord)
    if star:
        exact_epochs(s, E, X, prm, prm.order_key, prm.max_iter - done, R, "polish",
                     prm.batched, &eps, False)
        R.n_polish = eps
    else:
        R.stop_reason = "no_transfers" if moves == 0 else "schedule_complete"
