# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
# _core.pyx part: The batched engine of sequential epochs (several threads).
# Blocks of points are evaluated speculatively in parallel against the
# block-start state, then scanned sequentially; the drift certificate decides
# points after a transfer from the block-start distances when it can.

# the block scan's drift certificate is tried from this dimension on: below
# it the certificate's square roots and per-cluster bounds cost more than
# the exact re-evaluation of the distances it saves (DESIGN.md §2.3; speed
# only, every decision is the exact one).
cdef Py_ssize_t CERT_MIN_D = 4096


cdef inline double _cur_lo(const Eng* E, const St* s, double D, double dr) noexcept nogil:
    """A lower bound of the current computed squared distance to a centroid
    whose computed squared distance was D at the block start and which has
    moved by at most dr (exact norm) since: triangle inequality on exact
    norms, the rounding of both computed sums covered by E.bslack (>> the
    sums' relative error) and s.tiny (underflow)."""
    cdef double cs = E.bslack
    cdef double t
    if not (D < INF):
        return 0.0       # an overflowed distance bounds nothing (DESIGN.md 3.2)
    t = sqrt(_dmax(D - s.tiny, 0.0)) * (1.0 - cs) - dr * (1.0 + cs)
    if not (t > 0.0):
        return 0.0
    t = t * t * (1.0 - cs) * (1.0 - cs) - s.tiny
    return t if t > 0.0 else 0.0


cdef inline double _cur_hi(const Eng* E, const St* s, double D, double dr) noexcept nogil:
    """An upper bound of the current computed squared distance (see _cur_lo)."""
    cdef double cs = E.bslack
    cdef double t = sqrt(D + s.tiny) * (1.0 + cs) + dr * (1.0 + cs)
    return t * t * (1.0 + cs) * (1.0 + cs) + s.tiny


cdef int _block_certify(Eng* E, St* s, const floating* X, Py_ssize_t i, Py_ssize_t a,
                        double w, double fa, double rfac, const double* Db,
                        double* delta) noexcept nogil:
    """Drift certificate of the block scan (after a transfer in the block):
    bounds on the current computed distances from the block-start row Db and
    the drift of the touched clusters decide the rigorous transfer test when
    they determine its outcome -- the test is monotone in every computed
    distance (cost_lo / cost_hi / abandon_bound are non-decreasing).  Returns
    the decision (the outcome of transfer_test on the current distances,
    never undecided) with its bookkeeping applied, or -1 if the bounds do not
    decide (the caller evaluates exactly)."""
    cdef Py_ssize_t k = s.k
    cdef Py_ssize_t d = s.d
    cdef Py_ssize_t j
    cdef Py_ssize_t jstar = -1
    cdef const uint8_t* tc = E.touched
    cdef double rfa = rf_removal(s, a, w)
    cdef double af = fac_abs(s, w)
    cdef double ra = s.rho[a]
    cdef double SHh, fac, lj, cl, min_lo, ch, thr, da, dto, bound
    cdef double l1 = INF
    cdef double l2 = INF
    cdef Py_ssize_t jl1 = -1
    cdef bint stays = True
    cdef bint ok
    cdef const floating* xi
    SHh = cost_hi(s, fa, rfa, af, _cur_hi(E, s, Db[a], E.bdrift[a]) if tc[a] else Db[a], ra)
    min_lo = INF
    for j in range(k):
        if j == a:
            continue
        fac = insertion_factor(s, j, w)
        if tc[j]:
            lj = _cur_lo(E, s, Db[j], E.bdrift[j])
            E.costhi[j] = fac * _cur_hi(E, s, Db[j], E.bdrift[j])
        else:
            lj = Db[j]
            E.costhi[j] = fac * lj
        if lj < l1:
            l2 = l1
            l1 = lj
            jl1 = j
        elif lj < l2:
            l2 = lj
        cl = fac * lj
        E.costlo[j] = cl
        if stays:
            # excluded only by a finite bound (transfer_test)
            bound = abandon_bound(s, j, fac, af, SHh)
            if not (lj >= bound and bound < INF):
                stays = False
        if cl < min_lo:
            min_lo = cl
            jstar = j
    xi = X + i * d
    if stays:
        # every candidate is excluded: the point stays, not undecided
        da = _dist(xi, s.mu, s.C + a * d, d, INF) if tc[a] else Db[a]
        E.ps[i].ev = E.clock
        E.ps[i].und = 0
        E.ps[i].da = da
        # fresh bounds as after a full evaluation (l1: a lower bound of the
        # smallest computed distance to another cluster)
        eng_set_bounds(E, i, a, da, l1)
        delta[0] = 0.0
        E.n_cert += 1
        return <int>a
    if jstar < 0:
        return -1
    thr = cost_lo(s, fa, rfa, af, _cur_lo(E, s, Db[a], E.bdrift[a]) if tc[a] else Db[a],
                  ra) * rfac
    if not (thr < INF):
        return -1        # transfer_test allows no transfer
    fac = insertion_factor(s, jstar, w)
    ok = cost_hi(s, fac, s.rfi[jstar], af,
                 _cur_hi(E, s, Db[jstar], E.bdrift[jstar]) if tc[jstar] else Db[jstar],
                 s.rho[jstar]) < thr
    if not ok:
        return -1
    ch = E.costhi[jstar]
    for j in range(k):
        if j == a or j == jstar:
            continue
        if not (ch < E.costlo[j]):
            return -1
    # jstar is allowed and has the strictly smallest computed cost
    da = _dist(xi, s.mu, s.C + a * d, d, INF) if tc[a] else Db[a]
    dto = _dist(xi, s.mu, s.C + jstar * d, d, INF) if tc[jstar] else Db[jstar]
    delta[0] = fac * dto - fa * da
    E.ps[i].ev = E.clock
    E.ps[i].und = 0
    E.ps[i].da = da
    # bounds for the new cluster as after a full evaluation (against the
    # pre-move centroids; the caller adds the move's drift)
    eng_set_bounds(E, i, jstar, dto, _dmin(da, l2 if jl1 == jstar else l1))
    E.n_cert += 1
    return <int>jstar


cdef Py_ssize_t _block_epoch_master(Job* J, const floating* X, const int64_t* ord,
                                    bint team) noexcept nogil:
    """One sequential epoch in blocks.  For each block the points are first
    evaluated in parallel against the block-start state (no side effect;
    distance rows kept); then the block is scanned sequentially: while no
    transfer has happened in the block the state equals the block-start
    state, so the speculative outcome is exactly the sequential one and is
    committed as is; after a transfer every point is decided afresh, reusing
    its row for the clusters not changed since the block start (bit-identical
    values).  The block grows while blocks see no transfer and shrinks while
    many points need an exact re-evaluation after a transfer.  Parallel
    phases with little work run on the master alone.

    Returns the position up to which the epoch ran (s.n: complete).  With
    J.adapt it stops early, at a block boundary, when over a window of 4
    team blocks the other threads ran less than half their fair share of
    the chunks (oversubscribed CPUs: the master would do the speculative
    evaluation *and* the scan, more than the pointwise engine does).  The caller finishes the epoch pointwise: the state at a block
    boundary is the sequential state, so the decisions are the same.  For
    the same reason a block too small for the team is decided pointwise."""
    cdef Eng* E = J.E
    cdef St* s = J.s
    cdef Py_ssize_t n = s.n
    cdef Py_ssize_t k = s.k
    cdef Py_ssize_t d = s.d
    cdef Py_ssize_t B, b0, b1, p, i, a, b, j, nt, amb
    cdef int64_t mv
    cdef double delta, w, fa
    cdef const Out* o
    cdef bint par
    cdef Py_ssize_t wblk = 0
    cdef Py_ssize_t nblk = 0
    J.cmaster = 0
    J.ctotal = 0
    b0 = 0
    while b0 < n:
        if J.switch_after >= 0 and nblk >= J.switch_after:
            return b0
        B = E.Bcur
        b1 = b0 + B
        if b1 > n:
            b1 = n
        J.kind = JOB_BLOCK
        J.ids = ord
        J.lo = b0
        J.hi = b1
        J.chunk = _chunk_for(b1 - b0, J.nthreads)
        par = team and (b1 - b0) * (k * d + 32) >= J.team_min
        nblk += 1
        if not par:
            # too little work for the team (the last block of an epoch, or
            # tiny problems): a speculative pass on the master would only
            # add to the scan -- decide the block pointwise (same decisions)
            J.moves += pointwise_range(E, s, X, ord, b0, b1, J.rfac, J.sse)
            b0 = b1
            continue
        _job_run(J, X, True)
        wblk += 1
        nt = 0
        mv = 0
        amb = 0
        for p in range(b0, b1):
            o = E.outs + (p - b0)
            if nt == 0:
                # the state is the block-start state: the outcome is exact
                if o.to == o.a:             # bookkeeping applied in parallel
                    if E.count:
                        eng_count(E, o)
                    eng_tick(E, k, 1)
                    continue
                i = ord[p]
                a = o.a
                b = eng_commit(E, i, a, o, E.count)
                delta = o.delta
            else:
                i = ord[p]
                a = s.labels[i]
                b = -1
                if o.row and d >= E.cert_min_d and nt * d >= k and not E.touched[a]:
                    # the drift certificate pays when the exact evaluation
                    # would recompute many touched distances (high d) and
                    # the own centre has not moved (else it needs the exact
                    # own distance itself, and the exact evaluation, which
                    # abandons early, was cheaper: MNIST-like data 20-26%
                    # fewer master cycles without it, d = 1e4 unchanged)
                    w = _wt(s, i)
                    fa = removal_factor(s, a, w)
                    if fa != 0.0:
                        b = _block_certify(E, s, X, i, a, w, fa, J.rfac,
                                           E.Db + (p - b0) * k, &delta)
                if b < 0:
                    if o.kind >= OUT_PARTIAL:
                        amb += 1
                    b = eng_decide(E, s, X, i, J.rfac, &delta, E.scratch,
                                   E.Db + (p - b0) * k if o.row else NULL, E.touched)
            if b != a:
                if not E.touched[a]:
                    E.touched[a] = 1
                    E.tlist[nt] = <int32_t>a
                    nt += 1
                    memcpy(E.C0 + a * d, s.C + a * d, d * sizeof(double))
                if not E.touched[b]:
                    E.touched[b] = 1
                    E.tlist[nt] = <int32_t>b
                    nt += 1
                    memcpy(E.C0 + b * d, s.C + b * d, d * sizeof(double))
                eng_apply_move(E, s, X, i, a, b)
                E.bdrift[a] = _shift(E.C0 + a * d, s.C + a * d, d)
                E.bdrift[b] = _shift(E.C0 + b * d, s.C + b * d, d)
                J.sse[0] = J.sse[0] + delta
                mv += 1
            eng_tick(E, k, 1)
        for j in range(nt):
            E.touched[E.tlist[j]] = 0
        J.moves += mv
        # block size: grow while blocks see no transfer; shrink (down to
        # batch_min) while more than 1/8 of the points need an exact
        # re-evaluation after a transfer -- serial work on the master that
        # grows with the number of touched clusters, i.e. with the block --
        # and drift back to the default when that becomes rare
        if mv == 0:
            B = 2 * B
            E.Bcur = B if B < E.Bmax else E.Bmax
        elif 8 * amb > b1 - b0:
            B = B // 2
            E.Bcur = B if B > E.Bmin else E.Bmin
        elif 32 * amb < b1 - b0 and B < E.B:
            B = 2 * B
            E.Bcur = B if B < E.B else E.B
        b0 = b1
        if J.adapt and wblk >= 4:
            if (J.ctotal - J.cmaster) * 2 * J.nthreads < (J.nthreads - 1) * J.ctotal:
                return b0
            wblk = 0
            J.cmaster = 0
            J.ctotal = 0
    return n
