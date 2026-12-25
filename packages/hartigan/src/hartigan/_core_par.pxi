# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
# _core.pyx part: Parallel work on the native thread pool.
# Thread count, region counter, plain parallel loops (Loop / _par: pool
# parallel-for over fixed chunks) and the jobs a long-lived team region
# runs (Job: block evaluation, hogwild decisions, recompute / SSE / classify
# chunks).  Results never depend on the thread count.

cdef int _threads(object req) except -1:
    """The thread count to use for a request of ``req`` (>= 1)."""
    cdef int n = _cint(req, "n_threads")
    if n <= 1:
        return 1
    return n if n < HKC_MAX_THREADS else HKC_MAX_THREADS


# number of multi-threaded parallel regions entered (diagnostics; tests
# check that a fit enters a handful, not one per block)
# (atomic: fits may run concurrently in several Python threads)
cdef uint64_t _n_regions = 0


cdef inline void _region(int nthreads) noexcept nogil:
    if nthreads > 1:
        hkc_aadd(&_n_regions, 1)


def parallel_regions():
    """Number of multi-threaded parallel regions (and loops) this module has
    entered."""
    return int(hkc_ald(&_n_regions))


# ---------------------------------------------------------------------------
# parallel loops on the thread pool (hkc_parallel_for: dynamic chunks; every
# iteration writes its own outputs, reductions use fixed chunks)
# ---------------------------------------------------------------------------
cdef enum:
    # chunked tasks on the cluster state (St), run by _st_tasks: on the team
    # of the enclosing phase region, else as a parallel loop
    T_SCALES = 1         # st_init_scales chunks
    T_RECOMP = 2         # st_recompute tasks (cluster x coordinate block)
    T_SSE = 3            # compute_sse chunks
    T_CLASSIFY = 4       # classify chunks
    # loops of the stand-alone functions (_core_misc.pxi)
    L_ASSIGN = 11        # assign_nearest rows
    L_PAIRWISE = 12      # pairwise_sqdist rows
    L_REFILL = 13        # refill_empty cost rows
    L_COLMEAN = 14       # column_mean chunks
    L_CLASSIFY_ROWS = 15  # hartigan_classify of a list of rows (Loop.rows)


cdef struct Loop:
    int kind
    const void* X
    St* s
    Py_ssize_t n, d, k
    const double* C
    const double* mu
    double rfac
    double* dout
    int32_t* iout
    int32_t* iout2
    int64_t* ipart
    uint8_t* codes
    const int64_t* rows  # L_CLASSIFY_ROWS: the rows, codes[t] of rows[t]


cdef void _loop_range(Loop* L, const floating* X, int64_t lo, int64_t hi) noexcept nogil:
    cdef int64_t t
    cdef Py_ssize_t j, q, i, e
    cdef Py_ssize_t d = L.d
    cdef Py_ssize_t k = L.k
    cdef Py_ssize_t j1, j2
    cdef double b1, b2, v
    cdef const floating* xi
    cdef Verdict vd
    if L.kind <= T_CLASSIFY:
        for t in range(lo, hi):
            _st_task(L.s, X, L.kind, t, L.rfac, L.dout, L.ipart, L.codes)
    elif L.kind == L_CLASSIFY_ROWS:  # the codes of _classify_chunk, row by row
        for t in range(lo, hi):
            i = L.rows[t]
            vd = decide_exact(L.s, X, i, L.rfac)
            if vd.to != L.s.labels[i]:
                L.codes[t] = 1
            elif vd.und:
                L.codes[t] = 2
            else:
                L.codes[t] = 0
    elif L.kind == L_ASSIGN:
        for t in range(lo, hi):
            xi = X + t * d
            b1 = INF
            b2 = INF
            j1 = 0
            j2 = -1
            for j in range(k):
                v = _dist(xi, L.mu, L.C + j * d, d, b2 if L.iout2 != NULL else b1)
                if v < b1:
                    b2 = b1
                    j2 = j1
                    b1 = v
                    j1 = j
                elif v < b2:
                    b2 = v
                    j2 = j
            if b1 == INF:
                j1 = 0
            L.iout[t] = <int32_t>j1
            L.dout[t] = b1
            if L.iout2 != NULL:
                if k > 1 and j2 >= 0 and j2 != j1:
                    L.iout2[t] = <int32_t>j2
                elif k > 1:
                    L.iout2[t] = 1 if j1 == 0 else 0
                else:
                    L.iout2[t] = <int32_t>j1
    elif L.kind == L_PAIRWISE:
        for t in range(lo, hi):
            for j in range(k):
                L.dout[t * k + j] = _dist(X + t * d, L.mu, L.C + j * d, d, INF)
    elif L.kind == L_REFILL:
        for t in range(lo, hi):
            L.dout[t] = _wt(L.s, t) * _dist(X + t * d, L.s.mu, L.s.C + L.s.labels[t] * d, d,
                                            INF)
    elif L.kind == L_COLMEAN:
        for t in range(lo, hi):
            e = t * RCH + RCH
            if e > L.n:
                e = L.n
            for i in range(t * RCH, e):
                for q in range(d):
                    L.dout[t * d + q] = L.dout[t * d + q] + <double>X[i * d + q]


cdef void _loop_cb_d(void* a, int64_t lo, int64_t hi, int tid) noexcept nogil:
    _loop_range(<Loop*>a, <const double*>(<Loop*>a).X, lo, hi)


cdef void _loop_cb_f(void* a, int64_t lo, int64_t hi, int tid) noexcept nogil:
    _loop_range(<Loop*>a, <const float*>(<Loop*>a).X, lo, hi)


cdef void _par(Loop* L, const floating* X, int nthreads, int64_t n,
               int64_t chunk) noexcept nogil:
    """Run the loop L over [0, n) in chunks of ``chunk`` on up to nthreads
    threads (the caller included)."""
    L.X = <const void*>X
    _region(hkc_pfor_threads(nthreads, n, chunk))
    if floating is double:
        hkc_parallel_for(nthreads, n, chunk, _loop_cb_d, L)
    else:
        hkc_parallel_for(nthreads, n, chunk, _loop_cb_f, L)


# ---------------------------------------------------------------------------
# work distribution inside one parallel region per epoch / pass
# ---------------------------------------------------------------------------
cdef enum:
    # a parallel phase must amortise the synchronisation (~1e5 flops)
    TEAM_MIN_WORK = 100000


cdef enum:
    # a team job is a T_* task (_st_tasks) or one of these
    JOB_BLOCK = 21       # speculative evaluation of a block (block-start state)
    JOB_HOGWILD = 22     # hogwild decisions against the frozen pass-start state
    JOB_GEMM = 23        # the same with the GEMM screen (chunks of Gemm.R points)
    JOB_GEMM_CLASSIFY = 24  # classify with the GEMM screen (codes)


cdef struct Job:
    hkc_team team
    int kind
    Eng* E
    St* s
    Gemm* G              # JOB_GEMM*
    double rfac
    const int64_t* ids   # JOB_BLOCK: visiting order; JOB_HOGWILD / JOB_GEMM: the batch
    int32_t* newlab      # JOB_HOGWILD
    double* delta        # JOB_HOGWILD, optional: the transfers' SSE changes
    Py_ssize_t lo, hi, chunk
    # T_* task inputs / outputs
    double crfac
    double* dpart
    int64_t* ipart
    uint8_t* codes
    # JOB_BLOCK master state
    int64_t moves
    double* sse
    int nthreads
    # worker participation in the team blocks (the fallback to pointwise of
    # _block_epoch): chunks of the current window run by the master / in total
    int64_t cmaster
    int64_t ctotal
    bint adapt
    Py_ssize_t switch_after  # testing (engine_alternate): blocks before the switch
    Py_ssize_t team_min      # a block runs on the team from this work on


cdef void _job_chunk(Job* J, const floating* X, int64_t ch, int tid) noexcept nogil:
    cdef Py_ssize_t lo = J.lo + ch * J.chunk
    cdef Py_ssize_t hi = lo + J.chunk
    cdef Py_ssize_t p
    cdef Out* o
    cdef Eng* E = J.E
    cdef const St* s = J.s
    cdef Py_ssize_t k = s.k
    cdef int32_t* buf = E.scratch + tid * (k + 1)
    if hi > J.hi:
        hi = J.hi
    if J.kind <= T_CLASSIFY:
        for p in range(lo, hi):
            _st_task(J.s, X, J.kind, p, J.crfac, J.dpart, J.ipart, J.codes)
    elif J.kind == JOB_BLOCK:
        for p in range(lo, hi):
            if p + 8 < hi:
                HKC_PREFETCH(&E.ps[J.ids[p + 8]])
                HKC_PREFETCH(&s.labels[J.ids[p + 8]])
            o = E.outs + (p - J.lo)
            eng_eval(E, s, X, J.ids[p], J.rfac, buf, NULL, NULL, E.Db + (p - J.lo) * k, o)
            # a "stays" outcome is valid bookkeeping whatever happens later in
            # the block (it describes the block-start state, which the clocks
            # and drift checkpoints age correctly): apply it now, in parallel
            if o.to == o.a:
                eng_commit(E, J.ids[p], o.a, o, False)
    elif J.kind == JOB_GEMM:
        gemm_decide(J.G, E, s, X, J.ids + lo, hi - lo, J.rfac, tid, J.newlab + lo,
                    J.delta + lo if J.delta != NULL else NULL, buf)
    elif J.kind == JOB_GEMM_CLASSIFY:
        gemm_classify(J.G, s, X, lo, hi, J.crfac, tid, J.codes, buf)
    else:
        for p in range(lo, hi):
            if p + 8 < hi:
                HKC_PREFETCH(&E.ps[J.ids[p + 8]])
                HKC_PREFETCH(&s.labels[J.ids[p + 8]])
            J.newlab[p] = <int32_t>eng_decide(E, J.s, X, J.ids[p], J.rfac,
                                              J.delta + p if J.delta != NULL else NULL,
                                              buf, NULL, NULL)


cdef void _job_run(Job* J, const floating* X, bint team) noexcept nogil:
    """Master: run the job described in J (with the team if ``team``)."""
    cdef int64_t nch = (J.hi - J.lo + J.chunk - 1) // J.chunk
    cdef int64_t ch
    if not team:
        for ch in range(nch):
            _job_chunk(J, X, ch, 0)
        return
    cdef int64_t mine = 0
    hkc_team_publish(&J.team, nch)
    while hkc_team_claim(&J.team, &ch) == 1:
        _job_chunk(J, X, ch, 0)
        hkc_team_done(&J.team)
        mine += 1
    hkc_team_wait(&J.team)
    J.cmaster += mine
    J.ctotal += nch


cdef inline void _st_task(St* s, const floating* X, int kind, Py_ssize_t t, double rfac,
                          double* dpart, int64_t* ipart, uint8_t* codes) noexcept nogil:
    if kind == T_SCALES:
        _scales_chunk(s, X, t, dpart)
    elif kind == T_RECOMP:
        _recomp_task(s, X, t)
    elif kind == T_SSE:
        _sse_chunk(s, X, t, dpart)
    else:
        _classify_chunk(s, X, rfac, codes, ipart, t)


cdef void _st_tasks(St* s, const floating* X, int kind, Py_ssize_t ntasks, double rfac,
                    double* dpart, int64_t* ipart, uint8_t* codes) noexcept nogil:
    """Run the T_* tasks 0 .. ntasks-1 (one chunk each; every task writes its
    own outputs): on the team of the enclosing phase region (master only)
    when there is one, else as a parallel loop on the pool."""
    cdef Job* J = <Job*>s.team
    cdef Loop L
    if J != NULL:
        J.kind = kind
        J.lo = 0
        J.hi = ntasks
        J.chunk = 1
        J.crfac = rfac
        J.dpart = dpart
        J.ipart = ipart
        J.codes = codes
        _job_run(J, X, ntasks > 1)
        return
    memset(&L, 0, sizeof(Loop))
    L.kind = kind
    L.s = s
    L.rfac = rfac
    L.dout = dpart
    L.ipart = ipart
    L.codes = codes
    _par(&L, X, s.nthreads, ntasks, 1)


cdef inline bint _team_next(hkc_team* t, int64_t* ch, unsigned* bo) noexcept nogil:
    """Worker side of the team protocol: wait for the next chunk of the
    published jobs (idle waits back off, _hk_team.h).  False: the team
    stopped."""
    cdef int r
    while True:
        r = hkc_team_claim(t, ch)
        if r < 0:
            return False
        if r == 1:
            bo[0] = 0
            return True
        hkc_team_idle(t, bo)


cdef void _team_worker(Job* J, const floating* X, int tid) noexcept nogil:
    cdef int64_t ch
    cdef unsigned bo = 0
    while _team_next(&J.team, &ch, &bo):
        _job_chunk(J, X, ch, tid)
        hkc_team_done(&J.team)


cdef inline Py_ssize_t _chunk_for(Py_ssize_t m, int nthreads) noexcept nogil:
    """Chunk size: about 8 chunks per thread, at least 16 points."""
    cdef Py_ssize_t c = m // (8 * nthreads)
    return c if c > 16 else 16
