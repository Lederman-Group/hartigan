# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
# _core.pyx part: hogwild (Hogwild Hartigan, Pfeffer et al. 2026).

cdef struct HogCtx:
    Job J
    St* s
    Eng* E
    Gemm* G                  # hogwild_engine="gemm" (else NULL)
    const Prm* prm
    PyObject* R
    uint8_t* held
    int64_t* held_list
    int64_t* rank
    int64_t* seen
    int64_t* batch
    int32_t* newlab
    uint8_t* touched
    uint8_t* codes
    double* delta            # tol > 0: the transfers' SSE changes (batch order)
    double* gain             # tol > 0: SSE change of each of the last patience passes
    Py_ssize_t B
    int patience
    int stall
    long long few_moves
    long long passes
    double rfac
    bint finished
    bint stalled
    const void* X


cdef Py_ssize_t _hog_ranks(hkc_rng* rng, uint64_t key, long long pas, const int64_t* cnt,
                           Py_ssize_t k, int64_t* rank) noexcept nogil:
    """First draws of hogwild pass ``pas`` (1-based): seed the pass stream and
    draw the rank of every non-empty cluster's held-out member (-1: empty).
    Returns the number of held-out points."""
    cdef Py_ssize_t cc
    cdef Py_ssize_t n_held = 0
    hkc_rng_seed(rng, hkc_derive_seed(key, <uint64_t>(pas - 1)))
    for cc in range(k):
        if cnt[cc] > 0:
            rank[cc] = <int64_t>hkc_rng_bounded(rng, <uint64_t>cnt[cc])
            n_held += 1
        else:
            rank[cc] = -1
    return n_held


cdef inline bint _hog_take(hkc_rng* rng, Py_ssize_t* left, Py_ssize_t* need) noexcept nogil:
    """One step of selection sampling (Knuth's Algorithm S) over the
    non-held points in index order: is the next one in the batch?"""
    cdef bint take = hkc_rng_bounded(rng, <uint64_t>left[0]) < <uint64_t>need[0]
    if take:
        need[0] -= 1
    left[0] -= 1
    return take


cdef void _hog_schedule(Py_ssize_t n, Py_ssize_t k, double p, int patience_in, double stall_f,
                        Py_ssize_t* B, int* patience, long long* few_moves,
                        int* stall) noexcept nogil:
    """Batch size, the paper's patience and the opt-in stagnation rule of
    hogwild (``stall_f > 0``; ``few_moves = -1``: off)."""
    cdef double peff
    B[0] = <Py_ssize_t>ceil(p * <double>n)
    if B[0] < 1:
        B[0] = 1
    if B[0] > (n - k if n - k > 1 else 1):
        B[0] = n - k if n - k > 1 else 1
    peff = <double>B[0] / <double>n
    if patience_in > 0:
        patience[0] = patience_in
    elif peff > 0.33:
        patience[0] = <int>ceil(1.0 / (peff * peff))
    else:
        patience[0] = 10
    few_moves[0] = <long long>(stall_f * <double>n) if stall_f > 0.0 else -1
    stall[0] = patience[0] if patience[0] > 3 else 3


cdef void _hogwild_body(HogCtx* c, const floating* X, bint team) noexcept nogil:
    """The pass loop of hogwild (master; Python bookkeeping with the GIL
    between passes)."""
    cdef St* s = c.s
    cdef Eng* E = c.E
    cdef const Prm* prm = c.prm
    cdef Py_ssize_t n = s.n
    cdef Py_ssize_t k = s.k
    cdef Py_ssize_t i, cc, b, a, to, nb, n_held, left, need
    cdef int quiet = 0
    cdef int few = 0
    cdef long long since = 0
    cdef long long pas, moves
    cdef hkc_rng rng
    cdef int64_t nviol, nund
    cdef bint ok
    cdef double sse, run_sse = 0.0, g, win
    cdef int j
    cdef Job* J = &c.J
    st_recompute(s, X)
    eng_reset(E, s)
    E.count = False   # counters are not thread-safe
    if c.delta != NULL:   # the tol rule's SSE: exact at every recomputation
        run_sse = compute_sse(s, X)
    for pas in range(1, prm.max_iter + 1):
        n_held = _hog_ranks(&rng, prm.hogwild_key, pas, s.cnt, k, c.rank)
        for cc in range(k):
            c.seen[cc] = 0
            c.held_list[cc] = -1
        for i in range(n):
            cc = s.labels[i]
            if c.seen[cc] == c.rank[cc]:
                c.held[i] = 1
                c.held_list[cc] = i
            c.seen[cc] += 1
        # uniform batch of the non-held points in index order
        nb = 0
        left = n - n_held
        need = c.B if c.B < left else left
        i = 0
        while i < n and need > 0:
            if not c.held[i]:
                if _hog_take(&rng, &left, &need):
                    c.batch[nb] = i
                    nb += 1
            i += 1
        for cc in range(k):
            if c.held_list[cc] >= 0:
                c.held[c.held_list[cc]] = 0
        # decisions against the frozen pass-start state (per-point results)
        J.kind = JOB_HOGWILD
        J.ids = c.batch
        J.newlab = c.newlab
        J.delta = c.delta
        J.lo = 0
        J.hi = nb
        J.chunk = _chunk_for(nb, J.nthreads)
        if c.G != NULL:
            gemm_prepare(c.G, s)
            J.kind = JOB_GEMM
            J.chunk = c.G.R
        _job_run(J, X, team and nb * (k * s.d + 32) >= TEAM_MIN_WORK)
        # apply all transfers (sequentially, batch order)
        moves = 0
        g = 0.0
        for b in range(nb):
            i = c.batch[b]
            a = s.labels[i]
            to = c.newlab[b]
            if to != a:
                st_move_sums(s, X, i, a, to)
                c.touched[a] = 1
                c.touched[to] = 1
                moves += 1
                if c.delta != NULL:
                    g = g + c.delta[b]
        if moves > 0:
            E.clock += 1
        for cc in range(k):
            if c.touched[cc]:
                eng_refresh(E, s, cc)
                eng_mark(E, cc)
                c.touched[cc] = 0
        eng_checkpoint(E, k)
        c.passes += 1
        since += moves
        run_sse = run_sse + g
        if since * 64 >= n:
            eng_recompute(E, s, X)
            since = 0
            if c.delta != NULL:
                run_sse = compute_sse(s, X)
        quiet = quiet + 1 if moves == 0 else 0
        few = few + 1 if moves <= c.few_moves else 0
        sse = compute_sse(s, X) if prm.track_sse else NAN
        with gil:
            (<_Run>c.R).n_passes += 1
            (<_Run>c.R).n_iter += 1
            (<_Run>c.R).n_moves += moves
            ok = (<_Run>c.R).epoch("hogwild", pas, moves, sse)
        if not ok:
            return
        if quiet >= c.patience:
            if prm.polish:
                return
            eng_recompute(E, s, X)
            if c.G != NULL:
                _gemm_certificate(c, X, team, &nviol, &nund)
            else:
                classify(s, X, c.rfac, c.codes, &nviol, &nund)
            with gil:
                (<_Run>c.R).n_certificates += 1
            if nviol == 0:
                with gil:
                    (<_Run>c.R).fixed_point(nund)
                    (<_Run>c.R).stop_reason = "certified"
                c.finished = True
                return
            quiet = 0
        if c.delta != NULL:   # tol: the predicted decrease of the last patience passes
            c.gain[pas % c.patience] = g
            win = 0.0
            for j in range(c.patience):   # oldest first
                win = win + c.gain[(pas + 1 + j) % c.patience]
            if pas >= c.patience and -win <= prm.tol * run_sse:
                with gil:
                    (<_Run>c.R).converged = True
                    (<_Run>c.R).stop_reason = "tol"
                c.finished = True
                return
        if c.few_moves >= 0 and few >= c.stall:
            with gil:
                (<_Run>c.R).n_stalls = 1
            c.stalled = True
            return


cdef void _gemm_certificate(HogCtx* c, const floating* X, bint team, int64_t* nviol,
                            int64_t* nund) noexcept nogil:
    """classify with the GEMM screen (same codes)."""
    cdef Py_ssize_t i
    cdef Job* J = &c.J
    gemm_prepare(c.G, c.s)
    J.kind = JOB_GEMM_CLASSIFY
    J.lo = 0
    J.hi = c.s.n
    J.chunk = c.G.R
    J.crfac = c.rfac
    J.codes = c.codes
    _job_run(J, X, team)
    nviol[0] = 0
    nund[0] = 0
    for i in range(c.s.n):
        nviol[0] += c.codes[i] == 1
        nund[0] += c.codes[i] == 2


cdef void _hogwild_team(HogCtx* c, const floating* X, int tid) noexcept nogil:
    if tid == 0:
        c.s.team = &c.J
        _hogwild_body(c, X, True)
        c.s.team = NULL
        hkc_team_stop(&c.J.team)
    else:
        _team_worker(&c.J, X, tid)


cdef void _hogwild_region_d(void* a, int tid, int nt) noexcept nogil:
    _hogwild_team(<HogCtx*>a, <const double*>(<HogCtx*>a).X, tid)


cdef void _hogwild_region_f(void* a, int tid, int nt) noexcept nogil:
    _hogwild_team(<HogCtx*>a, <const float*>(<HogCtx*>a).X, tid)


cdef void hogwild(St* s, Eng* E, const floating* X, const Prm* prm, _Run R) except *:
    """Hogwild Hartigan (Pfeffer et al. 2026): per pass, one random member
    of every cluster is held out, a uniform batch of the others is
    decided in parallel against the frozen pass-start state, and all
    transfers are applied at once.  With several threads the pass loop runs
    in one parallel region (the calling thread draws and applies, the team
    decides)."""
    cdef Py_ssize_t n = s.n
    cdef Py_ssize_t k = s.k
    cdef Py_ssize_t B
    cdef int patience, stall
    cdef long long few_moves
    cdef long long eps = 0
    cdef HogCtx c
    cdef Gemm G
    memset(&G, 0, sizeof(Gemm))
    _hog_schedule(n, k, prm.batch_fraction, prm.patience, prm.stall_fraction, &B, &patience,
                  &few_moves, &stall)
    held_a = np.zeros(n, dtype=np.uint8)
    held_list_a = np.full(k, -1, dtype=np.int64)
    rank_a = np.zeros(k, dtype=np.int64)
    seen_a = np.zeros(k, dtype=np.int64)
    batch_a = np.zeros(max(B, 1), dtype=np.int64)
    newlab_a = np.zeros(max(B, 1), dtype=np.int32)
    touched_a = np.zeros(k, dtype=np.uint8)
    codes_a = np.zeros(n, dtype=np.uint8)
    delta_a = np.zeros(max(B, 1) if prm.tol > 0.0 else 1)
    gain_a = np.zeros(patience)
    cdef uint8_t[::1] held = held_a
    cdef int64_t[::1] held_list = held_list_a
    cdef int64_t[::1] rank = rank_a
    cdef int64_t[::1] seen = seen_a
    cdef int64_t[::1] batch = batch_a
    cdef int32_t[::1] newlab = newlab_a
    cdef uint8_t[::1] touched = touched_a
    cdef uint8_t[::1] codes = codes_a
    cdef double[::1] delta = delta_a
    cdef double[::1] gain = gain_a
    memset(&c, 0, sizeof(HogCtx))
    hkc_team_init(&c.J.team)
    c.J.E = E
    c.J.s = s
    c.J.rfac = 1.0 - prm.tie_tol
    c.J.nthreads = E.nthreads
    c.s = s
    c.E = E
    c.prm = prm
    c.R = <PyObject*>R
    c.held = &held[0]
    c.held_list = &held_list[0]
    c.rank = &rank[0]
    c.seen = &seen[0]
    c.batch = &batch[0]
    c.newlab = &newlab[0]
    c.touched = &touched[0]
    c.codes = &codes[0]
    if prm.tol > 0.0:
        c.delta = &delta[0]
        c.gain = &gain[0]
    c.B = B
    c.patience = patience
    c.few_moves = few_moves
    c.stall = stall
    c.rfac = 1.0 - prm.tie_tol
    try:
        if prm.gemm:
            _bind_blas()
            if gemm_alloc(&G, s, E.nthreads) != 0:
                raise MemoryError()
            c.G = &G
            c.J.G = &G
        if E.nthreads > 1:
            _region(E.nthreads)
            c.X = <const void*>X
            with nogil:
                if floating is double:
                    hkc_parallel(E.nthreads, _hogwild_region_d, &c)
                else:
                    hkc_parallel(E.nthreads, _hogwild_region_f, &c)
        else:
            with nogil:
                _hogwild_body(&c, X, False)
    finally:
        s.team = NULL
        gemm_free(&G)
    if c.finished or R.aborted:
        return
    if prm.polish or c.stalled:
        exact_epochs(s, E, X, prm, prm.order_key, prm.max_iter - c.passes, R, "polish",
                     prm.batched, &eps, True)
        R.n_polish = eps
    else:
        R.converged = False
        R.stop_reason = "max_iter"
