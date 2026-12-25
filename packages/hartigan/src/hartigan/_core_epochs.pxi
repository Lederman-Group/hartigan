# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
# _core.pyx part: Run record, core parameters, the exact-epoch driver.
# exact_epochs runs sequential epochs (algorithm 'sequential' and every exact
# polish phase) with the pointwise or the batched engine, in one parallel
# region; the adaptive fallback hands an epoch to the pointwise engine.

# ===========================================================================
# run bookkeeping (Python objects, touched with the GIL only)
# ===========================================================================
cdef class _Run:
    """Result fields of one local search."""
    cdef public long long n_iter, n_moves, n_violations, n_undecided, n_stalls
    cdef public long long n_passes, n_polish, n_certificates, n_certified
    cdef public long long n_skip_live, n_skip_bound, n_partial, n_full, n_fallbacks
    cdef public bint converged, aborted
    cdef public int stable
    cdef public double inertia
    cdef public str stop_reason
    cdef public object undecided, hist_moves, hist_sse, hist_phase, cb, pending

    def __init__(self, cb):
        self.n_iter = self.n_moves = self.n_stalls = 0
        self.n_violations = -1
        self.n_undecided = 0
        self.n_passes = self.n_polish = self.n_certificates = 0
        self.n_certified = 0
        self.n_skip_live = self.n_skip_bound = self.n_partial = self.n_full = 0
        self.n_fallbacks = 0
        self.converged = False
        self.aborted = False
        self.stable = -1
        self.inertia = 0.0
        self.stop_reason = ""
        self.undecided = np.zeros(0, dtype=np.int64)
        self.hist_moves = []
        self.hist_sse = []
        self.hist_phase = []
        self.cb = cb
        self.pending = None

    def py_epoch(self, phase, it, moves, sse):
        """:meth:`epoch` for Python callers (the Hartigan-Wong driver)."""
        return self.epoch(phase, it, moves, sse)

    cdef bint epoch(self, str phase, long long it, long long moves, double sse):
        """Record one epoch; call the Python callback; check for Ctrl-C.
        Returns False to abort."""
        if sse < 0.0:   # incrementally tracked SSE can drift below 0 by rounding
            sse = 0.0
        self.hist_moves.append(moves)
        self.hist_sse.append(sse)
        self.hist_phase.append(phase)
        try:
            PyErr_CheckSignals()
            if self.cb is not None:
                self.cb(phase, it, moves, sse)
        except BaseException as exc:
            self.pending = exc
            self.aborted = True
            self.stop_reason = "interrupted"
            return False
        return True

    cdef void fixed_point(self, long long nund):
        """The partition is certainly a Hartigan fixed point up to ``nund``
        undecided points (a converged stop)."""
        self.converged = True
        self.stable = 1 if nund == 0 else -1
        self.n_violations = 0
        self.n_undecided = nund

    cdef void flush(self, Eng* E):
        """Move the engine's work counters into the record."""
        self.n_skip_bound += E.n_skip_bound
        self.n_skip_live += E.n_skip_live
        self.n_partial += E.n_partial
        self.n_full += E.n_full
        self.n_certified += E.n_cert
        E.n_skip_bound = E.n_skip_live = E.n_partial = E.n_full = E.n_cert = 0


cdef struct Prm:
    int algo
    bint batched
    int order
    int max_iter
    double tol
    double tie_tol
    bint shifted
    uint64_t order_key
    uint64_t hogwild_key
    uint64_t smartigan_key
    uint64_t refill_key
    int n_threads
    Py_ssize_t batch_min
    Py_ssize_t batch_max
    double batch_fraction
    int patience
    double stall_fraction    # hogwild's opt-in stagnation rule (0: off)
    bint polish
    bint gemm                # hogwild_engine="gemm"
    int smartigan_sweeps
    bint track_sse           # hogwild: exact SSE after every pass (a full sweep each)
    Py_ssize_t cert_min_d    # drift certificate of the block scan from this d on
    bint adapt               # batched -> pointwise when the workers fall behind
    int adapt_probe          # pointwise epochs before the batched engine is retried
    bint engine_alternate    # testing: alternate the engines every epoch
    Py_ssize_t team_min_work # testing: work (points x (k d + 32)) of a team block


cdef int _eng_ready(Eng* E, const St* s, const Prm* prm, Py_ssize_t Bblk) noexcept nogil:
    """Allocate the exact engine (once); E must be zeroed before the first
    call.  0: ready, -1: out of memory (E stays freeable by eng_free)."""
    if E.ps != NULL:
        return 0
    cdef Py_ssize_t fl
    if eng_alloc(E, s, prm.n_threads, Bblk) != 0:
        return -1
    E.Bmin = prm.batch_min
    if prm.n_threads > 1:
        # never shrink a block below the size the team runs in parallel
        # (_job_run's TEAM_MIN_WORK rule): a smaller block is evaluated
        # speculatively on the master and then scanned again on it, which
        # is more serial work than the pointwise engine does
        fl = (prm.team_min_work + s.k * s.d + 32 - 1) // (s.k * s.d + 32)
        if fl > E.Bmin:
            E.Bmin = fl
    if E.Bmin > Bblk:
        E.Bmin = Bblk
    E.cert_min_d = prm.cert_min_d
    return 0


cdef Py_ssize_t _block_size(const Prm* prm, Py_ssize_t k, Py_ssize_t d) noexcept nogil:
    """Points per block of the block-parallel epoch: the block's distance
    table (B x k doubles) stays around 2 MiB, B within [batch_min, batch_max]."""
    cdef Py_ssize_t B = (1 << 18) // (k if k > 0 else 1)
    if B < prm.batch_min:
        B = prm.batch_min
    if B > prm.batch_max:
        B = prm.batch_max
    return B


cdef struct EpCtx:
    Job J
    St* s
    Eng* E
    const Prm* prm
    OrderGen* og
    PyObject* R
    PyObject* phase
    long long budget
    long long* epochs_out
    double rfac
    double sse
    bint use_block
    long long fallbacks     # epochs finished pointwise (workers got < 1/2 their share)
    bint reuse
    bint result
    const void* X           # the data (the region trampolines' argument)


cdef void _run_stop(_Run R, str phase, long long ep, long long moves, double sse, str reason,
                    bint fixed_point, long long nund):
    """A converged stop of an exact phase (with the GIL)."""
    if fixed_point:
        R.fixed_point(nund)
    R.converged = True
    R.stop_reason = reason
    R.epoch(phase, ep, moves, sse)


cdef void _epochs_body(EpCtx* c, const floating* X, bint team) noexcept nogil:
    """The epoch loop of exact_epochs (master; Python bookkeeping with the
    GIL between epochs)."""
    cdef St* s = c.s
    cdef Eng* E = c.E
    cdef const int64_t* ordp
    cdef double sse_before
    cdef long long ep
    cdef long long since = 0
    cdef int64_t moves
    cdef bint changed, ok, blk
    cdef long long pw_left = 0
    cdef Py_ssize_t stop
    if c.reuse:
        eng_recompute(E, s, X)
    else:
        st_recompute(s, X)
        eng_reset(E, s)
    E.count = True
    c.sse = compute_sse(s, X)
    for ep in range(1, c.budget + 1):
        ordp = og_next(c.og)
        sse_before = c.sse
        E.n_und = 0
        # the batched engine, unless the workers fell behind recently (then
        # pointwise for adapt_probe epochs before it is tried again); both
        # engines make the same decisions, so the choice is invisible
        blk = c.use_block and pw_left == 0
        c.J.switch_after = -1
        if c.use_block and c.prm.engine_alternate:
            blk = (ep % 2) == 1
            c.J.switch_after = 1 + (ep // 2) % 4
        if blk:
            c.J.moves = 0
            c.J.sse = &c.sse
            c.J.adapt = c.prm.adapt and not c.prm.engine_alternate
            stop = _block_epoch_master(&c.J, X, ordp, team)
            moves = c.J.moves
            if stop < s.n:
                moves += pointwise_range(E, s, X, ordp, stop, s.n, c.rfac, &c.sse)
                pw_left = c.prm.adapt_probe
                c.fallbacks += 1
        else:
            moves = pointwise_range(E, s, X, ordp, 0, s.n, c.rfac, &c.sse)
            if pw_left > 0:
                pw_left -= 1
        with gil:
            (<_Run>c.R).flush(E)
            (<_Run>c.R).n_iter += 1
            (<_Run>c.R).n_moves += moves
        since += moves
        if c.epochs_out != NULL:
            c.epochs_out[0] = ep
        if moves == 0:
            changed = False
            if since > 0:
                changed = eng_recompute(E, s, X)
            since = 0
            if not changed:
                with gil:
                    _run_stop(<_Run>c.R, <str>c.phase, ep, 0, c.sse, "converged", True,
                              E.n_und)
                c.result = True
                return
        elif since * 64 >= s.n:
            eng_recompute(E, s, X)
            since = 0
        if c.prm.tol > 0.0 and moves > 0:
            c.sse = compute_sse(s, X)
            if sse_before - c.sse <= c.prm.tol * sse_before:
                with gil:
                    _run_stop(<_Run>c.R, <str>c.phase, ep, moves, c.sse, "tol", False, 0)
                c.result = True
                return
        with gil:
            ok = (<_Run>c.R).epoch(<str>c.phase, ep, moves, c.sse)
        if not ok:
            c.result = False
            return
    with gil:
        (<_Run>c.R).converged = False
        (<_Run>c.R).stop_reason = "max_iter"
    c.result = False


cdef void _epochs_team(EpCtx* c, const floating* X, int tid) noexcept nogil:
    if tid == 0:
        c.s.team = &c.J
        _epochs_body(c, X, True)
        c.s.team = NULL
        hkc_team_stop(&c.J.team)
    else:
        _team_worker(&c.J, X, tid)


cdef void _epochs_region_d(void* a, int tid, int nt) noexcept nogil:
    _epochs_team(<EpCtx*>a, <const double*>(<EpCtx*>a).X, tid)


cdef void _epochs_region_f(void* a, int tid, int nt) noexcept nogil:
    _epochs_team(<EpCtx*>a, <const float*>(<EpCtx*>a).X, tid)


cdef bint exact_epochs(St* s, Eng* E, const floating* X, const Prm* prm, uint64_t order_key,
                       long long budget, _Run R, str phase, bint batched,
                       long long* epochs_out, bint reuse) except? False:
    """Exact sequential epochs (also the polish phases).  Returns True when
    converged (or the tol rule stopped).  With several threads the whole
    phase runs in one parallel region: the calling thread runs the epochs
    (and the Python bookkeeping between them, with the GIL), the other
    threads serve its parallel work (block evaluation, recomputation, SSE)."""
    cdef OrderGen og
    cdef EpCtx c
    if epochs_out != NULL:
        epochs_out[0] = 0
    if budget < 1:
        R.converged = False
        R.stop_reason = "max_iter"
        return False
    memset(&c, 0, sizeof(EpCtx))
    c.reuse = reuse
    if og_init(&og, prm.order, order_key, s.n) != 0:
        raise MemoryError()
    hkc_team_init(&c.J.team)
    c.J.E = E
    c.J.s = s
    c.J.rfac = 1.0 - prm.tie_tol
    c.J.nthreads = E.nthreads
    c.s = s
    c.E = E
    c.prm = prm
    c.og = &og
    c.R = <PyObject*>R
    c.phase = <PyObject*>phase
    c.budget = budget
    c.epochs_out = epochs_out
    c.rfac = 1.0 - prm.tie_tol
    c.use_block = batched and E.B > 0 and E.nthreads > 1
    c.J.team_min = prm.team_min_work
    try:
        if E.nthreads > 1:
            _region(E.nthreads)
            c.X = <const void*>X
            with nogil:
                if floating is double:
                    hkc_parallel(E.nthreads, _epochs_region_d, &c)
                else:
                    hkc_parallel(E.nthreads, _epochs_region_f, &c)
        else:
            with nogil:
                _epochs_body(&c, X, False)
    finally:
        s.team = NULL
        free(og.ord)
        R.n_fallbacks += c.fallbacks
    return c.result
