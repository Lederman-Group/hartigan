# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
# _core.pyx part: The exact engine (sequential epochs, pointwise).
# Live sets as logical clocks, Hamerly-type bounds with drift checkpoints,
# eng_eval (side-effect free decision of one point) / eng_commit, and the
# one-point-at-a-time epoch.  Every skip is proven not to change a decision.

# ===========================================================================
# the exact engine: clocks (live sets) and block-parallel distances
# ===========================================================================
cdef struct Out:
    # outcome of one evaluation of a point (eng_eval), applied by eng_commit
    int32_t to           # decision (== own cluster: stays)
    int32_t a            # own cluster at the evaluation
    uint8_t kind         # OUT_*
    uint8_t und          # undecided flag of the evaluation
    uint8_t row          # a distance row of the block was computed
    int32_t bt           # OUT_FULL: cluster of the new bounds
    double delta         # SSE change of the transfer (0 if it stays)
    double x1            # OUT_BOUND: lb;  OUT_FULL: da
    double x2            # OUT_BOUND: ub;  OUT_FULL: distance for the bounds
    double x3            # OUT_FULL: smallest other distance for the bounds


cdef enum:
    OUT_SINGLE = 0       # removal factor 0 (sole member): stays
    OUT_LIVE = 1         # nothing changed since a certain evaluation: stays
    OUT_BOUND = 2        # Hamerly-type bounds prove it stays
    OUT_PARTIAL = 3      # evaluated against the changed candidates only
    OUT_FULL = 4         # full evaluation


cdef struct Eng:
    hkc_pstate* ps       # per point (one 64-byte record, _hk_kernels.h): ev = clock of
                         # its last evaluation (-1: never), da = computed squared
                         # distance to its centroid then, und = undecided then, and the
                         # bounds ub, lb, pref, cref below
    void* ps_raw         # allocation of ps (free this)
    int64_t* mod         # per cluster: clock of its last change
    int32_t* prv         # recency list of clusters (most recently changed first)
    int32_t* nxt
    int32_t head
    int64_t clock
    int64_t last_mod
    int32_t* scratch     # nthreads * (k + 1) candidate buffers
    int nthreads
    double* oldC         # k * d (recompute comparison)
    double* oldW
    int64_t* oldcnt
    # block-parallel evaluation (sequential epochs with several threads):
    # adaptive block size Bcur in [Bmin, Bmax], default B
    Py_ssize_t B
    Py_ssize_t Bmax
    Py_ssize_t Bcur
    Py_ssize_t Bmin
    Py_ssize_t cert_min_d   # see Prm.cert_min_d
    double* Db           # Bmax * k distances of the block's points
    Out* outs            # Bmax speculative outcomes (block-start state)
    uint8_t* touched     # k flags: changed during the current block
    int32_t* tlist
    # Hamerly-type bounds (DESIGN.md 2.2 item 2): per point
    # ub >= ||x - c_a||, lb <= min_{j != a} ||x - c_j|| (exact norms of the
    # stored centroids), valid at the checkpoint cref (own cluster: at the
    # cumulative drift pref); per cluster the cumulative drift P (rounded
    # upwards); a ring of T checkpoints holding the drift of every cluster
    # since the checkpoint (ckD) and its maximum (ckM)
    double* P
    Py_ssize_t T
    int64_t ck_next
    double* ckD
    double* ckM
    int64_t visits
    int64_t ck_every
    double rhomax       # >= max_j rho_j
    double wmin         # <= min_j W_j
    double rfmax        # >= max_j rfi_j
    double gp
    double sqtiny
    double bslack
    double* tmpc        # 2 d: old centroid rows
    # drift certificate of the block scan (B > 0): block-start rows of the
    # clusters touched in the current block, an upper bound of their exact
    # drift since the block start, and two k-vectors of cost bounds
    double* C0
    double* bdrift
    double* costlo
    double* costhi
    # counters
    int64_t n_skip_bound
    int64_t n_skip_live
    int64_t n_partial
    int64_t n_full
    int64_t n_und
    int64_t n_cert
    bint count


cdef int eng_alloc(Eng* E, const St* s, int nthreads, Py_ssize_t B) noexcept nogil:
    cdef Py_ssize_t n = s.n
    cdef Py_ssize_t k = s.k
    memset(E, 0, sizeof(Eng))
    E.nthreads = nthreads if nthreads > 0 else 1
    E.ps = hkc_pstate_alloc(n + 1, &E.ps_raw)
    E.mod = <int64_t*>calloc(k + 1, sizeof(int64_t))
    E.prv = <int32_t*>malloc((k + 1) * sizeof(int32_t))
    E.nxt = <int32_t*>malloc((k + 1) * sizeof(int32_t))
    E.scratch = <int32_t*>malloc(E.nthreads * (k + 1) * sizeof(int32_t))
    E.oldC = <double*>malloc((k * s.d + 1) * sizeof(double))
    E.oldW = <double*>malloc((k + 1) * sizeof(double))
    E.oldcnt = <int64_t*>malloc((k + 1) * sizeof(int64_t))
    E.touched = <uint8_t*>calloc(k + 1, 1)
    E.tlist = <int32_t*>malloc((k + 1) * sizeof(int32_t))
    E.T = 80          # > 64 checkpoints: two visits of a point are < 2 epochs apart
    E.P = <double*>calloc(k + 1, sizeof(double))
    E.ckD = <double*>calloc(E.T * k + 1, sizeof(double))
    E.ckM = <double*>calloc(E.T + 1, sizeof(double))
    E.tmpc = <double*>malloc((2 * s.d + 1) * sizeof(double))
    if (E.ps == NULL or E.P == NULL
            or E.ckD == NULL or E.ckM == NULL or E.tmpc == NULL):
        return -1
    E.gp = s.g                  # set by st_init_scales, which must run first
    E.sqtiny = sqrt(s.tiny)
    E.bslack = 1e-10 + 8.0 * (<double>s.d + 16.0) * HKC_U
    E.B = B
    if B > 0:
        # blocks grow up to ~16 MiB of distances while they see no transfer
        E.Bmax = (1 << 21) // (k if k > 0 else 1)
        if E.Bmax < B:
            E.Bmax = B
        if E.Bmax > n:
            E.Bmax = n if n > B else B
        E.Bcur = B
        E.Db = <double*>malloc((E.Bmax * k + 1) * sizeof(double))
        E.outs = <Out*>malloc((E.Bmax + 1) * sizeof(Out))
        E.C0 = <double*>malloc((k * s.d + 1) * sizeof(double))
        E.bdrift = <double*>calloc(k + 1, sizeof(double))
        E.costlo = <double*>malloc((k + 1) * sizeof(double))
        E.costhi = <double*>malloc((k + 1) * sizeof(double))
        if (E.Db == NULL or E.outs == NULL or E.C0 == NULL or E.bdrift == NULL
                or E.costlo == NULL or E.costhi == NULL):
            return -1
    if (E.mod == NULL or E.prv == NULL
            or E.nxt == NULL or E.scratch == NULL or E.oldC == NULL or E.oldW == NULL
            or E.oldcnt == NULL or E.touched == NULL or E.tlist == NULL):
        return -1
    eng_reset(E, s)
    return 0


cdef void eng_reset(Eng* E, const St* s) noexcept nogil:
    cdef Py_ssize_t i
    cdef Py_ssize_t k = s.k
    for i in range(s.n):
        E.ps[i].ev = -1
        E.ps[i].und = 0
        E.ps[i].cref = -1
    for i in range(k):
        E.mod[i] = 0
        E.prv[i] = <int32_t>(i - 1)
        E.nxt[i] = <int32_t>(i + 1) if i + 1 < k else -1
        E.P[i] = 0.0
    E.head = 0 if k > 0 else -1
    E.clock = 0
    E.last_mod = 0
    E.count = True
    E.ck_next = 0
    E.visits = 0
    E.ck_every = s.n // 32 if s.n >= 64 else 2
    eng_checkpoint(E, k)
    eng_globals(E, s)


cdef void eng_globals(Eng* E, const St* s) noexcept nogil:
    """Exact max error radius, min cluster weight, max insertion-factor
    error of the current statistics."""
    cdef Py_ssize_t j
    E.rhomax = 0.0
    E.wmin = INF
    E.rfmax = 0.0
    for j in range(s.k):
        if s.cnt[j] <= 0:
            continue
        if not (s.rho[j] <= E.rhomax):
            E.rhomax = s.rho[j]
        if not (s.W[j] >= E.wmin):
            E.wmin = s.W[j]
        if not (s.rfi[j] <= E.rfmax):
            E.rfmax = s.rfi[j]


cdef inline void eng_globals_after(Eng* E, const St* s, Py_ssize_t j) noexcept nogil:
    """Keep the global bounds valid after cluster j's statistics changed
    (conservative: they are made exact again at every recomputation)."""
    if not (s.rho[j] <= E.rhomax):
        E.rhomax = s.rho[j]
    if not (s.W[j] >= E.wmin):
        E.wmin = s.W[j]
    if not (s.rfi[j] <= E.rfmax):
        E.rfmax = s.rfi[j]


cdef void eng_checkpoint(Eng* E, Py_ssize_t k) noexcept nogil:
    cdef Py_ssize_t slot = E.ck_next % E.T
    cdef Py_ssize_t j
    for j in range(k):
        E.ckD[slot * k + j] = 0.0
    E.ckM[slot] = 0.0
    E.ck_next += 1


cdef inline void eng_tick(Eng* E, Py_ssize_t k, int64_t visits) noexcept nogil:
    E.visits += visits
    if E.visits >= E.ck_every:
        E.visits = 0
        eng_checkpoint(E, k)


cdef inline double _up(double v) noexcept nogil:
    """An upper bound of the exact value of a computed non-negative sum."""
    return v * (1.0 + 4.0 * HKC_U)


cdef void eng_drift(Eng* E, Py_ssize_t k, Py_ssize_t j, double delta) noexcept nogil:
    """Centroid j moved by at most ``delta``: age every checkpoint."""
    cdef Py_ssize_t t, slot
    cdef Py_ssize_t live = E.ck_next if E.ck_next < E.T else E.T
    cdef double v
    E.P[j] = _up(E.P[j] + delta)
    for t in range(live):
        slot = (E.ck_next - 1 - t) % E.T
        v = _up(E.ckD[slot * k + j] + delta)
        E.ckD[slot * k + j] = v
        if not (v <= E.ckM[slot]):     # a NaN drift voids the checkpoint's bounds
            E.ckM[slot] = v


cdef inline double _shift(const double* old, const double* new, Py_ssize_t d) noexcept nogil:
    """An upper bound of the exact norm ||new - old||."""
    cdef double acc = 0.0
    cdef double t
    cdef Py_ssize_t q
    for q in range(d):
        t = new[q] - old[q]
        acc = acc + t * t
    if acc == 0.0:
        return 0.0
    return sqrt(acc) * (1.0 + (2.0 * <double>d + 20.0) * HKC_U) + 1e-300


cdef inline bint eng_bound_ok(const Eng* E, const St* s, Py_ssize_t i, Py_ssize_t a, double w,
                              double fa, double rfac, double* L_out,
                              double* U_out) noexcept nogil:
    """True if the bounds prove that point i (cluster a, removal factor fa
    > 0) is certainly stable: every cost_lo_j >= stay_hi * max(1, rfac)
    (then the full test keeps it and does not flag it undecided).  Only
    from normal products (t1^2, t2^2, CL >= 2^-1022) and factors >= 2^-1000,
    whose relative errors the slack covers, also the full test's absolute
    terms (DESIGN.md 3.1): underflowed values prove nothing here."""
    cdef int64_t c = E.ps[i].cref
    cdef double L, U, q, fmin, p1, t1, t2, p2, CL, SH, rfa
    if c < 0 or c < E.ck_next - E.T:
        return False
    L = E.ps[i].lb - E.ckM[c % E.T]
    if not (L > 0.0) or not (E.rfmax < 1.0) or not (E.wmin > 0.0):
        return False
    t1 = (L * (1.0 - E.gp) - E.sqtiny) * s.glo - E.rhomax
    if not (t1 > 0.0):
        return False
    q = E.wmin / (E.wmin + w)
    fmin = w * q * (1.0 - 4.0 * HKC_U)
    p1 = fmin * (1.0 - E.rfmax)
    CL = p1 * (t1 * t1)
    if not (q >= HKC_P1000 and p1 >= HKC_P1000 and t1 >= HKC_P511 and CL >= HKC_P1022):
        return False
    U = E.ps[i].ub + _up(E.P[a] - E.ps[i].pref)
    rfa = rf_removal(s, a, w)
    t2 = (U * (1.0 + E.gp) + E.sqtiny) * s.ghi + s.rho[a] * (1.0 + 4.0 * HKC_U)
    p2 = fa * (1.0 + rfa)
    if not (p2 >= HKC_P1000 and t2 >= HKC_P511):
        return False
    SH = p2 * (t2 * t2)
    if rfac > 1.0:
        SH = SH * rfac
    if not (CL * (1.0 - E.bslack) > SH * (1.0 + E.bslack)):
        return False
    L_out[0] = L
    U_out[0] = U
    return True


cdef inline void eng_rebase(Eng* E, Py_ssize_t i, Py_ssize_t a) noexcept nogil:
    """Re-reference valid bounds to the newest checkpoint (O(1))."""
    cdef int64_t c = E.ps[i].cref
    if c < 0:
        return
    if c < E.ck_next - E.T:
        E.ps[i].cref = -1
        return
    E.ps[i].lb = E.ps[i].lb - E.ckM[c % E.T]
    E.ps[i].ub = E.ps[i].ub + _up(E.P[a] - E.ps[i].pref)
    E.ps[i].pref = E.P[a]
    E.ps[i].cref = E.ck_next - 1


cdef inline void eng_set_bounds(Eng* E, Py_ssize_t i, Py_ssize_t a, double da,
                                double dmo) noexcept nogil:
    """Bounds from a full evaluation: computed distance da to the own
    centroid, dmo = smallest (lower bound of a) computed distance to another."""
    cdef double r
    E.ps[i].ub = (sqrt(da) + E.sqtiny) * (1.0 + E.gp) * (1.0 + 4.0 * HKC_U)
    r = sqrt(dmo) - E.sqtiny
    # an overflowed distance (inf) bounds nothing: the centroids can move
    E.ps[i].lb = r * (1.0 - E.gp) * (1.0 - 4.0 * HKC_U) if (r > 0.0 and r < INF) else 0.0
    E.ps[i].pref = E.P[a]
    E.ps[i].cref = E.ck_next - 1


cdef void eng_free(Eng* E) noexcept nogil:
    free(E.ps_raw)
    free(E.mod)
    free(E.prv)
    free(E.nxt)
    free(E.scratch)
    free(E.oldC)
    free(E.oldW)
    free(E.oldcnt)
    free(E.touched)
    free(E.tlist)
    free(E.Db)
    free(E.outs)
    free(E.P)
    free(E.ckD)
    free(E.ckM)
    free(E.tmpc)
    free(E.C0)
    free(E.bdrift)
    free(E.costlo)
    free(E.costhi)
    memset(E, 0, sizeof(Eng))


cdef inline void eng_mark(Eng* E, Py_ssize_t j) noexcept nogil:
    """Cluster j changed at the current clock: move it to the front."""
    cdef int32_t p, q
    E.mod[j] = E.clock
    E.last_mod = E.clock
    if E.head == j:
        return
    p = E.prv[j]
    q = E.nxt[j]
    if p >= 0:
        E.nxt[p] = q
    if q >= 0:
        E.prv[q] = p
    E.prv[j] = -1
    E.nxt[j] = E.head
    if E.head >= 0:
        E.prv[E.head] = <int32_t>j
    E.head = <int32_t>j


cdef bint eng_recompute(Eng* E, St* s, const floating* X) noexcept nogil:
    """Recompute the statistics; clusters whose centroid, weight or count
    changed in any bit count as changed.  Returns True if any did."""
    cdef Py_ssize_t j
    cdef Py_ssize_t k = s.k
    cdef Py_ssize_t d = s.d
    cdef bint any_ = False
    cdef bint ch
    memcpy(E.oldC, s.C, k * d * sizeof(double))
    memcpy(E.oldW, s.W, k * sizeof(double))
    memcpy(E.oldcnt, s.cnt, k * sizeof(int64_t))
    st_recompute(s, X)
    for j in range(k):
        ch = (E.oldW[j] != s.W[j] or E.oldcnt[j] != s.cnt[j]
              or memcmp(E.oldC + j * d, s.C + j * d, d * sizeof(double)) != 0)
        if ch:
            if not any_:
                E.clock += 1
                any_ = True
            eng_mark(E, j)
            eng_drift(E, k, j, _shift(E.oldC + j * d, s.C + j * d, d))
    eng_globals(E, s)
    return any_


cdef inline void eng_apply_move(Eng* E, St* s, const floating* X, Py_ssize_t i,
                                Py_ssize_t a, Py_ssize_t b) noexcept nogil:
    cdef Py_ssize_t d = s.d
    memcpy(E.tmpc, s.C + a * d, d * sizeof(double))
    memcpy(E.tmpc + d, s.C + b * d, d * sizeof(double))
    st_move(s, X, i, a, b)
    E.clock += 1
    eng_mark(E, a)
    eng_mark(E, b)
    eng_drift(E, s.k, a, _shift(E.tmpc, s.C + a * d, d))
    eng_drift(E, s.k, b, _shift(E.tmpc + d, s.C + b * d, d))
    eng_globals_after(E, s, a)
    eng_globals_after(E, s, b)


cdef inline void eng_refresh(Eng* E, St* s, Py_ssize_t j) noexcept nogil:
    """st_refresh of cluster j (after st_move_sums) with drift bookkeeping."""
    cdef Py_ssize_t d = s.d
    memcpy(E.tmpc, s.C + j * d, d * sizeof(double))
    st_refresh(s, j)
    eng_drift(E, s.k, j, _shift(E.tmpc, s.C + j * d, d))
    eng_globals_after(E, s, j)


cdef int _cmp_i32(const void* p, const void* q) noexcept nogil:
    cdef int32_t a = (<const int32_t*>p)[0]
    cdef int32_t b = (<const int32_t*>q)[0]
    return (a > b) - (a < b)


cdef inline int eng_status(const Eng* E, const St* s, Py_ssize_t i, Py_ssize_t a) noexcept nogil:
    """0: skip (certainly stays, nothing changed), 1: partial evaluation
    possible (own cluster unchanged; candidates changed), 2: full."""
    cdef int64_t e = E.ps[i].ev
    if e >= 0 and E.ps[i].und == 0 and E.mod[a] <= e:
        if E.last_mod <= e:
            return 0
        return 1
    return 2


cdef inline bint eng_quick(const Eng* E, const St* s, const floating* X, Py_ssize_t i,
                           double rfac, int32_t* buf, const double* Db,
                           const uint8_t* touched, Out* o) noexcept nogil:
    """The O(1) outcomes of ``eng_eval`` (sole member, live set, bounds) and
    the partial evaluation; False if point i needs a full evaluation (``o``
    then holds no outcome yet)."""
    cdef Py_ssize_t a = s.labels[i]
    cdef double w = _wt(s, i)
    cdef double fa = removal_factor(s, a, w)
    cdef Py_ssize_t k = s.k
    cdef int st
    cdef int64_t e
    cdef int32_t j
    cdef Py_ssize_t nch
    cdef Verdict v
    cdef double L, U
    o.to = <int32_t>a
    o.a = <int32_t>a
    o.und = 0
    o.row = 0
    o.delta = 0.0
    if fa == 0.0:
        o.kind = OUT_SINGLE
        return True
    st = eng_status(E, s, i, a)
    if st == 0:
        o.kind = OUT_LIVE
        return True
    if eng_bound_ok(E, s, i, a, w, fa, rfac, &L, &U):
        o.kind = OUT_BOUND
        o.x1 = L
        o.x2 = U
        return True
    if st == 1:
        e = E.ps[i].ev
        nch = 0
        j = E.head
        while j >= 0 and E.mod[j] > e:
            nch += 1
            j = E.nxt[j]
        if 16 * nch < k:
            nch = 0
            j = E.head
            while j >= 0 and E.mod[j] > e:
                buf[nch] = j
                nch += 1
                j = E.nxt[j]
            if nch > 1:
                qsort(buf, nch, sizeof(int32_t), _cmp_i32)
            v = transfer_test(s, X + i * s.d, a, w, fa, rf_removal(s, a, w), E.ps[i].da, rfac,
                              Db, touched, buf, nch)
            o.kind = OUT_PARTIAL
            o.to = v.to
            o.und = v.und
            o.delta = 0.0 if v.to == a else v.best - fa * E.ps[i].da
            return True
    return False


cdef void eng_eval(const Eng* E, const St* s, const floating* X, Py_ssize_t i, double rfac,
                   int32_t* buf, const double* Db, const uint8_t* touched,
                   double* rowbuf, Out* o) noexcept nogil:
    """Rigorous decision for point i against the current state, without any
    side effect (thread-safe while the state is not modified): the outcome,
    the bookkeeping to apply and the counters go to ``o`` (``eng_commit``).
    Skipped / partially evaluated points are exactly those whose full
    evaluation would recompute bitwise identical costs for every candidate
    that could matter, so the decision equals ``decide_exact``.  ``rowbuf``
    (optional): a full evaluation first computes the point's distances to all
    k centroids into it and evaluates from that row (bit-identical values)."""
    if eng_quick(E, s, X, i, rfac, buf, Db, touched, o):
        return
    cdef Py_ssize_t a = s.labels[i]
    cdef double w = _wt(s, i)
    cdef double fa = removal_factor(s, a, w)
    cdef Py_ssize_t k = s.k
    cdef Py_ssize_t d = s.d
    cdef Py_ssize_t q
    cdef Verdict v
    cdef double da
    cdef double dmo = INF
    cdef double dmo2 = INF
    cdef Py_ssize_t jmo = -1
    cdef const floating* xi = X + i * d
    if Db == NULL and rowbuf != NULL:
        for q in range(k):
            rowbuf[q] = _dist(xi, s.mu, s.C + q * d, d, INF)
        Db = rowbuf
        touched = E.touched     # all zero while the block's row is valid
        o.row = 1
    if Db != NULL and touched[a] == 0:
        da = Db[a]
    else:
        da = _dist(xi, s.mu, s.C + a * d, d, INF)
    v = transfer_test(s, xi, a, w, fa, rf_removal(s, a, w), da, rfac, Db, touched, NULL, 0,
                      &dmo, &dmo2, &jmo)
    o.kind = OUT_FULL
    o.to = v.to
    o.und = v.und
    o.x1 = da
    if v.to == a:
        o.bt = <int32_t>a
        o.x2 = da
        o.x3 = dmo
    else:
        # bounds for the new cluster (against the pre-move centroids; the
        # move's own drift is added to the checkpoints by the caller)
        o.bt = v.to
        o.x2 = v.dto
        o.x3 = _dmin(da, dmo2 if jmo == v.to else dmo)
    o.delta = 0.0 if v.to == a else v.best - fa * da


cdef inline void eng_count(Eng* E, const Out* o) noexcept nogil:
    cdef uint8_t kd = o.kind
    if kd == OUT_LIVE:
        E.n_skip_live += 1
    elif kd == OUT_BOUND:
        E.n_skip_bound += 1
    elif kd == OUT_PARTIAL or kd == OUT_FULL:
        if kd == OUT_PARTIAL:
            E.n_partial += 1
        else:
            E.n_full += 1
        if o.und:
            E.n_und += 1


cdef inline int eng_commit(Eng* E, Py_ssize_t i, Py_ssize_t a, const Out* o,
                           bint count) noexcept nogil:
    """Apply the bookkeeping of an evaluation (made against the current
    state; per-point writes only) and, if ``count``, count it.  Returns the
    decision."""
    cdef uint8_t kd = o.kind
    if count:
        eng_count(E, o)
    if kd == OUT_SINGLE:
        return <int>a
    if kd == OUT_LIVE:
        eng_rebase(E, i, a)
        return <int>a
    if kd == OUT_BOUND:
        E.ps[i].lb = o.x1
        E.ps[i].ub = o.x2
        E.ps[i].pref = E.P[a]
        E.ps[i].cref = E.ck_next - 1
        return <int>a
    E.ps[i].ev = E.clock
    E.ps[i].und = o.und
    if kd == OUT_PARTIAL:
        if o.to == a:
            eng_rebase(E, i, a)
        else:
            E.ps[i].cref = -1      # moves: distances to unchanged clusters unknown
        return o.to
    E.ps[i].da = o.x1
    eng_set_bounds(E, i, o.bt, o.x2, o.x3)
    return o.to


cdef inline int eng_decide(Eng* E, St* s, const floating* X, Py_ssize_t i, double rfac,
                           double* delta, int32_t* buf, const double* Db,
                           const uint8_t* touched) noexcept nogil:
    """Rigorous decision for point i (eng_eval + eng_commit; thread-safe for
    distinct i while the cluster statistics are not modified and E.count is
    off)."""
    cdef Out o
    eng_eval(E, s, X, i, rfac, buf, Db, touched, NULL, &o)
    if delta != NULL:
        delta[0] = o.delta
    return eng_commit(E, i, s.labels[i], &o, E.count)


cdef int64_t pointwise_range(Eng* E, St* s, const floating* X, const int64_t* ord,
                             Py_ssize_t p0, Py_ssize_t p1, double rfac,
                             double* sse) noexcept nogil:
    """Visits p0 .. p1-1 of a sequential epoch, one point at a time."""
    cdef Py_ssize_t p, i, a, b
    cdef int64_t moves = 0
    cdef double delta
    for p in range(p0, p1):
        if p + 8 < p1:
            HKC_PREFETCH(&E.ps[ord[p + 8]])
            HKC_PREFETCH(&s.labels[ord[p + 8]])
        i = ord[p]
        a = s.labels[i]
        delta = 0.0
        b = eng_decide(E, s, X, i, rfac, &delta, E.scratch, NULL, NULL)
        if b != a:
            eng_apply_move(E, s, X, i, a, b)
            sse[0] = sse[0] + delta
            moves += 1
        eng_tick(E, s.k, 1)
    return moves
