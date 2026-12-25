# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
# _core.pyx part: Greedy k-means++ in one parallel region.

# ===========================================================================
# greedy k-means++
# ===========================================================================
cdef inline double _kpp_val(int which, const double* w, const double* closest,
                            Py_ssize_t i) noexcept nogil:
    cdef double wi = w[i] if w != NULL else 1.0
    if which == 0:
        return wi
    return wi * closest[i]


cdef Py_ssize_t _kpp_sample(hkc_rng* rng, int which, const double* w, const double* closest,
                            Py_ssize_t n, double total, const double* part,
                            Py_ssize_t nch) noexcept nogil:
    """An index drawn with probability proportional to val(i) >= 0, using the
    fixed-chunk partial sums of the same function."""
    cdef double r = hkc_rng_uniform(rng) * total
    cdef double acc = 0.0
    cdef double v
    cdef Py_ssize_t c = 0
    cdef Py_ssize_t i
    cdef Py_ssize_t lastpos = -1
    while c < nch - 1:
        if acc + part[c] > r:
            break
        acc = acc + part[c]
        c += 1
    for i in range(c * RCH, n):
        v = _kpp_val(which, w, closest, i)
        if v > 0.0:
            lastpos = i
            acc = acc + v
            if acc > r:
                return i
    if lastpos >= 0:
        return lastpos       # rounding at the very end
    i = n - 1
    while i >= 0:
        if _kpp_val(which, w, closest, i) > 0.0:
            return i
        i -= 1
    return 0


cdef enum:
    KPP_INIT = 1         # closest = distance to the first centre; chunk potentials
    KPP_CAND = 2         # distances to the L candidates; chunk potentials per candidate
    KPP_UPD = 3          # closest = min(closest, chosen candidate); chunk potentials


cdef struct KJob:
    hkc_team team
    int kind
    Py_ssize_t n, d, nch
    int L, bt
    const double* w
    const double* mu
    const double* centers     # KPP_INIT: the first centre
    const double* cand_rows
    double* closest
    double* cd_buf
    double* cpart
    double* part_p


cdef void _kjob_chunk(KJob* J, const floating* X, int64_t ch) noexcept nogil:
    cdef Py_ssize_t i, e
    cdef double acc = 0.0
    cdef Py_ssize_t n = J.n
    cdef Py_ssize_t d = J.d
    e = ch * RCH + RCH
    if e > n:
        e = n
    if J.kind == KPP_CAND:
        _kpp_chunk(X, n, d, J.w, J.mu, ch, J.L, J.cand_rows, J.closest, J.cd_buf, J.cpart)
        return
    if J.kind == KPP_INIT:
        for i in range(ch * RCH, e):
            J.closest[i] = _dist(X + i * d, J.mu, J.centers, d, INF)
    else:
        for i in range(ch * RCH, e):
            J.closest[i] = _dmin(J.closest[i], J.cd_buf[i * J.L + J.bt])
    for i in range(ch * RCH, e):
        acc = acc + _kpp_val(1, J.w, J.closest, i)
    J.part_p[ch] = acc


cdef double _kjob_run(KJob* J, const floating* X, bint team) noexcept nogil:
    """Master: run the job over all fixed chunks; returns the potential
    (chunk sums added in chunk order) for KPP_INIT / KPP_UPD."""
    cdef int64_t ch
    cdef double tot = 0.0
    if team:
        hkc_team_publish(&J.team, J.nch)
        while hkc_team_claim(&J.team, &ch) == 1:
            _kjob_chunk(J, X, ch)
            hkc_team_done(&J.team)
        hkc_team_wait(&J.team)
    else:
        for ch in range(J.nch):
            _kjob_chunk(J, X, ch)
    if J.kind != KPP_CAND:
        for ch in range(J.nch):
            tot = tot + J.part_p[ch]
    return tot


cdef int _kpp_master(KJob* J, const floating* X, Py_ssize_t k, uint64_t seed, double* centers,
                     int64_t* indices, double* part_w, int64_t* cands,
                     bint team) noexcept nogil:
    cdef Py_ssize_t n = J.n
    cdef Py_ssize_t d = J.d
    cdef Py_ssize_t nch = J.nch
    cdef int L = J.L
    cdef const double* w = J.w
    cdef const double* mu = J.mu
    cdef hkc_rng rng
    cdef Py_ssize_t i, q, c, t, ch, first, best, bt
    cdef double wtot, pot, best_pot, pt
    hkc_rng_seed(&rng, seed)
    wtot = 0.0
    for ch in range(nch):           # sum of the weights, fixed chunks
        pt = 0.0
        for i in range(ch * RCH, n if ch * RCH + RCH > n else ch * RCH + RCH):
            pt = pt + _kpp_val(0, w, J.closest, i)
        part_w[ch] = pt
    for ch in range(nch):
        wtot = wtot + part_w[ch]
    first = _kpp_sample(&rng, 0, w, J.closest, n, wtot, part_w, nch)
    indices[0] = first
    for q in range(d):
        centers[q] = _ldx(X + first * d, mu, q)
    J.kind = KPP_INIT
    J.centers = centers
    pot = _kjob_run(J, X, team)
    for c in range(1, k):
        for t in range(L):
            if pot > 0.0:
                cands[t] = _kpp_sample(&rng, 1, w, J.closest, n, pot, J.part_p, nch)
            else:   # all mass on existing centres: duplicates
                cands[t] = _kpp_sample(&rng, 0, w, J.closest, n, wtot, part_w, nch)
        for t in range(L):
            for q in range(d):
                (<double*>J.cand_rows)[t * d + q] = _ldx(X + cands[t] * d, mu, q)
        J.kind = KPP_CAND
        _kjob_run(J, X, team)
        bt = 0
        best_pot = INF
        for t in range(L):
            pt = 0.0
            for ch in range(nch):
                pt = pt + J.cpart[ch * L + t]
            if pt < best_pot:
                best_pot = pt
                bt = t
        best = cands[bt]
        indices[c] = best
        for q in range(d):
            centers[c * d + q] = _ldx(X + best * d, mu, q)
        J.kind = KPP_UPD
        J.bt = <int>bt
        pot = _kjob_run(J, X, team)
    return 0


cdef void _kpp_team(KJob* J, const floating* X, Py_ssize_t k, uint64_t seed, double* centers,
                    int64_t* indices, double* part_w, int64_t* cands, int tid) noexcept nogil:
    cdef int64_t ch
    cdef unsigned bo = 0
    if tid == 0:
        _kpp_master(J, X, k, seed, centers, indices, part_w, cands, True)
        hkc_team_stop(&J.team)
        return
    while _team_next(&J.team, &ch, &bo):
        _kjob_chunk(J, X, ch)
        hkc_team_done(&J.team)


cdef struct KCtx:
    KJob* J
    const void* X
    Py_ssize_t k
    uint64_t seed
    double* centers
    int64_t* indices
    double* part_w
    int64_t* cands


cdef void _kpp_region_d(void* a, int tid, int nt) noexcept nogil:
    cdef KCtx* c = <KCtx*>a
    _kpp_team(c.J, <const double*>c.X, c.k, c.seed, c.centers, c.indices, c.part_w, c.cands,
              tid)


cdef void _kpp_region_f(void* a, int tid, int nt) noexcept nogil:
    cdef KCtx* c = <KCtx*>a
    _kpp_team(c.J, <const float*>c.X, c.k, c.seed, c.centers, c.indices, c.part_w, c.cands,
              tid)


cdef int _kmeanspp(const floating* X, Py_ssize_t n, Py_ssize_t d, const double* w,
                   const double* mu, Py_ssize_t k, uint64_t seed, int L, int nthreads,
                   double* centers, int64_t* indices) noexcept nogil:
    """Greedy k-means++ (fixed-chunk sampling and reductions), in one
    parallel region: the master draws, the team computes the chunk work."""
    cdef Py_ssize_t nch = (n + RCH - 1) // RCH
    cdef KJob J
    cdef KCtx kc
    cdef double* part_w = <double*>calloc(nch + 1, sizeof(double))
    cdef int64_t* cands = <int64_t*>calloc(L + 1, sizeof(int64_t))
    memset(&J, 0, sizeof(KJob))
    hkc_team_init(&J.team)
    J.n = n
    J.d = d
    J.nch = nch
    J.L = L
    J.w = w
    J.mu = mu
    J.part_p = <double*>calloc(nch + 1, sizeof(double))
    J.closest = <double*>calloc(n + 1, sizeof(double))
    J.cand_rows = <double*>calloc(L * d + 1, sizeof(double))
    J.cd_buf = <double*>calloc(n * L + 1, sizeof(double))
    J.cpart = <double*>calloc(nch * L + 1, sizeof(double))
    cdef int ok = (part_w != NULL and J.part_p != NULL and J.closest != NULL and cands != NULL
                   and J.cand_rows != NULL and J.cd_buf != NULL and J.cpart != NULL)
    if ok:
        if nthreads > 1 and n * d * L >= 200000:
            _region(nthreads)
            kc.J = &J
            kc.X = <const void*>X
            kc.k = k
            kc.seed = seed
            kc.centers = centers
            kc.indices = indices
            kc.part_w = part_w
            kc.cands = cands
            if floating is double:
                hkc_parallel(nthreads, _kpp_region_d, &kc)
            else:
                hkc_parallel(nthreads, _kpp_region_f, &kc)
        else:
            _kpp_master(&J, X, k, seed, centers, indices, part_w, cands, False)
    free(part_w)
    free(J.part_p)
    free(J.closest)
    free(cands)
    free(<void*>J.cand_rows)
    free(J.cd_buf)
    free(J.cpart)
    return 0 if ok else -1


cdef inline void _kpp_chunk(const floating* X, Py_ssize_t n, Py_ssize_t d, const double* w,
                            const double* mu, Py_ssize_t ch, int L, const double* cand_rows,
                            const double* closest, double* cd_buf,
                            double* cpart) noexcept nogil:
    """Distances of the points of one fixed chunk to the L candidates and the
    chunk's partial potentials (in index order)."""
    cdef double acc[64]
    cdef double* accp = acc
    cdef double* heap = NULL
    cdef Py_ssize_t i, t, e
    cdef double dv, wi
    cdef const floating* xi
    if L > 64:
        heap = <double*>malloc(L * sizeof(double))
        accp = heap
    for t in range(L):
        accp[t] = 0.0
    e = ch * RCH + RCH
    if e > n:
        e = n
    for i in range(ch * RCH, e):
        xi = X + i * d
        wi = w[i] if w != NULL else 1.0
        for t in range(L):
            dv = _dist(xi, mu, cand_rows + t * d, d, INF)
            cd_buf[i * L + t] = dv
            accp[t] = accp[t] + wi * _dmin(closest[i], dv)
    for t in range(L):
        cpart[ch * L + t] = accp[t]
    free(heap)


def kmeans_plusplus(X, w, int k, seed, n_local_trials, n_threads, mu=None):
    """Greedy k-means++ (``n_local_trials`` candidates per centre), thread-count
    invariant.  Returns ``(centers (k, d) float64, indices (k,) int64)``."""
    X = _data(X, "kmeans_plusplus")
    w = _vec64(w, "kmeans_plusplus")
    mu = _problem_mu(X, w, k, _vec64(mu, "kmeans_plusplus"))
    if X.shape[0] < 1:
        raise ValueError("empty data")
    if X.dtype == np.float64:
        return _kpp_typed[double](X, w, k, int(seed), max(1, _cint(n_local_trials, "n_local_trials")),
                                  _threads(n_threads), None)
    return _kpp_typed[float](X, w, k, int(seed), max(1, _cint(n_local_trials, "n_local_trials")),
                                 _threads(n_threads), mu)


cdef object _kpp_typed(const floating[:, ::1] Xv, object w, Py_ssize_t k, uint64_t seed, int L,
                       int nthreads, object mu):
    cdef Py_ssize_t n = Xv.shape[0]
    cdef Py_ssize_t d = Xv.shape[1]
    cdef const double[::1] wv
    cdef const double[::1] muv
    cdef const double* wp = NULL
    cdef const double* mp = NULL
    cdef int r
    centers = np.zeros((k, d), dtype=np.float64)
    idx = np.zeros(k, dtype=np.int64)
    cdef double[:, ::1] cv = centers
    cdef int64_t[::1] iv = idx
    if w is not None:
        wv = w
        wp = &wv[0]
    if floating is float:
        muv = mu
        mp = &muv[0]
    with nogil:
        r = _kmeanspp(&Xv[0, 0], n, d, wp, mp, k, seed, L, nthreads, &cv[0, 0], &iv[0])
    if r != 0:
        raise MemoryError()
    return centers, idx
