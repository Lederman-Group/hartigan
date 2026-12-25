# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
# _core.pyx part: The GEMM screen of hogwild (hogwild_engine="gemm").
# The points of a pass that need a full evaluation (and every point of a
# certificate) are screened in blocks of R rows: one BLAS GEMM of the
# expansion v_ij = ||x_i||^2 + ||c_j||^2 - 2 x_i.c_j in float32, a float64
# GEMM for the rows with many survivors.  A rigorous bound on the screen's
# error removes only clusters whose computed distance reaches transfer_test's
# abandoning bound (they can neither win nor leave the point undecided); the
# others go to transfer_test as its candidates.  Hence the decisions equal
# decide_exact's (DESIGN.md §2.5, "The gemm engine").

ctypedef void (*sgemm_t)(char*, char*, int*, int*, int*, float*, float*, int*, float*, int*,
                         float*, float*, int*) noexcept nogil
ctypedef void (*dgemm_t)(char*, char*, int*, int*, int*, double*, double*, int*, double*, int*,
                         double*, double*, int*) noexcept nogil
cdef sgemm_t _sgemm = NULL
cdef dgemm_t _dgemm = NULL
cdef double U32 = ldexp(1.0, -24)      # unit roundoff of float32
cdef double P20 = ldexp(1.0, -20)
cdef double P40 = ldexp(1.0, -40)
cdef double TINY32 = ldexp(1.0, -149)  # smallest float32 subnormal
cdef double P126 = ldexp(1.0, -126)    # smallest normal float32
cdef double P1022 = ldexp(1.0, -1022)  # smallest normal float64
cdef double P1072 = ldexp(1.0, -1072)  # 4 x TINY64
cdef double TINY64 = ldexp(1.0, -1074)  # smallest float64 subnormal
cdef double P900 = ldexp(1.0, -900)    # weights below: the point / cluster is never removed


cdef int _bind_blas() except -1:
    """SciPy's BLAS sgemm / dgemm (scipy.linalg.cython_blas), on first use."""
    global _sgemm, _dgemm
    if _dgemm == NULL:
        try:
            from scipy.linalg.cython_blas import __pyx_capi__ as api
            s, d = api["sgemm"], api["dgemm"]
        except (ImportError, AttributeError, KeyError) as e:
            raise ImportError("hogwild_engine='gemm' needs SciPy's BLAS: sgemm and dgemm of "
                              "scipy.linalg.cython_blas were not found") from e
        _sgemm = <sgemm_t>PyCapsule_GetPointer(s, PyCapsule_GetName(s))
        _dgemm = <dgemm_t>PyCapsule_GetPointer(d, PyCapsule_GetName(d))
    return 0


cdef struct Gemm:
    Py_ssize_t R          # rows per block
    Py_ssize_t cap        # a float32 row with more survivors goes to the float64 GEMM
    double sigma          # power of two with sigma |x~| < 1 and sigma |c| < 1
    float* W              # k x d: fl32(sigma c_j)
    double* t32           # ||W_j||^2
    double* t64           # ||c_j||^2
    double* beta          # abandoning bound of j <= SHr beta_j + gam_j (SHr: per row)
    double* gam           # (beta_j = inf: never removed)
    double rw32           # >= max_j ||W_j||
    double rw64           # >= max_j ||c_j||
    double tm32           # max_j t32_j
    double tm64           # max_j t64_j
    double betamax        # max_j of the finite beta_j / gam_j: rows with
    double gammax         # SHr betamax + gammax > 2^1023 keep every cluster
    # per thread: R rows each
    double* rows          # R x d: float32 rows, then the float64 rows of the second GEMM
    double* G             # R x k products
    double* rs            # R x 3: own distance, SHr, squared norm of the screened row
    int64_t* ids          # points of the block
    int64_t* pos          # their positions in the job's chunk
    int64_t* tier         # the block's rows that go to the float64 GEMM
    uint8_t* f            # k candidate flags of a row
    Out* outs
    uint8_t* keep         # testing (gemm_screen): n x k candidate flags, else NULL


cdef int gemm_alloc(Gemm* G, const St* s, int nthreads) noexcept nogil:
    cdef Py_ssize_t d = s.d
    cdef Py_ssize_t k = s.k
    cdef Py_ssize_t R = (1 << 21) // (d + k)   # ~16 MiB of rows and products per thread
    memset(G, 0, sizeof(Gemm))
    G.R = 16 if R < 16 else (256 if R > 256 else R)
    G.cap = 8 + k // 8
    R = G.R * nthreads
    G.W = <float*>malloc(k * d * sizeof(float))
    G.t32 = <double*>malloc(4 * k * sizeof(double))
    G.rows = <double*>malloc(R * d * sizeof(double))
    G.G = <double*>malloc(R * k * sizeof(double))
    G.rs = <double*>malloc(3 * R * sizeof(double))
    G.ids = <int64_t*>malloc(3 * R * sizeof(int64_t))
    G.outs = <Out*>malloc(R * sizeof(Out))
    G.f = <uint8_t*>malloc(nthreads * k)
    if (G.W == NULL or G.t32 == NULL or G.rows == NULL or G.G == NULL or G.rs == NULL
            or G.ids == NULL or G.outs == NULL or G.f == NULL):
        return -1
    G.t64 = G.t32 + k
    G.beta = G.t64 + k
    G.gam = G.beta + k
    G.pos = G.ids + R
    G.tier = G.pos + R
    return 0


cdef void gemm_free(Gemm* G) noexcept nogil:
    free(G.W)
    free(G.t32)
    free(G.rows)
    free(G.G)
    free(G.rs)
    free(G.ids)
    free(G.outs)
    free(G.f)
    memset(G, 0, sizeof(Gemm))


cdef inline double _gamma(double m, double u) noexcept nogil:
    """Higham's gamma_m (inf when m u >= 1/2)."""
    return m * u / (1.0 - m * u) if m * u < 0.5 else INF


cdef void gemm_prepare(Gemm* G, const St* s) noexcept nogil:
    """Screen operands and column constants of the current (frozen) state."""
    cdef Py_ssize_t d = s.d
    cdef Py_ssize_t k = s.k
    cdef Py_ssize_t j, q
    cdef double M = _dmax(s.Xm, hkc_absmax(s.C, k * d))
    cdef double c, t32, t64
    cdef double up = 1.0 + (<double>d + 4.0) * HKC_U
    cdef float v
    cdef int ex
    frexp(M, &ex)
    # sigma M < 1, with sigma in [2^-511, 2^511] (sigma^2 a normal number);
    # outside, the float32 rows underflow (ef covers it) or overflow (inf:
    # nothing is removed)
    G.sigma = ldexp(1.0, min(max(-ex, -511), 511)) if (M > 0.0 and M < INF) else 1.0
    G.tm32 = 0.0
    G.tm64 = 0.0
    G.betamax = 0.0
    G.gammax = 0.0
    for j in range(k):
        t32 = 0.0
        t64 = 0.0
        for q in range(d):
            c = s.C[j * d + q]
            v = <float>(c * G.sigma)
            G.W[j * d + q] = v
            t32 = t32 + <double>v * v
            t64 = t64 + c * c
        G.t32[j] = t32
        G.t64[j] = t64
        G.tm32 = _dmax(G.tm32, t32)
        G.tm64 = _dmax(G.tm64, t64)
        # transfer_test's abandon_bound: fl(SH abq_j) + abc_j + 2^-1071, or with
        # weights (fl(SH kAbandon) + 2^-1072) / (f (1 - rfi_j) - af) + abc_j + 2^-1072,
        # f >= w W_j / (W_j + wmax) (1 - 3u), af / f <= 2^-49 here; tiny + P1072
        # (>= 36 x 2^-1074) covers the absolute terms and the subnormal roundings
        # (relative ones: the 2^-40 margins)
        G.gam[j] = (s.abc[j] + s.tiny) + P1072
        if s.cnt[j] <= 0:
            G.beta[j] = INF
        elif not s.weighted:
            G.beta[j] = s.abq[j]
        elif s.rfi[j] < 1.0 and s.W[j] >= P900:
            G.beta[j] = s.kAbandon * ((s.W[j] + s.wmax) / s.W[j]) / (1.0 - s.rfi[j]) * (1.0 + P40)
        else:
            G.beta[j] = INF
        if G.beta[j] < INF:
            G.betamax = _dmax(G.betamax, G.beta[j])
            G.gammax = _dmax(G.gammax, G.gam[j])
    G.rw32 = sqrt(G.tm32) * up
    G.rw64 = sqrt(G.tm64) * up


cdef inline Py_ssize_t _gemm_scan(const floating* g, const double* t, const Gemm* G,
                                  Py_ssize_t k, Py_ssize_t a, double q, double c1, double kap,
                                  double SHr, uint8_t* f, int32_t* cand,
                                  double* vmin) noexcept nogil:
    """The candidates of one screened row (increasing index): every cluster
    j != a whose screen value v_j = q + t_j - 2 g_j is below the threshold
    c1 + kap (SHr beta_j + gam_j); vmin: min_j max(v_j, 0) of the others."""
    cdef int64_t m, m2
    cdef uint64_t word
    cdef Py_ssize_t j = 0
    cdef Py_ssize_t nc = 0
    if floating is float:
        m = hkc_screen_float(g, t, G.beta, G.gam, 0, a, q, c1, kap * SHr, kap, f)
        m2 = hkc_screen_float(g, t, G.beta, G.gam, a + 1, k, q, c1, kap * SHr, kap, f)
    else:
        m = hkc_screen_double(g, t, G.beta, G.gam, 0, a, q, c1, kap * SHr, kap, f)
        m2 = hkc_screen_double(g, t, G.beta, G.gam, a + 1, k, q, c1, kap * SHr, kap, f)
    f[a] = 0
    m = m2 if m2 < m else m
    memcpy(vmin, &m, sizeof(double))
    while j < k:           # mostly zero flags: 8 at a time
        if j + 8 <= k:
            memcpy(&word, f + j, 8)
            if word == 0:
                j += 8
                continue
        if f[j]:
            cand[nc] = <int32_t>j
            nc += 1
        j += 1
    return nc


cdef inline double _dist_lo(const St* s, double v, double err, double ef,
                            double sigma) noexcept nogil:
    """A lower bound of the computed distance D^_ij from a screen value
    v <= v_ij (error err, row and column rounding ef, scale sigma)."""
    cdef double r = sqrt(_dmax(v - err, 0.0)) * (1.0 - P40) - ef
    if not (r > 0.0):
        return 0.0
    r = r / sigma
    return _dmax((s.glo2 * (r * r) - s.tiny) * (1.0 - P40), 0.0)


cdef void _gemm_finish(const Gemm* G, const St* s, const floating* X, Py_ssize_t i, double da,
                       double rfac, const int32_t* cand, Py_ssize_t nc, double lo,
                       Out* o) noexcept nogil:
    """transfer_test of point i on its candidates: the outcome of a full
    evaluation, with the bounds of the exact engine from the candidates'
    distances and ``lo``, a lower bound of the removed clusters' distances."""
    cdef Py_ssize_t t
    cdef Py_ssize_t a = s.labels[i]
    cdef double w = _wt(s, i)
    cdef double fa = removal_factor(s, a, w)
    cdef double dmo = INF
    cdef double dmo2 = INF
    cdef Py_ssize_t jmo = -1
    cdef Verdict v = transfer_test(s, X + i * s.d, a, w, fa, rf_removal(s, a, w), da, rfac,
                                   NULL, NULL, cand, nc, &dmo, &dmo2, &jmo)
    if G.keep != NULL:
        for t in range(nc):
            G.keep[i * s.k + cand[t]] = 1
    o.kind = OUT_FULL
    o.to = v.to
    o.a = <int32_t>a
    o.und = v.und
    o.row = 0
    o.x1 = da
    if v.to == a:
        o.bt = <int32_t>a
        o.x2 = da
        o.x3 = _dmin(dmo, lo)
        o.delta = 0.0
    else:
        o.bt = v.to
        o.x2 = v.dto
        o.x3 = _dmin(_dmin(da, dmo2 if jmo == v.to else dmo), lo)
        o.delta = v.best - fa * da


cdef void gemm_block(const Gemm* G, const St* s, const floating* X, const int64_t* ids,
                     Py_ssize_t m, double rfac, int tid, int32_t* cand,
                     Out* outs) noexcept nogil:
    """Full evaluations of the m <= R points ids (removal factor > 0)."""
    cdef Py_ssize_t d = s.d
    cdef Py_ssize_t k = s.k
    cdef int dd = <int>d
    cdef int kk = <int>k
    cdef int mm = <int>m
    cdef double* rows = G.rows + tid * G.R * d
    cdef float* r32 = <float*>rows
    cdef double* g = G.G + tid * G.R * k
    cdef double* rs = G.rs + tid * G.R * 3
    cdef int64_t* tier = G.tier + tid * G.R
    cdef uint8_t* f = G.f + tid * k
    cdef Py_ssize_t r, q, t, i, a, nc, nt
    cdef double y, qq, w, err, ef, vmin
    cdef float one32 = 1.0
    cdef float zero32 = 0.0
    cdef double one = 1.0
    cdef double zero = 0.0
    cdef const floating* xi
    # screen error per row (squared norm qq): the float32 GEMM (Higham's
    # gamma_d with IEEE single precision, any summation order), the float64
    # norms and sums around it, underflow; ef bounds the rounding of the row
    # and of the centroids to float32 (relative U32, subnormal TINY32)
    cdef double up = 1.0 + (<double>d + 4.0) * HKC_U
    cdef double e32 = 2.0 * _gamma(<double>d, U32) * G.rw32 * up * (1.0 + HKC_P30)
    cdef double e64 = (_gamma(<double>d + 1.0, HKC_U) + 4.0 * HKC_U) * (1.0 + HKC_P30)
    cdef double kap = G.sigma * G.sigma * (1.0 + P20) * (1.0 + P40) / s.glo2
    if m == 0:
        return
    for r in range(m):
        i = ids[r]
        a = s.labels[i]
        w = _wt(s, i)
        xi = X + i * d
        rs[3 * r] = _dist(xi, s.mu, s.C + a * d, d, INF)
        rs[3 * r + 1] = cost_hi(s, removal_factor(s, a, w), rf_removal(s, a, w),
                                fac_abs(s, w), rs[3 * r], s.rho[a])
        if s.weighted:  # SH / w rounded up, + the subnormal rounding of fl(SH kAbandon) / w;
            # INF where transfer_test's numerator fl(SH kAbandon) + 2^-1072
            # overflows (abandon_bound: its bound is then infinite, whatever w)
            rs[3 * r + 1] = ((((rs[3 * r + 1] + P1072) / w) * (1.0 + P40) + 2.0 * TINY64)
                             if w >= P900 and rs[3 * r + 1] * s.kAbandon + P1072 < INF
                             else INF)
        # the screen removes j only where transfer_test's bound is finite
        # (an overflowed bound excludes nothing, DESIGN.md 3.1(d))
        if not (rs[3 * r + 1] * G.betamax + G.gammax <= HKC_P1023):
            rs[3 * r + 1] = INF
        qq = 0.0
        for q in range(d):
            r32[r * d + q] = <float>(_ldx(xi, s.mu, q) * G.sigma)
            qq = qq + <double>r32[r * d + q] * r32[r * d + q]
        rs[3 * r + 2] = qq
    _sgemm(b"T", b"N", &kk, &mm, &dd, &one32, G.W, &dd, r32, &dd, &zero32, <float*>g, &kk)
    # rows with few survivors are decided now, the others screened in float64
    nt = 0
    for r in range(m):
        i = ids[r]
        qq = rs[3 * r + 2]
        ef = U32 * (sqrt(qq) * up + G.rw32) * (1.0 + 4.0 * U32) + 2.0 * sqrt(<double>d) * TINY32
        err = e32 * sqrt(qq) + e64 * (qq + G.tm32) + 4.0 * <double>d * P126
        nc = _gemm_scan(<float*>g + r * k, G.t32, G, k, s.labels[i], qq,
                        err + (ef * ef) * (1.0 + 1.0 / P20) * (1.0 + P40), kap, rs[3 * r + 1],
                        f, cand, &vmin)
        if nc <= G.cap:
            _gemm_finish(G, s, X, i, rs[3 * r], rfac, cand, nc,
                         _dist_lo(s, vmin, err, ef, G.sigma), &outs[r])
        else:
            tier[nt] = r
            nt += 1
    if nt == 0:
        return
    for t in range(nt):
        xi = X + ids[tier[t]] * d
        qq = 0.0
        for q in range(d):
            y = _ldx(xi, s.mu, q)
            rows[t * d + q] = y
            qq = qq + y * y
        rs[3 * tier[t] + 2] = qq
    mm = <int>nt
    _dgemm(b"T", b"N", &kk, &mm, &dd, &one, s.C, &dd, rows, &dd, &zero, g, &kk)
    e32 = 2.0 * _gamma(<double>d, HKC_U) * G.rw64 * up * (1.0 + HKC_P30)
    kap = (1.0 + P40) / s.glo2
    for t in range(nt):
        r = tier[t]
        i = ids[r]
        qq = rs[3 * r + 2]
        err = e32 * sqrt(qq) + e64 * (qq + G.tm64) + 4.0 * <double>d * P1022
        nc = _gemm_scan(g + t * k, G.t64, G, k, s.labels[i], qq, err, kap, rs[3 * r + 1],
                        f, cand, &vmin)
        _gemm_finish(G, s, X, i, rs[3 * r], rfac, cand, nc, _dist_lo(s, vmin, err, 0.0, 1.0),
                     &outs[r])


cdef void gemm_decide(const Gemm* G, Eng* E, const St* s, const floating* X,
                      const int64_t* ids, Py_ssize_t m, double rfac, int tid, int32_t* newlab,
                      double* delta, int32_t* buf) noexcept nogil:
    """hogwild decisions of the m <= R points ids against the frozen state:
    the exact engine's O(1) and partial outcomes, the others screened."""
    cdef int64_t* full = G.ids + tid * G.R
    cdef int64_t* pos = G.pos + tid * G.R
    cdef Out* outs = G.outs + tid * G.R
    cdef Py_ssize_t p, nf = 0
    cdef Out o
    for p in range(m):
        if eng_quick(E, s, X, ids[p], rfac, buf, NULL, NULL, &o):
            newlab[p] = eng_commit(E, ids[p], o.a, &o, False)
            if delta != NULL:
                delta[p] = o.delta
        else:
            full[nf] = ids[p]
            pos[nf] = p
            nf += 1
    gemm_block(G, s, X, full, nf, rfac, tid, buf, outs)
    for p in range(nf):
        newlab[pos[p]] = eng_commit(E, full[p], outs[p].a, &outs[p], False)
        if delta != NULL:
            delta[pos[p]] = outs[p].delta


cdef void gemm_classify(const Gemm* G, const St* s, const floating* X, Py_ssize_t lo,
                        Py_ssize_t hi, double rfac, int tid, uint8_t* codes,
                        int32_t* buf) noexcept nogil:
    """classify's codes of the points lo .. hi-1 (hi - lo <= R)."""
    cdef int64_t* full = G.ids + tid * G.R
    cdef Out* outs = G.outs + tid * G.R
    cdef Py_ssize_t i, nf = 0
    for i in range(lo, hi):
        codes[i] = 0
        if removal_factor(s, s.labels[i], _wt(s, i)) != 0.0:
            full[nf] = i
            nf += 1
    gemm_block(G, s, X, full, nf, rfac, tid, buf, outs)
    for i in range(nf):
        codes[full[i]] = 1 if outs[i].to != outs[i].a else (2 if outs[i].und else 0)


def gemm_screen(X, w, labels, int k, bint shifted, bint float64, mu=None):
    """Testing hook: ``(keep, bound, centers)`` of the GEMM screen on a
    partition, float32 screen (rows never passed on) or float64 screen only.
    ``keep[i, j]``: j is a candidate of point i; ``bound[i, j]``: the
    abandoning bound of transfer_test (NaN for the own cluster and for sole
    members, which are not screened); ``centers``: the state's centroids."""
    X = _data(X, "gemm_screen")
    w = _vec64(w, "gemm_screen")
    labels = _labels(labels, "gemm_screen", False)
    mu = _problem_mu(X, w, k, _vec64(mu, "gemm_screen"))
    if X.dtype == np.float64:
        return _gemm_screen_typed[double](X, w, labels, k, shifted, float64, None)
    return _gemm_screen_typed[float](X, w, labels, k, shifted, float64, mu)


cdef object _gemm_screen_typed(const floating[:, ::1] Xv, object w, object labels, Py_ssize_t k,
                               bint shifted, bint float64, object mu):
    cdef Py_ssize_t n = Xv.shape[0]
    cdef Py_ssize_t d = Xv.shape[1]
    cdef Py_ssize_t i, j, a, m, lo
    cdef double fa, SH
    cdef const double[::1] wv
    cdef const double[::1] muv
    cdef St s
    cdef Gemm G
    lab_copy = np.array(labels, dtype=np.int32, copy=True)
    cdef int32_t[::1] lab = lab_copy
    keep_a = np.zeros((n, k), dtype=np.uint8)
    bound_a = np.full((n, k), np.nan)
    cand_a = np.zeros(k + 1, dtype=np.int32)
    ids_a = np.zeros(n, dtype=np.int64)
    cdef uint8_t[:, ::1] keep = keep_a
    cdef double[:, ::1] bound = bound_a
    cdef int32_t[::1] cand = cand_a
    cdef int64_t[::1] ids = ids_a
    _bind_blas()
    memset(&G, 0, sizeof(Gemm))
    if st_alloc(&s, n, d, k) != 0 or gemm_alloc(&G, &s, 1) != 0:
        st_free(&s)
        gemm_free(&G)
        raise MemoryError()
    s.labels = &lab[0]
    if w is not None:
        wv = w
        s.w = &wv[0]
    if floating is float:
        muv = mu
        s.mu = &muv[0]
    G.cap = -1 if float64 else k
    G.keep = &keep[0, 0]
    try:
        st_init_scales(&s, &Xv[0, 0], shifted)
        st_recompute(&s, &Xv[0, 0])
        gemm_prepare(&G, &s)
        m = 0
        for i in range(n):
            a = s.labels[i]
            fa = removal_factor(&s, a, _wt(&s, i))
            if fa == 0.0:
                continue
            ids[m] = i
            m += 1
            SH = cost_hi(&s, fa, rf_removal(&s, a, _wt(&s, i)), fac_abs(&s, _wt(&s, i)),
                         _dist(&Xv[i, 0], s.mu, s.C + a * d, d, INF), s.rho[a])
            for j in range(k):
                if j != a:
                    bound[i, j] = abandon_bound(&s, j, insertion_factor(&s, j, _wt(&s, i)),
                                                fac_abs(&s, _wt(&s, i)), SH)
        for lo in range(0, m, G.R):
            gemm_block(&G, &s, &Xv[0, 0], &ids[lo], min(G.R, m - lo), 1.0, 0, &cand[0], G.outs)
        centers = np.asarray(<double[:k * d]>s.C).reshape(k, d).copy()
    finally:
        st_free(&s)
        gemm_free(&G)
    return keep_a, bound_a, centers
