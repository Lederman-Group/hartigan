# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
# _core.pyx part: Cluster state, rounding-error model, rigorous transfer test.
# St holds the double-double cluster sums and the constants of the error model
# (DESIGN.md 3.1); transfer_test is the rigorous decision of one point, the
# reference every engine must reproduce; compute_sse / classify are the fixed-
# chunk reductions; OrderGen the counter-based visiting orders.

# ===========================================================================
# cluster state: double-double sums and the rounding-error model
# ===========================================================================
cdef struct St:
    Py_ssize_t n
    Py_ssize_t d
    Py_ssize_t k
    int nthreads
    const double* mu        # float32 rows: centring offset (never NULL then)
    const double* w         # NULL: unit weights
    int32_t* labels
    double* S
    double* Slo
    double* C
    double* W
    double* Whi
    double* Wlo
    double* rho
    double* rfi
    double* ins1
    double* abq
    double* abc
    int64_t* cnt
    int64_t* members
    int64_t* offsets
    int64_t* pos
    double* cm
    bint weighted
    double Xm
    double Pm
    double wmax
    double mu2n
    double dWc              # mu2n wmax + 2^-1074: the weight sums' error term
    double sqd
    double g
    double glo
    double ghi
    double glo2
    double ghi2
    double tiny
    double shift_term
    double kAbandon
    void* team              # Job* while a phase runs in one parallel region


cdef inline double _ldx(const floating* x, const double* mu, Py_ssize_t q) noexcept nogil:
    if floating is double:
        return x[q]
    else:
        return <double>x[q] - mu[q]


cdef inline double _dist(const floating* x, const double* mu, const double* c,
                         Py_ssize_t d, double bound) noexcept nogil:
    """Squared distance of a data row to a float64 centroid (fixed summation
    order of ``_hk_kernels.h``; early abandoning against ``bound``)."""
    if floating is double:
        return hkc_sqdist_f64(x, c, d, bound)
    else:
        return hkc_sqdist_f32(x, mu, c, d, bound)


cdef inline double _wt(const St* s, Py_ssize_t i) noexcept nogil:
    if s.w != NULL:
        return s.w[i]
    return 1.0


cdef inline double _dmax(double a, double b) noexcept nogil:
    return b if a < b else a


cdef inline double _dmin(double a, double b) noexcept nogil:
    return b if b < a else a


cdef int st_alloc(St* s, Py_ssize_t n, Py_ssize_t d, Py_ssize_t k) noexcept nogil:
    cdef Py_ssize_t kd = k * d
    cdef Py_ssize_t nblk = (d + 255) // 256
    memset(s, 0, sizeof(St))
    s.n = n
    s.d = d
    s.k = k
    s.S = <double*>calloc(kd + 1, sizeof(double))
    s.Slo = <double*>calloc(kd + 1, sizeof(double))
    s.C = <double*>calloc(kd + 1, sizeof(double))
    s.W = <double*>calloc(k + 1, sizeof(double))
    s.Whi = <double*>calloc(k + 1, sizeof(double))
    s.Wlo = <double*>calloc(k + 1, sizeof(double))
    s.rho = <double*>calloc(k + 1, sizeof(double))
    s.rfi = <double*>calloc(k + 1, sizeof(double))
    s.ins1 = <double*>calloc(k + 1, sizeof(double))
    s.abq = <double*>calloc(k + 1, sizeof(double))
    s.abc = <double*>calloc(k + 1, sizeof(double))
    s.cnt = <int64_t*>calloc(k + 1, sizeof(int64_t))
    s.members = <int64_t*>calloc(n + 1, sizeof(int64_t))
    s.offsets = <int64_t*>calloc(k + 2, sizeof(int64_t))
    s.pos = <int64_t*>calloc(k + 1, sizeof(int64_t))
    s.cm = <double*>calloc(k * nblk + 1, sizeof(double))
    s.glo = 1.0
    s.ghi = 1.0
    s.glo2 = 1.0
    s.ghi2 = 1.0
    s.sqd = 1.0
    s.wmax = 1.0
    s.kAbandon = 1.0
    s.nthreads = 1
    if (s.S == NULL or s.Slo == NULL or s.C == NULL or s.W == NULL or s.Whi == NULL
            or s.Wlo == NULL or s.rho == NULL or s.rfi == NULL or s.ins1 == NULL
            or s.abq == NULL or s.abc == NULL or s.cnt == NULL or s.members == NULL
            or s.offsets == NULL or s.pos == NULL or s.cm == NULL):
        return -1
    return 0


cdef void st_free(St* s) noexcept nogil:
    free(s.S)
    free(s.Slo)
    free(s.C)
    free(s.W)
    free(s.Whi)
    free(s.Wlo)
    free(s.rho)
    free(s.rfi)
    free(s.ins1)
    free(s.abq)
    free(s.abc)
    free(s.cnt)
    free(s.members)
    free(s.offsets)
    free(s.pos)
    free(s.cm)
    memset(s, 0, sizeof(St))


cdef void _scales_chunk(const St* s, const floating* X, Py_ssize_t c,
                        double* px) noexcept nogil:
    cdef Py_ssize_t n = s.n
    cdef Py_ssize_t d = s.d
    cdef Py_ssize_t i, q, e
    cdef double mx = 0.0
    cdef double mp = 0.0
    cdef double mw = 0.0
    cdef double v, t, wi
    cdef const floating* xi
    e = c * RCH + RCH
    if e > n:
        e = n
    for i in range(c * RCH, e):
        xi = X + i * d
        wi = _wt(s, i)
        for q in range(d):
            v = fabs(_ldx(xi, s.mu, q))
            mx = _dmax(mx, v)
            t = fabs(wi * v)
            mp = _dmax(mp, t)
        mw = _dmax(mw, wi)
    px[3 * c] = mx
    px[3 * c + 1] = mp
    px[3 * c + 2] = mw


cdef int st_init_scales(St* s, const floating* X, bint shifted) noexcept nogil:
    """Data scales of the error model (order-independent maxima)."""
    cdef Py_ssize_t n = s.n
    cdef Py_ssize_t d = s.d
    cdef Py_ssize_t nch = (n + RCH - 1) // RCH
    cdef Py_ssize_t c
    cdef double mx, mp, mw, m
    cdef double* px = <double*>calloc(3 * nch + 3, sizeof(double))
    if px == NULL:
        return -1
    s.weighted = s.w != NULL
    _st_tasks(s, X, T_SCALES, nch, 0.0, px, NULL, NULL)
    mx = px[0]
    mp = px[1]
    mw = px[2]
    for c in range(1, nch):
        if mx < px[3 * c]:
            mx = px[3 * c]
        if mp < px[3 * c + 1]:
            mp = px[3 * c + 1]
        if mw < px[3 * c + 2]:
            mw = px[3 * c + 2]
    free(px)
    s.Xm = mx
    s.Pm = mp
    s.wmax = mw if s.weighted else 1.0
    m = 3.0 * <double>n + 16.0
    s.mu2n = (m * HKC_U) * (m * HKC_U) * <double>n * 1.01
    s.dWc = s.mu2n * s.wmax + HKC_P1074
    s.sqd = sqrt(<double>d) * (1.0 + 4.0 * HKC_U)
    s.g = (<double>d + 8.0) * HKC_U * 1.01
    s.glo = 1.0 - s.g
    s.ghi = 1.0 + s.g
    s.glo2 = s.glo * s.glo
    s.ghi2 = s.ghi * s.ghi
    s.tiny = (<double>d + 1.0) * HKC_P1070
    s.shift_term = 2.0 * HKC_U * s.Xm if shifted else 0.0
    s.kAbandon = (1.0 + HKC_P30) / (s.glo2 * (1.0 - HKC_ETA))
    return 0


cdef void st_set_bounds(St* s, Py_ssize_t j, double cmax) noexcept nogil:
    """Error radius rho_j of centroid j and relative error rfi_j of its
    insertion factors (functions of the stored state only)."""
    cdef double Wj = s.W[j]
    cdef double r
    cdef double rf = 16.0 * HKC_U
    cdef double dW
    if not s.weighted:
        r = 3.0 * HKC_U * cmax + s.mu2n * s.Pm / Wj
    else:
        dW = HKC_U * Wj + s.dWc
        if not (dW <= 0.25 * Wj):
            s.rho[j] = INF
            s.rfi[j] = INF
            s.ins1[j] = 1.0 * (Wj / (Wj + 1.0))
            s.abq[j] = INF
            s.abc[j] = INF
            return
        # (cnt + 4 + wmax) 2^-1074: the products w x and the terms that
        # underflow, amplified by 1 / Wj (DESIGN.md 3.1)
        r = ((4.0 * HKC_U * cmax + (s.mu2n * s.Pm + HKC_U * <double>s.cnt[j] * s.Pm
                                     + (<double>s.cnt[j] + 4.0 + s.wmax) * HKC_P1074) / Wj
              + cmax * s.mu2n * s.wmax / Wj) / (1.0 - dW / Wj))
        rf = rf + 2.0 * dW / Wj
    s.rho[j] = s.sqd * (r + s.shift_term) * (1.0 + HKC_P10)
    s.rfi[j] = rf
    s.ins1[j] = 1.0 * (Wj / (Wj + 1.0))
    s.abq[j] = s.kAbandon / (s.ins1[j] * (1.0 - rf))
    # 2^-1044 = 2^30 x 2^-1074: the square's rounding when it underflows, / ETA
    s.abc[j] = ((s.rho[j] * s.rho[j] / HKC_ETA + s.tiny) + HKC_P1044) * s.kAbandon


cdef int st_recompute(St* s, const floating* X) noexcept nogil:
    """Recompute sums / weights / counts / centroids from the labels: per
    cluster, TwoSum over the members in increasing index order (independent
    of the thread count)."""
    cdef Py_ssize_t n = s.n
    cdef Py_ssize_t d = s.d
    cdef Py_ssize_t k = s.k
    cdef Py_ssize_t db = 256
    cdef Py_ssize_t nblk = (d + db - 1) // db
    cdef Py_ssize_t i, j, mm, b
    cdef double hi, lo, e, mx
    for j in range(k + 1):
        s.offsets[j] = 0
    for i in range(n):
        s.offsets[s.labels[i] + 1] += 1
    for j in range(k):
        s.offsets[j + 1] += s.offsets[j]
    for j in range(k):
        s.pos[j] = s.offsets[j]
    for i in range(n):
        s.members[s.pos[s.labels[i]]] = i
        s.pos[s.labels[i]] += 1
    for j in range(k):
        s.cnt[j] = s.offsets[j + 1] - s.offsets[j]
    for j in range(k):
        hi = 0.0
        lo = 0.0
        if s.w != NULL:
            for mm in range(s.offsets[j], s.offsets[j + 1]):
                hi = hkc_two_sum(hi, s.w[s.members[mm]], &e)
                lo = lo + e
        else:
            hi = <double>s.cnt[j]
        s.Whi[j] = hi
        s.Wlo[j] = lo
        s.W[j] = hi + lo
    _st_tasks(s, X, T_RECOMP, k * nblk, 0.0, NULL, NULL, NULL)
    for j in range(k):
        if s.cnt[j] <= 0:
            continue
        mx = 0.0
        for b in range(nblk):
            mx = _dmax(mx, s.cm[j * nblk + b])
        st_set_bounds(s, j, mx)
    return 0


cdef void _recomp_task(St* s, const floating* X, Py_ssize_t t) noexcept nogil:
    """Task t of st_recompute: cluster t // nblk, coordinate block t % nblk."""
    cdef Py_ssize_t d = s.d
    cdef Py_ssize_t db = 256
    cdef Py_ssize_t nblk = (d + db - 1) // db
    cdef Py_ssize_t j, q, d0, d1
    cdef double mx, Wj
    cdef double* sp
    cdef double* sl
    cdef double* cj
    j = t // nblk
    d0 = (t % nblk) * db
    d1 = d0 + db
    if d1 > d:
        d1 = d
    sp = s.S + j * d
    sl = s.Slo + j * d
    for q in range(d0, d1):
        sp[q] = 0.0
        sl[q] = 0.0
    if floating is double:
        hkc_csum_f64(sp, sl, X, d, d0, d1, s.members + s.offsets[j],
                     s.offsets[j + 1] - s.offsets[j], s.w)
    else:
        hkc_csum_f32(sp, sl, X, s.mu, d, d0, d1, s.members + s.offsets[j],
                     s.offsets[j + 1] - s.offsets[j], s.w)
    cj = s.C + j * d
    mx = 0.0
    if s.cnt[j] > 0:
        Wj = s.W[j]
        for q in range(d0, d1):
            cj[q] = (sp[q] + sl[q]) / Wj
        mx = hkc_absmax(cj + d0, d1 - d0)
    s.cm[t] = mx


cdef void st_refresh(St* s, Py_ssize_t j) noexcept nogil:
    cdef Py_ssize_t q
    cdef Py_ssize_t d = s.d
    cdef double* sp = s.S + j * d
    cdef double* sl = s.Slo + j * d
    cdef double* cj = s.C + j * d
    cdef double Wj = s.W[j]
    cdef double mx = 0.0
    if s.cnt[j] <= 0:
        return
    for q in range(d):
        cj[q] = (sp[q] + sl[q]) / Wj
    mx = hkc_absmax(cj, d)
    st_set_bounds(s, j, mx)


cdef void st_move_sums(St* s, const floating* X, Py_ssize_t i, Py_ssize_t a,
                       Py_ssize_t b) noexcept nogil:
    cdef Py_ssize_t q
    cdef Py_ssize_t d = s.d
    cdef double wi = _wt(s, i)
    cdef const floating* xi = X + i * d
    cdef double* sa = s.S + a * d
    cdef double* sb = s.S + b * d
    cdef double* la = s.Slo + a * d
    cdef double* lb = s.Slo + b * d
    cdef double v, e
    for q in range(d):
        v = wi * _ldx(xi, s.mu, q)
        sa[q] = hkc_two_sum(sa[q], -v, &e)
        la[q] = la[q] + e
        sb[q] = hkc_two_sum(sb[q], v, &e)
        lb[q] = lb[q] + e
    if s.w != NULL:
        s.Whi[a] = hkc_two_sum(s.Whi[a], -wi, &e)
        s.Wlo[a] = s.Wlo[a] + e
        s.Whi[b] = hkc_two_sum(s.Whi[b], wi, &e)
        s.Wlo[b] = s.Wlo[b] + e
        s.W[a] = s.Whi[a] + s.Wlo[a]
        s.W[b] = s.Whi[b] + s.Wlo[b]
    else:
        s.Whi[a] = s.Whi[a] - 1.0
        s.W[a] = s.Whi[a]
        s.Whi[b] = s.Whi[b] + 1.0
        s.W[b] = s.Whi[b]
    s.cnt[a] -= 1
    s.cnt[b] += 1
    s.labels[i] = <int32_t>b


cdef inline void st_move(St* s, const floating* X, Py_ssize_t i, Py_ssize_t a,
                         Py_ssize_t b) noexcept nogil:
    st_move_sums(s, X, i, a, b)
    st_refresh(s, a)
    st_refresh(s, b)


# ---- bounds on exact costs (hartigan DESIGN.md 3.1) ------------------------
# The absolute terms (multiples of 2^-1074) cover products and quotients
# that underflow; rounding absorbs them unless a value is below ~2^-1020.
cdef inline double sq_lo(const St* s, double D, double r) noexcept nogil:
    cdef double s_ = sqrt(_dmax(D - s.tiny, 0.0)) * s.glo - r
    if not (s_ > 0.0):
        return 0.0
    s_ = s_ * s_ - HKC_P1074
    return s_ if s_ > 0.0 else 0.0


cdef inline double sq_hi(const St* s, double D, double r) noexcept nogil:
    cdef double s_ = sqrt(D + s.tiny) * s.ghi + r * (1.0 + 4.0 * HKC_U)
    return s_ * s_


cdef inline double fac_abs(const St* s, double w) noexcept nogil:
    """Absolute error of a computed factor of a point of weight ``w`` and
    of its product with ``1 -+ rf`` when they underflow: ``2^-1074 (2 + w)``
    (``fl(W / fl(W + w))`` and ``w`` times it round by ``2^-1075`` each);
    0 with unit weights (factors >= 1/2)."""
    if s.weighted:
        return HKC_P1074 * (2.0 + w)
    return 0.0


cdef inline double cost_lo(const St* s, double f, double rf, double af, double D,
                           double r) noexcept nogil:
    """Lower bound of the exact cost of a computed factor ``f`` (relative
    error ``rf``, absolute ``af``) and squared distance ``D`` (radius ``r``)."""
    cdef double c
    if not (rf < 1.0):
        return 0.0
    c = f * (1.0 - rf) - af
    if not (c > 0.0):
        return 0.0
    c = c * sq_lo(s, D, r) - HKC_P1074
    return c if c > 0.0 else 0.0


cdef inline double cost_hi(const St* s, double f, double rf, double af, double D,
                           double r) noexcept nogil:
    """Upper bound of the exact cost (see cost_lo); at least 2^-1074."""
    return (f * (1.0 + rf) + af) * sq_hi(s, D, r) + HKC_P1074


cdef inline double abandon_bound(const St* s, Py_ssize_t j, double f, double af,
                                 double SH) noexcept nogil:
    """A computed squared distance to centroid ``j`` reaching this bound
    implies ``cost_lo_j >= SH`` (factor ``f``, absolute error ``af``)."""
    cdef double rf, c
    if not s.weighted:
        return (SH * s.abq[j] + s.abc[j]) + HKC_P1071
    rf = s.rfi[j]
    if not (rf < 1.0):
        return INF
    c = f * (1.0 - rf) - af
    if not (c > 0.0):
        return INF
    return ((SH * s.kAbandon + HKC_P1072) / c + s.abc[j]) + HKC_P1072


cdef inline double rf_removal(const St* s, Py_ssize_t a, double w) noexcept nogil:
    cdef double Wa, dW, rem
    if not s.weighted:
        return 16.0 * HKC_U
    Wa = s.W[a]
    dW = HKC_U * Wa + s.dWc
    rem = Wa - w
    if not (rem > 4.0 * dW):
        return INF
    return 16.0 * HKC_U + 2.0 * dW / rem


cdef inline double removal_factor(const St* s, Py_ssize_t a, double w) noexcept nogil:
    """``w W_a / (W_a - w)``; 0 for the only member of a cluster (pinned: it
    certainly stays).  If the computed ``W_a - w`` is not positive although
    the cluster has other members (their weights are absorbed by rounding)
    the exact factor is unknown but positive: INF, so that no test decides
    the point (SH = INF) and the exact check does."""
    cdef double Wa, rem
    if s.cnt[a] <= 1:
        return 0.0
    Wa = s.W[a]
    rem = Wa - w
    if not (rem > 0.0):
        return INF
    return w * (Wa / rem)


cdef inline double insertion_factor(const St* s, Py_ssize_t j, double w) noexcept nogil:
    if s.weighted:
        return w * (s.W[j] / (s.W[j] + w))
    return s.ins1[j]


cdef struct Verdict:
    int to          # target cluster (== own cluster: the point stays)
    bint und        # stays, but an improving transfer could not be excluded
    double best     # computed insertion cost of the target
    double dto      # computed squared distance to the target


cdef inline Verdict transfer_test(const St* s, const floating* xi, Py_ssize_t a, double w,
                                  double fa, double rfa, double da, double rfac,
                                  const double* Db, const uint8_t* touched,
                                  const int32_t* cand, Py_ssize_t ncand,
                                  double* dmin_other=NULL, double* dmin2=NULL,
                                  Py_ssize_t* jmin=NULL) noexcept nogil:
    """The rigorous transfer test of one point (weight ``w``, cluster ``a``,
    removal factor ``fa > 0`` with relative error ``rfa``, computed squared
    distance ``da`` to its centroid).  Candidates: all clusters in increasing
    index order, or ``cand[0..ncand)`` (increasing).  A transfer to ``j`` is
    allowed iff ``cost_hi_j < cost_lo_a * rfac``; the allowed candidate with
    the smallest computed cost wins (lowest index on ties).  Distances come
    from ``Db`` (computed earlier with identical bits) for clusters with
    ``touched[j] == 0``, otherwise they are computed with early abandoning
    (a candidate whose distance reaches a finite bound can neither win nor
    leave the point undecided).  Only finite comparisons decide: a transfer
    is allowed only below a finite threshold ``cost_lo_a * rfac``, and a
    candidate is excluded from making the point undecided only by a
    distance reaching a finite abandoning bound, or by ``cost_lo_j >= SH``
    with ``D_j`` and ``SH`` finite.  A distance or cost that overflowed (or
    is NaN) proves nothing: the point is undecided, and the exact check
    decides.  For finite values this is the test ``cost_lo_j < SH``
    (DESIGN.md 3.2).  ``dmin_other`` (optional) receives the smallest
    computed distance to another candidate, or a lower bound of it (an
    abandoned sum is a lower bound of the complete sum), ``jmin`` its
    cluster and ``dmin2`` the smallest over the other candidates."""
    cdef double ra = s.rho[a]
    cdef double dmo = INF
    cdef double dmo2 = INF
    cdef Py_ssize_t jmo = -1
    cdef double af = fac_abs(s, w)
    cdef double SL = cost_lo(s, fa, rfa, af, da, ra)
    cdef double SH = cost_hi(s, fa, rfa, af, da, ra)
    cdef double thr = SL * rfac
    cdef bint allow = thr < INF      # an infinite threshold certifies nothing
    cdef Verdict v
    cdef Py_ssize_t jj, j, nc
    cdef Py_ssize_t d = s.d
    cdef double fac, rf, rj, bound, dj, cost
    v.to = <int>a
    v.und = False
    v.best = INF
    v.dto = da
    nc = s.k if cand == NULL else ncand
    for jj in range(nc):
        j = jj if cand == NULL else cand[jj]
        if j == a:
            continue
        fac = insertion_factor(s, j, w)
        rf = s.rfi[j]
        rj = s.rho[j]
        if v.to == a:
            bound = abandon_bound(s, j, fac, af, SH)
        else:
            # a smaller computed cost fac dj < best is never abandoned
            # (2^-1074: the quotient's rounding when it underflows)
            bound = (_dmin(v.best, thr) / fac) * (1.0 + 1e-12) + HKC_P1074
        if Db != NULL and touched[j] == 0:
            dj = Db[j]
        else:
            dj = _dist(xi, s.mu, s.C + j * d, d, bound)
        if dj < dmo:
            dmo2 = dmo
            dmo = dj
            jmo = j
        elif dj < dmo2:
            dmo2 = dj
        if not (dj < bound):
            # abandoned: excluded if dj reached a finite bound; an infinite
            # (or NaN) bound or distance excludes nothing by itself
            if (v.to == a and not v.und and not (dj >= bound and bound < INF)
                    and not (dj < INF and SH < INF and cost_lo(s, fac, rf, af, dj, rj) >= SH)):
                v.und = True
            continue
        cost = fac * dj
        if allow and cost < v.best and cost_hi(s, fac, rf, af, dj, rj) < thr:
            v.best = cost
            v.to = <int>j
            v.dto = dj
            continue
        if (v.to == a and not v.und
                and not (cost_lo(s, fac, rf, af, dj, rj) >= SH and SH < INF)):
            v.und = True
    if v.to != a:
        v.und = False
    if dmin_other != NULL:
        dmin_other[0] = dmo
        dmin2[0] = dmo2
        jmin[0] = jmo
    return v


cdef inline Verdict decide_exact(const St* s, const floating* X, Py_ssize_t i,
                                 double rfac) noexcept nogil:
    """The rigorous test of point ``i`` against the current state, every
    candidate evaluated (no caches)."""
    cdef Py_ssize_t a = s.labels[i]
    cdef double w = _wt(s, i)
    cdef double fa = removal_factor(s, a, w)
    cdef Verdict v
    cdef const floating* xi
    cdef double da
    if fa == 0.0:
        v.to = <int>a
        v.und = False
        v.best = INF
        v.dto = 0.0
        return v
    xi = X + i * s.d
    da = _dist(xi, s.mu, s.C + a * s.d, s.d, INF)
    return transfer_test(s, xi, a, w, fa, rf_removal(s, a, w), da, rfac, NULL, NULL,
                         NULL, 0)


cdef double compute_sse(const St* s, const floating* X) noexcept nogil:
    """sum_i w_i ||x_i - c_{label i}||^2: fixed chunks of 2048 points summed
    in index order, chunk totals added in chunk order."""
    cdef Py_ssize_t n = s.n
    cdef Py_ssize_t nch = (n + RCH - 1) // RCH
    cdef Py_ssize_t c
    cdef double tot
    cdef double* part
    if n <= 0:
        return 0.0
    part = <double*>calloc(nch, sizeof(double))
    if part == NULL:
        return NAN
    _st_tasks(<St*>s, X, T_SSE, nch, 0.0, part, NULL, NULL)
    tot = 0.0
    for c in range(nch):
        tot = tot + part[c]
    free(part)
    return tot


cdef void _sse_chunk(const St* s, const floating* X, Py_ssize_t c, double* part) noexcept nogil:
    cdef Py_ssize_t n = s.n
    cdef Py_ssize_t d = s.d
    cdef Py_ssize_t i
    cdef Py_ssize_t e = c * RCH + RCH
    cdef double acc = 0.0
    if e > n:
        e = n
    for i in range(c * RCH, e):
        acc = acc + _wt(s, i) * _dist(X + i * d, s.mu, s.C + s.labels[i] * d, d, INF)
    part[c] = acc


cdef void _classify_chunk(const St* s, const floating* X, double rfac, uint8_t* codes,
                          int64_t* part, Py_ssize_t c) noexcept nogil:
    cdef Py_ssize_t n = s.n
    cdef Py_ssize_t i
    cdef Py_ssize_t e = c * RCH + RCH
    cdef int64_t cv = 0
    cdef int64_t cu = 0
    cdef uint8_t code
    cdef Verdict v
    if e > n:
        e = n
    for i in range(c * RCH, e):
        v = decide_exact(s, X, i, rfac)
        if v.to != s.labels[i]:
            code = 1
        elif v.und:
            code = 2
        else:
            code = 0
        codes[i] = code
        if code == 1:
            cv = cv + 1
        elif code == 2:
            cu = cu + 1
    part[2 * c] = cv
    part[2 * c + 1] = cu


cdef int classify(const St* s, const floating* X, double rfac, uint8_t* codes,
                  int64_t* nviol, int64_t* nund) noexcept nogil:
    """Codes per point: 0 certainly stays, 1 certainly improvable, 2
    undecided (full evaluation of the rigorous test)."""
    cdef Py_ssize_t n = s.n
    cdef Py_ssize_t nch = (n + RCH - 1) // RCH
    cdef Py_ssize_t c
    cdef int64_t* part = <int64_t*>calloc(2 * nch + 2, sizeof(int64_t))
    if part == NULL:
        return -1
    _st_tasks(<St*>s, X, T_CLASSIFY, nch, rfac, NULL, part, codes)
    nviol[0] = 0
    nund[0] = 0
    for c in range(nch):
        nviol[0] += part[2 * c]
        nund[0] += part[2 * c + 1]
    free(part)
    return 0


# ===========================================================================
# visiting orders (counter-based: pass p depends only on (key, p))
# ===========================================================================
cdef struct OrderGen:
    int mode
    uint64_t key
    Py_ssize_t n
    int64_t passno
    int64_t* ord


cdef int og_init(OrderGen* og, int mode, uint64_t key, Py_ssize_t n) noexcept nogil:
    cdef Py_ssize_t i
    og.mode = mode
    og.key = key
    og.n = n
    og.passno = 0
    og.ord = <int64_t*>malloc((n + 1) * sizeof(int64_t))
    if og.ord == NULL:
        return -1
    for i in range(n):
        og.ord[i] = i
    return 0


cdef const int64_t* og_next(OrderGen* og) noexcept nogil:
    cdef hkc_rng r
    cdef Py_ssize_t i
    if og.mode == O_RESHUFFLE or (og.mode == O_PERM and og.passno == 0):
        for i in range(og.n):
            og.ord[i] = i
        hkc_rng_seed(&r, hkc_derive_seed(og.key, <uint64_t>og.passno))
        hkc_rng_shuffle(&r, og.ord, og.n)
    og.passno += 1
    return og.ord
