# cython: language_level=3, boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True, nonecheck=False, embedsignature=True
# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Hartigan-Wong with the extensions of the robust preset (clean-room).

The published algorithm (live sets, quick-transfer stage, step cap, safety
limit) is written from ``specs/HARTIGAN_WONG_SPEC.md``; the extensions
follow the ``hartigan`` documentation (DESIGN.md §2.0 visiting orders, §3.1(e)
rigorous transfer test, cycle detection; docs/developer.md).  The published
presets in index order are run by the engine of ``hartigan_wong``
(:func:`hartigan_wong.engine.run`); this engine is used whenever a switch that
engine does not have is on:

* start from a partition (``q_i`` = the nearest other partition mean, lowest
  index on ties; used after an empty-cluster restart and by relocation);
* visiting orders ``permutation`` (one permutation from
  ``Rng(derive_seed(order_key, 0))`` for every pass and quick stage; the
  member sums of [HW-5]/[HW-20] stay in increasing point order) and
  ``reshuffle`` (a
  fresh permutation per optimal-transfer pass from
  ``Rng(derive_seed(order_key, pass))``; every cluster is live for the whole
  pass; convergence = a full pass without transfers; the following
  quick-transfer stage visits the points in the pass's order);
* the rigorous transfer test of the robust preset v1, exactly as specified in
  ``hartigan`` DESIGN.md §3.1(e): the published scan chooses one candidate
  ``b`` per visit; it is transferred iff ``cost+(b) < cost-(a) fl(1 - tau)``
  (bounds from the centre error radii tracked through the incremental
  updates), else the point stays and ``q_i := b``; the quick stage requires
  the published strict test and the rule;
* cycle detection (64-bit Zobrist hash of the partition after every optimal
  pass and every full quick-transfer sweep that made transfers; a recurrence
  stops the run with fault 6).

Working precision binary64 on the engine coordinates: float64 rows as
given, float32 rows read element by element as ``fl64(x) - mu`` (no float64
copy; the same doubles as a float64 copy of the same values).  Decisions are
those of the exact left-to-right sums of [HW-1]; with ``fast_distances``
(d >= 16) they are made on certified enclosures of those sums from a 16-lane
sum of the same rounded terms, and the sequential sum is evaluated only when
an enclosure cannot decide a comparison (DESIGN.md §2.4).  In index order
with the extensions off the engine makes exactly the decisions of the
``hartigan_wong`` engine (tested).
One call of :meth:`HWExt.iterate` runs one iteration (optimal pass + quick
stage) without the GIL, so that callers can report progress and react to
Ctrl-C between iterations.
"""

from libc.stdint cimport int8_t, int64_t, uint64_t
from libc.math cimport INFINITY, sqrt, fabs
from libc.stdlib cimport malloc, calloc, free
from libc.string cimport memset
from cython cimport floating

import numpy as np

cdef extern from "float.h":
    double DBL_EPSILON
    double DBL_MAX

cdef extern from "_hk_kernels.h" nogil:
    ctypedef struct hkc_rng:
        pass
    void hkc_rng_seed(hkc_rng* r, uint64_t seed)
    void hkc_rng_shuffle(hkc_rng* r, int64_t* a, int64_t n)
    uint64_t hkc_derive_seed(uint64_t key, uint64_t counter)
    uint64_t hkc_splitmix64(uint64_t* x)
    double hkc_wide_f64(const double* x, const double* c, int64_t d, double stop,
                        double cf_lo, int* ab)
    double hkc_wide_f32(const float* x, const double* mu, const double* c, int64_t d,
                        double stop, double cf_lo, int* ab)

cdef enum:
    ORDER_INDEX = 0
    ORDER_PERMUTATION = 1
    ORDER_RESHUFFLE = 2
    LIVE_OFF = 0
    LIVE_EXACT = 1
    LIVE_BURKARDT = 2

_LIVE_RULES = {"off": LIVE_OFF, "exact": LIVE_EXACT, "burkardt": LIVE_BURKARDT}
_ORDERS = {"index": ORDER_INDEX, "permutation": ORDER_PERMUTATION, "reshuffle": ORDER_RESHUFFLE}

# constants of the robust preset v1 (hartigan DESIGN.md §3.1(e) 1-3)
cdef double U = DBL_EPSILON / 2.0
cdef double INFL_ERR = 1.0 + 2.0 ** -20     # radius update
cdef double INFL_10 = 1.0 + 2.0 ** -10      # start radius, centring term
cdef double INFL_4U = 1.0 + 2.0 ** -51      # s_d, rho in the upper bound
cdef double F_LO = 1.0 - 2.0 ** -49         # factor, lower bound
cdef double F_HI = 1.0 + 2.0 ** -49         # factor, upper bound

# status codes of one iteration
cdef enum:
    S_CONTINUE = -2


cdef struct HW:
    Py_ssize_t m, d, k
    const void* X          # float64 (engine coordinates) or float32 rows
    const double* mu       # float32 rows: x~ = fl64(x) - mu (zeros: no centring)
    bint f32
    int64_t* perm          # visit position -> point
    int64_t* lab
    int64_t* second
    int64_t* size
    double* C
    double* grow
    double* shrink
    double* err            # tracked centre error radius (rigorous)
    int64_t* changed_at    # optimal-visit clock of the last optimal-stage change
    int64_t* recent_until  # quick stage: recent at t iff t < recent_until
    int8_t* tq             # changed in the preceding quick stage
    int64_t v              # global optimal-visit clock
    int64_t calm           # consecutive transfer-free optimal visits
    int64_t it             # iterations started
    int live_rule
    bint quick
    int64_t cap, safety
    int order
    uint64_t order_key
    bint rigorous
    double tau             # rigorous: relative margin; else threshold (1 - tau) r
    double sigma           # centring term of rho (0 for raw coordinates)
    double sd              # s_d = sqrt(d) (1 + 4u)
    double gm, gp, td      # 1 - g, 1 + g, t_d
    double Xm
    # certified enclosures (DESIGN.md §2.4): a 16-lane sum v of the same
    # rounded squares; [fl(v cf_lo), fl(v cf_hi)] contains D-hat
    bint fast              # enclosures on (d >= FAST_MIN_D and enabled)
    double cf_lo
    double cf_hi
    # own-distance cache: an enclosure [dlo, dhi] of D-hat(i, lab[i]) (exact
    # once dlo == dhi), valid while dver[i] == cver[lab[i]]
    int64_t* cver          # per cluster: globally unique version of its centre
    int64_t* dver
    double* dlo
    double* dhi
    int64_t clock
    bint cycle
    uint64_t hash
    uint64_t zkey
    uint64_t* table
    int64_t tsize, tcount
    # counters
    int64_t n_opt, n_quick, n_qsteps, n_qvisits, n_qstages, n_dist, n_fast, n_cached


cdef inline double _ld(const floating* x, const double* mu, Py_ssize_t q) noexcept nogil:
    """Engine coordinate q of a row: as stored (float64), fl64(x) - mu (float32)."""
    if floating is double:
        return x[q]
    else:
        return <double>x[q] - mu[q]


cdef inline double _dist(HW* h, const floating* x, const double* c) noexcept nogil:
    """[HW-1]: squared differences accumulated left to right from +0."""
    cdef double s = 0.0
    cdef double t
    cdef Py_ssize_t j
    h.n_dist += 1
    for j in range(h.d):
        t = _ld(x, h.mu, j) - c[j]
        s = s + t * t
    return s


cdef inline bint _dist_below(HW* h, const floating* x, const double* c, double bound,
                             double* out) noexcept nogil:
    """True iff delta(x, c) < bound (then ``out`` = delta); stops once a
    partial sum (every 8 terms) reaches the bound."""
    cdef double s = 0.0
    cdef double t
    cdef Py_ssize_t j = 0
    cdef Py_ssize_t stop
    cdef Py_ssize_t d = h.d
    h.n_dist += 1
    while j < d:
        stop = j + 8
        if stop > d:
            stop = d
        while j < stop:
            t = _ld(x, h.mu, j) - c[j]
            s = s + t * t
            j += 1
        if s >= bound:
            return False
    out[0] = s
    return True


cdef enum:
    FAST_MIN_D = 16


# --- certified enclosures of D-hat (DESIGN.md §2.4) ----------------------------
# Both sums add the same rounded non-negative squares; additions never
# underflow-err, so any two summation orders of the first j terms differ by
# at most 2 gamma_j of their sum: with the 16-lane value v,
# fl(v cf_lo) <= D-hat <= fl(v cf_hi), and a prefix sum S with
# fl(S cf_lo) >= T proves D-hat >= T.  Every comparison of the published scan
# and of the rule is a comparison of monotone functions of D-hat values
# (x a, / a, cost-, cost+), so it is decided on the end points when the
# images do not overlap and on the sequential sums otherwise: every decision
# is the one made with D-hat (fast_distances=False makes the same decisions).
cdef struct IV:
    double lo
    double hi


cdef inline bint _enclose(HW* h, const floating* x, const double* c, double stop,
                          IV* v) noexcept nogil:
    """False if D-hat(x, c) >= stop certainly; else ``v`` = an enclosure of
    D-hat (exact if the fast sum overflowed)."""
    cdef int ab = 0
    cdef double s
    h.n_fast += 1
    if floating is double:
        s = hkc_wide_f64(x, c, h.d, stop, h.cf_lo, &ab)
    else:
        s = hkc_wide_f32(x, h.mu, c, h.d, stop, h.cf_lo, &ab)
    if ab:
        return False
    _iv_set(h, x, c, s, v)
    return True


cdef inline void _iv_set(HW* h, const floating* x, const double* c, double s,
                         IV* v) noexcept nogil:
    if s <= DBL_MAX:
        v.lo = s * h.cf_lo
        v.hi = s * h.cf_hi
    else:
        v.lo = _dist(h, x, c)
        v.hi = v.lo


cdef inline void _exact(HW* h, const floating* x, const double* c, IV* v) noexcept nogil:
    """Make ``v`` the exact D-hat (sequential sum) unless it already is (an
    enclosure with lo == hi has a subnormal or zero fast sum, which every
    summation order computes exactly)."""
    if v.lo != v.hi:
        v.lo = _dist(h, x, c)
        v.hi = v.lo


cdef inline bint _iv_lt(HW* h, const floating* x, const double* ca, IV* A,
                        const double* cb, IV* B) noexcept nogil:
    """D-hat_A < D-hat_B."""
    if A.hi < B.lo:
        return True
    if A.lo >= B.hi:
        return False
    _exact(h, x, ca, A)
    _exact(h, x, cb, B)
    return A.lo < B.lo


# compile-time specialisation of the visits: with / without the enclosures and
# the own-distance cache (a run-time branch there costs ~10% at small d)
cdef struct ScreenOn:
    char _unused
cdef struct ScreenOff:
    char _unused
ctypedef fused Screen:
    ScreenOn
    ScreenOff


cdef inline void _own(HW* h, const floating* x, int64_t i, int64_t a, IV* v) noexcept nogil:
    """An enclosure of D-hat(x_i, c_a), a = lab[i], from the cache while c_a
    is unchanged."""
    cdef int64_t ver = h.cver[a]
    if h.dver[i] == ver:
        h.n_cached += 1
        v.lo = h.dlo[i]
        v.hi = h.dhi[i]
        return
    _enclose(h, x, h.C + a * h.d, INFINITY, v)
    h.dlo[i] = v.lo
    h.dhi[i] = v.hi
    h.dver[i] = ver


cdef inline void _own_exact(HW* h, const floating* x, int64_t i, int64_t a,
                            IV* v) noexcept nogil:
    if v.lo != v.hi:
        _exact(h, x, h.C + a * h.d, v)
        h.dlo[i] = v.lo
        h.dhi[i] = v.lo


cdef inline void _bump(HW* h, int64_t l) noexcept nogil:
    if not h.fast:
        return
    h.clock += 1
    h.cver[l] = h.clock


cdef inline void _factors(int64_t n, double* grow, double* shrink) noexcept nogil:
    cdef double fn = <double>n
    grow[0] = fn / <double>(n + 1)
    if n > 1:
        shrink[0] = fn / <double>(n - 1)
    else:
        shrink[0] = INFINITY


cdef inline double _cmax(const double* c, Py_ssize_t d) noexcept nogil:
    cdef double r = 0.0
    cdef double t
    cdef Py_ssize_t j
    for j in range(d):
        t = fabs(c[j])
        r = t if t > r else r
    return r


cdef double _absmax(HW* h, const floating* X) noexcept nogil:
    """X_m = max |x~_iq| over the engine coordinates."""
    cdef double r = 0.0
    cdef double t
    cdef Py_ssize_t i, j
    cdef const floating* x
    for i in range(h.m):
        x = X + i * h.d
        for j in range(h.d):
            t = fabs(_ld(x, h.mu, j))
            r = t if t > r else r
    return r


# --- rigorous bounds (hartigan DESIGN.md §3.1(e) 2-3, evaluation order as
# printed there; compiled without FMA contraction) ----------------------------
cdef inline double _rho(HW* h, Py_ssize_t l) noexcept nogil:
    return h.err[l] + h.sigma


cdef inline double _cost_lo(HW* h, double f, double D, double rho) noexcept nogil:
    cdef double t = D - h.td
    if t < 0.0:
        t = 0.0
    cdef double s = sqrt(t) * h.gm - rho
    if s > 0.0:
        return (f * F_LO) * (s * s)
    return 0.0


cdef inline double _cost_hi(HW* h, double f, double D, double rho) noexcept nogil:
    cdef double s = sqrt(D + h.td) * h.gp + rho * INFL_4U
    return (f * F_HI) * (s * s)


cdef inline double _r_i(HW* h, double r) noexcept nogil:
    """The published removal threshold from fl(D-hat_a a-_a)."""
    if h.tau > 0.0:
        return r * (1.0 - h.tau)
    return r


cdef inline bint _rule_iv(HW* h, const floating* x, int64_t i, int64_t a, int64_t b,
                          IV* A, IV* B) noexcept nogil:
    """§3.1(e) 4: cost+(a+_b, D-hat_ib, b) < cost-(a-_a, D-hat_ia, a) fl(1 - tau),
    decided on the enclosures (both costs are non-decreasing in D-hat)."""
    cdef double gb = h.grow[b]
    cdef double sa = h.shrink[a]
    cdef double rb = _rho(h, b)
    cdef double ra = _rho(h, a)
    if _cost_hi(h, gb, B.hi, rb) < _cost_lo(h, sa, A.lo, ra) * (1.0 - h.tau):
        return True
    if _cost_hi(h, gb, B.lo, rb) >= _cost_lo(h, sa, A.hi, ra) * (1.0 - h.tau):
        return False
    _own_exact(h, x, i, a, A)
    _exact(h, x, h.C + b * h.d, B)
    return _cost_hi(h, gb, B.lo, rb) < _cost_lo(h, sa, A.lo, ra) * (1.0 - h.tau)


# --- Zobrist hash of the partition --------------------------------------------
cdef inline uint64_t _z(HW* h, int64_t i, int64_t l) noexcept nogil:
    cdef uint64_t s = h.zkey ^ (<uint64_t>i * <uint64_t>h.k + <uint64_t>l)
    return hkc_splitmix64(&s)


cdef int _record(HW* h) noexcept nogil:
    """Insert the current hash; 1 if it was already recorded, -1 on OOM."""
    cdef uint64_t key = h.hash if h.hash != 0 else 1
    cdef int64_t pos, ns, j
    cdef uint64_t* nt
    if 2 * (h.tcount + 1) > h.tsize:
        ns = 1024 if h.tsize == 0 else 2 * h.tsize
        nt = <uint64_t*>calloc(ns, sizeof(uint64_t))
        if nt == NULL:
            return -1
        for j in range(h.tsize):
            if h.table[j] != 0:
                pos = <int64_t>(h.table[j] & <uint64_t>(ns - 1))
                while nt[pos] != 0:
                    pos = (pos + 1) & (ns - 1)
                nt[pos] = h.table[j]
        free(h.table)
        h.table = nt
        h.tsize = ns
    pos = <int64_t>(key & <uint64_t>(h.tsize - 1))
    while h.table[pos] != 0:
        if h.table[pos] == key:
            return 1
        pos = (pos + 1) & (h.tsize - 1)
    h.table[pos] = key
    h.tcount += 1
    return 0


# --- centres --------------------------------------------------------------------
cdef void _means(HW* h, const floating* X) noexcept nogil:
    """[HW-5]/[HW-20]: member sums in increasing point order, one division
    per coordinate."""
    cdef Py_ssize_t i, j, l
    cdef Py_ssize_t d = h.d
    cdef double* c
    cdef const floating* x
    cdef double fn
    for j in range(h.k * d):
        h.C[j] = 0.0
    for i in range(h.m):
        x = X + i * d
        c = h.C + h.lab[i] * d
        for j in range(d):
            c[j] = c[j] + _ld(x, h.mu, j)
    for l in range(h.k):
        fn = <double>h.size[l]
        c = h.C + l * d
        for j in range(d):
            c[j] = c[j] / fn
        _bump(h, l)


cdef void _init_state(HW* h, const floating* X) noexcept nogil:
    """Centres from the partition, factors, error radii, clocks."""
    cdef Py_ssize_t l
    cdef double nu, gam
    _means(h, X)
    for l in range(h.k):
        _factors(h.size[l], &h.grow[l], &h.shrink[l])
        # start radius (§3.1(e) 2): naive sum of n_l terms, one division
        nu = <double>h.size[l] * U
        gam = nu / (1.0 - nu)
        h.err[l] = (h.sd * ((U * _cmax(h.C + l * h.d, h.d)) + (gam * h.Xm))) * INFL_10
        h.changed_at[l] = -h.m - 1
        h.recent_until[l] = 0
        h.tq[l] = 0


cdef void _move(HW* h, const floating* X, int64_t i, int64_t a, int64_t b) noexcept nogil:
    """[HW-9] (+ error radius update, DESIGN §3.1(e), and the hash)."""
    cdef Py_ssize_t j
    cdef Py_ssize_t d = h.d
    cdef const floating* x = X + i * d
    cdef double* ca = h.C + a * d
    cdef double* cb = h.C + b * d
    cdef double na = <double>h.size[a]
    cdef double nb = <double>h.size[b]
    cdef double na1 = <double>(h.size[a] - 1)
    cdef double nb1 = <double>(h.size[b] + 1)
    cdef double ma = 0.0, mb = 0.0, fa, fb, us, xj
    if h.rigorous:
        ma = _cmax(ca, d)
        mb = _cmax(cb, d)
    for j in range(d):
        xj = _ld(x, h.mu, j)
        ca[j] = (ca[j] * na - xj) / na1
        cb[j] = (cb[j] * nb + xj) / nb1
    _bump(h, a)
    _bump(h, b)
    if h.rigorous:      # radius propagation (§3.1(e) 2)
        fa = na / na1
        fb = nb / nb1
        us = U * h.sd
        h.err[a] = ((h.err[a] * fa) + (us * ((ma * fa) + (2.0001 * _cmax(ca, d))))) * INFL_ERR
        h.err[b] = ((h.err[b] * fb) + (us * ((mb * fb) + (2.0001 * _cmax(cb, d))))) * INFL_ERR
    h.size[a] -= 1
    h.size[b] += 1
    _factors(h.size[a], &h.grow[a], &h.shrink[a])
    _factors(h.size[b], &h.grow[b], &h.shrink[b])
    h.lab[i] = b
    h.second[i] = a
    if h.cycle:
        h.hash ^= _z(h, i, a) ^ _z(h, i, b)


cdef inline bint _is_live(HW* h, int64_t l) noexcept nogil:
    """[HW-7] 2-3 at the current visit h.v (pass > 1)."""
    return h.tq[l] != 0 or h.v - h.changed_at[l] < h.m


# --- one optimal visit ----------------------------------------------------------
cdef bint _optimal_visit(HW* h, const floating* X, int64_t i, bint all_live) noexcept nogil:
    """[HW-8] for point i on the sequential sums; returns True if it was
    transferred."""
    cdef int64_t a = h.lab[i]
    cdef int64_t b0, b, l
    cdef const floating* x
    cdef double Da, Db, s, R, T, r_i, thr
    cdef bint home_live, test
    if h.size[a] <= 1:
        return False
    x = X + i * h.d
    b0 = h.second[i]
    b = b0
    home_live = all_live or h.live_rule == LIVE_OFF or _is_live(h, a)
    Da = _dist(h, x, h.C + a * h.d)
    Db = _dist(h, x, h.C + b0 * h.d)
    R = Db * h.grow[b0]
    for l in range(h.k):
        if l == a or l == b0:
            continue
        if not home_live:
            if h.live_rule == LIVE_EXACT:
                test = _is_live(h, l)
            else:                                 # burkardt: the running best
                test = _is_live(h, b)
            if not test:
                continue
        T = R / h.grow[l]
        if _dist_below(h, x, h.C + l * h.d, T, &s):
            R = s * h.grow[l]
            b = l
            Db = s
    if not h.rigorous:
        r_i = _r_i(h, Da * h.shrink[a])
        if not (R < r_i):
            h.second[i] = b
            return False
    else:
        # §3.1(e) 5: exactly one test, for the scan's candidate b; if it is not
        # certainly better the point stays (q_i := b), no other candidate is
        # tested and the published comparison is not evaluated
        thr = _cost_lo(h, h.shrink[a], Da, _rho(h, a)) * (1.0 - h.tau)
        if not (_cost_hi(h, h.grow[b], Db, _rho(h, b)) < thr):
            h.second[i] = b
            return False
    _move(h, X, i, a, b)
    h.changed_at[a] = h.v
    h.changed_at[b] = h.v
    h.n_opt += 1
    return True


cdef bint _optimal_visit_iv(HW* h, const floating* X, int64_t i, bint all_live) noexcept nogil:
    """``_optimal_visit`` decided on enclosures (the same decisions)."""
    cdef int64_t a = h.lab[i]
    cdef int64_t b0, b, l
    cdef Py_ssize_t d = h.d
    cdef const floating* x
    cdef IV A, B, L
    cdef double gb, g, Thi, sa
    cdef bint home_live, test
    if h.size[a] <= 1:
        return False
    x = X + i * d
    b0 = h.second[i]
    b = b0
    home_live = all_live or h.live_rule == LIVE_OFF or _is_live(h, a)
    _own(h, x, i, a, &A)
    _enclose(h, x, h.C + b0 * d, INFINITY, &B)
    gb = h.grow[b0]
    for l in range(h.k):
        if l == a or l == b0:
            continue
        if not home_live:
            if h.live_rule == LIVE_EXACT:
                test = _is_live(h, l)
            else:                                 # burkardt: the running best
                test = _is_live(h, b)
            if not test:
                continue
        # published: D-hat_l < T = fl(fl(D-hat_b a+_b) / a+_l)
        g = h.grow[l]
        Thi = (B.hi * gb) / g
        if not _enclose(h, x, h.C + l * d, Thi, &L):
            continue
        if not (L.hi < (B.lo * gb) / g):
            if L.lo >= Thi:
                continue
            _exact(h, x, h.C + l * d, &L)
            _exact(h, x, h.C + b * d, &B)
            if not (L.lo < (B.lo * gb) / g):
                continue
        b = l
        B = L
        gb = g
    if not h.rigorous:
        # R = fl(D-hat_b a+_b) < r_i
        sa = h.shrink[a]
        if not (B.hi * gb < _r_i(h, A.lo * sa)):
            if B.lo * gb >= _r_i(h, A.hi * sa):
                h.second[i] = b
                return False
            _own_exact(h, x, i, a, &A)
            _exact(h, x, h.C + b * d, &B)
            if not (B.lo * gb < _r_i(h, A.lo * sa)):
                h.second[i] = b
                return False
    elif not _rule_iv(h, x, i, a, b, &A, &B):
        h.second[i] = b
        return False
    _move(h, X, i, a, b)
    h.changed_at[a] = h.v
    h.changed_at[b] = h.v
    h.n_opt += 1
    return True


# --- one quick visit -------------------------------------------------------------
cdef inline void _quick_move(HW* h, const floating* X, int64_t i, int64_t a, int64_t b,
                             int64_t t) noexcept nogil:
    _move(h, X, i, a, b)
    h.recent_until[a] = h.m + t
    h.recent_until[b] = h.m + t
    h.tq[a] = 1
    h.tq[b] = 1
    h.n_quick += 1


cdef bint _quick_visit(HW* h, const floating* X, int64_t i, int64_t t) noexcept nogil:
    """[HW-14] 1-3 for point i at quick visit t (sequential sums)."""
    cdef int64_t a = h.lab[i]
    cdef int64_t b = h.second[i]
    cdef const floating* x
    cdef double Da, s, r_i, T
    if h.size[a] <= 1:
        return False
    if not (t < h.recent_until[a] or t < h.recent_until[b]):
        return False
    x = X + i * h.d
    Da = _dist(h, x, h.C + a * h.d)
    # the published strict test (also in the robust preset, §3.1(e) 6) ...
    r_i = _r_i(h, Da * h.shrink[a])
    T = r_i / h.grow[b]
    if not _dist_below(h, x, h.C + b * h.d, T, &s):
        return False
    # ... and, rigorous, the rule
    if h.rigorous and not (_cost_hi(h, h.grow[b], s, _rho(h, b))
                           < _cost_lo(h, h.shrink[a], Da, _rho(h, a)) * (1.0 - h.tau)):
        return False
    _quick_move(h, X, i, a, b, t)
    return True


cdef bint _quick_visit_iv(HW* h, const floating* X, int64_t i, int64_t t) noexcept nogil:
    """``_quick_visit`` decided on enclosures (the same decisions)."""
    cdef int64_t a = h.lab[i]
    cdef int64_t b = h.second[i]
    cdef const floating* x
    cdef const double* cb
    cdef IV A, L
    cdef double sa, g, Thi
    if h.size[a] <= 1:
        return False
    if not (t < h.recent_until[a] or t < h.recent_until[b]):
        return False
    x = X + i * h.d
    cb = h.C + b * h.d
    # published: D-hat_b < T = fl(r_i / a+_b)
    sa = h.shrink[a]
    g = h.grow[b]
    _own(h, x, i, a, &A)
    Thi = _r_i(h, A.hi * sa) / g
    if not _enclose(h, x, cb, Thi, &L):
        return False
    if not (L.hi < _r_i(h, A.lo * sa) / g):
        if L.lo >= Thi:
            return False
        _own_exact(h, x, i, a, &A)
        _exact(h, x, cb, &L)
        if not (L.lo < _r_i(h, A.lo * sa) / g):
            return False
    if h.rigorous and not _rule_iv(h, x, i, a, b, &A, &L):
        return False
    _quick_move(h, X, i, a, b, t)
    return True


cdef int _iterate(HW* h, const floating* X, int64_t* moves, Screen* mode) noexcept nogil:
    """One iteration: optimal pass, then the quick stage.  Returns
    S_CONTINUE, 0 (converged), 4 (cap), 5 (safety), 6 (cycle) or -1 (OOM)."""
    cdef int64_t pos, i, l, base, t, quick_calm, pass_moves = 0, sweep_moves
    cdef bint all_live, moved
    cdef hkc_rng r
    cdef int rec
    h.it += 1
    moves[0] = 0
    if h.order == ORDER_RESHUFFLE:
        for pos in range(h.m):
            h.perm[pos] = pos
        hkc_rng_seed(&r, hkc_derive_seed(h.order_key, <uint64_t>(h.it - 1)))
        hkc_rng_shuffle(&r, h.perm, h.m)
    all_live = h.it == 1 or h.order == ORDER_RESHUFFLE
    base = h.v
    # ---- optimal-transfer pass -------------------------------------------------
    for pos in range(h.m):
        i = h.perm[pos]
        h.v += 1
        if Screen is ScreenOn:
            moved = _optimal_visit_iv(h, X, i, all_live)
        else:
            moved = _optimal_visit(h, X, i, all_live)
        if moved:
            pass_moves += 1
            h.calm = 0
        else:
            h.calm += 1
            if h.order != ORDER_RESHUFFLE and h.calm >= h.m:      # [HW-11]
                moves[0] = pass_moves
                return 0
    moves[0] = pass_moves
    if h.order == ORDER_RESHUFFLE and pass_moves == 0:
        return 0
    if h.cycle and pass_moves > 0:
        rec = _record(h)
        if rec != 0:
            return 6 if rec > 0 else -1
    if not h.quick:
        return S_CONTINUE
    # ---- quick-transfer stage ----------------------------------------------------
    h.n_qstages += 1
    for l in range(h.k):
        h.tq[l] = 0
        h.recent_until[l] = h.changed_at[l] - base if h.changed_at[l] > base else 0
    t = 0
    quick_calm = 0
    sweep_moves = 0
    pos = 0
    while True:
        t += 1
        if h.cap > 0 and t >= h.cap:                      # [HW-17]: cap wins a tie
            h.n_qsteps += t
            return 4
        if h.safety > 0 and t >= h.safety:
            h.n_qsteps += t
            return 5
        i = h.perm[pos]
        if Screen is ScreenOn:
            moved = _quick_visit_iv(h, X, i, t)
        else:
            moved = _quick_visit(h, X, i, t)
        h.n_qvisits += 1
        if moved:
            quick_calm = 0
            h.calm = 0
            sweep_moves += 1
            moves[0] += 1
        else:
            quick_calm += 1
            if quick_calm >= h.m:                          # [HW-14] 4
                break
        pos += 1
        if pos == h.m:
            pos = 0
            if h.cycle and sweep_moves > 0:
                rec = _record(h)
                if rec != 0:
                    h.n_qsteps += t
                    return 6 if rec > 0 else -1
            sweep_moves = 0
    h.n_qsteps += t
    if h.k == 2:                                           # [HW-15]
        return 0
    return S_CONTINUE


# --- starts ---------------------------------------------------------------------
cdef void _start_centers(HW* h, const floating* X, const double* Z) noexcept nogil:
    """[HW-4]: nearest and second-nearest initial centre (lowest index on
    ties), on enclosures when ``h.fast`` (the same decisions)."""
    cdef Py_ssize_t i, l
    cdef Py_ssize_t d = h.d
    cdef double s, best, nxt
    cdef int64_t lb, sec
    cdef const floating* x
    cdef IV Bv, Nv, S
    for l in range(h.k):
        h.size[l] = 0
    for i in range(h.m):
        x = X + i * d
        if h.fast:
            _enclose(h, x, Z, INFINITY, &Bv)
            _enclose(h, x, Z + d, INFINITY, &S)
            if _iv_lt(h, x, Z + d, &S, Z, &Bv):
                Nv = Bv
                sec = 0
                Bv = S
                lb = 1
            else:
                Nv = S
                sec = 1
                lb = 0
            for l in range(2, h.k):
                # D-hat_l >= nxt changes nothing
                if not _enclose(h, x, Z + l * d, Nv.hi, &S):
                    continue
                if not _iv_lt(h, x, Z + l * d, &S, Z + sec * d, &Nv):
                    continue
                if _iv_lt(h, x, Z + l * d, &S, Z + lb * d, &Bv):
                    Nv = Bv
                    sec = lb
                    Bv = S
                    lb = l
                else:
                    Nv = S
                    sec = l
        else:
            best = _dist(h, x, Z)
            lb = 0
            s = _dist(h, x, Z + d)
            if s < best:
                nxt = best
                sec = 0
                best = s
                lb = 1
            else:
                nxt = s
                sec = 1
            for l in range(2, h.k):
                # s >= nxt (>= best) changes nothing
                if not _dist_below(h, x, Z + l * d, nxt, &s):
                    continue
                if s < best:
                    nxt = best
                    sec = lb
                    best = s
                    lb = l
                elif s < nxt:
                    nxt = s
                    sec = l
        h.lab[i] = lb
        h.second[i] = sec
        h.size[lb] += 1


cdef void _start_labels(HW* h, const floating* X) noexcept nogil:
    """Partition start: centres = partition means, ``q_i`` = the nearest other
    partition mean (lowest index on ties)."""
    cdef Py_ssize_t i, l
    cdef Py_ssize_t d = h.d
    cdef double s, best
    cdef int64_t sec
    cdef const floating* x
    cdef IV Bv, S
    _means(h, X)
    for i in range(h.m):
        x = X + i * d
        best = INFINITY
        sec = -1
        for l in range(h.k):
            if l == h.lab[i]:
                continue
            if h.fast:
                if sec < 0:
                    _enclose(h, x, h.C + l * d, INFINITY, &Bv)
                elif not _enclose(h, x, h.C + l * d, Bv.hi, &S):
                    continue
                elif _iv_lt(h, x, h.C + l * d, &S, h.C + sec * d, &Bv):
                    Bv = S
                else:
                    continue
            else:
                if sec < 0:
                    s = _dist(h, x, h.C + l * d)
                elif not _dist_below(h, x, h.C + l * d, best, &s):
                    continue
                best = s
            sec = l
        h.second[i] = sec


cdef void _finish(HW* h, const floating* X, double* W, double** cols, Py_ssize_t B) noexcept nogil:
    """[HW-20]: centres recomputed from the partition and the within sums of
    squares, accumulated coordinate-major (B coordinates at a time, written
    into the scratch columns cols[0..B-1] of m values each)."""
    cdef Py_ssize_t i, j0, jj, Bc
    cdef Py_ssize_t m = h.m
    cdef Py_ssize_t d = h.d
    cdef const floating* x
    cdef double t
    _means(h, X)
    j0 = 0
    while j0 < d:
        Bc = B if j0 + B <= d else d - j0
        for i in range(m):
            x = X + i * d
            for jj in range(Bc):
                t = _ld(x, h.mu, j0 + jj) - h.C[h.lab[i] * d + j0 + jj]
                cols[jj][i] = t * t
        for jj in range(Bc):
            for i in range(m):
                W[h.lab[i]] = W[h.lab[i]] + cols[jj][i]
        j0 += Bc


cdef class HWExt:
    """State of one Hartigan-Wong run with the extensions (see the module
    docstring).  ``X``: (m, d) C-contiguous, float64 (engine coordinates) or
    float32 (read as ``fl64(x) - mu`` without a copy; ``mu`` = None: no
    centring).  The switches (keyword arguments): ``quick_transfer``,
    ``live_sets`` ("exact", "burkardt", "off"), ``qtran_cap`` (0: none),
    ``safety`` (0: none; checked after the cap, which wins a tie, [HW-17]), ``order`` ("index", "permutation", "reshuffle"),
    ``order_key``, ``rigorous``, ``tie_tol`` (removal cost lowered to
    ``(1 - tie_tol) r``; 0 with ``rigorous``), ``cycle_detection``,
    ``shifted`` (centred coordinates: the centring term of the error
    radius), ``fast_distances``."""
    cdef HW h
    cdef object X_ref
    cdef object mu_ref
    cdef object arrays
    cdef public bint started

    def __cinit__(self):
        memset(&self.h, 0, sizeof(HW))

    def __init__(self, X, Py_ssize_t k, mu=None, *, bint quick_transfer=True,
                 str live_sets="exact", qtran_cap=0, safety=0, str order="index",
                 order_key=0, bint rigorous=False, double tie_tol=0.0,
                 bint cycle_detection=False, bint shifted=False, bint fast_distances=True):
        cdef HW* h = &self.h
        cdef hkc_rng r
        cdef double g
        cdef const double[:, ::1] X64
        cdef const float[:, ::1] X32
        cdef const double[::1] vmu
        cdef Py_ssize_t m, d
        if getattr(X, "dtype", None) == np.float32:
            X32 = X
            m = X32.shape[0]
            d = X32.shape[1]
            h.f32 = True
            if m > 0 and d > 0:
                h.X = &X32[0, 0]
        else:
            X64 = X
            m = X64.shape[0]
            d = X64.shape[1]
            h.f32 = False
            if m > 0 and d > 0:
                h.X = &X64[0, 0]
        if m < 2 or d < 1 or not 1 < k < m:
            raise ValueError("HWExt needs 1 < k < m and d >= 1")
        self.X_ref = X
        if h.f32:
            mu_a = np.zeros(d) if mu is None else np.ascontiguousarray(mu, dtype=np.float64)
            if mu_a.shape != (d,):
                raise ValueError("mu: wrong shape")
            self.mu_ref = mu_a
            vmu = mu_a
            h.mu = &vmu[0]
        h.m = m
        h.d = d
        h.k = k
        A = {
            "perm": np.arange(m, dtype=np.int64),
            "lab": np.zeros(m, dtype=np.int64),
            "second": np.zeros(m, dtype=np.int64),
            "size": np.zeros(k, dtype=np.int64),
            "C": np.zeros((k, d), dtype=np.float64),
            "grow": np.zeros(k, dtype=np.float64),
            "shrink": np.zeros(k, dtype=np.float64),
            "err": np.zeros(k, dtype=np.float64),
            "changed_at": np.zeros(k, dtype=np.int64),
            "recent_until": np.zeros(k, dtype=np.int64),
            "tq": np.zeros(k, dtype=np.int8),
            "cver": np.zeros(k, dtype=np.int64),
            "dver": np.full(m, -1, dtype=np.int64),
            "dlo": np.zeros(m, dtype=np.float64),
            "dhi": np.zeros(m, dtype=np.float64),
        }
        self.arrays = A
        cdef int64_t[::1] v_perm = A["perm"]
        cdef int64_t[::1] v_lab = A["lab"]
        cdef int64_t[::1] v_second = A["second"]
        cdef int64_t[::1] v_size = A["size"]
        cdef double[:, ::1] v_C = A["C"]
        cdef double[::1] v_grow = A["grow"]
        cdef double[::1] v_shrink = A["shrink"]
        cdef double[::1] v_err = A["err"]
        cdef int64_t[::1] v_ch = A["changed_at"]
        cdef int64_t[::1] v_re = A["recent_until"]
        cdef int8_t[::1] v_tq = A["tq"]
        cdef int64_t[::1] v_cver = A["cver"]
        cdef int64_t[::1] v_dver = A["dver"]
        cdef double[::1] v_dlo = A["dlo"]
        cdef double[::1] v_dhi = A["dhi"]
        h.perm = &v_perm[0]
        h.lab = &v_lab[0]
        h.second = &v_second[0]
        h.size = &v_size[0]
        h.C = &v_C[0, 0]
        h.grow = &v_grow[0]
        h.shrink = &v_shrink[0]
        h.err = &v_err[0]
        h.changed_at = &v_ch[0]
        h.recent_until = &v_re[0]
        h.tq = &v_tq[0]
        h.cver = &v_cver[0]
        h.dver = &v_dver[0]
        h.dlo = &v_dlo[0]
        h.dhi = &v_dhi[0]
        h.quick = quick_transfer
        if live_sets not in _LIVE_RULES:
            raise ValueError(f"unknown live_sets: {live_sets!r}")
        h.live_rule = _LIVE_RULES[live_sets]
        h.cap = int(qtran_cap)
        h.safety = int(safety)
        if order not in _ORDERS:
            raise ValueError(f"unknown order: {order!r}")
        h.order = _ORDERS[order]
        h.order_key = <uint64_t>int(order_key)
        if h.order == ORDER_PERMUTATION:
            hkc_rng_seed(&r, hkc_derive_seed(h.order_key, 0))
            hkc_rng_shuffle(&r, h.perm, m)
        h.rigorous = rigorous
        h.tau = tie_tol
        if not 0.0 <= h.tau < 1.0:
            raise ValueError("tie_tol must be in [0, 1)")
        # constants (§3.1(e) 1); X_m over the rows given to the engine
        with nogil:
            if h.f32:
                h.Xm = _absmax(h, <const float*>h.X)
            else:
                h.Xm = _absmax(h, <const double*>h.X)
        h.sd = sqrt(<double>d) * INFL_4U
        g = ((d + 8) * U) * 1.01
        h.gm = 1.0 - g
        h.gp = 1.0 + g
        h.td = (d + 1) * 2.0 ** -1070
        h.sigma = ((2.0 * U * h.sd) * h.Xm) * INFL_10 if shifted else 0.0
        h.fast = fast_distances and d >= FAST_MIN_D
        h.cf_lo = 1.0 - ((2 * d + 4) * U) * 1.01
        h.cf_hi = 1.0 + ((2 * d + 4) * U) * 1.01
        h.clock = 0
        h.cycle = cycle_detection
        h.zkey = 0x9E3779B97F4A7C15
        self.started = False

    def __dealloc__(self):
        free(self.h.table)
        self.h.table = NULL

    def start_from_centers(self, const double[:, ::1] centers):
        """[HW-4]/[HW-5].  Returns False (fault 1) if a cluster is empty: the
        labels are then the initial assignment."""
        cdef HW* h = &self.h
        cdef Py_ssize_t l
        if centers.shape[0] != h.k or centers.shape[1] != h.d:
            raise ValueError("centers: wrong shape")
        with nogil:
            if h.f32:
                _start_centers(h, <const float*>h.X, &centers[0, 0])
            else:
                _start_centers(h, <const double*>h.X, &centers[0, 0])
        for l in range(h.k):
            if h.size[l] == 0:
                return False
        self._finish_start()
        return True

    def start_from_labels(self, labels):
        """Partition start (extension): ``q_i`` = the nearest other partition
        mean (lowest index on ties)."""
        cdef HW* h = &self.h
        lab = np.asarray(labels, dtype=np.int64)
        if lab.shape != (h.m,) or lab.min() < 0 or lab.max() >= h.k:
            raise ValueError("labels: wrong shape or range")
        cnt = np.bincount(lab, minlength=h.k)
        if cnt.min() == 0:
            raise ValueError("initial partition has an empty cluster")
        self.arrays["lab"][:] = lab
        self.arrays["size"][:] = cnt
        with nogil:
            if h.f32:
                _start_labels(h, <const float*>h.X)
            else:
                _start_labels(h, <const double*>h.X)
        self._finish_start()
        return True

    cdef _finish_start(self):
        cdef HW* h = &self.h
        cdef Py_ssize_t i
        with nogil:
            if h.f32:
                _init_state(h, <const float*>h.X)
            else:
                _init_state(h, <const double*>h.X)
            h.v = 0
            h.calm = 0
            h.it = 0
            h.hash = 0
            if h.cycle:
                for i in range(h.m):
                    h.hash ^= _z(h, i, h.lab[i])
        if h.cycle and _record(h) < 0:      # the start partition counts too
            raise MemoryError()
        self.started = True

    def iterate(self):
        """One iteration.  Returns ``(status, moves)``: status ``None``
        (continue), 0 converged, 4 cap, 5 safety limit, 6 cycle."""
        cdef int st
        cdef int64_t moves = 0
        cdef HW* h = &self.h
        if not self.started:
            raise RuntimeError("start the run first")
        with nogil:
            if h.f32:
                if h.fast:
                    st = _iterate(h, <const float*>h.X, &moves, <ScreenOn*>NULL)
                else:
                    st = _iterate(h, <const float*>h.X, &moves, <ScreenOff*>NULL)
            else:
                if h.fast:
                    st = _iterate(h, <const double*>h.X, &moves, <ScreenOn*>NULL)
                else:
                    st = _iterate(h, <const double*>h.X, &moves, <ScreenOff*>NULL)
        if st == -1:
            raise MemoryError()
        return (None if st == S_CONTINUE else int(st)), int(moves)

    def finish(self):
        """[HW-20]: centres recomputed from the partition and the within sums
        of squares, accumulated coordinate-major.  Returns ``(centers,
        withinss)``.  Ends the run: iterate() needs a new start afterwards."""
        cdef HW* h = &self.h
        cdef Py_ssize_t B, m = h.m, d = h.d
        W_arr = np.zeros(h.k, dtype=np.float64)
        cdef double[::1] W = W_arr
        cdef double* cols[64]
        cdef double[::1] buf
        cdef Py_ssize_t c
        # scratch columns: a buffer of up to 2 MiB when it holds at least 4
        # columns, else the 4 per-point arrays that are dead after the run
        # (second, dver, dlo, dhi): no allocation proportional to m.  The
        # cache of own-centre enclosures is invalidated afterwards and a new
        # start is required before iterate().
        B = min((2 << 20) // (8 * m), d, 64)
        spare = B < 4 and B < d
        if spare:
            B = min(4, d)
            cols[0] = <double*>h.second
            cols[1] = <double*>h.dver
            cols[2] = h.dlo
            cols[3] = h.dhi
        else:
            buf_arr = np.empty(max(B, 1) * m, dtype=np.float64)
            buf = buf_arr
            for c in range(B):
                cols[c] = &buf[c * m]
        with nogil:
            if h.f32:
                _finish(h, <const float*>h.X, &W[0], cols, B)
            else:
                _finish(h, <const double*>h.X, &W[0], cols, B)
        if spare:
            self.arrays["dver"][:] = -1
            self.started = False
        return self.arrays["C"].copy(), W_arr

    @property
    def labels(self):
        return self.arrays["lab"]

    @property
    def iteration(self):
        return int(self.h.it)

    @property
    def counters(self):
        return {
            "n_optimal_transfers": int(self.h.n_opt),
            "n_quick_transfers": int(self.h.n_quick),
            "n_quick_steps": int(self.h.n_qsteps),
            "n_quick_visits": int(self.h.n_qvisits),
            "n_quick_stages": int(self.h.n_qstages),
            "n_dist_exact": int(self.h.n_dist),
            "n_dist_fast": int(self.h.n_fast),
            "n_dist_cached": int(self.h.n_cached),
        }
