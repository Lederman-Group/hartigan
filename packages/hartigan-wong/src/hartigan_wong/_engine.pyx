# cython: language_level=3, boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True, nonecheck=False, embedsignature=True
# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Compiled Hartigan-Wong engine (clean-room, written from
``specs/HARTIGAN_WONG_SPEC.md`` of the hartigan repository).

One function, :func:`run`, executes the algorithm with explicit switches
(quick-transfer stage on/off, live-set rule, step cap, safety limit) in the
working precision given by the dtype of the arrays (``float64`` = binary64,
``float32`` = binary32).  It is the building block of
:func:`hartigan_wong.kmeans_hw` and is meant to be reused by sibling packages;
it does no input validation beyond shapes and dtypes.

Arithmetic contract (spec section 2): every rounded operation that produces a
stored or reported value, and every comparison that decides a step of the
algorithm, gives exactly the result of the spec's operation order; the
extension is compiled with ``-ffp-contract=off`` (no fused multiply-add) and
without fast-math.

Speed without changing a single decision:

* the points are stored row-major (point-contiguous);
* **certified fast distances** (moderate and large ``d``): a distance that is only
  *compared* is first summed in another order (SIMD accumulators; AVX-512 /
  AVX2 / SSE2 / NEON chosen at run time), which gives an interval proven to
  contain the exact left-to-right value of [HW-1] (see ``_kernels.h``).  The
  comparison is decided on the intervals; only when they overlap are the
  exact values computed (and then cached, for removal costs).  Rounded
  multiplication and division by positive factors are monotone, so intervals
  propagate through ``R = delta * a+`` and ``T = R / a+`` exactly;
* small ``d``: exact sums only, eight candidate clusters at a time as SIMD
  lanes (``CB[block][j][lane]``, each lane the exact sum of [HW-1]);
* distance sums compared with a bound are abandoned once a (certified) lower
  bound reaches it ([HW-1] allows it).

Bookkeeping encoding (spec section 6a leaves it free):

* ``changed_at[l]``: global optimal-visit number of the last transfer into or
  out of cluster ``l`` at an optimal visit; ``l`` is live through [HW-7] 3 at
  visit ``v`` iff ``v - changed_at[l] < m``;
* ``touched_in_quick[l]``: ``l`` changed in the quick-transfer stage that
  precedes the current pass ([HW-7] 2);
* ``recent_until[l]``: during a quick-transfer stage, cluster ``l`` is recent
  at quick visit ``t`` iff ``t < recent_until[l]`` ([HW-13]); it is the
  combined "w" clock of [HW-13] of the last change;
* ``calm`` / ``quiet``: numbers of consecutive transfer-free optimal /
  quick visits ([HW-11], [HW-14] 4);
* removal costs ``r_i`` ([HW-2]) are cached (as an interval, exact when its
  ends coincide) with a per-cluster revision number: the cache is used while
  the revision of ``p_i`` is unchanged, which yields exactly the value a
  fresh computation would give.
"""

from cython cimport floating
from libc.stdint cimport int8_t, int64_t
from libc.math cimport INFINITY, nextafter, nextafterf
from libc.stdlib cimport malloc, free
from libc.string cimport memset

import os

import numpy as np

__all__ = [
    "FAST_SCAN_ANY_K_D",
    "FAST_SCAN_MAX_K",
    "FAST_SCAN_MIN_D",
    "FAST_SINGLE_MIN_D",
    "LIVE_BURKARDT",
    "LIVE_EXACT",
    "LIVE_OFF",
    "all_finite",
    "column_major_sq_sum_r",
    "kernels_vectorized",
    "long_double_digits",
    "long_double_sum",
    "run",
    "set_simd_level",
    "simd_level",
    "single_cluster_r",
]

LIVE_OFF = 0
LIVE_EXACT = 1
LIVE_BURKARDT = 2

#: ``fast_distances="auto"``: smallest dimension for which single distances
#: (to ``q_i``, removal costs, quick-transfer tests) use the certified fast
#: sums (below, the exact sequential sums are as fast)
FAST_SINGLE_MIN_D = 64
#: ``fast_distances="auto"``: candidate scans and the initial assignment use
#: the certified fast sums when ``d >= FAST_SCAN_MIN_D`` and
#: ``k <= FAST_SCAN_MAX_K``, or when ``d >= FAST_SCAN_ANY_K_D``; else the exact
#: lane kernels, which are as fast there (measured on one x86-64 machine).  The
#: last two are pairs (with AVX-512, otherwise).
FAST_SCAN_MIN_D = 128
FAST_SCAN_MAX_K = (16, 40)
FAST_SCAN_ANY_K_D = (2048, 512)

# result slots of the int64 ``stats`` array
cdef enum:
    ST_ITER = 0          # iteration index at exit
    ST_OPT_MOVES = 1     # transfers made at optimal visits
    ST_QUICK_MOVES = 2   # transfers made at quick visits
    ST_OPT_VISITS = 3    # optimal visits processed
    ST_QUICK_VISITS = 4  # quick visits processed
    ST_QUICK_STAGES = 5  # quick-transfer stages started
    ST_FAST = 6          # fast (certified) distance evaluations
    ST_UNDECIDED = 7     # comparisons the intervals could not decide
    ST_EXACT = 8         # exact sums computed because of them
    N_STATS = 9

# Scratch budget (bytes) for the coordinate-major final sums: a column group
# small enough to stay in L2 while it is gathered (2 MiB was fastest from
# m = 1e3, d = 1e4 to m = 1e6, d = 2); at least one cache line of columns
# (8 doubles / 16 floats) is gathered per pass anyway (buffer 64 bytes x m).
cdef Py_ssize_t _SCRATCH_BYTES = 2 << 20


cdef extern from "float.h":
    int LDBL_MANT_DIG
    double DBL_EPSILON
    float FLT_EPSILON


# Row types: ``xfloat`` is the dtype of the data rows, ``floating`` the
# working precision.  Supported pairs: (double, double) = binary64 on
# binary64 rows; (float, float) = binary32; (float, double) = binary64
# arithmetic reading binary32 rows as fl(fl64(x_j) - mu_j) without a copy
# (``mu`` = 0 gives fl64(x_j) itself).  (double, float) is rejected by
# :func:`run` (the binary32 flavour rounds binary64 data to a binary32 copy).
ctypedef fused xfloat:
    float
    double


cdef extern from "_kernels.h" nogil:
    int HW_LANES
    int hw_kernels_vectorized()
    int hw_fast_f64(const double* x, const double* c, Py_ssize_t d, double klo,
                    double tiny, double stop_at, double* out)
    int hw_fast_x32(const float* x, const double* mu, const double* c, Py_ssize_t d,
                    double klo, double tiny, double stop_at, double* out)
    int hw_fast_f32(const float* x, const float* c, Py_ssize_t d, float klo,
                    float tiny, float stop_at, float* out)
    unsigned hw_lanes_f64(int g, const double* x, const double* blk, Py_ssize_t d,
                          const double* bound, double* out, int abandon)
    unsigned hw_lanes_x32(int g, const float* x, const double* mu, const double* blk,
                          Py_ssize_t d, const double* bound, double* out, int abandon)
    unsigned hw_lanes_f32(int g, const float* x, const float* blk, Py_ssize_t d,
                          const float* bound, float* out, int abandon)
    int hw_lanes_blocks(int f32)
    int hw_set_isa(int level)
    int hw_get_isa()
    int hw_isa_supported()


# ---------------------------------------------------------------------------
# arithmetic kernels ([HW-1], [HW-9])
# ---------------------------------------------------------------------------
cdef inline floating _xv(const xfloat* x, const double* mu, Py_ssize_t j,
                         floating zero) noexcept nogil:
    """Coordinate ``j`` of the row ``x`` in the working precision (``zero``
    only selects it): ``x[j]``, or fl(fl64(x_j) - mu_j) for binary32 rows in
    binary64 (the conversion is exact: the value a binary64 copy of the rows
    with ``mu`` subtracted holds; ``mu`` NULL: no offset, fl64(x_j))."""
    if xfloat is float and floating is double:
        if mu == NULL:
            return <double>x[j]
        return <double>x[j] - mu[j]
    else:
        return <floating>x[j]


cdef inline floating _sqdist(const xfloat* x, const double* mu, const floating* c,
                             Py_ssize_t d) noexcept nogil:
    """delta(x, c): squared differences accumulated left to right from +0."""
    cdef floating s = 0
    cdef floating t
    cdef Py_ssize_t j
    for j in range(d):
        t = _xv(x, mu, j, <floating>0) - c[j]
        s = s + t * t
    return s


cdef inline void _sqdist2(const xfloat* x, const double* mu, const floating* c0,
                          const floating* c1, Py_ssize_t d, floating* s0out,
                          floating* s1out) noexcept nogil:
    """delta(x, c0) and delta(x, c1) computed side by side (two independent
    left-to-right sums, [HW-1])."""
    cdef floating s0 = 0
    cdef floating s1 = 0
    cdef floating t0, t1, xj
    cdef Py_ssize_t j
    for j in range(d):
        xj = _xv(x, mu, j, <floating>0)
        t0 = xj - c0[j]
        t1 = xj - c1[j]
        s0 = s0 + t0 * t0
        s1 = s1 + t1 * t1
    s0out[0] = s0
    s1out[0] = s1


cdef inline bint _sqdist_below(const xfloat* x, const double* mu,
                               const floating* c, Py_ssize_t d, floating bound,
                               floating* out) noexcept nogil:
    """True iff delta(x, c) < bound (then ``out`` = delta).  The partial sums
    of non-negative rounded terms never decrease, so the accumulation may stop
    once a partial sum reaches ``bound`` (checked every 8 terms)."""
    cdef floating s = 0
    cdef floating t
    cdef Py_ssize_t j = 0
    cdef Py_ssize_t stop
    while j < d:
        stop = j + 8
        if stop > d:
            stop = d
        while j < stop:
            t = _xv(x, mu, j, <floating>0) - c[j]
            s = s + t * t
            j += 1
        if s >= bound:
            return False
    out[0] = s
    return True


cdef inline unsigned _lanesG(int G, const xfloat* x, const double* mu,
                             const floating* blk, Py_ssize_t d,
                             const floating* bound, floating* out,
                             bint abandon) noexcept nogil:
    """Distances from ``x`` to the ``8 G`` clusters of ``G`` consecutive
    interleaved blocks (``blk[8 j + r]`` = coordinate ``j`` of lane ``r``;
    ``G`` from :func:`_lane_blocks`: wider vectors on AVX2 / AVX-512), each
    lane summed exactly as [HW-1] (C kernels in ``_kernels.h``: SIMD across
    lanes, never across the terms of one sum).  With ``abandon`` returns the
    mask of the lanes whose complete sum is below ``bound[r]`` (stopping
    early once no lane can be); without, computes all sums."""
    if xfloat is double and floating is double:
        return hw_lanes_f64(G, x, blk, d, bound, out, abandon)
    elif xfloat is float and floating is double:
        return hw_lanes_x32(G, x, mu, blk, d, bound, out, abandon)
    elif xfloat is float and floating is float:
        return hw_lanes_f32(G, x, blk, d, bound, out, abandon)
    else:
        return 0                                # (double, float): unused


cdef inline int _lane_blocks(floating dummy, Py_ssize_t k) noexcept nogil:
    """Blocks per lanes call: the wide kernel of the selected ISA when ``k``
    fills more than half of its lanes, else one block (8 lanes)."""
    cdef int G
    if floating is double:
        G = hw_lanes_blocks(0)
    else:
        G = hw_lanes_blocks(1)
    if k <= 4 * G:
        G = 1
    return G


cdef inline bint _interval(const xfloat* x, const double* mu, const floating* c,
                           Py_ssize_t d,
                           floating klo, floating khi, floating tiny,
                           floating stop_at, floating* lo, floating* hi,
                           int64_t* stats) noexcept nogil:
    """An interval ``[lo, hi]`` that contains delta(x, c) of [HW-1] (exact
    when ``lo == hi``), from the certified fast sum.  Returns False (``lo``,
    ``hi`` unset) when ``delta >= stop_at`` is certain.  Outside the range
    where the error bound is proven (a fast value that is subnormal-small or
    not finite), the exact sum is computed instead."""
    cdef floating s
    cdef floating v = 0
    cdef int ok = 0
    if xfloat is double and floating is double:
        ok = hw_fast_f64(x, c, d, klo, tiny, stop_at, &v)
    elif xfloat is float and floating is double:
        ok = hw_fast_x32(x, mu, c, d, klo, tiny, stop_at, &v)
    elif xfloat is float and floating is float:
        ok = hw_fast_f32(x, c, d, klo, tiny, stop_at, &v)
    stats[ST_FAST] += 1
    if not ok:
        return False
    if v == 0:
        # a rounded sum of non-negative terms is +0 only if every term is
        lo[0] = 0
        hi[0] = 0
        return True
    if v >= tiny and v < INFINITY:
        lo[0] = v * klo
        hi[0] = v * khi
        return True
    stats[ST_EXACT] += 1
    if stop_at == INFINITY:
        s = _sqdist(x, mu, c, d)
    elif not _sqdist_below(x, mu, c, d, stop_at, &s):
        return False
    lo[0] = s
    hi[0] = s
    return True


cdef inline int _lt(floating alo, floating ahi, floating blo,
                    floating bhi) noexcept nogil:
    """Is a < b, for a in [alo, ahi] and b in [blo, bhi]?  1 certainly, 0
    certainly not, -1 undecided (always decided when both are exact, i.e.
    ``alo == ahi`` and ``blo == bhi``)."""
    if ahi < blo:
        return 1
    if alo >= bhi:
        return 0
    return -1


cdef inline void _sync_lane(const floating* C, floating* CB, Py_ssize_t d,
                            int64_t l) noexcept nogil:
    """Copy row ``l`` of the row-major centres into the interleaved copy."""
    cdef floating* dst = CB + (l >> 3) * 8 * d + (l & 7)
    cdef const floating* src = C + l * d
    cdef Py_ssize_t j
    for j in range(d):
        dst[8 * j] = src[j]


cdef inline void _set_factors(int64_t size, floating* grow,
                              floating* shrink) noexcept nogil:
    """a+ = size / (size + 1) and a- = size / (size - 1) (size >= 2)."""
    cdef floating fs = <floating>size
    grow[0] = fs / <floating>(size + 1)
    if size > 1:
        shrink[0] = fs / <floating>(size - 1)
    else:
        shrink[0] = INFINITY  # undefined for singletons; never used


cdef inline void _move_point(const xfloat* x, const double* mu, floating* C,
                             floating* CB,
                             Py_ssize_t d, int64_t* size, floating* grow,
                             floating* shrink, int64_t src,
                             int64_t dst, bint lanes) noexcept nogil:
    """[HW-9]: incremental centre update of the source and target clusters."""
    cdef int64_t ns = size[src]
    cdef int64_t nt = size[dst]
    cdef floating fs = <floating>ns
    cdef floating fs1 = <floating>(ns - 1)
    cdef floating ft = <floating>nt
    cdef floating ft1 = <floating>(nt + 1)
    cdef floating* cs = C + src * d
    cdef floating* ct = C + dst * d
    cdef floating xj
    cdef Py_ssize_t j
    for j in range(d):
        xj = _xv(x, mu, j, <floating>0)
        cs[j] = (cs[j] * fs - xj) / fs1
        ct[j] = (ct[j] * ft + xj) / ft1
    size[src] = ns - 1
    size[dst] = nt + 1
    _set_factors(ns - 1, &grow[src], &shrink[src])
    _set_factors(nt + 1, &grow[dst], &shrink[dst])
    if lanes:
        _sync_lane(C, CB, d, src)
        _sync_lane(C, CB, d, dst)


cdef void _means(const xfloat* X, const double* mu, Py_ssize_t m, Py_ssize_t d,
                 Py_ssize_t k,
                 const int64_t* label, const int64_t* size,
                 floating* C) noexcept nogil:
    """[HW-5]/[HW-20]: member sums in increasing point order, one division."""
    cdef Py_ssize_t i, j, l
    cdef floating* c
    cdef const xfloat* x
    cdef floating fn = 0
    for j in range(k * d):
        C[j] = 0
    for i in range(m):
        x = X + i * d
        c = C + label[i] * d
        for j in range(d):
            c[j] = c[j] + _xv(x, mu, j, <floating>0)
    for l in range(k):
        fn = <floating>size[l]
        c = C + l * d
        for j in range(d):
            c[j] = c[j] / fn


cdef inline Py_ssize_t _cols_per_pass(Py_ssize_t m, Py_ssize_t d,
                                      Py_ssize_t itemsize,
                                      Py_ssize_t xitemsize) noexcept nogil:
    """Columns gathered per pass over row-major X (``xitemsize`` bytes per
    value) into a scratch buffer of ``itemsize``-byte values for the
    coordinate-major sums: as many as the scratch budget allows.  When that
    is less than a cache line of columns, one cache line (so that the passes
    together read X about once) -- but then never more than a quarter of the
    input nor 32 bytes per row (one column at least): a buffer beyond the
    budget stays below the engine's per-point state (X is then read up to 4
    times per line, e.g. small ``d``)."""
    cdef Py_ssize_t B = _SCRATCH_BYTES // (m * itemsize) if m > 0 else d
    cdef Py_ssize_t line = 64 // itemsize
    cdef Py_ssize_t cap = (d * xitemsize) // (4 * itemsize)
    if cap > 32 // itemsize:
        cap = 32 // itemsize
    if B < line:
        B = line if line < cap else cap
    if B > d:
        B = d
    if B < 1:
        B = 1
    return B


cdef int _within_ss(const xfloat* X, const double* mu, Py_ssize_t m, Py_ssize_t d,
                    const int64_t* label, const floating* C,
                    floating* W, Py_ssize_t k,
                    void** spare, const Py_ssize_t* spare_bytes,
                    Py_ssize_t nspare) noexcept nogil:
    """[HW-20]: W_l accumulated coordinate-major (j outer, i inner).

    Row-major X is read row by row in groups of ``B`` columns: the squared
    terms of a group are written column by column into scratch columns of
    ``m`` values, then added in exactly the coordinate-major order.  The
    columns come from a buffer of at most ``_SCRATCH_BYTES`` when that holds
    at least as many columns as the ``nspare`` dead per-point arrays
    ``spare`` (``spare_bytes`` each; the caller's scratch that is no longer
    needed), else from those arrays: no allocation proportional to ``m``.
    Returns -1 on allocation failure."""
    cdef Py_ssize_t i, jj, B, Bc, j0, c, nfree, per
    cdef floating t
    cdef floating* buf = NULL
    cdef floating* cols[64]
    cdef const xfloat* xi
    cdef const floating* ci
    cdef floating* col
    for i in range(k):
        W[i] = 0
    nfree = 0
    for c in range(nspare):
        per = spare_bytes[c] // (m * <Py_ssize_t>sizeof(floating)) if m > 0 else 0
        jj = 0
        while jj < per and nfree < 64:
            cols[nfree] = <floating*>spare[c] + jj * m
            jj += 1
            nfree += 1
    B = _SCRATCH_BYTES // (m * <Py_ssize_t>sizeof(floating)) if m > 0 else d
    if B > d:
        B = d
    if B > 64:
        B = 64
    if B >= nfree or B >= d:
        if B < 1:
            B = 1
        buf = <floating*>malloc(B * m * sizeof(floating))
        if buf == NULL:
            return -1
        for c in range(B):
            cols[c] = buf + c * m
    else:
        B = nfree if nfree < d else d
    j0 = 0
    while j0 < d:
        Bc = B if j0 + B <= d else d - j0
        for i in range(m):
            xi = X + i * d
            ci = C + label[i] * d
            for jj in range(Bc):
                t = _xv(xi, mu, j0 + jj, <floating>0) - ci[j0 + jj]
                cols[jj][i] = t * t
        for jj in range(Bc):
            col = cols[jj]
            for i in range(m):
                W[label[i]] = W[label[i]] + col[i]
        j0 += Bc
    free(buf)
    return 0


cdef inline floating _succ(floating a) noexcept nogil:
    """The next representable value above ``a`` (``a`` itself if infinite)."""
    if floating is double:
        return nextafter(a, INFINITY)
    else:
        return nextafterf(a, <float>INFINITY)


# ---------------------------------------------------------------------------
# [HW-4] initial assignment
# ---------------------------------------------------------------------------
cdef void _assign_lanes(const xfloat* X, const double* mu, Py_ssize_t m, Py_ssize_t d,
                        Py_ssize_t k, const floating* CB, int64_t* label,
                        int64_t* second) noexcept nogil:
    """Nearest and second-nearest initial centre (ties: lowest index), exact
    distances, ``8 G`` clusters per kernel call."""
    cdef Py_ssize_t i, l, r, g
    cdef int G = _lane_blocks(<floating>0, k)
    cdef Py_ssize_t L = 8 * G
    cdef Py_ssize_t ngroups = (k + L - 1) // L
    cdef int64_t lab, sec
    cdef floating best, nxt, s
    cdef const xfloat* x
    cdef unsigned mask
    cdef floating bound[32]
    cdef floating dist[32]
    for r in range(32):
        bound[r] = 0
    for i in range(m):
        x = X + i * d
        # group 0 (clusters 0..L-1) in full: it fixes the first two values
        _lanesG(G, x, mu, CB, d, bound, dist, False)
        best = dist[0]
        lab = 0
        if dist[1] < best:
            nxt = best
            sec = 0
            best = dist[1]
            lab = 1
        else:
            nxt = dist[1]
            sec = 1
        for l in range(2, L if k > L else k):
            s = dist[l]
            if s < best:
                nxt = best
                sec = lab
                best = s
                lab = l
            elif s < nxt:
                nxt = s
                sec = l
        for g in range(1, ngroups):
            # bounds from the group start: the second-best value only
            # decreases, so a dropped lane is also >= the current bound;
            # lanes beyond k (zero-padded centres) never keep a group alive
            for r in range(L):
                bound[r] = nxt if g * L + r < k else 0
            mask = _lanesG(G, x, mu, CB + g * L * d, d, bound, dist, True)
            if mask == 0:
                continue
            for r in range(L):
                l = g * L + r
                if l >= k or not (mask & (1u << r)):
                    continue
                s = dist[r]
                if s < best:
                    nxt = best
                    sec = lab
                    best = s
                    lab = l
                elif s < nxt:
                    nxt = s
                    sec = l
        label[i] = lab
        second[i] = sec


cdef void _assign_fast(const xfloat* X, const double* mu, Py_ssize_t m, Py_ssize_t d,
                       Py_ssize_t k, const floating* C, int64_t* label,
                       int64_t* second, floating klo, floating khi,
                       floating tiny, floating* ivlo, floating* ivhi,
                       int64_t* cand, int64_t* stats) noexcept nogil:
    """[HW-4] with certified intervals.  The result is the first two
    clusters in the order (delta, index).  Let H2 be the second-smallest
    upper end: the two winners have delta <= H2, so a cluster whose lower end
    exceeds H2 is strictly behind both and can be dropped (also during its
    sum, against the running H2, which only decreases).  The remaining
    candidates are ranked on exact values (unless they are just two with
    disjoint intervals), scanning them in index order exactly as the full
    scan does."""
    cdef Py_ssize_t i, l, n, q
    cdef int64_t lab, sec
    cdef floating h1, h2, lo, hi, best, nxt, s
    cdef const xfloat* x
    for i in range(m):
        x = X + i * d
        h1 = INFINITY
        h2 = INFINITY
        n = 0
        for l in range(k):
            if not _interval(x, mu, C + l * d, d, klo, khi, tiny, _succ(h2),
                             &lo, &hi, stats):
                continue                      # lower end > H2: behind both
            ivlo[l] = lo
            ivhi[l] = hi
            cand[n] = l
            n += 1
            if hi < h1:
                h2 = h1
                h1 = hi
            elif hi < h2:
                h2 = hi
        q = 0
        for l in range(n):                    # keep lower end <= final H2
            if ivlo[cand[l]] <= h2 or not (ivlo[cand[l]] == ivlo[cand[l]]):
                cand[q] = cand[l]
                q += 1
        n = q
        if n == 2 and ivhi[cand[0]] < ivlo[cand[1]]:
            label[i] = cand[0]
            second[i] = cand[1]
            continue
        if n == 2 and ivhi[cand[1]] < ivlo[cand[0]]:
            label[i] = cand[1]
            second[i] = cand[0]
            continue
        stats[ST_UNDECIDED] += 1
        for q in range(n):                    # exact values of the candidates
            l = cand[q]
            if ivlo[l] != ivhi[l]:
                ivlo[l] = _sqdist(x, mu, C + l * d, d)
                stats[ST_EXACT] += 1
        best = ivlo[cand[0]]
        lab = cand[0]
        if ivlo[cand[1]] < best:
            nxt = best
            sec = lab
            best = ivlo[cand[1]]
            lab = cand[1]
        else:
            nxt = ivlo[cand[1]]
            sec = cand[1]
        for q in range(2, n):
            l = cand[q]
            s = ivlo[l]
            if s < best:
                nxt = best
                sec = lab
                best = s
                lab = l
            elif s < nxt:
                nxt = s
                sec = l
        label[i] = lab
        second[i] = sec


# ---------------------------------------------------------------------------
# the algorithm
# ---------------------------------------------------------------------------
cdef struct HWState:
    # One run.  Working-precision arrays are ``void*`` (fused types cannot be
    # struct members); each helper casts them to its ``floating``.
    Py_ssize_t m, d, k
    int G                      # 8-lane blocks per lane-kernel call
    Py_ssize_t L, ngroups      # lanes per call; calls covering the k clusters
    int live_rule              # 0 off, 1 exact, 2 Burkardt (LIVE_*)
    bint fsingle, fscan        # certified intervals: single distances / scans
    bint lanes                 # the interleaved copy CB is kept up to date
    int64_t* label             # m: cluster of each point
    int64_t* second            # m: its second cluster
    int64_t* size              # k
    int64_t* rcost_rev         # m: revision of the home cluster when rlo/rhi were set
    int64_t* revision          # k: renumbered at every change of the cluster
    int64_t* changed_at        # k: optimal-visit clock at its last change
    int64_t* recent_until      # k: quick step before which it counts as changed
    int8_t* touched_in_quick   # k: changed in the last quick-transfer stage
    int64_t rev_counter        # last revision number handed out
    int64_t v                  # optimal-visit clock
    int64_t calm               # consecutive transfer-free optimal visits
    int64_t* stats             # N_STATS counters (ST_*)
    int64_t* hist              # transfers per iteration, first hist_len iterations
    int64_t hist_len
    void* CB                   # floating: interleaved copy of the centres
    void* grow                 # floating[k]: a+ = n / (n + 1)
    void* shrink               # floating[k]: a- = n / (n - 1)
    void* rlo                  # floating[m]: removal cost r_i (lower end)
    void* rhi                  # floating[m]: its upper end (== rlo when exact)
    void* fast_k               # floating[3]: klo, khi, tiny of _interval


cdef inline bint _live(const HWState* st, int64_t l) noexcept nogil:
    """[HW-7] 2 and 3 at the current visit (the first pass is handled by the
    caller)."""
    return st.touched_in_quick[l] != 0 or st.v - st.changed_at[l] < st.m


cdef void _transfer(HWState* st, const xfloat* x, const double* mu, floating* C,
                    Py_ssize_t i, int64_t a, int64_t b, int64_t it) noexcept nogil:
    """Move point ``i`` from cluster ``a`` to ``b`` ([HW-9]); the stage's own
    bookkeeping is the caller's.  Not inline: transfers are rare, and out of
    line they leave the registers of the visit loops alone (measured)."""
    _move_point(x, mu, C, <floating*>st.CB, st.d, st.size, <floating*>st.grow,
                <floating*>st.shrink, a, b, st.lanes)
    st.label[i] = b
    st.second[i] = a
    st.rev_counter += 1
    st.revision[a] = st.rev_counter
    st.rev_counter += 1
    st.revision[b] = st.rev_counter
    if it <= st.hist_len:
        st.hist[it - 1] += 1


cdef inline unsigned _wanted(const HWState* st, Py_ssize_t g, int64_t a, int64_t b0,
                             bint home_live, floating R, floating* bound,
                             int* nwant) noexcept nogil:
    """The candidates of lane group ``g`` ([HW-8] 3: not ``a`` or ``b0``; live
    unless the home cluster is) as a bit mask, with their block-start bounds
    ``R / a+_l`` (0 for the others: dropped after the first terms)."""
    cdef const floating* grow = <const floating*>st.grow
    cdef Py_ssize_t L = st.L
    cdef Py_ssize_t k = st.k
    cdef unsigned want = 0
    cdef int n = 0
    cdef Py_ssize_t r, l
    for r in range(L):
        l = g * L + r
        bound[r] = 0
        if l >= k or l == a or l == b0:
            continue
        if not home_live and not _live(st, l):
            continue
        want |= 1u << r
        n += 1
        bound[r] = R / grow[l]
    nwant[0] = n
    return want


cdef inline bint _try_candidate(const HWState* st, const xfloat* x, const double* mu,
                                const floating* C, int64_t l, int64_t* b,
                                floating* Rlo, floating* Rhi) noexcept nogil:
    """[HW-8] 4 for candidate ``l`` with interval arithmetic: is
    delta(x, c_l) < R / a+_l?  If so, ``b`` and ``[Rlo, Rhi]`` are updated."""
    cdef const floating* grow = <const floating*>st.grow
    cdef const floating* kv = <const floating*>st.fast_k
    cdef Py_ssize_t d = st.d
    cdef floating Tlo = Rlo[0] / grow[l]
    cdef floating Thi = Rhi[0] / grow[l]
    cdef floating dlo, dhi, s, T
    cdef int dec
    if not _interval(x, mu, C + l * d, d, kv[0], kv[1], kv[2], Thi, &dlo, &dhi, st.stats):
        return False
    dec = _lt(dlo, dhi, Tlo, Thi)
    if dec < 0:
        st.stats[ST_UNDECIDED] += 1
        if Rlo[0] != Rhi[0]:
            st.stats[ST_EXACT] += 1
            s = _sqdist(x, mu, C + b[0] * d, d)
            Rlo[0] = s * grow[b[0]]
            Rhi[0] = Rlo[0]
        T = Rlo[0] / grow[l]
        if dlo != dhi:
            st.stats[ST_EXACT] += 1
            dec = _sqdist_below(x, mu, C + l * d, d, T, &dlo)
            dhi = dlo
        else:
            dec = dlo < T
    if dec:
        Rlo[0] = dlo * grow[l]
        Rhi[0] = dhi * grow[l]
        b[0] = l
    return dec


cdef inline bint _optimal_exact(HWState* st, const xfloat* x, const double* mu,
                                const floating* C, Py_ssize_t i, int64_t a,
                                bint home_live, int64_t* best) noexcept nogil:
    """[HW-8] for point ``i`` of cluster ``a`` with exact distances: the best
    cluster ``best[0]`` and whether moving there pays (R < r_i)."""
    cdef const floating* grow = <const floating*>st.grow
    cdef floating* rlo = <floating*>st.rlo
    cdef Py_ssize_t d = st.d
    cdef Py_ssize_t L = st.L
    cdef int64_t b0 = st.second[i]
    cdef int64_t b = b0
    cdef Py_ssize_t g, r, l
    cdef floating s, R, T, r_i
    cdef unsigned want, mask
    cdef int nwant
    cdef floating bound[32]
    cdef floating dist[32]
    if st.rcost_rev[i] != st.revision[a]:
        # stale removal cost: both distances side by side
        _sqdist2(x, mu, C + b * d, C + a * d, d, &s, &r_i)
        rlo[i] = r_i * (<const floating*>st.shrink)[a]
        st.rcost_rev[i] = st.revision[a]
    else:
        s = _sqdist(x, mu, C + b * d, d)
    R = s * grow[b]
    if home_live or st.live_rule == 1:
        # [HW-8] 3-4.  Unless Burkardt's rule applies with a non-live home
        # cluster (the test then depends on the running best), the tested
        # candidates do not depend on the scan, and they are scanned eight at
        # a time (block by block, in increasing index order).  Bounds come
        # from the R at the block start; R only decreases and the rounded
        # division is monotone, so a lane dropped at its start bound is also
        # >= the current bound: every decision is the one of the one-by-one
        # scan.
        for g in range(st.ngroups):
            want = _wanted(st, g, a, b0, home_live, R, bound, &nwant)
            if nwant <= 2:
                # few candidates: one at a time
                for r in range(L):
                    if want & (1u << r):
                        l = g * L + r
                        T = R / grow[l]
                        if _sqdist_below(x, mu, C + l * d, d, T, &s):
                            R = s * grow[l]
                            b = l
                continue
            mask = _lanesG(st.G, x, mu, <const floating*>st.CB + g * L * d, d, bound,
                           dist, True) & want
            if mask == 0:
                continue
            for r in range(L):
                if mask & (1u << r):
                    l = g * L + r
                    T = R / grow[l]
                    if dist[r] < T:
                        R = dist[r] * grow[l]
                        b = l
    else:
        for l in range(st.k):
            if l == a or l == b0:
                continue
            # burkardt: the running best must be live
            if not _live(st, b):
                continue
            T = R / grow[l]
            if _sqdist_below(x, mu, C + l * d, d, T, &s):
                R = s * grow[l]
                b = l
    best[0] = b
    return not (R >= rlo[i])     # transfer iff R < r_i ([HW-8] 5)


cdef inline bint _optimal_iv(HWState* st, const xfloat* x, const double* mu,
                             const floating* C, Py_ssize_t i, int64_t a,
                             bint home_live, int64_t* best) noexcept nogil:
    """[HW-8] with certified intervals (``fsingle``; scans too if ``fscan``)."""
    cdef const floating* grow = <const floating*>st.grow
    cdef const floating* shrink = <const floating*>st.shrink
    cdef floating* rlo = <floating*>st.rlo
    cdef floating* rhi = <floating*>st.rhi
    cdef const floating* kv = <const floating*>st.fast_k
    cdef Py_ssize_t d = st.d
    cdef Py_ssize_t L = st.L
    cdef int64_t b0 = st.second[i]
    cdef int64_t b = b0
    cdef Py_ssize_t g, r, l
    cdef floating s, Rlo, Rhi
    cdef floating dlo = 0
    cdef floating dhi = 0
    cdef unsigned want, mask
    cdef int nwant, dec
    cdef floating bound[32]
    cdef floating dist[32]
    if st.rcost_rev[i] != st.revision[a]:
        _interval(x, mu, C + a * d, d, kv[0], kv[1], kv[2], INFINITY, &dlo, &dhi, st.stats)
        rlo[i] = dlo * shrink[a]
        rhi[i] = dhi * shrink[a]
        st.rcost_rev[i] = st.revision[a]
    _interval(x, mu, C + b * d, d, kv[0], kv[1], kv[2], INFINITY, &dlo, &dhi, st.stats)
    Rlo = dlo * grow[b]
    Rhi = dhi * grow[b]
    if st.fscan or not (home_live or st.live_rule == 1):
        # one by one, increasing index (Burkardt's rule with a non-live home:
        # the running best must be live)
        for l in range(st.k):
            if l == a or l == b0:
                continue
            if not home_live:
                if st.live_rule == 1:
                    if not _live(st, l):
                        continue
                elif not _live(st, b):
                    continue
            _try_candidate(st, x, mu, C, l, &b, &Rlo, &Rhi)
    else:
        # exact lanes for blocks with many candidates; the block-start bound
        # is the upper end of T, which is >= every later T (R only decreases)
        for g in range(st.ngroups):
            want = _wanted(st, g, a, b0, home_live, Rhi, bound, &nwant)
            if nwant <= 2:
                for r in range(L):
                    if want & (1u << r):
                        _try_candidate(st, x, mu, C, g * L + r, &b, &Rlo, &Rhi)
                continue
            mask = _lanesG(st.G, x, mu, <const floating*>st.CB + g * L * d, d, bound,
                           dist, True) & want
            for r in range(L):
                if not (mask & (1u << r)):
                    continue
                l = g * L + r
                s = dist[r]
                dec = _lt(s, s, Rlo / grow[l], Rhi / grow[l])
                if dec < 0:
                    st.stats[ST_UNDECIDED] += 1
                    st.stats[ST_EXACT] += 1
                    Rlo = _sqdist(x, mu, C + b * d, d) * grow[b]
                    Rhi = Rlo
                    dec = s < Rlo / grow[l]
                if dec:
                    Rlo = s * grow[l]
                    Rhi = Rlo
                    b = l
    best[0] = b
    # transfer iff R < r_i ([HW-8] 5)
    dec = _lt(Rlo, Rhi, rlo[i], rhi[i])
    if dec < 0:
        st.stats[ST_UNDECIDED] += 1
        if Rlo != Rhi:
            st.stats[ST_EXACT] += 1
            Rlo = _sqdist(x, mu, C + b * d, d) * grow[b]
        if rlo[i] != rhi[i]:
            st.stats[ST_EXACT] += 1
            rlo[i] = _sqdist(x, mu, C + a * d, d) * shrink[a]
            rhi[i] = rlo[i]
        dec = not (Rlo >= rlo[i])
    return dec


cdef inline bint _quick_exact(HWState* st, const xfloat* x, const double* mu,
                              const floating* C, Py_ssize_t i, int64_t a,
                              int64_t b) noexcept nogil:
    """[HW-14] 3 with exact distances: does moving point ``i`` from ``a`` to
    its second cluster ``b`` pay (delta(x, c_b) < r_i / a+_b)?"""
    cdef const floating* grow = <const floating*>st.grow
    cdef floating* rlo = <floating*>st.rlo
    cdef Py_ssize_t d = st.d
    cdef floating s, r_i
    if st.rcost_rev[i] != st.revision[a]:
        # stale removal cost: compute delta(x, c_b) alongside
        _sqdist2(x, mu, C + a * d, C + b * d, d, &r_i, &s)
        rlo[i] = r_i * (<const floating*>st.shrink)[a]
        st.rcost_rev[i] = st.revision[a]
        return s < rlo[i] / grow[b]
    return _sqdist_below(x, mu, C + b * d, d, rlo[i] / grow[b], &s)


cdef inline bint _quick_iv(HWState* st, const xfloat* x, const double* mu,
                           const floating* C, Py_ssize_t i, int64_t a,
                           int64_t b) noexcept nogil:
    """[HW-14] 3 with certified intervals."""
    cdef const floating* grow = <const floating*>st.grow
    cdef const floating* shrink = <const floating*>st.shrink
    cdef const floating* kv = <const floating*>st.fast_k
    cdef floating* rlo = <floating*>st.rlo
    cdef floating* rhi = <floating*>st.rhi
    cdef Py_ssize_t d = st.d
    cdef floating T, Tlo, Thi
    cdef floating dlo = 0
    cdef floating dhi = 0
    cdef int dec
    if st.rcost_rev[i] != st.revision[a]:
        _interval(x, mu, C + a * d, d, kv[0], kv[1], kv[2], INFINITY, &dlo, &dhi, st.stats)
        rlo[i] = dlo * shrink[a]
        rhi[i] = dhi * shrink[a]
        st.rcost_rev[i] = st.revision[a]
    Tlo = rlo[i] / grow[b]
    Thi = rhi[i] / grow[b]
    if not _interval(x, mu, C + b * d, d, kv[0], kv[1], kv[2], Thi, &dlo, &dhi, st.stats):
        return False
    dec = _lt(dlo, dhi, Tlo, Thi)
    if dec < 0:
        st.stats[ST_UNDECIDED] += 1
        if rlo[i] != rhi[i]:
            st.stats[ST_EXACT] += 1
            rlo[i] = _sqdist(x, mu, C + a * d, d) * shrink[a]
            rhi[i] = rlo[i]
        T = rlo[i] / grow[b]
        if dlo != dhi:
            st.stats[ST_EXACT] += 1
            dec = _sqdist_below(x, mu, C + b * d, d, T, &dlo)
        else:
            dec = dlo < T
    return dec


cdef bint _optimal_pass(HWState* state, const xfloat* X, const double* mu, floating* C,
                        int64_t it) noexcept nogil:
    """One optimal-transfer pass (section 4).  True when ``m`` consecutive
    visits made no transfer ([HW-11])."""
    cdef HWState st = state[0]      # a private copy: no store can alias its fields
    cdef Py_ssize_t i = 0
    cdef int64_t a, b
    cdef bint home_live, moved
    cdef bint done = False
    cdef const xfloat* x
    for i in range(st.m):
        st.v += 1
        a = st.label[i]
        moved = False
        if st.size[a] > 1:
            x = X + i * st.d
            home_live = it == 1 or st.live_rule == 0 or _live(&st, a)
            if st.fsingle:
                moved = _optimal_iv(&st, x, mu, C, i, a, home_live, &b)
            else:
                moved = _optimal_exact(&st, x, mu, C, i, a, home_live, &b)
            if moved:
                _transfer(&st, x, mu, C, i, a, b, it)
                st.changed_at[a] = st.v
                st.changed_at[b] = st.v
                st.stats[ST_OPT_MOVES] += 1
            else:
                st.second[i] = b
        if moved:
            st.calm = 0
        else:
            st.calm += 1
            if st.calm >= st.m:
                done = True
                break
    st.stats[ST_OPT_VISITS] += i + 1 if done else st.m
    state.v = st.v
    state.calm = st.calm
    state.rev_counter = st.rev_counter
    return done


cdef int _quick_stage(HWState* state, const xfloat* X, const double* mu, floating* C,
                      int64_t it, int64_t base, int64_t cap, int64_t safety) noexcept nogil:
    """One quick-transfer stage (section 5) after the optimal pass that
    started at visit clock ``base``.  Returns 4 (step cap) or 5 (safety
    limit) if one of them stopped it ([HW-17]), else 0."""
    cdef HWState st = state[0]      # a private copy: no store can alias its fields
    cdef Py_ssize_t i = 0
    cdef Py_ssize_t l
    cdef int64_t a, b
    cdef int64_t t = 0
    cdef int64_t quiet = 0
    cdef int stop = 0
    cdef bint moved
    cdef const xfloat* x
    st.stats[ST_QUICK_STAGES] += 1
    for l in range(st.k):
        st.touched_in_quick[l] = 0
        st.recent_until[l] = st.changed_at[l] - base if st.changed_at[l] > base else 0
    while True:
        t += 1
        # [HW-17]: both limits are checked before the visit; the cap wins a tie
        if cap > 0 and t >= cap:
            stop = 4
            break
        if safety > 0 and t >= safety:
            stop = 5
            break
        a = st.label[i]
        b = st.second[i]
        moved = False
        if st.size[a] > 1 and (t < st.recent_until[a] or t < st.recent_until[b]):
            x = X + i * st.d
            if (_quick_iv(&st, x, mu, C, i, a, b) if st.fsingle
                    else _quick_exact(&st, x, mu, C, i, a, b)):
                _transfer(&st, x, mu, C, i, a, b, it)
                st.recent_until[a] = st.m + t
                st.recent_until[b] = st.m + t
                st.touched_in_quick[a] = 1
                st.touched_in_quick[b] = 1
                st.stats[ST_QUICK_MOVES] += 1
                moved = True
        if moved:
            quiet = 0
            st.calm = 0
        else:
            quiet += 1
            if quiet >= st.m:                             # [HW-14] 4
                break
        i += 1
        if i == st.m:
            i = 0
    st.stats[ST_QUICK_VISITS] += t if stop == 0 else t - 1   # the limits stop before a visit
    state.calm = st.calm
    state.rev_counter = st.rev_counter
    return stop


cdef int _hartigan_wong(HWState* st, const xfloat* X, const double* mu, floating* C,
                        floating* ivlo, floating* ivhi, int64_t* cand, floating* W,
                        int64_t iter_max, bint quick, int64_t cap,
                        int64_t safety) noexcept nogil:
    """Run the algorithm on the rows ``X`` (``mu``: see _xv) from the centres
    ``C`` (overwritten by the final centres; ``W``: within-cluster sums).
    ``st`` holds the switches, the per-point / per-cluster arrays and the
    counters (see :func:`run`); ``ivlo``, ``ivhi``, ``cand`` are scratch of
    the certified initial assignment.  Returns the fault code: 0 converged,
    1 empty initial cluster, 2 iteration limit, 3 k out of range, 4
    quick-transfer cap, 5 safety limit, -1 out of memory.

    ``fsingle``: distances of one point to one centre (to ``q_i``, removal
    costs, quick-transfer tests, few candidates) are certified intervals
    ``[lo, hi]`` (``lo == hi``: exact); ``R`` and ``T`` of [HW-8] and the
    quick test are then intervals too (rounded products/quotients by positive
    factors are monotone), and a comparison the intervals cannot decide is
    made on exact values computed on demand.  ``fscan``: candidate scans and
    the initial assignment use certified intervals as well (otherwise exact
    eight-lane blocks).  Without ``fsingle`` everything is exact."""
    cdef Py_ssize_t m = st.m
    cdef Py_ssize_t d = st.d
    cdef Py_ssize_t k = st.k
    cdef floating* CB = <floating*>st.CB
    cdef const floating* kv = <const floating*>st.fast_k
    cdef Py_ssize_t i, j, l
    cdef int64_t it, base
    cdef int fault, stop

    for j in range(N_STATS):
        st.stats[j] = 0
    if k <= 1 or k >= m:                                    # [HW-3]
        return 3
    st.G = _lane_blocks(<floating>0, k)
    st.L = 8 * st.G
    st.ngroups = (k + st.L - 1) // st.L
    st.lanes = not st.fscan
    if st.lanes:
        memset(CB, 0, ((k + 31) // 32) * 32 * d * sizeof(floating))
        for l in range(k):
            _sync_lane(C, CB, d, l)

    # ---- [HW-4] nearest and second-nearest initial centre ---------------
    if st.fscan:
        _assign_fast(X, mu, m, d, k, C, st.label, st.second, kv[0], kv[1], kv[2],
                     ivlo, ivhi, cand, st.stats)
    else:
        _assign_lanes(X, mu, m, d, k, CB, st.label, st.second)

    # ---- [HW-5] sizes, empty clusters, centres, factors -----------------
    for l in range(k):
        st.size[l] = 0
    for i in range(m):
        st.size[st.label[i]] += 1
    for l in range(k):
        if st.size[l] == 0:
            return 1
    _means(X, mu, m, d, k, st.label, st.size, C)
    for l in range(k):
        if st.lanes:
            _sync_lane(C, CB, d, l)
        _set_factors(st.size[l], &(<floating*>st.grow)[l], &(<floating*>st.shrink)[l])
        st.revision[l] = 0
        st.changed_at[l] = -m - 1      # "never" (pass 1 is live anyway)
        st.recent_until[l] = 0
        st.touched_in_quick[l] = 0
    for i in range(m):
        st.rcost_rev[i] = -1
    st.rev_counter = 0
    st.v = 0
    st.calm = 0

    fault = 2
    st.stats[ST_ITER] = iter_max
    for it in range(1, iter_max + 1):
        base = st.v
        if _optimal_pass(st, X, mu, C, it):                # [HW-11]
            st.stats[ST_ITER] = it
            fault = 0
            break
        if not quick:
            continue
        stop = _quick_stage(st, X, mu, C, it, base, cap, safety)
        if stop != 0:                                     # [HW-17]
            st.stats[ST_ITER] = it
            fault = stop
            break
        if k == 2:                                        # [HW-15]
            st.stats[ST_ITER] = it
            fault = 0
            break

    # ---- [HW-20] final centres and within-cluster sums ------------------
    _means(X, mu, m, d, k, st.label, st.size, C)
    # second, rcost_rev, rlo and rhi are dead now: scratch columns of the
    # coordinate-major sums (no allocation proportional to m)
    cdef void* spare[4]
    cdef Py_ssize_t spare_bytes[4]
    spare[0] = <void*>st.second
    spare[1] = <void*>st.rcost_rev
    spare[2] = st.rlo
    spare[3] = st.rhi
    spare_bytes[0] = m * <Py_ssize_t>sizeof(int64_t)
    spare_bytes[1] = m * <Py_ssize_t>sizeof(int64_t)
    spare_bytes[2] = m * <Py_ssize_t>sizeof(floating)
    spare_bytes[3] = m * <Py_ssize_t>sizeof(floating)
    if _within_ss(X, mu, m, d, st.label, C, W, k, spare, spare_bytes, 4) != 0:
        return -1
    return fault


# ---------------------------------------------------------------------------
# Python entry points
# ---------------------------------------------------------------------------
def run(const xfloat[:, ::1] X, const floating[:, ::1] centers, Py_ssize_t iter_max,
        bint quick_transfer=True, int live_sets=LIVE_EXACT,
        Py_ssize_t qtran_cap=0, Py_ssize_t safety_limit=0, *,
        fast_distances="auto", double fast_error_scale=1.0, bint history=False,
        mu=None):
    """Run Hartigan-Wong on ``X`` (m, d) from ``centers`` (k, d).

    Parameters
    ----------
    X, centers : C-contiguous float arrays.  The dtype of ``centers`` is the
        working precision (float64 = binary64, float32 = binary32).  ``X``
        has the same dtype, or is float32 with float64 ``centers``: then the
        rows are read as fl(fl64(x_j) - mu_j) in binary64 without a copy --
        every value, decision and output is bitwise that of a run on the
        binary64 copy ``X.astype(float64) - mu`` (with ``mu`` = None:
        ``X.astype(float64)``, exact).  float64 ``X`` with float32 ``centers``
        is rejected (TypeError).  ``centers`` is not modified.
    iter_max : int >= 1, maximum number of iterations ([HW-19]).
    quick_transfer : run the quick-transfer stage ([HW-13]-[HW-18]).
    live_sets : ``LIVE_EXACT`` (1), ``LIVE_BURKARDT`` (2) or ``LIVE_OFF`` (0).
    qtran_cap : step cap ``C`` of one quick-transfer stage ([HW-17]); 0 = none.
    safety_limit : the safety limit ``S`` of [HW-17] (fault 5; checked after
        the cap, so the cap wins a tie); 0 = none.
    fast_distances : ``"auto"`` (certified fast distances for single
        distances when ``d >= FAST_SINGLE_MIN_D``, also for candidate scans
        for larger ``d``, see ``FAST_SCAN_MIN_D``), ``True`` (both), ``"single"`` (single
        distances only) or ``False`` (exact sums only).  Results are identical
        either way; only the speed differs.
    fast_error_scale : >= 1; widens the certified intervals by this factor
        (testing: forces the exact fallback path).
    history : also return ``history`` (int64 array: transfers made in each
        iteration, optimal + quick stage, one entry per iteration entered;
        recorded for the first ``2**22`` iterations).  Observation only.
    mu : None or float64 array (d,); only with float32 ``X`` and float64
        ``centers`` (the coordinate offset above; e.g. centred coordinates).

    Returns
    -------
    dict with ``fault`` (0, 1, 2, 3, 4, 5), ``iter`` (iteration index at
    exit; ``iter_max`` for fault 2; 0 for faults 1 and 3), ``labels``
    (int64, 0-based; for fault 1 the initial assignment, for fault 3 ``None``),
    ``centers`` (final centres recomputed from the partition, [HW-20]),
    ``withinss`` ([HW-20]), ``size``, counters ``n_optimal_transfers``,
    ``n_quick_transfers``, ``n_optimal_visits``, ``n_quick_visits``,
    ``n_quick_stages``, and ``fast`` (dict: whether certified distances were
    used, ``n_fast`` evaluations, ``n_undecided`` comparisons and ``n_exact``
    exact sums they needed).
    """
    cdef Py_ssize_t m = X.shape[0]
    cdef Py_ssize_t d = X.shape[1]
    cdef Py_ssize_t k = centers.shape[0]
    cdef double u, e
    cdef bint use_fast, fsingle, fscan
    cdef floating fast_k[3]        # klo, khi, tiny of the certified intervals
    cdef const double[::1] mu_v
    cdef const double* mu_p = NULL
    if xfloat is double and floating is float:
        raise TypeError("X is float64 but centers are float32: convert X to float32 "
                        "(binary32) or centers to float64")
    if centers.shape[1] != d:
        raise ValueError("X and centers must have the same number of columns")
    if m < 1 or d < 1:
        raise ValueError("X must have at least one row and one column")
    if k < 1:
        raise ValueError("centers must have at least one row")
    if iter_max < 1:
        raise ValueError("iter_max must be >= 1")
    if live_sets not in (LIVE_OFF, LIVE_EXACT, LIVE_BURKARDT):
        raise ValueError(f"invalid live_sets code {live_sets}")
    if qtran_cap < 0 or safety_limit < 0:
        raise ValueError("qtran_cap and safety_limit must be >= 0")
    if not fast_error_scale >= 1.0:
        raise ValueError("fast_error_scale must be >= 1")
    if mu is not None and not (xfloat is float and floating is double):
        raise ValueError("mu is only accepted with float32 X and float64 centers")
    if mu is not None:     # (None: NULL = no offset, fl64(x) - 0 is exact)
        mu_a = np.ascontiguousarray(mu, dtype=np.float64)
        if mu_a.shape != (d,):
            raise ValueError(f"mu must have shape ({d},); got {mu_a.shape}")
        mu_v = mu_a
        mu_p = &mu_v[0]
    if isinstance(fast_distances, str):
        if fast_distances == "auto":
            fsingle = d >= FAST_SINGLE_MIN_D
            w = 0 if hw_get_isa() >= 3 else 1   # AVX-512 or narrower
            fscan = fsingle and ((d >= FAST_SCAN_MIN_D and k <= FAST_SCAN_MAX_K[w])
                                 or d >= FAST_SCAN_ANY_K_D[w])
        elif fast_distances == "single":
            fsingle = True
            fscan = False
        else:
            raise ValueError("fast_distances must be 'auto', 'single', True or False")
    else:
        fsingle = fscan = bool(fast_distances)
    use_fast = fsingle
    # certified error factor (see _kernels.h): e = 4 (d + 2) u covers
    # ((1+u)/(1-u))^(d-1) / (1-u) - 1 and the rounding of 1 +- e while
    # 2 d u is small; beyond the proven range the fast path is not used
    if floating is double:
        u = DBL_EPSILON / 2
        fast_k[2] = 2.0 ** -1000
    else:
        u = FLT_EPSILON / 2
        fast_k[2] = 2.0 ** -100
    e = 4.0 * (d + 2) * u
    if e > 0.01:
        use_fast = fsingle = fscan = False
    e *= fast_error_scale
    fast_k[0] = <floating>(1.0 - e) if e < 1.0 else 0
    fast_k[1] = <floating>(1.0 + e)
    if fast_k[1] <= 1:
        fast_k[1] = _succ(<floating>1.0)

    dt = np.float32 if floating is float else np.float64
    C_arr = np.array(centers, dtype=dt, order="C", copy=True)
    label_arr = np.zeros(m, dtype=np.int64)
    size_arr = np.zeros(k, dtype=np.int64)
    W_arr = np.zeros(k, dtype=dt)
    cdef int64_t[:, ::1] pts_i = np.zeros((2, m), dtype=np.int64)    # second, rcost_rev
    cdef floating[:, ::1] pts_f = np.zeros((2, m), dtype=dt)         # rlo, rhi
    cdef int64_t[:, ::1] cl_i = np.zeros((4, k), dtype=np.int64)     # revision .. cand
    cdef floating[:, ::1] cl_f = np.zeros((4, k), dtype=dt)          # grow .. ivhi
    cdef int8_t[::1] tq_v = np.zeros(k, dtype=np.int8)
    cdef floating[::1] CB_v = _aligned_zeros(((k + 31) // 32) * 32 * d if not fscan else 8, dt)
    stats_arr = np.zeros(N_STATS, dtype=np.int64)
    cdef int64_t hist_len = min(iter_max, 1 << 22) if history else 0
    hist_arr = np.zeros(max(hist_len, 1), dtype=np.int64)
    cdef int64_t[::1] hist_v = hist_arr
    cdef floating[:, ::1] Cv = C_arr
    cdef int64_t[::1] label_v = label_arr
    cdef int64_t[::1] size_v = size_arr
    cdef floating[::1] W_v = W_arr
    cdef int64_t[::1] stats_v = stats_arr

    cdef HWState st
    st.m = m
    st.d = d
    st.k = k
    st.live_rule = live_sets
    st.fsingle = fsingle
    st.fscan = fscan
    st.fast_k = fast_k
    st.label = &label_v[0]
    st.second = &pts_i[0, 0]
    st.rcost_rev = &pts_i[1, 0]
    st.size = &size_v[0]
    st.revision = &cl_i[0, 0]
    st.changed_at = &cl_i[1, 0]
    st.recent_until = &cl_i[2, 0]
    st.touched_in_quick = &tq_v[0]
    st.stats = &stats_v[0]
    st.hist = &hist_v[0]
    st.hist_len = hist_len
    st.CB = &CB_v[0]
    st.grow = &cl_f[0, 0]
    st.shrink = &cl_f[1, 0]
    st.rlo = &pts_f[0, 0]
    st.rhi = &pts_f[1, 0]
    cdef int fault
    with nogil:
        fault = _hartigan_wong(&st, &X[0, 0], mu_p, &Cv[0, 0], &cl_f[2, 0], &cl_f[3, 0],
                               &cl_i[3, 0], &W_v[0], iter_max, quick_transfer, qtran_cap,
                               safety_limit)
    if fault < 0:
        raise MemoryError("hartigan_wong: could not allocate scratch memory")
    out = {
        "fault": int(fault),
        "iter": int(stats_arr[ST_ITER]),
        "labels": None,
        "centers": None,
        "withinss": None,
        "size": None,
        "n_optimal_transfers": int(stats_arr[ST_OPT_MOVES]),
        "n_quick_transfers": int(stats_arr[ST_QUICK_MOVES]),
        "n_optimal_visits": int(stats_arr[ST_OPT_VISITS]),
        "n_quick_visits": int(stats_arr[ST_QUICK_VISITS]),
        "n_quick_stages": int(stats_arr[ST_QUICK_STAGES]),
        "fast": {
            "used": bool(use_fast),
            "scans": bool(fscan),
            "simd_level": simd_level(),
            "n_fast": int(stats_arr[ST_FAST]),
            "n_undecided": int(stats_arr[ST_UNDECIDED]),
            "n_exact": int(stats_arr[ST_EXACT]),
        },
    }
    if history:
        out["history"] = (hist_arr[:min(int(stats_arr[ST_ITER]), hist_len)].copy()
                          if fault not in (1, 3) else np.zeros(0, dtype=np.int64))
    if fault == 3:
        out["iter"] = 0
        return out
    out["labels"] = label_arr
    if fault == 1:
        out["iter"] = 0
        out["size"] = size_arr[:k]
        return out
    out["centers"] = C_arr
    out["withinss"] = W_arr[:k]
    out["size"] = size_arr[:k]
    return out


def _aligned_zeros(Py_ssize_t n, dt):
    """A zeroed 1-D array whose data start on a 64-byte boundary (full-width
    vector loads of the interleaved centre blocks then never split cache
    lines)."""
    item = np.dtype(dt).itemsize
    buf = np.zeros(n + 64 // item, dtype=dt)
    off = (-buf.ctypes.data % 64) // item
    return buf[off:off + n]


cdef void _single(const xfloat* X, const double* mu, Py_ssize_t m,
                  Py_ssize_t d, floating* C, floating* w) noexcept nogil:
    """[HW-26] in the working precision of ``C`` (``C`` zeroed on entry)."""
    cdef Py_ssize_t i, j
    cdef floating s = 0
    cdef floating t
    cdef floating fm = <floating>m
    for i in range(m):
        for j in range(d):
            C[j] = C[j] + _xv(X + i * d, mu, j, <floating>0)
    for j in range(d):
        C[j] = C[j] / fm
    for i in range(m):
        for j in range(d):
            t = _xv(X + i * d, mu, j, <floating>0) - C[j]
            s = s + t * t
    w[0] = s


def single_cluster_r(const xfloat[:, ::1] X, precision=None):
    """R's single-cluster result for ``k = 1`` (spec [HW-26]; R runs
    MacQueen's algorithm there, outside the Hartigan-Wong algorithm): the
    centre is the point-order sum divided by ``m``; the within sum of squares
    is accumulated point-major (i outer, j inner).  In ``precision``
    (default: the dtype of ``X``; float32 ``X`` may be computed in float64,
    reading fl64(x) without a copy).  Returns ``(center (1, d), withinss (1,))``."""
    cdef Py_ssize_t m = X.shape[0]
    cdef Py_ssize_t d = X.shape[1]
    cdef double[:, ::1] C64
    cdef float[:, ::1] C32
    cdef double w64 = 0
    cdef float w32 = 0
    if m < 1 or d < 1:
        raise ValueError("X must have at least one row and one column")
    dt = np.dtype(np.float64 if xfloat is double else np.float32)
    if precision is not None:
        p = np.dtype(precision)
        if p not in (np.float32, np.float64):
            raise ValueError("precision must be float32 or float64")
        if xfloat is double and p == np.float32:
            raise TypeError("float64 X in float32 precision: convert X to float32 first")
        dt = p
    C_arr = np.zeros((1, d), dtype=dt)
    if dt == np.float64:
        C64 = C_arr
        with nogil:
            _single(&X[0, 0], NULL, m, d, &C64[0, 0], &w64)
        return C_arr, np.array([w64], dtype=dt)
    C32 = C_arr
    if xfloat is float:
        with nogil:
            _single(&X[0, 0], NULL, m, d, &C32[0, 0], &w32)
    return C_arr, np.array([w32], dtype=dt)


def long_double_sum(const double[::1] a):
    """Sum in ``long double`` in index order, rounded once to double (the
    accumulation R's ``sum()`` uses; spec [HW-27]).  The format is the
    platform's C ``long double`` (see :func:`long_double_digits`), as in R."""
    cdef long double s = 0
    cdef Py_ssize_t i
    with nogil:
        for i in range(a.shape[0]):
            s = s + a[i]
    return <double>s


def long_double_digits():
    """Significand bits of this build's C ``long double`` (``LDBL_MANT_DIG``):
    64 for the x87 extended format (x86-64 Linux/macOS with GCC/Clang), 53
    where it is binary64 (MSVC, macOS arm64), 113 for binary128 (Linux
    aarch64).  R's extended-precision sums use the same type of its build."""
    return int(LDBL_MANT_DIG)


def column_major_sq_sum_r(const xfloat[:, ::1] X):
    """``totss`` as R reports it (spec [HW-27]): column means = long-double
    point-order sums divided by ``m`` in long double, rounded to double; then
    the long-double sum of ``(x_ij - mean_j)^2`` (each term rounded to
    double) in column-major order (j outer, i inner), computed through a
    column-group buffer so that row-major X is read row by row.  float32
    ``X`` is read as fl64(x) (exact) without a copy."""
    cdef Py_ssize_t m = X.shape[0]
    cdef Py_ssize_t d = X.shape[1]
    cdef Py_ssize_t i, j, jj, j0, B, Bc
    cdef long double total = 0
    cdef double t
    cdef double* col
    acc_arr = np.zeros(d, dtype=np.longdouble)
    mean_arr = np.zeros(d, dtype=np.float64)
    cdef long double[::1] acc = acc_arr
    cdef double[::1] mean = mean_arr
    B = _cols_per_pass(m, d, sizeof(double), sizeof(xfloat))
    buf_arr = np.empty(B * m, dtype=np.float64)
    cdef double[::1] buf = buf_arr
    with nogil:
        for i in range(m):
            for j in range(d):
                acc[j] = acc[j] + <long double>X[i, j]
        for j in range(d):
            mean[j] = <double>(acc[j] / <long double>m)
        j0 = 0
        while j0 < d:
            Bc = B if j0 + B <= d else d - j0
            for i in range(m):
                for jj in range(Bc):
                    t = <double>X[i, j0 + jj] - mean[j0 + jj]
                    buf[jj * m + i] = t * t
            for jj in range(Bc):
                col = &buf[jj * m]
                for i in range(m):
                    total = total + col[i]
            j0 += Bc
    return <double>total


def all_finite(const floating[::1] a):
    """True if no element of ``a`` is NaN or infinite (no temporaries)."""
    cdef Py_ssize_t i, n = a.shape[0]
    cdef floating z0 = 0, z1 = 0, z2 = 0, z3 = 0
    with nogil:
        i = 0
        while i + 4 <= n:           # NaN for NaN/inf, else 0
            z0 = z0 + (a[i] - a[i])
            z1 = z1 + (a[i + 1] - a[i + 1])
            z2 = z2 + (a[i + 2] - a[i + 2])
            z3 = z3 + (a[i + 3] - a[i + 3])
            i += 4
            if (i & 16383) == 0 and (z0 + z1 + z2 + z3) != (z0 + z1 + z2 + z3):
                break
        while i < n:
            z0 = z0 + (a[i] - a[i])
            i += 1
        z0 = z0 + z1 + z2 + z3
    return bool(z0 == z0)


def _set_scratch_bytes(Py_ssize_t nbytes):
    """Testing: set the scratch budget of the final sums (returns the old)."""
    global _SCRATCH_BYTES
    old = _SCRATCH_BYTES
    _SCRATCH_BYTES = max(nbytes, 1)
    return old


_LEVEL_NAMES = ("scalar", "sse2/neon", "avx2", "avx512")


def simd_level():
    """The vector width used by the certified fast distances: ``"scalar"``,
    ``"sse2/neon"`` (16-byte vectors), ``"avx2"`` or ``"avx512"``."""
    return _LEVEL_NAMES[hw_get_isa()]


def set_simd_level(level=None):
    """Select the fast-distance kernels (``None``: the best this CPU
    supports; or one of the names of :func:`simd_level`; levels above what the
    CPU supports fall back to the best supported).  Results never depend on
    it.  Returns the level in use.  Process-wide; not for use while other
    threads run the engine.  Environment variable at import:
    ``HARTIGAN_WONG_SIMD``."""
    if level is None:
        lv = -1
    elif level in _LEVEL_NAMES:
        lv = _LEVEL_NAMES.index(level)
    else:
        raise ValueError(f"level must be None or one of {_LEVEL_NAMES}; got {level!r}")
    if lv > hw_isa_supported():
        lv = -1
    hw_set_isa(lv)
    return simd_level()


def kernels_vectorized():
    """True if the distance kernels were compiled with SIMD vector extensions
    (GCC/Clang); False for the portable scalar fallback (same results)."""
    return bool(hw_kernels_vectorized())


set_simd_level(os.environ.get("HARTIGAN_WONG_SIMD") or None)
