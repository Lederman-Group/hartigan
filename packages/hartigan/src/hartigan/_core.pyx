# cython: language_level=3, boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True, nonecheck=False, embedsignature=True
# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Compiled core of ``hartigan`` (Cython + C; native thread pool, no OpenMP).

The Python layer reaches it only through :mod:`hartigan._dispatch`:
``run`` (one local search from a partition), ``kmeans_plusplus``,
``assign_nearest``, ``pairwise_sqdist``, ``refill_empty``, ``column_mean``,
``hartigan_classify`` and the RNG test hooks; ``hartigan-gpu`` also uses
hogwild's per-pass draws and schedule (``hogwild_draw``,
``hogwild_schedule``).  The arithmetic is fixed by ``_hk_kernels.h``
(distance summation order, RNG) and the rigorous transfer test of DESIGN.md
section 3.1, so that another implementation of the same functions (the
pure-Python ``hartigan.reference``, the GPU backend) can make identical
decisions.

Layout and threading:

* data rows are contiguous (row-major ``X``), centroids rows contiguous;
* the hot loops run without the GIL; parallel loops and regions (the
  native thread pool of ``_hk_pool.h``, shared through
  :mod:`hartigan._hk_threads`) write per-point results or per-fixed-chunk
  partial sums that are combined in a fixed order, so no result depends on
  the number of threads;
* float32 data are never copied: a row element is read as
  ``float64(x) - mu`` (``mu``: the centring offset), bit-identical to the
  float64 path whose centred copy holds ``fl(x - mu)``.

The module is one compilation unit (so that the hot paths inline across
parts) made of this file and the parts it includes:

=======================  ====================================================
``_core_state.pxi``      cluster state, rounding-error model, rigorous transfer
                         test, SSE / classification reductions, visiting orders
``_core_exact.pxi``      the exact engine: live-set clocks, Hamerly-type
                         bounds, side-effect-free evaluation, pointwise epochs
``_core_gemm.pxi``       hogwild's GEMM screen (``hogwild_engine="gemm"``; BLAS
                         of SciPy, bound at run time)
``_core_batched.pxi``    the batched engine (block-parallel speculation, drift
                         certificate) used by sequential epochs with threads
``_core_par.pxi``        parallel loops and team jobs on the thread pool
``_core_epochs.pxi``     run record, core parameters, the exact-epoch driver
``_core_hogwild.pxi``    hogwild (multithreaded mini-batch Hartigan)
``_core_smartigan.pxi``  Smartigan / Smartigan*
``_core_kmeanspp.pxi``   greedy k-means++
``_core_run.pxi``        argument handling and ``run``
``_core_misc.pxi``       nearest centres, distances, refill, column means,
                         classification of a partition
=======================  ====================================================

The exact engine (``sequential`` and every exact phase; DESIGN.md §2.2):
each point keeps the logical clock of its last evaluation, every cluster the
clock of its last change; a point whose last evaluation found it certainly
stable is skipped while nothing changed, and re-evaluated against the
changed candidates only when its own cluster did not change (unchanged
candidates were certainly excluded).  With several threads, distances of
the next block of points are computed in parallel against the block-start
centroids and reused for every cluster that did not change during the
sequential scan of the block (bit-identical values).  All of this only
skips or reuses work whose result is provably the same, so decisions equal
the full evaluation of the transfer test.
"""

from cython cimport floating
from libc.stdint cimport int32_t, int64_t, uint8_t, uint64_t
from libc.math cimport sqrt, fabs, ceil, frexp, ldexp, isfinite, INFINITY, NAN
from libc.stdlib cimport malloc, calloc, free, qsort
from libc.string cimport memcpy, memset, memcmp
from cpython.exc cimport PyErr_CheckSignals
from cpython.ref cimport PyObject
from cpython.pycapsule cimport PyCapsule_GetName, PyCapsule_GetPointer

import os

import numpy as np

cdef extern from "_hk_kernels.h" nogil:
    double HKC_U
    double HKC_ETA
    double HKC_P10
    double HKC_P30
    double HKC_P1070
    double HKC_P1074
    double HKC_P1072
    double HKC_P1071
    double HKC_P1000
    double HKC_P1044
    double HKC_P511
    double HKC_P1022
    double HKC_P1023
    double hkc_sqdist_f64(const double* x, const double* c, int64_t d, double bound)
    double hkc_sqdist_f32(const float* x, const double* mu, const double* c, int64_t d,
                          double bound)
    double hkc_two_sum(double a, double b, double* err)
    double hkc_absmax(const double* c, int64_t n)
    int64_t hkc_screen_float(const float* g, const double* t, const double* beta,
                             const double* gam, int64_t lo, int64_t hi, double q, double c1,
                             double kSH, double kap, uint8_t* f)
    int64_t hkc_screen_double(const double* g, const double* t, const double* beta,
                              const double* gam, int64_t lo, int64_t hi, double q, double c1,
                              double kSH, double kap, uint8_t* f)
    void hkc_trim_heap()
    void hkc_csum_f64(double* hi, double* lo, const double* X, int64_t d, int64_t d0,
                      int64_t d1, const int64_t* m, int64_t nm, const double* w)
    void hkc_csum_f32(double* hi, double* lo, const float* X, const double* mu, int64_t d,
                      int64_t d0, int64_t d1, const int64_t* m, int64_t nm, const double* w)
    ctypedef struct hkc_rng:
        uint64_t s[4]
    void hkc_rng_seed(hkc_rng* r, uint64_t seed)
    uint64_t hkc_rng_next(hkc_rng* r)
    double hkc_rng_uniform(hkc_rng* r)
    uint64_t hkc_rng_bounded(hkc_rng* r, uint64_t n)
    void hkc_rng_shuffle(hkc_rng* r, int64_t* a, int64_t n)
    uint64_t hkc_derive_seed(uint64_t key, uint64_t counter)
    void hkc_cpu_features(int* avx2, int* fma, int* bmi2, int* f16c, int* avx512)
    ctypedef struct hkc_pstate:
        int64_t ev
        int64_t cref
        double da
        double ub
        double lb
        double pref
        uint8_t und
    hkc_pstate* hkc_pstate_alloc(int64_t n, void** raw)
    void HKC_PREFETCH(const void* p)

cdef extern from "_hk_team.h" nogil:
    ctypedef struct hkc_team:
        pass
    void hkc_team_init(hkc_team* t)
    void hkc_team_idle(hkc_team* t, unsigned* n)
    void hkc_team_publish(hkc_team* t, int64_t nchunks)
    int hkc_team_claim(hkc_team* t, int64_t* chunk)
    void hkc_team_done(hkc_team* t)
    void hkc_team_wait(hkc_team* t)
    void hkc_team_stop(hkc_team* t)
    void hkc_aadd(uint64_t* p, uint64_t v)
    uint64_t hkc_ald(uint64_t* p)

cdef extern from "_hk_pool.h" nogil:
    ctypedef void (*hkc_region_fn)(void* arg, int tid, int nthreads) noexcept nogil
    ctypedef void (*hkc_range_fn)(void* arg, int64_t lo, int64_t hi, int tid) noexcept nogil
    int HKC_MAX_THREADS
    int hkc_pool_bind(const void* api)
    void hkc_wait_policy_init()
    unsigned hkc_wait_spin_rounds()
    int hkc_parallel(int nthreads, hkc_region_fn fn, void* arg)
    int hkc_parallel_for(int nthreads, int64_t n, int64_t chunk, hkc_range_fn fn, void* arg)
    int hkc_pfor_threads(int nthreads, int64_t n, int64_t chunk)

cdef extern from *:
    """
    #ifndef HKC_VARIANT
    #define HKC_VARIANT "baseline"
    #endif
    static const char* hkc_variant(void) { return HKC_VARIANT; }
    """
    const char* hkc_variant()

variant = "_core_" + hkc_variant().decode("ascii")

# the process-wide thread pool (one for every core variant; fork-safe: a
# fork child re-creates its workers lazily, see _hk_pool.h)
from hartigan import _hk_threads

if hkc_pool_bind(PyCapsule_GetPointer(_hk_threads._C_API, b"hartigan._hk_threads._C_API")) != 0:
    raise ImportError("hartigan._hk_threads: incompatible thread pool (ABI)")
hkc_wait_policy_init()   # HARTIGAN_WAIT_POLICY / OMP_WAIT_POLICY (team waits)


def wait_spin_rounds():
    """Spin rounds of this module's team waits (0: passive wait policy)."""
    return int(hkc_wait_spin_rounds())

#: how the parallel work runs: the native pool and its blocking-wait backend
threading_layer = "native/" + _hk_threads.SYNC_BACKEND


cdef double INF = INFINITY
cdef Py_ssize_t RCH = 2048          # fixed reduction chunk (points)
cdef enum:
    A_SEQ = 0
    A_HW = 1
    A_HOG = 2
    A_SMART = 3
    A_SMARTSTAR = 4
cdef enum:
    O_INDEX = 0
    O_PERM = 1
    O_RESHUFFLE = 2


# the parts of the module (textual includes; see the docstring)
include "_core_state.pxi"
include "_core_exact.pxi"
include "_core_gemm.pxi"
include "_core_batched.pxi"
include "_core_par.pxi"
include "_core_epochs.pxi"
include "_core_hogwild.pxi"
include "_core_smartigan.pxi"
include "_core_kmeanspp.pxi"
include "_core_run.pxi"
include "_core_misc.pxi"


# ===========================================================================
# RNG test hooks, the hogwild draws for other backends, CPU features
# ===========================================================================
def rng_permutations(seed, Py_ssize_t n, Py_ssize_t count):
    cdef hkc_rng r
    cdef Py_ssize_t c
    out = np.zeros((count, n), dtype=np.int64)
    p = np.arange(n, dtype=np.int64)
    cdef int64_t[::1] pv = p
    hkc_rng_seed(&r, <uint64_t>int(seed))
    for c in range(count):
        if n > 0:
            hkc_rng_shuffle(&r, &pv[0], n)
        out[c] = p
    return out


def rng_raw(seed, Py_ssize_t count):
    cdef hkc_rng r
    cdef Py_ssize_t i
    out = np.zeros(count, dtype=np.uint64)
    cdef uint64_t[::1] ov = out
    hkc_rng_seed(&r, <uint64_t>int(seed))
    for i in range(count):
        ov[i] = hkc_rng_next(&r)
    return out


def rng_bounded(seed, n, Py_ssize_t count):
    cdef hkc_rng r
    cdef Py_ssize_t i
    cdef uint64_t nn = <uint64_t>int(n) if int(n) >= 1 else 0
    if nn < 1:
        raise ValueError("n must be >= 1")
    out = np.zeros(count, dtype=np.uint64)
    cdef uint64_t[::1] ov = out
    hkc_rng_seed(&r, <uint64_t>int(seed))
    for i in range(count):
        ov[i] = hkc_rng_bounded(&r, nn)
    return out


def hogwild_schedule(Py_ssize_t n, Py_ssize_t k, double batch_fraction, int patience=0,
                     double stall_fraction=0.0):
    """``(B, patience, few_moves, stall)`` of a hogwild run: the batch size,
    the number of quiet passes before the finish, and the opt-in stagnation
    rule (``stall`` passes with at most ``few_moves`` transfers; off, and
    ``few_moves == -1``, when ``stall_fraction == 0``).  ``patience=0``:
    the paper's rule."""
    cdef Py_ssize_t B
    cdef int pat, stall
    cdef long long few
    if n < 1 or k < 1:
        raise ValueError("n and k must be >= 1")
    _hog_schedule(n, k, batch_fraction, patience, stall_fraction, &B, &pat, &few, &stall)
    return int(B), int(pat), int(few), int(stall)


def hogwild_draw(key, long long pas, cnt, Py_ssize_t n, Py_ssize_t B):
    """The random draws of hogwild pass ``pas`` (1-based) for the cluster
    sizes ``cnt`` (int64, k): ``(rank, mask)``.  ``rank[c]`` is the index,
    in index order, of cluster ``c``'s held-out member among its members
    (-1 for an empty cluster); bit ``p`` of ``mask`` (uint8, little-endian
    bit order) is set iff the ``p``-th non-held point (index order) is in
    the batch of ``min(B, n - n_held)`` points.  Exactly the draws of the
    engine's pass (for other backends, e.g. ``hartigan-gpu``); the same as
    ``hogwild_ranks`` followed by ``hogwild_mask``."""
    if int(np.sum(cnt)) != n:
        raise ValueError("cnt must sum to n")
    rank, used = hogwild_ranks(key, pas, cnt)
    return rank, hogwild_mask(key, pas, used, n - int(np.count_nonzero(rank >= 0)), B)


def hogwild_ranks(key, long long pas, cnt):
    """The held-out ranks of :func:`hogwild_draw` and the number of outputs
    of the pass stream they used: ``(rank, used)``.  ``used`` is the number
    of non-empty clusters unless a bounded draw was rejected (probability
    about ``cnt / 2^64`` per draw), so the batch (:func:`hogwild_mask`) can
    be drawn before the counts are known and checked afterwards."""
    cdef const int64_t[::1] cv = np.ascontiguousarray(cnt, dtype=np.int64)
    cdef Py_ssize_t k = cv.shape[0]
    cdef hkc_rng r, r0
    cdef Py_ssize_t used = 0
    cdef uint64_t kk = <uint64_t>int(key)
    if k < 1 or pas < 1:
        raise ValueError("need k >= 1 and pas >= 1")
    rank_a = np.empty(k, dtype=np.int64)
    cdef int64_t[::1] rv = rank_a
    with nogil:
        _hog_ranks(&r, kk, pas, &cv[0], k, &rv[0])
        hkc_rng_seed(&r0, hkc_derive_seed(kk, <uint64_t>(pas - 1)))
        while memcmp(&r0, &r, sizeof(hkc_rng)) != 0:
            hkc_rng_next(&r0)
            used += 1
    return rank_a, int(used)


def hogwild_mask(key, long long pas, Py_ssize_t used, Py_ssize_t left, Py_ssize_t B):
    """The batch mask of :func:`hogwild_draw` over the ``left`` non-held
    points, drawn after ``used`` outputs of the pass stream."""
    cdef hkc_rng r
    cdef Py_ssize_t p, i
    cdef Py_ssize_t n_free = left
    cdef uint64_t kk = <uint64_t>int(key)
    cdef Py_ssize_t need = B if B < left else left
    if pas < 1 or used < 0 or left < 0:
        raise ValueError("need pas >= 1, used >= 0 and left >= 0")
    mask_a = np.zeros((left + 7) // 8 + 1, dtype=np.uint8)
    cdef uint8_t[::1] mv = mask_a
    with nogil:
        hkc_rng_seed(&r, hkc_derive_seed(kk, <uint64_t>(pas - 1)))
        for i in range(used):
            hkc_rng_next(&r)
        p = 0
        while need > 0:
            if _hog_take(&r, &left, &need):
                mv[p >> 3] |= <uint8_t>(1 << (p & 7))
            p += 1
    return mask_a[: (n_free + 7) // 8]


def derive_seed(key, counter):
    return int(hkc_derive_seed(<uint64_t>int(key), <uint64_t>int(counter)))


def cpu_features():
    cdef int avx2, fma, bmi2, f16c, avx512
    hkc_cpu_features(&avx2, &fma, &bmi2, &f16c, &avx512)
    v3 = bool(avx2 and fma and bmi2 and f16c)
    return {"avx2": bool(avx2), "fma": bool(fma), "bmi2": bool(bmi2), "f16c": bool(f16c),
            "avx512": bool(avx512), "x86_64_v3": v3, "x86_64_v4": v3 and bool(avx512)}


def max_threads():
    """The default thread count (:func:`hartigan._threads.default_threads`:
    threadpoolctl limit, ``HARTIGAN_NUM_THREADS``, ``OMP_NUM_THREADS``,
    usable CPUs)."""
    from hartigan import _threads as _t
    return _t.default_threads()
