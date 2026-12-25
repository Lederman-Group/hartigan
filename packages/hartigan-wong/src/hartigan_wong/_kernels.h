/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026, Roy R. Lederman
 *
 * Distance kernels of the hartigan-wong engine.
 *
 * Exact lanes: squared Euclidean distances from one point to the 8 G
 * clusters of G consecutive interleaved centre blocks (block g at offset
 * 8 d g; blk[8 j + r] = coordinate j of lane r).  Every lane is accumulated
 * exactly as delta(x, c) of the specification ([HW-1]): starting from +0,
 * adding (x_j - c_j) * (x_j - c_j), j = 0, 1, ..., d - 1, each operation
 * rounded in the working precision.  The lanes only run side by side in
 * SIMD registers, so every lane's bits equal those of the one-by-one sum.
 * Compile with -ffp-contract=off (no fused multiply-add).
 *
 * With `abandon`, the accumulation stops once every lane's partial sum has
 * reached its bound (partial sums of non-negative terms never decrease, so
 * such a lane can never end below its bound); the return value is the bit
 * mask of the lanes whose complete sum is below the bound.  Without
 * `abandon`, all sums are computed and all lane bits are returned.
 *
 * Row types: `_f64` / `_f32` kernels read rows of the working precision;
 * `_x32` kernels read binary32 rows in binary64 arithmetic: coordinate j is
 * fl(fl64(x_j) - mu_j) (the conversion is exact, so with mu = 0 it is
 * fl64(x_j) itself), i.e. every value equals the one the `_f64` kernel
 * reads from a binary64 copy of the rows with mu subtracted -- without the
 * copy.  `_x32n` kernels are the `_x32` kernels for mu = 0 (no subtraction;
 * fl64(x_j) - 0 = fl64(x_j) exactly, also for -0); the `hw_*_x32` entry
 * points select them for mu == NULL.  `mu` is ignored by the `_f64` /
 * `_f32` kernels.
 *
 * The kernels are written once as macros over a vector type (GCC/Clang
 * vector extensions, no intrinsics) and instantiated per instruction-set
 * level; plain C loops that compilers vectorise themselves were measured
 * 1.3-7x slower (GCC 12 vectorises the coordinate loop instead of the
 * lanes).
 */
#ifndef HARTIGAN_WONG_KERNELS_H
#define HARTIGAN_WONG_KERNELS_H

#include <stddef.h>
#include <string.h>

#define HW_LANES 8
#define HW_CHECK_EVERY 8

/* GCC/Clang vector extensions (no intrinsics); other compilers, and
 * HW_SCALAR_KERNELS, get the portable scalar kernels (same results) */
#if (defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 9)) && !defined(HW_SCALAR_KERNELS)
#define HW_VECTOR_KERNELS 1
#else
#define HW_VECTOR_KERNELS 0
#endif

static inline int hw_kernels_vectorized(void) { return HW_VECTOR_KERNELS; }

/* coordinate j of a row: same precision, or binary32 row in binary64 */
#define HW_LD_SAME(x, mu, j) ((x)[j])
#define HW_LD_X32(x, mu, j) ((double)(x)[j] - (mu)[j])
#define HW_LD_X32N(x, mu, j) ((double)(x)[j])

#if HW_VECTOR_KERNELS
/* fully unrolled register initialisation (not a copy loop through memory) */
#if defined(__clang__)
#define HW_UNROLL _Pragma("unroll")
#else
#define HW_UNROLL _Pragma("GCC unroll 16")
#endif

/* Exact lanes of G blocks of 8 clusters (blocks at stride 8 d in the
 * interleaved copy), in vectors VT of VW lanes (comparison type CT): more
 * blocks per call keep more independent vectors in flight (AVX2 / AVX-512). */
#define HW_DEFINE_LANES(NAME, T, XT, LD, VT, CT, VW, G, ATTR)            \
    ATTR static inline unsigned NAME(const XT *x, const double *mu,            \
                                     const T *blk, ptrdiff_t d,                \
                                     const T *bound, T *out, int abandon)      \
    {                                                                          \
        enum { NV = 8 / (VW), NC = (G) * (8 / (VW)) };                         \
        VT s[NC], b[NC];                                                       \
        ptrdiff_t j = 0;                                                       \
        int q, g, v, r;                                                        \
        unsigned mask = 0;                                                     \
        (void)mu;                                                              \
        HW_UNROLL                                                              \
        for (q = 0; q < NC; ++q) {                                             \
            memset(&s[q], 0, sizeof(VT));                                      \
            memcpy(&b[q], bound + q * (VW), sizeof(VT));                       \
        }                                                                      \
        while (j < d) {                                                        \
            ptrdiff_t stop = j + HW_CHECK_EVERY < d ? j + HW_CHECK_EVERY : d;  \
            for (; j < stop; ++j) {                                            \
                const T xj = LD(x, mu, j);                                     \
                for (g = 0; g < (G); ++g) {                                    \
                    const T *p = blk + (ptrdiff_t)g * 8 * d + 8 * j;           \
                    for (v = 0; v < NV; ++v) {                                 \
                        VT c, t;                                               \
                        memcpy(&c, p + v * (VW), sizeof(VT));                  \
                        t = xj - c;                                            \
                        s[g * NV + v] = s[g * NV + v] + t * t;                 \
                    }                                                          \
                }                                                              \
            }                                                                  \
            if (abandon) {                                                     \
                CT any = s[0] < b[0];                                          \
                long long alive = 0;                                           \
                for (q = 1; q < NC; ++q)                                       \
                    any = any | (s[q] < b[q]);                                 \
                for (r = 0; r < (VW); ++r)                                     \
                    alive |= any[r];                                           \
                if (!alive)                                                    \
                    return 0u;                                                 \
            }                                                                  \
        }                                                                      \
        for (q = 0; q < NC; ++q)                                               \
            memcpy(out + q * (VW), &s[q], sizeof(VT));                         \
        if (!abandon)                                                          \
            return (unsigned)((1ull << (8 * (G))) - 1u);                       \
        for (r = 0; r < 8 * (G); ++r)                                          \
            if (out[r] < bound[r])                                             \
                mask |= 1u << r;                                               \
        return mask;                                                           \
    }

#endif

/* the same 8 lanes one by one (any compiler) */
#define HW_DEFINE_LANES_SCALAR(NAME, T, XT, LD)                                \
    static inline unsigned NAME(const XT *x, const double *mu, const T *blk,   \
                                ptrdiff_t d, const T *bound, T *out,           \
                                int abandon)                                   \
    {                                                                          \
        T s[HW_LANES];                                                         \
        ptrdiff_t j = 0;                                                       \
        int r, any;                                                            \
        unsigned mask = 0;                                                     \
        (void)mu;                                                              \
        for (r = 0; r < HW_LANES; ++r)                                         \
            s[r] = (T)0;                                                       \
        while (j < d) {                                                        \
            ptrdiff_t stop = j + HW_CHECK_EVERY < d ? j + HW_CHECK_EVERY : d;  \
            for (; j < stop; ++j) {                                            \
                const T xj = LD(x, mu, j);                                     \
                const T *p = blk + HW_LANES * j;                               \
                for (r = 0; r < HW_LANES; ++r) {                               \
                    const T t = xj - p[r];                                     \
                    s[r] = s[r] + t * t;                                       \
                }                                                              \
            }                                                                  \
            if (abandon) {                                                     \
                any = 0;                                                       \
                for (r = 0; r < HW_LANES; ++r)                                 \
                    any |= s[r] < bound[r];                                    \
                if (!any)                                                      \
                    return 0u;                                                 \
            }                                                                  \
        }                                                                      \
        for (r = 0; r < HW_LANES; ++r)                                         \
            out[r] = s[r];                                                     \
        if (!abandon)                                                          \
            return 0xFFu;                                                      \
        for (r = 0; r < HW_LANES; ++r)                                         \
            if (out[r] < bound[r])                                             \
                mask |= 1u << r;                                               \
        return mask;                                                           \
    }

/* ------------------------------------------------------------------------
 * Fast (reassociated) squared distances with a certified error bound.
 *
 * hw_fast_*(x, c, d, klo, tiny, stop_at, &v) adds the SAME rounded terms
 * t_j = (x_j - c_j) * (x_j - c_j) as delta(x, c) of [HW-1], but in another
 * order (4 vector accumulators, scalar accumulators for the remainder, then
 * a fixed reduction tree).  For any
 * summation order of d non-negative terms each partial sum is rounded once,
 * |fl(a + b) - (a + b)| <= u |a + b| (also for subnormal results, where the
 * addition is exact), and every term passes through at most d - 1 additions;
 * so both the exact sequential value delta and the fast value v lie in
 * [S (1 - u)^(d-1), S (1 + u)^(d-1)], S = sum of the t_j, and
 *     v ((1-u)/(1+u))^(d-1) <= delta <= v ((1+u)/(1-u))^(d-1).
 * The caller scales v by klo <= ((1-u)/(1+u))^(d-1) / (1 + u) and
 * khi >= ((1+u)/(1-u))^(d-1) / (1 - u) (the extra factor absorbs the rounding
 * of the scaling product while it is a normal number; values below `tiny`
 * are not scaled) and decides comparisons on the interval; only undecided
 * comparisons need the exact sequential sum.  Returns 0 (v unset) when the
 * accumulation was abandoned because a prefix already certifies
 * delta >= stop_at (prefix sums of non-negative terms bound delta from below:
 * the sequential delta is at least its own prefix sum; only a finite prefix
 * value >= tiny is used, where the bound is proven); 1 otherwise.
 * ---------------------------------------------------------------------- */
#define HW_FAST_CHECK 128

#define HW_DEFINE_FAST(NAME, T, XT, VT, XVT, W, ATTR, LDV, LD)                \
    ATTR static int NAME(const XT *x, const double *mu, const T *c,            \
                         ptrdiff_t d, T klo, T tiny, T stop_at, T *out)        \
    {                                                                          \
        VT a0, a1, a2, a3, r;                                                  \
        T s = (T)0, p;                                                         \
        ptrdiff_t j = 0, l, h, next = HW_FAST_CHECK;                           \
        (void)mu;                                                              \
        memset(&a0, 0, sizeof(VT));                                            \
        memset(&a1, 0, sizeof(VT));                                            \
        memset(&a2, 0, sizeof(VT));                                            \
        memset(&a3, 0, sizeof(VT));                                            \
        for (; j + 4 * (W) <= d; j += 4 * (W)) {                               \
            VT x0, x1, x2, x3, c0, c1, c2, c3;                                 \
            LDV(VT, XVT, x0, x, mu, j);                                        \
            LDV(VT, XVT, x1, x, mu, j + (W));                                  \
            LDV(VT, XVT, x2, x, mu, j + 2 * (W));                              \
            LDV(VT, XVT, x3, x, mu, j + 3 * (W));                              \
            memcpy(&c0, c + j, sizeof(VT));                                    \
            memcpy(&c1, c + j + (W), sizeof(VT));                              \
            memcpy(&c2, c + j + 2 * (W), sizeof(VT));                          \
            memcpy(&c3, c + j + 3 * (W), sizeof(VT));                          \
            x0 = x0 - c0;                                                      \
            x1 = x1 - c1;                                                      \
            x2 = x2 - c2;                                                      \
            x3 = x3 - c3;                                                      \
            a0 = a0 + x0 * x0;                                                 \
            a1 = a1 + x1 * x1;                                                 \
            a2 = a2 + x2 * x2;                                                 \
            a3 = a3 + x3 * x3;                                                 \
            if (j + 4 * (W) >= next) {                                         \
                next += HW_FAST_CHECK;                                         \
                r = (a0 + a1) + (a2 + a3);                                     \
                for (h = (W) / 2; h >= 1; h /= 2)                              \
                    for (l = 0; l < h; ++l)                                    \
                        r[l] = r[l] + r[l + h];                                \
                p = r[0];                                                      \
                if (p >= tiny && p - p == (T)0 && p * klo >= stop_at)                           \
                    return 0;                                                  \
            }                                                                  \
        }                                                                      \
        for (; j + (W) <= d; j += (W)) {                                       \
            VT xt, ct;                                                         \
            LDV(VT, XVT, xt, x, mu, j);                                        \
            memcpy(&ct, c + j, sizeof(VT));                                    \
            xt = xt - ct;                                                      \
            a1 = a1 + xt * xt;                                                 \
            VT tmp = a1; a1 = a2; a2 = a3; a3 = tmp;                           \
        }                                                                      \
        {   /* remainder (< W terms): four scalar accumulators */             \
            T s0 = (T)0, s1 = (T)0, s2 = (T)0, s3 = (T)0, t;                   \
            for (l = 0; j < d; ++j, ++l) {                                     \
                t = LD(x, mu, j) - c[j];                                       \
                t = t * t;                                                     \
                switch (l & 3) {                                               \
                case 0: s0 = s0 + t; break;                                    \
                case 1: s1 = s1 + t; break;                                    \
                case 2: s2 = s2 + t; break;                                    \
                default: s3 = s3 + t; break;                                   \
                }                                                              \
            }                                                                  \
            s = (s0 + s1) + (s2 + s3);                                         \
        }                                                                      \
        r = (a0 + a1) + (a2 + a3);                                             \
        for (h = (W) / 2; h >= 1; h /= 2)    /* pairwise: lanes l and l+h */   \
            for (l = 0; l < h; ++l)                                            \
                r[l] = r[l] + r[l + h];                                        \
        *out = r[0] + s;                                                       \
        return 1;                                                              \
    }

/* scalar version (4 accumulators): any compiler, and the "scalar" ISA level */
#define HW_DEFINE_FAST_SCALAR(NAME, T, XT, LD)                                 \
    static int NAME(const XT *x, const double *mu, const T *c, ptrdiff_t d,    \
                    T klo, T tiny, T stop_at, T *out)                          \
    {                                                                          \
        T a0 = (T)0, a1 = (T)0, a2 = (T)0, a3 = (T)0, s = (T)0, p, t0, t1, t2, t3; \
        ptrdiff_t j = 0, next = HW_FAST_CHECK;                                 \
        (void)mu;                                                              \
        for (; j + 4 <= d; j += 4) {                                           \
            t0 = LD(x, mu, j) - c[j];                                          \
            t1 = LD(x, mu, j + 1) - c[j + 1];                                  \
            t2 = LD(x, mu, j + 2) - c[j + 2];                                  \
            t3 = LD(x, mu, j + 3) - c[j + 3];                                  \
            a0 = a0 + t0 * t0;                                                 \
            a1 = a1 + t1 * t1;                                                 \
            a2 = a2 + t2 * t2;                                                 \
            a3 = a3 + t3 * t3;                                                 \
            if (j + 4 >= next) {                                               \
                next += HW_FAST_CHECK;                                         \
                p = (a0 + a1) + (a2 + a3);                                     \
                if (p >= tiny && p - p == (T)0 && p * klo >= stop_at)                           \
                    return 0;                                                  \
            }                                                                  \
        }                                                                      \
        for (; j < d; ++j) {                                                   \
            t0 = LD(x, mu, j) - c[j];                                          \
            s = s + t0 * t0;                                                   \
        }                                                                      \
        *out = ((a0 + a1) + (a2 + a3)) + s;                                    \
        return 1;                                                              \
    }

/* vector loads of W row coordinates: same precision, or W binary32 values
 * converted (exactly) to binary64 minus mu */
#define HW_LDV_SAME(VT, XVT, dst, x, mu, j) memcpy(&(dst), (x) + (j), sizeof(VT))
#define HW_LDV_X32(VT, XVT, dst, x, mu, j)                                     \
    do {                                                                       \
        XVT xf_;                                                               \
        VT mu_;                                                                \
        memcpy(&xf_, (x) + (j), sizeof(XVT));                                  \
        memcpy(&mu_, (mu) + (j), sizeof(VT));                                  \
        (dst) = __builtin_convertvector(xf_, VT) - mu_;                        \
    } while (0)
#define HW_LDV_X32N(VT, XVT, dst, x, mu, j)                                    \
    do {                                                                       \
        XVT xf_;                                                               \
        memcpy(&xf_, (x) + (j), sizeof(XVT));                                  \
        (dst) = __builtin_convertvector(xf_, VT);                              \
    } while (0)

/* ISA levels: 0 scalar, 1 baseline 16-byte vectors (SSE2 / NEON),
 * 2 AVX2 (32-byte), 3 AVX-512F (64-byte).  Only the speed differs: every
 * decision is certified or made on exact values. */
HW_DEFINE_LANES_SCALAR(hw_lanes_f64_scalar, double, double, HW_LD_SAME)
HW_DEFINE_LANES_SCALAR(hw_lanes_x32_scalar, double, float, HW_LD_X32)
HW_DEFINE_LANES_SCALAR(hw_lanes_x32n_scalar, double, float, HW_LD_X32N)
HW_DEFINE_LANES_SCALAR(hw_lanes_f32_scalar, float, float, HW_LD_SAME)
HW_DEFINE_FAST_SCALAR(hw_fast_f64_scalar, double, double, HW_LD_SAME)
HW_DEFINE_FAST_SCALAR(hw_fast_x32_scalar, double, float, HW_LD_X32)
HW_DEFINE_FAST_SCALAR(hw_fast_x32n_scalar, double, float, HW_LD_X32N)
HW_DEFINE_FAST_SCALAR(hw_fast_f32_scalar, float, float, HW_LD_SAME)

#if HW_VECTOR_KERNELS
typedef double hw_v2d __attribute__((vector_size(16)));
typedef long long hw_v2l __attribute__((vector_size(16)));
typedef float hw_v2f __attribute__((vector_size(8)));
typedef float hw_v4f __attribute__((vector_size(16)));
typedef int hw_v4i __attribute__((vector_size(16)));
HW_DEFINE_LANES(hw_lanes_f64_v16, double, double, HW_LD_SAME, hw_v2d, hw_v2l, 2, 1, )
HW_DEFINE_LANES(hw_lanes_x32_v16, double, float, HW_LD_X32, hw_v2d, hw_v2l, 2, 1, )
HW_DEFINE_LANES(hw_lanes_x32n_v16, double, float, HW_LD_X32N, hw_v2d, hw_v2l, 2, 1, )
HW_DEFINE_LANES(hw_lanes_f32_v16, float, float, HW_LD_SAME, hw_v4f, hw_v4i, 4, 1, )
HW_DEFINE_FAST(hw_fast_f64_v16, double, double, hw_v2d, hw_v2d, 2, , HW_LDV_SAME, HW_LD_SAME)
HW_DEFINE_FAST(hw_fast_x32_v16, double, float, hw_v2d, hw_v2f, 2, , HW_LDV_X32, HW_LD_X32)
HW_DEFINE_FAST(hw_fast_x32n_v16, double, float, hw_v2d, hw_v2f, 2, , HW_LDV_X32N, HW_LD_X32N)
HW_DEFINE_FAST(hw_fast_f32_v16, float, float, hw_v4f, hw_v4f, 4, , HW_LDV_SAME, HW_LD_SAME)
#if (defined(__x86_64__) || defined(__i386__)) && !defined(HW_NO_RUNTIME_DISPATCH)
#define HW_X86_DISPATCH 1
typedef double hw_v4d __attribute__((vector_size(32)));
typedef long long hw_v4l __attribute__((vector_size(32)));
typedef float hw_v8f __attribute__((vector_size(32)));
typedef int hw_v8i __attribute__((vector_size(32)));
typedef double hw_v8d __attribute__((vector_size(64)));
typedef long long hw_v8l __attribute__((vector_size(64)));
typedef float hw_v16f __attribute__((vector_size(64)));
#define HW_AVX2 __attribute__((target("avx2")))
#define HW_AVX512 __attribute__((target("avx512f")))
HW_DEFINE_LANES(hw_lanes_f64_avx2, double, double, HW_LD_SAME, hw_v4d, hw_v4l, 4, 2, HW_AVX2)
HW_DEFINE_LANES(hw_lanes_x32_avx2, double, float, HW_LD_X32, hw_v4d, hw_v4l, 4, 2, HW_AVX2)
HW_DEFINE_LANES(hw_lanes_x32n_avx2, double, float, HW_LD_X32N, hw_v4d, hw_v4l, 4, 2, HW_AVX2)
HW_DEFINE_LANES(hw_lanes_f32_avx2, float, float, HW_LD_SAME, hw_v8f, hw_v8i, 8, 4, HW_AVX2)
HW_DEFINE_FAST(hw_fast_f64_avx2, double, double, hw_v4d, hw_v4d, 4, HW_AVX2, HW_LDV_SAME, HW_LD_SAME)
HW_DEFINE_FAST(hw_fast_x32_avx2, double, float, hw_v4d, hw_v4f, 4, HW_AVX2, HW_LDV_X32, HW_LD_X32)
HW_DEFINE_FAST(hw_fast_x32n_avx2, double, float, hw_v4d, hw_v4f, 4, HW_AVX2, HW_LDV_X32N, HW_LD_X32N)
HW_DEFINE_FAST(hw_fast_f32_avx2, float, float, hw_v8f, hw_v8f, 8, HW_AVX2, HW_LDV_SAME, HW_LD_SAME)
HW_DEFINE_LANES(hw_lanes_f64_avx512, double, double, HW_LD_SAME, hw_v8d, hw_v8l, 8, 4, HW_AVX512)
HW_DEFINE_LANES(hw_lanes_x32_avx512, double, float, HW_LD_X32, hw_v8d, hw_v8l, 8, 4, HW_AVX512)
HW_DEFINE_LANES(hw_lanes_x32n_avx512, double, float, HW_LD_X32N, hw_v8d, hw_v8l, 8, 4, HW_AVX512)
HW_DEFINE_LANES(hw_lanes_f32_avx512, float, float, HW_LD_SAME, hw_v8f, hw_v8i, 8, 4, HW_AVX512)
HW_DEFINE_FAST(hw_fast_f64_avx512, double, double, hw_v8d, hw_v8d, 8, HW_AVX512, HW_LDV_SAME, HW_LD_SAME)
HW_DEFINE_FAST(hw_fast_x32_avx512, double, float, hw_v8d, hw_v8f, 8, HW_AVX512, HW_LDV_X32, HW_LD_X32)
HW_DEFINE_FAST(hw_fast_x32n_avx512, double, float, hw_v8d, hw_v8f, 8, HW_AVX512, HW_LDV_X32N, HW_LD_X32N)
HW_DEFINE_FAST(hw_fast_f32_avx512, float, float, hw_v16f, hw_v16f, 16, HW_AVX512, HW_LDV_SAME, HW_LD_SAME)
#endif
#endif
#ifndef HW_X86_DISPATCH
#define HW_X86_DISPATCH 0
#endif

/* the 8-lane kernels of the baseline (also used by the wider levels for
 * small k) */
#if HW_VECTOR_KERNELS
#define hw_lanes_f64_base hw_lanes_f64_v16
#define hw_lanes_x32_base hw_lanes_x32_v16
#define hw_lanes_x32n_base hw_lanes_x32n_v16
#define hw_lanes_f32_base hw_lanes_f32_v16
#else
#define hw_lanes_f64_base hw_lanes_f64_scalar
#define hw_lanes_x32_base hw_lanes_x32_scalar
#define hw_lanes_x32n_base hw_lanes_x32n_scalar
#define hw_lanes_f32_base hw_lanes_f32_scalar
#endif

typedef unsigned (*hw_lanes_f64_fn)(const double *, const double *, const double *,
                                    ptrdiff_t, const double *, double *, int);
typedef unsigned (*hw_lanes_x32_fn)(const float *, const double *, const double *,
                                    ptrdiff_t, const double *, double *, int);
typedef unsigned (*hw_lanes_f32_fn)(const float *, const double *, const float *,
                                    ptrdiff_t, const float *, float *, int);
typedef int (*hw_fast_f64_fn)(const double *, const double *, const double *,
                              ptrdiff_t, double, double, double, double *);
typedef int (*hw_fast_x32_fn)(const float *, const double *, const double *,
                              ptrdiff_t, double, double, double, double *);
typedef int (*hw_fast_f32_fn)(const float *, const double *, const float *,
                              ptrdiff_t, float, float, float, float *);

/* the kernels of the selected level */
static struct {
    int level, blocks_f64, blocks_f32;
    hw_lanes_f64_fn lanes_f64;
    hw_lanes_x32_fn lanes_x32, lanes_x32n;
    hw_lanes_f32_fn lanes_f32;
    hw_fast_f64_fn fast_f64;
    hw_fast_x32_fn fast_x32, fast_x32n;
    hw_fast_f32_fn fast_f32;
} hw_k = {0, 1, 1, hw_lanes_f64_base, hw_lanes_x32_base, hw_lanes_x32n_base,
          hw_lanes_f32_base, hw_fast_f64_scalar, hw_fast_x32_scalar,
          hw_fast_x32n_scalar, hw_fast_f32_scalar};

/* highest ISA level usable on this CPU */
static int hw_isa_supported(void)
{
#if HW_X86_DISPATCH
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f"))
        return 3;
    if (__builtin_cpu_supports("avx2"))
        return 2;
#endif
    return HW_VECTOR_KERNELS;
}

#define HW_SELECT_LANES(SFX, G64, G32)                                         \
    do {                                                                       \
        hw_k.blocks_f64 = G64;                                                 \
        hw_k.blocks_f32 = G32;                                                 \
        hw_k.lanes_f64 = hw_lanes_f64_##SFX;                                   \
        hw_k.lanes_x32 = hw_lanes_x32_##SFX;                                   \
        hw_k.lanes_x32n = hw_lanes_x32n_##SFX;                                 \
        hw_k.lanes_f32 = hw_lanes_f32_##SFX;                                   \
    } while (0)
#define HW_SELECT_FAST(SFX)                                                    \
    do {                                                                       \
        hw_k.fast_f64 = hw_fast_f64_##SFX;                                     \
        hw_k.fast_x32 = hw_fast_x32_##SFX;                                     \
        hw_k.fast_x32n = hw_fast_x32n_##SFX;                                   \
        hw_k.fast_f32 = hw_fast_f32_##SFX;                                     \
    } while (0)

/* select the kernels of `level` (clamped to the supported range); returns
 * the level in use */
static int hw_set_isa(int level)
{
    int top = hw_isa_supported();
    if (level < 0 || level > top)
        level = top;
    HW_SELECT_LANES(base, 1, 1);
    HW_SELECT_FAST(scalar);
#if HW_VECTOR_KERNELS
    if (level >= 1)
        HW_SELECT_FAST(v16);
#endif
#if HW_X86_DISPATCH
    if (level == 2) {
        HW_SELECT_LANES(avx2, 2, 4);
        HW_SELECT_FAST(avx2);
    } else if (level == 3) {
        HW_SELECT_LANES(avx512, 4, 4);
        HW_SELECT_FAST(avx512);
    }
#endif
    hw_k.level = level;
    return level;
}

static inline int hw_get_isa(void) { return hw_k.level; }

/* blocks of 8 clusters per lanes call of the selected level */
static inline int hw_lanes_blocks(int f32) { return f32 ? hw_k.blocks_f32 : hw_k.blocks_f64; }

/* exact lanes of g consecutive blocks: g == 1 (baseline kernel) or
 * g == hw_lanes_blocks(..) (the kernel of the selected level) */
static inline unsigned hw_lanes_f64(int g, const double *x, const double *blk,
                                    ptrdiff_t d, const double *bound, double *out,
                                    int abandon)
{
    if (g == 1)
        return hw_lanes_f64_base(x, NULL, blk, d, bound, out, abandon);
    return hw_k.lanes_f64(x, NULL, blk, d, bound, out, abandon);
}
static inline unsigned hw_lanes_x32(int g, const float *x, const double *mu,
                                    const double *blk, ptrdiff_t d,
                                    const double *bound, double *out, int abandon)
{
    if (g == 1)
        return mu == NULL ? hw_lanes_x32n_base(x, mu, blk, d, bound, out, abandon)
                          : hw_lanes_x32_base(x, mu, blk, d, bound, out, abandon);
    return mu == NULL ? hw_k.lanes_x32n(x, mu, blk, d, bound, out, abandon)
                      : hw_k.lanes_x32(x, mu, blk, d, bound, out, abandon);
}
static inline unsigned hw_lanes_f32(int g, const float *x, const float *blk,
                                    ptrdiff_t d, const float *bound, float *out,
                                    int abandon)
{
    if (g == 1)
        return hw_lanes_f32_base(x, NULL, blk, d, bound, out, abandon);
    return hw_k.lanes_f32(x, NULL, blk, d, bound, out, abandon);
}

static inline int hw_fast_f64(const double *x, const double *c, ptrdiff_t d,
                              double klo, double tiny, double stop_at, double *out)
{
    return hw_k.fast_f64(x, NULL, c, d, klo, tiny, stop_at, out);
}
static inline int hw_fast_x32(const float *x, const double *mu, const double *c,
                              ptrdiff_t d, double klo, double tiny, double stop_at,
                              double *out)
{
    return mu == NULL ? hw_k.fast_x32n(x, mu, c, d, klo, tiny, stop_at, out)
                      : hw_k.fast_x32(x, mu, c, d, klo, tiny, stop_at, out);
}
static inline int hw_fast_f32(const float *x, const float *c, ptrdiff_t d,
                              float klo, float tiny, float stop_at, float *out)
{
    return hw_k.fast_f32(x, NULL, c, d, klo, tiny, stop_at, out);
}

#endif /* HARTIGAN_WONG_KERNELS_H */
