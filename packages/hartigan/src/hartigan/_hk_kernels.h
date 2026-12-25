/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026, Roy R. Lederman
 *
 * Low-level building blocks of the Cython core (included by _core.pyx):
 *
 *   - the squared-distance kernel: 16 accumulator lanes per chunk of 128
 *     dimensions, folded by a fixed tree, chunk totals added in order, with
 *     early abandoning after every chunk (DESIGN.md section 1, "SIMD"): a
 *     fixed summation order, so that every ISA variant and every backend
 *     that follows it computes bit-identical distances.
 *     Partial sums of non-negative terms never decrease, hence a returned
 *     value < bound is the complete sum and a value >= bound means the
 *     complete sum is >= bound;
 *   - the portable RNG: xoshiro256** seeded by splitmix64, Lemire's bounded
 *     integers, Fisher-Yates shuffles, and the counter-based stream
 *     derivation `hkc_derive_seed` (DESIGN.md section 4; replicated in
 *     hartigan.reference).  xoshiro256** and splitmix64: D. Blackman and
 *     S. Vigna; bounded integers: D. Lemire (ACM TOMACS 2019);
 *   - TwoSum and the constants of the rounding-error model (DESIGN.md 3.1).
 *
 * Compiled without fast-math and with -ffp-contract=off: every floating-point
 * operation is the IEEE-754 binary64 operation written here.
 */
#ifndef HK_CY_KERNELS_H
#define HK_CY_KERNELS_H

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

#if defined(_MSC_VER)
#define HKC_RESTRICT __restrict
#else
#define HKC_RESTRICT __restrict__
#endif
#ifndef HKC_INLINE /* same definition as _hk_sync.h (both are included by the core) */
#define HKC_INLINE static __inline
#endif

/* ---- per-point bookkeeping of the acceleration engine ------------------- */
/* One 64-byte record per point (array of structures, 64-byte aligned): a
 * visit in random order touches one cache line instead of one per field.  A
 * pure layout choice; no effect on
 * any result. */
typedef struct {
  int64_t ev;     /* clock of the last evaluation (-1: never) */
  int64_t cref;   /* checkpoint of the bounds (-1: invalid) */
  double da;      /* computed squared distance to the own centroid then */
  double ub;      /* upper bound of ||x - c_a|| */
  double lb;      /* lower bound of min_{j != a} ||x - c_j|| */
  double pref;    /* cumulative own-cluster drift at the bounds' reference */
  uint8_t und;    /* undecided at that evaluation */
  uint8_t pad_[15];
} hkc_pstate;

/* zeroed, 64-byte aligned array of n records; *raw receives the pointer to free */
HKC_INLINE hkc_pstate* hkc_pstate_alloc(int64_t n, void** raw) {
  void* r = calloc((size_t)n * sizeof(hkc_pstate) + 64, 1);
  *raw = r;
  if (r == NULL) return NULL;
  return (hkc_pstate*)(((uintptr_t)r + 63) & ~(uintptr_t)63);
}

/* software prefetch (a hint only) */
#if defined(_MSC_VER)
#if defined(_M_X64) || defined(_M_IX86)
#include <xmmintrin.h>
#define HKC_PREFETCH(p) _mm_prefetch((const char*)(p), _MM_HINT_T0)
#else
#define HKC_PREFETCH(p) ((void)0)
#endif
#else
#define HKC_PREFETCH(p) __builtin_prefetch(p)
#endif

/* ---- constants of the error model (u = 2^-53) -------------------------- */
#define HKC_U (DBL_EPSILON / 2.0)
#define HKC_ETA 0x1p-30
#define HKC_P10 0x1p-10
#define HKC_P30 0x1p-30
#define HKC_P1070 0x1p-1070
/* absolute terms of the bounds for underflow (DESIGN.md 3.1): the smallest
 * subnormal (2^-1074) and small multiples; guards trust relative errors only
 * of normal values (>= 2^-1022; squares of values >= 2^-511) and factors
 * >= 2^-1000 */
#define HKC_P1074 0x1p-1074
#define HKC_P1072 0x1p-1072
#define HKC_P1071 0x1p-1071
#define HKC_P1000 0x1p-1000
#define HKC_P1044 0x1p-1044
#define HKC_P511 0x1p-511
#define HKC_P1022 0x1p-1022
#define HKC_P1023 0x1p1023
#define HKC_DIST_CHUNK 128

/* ---- squared distances ---------------------------------------------------- */
/* x: a data row; float64 rows are used as stored, float32 rows are read as
 * (double)x[j] - mu[j] (the centring offset applied in float64). */
#define HKC_SQDIST_BODY(LDX)                                                    \
  double total = 0.0;                                                          \
  int64_t j = 0;                                                               \
  while (j < d) {                                                              \
    const int64_t end = (d < j + HKC_DIST_CHUNK) ? d : j + HKC_DIST_CHUNK;     \
    double acc[16] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,                  \
                      0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};                 \
    double tail = 0.0;                                                         \
    int l;                                                                     \
    for (; j + 16 <= end; j += 16) {                                           \
      for (l = 0; l < 16; ++l) {                                               \
        const double t = LDX(j + l) - c[j + l];                                \
        acc[l] += t * t;                                                       \
      }                                                                        \
    }                                                                          \
    for (; j < end; ++j) {                                                     \
      const double t = LDX(j) - c[j];                                          \
      tail += t * t;                                                           \
    }                                                                          \
    for (l = 0; l < 8; ++l) acc[l] += acc[l + 8];                              \
    total += (((acc[0] + acc[4]) + (acc[2] + acc[6])) +                        \
              ((acc[1] + acc[5]) + (acc[3] + acc[7]))) +                       \
             tail;                                                             \
    if (total >= bound) break;                                                 \
  }                                                                            \
  return total;

#define HKC_LD64(q) x[q]
#define HKC_LD32(q) ((double)x[q] - mu[q])

HKC_INLINE double hkc_sqdist_f64(const double* HKC_RESTRICT x, const double* HKC_RESTRICT c,
                                 int64_t d, double bound) {
  HKC_SQDIST_BODY(HKC_LD64)
}

HKC_INLINE double hkc_sqdist_f32(const float* HKC_RESTRICT x, const double* HKC_RESTRICT mu,
                                 const double* HKC_RESTRICT c, int64_t d, double bound) {
  HKC_SQDIST_BODY(HKC_LD32)
}

/* ---- error-free transformation ---------------------------------------------- */
HKC_INLINE double hkc_two_sum(double a, double b, double* err) {
  const double s = a + b;
  const double bb = s - a;
  *err = (a - (s - bb)) + (b - bb);
  return s;
}

/* Return the free memory of the C heap to the system where the allocator
   keeps it (glibc: blocks freed below its dynamic mmap threshold stay
   resident).  Called between two engines of one fit (the Hartigan-Wong
   engine's per-point state, then the exact polish's), so that the second
   does not add to the first's freed pages.  No-op elsewhere. */
#if defined(__GLIBC__)
#include <malloc.h>
#endif
HKC_INLINE void hkc_trim_heap(void) {
#if defined(__GLIBC__)
  (void)malloc_trim(0);
#endif
}

/* max(0, |c[0]|, ..., |c[n-1]|) ignoring NaNs: the value of the scalar loop
   m = 0; for q: m = (m < fabs(c[q])) ? fabs(c[q]) : m.  For non-negative
   doubles (sign bit cleared, +inf included) the bit pattern orders like the
   value, so the reduction runs on int64 and vectorises; NaN patterns (above
   +inf) are mapped to +0, the identity, exactly as the scalar loop skips them. */
HKC_INLINE double hkc_absmax(const double* c, int64_t n) {
  int64_t m = 0;
  for (int64_t q = 0; q < n; ++q) {
    int64_t b;
    memcpy(&b, c + q, sizeof b);
    b &= INT64_C(0x7fffffffffffffff);
    b = (b > INT64_C(0x7ff0000000000000)) ? 0 : b;
    m = (b > m) ? b : m;
  }
  double r;
  memcpy(&r, &m, sizeof r);
  return r;
}

/* ---- GEMM screen of hogwild (_core_gemm.pxi) ----------------------------- */
/* One screened row: for the clusters j in [lo, hi) the screen value
   v_j = (q + t[j]) - 2 g[j] and the candidate flag f[j]: j is removed only
   if v_j is finite and v_j >= c1 + (kSH beta[j] + kap gam[j]) (an overflowed
   v_j = inf, a NaN or an infinite threshold keeps it).  Returns
   the bit pattern of min_j max(v_j, 0) (non-negative doubles order like
   their patterns, so the reduction runs on int64 and vectorises; a NaN v_j
   counts as 0; +inf for an empty range). */
#define HKC_SCREEN_RANGE(GT)                                                    \
  HKC_INLINE int64_t hkc_screen_##GT(                                          \
      const GT* HKC_RESTRICT g, const double* HKC_RESTRICT t,                  \
      const double* HKC_RESTRICT beta, const double* HKC_RESTRICT gam,         \
      int64_t lo, int64_t hi, double q, double c1, double kSH, double kap,     \
      uint8_t* HKC_RESTRICT f) {                                               \
    int64_t m = INT64_C(0x7ff0000000000000);                                   \
    for (int64_t j = lo; j < hi; ++j) {                                        \
      double v = (q + t[j]) - 2.0 * (double)g[j];                              \
      int64_t b;                                                               \
      f[j] = !(v >= c1 + (kSH * beta[j] + kap * gam[j]) && v <= DBL_MAX);      \
      v = (v > 0.0) ? v : 0.0;                                                 \
      memcpy(&b, &v, sizeof b);                                                \
      m = (b < m) ? b : m;                                                     \
    }                                                                          \
    return m;                                                                  \
  }
HKC_SCREEN_RANGE(float)
HKC_SCREEN_RANGE(double)

/* ---- certified enclosures of the Hartigan-Wong engine (_hwext.pyx) -------- */
/* 16-lane sum v of the same squares, in the order of the distance kernel
 * above (complete, or a prefix sum when *ab = 1): the enclosure of the
 * robust Hartigan-Wong engine.  *ab = 1 iff a prefix sum S (after every
 * chunk of 128 terms) has fl(S * cf_lo) >= stop, i.e. D-hat >= stop
 * certainly.  For a complete sum v, [fl(v * cf_lo), fl(v * cf_hi)] encloses
 * D-hat (DESIGN.md 3.1). */
#define HKC_WIDE_BODY(LDX)                                                        \
  double total = 0.0;                                                             \
  int64_t j = 0;                                                                  \
  *ab = 0;                                                                        \
  while (j < d) {                                                                 \
    const int64_t end = (d < j + HKC_DIST_CHUNK) ? d : j + HKC_DIST_CHUNK;        \
    double acc[16] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,                     \
                      0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};                    \
    double tail = 0.0;                                                            \
    int l;                                                                        \
    for (; j + 16 <= end; j += 16) {                                              \
      for (l = 0; l < 16; ++l) {                                                  \
        const double t = LDX(j + l) - c[j + l];                                   \
        acc[l] += t * t;                                                          \
      }                                                                           \
    }                                                                             \
    for (; j < end; ++j) {                                                        \
      const double t = LDX(j) - c[j];                                             \
      tail += t * t;                                                              \
    }                                                                             \
    for (l = 0; l < 8; ++l) acc[l] += acc[l + 8];                                 \
    total += (((acc[0] + acc[4]) + (acc[2] + acc[6])) +                           \
              ((acc[1] + acc[5]) + (acc[3] + acc[7]))) +                          \
             tail;                                                                \
    if (total * cf_lo >= stop && total <= DBL_MAX) {                              \
      *ab = 1;                                                                    \
      break;                                                                      \
    }                                                                             \
  }                                                                               \
  return total;

HKC_INLINE double hkc_wide_f64(const double* HKC_RESTRICT x, const double* HKC_RESTRICT c,
                               int64_t d, double stop, double cf_lo, int* ab) {
  HKC_WIDE_BODY(HKC_LD64)
}
HKC_INLINE double hkc_wide_f32(const float* HKC_RESTRICT x, const double* HKC_RESTRICT mu,
                               const double* HKC_RESTRICT c, int64_t d, double stop,
                               double cf_lo, int* ab) {
  HKC_WIDE_BODY(HKC_LD32)
}

/* ---- compensated cluster sums (st_recompute) ------------------------------- */
/* hi[q], lo[q] += TwoSum over the members m[0..nm) in order of w_i * x_iq
 * (x_iq = fl64(x) - mu for float32 data), for q in [d0, d1).  Every
 * coordinate is an independent chain of IEEE operations in member order, so
 * the restrict-qualified loop may be vectorised across q without changing a
 * bit. */
#define HKC_CSUM_BODY(LD)                                                         \
  int64_t mm, q;                                                                  \
  for (mm = 0; mm < nm; ++mm) {                                                   \
    const int64_t i = m[mm];                                                      \
    const double wi = w != NULL ? w[i] : 1.0;                                     \
    for (q = d0; q < d1; ++q) {                                                   \
      const double b = wi * (LD);                                                 \
      const double s = hi[q] + b;                                                 \
      const double bb = s - hi[q];                                                \
      lo[q] = lo[q] + ((hi[q] - (s - bb)) + (b - bb));                            \
      hi[q] = s;                                                                  \
    }                                                                             \
  }
HKC_INLINE void hkc_csum_f64(double* HKC_RESTRICT hi, double* HKC_RESTRICT lo,
                             const double* HKC_RESTRICT X, int64_t d, int64_t d0, int64_t d1,
                             const int64_t* HKC_RESTRICT m, int64_t nm,
                             const double* HKC_RESTRICT w) {
  HKC_CSUM_BODY(X[i * d + q])
}
HKC_INLINE void hkc_csum_f32(double* HKC_RESTRICT hi, double* HKC_RESTRICT lo,
                             const float* HKC_RESTRICT X, const double* HKC_RESTRICT mu,
                             int64_t d, int64_t d0, int64_t d1,
                             const int64_t* HKC_RESTRICT m, int64_t nm,
                             const double* HKC_RESTRICT w) {
  HKC_CSUM_BODY((double)X[i * d + q] - mu[q])
}

/* ---- RNG ------------------------------------------------------------------- */
typedef struct {
  uint64_t s[4];
} hkc_rng;

HKC_INLINE uint64_t hkc_splitmix64(uint64_t* x) {
  uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

HKC_INLINE void hkc_rng_seed(hkc_rng* r, uint64_t seed) {
  uint64_t x = seed;
  int i;
  for (i = 0; i < 4; ++i) r->s[i] = hkc_splitmix64(&x);
}

HKC_INLINE uint64_t hkc_rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

HKC_INLINE uint64_t hkc_rng_next(hkc_rng* r) {
  uint64_t* s = r->s;
  const uint64_t result = hkc_rotl(s[1] * 5, 7) * 9;
  const uint64_t t = s[1] << 17;
  s[2] ^= s[0];
  s[3] ^= s[1];
  s[1] ^= s[2];
  s[0] ^= s[3];
  s[2] ^= t;
  s[3] = hkc_rotl(s[3], 45);
  return result;
}

/* uniform double in [0, 1) with 53 random bits */
HKC_INLINE double hkc_rng_uniform(hkc_rng* r) {
  return (double)(hkc_rng_next(r) >> 11) * (1.0 / 9007199254740992.0);
}

HKC_INLINE void hkc_mul128(uint64_t a, uint64_t b, uint64_t* hi, uint64_t* lo) {
#if defined(__SIZEOF_INT128__)
  const unsigned __int128 m = (unsigned __int128)a * b;
  *hi = (uint64_t)(m >> 64);
  *lo = (uint64_t)m;
#else /* portable 32-bit limbs */
  const uint64_t a0 = a & 0xFFFFFFFFULL, a1 = a >> 32, b0 = b & 0xFFFFFFFFULL, b1 = b >> 32;
  const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
  const uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
  *lo = (mid << 32) | (p00 & 0xFFFFFFFFULL);
  *hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
#endif
}

/* unbiased integer in [0, n), n >= 1 (Lemire's multiply-shift method) */
HKC_INLINE uint64_t hkc_rng_bounded(hkc_rng* r, uint64_t n) {
  uint64_t hi, lo;
  hkc_mul128(hkc_rng_next(r), n, &hi, &lo);
  if (lo < n) {
    const uint64_t threshold = (0 - n) % n;
    while (lo < threshold) hkc_mul128(hkc_rng_next(r), n, &hi, &lo);
  }
  return hi;
}

/* Fisher-Yates (descending i, j uniform in [0, i]) */
HKC_INLINE void hkc_rng_shuffle(hkc_rng* r, int64_t* a, int64_t n) {
  int64_t i;
  for (i = n - 1; i > 0; --i) {
    const int64_t j = (int64_t)hkc_rng_bounded(r, (uint64_t)i + 1);
    const int64_t t = a[i];
    a[i] = a[j];
    a[j] = t;
  }
}

/* seed of stream `counter` of the 64-bit stream key `key` */
HKC_INLINE uint64_t hkc_derive_seed(uint64_t key, uint64_t counter) {
  uint64_t x = key;
  const uint64_t a = hkc_splitmix64(&x);
  uint64_t y = a ^ (counter * 0xD1B54A32D192ED03ULL + 0x632BE59BD9B4E019ULL);
  return hkc_splitmix64(&y);
}

/* ---- CPU features (x86 only; used for the ISA dispatch) -------------------- */
HKC_INLINE void hkc_cpu_features(int* avx2, int* fma, int* bmi2, int* f16c, int* avx512) {
  *avx2 = *fma = *bmi2 = *f16c = *avx512 = 0;
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
  __builtin_cpu_init();
  *avx2 = __builtin_cpu_supports("avx2");
  *fma = __builtin_cpu_supports("fma");
  *bmi2 = __builtin_cpu_supports("bmi2");
  *f16c = __builtin_cpu_supports("f16c");
  *avx512 = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
            __builtin_cpu_supports("avx512cd") && __builtin_cpu_supports("avx512dq") &&
            __builtin_cpu_supports("avx512vl");
#endif
}

#endif /* HK_CY_KERNELS_H */
