/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026, Roy R. Lederman
 * Compile-only check of the platform branches of _hk_sync.h, _hk_team.h and
 * _hk_pool.h (check_cross.sh): the pool implementation (threads, waits,
 * fork handlers) and every team API function, single-threaded; plus the
 * portable kernels of _hk_kernels.h used by the core. */
#ifdef HKC_CHECK_ACQREL_SHIM
/* MinGW's headers lack the Windows SDK's ReadAcquire64 / WriteRelease64 /
 * ReadAcquire / WriteRelease / ReadNoFence (winnt.h, Windows 8 SDK and
 * later); declared here with the SDK's signatures so that the MSVC branch
 * (HKC_TEAM_FORCE_INTERLOCKED) can be type-checked with a MinGW toolchain. */
#include <windows.h>
LONG64 ReadAcquire64(LONG64 const volatile* Source);
VOID WriteRelease64(LONG64 volatile* Destination, LONG64 Value);
LONG ReadAcquire(LONG const volatile* Source);
LONG ReadNoFence(LONG const volatile* Source);
VOID WriteRelease(LONG volatile* Destination, LONG Value);
#endif
#define HKC_POOL_IMPLEMENTATION 1
#include "_hk_pool.h"
#include "_hk_team.h"
#include "_hk_kernels.h"

double hkc_smoke_kernels(const double* c, int64_t n) {
  double e;
  return hkc_absmax(c, n) + hkc_two_sum(c[0], c[1], &e) + e;
}

static void region(void* a, int tid, int nt) { ((int*)a)[tid] = nt; }
static void range(void* a, int64_t lo, int64_t hi, int tid) {
  (void)tid;
  for (; lo < hi; ++lo) ((int*)a)[lo] = 1;
}

int hkc_smoke(void) {
  hkc_team t;
  int64_t ch;
  unsigned n = 0;
  int got = 0;
  int out[64] = {0};
  hkc_pool_setup();
  got += hkc_pool_api_table.parallel(4, region, out);
  got += hkc_pool_api_table.parallel_for(4, 64, 8, range, out);
  got += hkc_pool_trim();
  hkc_team_init(&t);
  hkc_team_publish(&t, 3);
  while (hkc_team_claim(&t, &ch) == 1) {
    ++got;
    hkc_team_done(&t);
  }
  hkc_team_wait(&t);
  hkc_team_idle(&t, &n);
  hkc_team_backoff(&n);
  hkc_team_stop(&t);
  return got + out[0] + (int)hkc_aadd_fetch(&t.done, 0);
}
