/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026, Roy R. Lederman
 * GenMC harness for the region start/join protocol of the native thread
 * pool (_hk_pool.h, HKC_POOL_IMPLEMENTATION) with the event-count waits of
 * _hk_sync.h; build flags as team_genmc.c (-DHKC_GENMC -DHKC_SPIN_ROUNDS=0
 * -DHKC_YIELD_ROUNDS=0; run with --check-liveness).  The master opens
 * NREG regions of NT threads (the first creates the workers, later ones
 * reuse them from the free list), each region function writes a plain
 * per-thread output slot that the master checks after the region; the
 * region argument lives on the master's stack and changes between regions.
 * GenMC reports any race on the plain variables, a failed assert, and a
 * waiter that can block forever (lost wake-up).  At the end the idle workers
 * are stopped and joined (hkc_pool_trim).  With -DHKC_POOL_KEEP_IDLE=0 every
 * region's end retires its workers instead (the shrink policy) and the next
 * region creates new ones. */
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#define HKC_POOL_IMPLEMENTATION 1
#include "_hk_pool.h"

#ifndef NT
#define NT 2
#endif
#ifndef NREG
#define NREG 2
#endif

typedef struct {
  int region;     /* plain: written by the master before the region */
  int out[NT];    /* plain: one slot per thread */
} Arg;

static void fn(void* a, int tid, int nt) {
  Arg* p = (Arg*)a;
  assert(nt == NT);
  assert(tid >= 0 && tid < NT);
  p->out[tid] = p->region * 10 + tid;
}

int main(void) {
  int r, t, k;
  hkc_pool_setup();
  for (r = 0; r < NREG; ++r) {
    Arg a;
    a.region = r + 1;
    for (t = 0; t < NT; ++t) a.out[t] = -1;
    k = hkc_pool_parallel(NT, fn, &a);
    assert(k == NT);
    for (t = 0; t < NT; ++t) assert(a.out[t] == (r + 1) * 10 + t);
  }
  k = hkc_pool_trim();
#if defined(HKC_POOL_KEEP_IDLE) && HKC_POOL_KEEP_IDLE == 0
  assert(k == 0 && hkc_pool.retired == (uint64_t)(NT - 1) * NREG && hkc_pool.size == 0);
#else
  assert(k == NT - 1);
#endif
  return 0;
}
