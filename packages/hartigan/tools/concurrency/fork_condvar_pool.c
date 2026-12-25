/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026, Roy R. Lederman
 * The "pool module" of fork_condvar.c: the pool implementation and its
 * pthread_atfork handlers live in this translation unit, with their own
 * condition-variable buckets. */
#define HKC_POOL_IMPLEMENTATION 1
#include "_hk_pool.h"
const void* fork_condvar_pool_api(void) {
  hkc_pool_setup();
  return (const void*)&hkc_pool_api_table;
}
