/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026, Roy R. Lederman
 *
 * The native thread pool of hartigan (instead of OpenMP; no OpenMP runtime in
 * any wheel).
 *
 *   hkc_parallel(n, fn, arg)   run fn(arg, tid, nt) on nt <= n threads, the
 *                              calling thread being tid 0; returns nt when
 *                              every call returned (a "parallel region")
 *   hkc_parallel_for(n, m, chunk, fn, arg)
 *                              fn(arg, lo, hi, tid) over [0, m) in chunks
 *                              of `chunk`, dynamically scheduled
 *
 * Workers are persistent per process: created lazily when a region needs
 * them, kept (blocked in the operating system, no CPU) between regions, and
 * shared by every calling thread: a region takes idle workers from a free
 * list (creating threads if there are too few) and gives them back at its
 * end, so concurrent regions from several Python threads each get their own
 * workers (the pool grows to the largest concurrent demand; trim() releases
 * the idle ones).  If a thread cannot be created the region runs with the
 * threads it got (results never depend on the thread count).  A region
 * opened inside a region runs on the calling thread alone (no nesting).
 *
 * Start and join of a region: the master writes the work description into
 * the worker's record and bumps the record's `go` word (release), then
 * notifies the record's event count; the worker waits (spin, yield, block)
 * until `go` changes, runs fn, stores `fin` = go (release) and notifies the
 * record's second event count, on which the master waits.  Records are
 * never freed while a thread may touch them (a late notify only causes a
 * spurious wake-up of the record's next master), so no region-local memory
 * is touched after the master has seen `fin`.
 *
 * Fork (POSIX): pthread_atfork handlers keep the pool lock consistent; in
 * the child the pool is empty (the workers do not exist there) and is
 * re-created lazily by the next region.  A region of the forking thread that
 * is open at fork time (a fork from a Python callback the master runs between
 * jobs) completes in the child on the master alone.
 *
 * The pool lives in one extension module (hartigan._hk_threads, built with
 * HKC_POOL_IMPLEMENTATION) and is handed to the core variants as a table of
 * function pointers (a capsule): one pool per process for every ISA variant.
 */
#ifndef HK_POOL_H
#define HK_POOL_H

#include <stdint.h>
#include <stdlib.h>

#include "_hk_sync.h"

typedef void (*hkc_region_fn)(void* arg, int tid, int nthreads);
typedef void (*hkc_range_fn)(void* arg, int64_t lo, int64_t hi, int tid);

#define HKC_POOL_ABI 1
#define HKC_POOL_CAPSULE "hartigan._hk_threads._C_API"
#ifndef HKC_MAX_THREADS
#define HKC_MAX_THREADS 1024
#endif

typedef struct {
  int abi;
  int (*parallel)(int nthreads, hkc_region_fn fn, void* arg);
  int (*parallel_for)(int nthreads, int64_t n, int64_t chunk, hkc_range_fn fn, void* arg);
} hkc_pool_api;

/* ----------------------------------------------- dynamic loop on a region */
typedef struct {
  hkc_range_fn fn;
  void* arg;
  int64_t n, chunk;
  char pad0[HKC_LINE];
  volatile uint64_t next;
  char pad1[HKC_LINE - sizeof(uint64_t)];
} hkc_pfor;

HKC_INLINE void hkc_pfor_region(void* a, int tid, int nt) {
  hkc_pfor* p = (hkc_pfor*)a;
  (void)nt;
  for (;;) {
    const uint64_t lo = hkc_aadd_fetch(&p->next, (uint64_t)p->chunk) - (uint64_t)p->chunk;
    uint64_t hi;
    if (lo >= (uint64_t)p->n) return;
    hi = lo + (uint64_t)p->chunk;
    if (hi > (uint64_t)p->n) hi = (uint64_t)p->n;
    p->fn(p->arg, (int64_t)lo, (int64_t)hi, tid);
  }
}

/* threads worth using for m items in chunks of `chunk` */
HKC_INLINE int hkc_pfor_threads(int nthreads, int64_t n, int64_t chunk) {
  int64_t nch;
  if (chunk < 1) chunk = 1;
  nch = (n + chunk - 1) / chunk;
  if (nthreads > HKC_MAX_THREADS) nthreads = HKC_MAX_THREADS;
  return nch < (int64_t)nthreads ? (int)(nch > 1 ? nch : 1) : (nthreads > 1 ? nthreads : 1);
}

#ifdef HKC_POOL_IMPLEMENTATION
/* ====================================================== implementation */
#if defined(_WIN32)
#include <process.h>
typedef HANDLE hkc_thread_t;
typedef SRWLOCK hkc_mutex_t;
#define HKC_MUTEX_INIT SRWLOCK_INIT
#define hkc_mutex_lock(m) AcquireSRWLockExclusive(m)
#define hkc_mutex_unlock(m) ReleaseSRWLockExclusive(m)
#define hkc_mutex_reinit(m) InitializeSRWLock(m)
#else
#include <pthread.h>
#if !defined(HKC_GENMC)
#include <signal.h>
#endif
typedef pthread_t hkc_thread_t;
typedef pthread_mutex_t hkc_mutex_t;
#define HKC_MUTEX_INIT PTHREAD_MUTEX_INITIALIZER
#define hkc_mutex_lock(m) pthread_mutex_lock(m)
#define hkc_mutex_unlock(m) pthread_mutex_unlock(m)
#define hkc_mutex_reinit(m) pthread_mutex_init((m), NULL)
#endif

#ifndef HKC_STACK_SIZE
#define HKC_STACK_SIZE (4u << 20) /* at least 4 MiB (macOS default: 512 KiB) */
#endif

typedef struct hkc_worker {
  volatile uint32_t go; /* bumped by the master: start a region (or quit) */
  hkc_evc ev_go;
  char pad0[HKC_LINE - sizeof(uint32_t) - sizeof(hkc_evc)];
  volatile uint32_t fin; /* = go once the region's function returned */
  hkc_evc ev_fin;
  char pad1[HKC_LINE - sizeof(uint32_t) - sizeof(hkc_evc)];
  /* written by the master before it bumps go; read by the worker after */
  hkc_region_fn fn;
  void* arg;
  int tid;
  int nthreads;
  int quit;
  uint32_t expect;           /* master only: the go value of its region */
  struct hkc_worker* next;   /* free list / a region's team (pool lock / master) */
  struct hkc_worker* all;    /* every live record (pool lock) */
  hkc_thread_t th;
  char pad2[HKC_LINE];
} hkc_worker;

#ifndef HKC_POOL_KEEP_IDLE
#define HKC_POOL_KEEP_IDLE 0x40000000 /* the module sets the usable CPUs */
#endif

static struct {
  hkc_mutex_t lock;
  hkc_worker* free; /* idle workers */
  hkc_worker* all;  /* every worker of this process */
  int size;         /* live worker threads */
  int idle;
  uint32_t forkgen; /* bumped in a fork child */
  uint64_t regions; /* multi-threaded regions entered (diagnostics) */
  int keep;         /* idle workers kept at a region's end (more are retired) */
  uint64_t retired; /* workers retired by that rule (diagnostics) */
} hkc_pool = {HKC_MUTEX_INIT, NULL, NULL, 0, 0, 0, 0, HKC_POOL_KEEP_IDLE, 0};

#if defined(HKC_GENMC)
/* (the model-checking harness has one master and no nesting) */
#define HKC_DEPTH() 0
#define HKC_DEPTH_SET(v) ((void)0)
#else
static HKC_TLS int hkc_pool_depth; /* > 0 inside a region */
#define HKC_DEPTH() hkc_pool_depth
#define HKC_DEPTH_SET(v) (hkc_pool_depth = (v))
#endif

/* staged wait until *p != v */
HKC_INLINE uint32_t hkc_wait_change(volatile uint32_t* p, uint32_t v, hkc_evc* e) {
  unsigned n = 0;
  uint32_t g, key;
  while ((g = hkc_ald32(p)) == v) {
    if (!hkc_backoff(&n)) continue;
    key = hkc_evc_prepare(e);
    if ((g = hkc_ald32(p)) != v) {
      hkc_evc_cancel(e);
      break;
    }
    hkc_evc_wait(e, key);
  }
  return g;
}

static void hkc_worker_main(hkc_worker* w) {
  uint32_t seen = 0;
  for (;;) {
    hkc_region_fn fn;
    void* arg;
    int tid, nt, quit;
    seen = hkc_wait_change(&w->go, seen, &w->ev_go);
    fn = w->fn;
    arg = w->arg;
    tid = w->tid;
    nt = w->nthreads;
    quit = w->quit;
    if (!quit) {
      HKC_DEPTH_SET(1);
      fn(arg, tid, nt);
      HKC_DEPTH_SET(0);
    }
    hkc_ast32(&w->fin, seen);
    hkc_evc_notify(&w->ev_fin, 0);
    if (quit) return;
  }
}

#if defined(_WIN32)
static unsigned __stdcall hkc_worker_entry(void* p) {
  hkc_worker_main((hkc_worker*)p);
  return 0;
}
static int hkc_thread_start(hkc_worker* w) {
  uintptr_t h = _beginthreadex(NULL, HKC_STACK_SIZE, hkc_worker_entry, w,
                               STACK_SIZE_PARAM_IS_A_RESERVATION, NULL);
  if (h == 0) return -1;
  w->th = (HANDLE)h;
  return 0;
}
static void hkc_thread_join(hkc_worker* w) {
  WaitForSingleObject(w->th, INFINITE);
  CloseHandle(w->th);
}
#else
static void* hkc_worker_entry(void* p) {
  hkc_worker_main((hkc_worker*)p);
  return NULL;
}
#if defined(HKC_GENMC)
static int hkc_thread_start(hkc_worker* w) {
  return pthread_create(&w->th, NULL, hkc_worker_entry, w) == 0 ? 0 : -1;
}
#else
static int hkc_thread_start(hkc_worker* w) {
  pthread_attr_t at;
  size_t ss = 0;
  int r;
#ifdef SIG_SETMASK /* POSIX signals declared (always with Python.h first) */
  sigset_t all, old;
#endif
  if (pthread_attr_init(&at) != 0) return -1;
  if (pthread_attr_getstacksize(&at, &ss) == 0 && ss < HKC_STACK_SIZE)
    pthread_attr_setstacksize(&at, HKC_STACK_SIZE);
#ifdef SIG_SETMASK
  /* signals go to the application's threads, never to a worker */
  sigfillset(&all);
  pthread_sigmask(SIG_SETMASK, &all, &old);
#endif
  r = pthread_create(&w->th, &at, hkc_worker_entry, w);
#ifdef SIG_SETMASK
  pthread_sigmask(SIG_SETMASK, &old, NULL);
#endif
  pthread_attr_destroy(&at);
  return r == 0 ? 0 : -1;
}
#endif
static void hkc_thread_join(hkc_worker* w) { pthread_join(w->th, NULL); }
#endif

/* a new worker (pool lock held); NULL if no thread could be created */
static hkc_worker* hkc_worker_new(void) {
  hkc_worker* w = (hkc_worker*)malloc(sizeof(hkc_worker));
  if (w == NULL) return NULL;
  w->go = 0;
  w->fin = 0;
  w->fn = NULL;
  w->arg = NULL;
  w->tid = 0;
  w->nthreads = 0;
  w->quit = 0;
  w->expect = 0;
  w->next = NULL;
  hkc_evc_init(&w->ev_go);
  hkc_evc_init(&w->ev_fin);
  if (hkc_thread_start(w) != 0) {
    free(w);
    return NULL;
  }
  w->all = hkc_pool.all;
  hkc_pool.all = w;
  ++hkc_pool.size;
  return w;
}

#if !defined(_WIN32)
static void hkc_atfork_prepare(void) { hkc_mutex_lock(&hkc_pool.lock); }
static void hkc_atfork_parent(void) { hkc_mutex_unlock(&hkc_pool.lock); }
static void hkc_atfork_child(void) {
  /* only the forking thread exists: the workers (and their records, which a
   * region of another parent thread may still list) are abandoned */
  hkc_mutex_reinit(&hkc_pool.lock);
  hkc_pool.free = NULL;
  hkc_pool.all = NULL;
  hkc_pool.size = 0;
  hkc_pool.idle = 0;
  ++hkc_pool.forkgen;
  hkc_os_after_fork();
}
#endif

/* once per process (called at module import, with the GIL) */
static void hkc_pool_setup(void) {
  static int done = 0;
  if (done) return;
  done = 1;
  hkc_os_init();
  hkc_wait_policy_init();
#if !defined(_WIN32) && !defined(HKC_GENMC)
  pthread_atfork(hkc_atfork_prepare, hkc_atfork_parent, hkc_atfork_child);
#endif
}

/* unlink the first `count` records of the free list (pool lock held);
 * returns them as a list (through `next`) */
static hkc_worker* hkc_pool_take_idle(int count) {
  hkc_worker *list = NULL, *w, **pp;
  while (count-- > 0 && (w = hkc_pool.free) != NULL) {
    hkc_pool.free = w->next;
    --hkc_pool.idle;
    for (pp = &hkc_pool.all; *pp != NULL; pp = &(*pp)->all) { /* unlink from `all` */
      if (*pp == w) {
        *pp = w->all;
        break;
      }
    }
    --hkc_pool.size;
    w->next = list;
    list = w;
  }
  return list;
}

/* stop, join and free the workers of a list taken by hkc_pool_take_idle
 * (pool lock not held); returns their number */
static int hkc_pool_retire(hkc_worker* list) {
  hkc_worker* w;
  int k = 0;
  for (w = list; w != NULL; w = w->next) {
    w->quit = 1;
    w->expect = w->go + 1u;
    hkc_ast32(&w->go, w->expect);
    hkc_evc_notify(&w->ev_go, 0);
  }
  while (list != NULL) {
    w = list;
    list = w->next;
    hkc_wait_change(&w->fin, w->expect - 1u, &w->ev_fin);
    hkc_thread_join(w);
    free(w);
    ++k;
  }
  return k;
}

static int hkc_pool_parallel(int nthreads, hkc_region_fn fn, void* arg) {
  hkc_worker* team = NULL;
  hkc_worker* w;
  int m = 0, nt, tid;
  uint32_t fg;
  if (nthreads > HKC_MAX_THREADS) nthreads = HKC_MAX_THREADS;
  if (nthreads <= 1 || HKC_DEPTH() > 0) {
    fn(arg, 0, 1);
    return 1;
  }
  hkc_mutex_lock(&hkc_pool.lock);
  fg = hkc_pool.forkgen;
  while (m < nthreads - 1) {
    w = hkc_pool.free;
    if (w != NULL) {
      hkc_pool.free = w->next;
      --hkc_pool.idle;
    } else if ((w = hkc_worker_new()) == NULL) {
      break; /* run with the threads we have */
    }
    w->next = team;
    team = w;
    ++m;
  }
  if (m > 0) ++hkc_pool.regions;
  hkc_mutex_unlock(&hkc_pool.lock);
  nt = m + 1;
  tid = 0;
  for (w = team; w != NULL; w = w->next) {
    w->fn = fn;
    w->arg = arg;
    w->tid = ++tid;
    w->nthreads = nt;
    w->quit = 0;
    w->expect = w->go + 1u;
    hkc_ast32(&w->go, w->expect);
    hkc_evc_notify(&w->ev_go, 0);
  }
  HKC_DEPTH_SET(1);
  fn(arg, 0, nt);
  HKC_DEPTH_SET(0);
  for (w = team; w != NULL; w = w->next) {
    if (hkc_pool.forkgen != fg) break; /* forked from fn: no workers here */
    hkc_wait_change(&w->fin, w->expect - 1u, &w->ev_fin);
  }
  if (team != NULL) {
    hkc_worker* excess = NULL;
    hkc_mutex_lock(&hkc_pool.lock);
    if (hkc_pool.forkgen == fg) {
      hkc_worker* last = team;
      while (last->next != NULL) last = last->next;
      last->next = hkc_pool.free;
      hkc_pool.free = team;
      hkc_pool.idle += m;
      /* shrink policy: keep at most `keep` idle workers (the
       * usable CPUs); the excess -- left by an oversized region or by
       * concurrent masters -- is retired now rather than kept for the
       * lifetime of the process */
      if (hkc_pool.idle > hkc_pool.keep) {
        excess = hkc_pool_take_idle(hkc_pool.idle - hkc_pool.keep);
      }
    }
    hkc_mutex_unlock(&hkc_pool.lock);
    if (excess != NULL) {
      int k = hkc_pool_retire(excess);
      hkc_mutex_lock(&hkc_pool.lock);
      hkc_pool.retired += (uint64_t)k;
      hkc_mutex_unlock(&hkc_pool.lock);
    }
  }
  return nt;
}

static int hkc_pool_parallel_for(int nthreads, int64_t n, int64_t chunk, hkc_range_fn fn,
                                 void* arg) {
  hkc_pfor p;
  int nt;
  if (n <= 0) return 1;
  if (chunk < 1) chunk = 1;
  nt = hkc_pfor_threads(nthreads, n, chunk);
  if (nt <= 1 || HKC_DEPTH() > 0) {
    fn(arg, 0, n, 0);
    return 1;
  }
  p.fn = fn;
  p.arg = arg;
  p.n = n;
  p.chunk = chunk;
  hkc_ast(&p.next, 0);
  return hkc_pool_parallel(nt, hkc_pfor_region, &p);
}

/* stop and join the idle workers (a later region re-creates them) */
static int hkc_pool_trim(void) {
  hkc_worker* list;
  hkc_mutex_lock(&hkc_pool.lock);
  list = hkc_pool_take_idle(hkc_pool.idle);
  hkc_mutex_unlock(&hkc_pool.lock);
  return hkc_pool_retire(list);
}

/* idle workers kept at a region's end (n >= 0) */
static void hkc_pool_set_keep(int n) {
  hkc_mutex_lock(&hkc_pool.lock);
  hkc_pool.keep = n < 0 ? 0 : n;
  hkc_mutex_unlock(&hkc_pool.lock);
}

static const hkc_pool_api hkc_pool_api_table = {HKC_POOL_ABI, hkc_pool_parallel,
                                                hkc_pool_parallel_for};

#else
/* ============================================================ client side */
static const hkc_pool_api* hkc_pool_ptr = NULL;

HKC_INLINE int hkc_pool_bind(const void* api) {
  const hkc_pool_api* a = (const hkc_pool_api*)api;
  if (a == NULL || a->abi != HKC_POOL_ABI) return -1;
  hkc_pool_ptr = a;
  return 0;
}
HKC_INLINE int hkc_parallel(int nthreads, hkc_region_fn fn, void* arg) {
  if (nthreads <= 1 || hkc_pool_ptr == NULL) {
    fn(arg, 0, 1);
    return 1;
  }
  return hkc_pool_ptr->parallel(nthreads, fn, arg);
}
HKC_INLINE int hkc_parallel_for(int nthreads, int64_t n, int64_t chunk, hkc_range_fn fn,
                                void* arg) {
  if (n <= 0) return 1;
  if (hkc_pfor_threads(nthreads, n, chunk) <= 1 || hkc_pool_ptr == NULL) {
    fn(arg, 0, n, 0);
    return 1;
  }
  return hkc_pool_ptr->parallel_for(nthreads, n, chunk, fn, arg);
}
#endif /* HKC_POOL_IMPLEMENTATION */

#endif /* HK_POOL_H */
