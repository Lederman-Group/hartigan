/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026, Roy R. Lederman
 *
 * Synchronisation building blocks of the native thread team (_hk_team.h,
 * _hk_pool.h): atomics, a blocking wait on a 32-bit word, and an event count
 * built on it.  No OpenMP.
 *
 * Blocking wait (`hkc_os_wait(p, v)`: block while *p == v; spurious returns
 * allowed; `hkc_os_wake(p, all)`):
 *   Linux    futex (FUTEX_WAIT_PRIVATE / FUTEX_WAKE_PRIVATE)
 *   macOS    os_sync_wait_on_address / os_sync_wake_by_address_* (macOS
 *            14.4+, checked at run time), else __ulock_wait / __ulock_wake
 *            (the private call behind them, used by libc++ and Rust's std)
 *   Windows  WaitOnAddress / WakeByAddress* (resolved at run time from
 *            KernelBase.dll; Windows 8+, as Python itself)
 *   fallback a condition variable per address bucket (pthread or Win32
 *            SRWLOCK/CONDITION_VARIABLE): other POSIX systems, a Windows
 *            without WaitOnAddress, or any build with -DHKC_SYNC_CONDVAR
 *            (the test suite builds that variant on Linux, too).
 * All four compare the word with the expected value atomically with going to
 * sleep, so a wake-up between a waiter's check and its sleep is never lost.
 *
 * Event count (`hkc_evc`): the wait/notify protocol on top of it.  A waiter
 *   key = hkc_evc_prepare(e);          (register: nwait += 1; read seq)
 *   if (condition holds) hkc_evc_cancel(e); else hkc_evc_wait(e, key);
 * (cancel and the end of wait unregister: nwait -= 1); a notifier makes the
 * condition true (release store or RMW), then
 *   hkc_evc_notify(e, all);            (RMW nwait += 0; bumps seq and wakes
 *                                       only if a waiter is registered)
 * Correctness (no lost wake-up): every access to `nwait` is a seq_cst
 * read-modify-write, so they are totally ordered (modification order) and
 * each reads the previous one.  If the notifier's RMW comes before the
 * waiter's registration, the registration reads from it (or a later RMW of
 * the release sequence) and synchronises with it, so the waiter's check
 * (after registering) sees the condition and cancels.  Otherwise the
 * registration is still counted when the notifier reads nwait (a waiter
 * unregisters only itself, after its own check or wait), so the notifier
 * bumps `seq` and wakes; the waiter read its key after registering, so
 * either the key already includes the bump (then the release/acquire on
 * `seq` makes the condition visible to the check) or the OS wait's compare
 * fails / the wake finds the waiter queued.  (A registration flag cleared by
 * the notifier instead of a count is wrong: an earlier notify can consume a
 * registration whose waiter then sleeps with a key that already includes
 * that bump -- GenMC finds it.)  No fence is needed (fences are invisible
 * to ThreadSanitizer); on x86 the RMWs are locked instructions.
 * Checked with GenMC (--check-liveness) in tools/concurrency/.
 */
#ifndef HK_SYNC_H
#define HK_SYNC_H

#include <stdint.h>
#if !defined(HKC_GENMC)
#include <stdlib.h>
#endif

#ifndef HKC_INLINE /* same definition as _hk_kernels.h */
#define HKC_INLINE static __inline
#endif
/* the shared atomics each get their own cache line(s) (128 bytes: also
 * covers adjacent-line prefetch and Apple's 128-byte lines) */
#define HKC_LINE 128
#if defined(_MSC_VER)
#define HKC_TLS __declspec(thread)
#else
#define HKC_TLS __thread
#endif

/* ---------------------------------------------------------------- atomics
 * GCC, Clang (also clang-cl and MinGW): the __atomic builtins with the
 * orderings of the proofs.  MSVC: ReadAcquire64 / WriteRelease64 (ldar/stlr
 * on ARM64, plain moves on x64), ReadAcquire / WriteRelease, and full-barrier
 * Interlocked RMWs (stronger than needed).  HKC_TEAM_FORCE_INTERLOCKED
 * selects the MSVC branch for a syntax check with another compiler
 * (tools/concurrency/check_cross.sh). */
#if (defined(_MSC_VER) && !defined(__clang__)) || defined(HKC_TEAM_FORCE_INTERLOCKED)
#define HKC_TEAM_INTERLOCKED 1
#endif

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#ifdef HKC_TEAM_INTERLOCKED
HKC_INLINE uint64_t hkc_ald(volatile uint64_t* p) {
  return (uint64_t)ReadAcquire64((LONG64 const volatile*)p);
}
HKC_INLINE void hkc_ast(volatile uint64_t* p, uint64_t v) {
  WriteRelease64((LONG64 volatile*)p, (LONG64)v);
}
HKC_INLINE int hkc_acas(volatile uint64_t* p, uint64_t expect, uint64_t desired) {
  return (uint64_t)InterlockedCompareExchange64((LONG64 volatile*)p, (LONG64)desired,
                                                (LONG64)expect) == expect;
}
HKC_INLINE void hkc_aadd(volatile uint64_t* p, uint64_t v) {
  InterlockedExchangeAdd64((LONG64 volatile*)p, (LONG64)v);
}
/* returns the new value */
HKC_INLINE uint64_t hkc_aadd_fetch(volatile uint64_t* p, uint64_t v) {
  return (uint64_t)InterlockedExchangeAdd64((LONG64 volatile*)p, (LONG64)v) + v;
}
HKC_INLINE uint32_t hkc_ald32(volatile uint32_t* p) {
  return (uint32_t)ReadAcquire((LONG const volatile*)p);
}
HKC_INLINE uint32_t hkc_ald32_relaxed(volatile uint32_t* p) {
  return (uint32_t)ReadNoFence((LONG const volatile*)p);
}
HKC_INLINE void hkc_ast32(volatile uint32_t* p, uint32_t v) {
  WriteRelease((LONG volatile*)p, (LONG)v);
}
/* seq_cst read-modify-write; returns the new value */
HKC_INLINE uint32_t hkc_aadd32(volatile uint32_t* p, int32_t v) {
  return (uint32_t)InterlockedExchangeAdd((LONG volatile*)p, (LONG)v) + (uint32_t)v;
}
/* seq_cst exchange; returns the old value */
HKC_INLINE uint32_t hkc_axchg32(volatile uint32_t* p, uint32_t v) {
  return (uint32_t)InterlockedExchange((LONG volatile*)p, (LONG)v);
}
HKC_INLINE void hkc_fence_sc(void) { MemoryBarrier(); }
HKC_INLINE void hkc_cpu_relax(void) { YieldProcessor(); }
#else
HKC_INLINE uint64_t hkc_ald(volatile uint64_t* p) {
  return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}
HKC_INLINE void hkc_ast(volatile uint64_t* p, uint64_t v) {
  __atomic_store_n(p, v, __ATOMIC_RELEASE);
}
HKC_INLINE int hkc_acas(volatile uint64_t* p, uint64_t expect, uint64_t desired) {
  return __atomic_compare_exchange_n(p, &expect, desired, 0, __ATOMIC_ACQ_REL,
                                     __ATOMIC_ACQUIRE);
}
HKC_INLINE void hkc_aadd(volatile uint64_t* p, uint64_t v) {
  __atomic_fetch_add(p, v, __ATOMIC_RELEASE);
}
HKC_INLINE uint64_t hkc_aadd_fetch(volatile uint64_t* p, uint64_t v) {
  return __atomic_add_fetch(p, v, __ATOMIC_RELEASE);
}
HKC_INLINE uint32_t hkc_ald32(volatile uint32_t* p) {
  return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}
HKC_INLINE uint32_t hkc_ald32_relaxed(volatile uint32_t* p) {
  return __atomic_load_n(p, __ATOMIC_RELAXED);
}
HKC_INLINE void hkc_ast32(volatile uint32_t* p, uint32_t v) {
  __atomic_store_n(p, v, __ATOMIC_RELEASE);
}
HKC_INLINE uint32_t hkc_aadd32(volatile uint32_t* p, int32_t v) {
  return __atomic_add_fetch(p, (uint32_t)v, __ATOMIC_SEQ_CST);
}
HKC_INLINE uint32_t hkc_axchg32(volatile uint32_t* p, uint32_t v) {
  return __atomic_exchange_n(p, v, __ATOMIC_SEQ_CST);
}
HKC_INLINE void hkc_fence_sc(void) { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
HKC_INLINE void hkc_cpu_relax(void) {
#if defined(HKC_GENMC)
  /* model checking: a spin iteration must have no side effect */
#elif defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield");
#endif
}
#endif

/* ------------------------------------------------------ OS wait and wake */
#if defined(HKC_GENMC)
/* model checking: a blocked wait is a spin loop on the word (GenMC's
 * --check-liveness reports a waiter that can spin forever = a lost wake-up);
 * a wake is a no-op (the change of the word is the wake-up) */
#define HKC_SYNC_BACKEND "genmc"
HKC_INLINE void hkc_os_init(void) {}
HKC_INLINE void hkc_os_yield(void) {}
HKC_INLINE void hkc_os_wait(volatile uint32_t* p, uint32_t v) {
  while (__atomic_load_n(p, __ATOMIC_ACQUIRE) == v) {
  }
}
HKC_INLINE void hkc_os_wake(volatile uint32_t* p, int all) {
  (void)p;
  (void)all;
}
HKC_INLINE void hkc_os_after_fork(void) {}

#elif !defined(HKC_SYNC_CONDVAR) && defined(__linux__)
#include <limits.h>
#include <linux/futex.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#define HKC_SYNC_BACKEND "futex"
/* (declared by unistd.h only with _DEFAULT_SOURCE / _GNU_SOURCE, which
 * Python.h defines; a compatible redeclaration otherwise) */
extern long syscall(long number, ...);
HKC_INLINE void hkc_os_init(void) {}
HKC_INLINE void hkc_os_yield(void) { sched_yield(); }
HKC_INLINE void hkc_os_wait(volatile uint32_t* p, uint32_t v) {
  syscall(SYS_futex, (void*)p, FUTEX_WAIT_PRIVATE, v, (void*)0, (void*)0, 0);
}
HKC_INLINE void hkc_os_wake(volatile uint32_t* p, int all) {
  syscall(SYS_futex, (void*)p, FUTEX_WAKE_PRIVATE, all ? INT_MAX : 1, (void*)0, (void*)0, 0);
}
HKC_INLINE void hkc_os_after_fork(void) {}

#elif !defined(HKC_SYNC_CONDVAR) && defined(__APPLE__)
#include <sched.h>
#if defined(__has_include)
#if __has_include(<os/os_sync_wait_on_address.h>)
#include <os/os_sync_wait_on_address.h>
#define HKC_HAVE_OS_SYNC 1
#endif
#endif
/* the private call underneath (stable ABI since macOS 10.12; used by libc++'s
 * std::atomic::wait and Rust's std on older systems) */
extern int __ulock_wait(uint32_t operation, void* addr, uint64_t value, uint32_t timeout_us);
extern int __ulock_wake(uint32_t operation, void* addr, uint64_t wake_value);
#define HKC_UL_COMPARE_AND_WAIT 1u
#define HKC_ULF_WAKE_ALL 0x00000100u
#define HKC_ULF_NO_ERRNO 0x01000000u
#define HKC_SYNC_BACKEND "os_sync_wait_on_address|__ulock_wait"
static int hkc_mac_os_sync = -1; /* 1: os_sync_*, 0: __ulock_* */
HKC_INLINE int hkc_mac_use_os_sync(void) {
  if (hkc_mac_os_sync < 0) {
#ifdef HKC_HAVE_OS_SYNC
    if (__builtin_available(macOS 14.4, *))
      hkc_mac_os_sync = 1;
    else
#endif
      hkc_mac_os_sync = 0;
  }
  return hkc_mac_os_sync;
}
HKC_INLINE void hkc_os_init(void) { (void)hkc_mac_use_os_sync(); }
HKC_INLINE void hkc_os_yield(void) { sched_yield(); }
HKC_INLINE void hkc_os_wait(volatile uint32_t* p, uint32_t v) {
#ifdef HKC_HAVE_OS_SYNC
  if (hkc_mac_use_os_sync()) {
    if (__builtin_available(macOS 14.4, *)) {
      os_sync_wait_on_address((void*)p, (uint64_t)v, 4, OS_SYNC_WAIT_ON_ADDRESS_NONE);
      return;
    }
  }
#endif
  __ulock_wait(HKC_UL_COMPARE_AND_WAIT | HKC_ULF_NO_ERRNO, (void*)p, (uint64_t)v, 0);
}
HKC_INLINE void hkc_os_wake(volatile uint32_t* p, int all) {
#ifdef HKC_HAVE_OS_SYNC
  if (hkc_mac_use_os_sync()) {
    if (__builtin_available(macOS 14.4, *)) {
      if (all)
        os_sync_wake_by_address_all((void*)p, 4, OS_SYNC_WAKE_BY_ADDRESS_NONE);
      else
        os_sync_wake_by_address_any((void*)p, 4, OS_SYNC_WAKE_BY_ADDRESS_NONE);
      return;
    }
  }
#endif
  __ulock_wake(HKC_UL_COMPARE_AND_WAIT | HKC_ULF_NO_ERRNO | (all ? HKC_ULF_WAKE_ALL : 0u),
               (void*)p, 0);
}
HKC_INLINE void hkc_os_after_fork(void) {}

#elif !defined(HKC_SYNC_CONDVAR) && defined(_WIN32)
/* WaitOnAddress, and the condition-variable fallback below if the system
 * lacks it (it cannot on the Windows versions Python supports) */
#define HKC_SYNC_WIN 1
#define HKC_SYNC_CONDVAR_IMPL 1
#define HKC_SYNC_BACKEND "WaitOnAddress"
#else
#define HKC_SYNC_CONDVAR_IMPL 1
#define HKC_SYNC_BACKEND "condvar"
#endif

#ifdef HKC_SYNC_CONDVAR_IMPL
/* condition variables per address bucket: wait = lock, re-check, sleep;
 * wake = lock, broadcast (a bucket is shared by several words, so always
 * every waiter of the bucket; they re-check their own condition) */
#define HKC_CV_BUCKETS 64
#if defined(_WIN32)
static SRWLOCK hkc_cv_m[HKC_CV_BUCKETS];
static CONDITION_VARIABLE hkc_cv_c[HKC_CV_BUCKETS];
static INIT_ONCE hkc_cv_once = INIT_ONCE_STATIC_INIT;
static BOOL CALLBACK hkc_cv_init_cb(PINIT_ONCE o, PVOID a, PVOID* c) {
  int i;
  (void)o;
  (void)a;
  (void)c;
  for (i = 0; i < HKC_CV_BUCKETS; ++i) {
    InitializeSRWLock(&hkc_cv_m[i]);
    InitializeConditionVariable(&hkc_cv_c[i]);
  }
  return TRUE;
}
HKC_INLINE void hkc_cv_init(void) { InitOnceExecuteOnce(&hkc_cv_once, hkc_cv_init_cb, NULL, NULL); }
#define HKC_CV_LOCK(b) AcquireSRWLockExclusive(&hkc_cv_m[b])
#define HKC_CV_UNLOCK(b) ReleaseSRWLockExclusive(&hkc_cv_m[b])
#define HKC_CV_WAIT(b) SleepConditionVariableSRW(&hkc_cv_c[b], &hkc_cv_m[b], INFINITE, 0)
#define HKC_CV_WAKE(b) WakeAllConditionVariable(&hkc_cv_c[b])
HKC_INLINE void hkc_cv_after_fork(void) {}
#else
#include <pthread.h>
#include <sched.h>
static pthread_mutex_t hkc_cv_m[HKC_CV_BUCKETS];
static pthread_cond_t hkc_cv_c[HKC_CV_BUCKETS];
static pthread_once_t hkc_cv_once = PTHREAD_ONCE_INIT;
/* (re-)initialise this translation unit's buckets */
static void hkc_cv_reinit(void) {
  int i;
  for (i = 0; i < HKC_CV_BUCKETS; ++i) {
    pthread_mutex_init(&hkc_cv_m[i], NULL);
    pthread_cond_init(&hkc_cv_c[i], NULL);
  }
}
/* The buckets are static, i.e. one set per extension module (translation
 * unit) that includes this header.  A thread of the parent may be inside a
 * bucket's critical section when another thread forks; the child would
 * inherit that mutex locked and deadlock on its first wait or wake hashed to
 * it.  So every module that uses its buckets re-initialises them in the
 * child: a child handler registered with the buckets. */
static void hkc_cv_init_cb(void) {
  hkc_cv_reinit();
  pthread_atfork(NULL, NULL, hkc_cv_reinit);
}
HKC_INLINE void hkc_cv_init(void) { pthread_once(&hkc_cv_once, hkc_cv_init_cb); }
#define HKC_CV_LOCK(b) pthread_mutex_lock(&hkc_cv_m[b])
#define HKC_CV_UNLOCK(b) pthread_mutex_unlock(&hkc_cv_m[b])
#define HKC_CV_WAIT(b) pthread_cond_wait(&hkc_cv_c[b], &hkc_cv_m[b])
#define HKC_CV_WAKE(b) pthread_cond_broadcast(&hkc_cv_c[b])
/* fork child: a bucket may have been locked by a thread that is gone (the
 * pool module calls this from its own child handler as well; idempotent) */
HKC_INLINE void hkc_cv_after_fork(void) { hkc_cv_reinit(); }
#endif
HKC_INLINE unsigned hkc_cv_bucket(volatile uint32_t* p) {
  uintptr_t a = (uintptr_t)p;
  return (unsigned)((a >> 6) ^ (a >> 12)) % HKC_CV_BUCKETS;
}
HKC_INLINE void hkc_cv_wait(volatile uint32_t* p, uint32_t v) {
  unsigned b = hkc_cv_bucket(p);
  hkc_cv_init();
  HKC_CV_LOCK(b);
  if (hkc_ald32(p) == v) HKC_CV_WAIT(b);
  HKC_CV_UNLOCK(b);
}
HKC_INLINE void hkc_cv_wake(volatile uint32_t* p) {
  unsigned b = hkc_cv_bucket(p);
  hkc_cv_init();
  HKC_CV_LOCK(b);
  HKC_CV_WAKE(b);
  HKC_CV_UNLOCK(b);
}
#endif

#if defined(HKC_SYNC_WIN)
typedef BOOL(WINAPI* hkc_woa_fn)(volatile VOID*, PVOID, SIZE_T, DWORD);
typedef VOID(WINAPI* hkc_wba_fn)(PVOID);
static hkc_woa_fn hkc_win_wait;
static hkc_wba_fn hkc_win_wake_all;
static hkc_wba_fn hkc_win_wake_one;
static INIT_ONCE hkc_win_once = INIT_ONCE_STATIC_INIT;
static BOOL CALLBACK hkc_win_resolve(PINIT_ONCE o, PVOID a, PVOID* c) {
  HMODULE m = GetModuleHandleW(L"kernelbase.dll");
  (void)o;
  (void)a;
  (void)c;
  if (m == NULL) m = LoadLibraryW(L"api-ms-win-core-synch-l1-2-0.dll");
  if (m != NULL) {
    hkc_woa_fn w = (hkc_woa_fn)(void (*)(void))GetProcAddress(m, "WaitOnAddress");
    hkc_wba_fn a1 = (hkc_wba_fn)(void (*)(void))GetProcAddress(m, "WakeByAddressAll");
    hkc_wba_fn a2 = (hkc_wba_fn)(void (*)(void))GetProcAddress(m, "WakeByAddressSingle");
    if (w != NULL && a1 != NULL && a2 != NULL) {
      hkc_win_wait = w;
      hkc_win_wake_all = a1;
      hkc_win_wake_one = a2;
    }
  }
  return TRUE;
}
HKC_INLINE void hkc_os_init(void) { InitOnceExecuteOnce(&hkc_win_once, hkc_win_resolve, NULL, NULL); }
HKC_INLINE void hkc_os_yield(void) { SwitchToThread(); }
HKC_INLINE void hkc_os_wait(volatile uint32_t* p, uint32_t v) {
  if (hkc_win_wait != NULL)
    hkc_win_wait((volatile VOID*)p, &v, sizeof(v), INFINITE);
  else
    hkc_cv_wait(p, v);
}
HKC_INLINE void hkc_os_wake(volatile uint32_t* p, int all) {
  if (hkc_win_wait != NULL) {
    if (all)
      hkc_win_wake_all((PVOID)p);
    else
      hkc_win_wake_one((PVOID)p);
  } else {
    hkc_cv_wake(p);
  }
}
HKC_INLINE void hkc_os_after_fork(void) {}
#elif defined(HKC_SYNC_CONDVAR_IMPL)
HKC_INLINE void hkc_os_init(void) { hkc_cv_init(); }
#if defined(_WIN32)
HKC_INLINE void hkc_os_yield(void) { SwitchToThread(); }
#else
HKC_INLINE void hkc_os_yield(void) { sched_yield(); }
#endif
HKC_INLINE void hkc_os_wait(volatile uint32_t* p, uint32_t v) { hkc_cv_wait(p, v); }
HKC_INLINE void hkc_os_wake(volatile uint32_t* p, int all) {
  (void)all;
  hkc_cv_wake(p);
}
HKC_INLINE void hkc_os_after_fork(void) { hkc_cv_after_fork(); }
#endif

/* ------------------------------------------------------------ event count */
typedef struct {
  volatile uint32_t seq;   /* bumped by a notify that saw a waiter */
  volatile uint32_t nwait; /* registered waiters */
#if defined(HKC_GENMC)
  volatile uint32_t wakes; /* model checking only, see hkc_evc_wait */
#endif
} hkc_evc;

HKC_INLINE void hkc_evc_init(hkc_evc* e) {
  e->seq = 0;
  e->nwait = 0;
#if defined(HKC_GENMC)
  e->wakes = 0;
#endif
}
/* register as a waiter; returns the key for hkc_evc_wait */
HKC_INLINE uint32_t hkc_evc_prepare(hkc_evc* e) {
  hkc_aadd32(&e->nwait, 1);
  return hkc_ald32(&e->seq);
}
/* the condition held after all: unregister */
HKC_INLINE void hkc_evc_cancel(hkc_evc* e) { hkc_aadd32(&e->nwait, -1); }
/* sleep until a notify after hkc_evc_prepare (or spuriously); unregisters */
HKC_INLINE void hkc_evc_wait(hkc_evc* e, uint32_t key) {
  hkc_os_wait(&e->seq, key);
#if defined(HKC_GENMC)
  /* a visible effect after the modelled sleep: GenMC's spin-loop and
   * zero-net-effect detection would otherwise take the rest of the caller's
   * iteration (after the inner spin; +1 / -1 on nwait) for a spinning
   * iteration of the caller's loop and block it */
  __atomic_fetch_add(&e->wakes, 1, __ATOMIC_RELAXED);
#endif
  hkc_aadd32(&e->nwait, -1);
}
/* after making the condition true: wake the waiters (all) or one of them */
HKC_INLINE void hkc_evc_notify(hkc_evc* e, int all) {
  if (hkc_aadd32(&e->nwait, 0) != 0) {
    hkc_aadd32(&e->seq, 1);
    hkc_os_wake(&e->seq, all);
  }
}

/* ----------------------------------------------------- staged waiting
 * A waiter spins briefly (HKC_SPIN_ROUNDS x 32 pause instructions, a few
 * microseconds: short jobs follow each other closely), yields a few times,
 * then blocks.  `*n` counts the rounds since the last progress (0 = start).
 * Returns 1 when the caller should block now (prepare / re-check / wait). */
#ifndef HKC_SPIN_ROUNDS
#define HKC_SPIN_ROUNDS 16
#endif
#ifndef HKC_YIELD_ROUNDS
#define HKC_YIELD_ROUNDS 4
#endif
#if defined(HKC_GENMC) && defined(HKC_GENMC_NOBLOCK)
/* model checking of the team protocol alone: every wait is a
 * side-effect-free spin, so GenMC's spin-assume covers it */
HKC_INLINE int hkc_backoff(unsigned* n) {
  (void)n;
  return 0;
}
HKC_INLINE void hkc_wait_policy_init(void) {}
#else
/* the stage lengths of this module (written once, at import, before any
 * thread of the module waits; see hkc_wait_policy_init) */
static unsigned hkc_spin_rounds = HKC_SPIN_ROUNDS;
static unsigned hkc_yield_rounds = HKC_YIELD_ROUNDS;

HKC_INLINE int hkc_backoff(unsigned* n) {
  int r;
  if (*n < hkc_spin_rounds) {
    for (r = 0; r < 32; ++r) hkc_cpu_relax();
    ++*n;
    return 0;
  }
  if (*n < hkc_spin_rounds + hkc_yield_rounds) {
    hkc_os_yield();
    ++*n;
    return 0;
  }
  return 1;
}

HKC_INLINE int hkc_policy_is(const char* p, const char* w) {
  for (; *w; ++p, ++w) {
    char c = *p;
    if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    if (c != *w) return 0;
  }
  return *p == '\0';
}

/* HARTIGAN_WAIT_POLICY, else OMP_WAIT_POLICY (as OpenMP runtimes read it):
 * "passive" -- no spinning (one yield, then block: for shared or
 * oversubscribed CPUs), "active" -- spin 16x longer before blocking;
 * anything else keeps the default.  Read once per module at import. */
HKC_INLINE void hkc_wait_policy_init(void) {
#if !defined(HKC_GENMC)
  const char* p = getenv("HARTIGAN_WAIT_POLICY");
  const char* r = getenv("HARTIGAN_SPIN_ROUNDS");
  long v = 0;
  if (p == NULL || *p == '\0') p = getenv("OMP_WAIT_POLICY");
  if (p != NULL && hkc_policy_is(p, "passive")) {
    hkc_spin_rounds = 0;
    hkc_yield_rounds = 1;
  } else if (p != NULL && hkc_policy_is(p, "active")) {
    hkc_spin_rounds = 16 * HKC_SPIN_ROUNDS;
    hkc_yield_rounds = HKC_YIELD_ROUNDS;
  }
  /* HARTIGAN_SPIN_ROUNDS=<n> (0..65536) overrides the policy's spin rounds
   * (tuning and benchmarks; one round is 32 pause instructions) */
  if (r == NULL || *r == '\0') return;
  for (; *r >= '0' && *r <= '9'; ++r) {
    v = v * 10 + (*r - '0');
    if (v > 65536) return;
  }
  if (*r == '\0') hkc_spin_rounds = (unsigned)v;
#endif
}

HKC_INLINE unsigned hkc_wait_spin_rounds(void) { return hkc_spin_rounds; }
#endif

#endif /* HK_SYNC_H */
