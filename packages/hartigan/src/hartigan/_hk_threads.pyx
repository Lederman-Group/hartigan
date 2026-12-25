# cython: language_level=3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""The native thread pool of ``hartigan`` (``_hk_pool.h``), one per process.

The compiled core variants (``_core_*``) reach the pool through the capsule
``_C_API`` (a table of C function pointers), so all of them share one set of
persistent workers.  This module also holds the thread limit set through
threadpoolctl (:mod:`hartigan._threads`).  The limit is per *calling
thread*, like OpenMP's ``nthreads-var`` that threadpoolctl sets for OpenMP
libraries: ``threadpool_limits`` contexts in different Python threads do not
interact, and each thread's save / restore is LIFO.  A new
Python thread starts without a limit.  The C functions
``hartigan_threads_get_limit`` / ``hartigan_threads_set_limit`` are exported
so that threadpoolctl recognises the library."""

from cpython.pycapsule cimport PyCapsule_New

cdef extern from *:
    """
    #define HKC_POOL_IMPLEMENTATION 1
    #include "_hk_pool.h"

    #if defined(_WIN32)
    #define HKC_EXPORT __declspec(dllexport)
    #else
    #define HKC_EXPORT __attribute__((visibility("default")))
    #endif
    /* the calling thread's limit (0: no limit); thread-local, see the
     * module docstring */
    static HKC_TLS uint32_t hkc_thread_limit = 0;
    HKC_EXPORT int hartigan_threads_get_limit(void) {
      return (int)hkc_thread_limit;
    }
    HKC_EXPORT void hartigan_threads_set_limit(int n) {
      hkc_thread_limit = n > 0 ? (uint32_t)n : 0u;
    }
    static void* hkc_pool_api_ptr(void) { return (void*)&hkc_pool_api_table; }
    static int hkc_pool_size(void) { int s; hkc_mutex_lock(&hkc_pool.lock); s = hkc_pool.size; hkc_mutex_unlock(&hkc_pool.lock); return s; }
    static int hkc_pool_idle(void) { int s; hkc_mutex_lock(&hkc_pool.lock); s = hkc_pool.idle; hkc_mutex_unlock(&hkc_pool.lock); return s; }
    static unsigned long long hkc_pool_regions(void) { unsigned long long s; hkc_mutex_lock(&hkc_pool.lock); s = hkc_pool.regions; hkc_mutex_unlock(&hkc_pool.lock); return s; }
    static unsigned long long hkc_pool_retired(void) { unsigned long long s; hkc_mutex_lock(&hkc_pool.lock); s = hkc_pool.retired; hkc_mutex_unlock(&hkc_pool.lock); return s; }
    static int hkc_pool_keep(void) { int s; hkc_mutex_lock(&hkc_pool.lock); s = hkc_pool.keep; hkc_mutex_unlock(&hkc_pool.lock); return s; }
    static const char* hkc_sync_backend(void) { return HKC_SYNC_BACKEND; }
    static int hkc_max_threads_c(void) { return HKC_MAX_THREADS; }
    """
    unsigned hkc_wait_spin_rounds()
    int hartigan_threads_get_limit() nogil
    void* hkc_pool_api_ptr()
    void hkc_pool_setup()
    int hkc_pool_size()
    int hkc_pool_idle()
    unsigned long long hkc_pool_regions()
    int hkc_pool_trim() nogil
    void hkc_pool_set_keep(int n) nogil
    unsigned long long hkc_pool_retired()
    int hkc_pool_keep()
    const char* hkc_sync_backend()
    int hkc_max_threads_c()

hkc_pool_setup()

_C_API = PyCapsule_New(hkc_pool_api_ptr(), b"hartigan._hk_threads._C_API", NULL)

#: blocking-wait backend compiled in ("futex", "os_sync_wait_on_address|__ulock_wait",
#: "WaitOnAddress" or "condvar")
SYNC_BACKEND = hkc_sync_backend().decode("ascii")

#: upper bound on the threads of one region
MAX_THREADS = hkc_max_threads_c()


def wait_spin_rounds():
    """Spin rounds of the pool's waits before yielding / blocking (0: the
    passive wait policy; ``HARTIGAN_WAIT_POLICY`` / ``OMP_WAIT_POLICY``,
    read at import)."""
    return int(hkc_wait_spin_rounds())


def get_limit():
    """The calling thread's thread limit set through threadpoolctl (0: none)."""
    return hartigan_threads_get_limit()


def pool_size():
    """Live worker threads of the pool (idle or in a region)."""
    return hkc_pool_size()


def pool_idle():
    """Idle worker threads (blocked, waiting for a region)."""
    return hkc_pool_idle()


def regions():
    """Multi-threaded regions entered by this process."""
    return int(hkc_pool_regions())


def keep_idle():
    """Idle workers the pool keeps when a region ends (default: the usable
    CPUs, set at import by :mod:`hartigan._threads`)."""
    return hkc_pool_keep()


def set_keep_idle(int n):
    """Keep at most ``n`` idle workers when a region ends; the excess -- left
    by a region with more threads than CPUs or by concurrent fits in several
    Python threads -- is stopped and joined at once."""
    with nogil:
        hkc_pool_set_keep(n)


def retired():
    """Workers stopped by the keep-idle rule so far (diagnostics)."""
    return int(hkc_pool_retired())


def trim():
    """Stop and join the idle workers (the next region re-creates threads as
    needed); returns how many were stopped.  Useful before ``os.fork()``
    (Python 3.12+ warns about forking a process with threads)."""
    cdef int k
    with nogil:
        k = hkc_pool_trim()
    return k
