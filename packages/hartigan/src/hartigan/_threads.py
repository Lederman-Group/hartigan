# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Thread counts of the native thread pool (``_hk_pool.h``).

``n_threads=None`` (the default of every estimator and function) resolves to
:func:`default_threads`, the first of

1. a limit set through threadpoolctl (``threadpool_limits(n)`` or
   ``threadpool_limits(n, user_api="openmp")``; hartigan registers a
   controller with ``user_api="openmp"``, ``internal_api="hartigan"``),
   capped by the usable CPUs;
2. ``HARTIGAN_NUM_THREADS`` (a positive integer; not capped);
3. ``OMP_NUM_THREADS`` (its first entry; capped by the usable CPUs), as
   OpenMP programs and scikit-learn's ``_openmp_effective_n_threads`` do;
4. the usable CPUs, :func:`cpu_count`: ``joblib.cpu_count()``, as for
   scikit-learn's ``n_jobs`` (the scheduler affinity mask, a Linux cgroup
   CPU quota and ``LOKY_MAX_CPU_COUNT``).

``n_threads=-1`` means all usable CPUs, ``-2`` all but one, and so on; a
positive ``n_threads`` is used as given (a region uses at most
``_hk_threads.MAX_THREADS`` = 1024 threads).
Results never depend on the thread count.

Further rules:

* The threadpoolctl limit belongs to the Python thread that set it, like
  OpenMP's per-thread ``nthreads-var``: ``threadpool_limits`` contexts in
  different threads do not interact, and a new thread starts without a
  limit.
* A fit resolves its thread count when it starts; a limit set while it runs
  applies from the next fit on.
* A fit started inside a running fit (from its progress callback) runs on
  one thread.

The threadpoolctl controller is registered at import when the installed
threadpoolctl offers ``threadpoolctl.register`` (threadpoolctl >= 3.2); with
an older threadpoolctl, ``threadpool_limits`` does not see hartigan (use
``n_threads`` or ``HARTIGAN_NUM_THREADS``).
"""

from __future__ import annotations

import contextlib
import functools
import numbers
import os
import threading
from collections.abc import Iterator
from typing import Any

import joblib

from . import _hk_threads

ENV = "HARTIGAN_NUM_THREADS"


def _positive_int(text: str | None) -> int | None:
    if not text:
        return None
    try:
        n = int(text.strip().split(",")[0])
    except ValueError:
        return None
    return n if n >= 1 else None


def cpu_count() -> int:
    """CPUs this process can use (>= 1): ``joblib.cpu_count()``."""
    return max(1, int(joblib.cpu_count()))


def default_threads() -> int:
    """Thread count for ``n_threads=None`` (see the module docstring)."""
    lim = _hk_threads.get_limit()
    if lim > 0:
        return max(1, min(lim, cpu_count()))
    env = os.environ.get(ENV, "").strip()
    if env:
        n = _positive_int(env)
        if n is None:
            raise ValueError(f"{ENV} must be a positive integer, got {env!r}")
        return n
    omp = _positive_int(os.environ.get("OMP_NUM_THREADS"))
    if omp is not None:
        return max(1, min(omp, cpu_count()))
    return cpu_count()


def resolve(n_threads: int | None) -> int:
    """The thread count for an ``n_threads`` argument."""
    if n_threads is None:
        return default_threads()
    if not isinstance(n_threads, numbers.Integral) or isinstance(n_threads, bool):
        raise TypeError(f"n_threads must be an int or None, got {n_threads!r}")
    n = int(n_threads)
    if n == 0:
        raise ValueError("n_threads must be != 0")
    if n < 0:  # joblib convention: -1 = all, -2 = all but one, ...
        return max(1, cpu_count() + 1 + n)
    return n  # the core rejects >= 2**31 and uses at most MAX_THREADS


@functools.cache
def _blas_controller():
    import scipy.linalg.cython_blas  # noqa: F401  (loads the library to limit)
    from threadpoolctl import ThreadpoolController

    return ThreadpoolController().select(user_api="blas")


_blas_lock = threading.Lock()
_blas_users = 0
_blas_limit: Any = None


@contextlib.contextmanager
def blas_single_thread() -> Iterator[None]:
    """SciPy's BLAS (the GEMM screen of ``hogwild_engine="gemm"``) on one
    thread per call while the block runs: every worker of the native pool
    calls it, so its own threads would oversubscribe the CPUs.  The limit is
    process-wide and reference-counted: the first of overlapping gemm fits
    (in several Python threads) sets it, the last restores the original
    setting.  (The BLAS libraries loaded at the first call; a cached
    controller, as a fresh threadpoolctl scan costs about a millisecond.)"""
    global _blas_users, _blas_limit
    with _blas_lock:
        if _blas_users == 0:
            _blas_limit = _blas_controller().limit(limits=1)
            _blas_limit.__enter__()
        _blas_users += 1
    try:
        yield
    finally:
        with _blas_lock:
            _blas_users -= 1
            if _blas_users == 0:
                _blas_limit.__exit__(None, None, None)
                _blas_limit = None


# ---------------------------------------------------------------- threadpoolctl
def _threadpoolctl_controller() -> type | None:
    try:
        import threadpoolctl
    except ImportError:
        return None
    base = getattr(threadpoolctl, "LibController", None)
    if base is None or not hasattr(threadpoolctl, "register"):
        return None

    class HartiganThreadsController(base):  # type: ignore[misc, valid-type]
        """threadpoolctl controller of hartigan's native thread pool."""

        user_api = "openmp"
        internal_api = "hartigan"
        filename_prefixes = ("_hk_threads",)
        check_symbols = ("hartigan_threads_get_limit", "hartigan_threads_set_limit")

        def get_num_threads(self) -> int:
            return default_threads()

        def set_num_threads(self, num_threads: int) -> None:
            # restoring the default value (threadpool_limits' exit) clears the
            # limit, so environment / affinity changes keep being honoured
            self.dynlib.hartigan_threads_set_limit(0)
            if num_threads is None or int(num_threads) == default_threads():
                return
            self.dynlib.hartigan_threads_set_limit(max(1, int(num_threads)))

        def get_version(self) -> str:
            from ._version import __version__

            return __version__

    return HartiganThreadsController


def register_threadpoolctl() -> bool:
    """Register the controller (idempotent); False if unsupported."""
    global _registered
    if _registered is not None:
        return _registered
    ctl = _threadpoolctl_controller()
    if ctl is None:
        _registered = False
        return False
    import threadpoolctl

    threadpoolctl.register(ctl)
    _registered = True
    return True


_registered: bool | None = None

# idle workers kept by the pool when a region ends: the usable CPUs (an
# oversized region or concurrent fits leave no more behind)
_hk_threads.set_keep_idle(cpu_count())
