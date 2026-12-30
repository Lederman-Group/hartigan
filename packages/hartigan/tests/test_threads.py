# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""The native thread pool: fork safety, pool growth and trimming, concurrent
fits from Python threads, parallel regions, default thread counts
(threadpoolctl, environment) and wait policies.  Thread-count invariance of
the results is tested in test_invariance.py."""

from __future__ import annotations

import subprocess
import sys
import textwrap

import numpy as np
import pytest

from hartigan import HartiganKMeans
from hartigan._dispatch import core

_needs_fork = pytest.mark.skipif(not hasattr(__import__("os"), "fork"), reason="needs os.fork")


def _run_script(code, timeout=300, **env):
    import os

    e = dict(os.environ)
    e.pop("HARTIGAN_NUM_THREADS", None)
    e.update(env)
    for key in [key for key, v in e.items() if v is None]:
        del e[key]
    out = subprocess.run(
        [sys.executable, "-W", "ignore::DeprecationWarning", "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=e,
    )
    return out.stdout + out.stderr


_FORK_PARENTS = {
    # the parent ran a multi-threaded hartigan fit (its pool has 3 workers)
    "hartigan": "HartiganKMeans(6, n_threads=4, random_state=0).fit(X)",
    # ... and scikit-learn's OpenMP KMeans (GNU libgomp's pool) before it
    "sklearn": (
        "from sklearn.cluster import KMeans; KMeans(4, n_init=1, random_state=0).fit(X); "
        "HartiganKMeans(6, n_threads=4, random_state=0).fit(X)"
    ),
    # hartigan imported, no fit before the fork (no pool threads yet)
    "imported": "pass",
}


@_needs_fork
@pytest.mark.parametrize("parent", sorted(_FORK_PARENTS))
def test_fork_after_fit_runs_multithreaded_in_child(parent):
    """The pool is fork-safe (pthread_atfork): a child forked after a fit
    -- also after scikit-learn's OpenMP KMeans in the parent -- runs its own
    fits with all requested threads (the workers are re-created lazily), with
    the parent's results."""
    if parent == "sklearn":
        pytest.importorskip("sklearn")
    text = _run_script(
        """
        import os, signal
        import numpy as np
        from hartigan import HartiganKMeans
        from hartigan import _hk_threads
        X = np.random.default_rng(0).normal(size=(20000, 6))
        {parent}
        ref = HartiganKMeans(6, n_threads=1, random_state=0).fit(X)
        pid = os.fork()
        if pid == 0:
            signal.alarm(120)
            ok = _hk_threads.pool_size() == 0
            r0 = _hk_threads.regions()
            km = HartiganKMeans(6, n_threads=4, random_state=0).fit(X)
            # 3 workers ran; the pool keeps at most keep_idle() (the usable CPUs)
            keep = min(3, _hk_threads.keep_idle())
            ok = ok and _hk_threads.regions() > r0 and _hk_threads.pool_size() == keep
            ok = ok and (km.labels_ == ref.labels_).all() and km.inertia_ == ref.inertia_
            os._exit(0 if ok else 3)
        _, status = os.waitpid(pid, 0)
        km = HartiganKMeans(6, n_threads=4, random_state=0).fit(X)   # parent still fine
        assert km.inertia_ == ref.inertia_
        print("STATUS", os.waitstatus_to_exitcode(status))
        """.replace("{parent}", _FORK_PARENTS[parent])
    )
    assert "STATUS 0" in text, text


@_needs_fork
def test_fork_inside_a_parallel_region_completes_in_child():
    """A fork from the Python callback that the master runs between epochs
    of a multi-threaded phase: in the child the open region (and its team)
    completes on the master alone, with the same result."""
    text = _run_script(
        """
        import os, signal
        import numpy as np
        from hartigan._dispatch import core
        X = np.random.default_rng(3).normal(size=(40000, 4))
        lab0 = (np.arange(40000) % 7).astype(np.int32)
        p = dict(algorithm="sequential", n_threads=4, max_iter=50)
        ref_lab = lab0.copy()
        ref = core.run(X, None, ref_lab, 7, None, dict(p))
        state = {"child": False}
        def cb(phase, it, moves, sse):
            if it == 2 and not state["child"]:
                pid = os.fork()
                if pid == 0:
                    signal.alarm(120)
                    state["child"] = True
                else:
                    _, st = os.waitpid(pid, 0)
                    print("STATUS", os.waitstatus_to_exitcode(st))
        lab = lab0.copy()
        out = core.run(X, None, lab, 7, None, dict(p), cb)
        same = (lab == ref_lab).all() and out[1]["inertia"] == ref[1]["inertia"]
        if state["child"]:
            os._exit(0 if same else 3)
        assert same
        """
    )
    assert "STATUS 0" in text, text


def test_concurrent_fits_share_the_pool_and_agree():
    """Fits running at the same time in several Python threads each get
    their own workers from the pool (it grows to the concurrent demand) and
    give the single-threaded results."""
    import threading

    from hartigan import _hk_threads

    X = np.random.default_rng(4).normal(size=(30000, 5))
    ref = HartiganKMeans(10, n_threads=1, random_state=1).fit(X)
    res, errors = {}, []

    def work(i):
        try:
            res[i] = HartiganKMeans(10, n_threads=3, random_state=1).fit(X)
        except Exception as e:  # pragma: no cover - reported below
            errors.append(e)

    ts = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errors, errors
    for km in res.values():
        np.testing.assert_array_equal(km.labels_, ref.labels_)
        assert km.inertia_ == ref.inertia_
    assert _hk_threads.pool_size() >= min(2, _hk_threads.keep_idle())
    assert _hk_threads.pool_idle() == _hk_threads.pool_size()


def test_pool_trim_and_regrow():
    from hartigan import _hk_threads

    X = np.random.default_rng(5).normal(size=(20000, 4))
    keep = min(3, _hk_threads.keep_idle())
    a = HartiganKMeans(5, n_threads=4, random_state=0).fit(X)
    assert _hk_threads.pool_size() >= keep
    _hk_threads.trim()
    assert _hk_threads.pool_size() == 0
    b = HartiganKMeans(5, n_threads=4, random_state=0).fit(X)
    assert _hk_threads.pool_size() == keep
    np.testing.assert_array_equal(a.labels_, b.labels_)


def test_pool_retires_idle_workers_beyond_keep():
    """The pool keeps at most ``keep_idle()`` idle workers (by
    default the usable CPUs) when a region ends; an oversized region or
    concurrent fits in several Python threads leave no more behind.
    Results do not change."""
    import threading

    from hartigan import _hk_threads, _threads

    assert _hk_threads.keep_idle() == _threads.cpu_count()
    X = np.random.default_rng(6).normal(size=(20000, 4))
    ref = HartiganKMeans(6, n_threads=1, random_state=0).fit(X)
    keep0 = _hk_threads.keep_idle()
    try:
        _hk_threads.set_keep_idle(2)
        r0 = _hk_threads.retired()
        km = HartiganKMeans(6, n_threads=9, random_state=0).fit(X)
        np.testing.assert_array_equal(km.labels_, ref.labels_)
        assert _hk_threads.pool_idle() <= 2
        assert _hk_threads.pool_size() == _hk_threads.pool_idle()
        assert _hk_threads.retired() > r0
        out = {}

        def fit(i):
            out[i] = HartiganKMeans(6, n_threads=4, random_state=0).fit(X).labels_

        ts = [threading.Thread(target=fit, args=(i,)) for i in range(4)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        for lab in out.values():
            np.testing.assert_array_equal(lab, ref.labels_)
        assert len(out) == 4
        assert _hk_threads.pool_size() == _hk_threads.pool_idle() <= 2
    finally:
        _hk_threads.set_keep_idle(keep0)


def test_no_openmp_runtime_linked():
    """hartigan uses its own thread pool, not OpenMP: loading its compiled modules
    (without importing scikit-learn, which brings its own libgomp) maps no
    OpenMP runtime into the process (Linux: /proc/self/maps)."""
    import os

    import hartigan

    if not os.path.exists("/proc/self/maps"):
        pytest.skip("needs /proc/self/maps")
    mods = sorted(
        str(p)
        for p in __import__("pathlib").Path(hartigan.__file__).parent.iterdir()
        if p.suffix in (".so", ".pyd") or ".so" in p.name
    )
    if not mods:  # editable install: the modules live in the build directory
        from hartigan import _core_baseline, _hk_threads, _hwext

        mods = [m.__file__ for m in (_core_baseline, _hk_threads, _hwext)]
    text = _run_script(
        f"""
        import ctypes
        for m in {mods!r}:
            ctypes.CDLL(m)
        maps = open("/proc/self/maps").read()
        names = {{l.split()[-1].rsplit("/", 1)[-1] for l in maps.splitlines() if "/" in l}}
        print("OMP", sorted(n for n in names if n.startswith(("libgomp", "libomp", "libiomp"))))
        print("N", sum(n.startswith(("_core_", "_hk_threads", "_hwext")) for n in names))
        """
    )
    assert "OMP []" in text, text
    assert "N 0" not in text, text


@pytest.mark.parametrize("algo", ["sequential", "hogwild", "hartigan-wong"])
def test_few_parallel_regions_per_fit(algo):
    """A fit enters a handful of long-lived parallel regions
    (one per phase), not one per block/epoch."""
    X = np.random.default_rng(1).normal(size=(200_000, 4))
    r0 = core.parallel_regions()
    km = HartiganKMeans(8, algorithm=algo, n_init=1, random_state=0, n_threads=4).fit(X)
    used = core.parallel_regions() - r0
    assert km.n_iter_ > 50
    assert 1 <= used <= 15, used


@pytest.mark.parametrize("algo", ["sequential", "hogwild"])
def test_many_small_parallel_fits_are_deterministic(algo):
    """A team member that has read the previous job's last chunk index and
    the next job's chunk count must not claim a non-existent chunk and count
    it done for the next job (the master would go on early).  Many short
    jobs on more threads than CPUs."""
    X = np.random.default_rng(31).normal(size=(600, 5)) + 3 * np.random.default_rng(32).integers(
        0, 8, size=(600, 1)
    )
    ref = HartiganKMeans(8, algorithm=algo, init="random", n_init=3, random_state=5, n_threads=1)
    ref = ref.fit(X)
    for _ in range(60):
        km = HartiganKMeans(8, algorithm=algo, init="random", n_init=3, random_state=5, n_threads=8)
        km = km.fit(X)
        np.testing.assert_array_equal(km.labels_, ref.labels_)
        assert km.inertia_ == ref.inertia_ and km.n_iter_ == ref.n_iter_


def test_default_threads_honour_threadpool_limits_and_omp_num_threads():
    """``n_threads=None`` behaves like scikit-learn's
    ``_openmp_effective_n_threads`` (threadpoolctl limit, OMP_NUM_THREADS,
    usable CPUs), with HARTIGAN_NUM_THREADS as an override."""
    threadpoolctl = pytest.importorskip("threadpoolctl")
    from hartigan import _threads

    if not hasattr(threadpoolctl, "register"):
        pytest.skip("threadpoolctl without register()")
    X = np.random.default_rng(0).normal(size=(300, 3))
    info = [i for i in threadpoolctl.threadpool_info() if i["internal_api"] == "hartigan"]
    assert len(info) == 1 and info[0]["user_api"] == "openmp", info
    before = _threads.default_threads()
    with threadpoolctl.threadpool_limits(1):
        assert HartiganKMeans(3, random_state=0).fit(X).fit_info_["n_threads"] == 1
    with threadpoolctl.threadpool_limits(limits=1, user_api="openmp"):
        assert _threads.default_threads() == 1
    with threadpoolctl.threadpool_limits(limits=1, user_api="blas"):
        assert _threads.default_threads() == before
    assert _threads.default_threads() == before
    from hartigan import _hk_threads

    assert _hk_threads.get_limit() == 0  # restoring the default clears the limit
    code = (
        "import numpy as np; from hartigan import HartiganKMeans; "
        "X = np.random.default_rng(0).normal(size=(300, 3)); "
        "print('NT', HartiganKMeans(3, random_state=0).fit(X).fit_info_['n_threads'])"
    )
    assert "NT 1" in _run_script(code, OMP_NUM_THREADS="1")
    assert "NT 1" in _run_script(code, OMP_NUM_THREADS="1,4")
    assert "NT 3" in _run_script(code, OMP_NUM_THREADS="1", HARTIGAN_NUM_THREADS="3")


def test_threadpool_limits_are_per_thread():
    """Interleaved, non-LIFO ``threadpool_limits`` contexts in two Python threads leave no
    stale limit behind; each thread sees only its own limit, and a new
    thread starts without one (OpenMP's per-thread nthreads-var)."""
    threadpoolctl = pytest.importorskip("threadpoolctl")
    if not hasattr(threadpoolctl, "register"):
        pytest.skip("threadpoolctl without register()")
    import threading

    from hartigan import _hk_threads, _threads

    base = _threads.default_threads()
    a_in, b_in, a_out = threading.Event(), threading.Event(), threading.Event()
    seen = {}

    def A():
        with threadpoolctl.threadpool_limits(limits=2, user_api="openmp"):
            a_in.set()
            b_in.wait()
            seen["A"] = _threads.default_threads()
        a_out.set()

    def B():
        a_in.wait()
        with threadpoolctl.threadpool_limits(limits=3, user_api="openmp"):
            b_in.set()
            a_out.wait()
            seen["B"] = _threads.default_threads()
        seen["B after"] = _hk_threads.get_limit()

    ta, tb = threading.Thread(target=A), threading.Thread(target=B)
    ta.start()
    tb.start()
    ta.join()
    tb.join()
    # a threadpoolctl limit takes precedence over the default (OMP_NUM_THREADS
    # included) and is capped by the usable CPUs only
    cpus = _threads.cpu_count()
    assert seen == {"A": min(2, cpus), "B": min(3, cpus), "B after": 0}, seen
    assert _hk_threads.get_limit() == 0
    assert _threads.default_threads() == base
    # a limit set in this thread is invisible to a new thread
    out = {}
    with threadpoolctl.threadpool_limits(limits=1, user_api="openmp"):
        t = threading.Thread(target=lambda: out.update(n=_threads.default_threads()))
        t.start()
        t.join()
        assert _threads.default_threads() == 1
    assert out["n"] == base


@pytest.mark.skipif(not hasattr(__import__("os"), "sched_setaffinity"), reason="needs affinity")
def test_batched_engine_falls_back_when_workers_get_no_cpu():
    """8 threads pinned to one CPU (the workers wait for the
    CPU while the master runs): the batched engine hands its epochs over to
    the pointwise engine (``n_engine_fallbacks`` > 0) and the result is the
    1-thread result bit for bit."""
    code = """
        import os, numpy as np
        os.sched_setaffinity(0, {sorted(os.sched_getaffinity(0))[0]})
        from hartigan._dispatch import core
        rng = np.random.default_rng(0)
        n, d, k = 60000, 16, 16
        X = rng.normal(size=(k, d))[rng.integers(0, k, n)] * 0.5 + rng.normal(size=(n, d))
        lab0 = (rng.permutation(n) % k).astype(np.int32)
        res = []
        for p in (dict(engine="pointwise", n_threads=1), dict(engine="batched", n_threads=8)):
            lab = lab0.copy()
            C, info = core.run(X, None, lab, k, None,
                               dict(algorithm="sequential", order_key=1, max_iter=40, **p))
            res.append((lab, C, info))
        same = (np.array_equal(res[0][0], res[1][0]) and np.array_equal(res[0][1], res[1][1])
                and res[0][2]["n_iter"] == res[1][2]["n_iter"])
        print("RESULT", same, res[1][2]["n_engine_fallbacks"], res[0][2]["n_iter"])
    """
    out = _run_script(code).split()
    i = out.index("RESULT")
    assert out[i + 1] == "True", out
    assert int(out[i + 2]) > 0, out


def test_wait_policy_environment():
    """HARTIGAN_WAIT_POLICY (else OMP_WAIT_POLICY) sets the spin stage of
    the pool and team waits at import; results do not depend on it."""
    code = """
        import numpy as np
        import hartigan
        from hartigan import _hk_threads, HartiganKMeans
        from hartigan._dispatch import builtin_core
        X = np.random.default_rng(3).normal(size=(3000, 5))
        m = HartiganKMeans(6, n_threads=4, random_state=0, algorithm="hogwild").fit(X)
        s = HartiganKMeans(6, n_threads=4, random_state=0).fit(X)
        import hashlib
        print("SPIN", _hk_threads.wait_spin_rounds(), builtin_core.wait_spin_rounds(),
              hashlib.sha256(m.labels_.tobytes() + s.labels_.tobytes()).hexdigest())
    """
    env = dict(HARTIGAN_WAIT_POLICY=None, OMP_WAIT_POLICY=None)
    base = _run_script(code, **env).split()[:4]
    assert base[0] == "SPIN" and base[1] == base[2] != "0", base
    passive = _run_script(code, **dict(env, HARTIGAN_WAIT_POLICY="passive")).split()[:4]
    assert passive[:3] == ["SPIN", "0", "0"] and passive[3:] == base[3:], passive
    omp = _run_script(code, **dict(env, OMP_WAIT_POLICY="PASSIVE")).split()[:4]
    assert omp[:3] == ["SPIN", "0", "0"] and omp[3:] == base[3:], omp
    active = _run_script(
        code, **dict(env, HARTIGAN_WAIT_POLICY="active", OMP_WAIT_POLICY="passive")
    ).split()[:4]
    assert int(active[1]) > int(base[1]) and active[3:] == base[3:], active
    spin = _run_script(
        code, **dict(env, HARTIGAN_WAIT_POLICY="passive", HARTIGAN_SPIN_ROUNDS="100")
    ).split()[:4]
    assert spin[:3] == ["SPIN", "100", "100"] and spin[3:] == base[3:], spin
    bad = _run_script(code, **dict(env, HARTIGAN_SPIN_ROUNDS="1e3")).split()[:4]
    assert bad == base, bad  # not a decimal integer: ignored


def test_usable_cpus_and_default_threads(monkeypatch):
    """The usable CPUs are joblib's (affinity, cgroup quota), as for
    scikit-learn's n_jobs; OMP_NUM_THREADS is capped by them,
    HARTIGAN_NUM_THREADS is not."""
    import joblib

    from hartigan import _threads

    monkeypatch.delenv("HARTIGAN_NUM_THREADS", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    assert _threads.cpu_count() == joblib.cpu_count()
    monkeypatch.setattr(joblib, "cpu_count", lambda: 2)
    assert _threads.cpu_count() == 2
    assert _threads.default_threads() == 2
    assert _threads.resolve(-1) == 2
    monkeypatch.setenv("OMP_NUM_THREADS", "64")
    assert _threads.default_threads() == 2
    monkeypatch.setenv("HARTIGAN_NUM_THREADS", "5")
    assert _threads.default_threads() == 5
    monkeypatch.setenv("HARTIGAN_NUM_THREADS", "zero")
    with pytest.raises(ValueError, match="HARTIGAN_NUM_THREADS"):
        _threads.default_threads()


def test_concurrent_fits_from_python_threads():
    """Many estimators fitted concurrently (the core releases the GIL; every
    fit gets its own workers from the shared pool): results equal the serial ones."""
    from concurrent.futures import ThreadPoolExecutor

    X = np.random.default_rng(11).normal(size=(2000, 40))
    jobs = [
        dict(algorithm=a, random_state=s, n_threads=2)
        for a in ("sequential", "hogwild", "hartigan-wong", "smartigan*")
        for s in range(3)
    ]

    def fit(kw):
        km = HartiganKMeans(8, init="random", n_init=2, **kw).fit(X)
        return km.labels_.copy(), km.inertia_

    serial = [fit(kw) for kw in jobs]
    with ThreadPoolExecutor(max_workers=8) as ex:
        par = list(ex.map(fit, jobs))
    for (la, ia), (lb, ib) in zip(serial, par, strict=True):
        np.testing.assert_array_equal(la, lb)
        assert ia == ib
