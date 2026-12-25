# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
# _core.pyx part: Argument handling and run(): one local search from a partition.

# ===========================================================================
# argument handling
# ===========================================================================
def _incompatible(name):
    return TypeError(f"{name}(): incompatible function arguments")


cdef object _data(object X, str fn):
    """X: a C-contiguous 2-D float32/float64 ndarray (no conversion)."""
    if (not isinstance(X, np.ndarray) or X.ndim != 2 or X.dtype not in (np.float32, np.float64)
            or not X.flags.c_contiguous):
        raise _incompatible(fn)
    return X


cdef object _vec64(object v, str fn, bint allow_none=True):
    if v is None and allow_none:
        return None
    if (not isinstance(v, np.ndarray) or v.ndim != 1 or v.dtype != np.float64
            or not v.flags.c_contiguous):
        raise _incompatible(fn)
    return v


cdef object _mat64(object v, str fn, bint allow_none=True):
    if v is None and allow_none:
        return None
    if (not isinstance(v, np.ndarray) or v.ndim != 2 or v.dtype != np.float64
            or not v.flags.c_contiguous):
        raise _incompatible(fn)
    return v


cdef object _labels(object v, str fn, bint writable):
    if (not isinstance(v, np.ndarray) or v.ndim != 1 or v.dtype != np.int32
            or not v.flags.c_contiguous or (writable and not v.flags.writeable)):
        raise _incompatible(fn)
    return v


cdef object _problem_mu(object X, object w, Py_ssize_t k, object mu):
    """The checks of make_problem; returns the float64 row shift for float32
    data (zeros if None) or None for float64 data."""
    if w is not None and w.shape[0] != X.shape[0]:
        raise ValueError("weights: wrong length")
    if k < 1:
        raise ValueError("k must be >= 1")
    if mu is not None:
        if X.dtype != np.float32:
            raise ValueError("mu is only used for float32 data (centre float64 data)")
        if mu.shape[0] != X.shape[1]:
            raise ValueError("mu: wrong length")
        return mu
    if X.dtype == np.float32:
        return np.zeros(X.shape[1], dtype=np.float64)
    return None


cdef int _cint(object v, str name) except? -1:
    """A Python integer as a C int; ValueError (not OverflowError) outside
    the C int range."""
    cdef object i = int(v)
    if not -2147483648 <= i <= 2147483647:
        raise ValueError(f"{name} must be < 2**31, got {v!r}")
    return <int>i


cdef Prm _parse_params(dict d) except *:
    cdef Prm p
    algo = d.get("algorithm", "sequential")
    algos = {"sequential": A_SEQ, "hartigan-wong": A_HW, "hogwild": A_HOG,
             "smartigan": A_SMART, "smartigan*": A_SMARTSTAR}
    if algo not in algos:
        raise ValueError("unknown algorithm: " + str(algo))
    p.algo = algos[algo]
    engine = d.get("engine", "batched")
    if engine == "batched":
        p.batched = True
    elif engine == "pointwise":
        p.batched = False
    else:
        raise ValueError("unknown engine: " + str(engine))
    order = d.get("order", "reshuffle")
    orders = {"index": O_INDEX, "permutation": O_PERM, "reshuffle": O_RESHUFFLE}
    if order not in orders:
        raise ValueError("unknown order: " + str(order))
    p.order = orders[order]
    p.max_iter = _cint(d.get("max_iter", 300), "max_iter")
    p.tol = float(d.get("tol", 0.0))
    p.tie_tol = float(d.get("tie_tol", 0.0))
    p.shifted = bool(d.get("shifted", False))
    p.order_key = int(d.get("order_key", 0))
    p.hogwild_key = int(d.get("hogwild_key", 0))
    p.smartigan_key = int(d.get("smartigan_key", 0))
    p.refill_key = int(d.get("refill_key", 0))
    p.n_threads = _cint(d.get("n_threads", 1), "n_threads")
    p.batch_min = int(d.get("batch_min", 64))
    p.batch_max = int(d.get("batch_max", 4096))
    p.batch_fraction = float(d.get("batch_fraction", 0.75))
    p.patience = _cint(d.get("patience", 0), "patience")
    p.stall_fraction = float(d.get("stall_fraction", 0.0))
    if not (p.stall_fraction >= 0.0 and p.stall_fraction < 1.0):
        raise ValueError("stall_fraction must be in [0, 1)")
    finish = d.get("finish", "certify")
    if finish == "certify":
        p.polish = False
    elif finish == "polish":
        p.polish = True
    else:
        raise ValueError("unknown finish: " + str(finish))
    hogwild_engine = d.get("hogwild_engine", "direct")
    if hogwild_engine not in ("direct", "gemm"):
        raise ValueError("unknown hogwild_engine: " + str(hogwild_engine))
    p.gemm = hogwild_engine == "gemm"
    p.smartigan_sweeps = _cint(d.get("smartigan_sweeps", 20), "smartigan_sweeps")
    p.track_sse = bool(d.get("track_sse", False))
    p.cert_min_d = int(d.get("cert_min_d", CERT_MIN_D))
    p.adapt = bool(d.get("adapt_engine", True))
    p.adapt_probe = _cint(d.get("adapt_probe", 4), "adapt_probe")
    p.engine_alternate = bool(d.get("engine_alternate", False))
    p.team_min_work = int(d.get("team_min_work", TEAM_MIN_WORK))
    if p.team_min_work < 1:
        raise ValueError("team_min_work must be >= 1")
    if p.n_threads < 1:
        raise ValueError("n_threads must be >= 1")
    p.n_threads = _threads(p.n_threads)
    if not (p.batch_fraction > 0.0 and p.batch_fraction <= 1.0):
        raise ValueError("batch_fraction must be in (0, 1]")
    if p.batch_min < 1 or p.batch_max < p.batch_min:
        raise ValueError("bad batch sizes")
    return p


# ===========================================================================
# run: one local search from an initial partition
# ===========================================================================
def run(X, w, labels, int k, init_centers, dict params, callback=None, mu=None):
    """Run one local search (``params["algorithm"]``) from the partition
    ``labels`` (int32, modified in place: the final partition).  Returns
    ``(centers, info)``."""
    X = _data(X, "run")
    w = _vec64(w, "run")
    labels = _labels(labels, "run", True)
    init_centers = _mat64(init_centers, "run")
    mu = _vec64(mu, "run")
    mu = _problem_mu(X, w, k, mu)
    if labels.shape[0] != X.shape[0]:
        raise ValueError("labels: wrong length")
    if init_centers is not None and (init_centers.shape[0] != k
                                     or init_centers.shape[1] != X.shape[1]):
        raise ValueError("init_centers: wrong shape")
    cdef Prm prm = _parse_params(params)
    hw_opts = None
    if prm.algo == A_HW:  # (switches, empty_error)
        from ._hwcore import engine_switches
        hw_opts = (engine_switches(params), bool(params.get("hw_empty_error", False)))
    if X.dtype == np.float64:
        return _run_typed[double](X, X, w, labels, k, init_centers, prm, hw_opts, callback,
                                  None)
    return _run_typed[float](X, X, w, labels, k, init_centers, prm, hw_opts, callback, mu)


cdef object _run_typed(const floating[:, ::1] Xv, object Xo, object w, object labels,
                       Py_ssize_t k, object init_centers, Prm prm, object hw_opts, object callback,
                       object mu):
    cdef Py_ssize_t n = Xv.shape[0]
    cdef Py_ssize_t d = Xv.shape[1]
    cdef int32_t[::1] lab = labels
    cdef const double[::1] wv
    cdef const double[::1] muv
    cdef const floating* X
    cdef St s
    cdef Eng E
    cdef bint trivial
    cdef Py_ssize_t Bblk = 0
    cdef int rc
    if k < 1 or n < 1 or d < 1:
        raise ValueError("empty problem")
    if prm.max_iter < 1:
        raise ValueError("max_iter must be >= 1")
    if not (prm.tie_tol >= 0.0 and prm.tie_tol < 1.0):
        raise ValueError("tie_tol must be in [0, 1)")
    lab_np = np.asarray(labels)
    if n and (lab_np.min() < 0 or lab_np.max() >= k):
        raise ValueError("label out of range")
    cnt = np.bincount(lab_np, minlength=k)
    if cnt.min() == 0:
        raise ValueError("initial partition has an empty cluster")
    if w is not None:
        wa = np.asarray(w)
        if not (np.all(wa > 0.0) and np.all(np.isfinite(wa))):
            raise ValueError("weights must be finite and > 0")
    R = _Run(callback)
    X = &Xv[0, 0]
    if st_alloc(&s, n, d, k) != 0:
        st_free(&s)
        raise MemoryError()
    s.nthreads = prm.n_threads
    s.labels = &lab[0]
    if w is not None:
        wv = w
        s.w = &wv[0]
    if floating is float:
        muv = mu
        s.mu = &muv[0]
    if prm.batched and prm.n_threads > 1:
        Bblk = _block_size(&prm, k, d)
    trivial = k == 1 or k == n
    memset(&E, 0, sizeof(Eng))
    hw_centers = None
    hw_info = None
    centers = np.zeros((k, d), dtype=np.float64)
    try:
        with nogil:
            rc = st_init_scales(&s, X, prm.shifted)
        if rc != 0:
            raise MemoryError()
        # The exact engine copies error-model constants of the state (g,
        # tiny), so it is allocated after st_init_scales.  Its per-point
        # state (64 B per point) is not used by a Hartigan-Wong run (own
        # engine) unless the polish phase runs: allocated on demand there,
        # so that it does not add to the HW engine's peak.
        if (prm.algo != A_HW or trivial) and _eng_ready(&E, &s, &prm, Bblk) != 0:
            raise MemoryError()
        if trivial:
            if prm.algo == A_HW and init_centers is not None:   # nearest initial centre
                lab_np[:] = assign_nearest(Xo, init_centers, prm.n_threads,
                                           False, mu)[0]
                refill_empty(Xo, w, labels, k, prm.n_threads, prm.refill_key, mu)
            exact_epochs(&s, &E, X, &prm, prm.order_key, prm.max_iter, R, "exact", False,
                         NULL, False)
            if prm.algo == A_HW:   # the trivial partition (fault 3)
                hw_info = dict.fromkeys(_HW_INFO, 0)
                hw_info.update(ifault=3, restarted=False, withinss=[], tot_withinss=0.0)
        elif prm.algo == A_HW:
            hw_centers, hw_info = _run_hartigan_wong(&s, &E, X, Xo, w, labels, init_centers,
                                                     &prm, hw_opts, Bblk, mu, R)
        elif prm.algo == A_SEQ:
            exact_epochs(&s, &E, X, &prm, prm.order_key, prm.max_iter, R, "sequential",
                         prm.batched, NULL, False)
        elif prm.algo == A_HOG:
            hogwild(&s, &E, X, &prm, R)
        elif prm.algo == A_SMART:
            smartigan(&s, &E, X, &prm, R, False)
        else:
            smartigan(&s, &E, X, &prm, R, True)
        if R.pending is not None:
            raise R.pending
        # final state: exact recomputation, inertia, fixed-point verification
        with nogil:
            st_recompute(&s, X)
        if hw_centers is not None:
            centers[...] = hw_centers
            R.inertia = hw_info["tot_withinss"]
        else:
            centers[...] = np.asarray(<double[:k * d]>s.C).reshape(k, d)
            with nogil:
                R.inertia = compute_sse(&s, X)
        _verify(&s, X, &prm, R)
        if not trivial and prm.algo == A_SMART:
            R.converged = R.stable == 1
        if (not R.converged and R.stable == 1 and R.stop_reason == "max_iter"
                and prm.algo != A_HW):
            R.converged = True
            R.stop_reason = "max_iter_at_fixed_point"
    finally:
        eng_free(&E)
        st_free(&s)
    return centers, _info(R, prm.algo == A_HW, hw_info)


cdef object _run_hartigan_wong(St* s, Eng* E, const floating* X, object Xo, object w,
                               object labels, object init_centers, Prm* prm, object hw_opts,
                               Py_ssize_t Bblk, object mu, _Run R):
    """A Hartigan-Wong run (1 < k < n; the engines of _hwcore.py), then,
    with ``finish="polish"``, exact epochs if the result is not a fixed
    point.  Returns ``(centers or None, hw_info)``: None when the polish
    moved points (the centres are then those of the state)."""
    cdef int64_t nviol = 0, nund = 0
    cdef long long eps = 0
    if w is not None:
        raise ValueError("hartigan-wong does not support sample weights")
    from ._hwcore import hartigan_wong_run
    hw_centers, hw_info = hartigan_wong_run(
        Xo, mu, labels, s.k, init_centers, hw_opts[0], hw_opts[1], prm.order,
        prm.order_key, prm.refill_key, prm.max_iter, prm.n_threads,
        prm.shifted, R, refill_empty, variant=hkc_variant().decode("ascii"))
    R.n_iter = min(hw_info["iter"], prm.max_iter)
    R.n_moves = hw_info["n_transfers"]
    R.converged = hw_info["ifault"] == 0
    R.stop_reason = hw_info["stop_reason"]
    with nogil:
        hkc_trim_heap()   # the HW engine's freed per-point state
    if prm.polish and hw_info["ifault"] not in (2, -1):
        with nogil:
            st_recompute(s, X)
        codes_a = np.zeros(s.n, dtype=np.uint8)
        _classify_into(s, X, 1.0 - prm.tie_tol, codes_a, &nviol, &nund)
        if nviol > 0:
            # the exact engine is allocated only now (its per-point state
            # would add to the HW engine's peak memory)
            if _eng_ready(E, s, prm, Bblk) != 0:
                raise MemoryError()
            exact_epochs(s, E, X, prm, prm.order_key, prm.max_iter - R.n_iter, R,
                         "polish", prm.batched, &eps, False)
            R.n_polish = eps
            hw_centers = None
        else:
            R.fixed_point(nund)
    return hw_centers, hw_info


cdef void _verify(St* s, const floating* X, const Prm* prm, _Run R) except *:
    """Fixed-point classification of the final partition (rigorous test
    without margin; skipped when the run ended certified without one)."""
    cdef int64_t nviol = 0, nund = 0
    if R.stable == 1 and prm.tie_tol == 0.0:
        R.n_violations = 0
        R.n_undecided = 0
        return
    codes_a = np.zeros(s.n, dtype=np.uint8)
    _classify_into(s, X, 1.0, codes_a, &nviol, &nund)
    R.undecided = np.flatnonzero(codes_a == 2).astype(np.int64)
    R.n_violations = nviol
    R.n_undecided = nund
    R.stable = 0 if nviol > 0 else (-1 if nund > 0 else 1)


#: Hartigan-Wong fields of the info dict (hartigan_wong_run's record)
_HW_INFO = ("ifault", "iter", "restarted", "n_optimal_transfers", "n_quick_transfers",
            "n_quick_steps", "n_dist_fast", "n_dist_exact", "withinss", "tot_withinss")


cdef dict _info(_Run R, bint hw, object hw_info):
    info = {
        "n_iter": int(R.n_iter),
        "n_moves": int(R.n_moves),
        "converged": bool(R.converged),
        "hartigan_stable": R.stable == 1,
        "n_violations": int(R.n_violations),
        "n_undecided": int(R.n_undecided),
        "undecided": R.undecided,
        "hogwild_stalled": R.n_stalls > 0,
        "inertia": float(R.inertia),
        "stop_reason": R.stop_reason,
        "n_passes": int(R.n_passes),
        "n_polish": int(R.n_polish),
        "n_certificates": int(R.n_certificates),
        "n_certified": int(R.n_certified),
        "n_skip_live": int(R.n_skip_live),
        "n_skip_bound": int(R.n_skip_bound),
        "n_partial": int(R.n_partial),
        "n_full": int(R.n_full),
        "n_engine_fallbacks": int(R.n_fallbacks),
    }
    if hw:
        info.update({key: hw_info[key] for key in _HW_INFO})
    info["history_moves"] = list(R.hist_moves)
    info["history_sse"] = list(R.hist_sse)
    info["history_phase"] = list(R.hist_phase)
    return info


cdef int _classify_into(St* s, const floating* X, double rfac, object codes,
                        int64_t* nviol, int64_t* nund) except -1:
    cdef uint8_t[::1] cv = codes
    cdef int r
    with nogil:
        r = classify(s, X, rfac, &cv[0], nviol, nund)
    if r != 0:
        raise MemoryError()
    return 0
