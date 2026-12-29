# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
# _core.pyx part: Nearest centres, distances, refill, column means, classification.

# ===========================================================================
# nearest centres, distances
# ===========================================================================
cdef inline int _threads_for(int n_threads, double work) noexcept nogil:
    """Threads worth starting for `work` multiply-adds (>= 2^18 per thread)."""
    cdef double t = work / 262144.0
    cdef double m = <double>(n_threads if n_threads > 1 else 1)
    if t < m:
        m = t
    return <int>m if m >= 1.0 else 1


def assign_nearest(X, C, n_threads, bint want_second=False, mu=None):
    """Nearest centre of every row (lowest index on ties), its squared
    distance, and (``want_second``) the second-nearest centre."""
    X = _data(X, "assign_nearest")
    C = _mat64(C, "assign_nearest", False)
    k = C.shape[0]
    mu = _problem_mu(X, None, k, _vec64(mu, "assign_nearest"))
    if C.shape[1] != X.shape[1]:
        raise ValueError("centers: wrong n_features")
    if X.dtype == np.float64:
        return _assign_typed[double](X, C, _threads(n_threads), want_second, None)
    return _assign_typed[float](X, C, _threads(n_threads), want_second, mu)


cdef object _assign_typed(const floating[:, ::1] Xv, const double[:, ::1] Cv, int n_threads,
                          bint want_second, object mu):
    cdef Py_ssize_t n = Xv.shape[0]
    cdef Py_ssize_t d = Xv.shape[1]
    cdef Py_ssize_t k = Cv.shape[0]
    cdef const double[::1] muv
    cdef const double* mp = NULL
    cdef int nt = _threads_for(n_threads, <double>n * <double>k * <double>d)
    lab = np.zeros(n, dtype=np.int32)
    md = np.zeros(n, dtype=np.float64)
    sec = np.zeros(n if want_second else 0, dtype=np.int32)
    cdef int32_t[::1] lv = lab
    cdef double[::1] mv = md
    cdef int32_t[::1] sv = sec
    cdef int32_t* sp = &sv[0] if want_second and n > 0 else NULL
    if floating is float:
        muv = mu
        mp = &muv[0]
    if n > 0 and d > 0:
        with nogil:
            _assign_rows(&Xv[0, 0], n, d, &Cv[0, 0], k, mp, nt, &lv[0], &mv[0], sp)
    elif n > 0:
        md[:] = 0.0
    return lab, md, sec


cdef void _assign_rows(const floating* X, Py_ssize_t n, Py_ssize_t d, const double* C,
                       Py_ssize_t k, const double* mu, int nt, int32_t* labels,
                       double* mindist, int32_t* second) noexcept nogil:
    cdef Loop L
    memset(&L, 0, sizeof(Loop))
    L.kind = L_ASSIGN
    L.n = n
    L.d = d
    L.k = k
    L.C = C
    L.mu = mu
    L.iout = labels
    L.dout = mindist
    L.iout2 = second
    _par(&L, X, nt, n, 64)


def pairwise_sqdist(X, C, n_threads):
    """Squared distances of every row to every centre, shape (n, k)."""
    X = _data(X, "pairwise_sqdist")
    C = _mat64(C, "pairwise_sqdist", False)
    if C.shape[1] != X.shape[1]:
        raise ValueError("centers: wrong n_features")
    if C.shape[0] < 1:
        raise ValueError("k must be >= 1")
    if X.dtype == np.float64:
        return _pairwise_typed[double](X, C, _threads(n_threads), None)
    return _pairwise_typed[float](X, C, _threads(n_threads),
                                  np.zeros(X.shape[1], dtype=np.float64))


cdef object _pairwise_typed(const floating[:, ::1] Xv, const double[:, ::1] Cv, int n_threads,
                            object mu):
    cdef Py_ssize_t n = Xv.shape[0]
    cdef Py_ssize_t d = Xv.shape[1]
    cdef Py_ssize_t k = Cv.shape[0]
    cdef const double[::1] muv
    cdef const double* mp = NULL
    cdef int nt = _threads_for(n_threads, <double>n * <double>k * <double>d)
    cdef Loop L
    out = np.zeros((n, k), dtype=np.float64)
    cdef double[:, ::1] ov = out
    if floating is float:
        muv = mu
        mp = &muv[0]
    if n == 0 or d == 0:
        return out
    memset(&L, 0, sizeof(Loop))
    L.kind = L_PAIRWISE
    L.n = n
    L.d = d
    L.k = k
    L.C = &Cv[0, 0]
    L.mu = mp
    L.dout = &ov[0, 0]
    with nogil:
        _par(&L, &Xv[0, 0], nt, n, 64)
    return out


# ===========================================================================
# empty-cluster refill, column means, classification
# ===========================================================================
def refill_empty(X, w, labels, int k, n_threads, key, mu=None):
    """Refill empty clusters (in index order): each receives the point with
    the largest weighted cost from the cluster with the largest SSE among
    clusters with >= 2 members (ties: more members, then a draw from the
    stream ``key``).  ``labels`` is modified in place; returns the number of
    moves."""
    X = _data(X, "refill_empty")
    w = _vec64(w, "refill_empty")
    labels = _labels(labels, "refill_empty", True)
    mu = _problem_mu(X, w, k, _vec64(mu, "refill_empty"))
    if labels.shape[0] != X.shape[0]:
        raise ValueError("labels: wrong length")
    lab = np.asarray(labels)
    if lab.size and (lab.min() < 0 or lab.max() >= k):
        raise ValueError("label out of range")
    if X.dtype == np.float64:
        return _refill_typed[double](X, w, labels, k, _threads(n_threads), int(key), None)
    return _refill_typed[float](X, w, labels, k, _threads(n_threads), int(key), mu)


cdef object _refill_typed(const floating[:, ::1] Xv, object w, object labels, Py_ssize_t k,
                          int nthreads, uint64_t key, object mu):
    cdef Py_ssize_t n = Xv.shape[0]
    cdef Py_ssize_t d = Xv.shape[1]
    cdef int32_t[::1] lab = labels
    cdef const double[::1] wv
    cdef const double[::1] muv
    cdef const floating* X
    cdef St s
    cdef hkc_rng rng
    cdef Py_ssize_t i, j, b, c, e, pick
    cdef double best, sm
    cnt = np.bincount(np.asarray(labels), minlength=k)
    empty = [j for j in range(k) if cnt[j] == 0]
    if not empty:
        return 0
    if n < k:
        raise ValueError("n_samples < n_clusters")
    if st_alloc(&s, n, d, k) != 0:
        st_free(&s)
        raise MemoryError()
    X = &Xv[0, 0]
    s.nthreads = nthreads
    s.labels = &lab[0]
    if w is not None:
        wv = w
        s.w = &wv[0]
    if floating is float:
        muv = mu
        s.mu = &muv[0]
    moved = 0
    try:
        with nogil:
            st_recompute(&s, X)
        cost_a = np.zeros(n, dtype=np.float64)
        _refill_costs(&s, X, cost_a)
        labs = np.asarray(labels)
        order_i = np.argsort(labs, kind="stable")      # members in index order
        members = [list(g) for g in np.split(order_i, np.cumsum(cnt)[: k - 1])]
        sse = [0.0] * k
        for j in range(k):
            acc = 0.0
            for i in members[j]:
                acc += cost_a[i]
            sse[j] = acc
        hkc_rng_seed(&rng, key)
        for e in empty:
            tied_c = []
            for j in range(k):
                if s.cnt[j] < 2:
                    continue
                if not tied_c:
                    tied_c.append(j)
                    continue
                b = tied_c[0]
                if sse[j] > sse[b] or (sse[j] == sse[b] and s.cnt[j] > s.cnt[b]):
                    tied_c = [j]
                elif sse[j] == sse[b] and s.cnt[j] == s.cnt[b]:
                    tied_c.append(j)
            if not tied_c:
                raise ValueError("n_samples < n_clusters")
            c = tied_c[0] if len(tied_c) == 1 else tied_c[hkc_rng_bounded(&rng, len(tied_c))]
            tied_i = []
            best = -1.0
            for i in members[c]:
                if cost_a[i] > best:
                    best = cost_a[i]
                    tied_i = [i]
                elif cost_a[i] == best:
                    tied_i.append(i)
            if not tied_i:  # every cost NaN (sums beyond the float range): all tie
                tied_i = list(members[c])
            pick = tied_i[0] if len(tied_i) == 1 else tied_i[hkc_rng_bounded(&rng, len(tied_i))]
            st_move(&s, X, pick, c, e)
            members[c].remove(pick)
            members[e].append(pick)
            cost_a[pick] = 0.0
            sse[e] = 0.0
            sm = 0.0
            for i in members[c]:
                cost_a[i] = _wt(&s, i) * _dist(X + i * d, s.mu, s.C + c * d, d, INF)
                sm = sm + cost_a[i]
            sse[c] = sm
            moved += 1
    finally:
        st_free(&s)
    return moved


cdef int _refill_costs(St* s, const floating* X, object cost) except -1:
    cdef double[::1] cv = cost
    cdef Loop L
    if s.n == 0:
        return 0
    memset(&L, 0, sizeof(Loop))
    L.kind = L_REFILL
    L.s = s
    L.d = s.d
    L.dout = &cv[0]
    with nogil:
        _par(&L, X, s.nthreads, s.n, 1024)
    return 0


def partition_moments(X, w, labels, int k, n_threads, mu=None):
    """Means of the partition ``labels`` (every cluster non-empty;
    compensated sums in index order, as ``st_recompute``) and the clusters'
    SSE about them (the points' weighted squared distances, compensated sums
    in index order), in the coordinates ``x - mu`` (``mu``: float32 data only;
    ``None``: as given):
    ``(centers (k, d), withinss (k,))``."""
    X = _data(X, "partition_moments")
    w = _vec64(w, "partition_moments")
    labels = _labels(labels, "partition_moments", False)
    mu = _problem_mu(X, w, k, _vec64(mu, "partition_moments"))
    if labels.shape[0] != X.shape[0] or X.shape[0] == 0:
        raise ValueError("labels: wrong length")
    lab = np.asarray(labels)
    if lab.min() < 0 or lab.max() >= k:
        raise ValueError("label out of range")
    if X.dtype == np.float64:
        return _moments_typed[double](X, w, labels, k, _threads(n_threads), mu)
    return _moments_typed[float](X, w, labels, k, _threads(n_threads), mu)


cdef object _moments_typed(const floating[:, ::1] Xv, object w, object labels, Py_ssize_t k,
                           int nthreads, object mu):
    cdef Py_ssize_t n = Xv.shape[0]
    cdef Py_ssize_t d = Xv.shape[1]
    cdef const double[::1] wv
    cdef const double[::1] muv
    cdef const int32_t[::1] lab = labels
    cdef const floating* X = &Xv[0, 0]
    cdef double[::1] cv, hi, lo
    cdef Py_ssize_t i
    cdef double e
    cdef St s
    if st_alloc(&s, n, d, k) != 0:
        st_free(&s)
        raise MemoryError()
    s.nthreads = nthreads
    s.labels = <int32_t*>&lab[0]   # read only (st_recompute and the costs)
    if w is not None:
        wv = w
        s.w = &wv[0]
    if floating is float:
        muv = mu
        s.mu = &muv[0]
    try:
        with nogil:
            st_recompute(&s, X)
        if np.asarray(<int64_t[:k]>s.cnt).min() == 0:
            raise ValueError("partition has an empty cluster")
        centers = np.array(<double[:k, :d]>s.C)
        cost = np.zeros(n, dtype=np.float64)
        _refill_costs(&s, X, cost)
    finally:
        st_free(&s)
    cv = cost
    hi = np.zeros(k)
    lo = np.zeros(k)
    with nogil:
        for i in range(n):
            hi[lab[i]] = hkc_two_sum(hi[lab[i]], cv[i], &e)
            lo[lab[i]] += e
    return centers, np.asarray(hi) + np.asarray(lo)


def column_mean(X, n_threads):
    """Column means in float64: fixed chunks of 2048 rows (each summed in row
    order), chunk sums added in order, one division."""
    X = _data(X, "column_mean")
    if X.shape[0] < 1:
        raise ValueError("empty data")
    if X.dtype == np.float64:
        return _colmean_typed[double](X, _threads(n_threads))
    return _colmean_typed[float](X, _threads(n_threads))


cdef object _colmean_typed(const floating[:, ::1] Xv, int nthreads):
    cdef Py_ssize_t n = Xv.shape[0]
    cdef Py_ssize_t d = Xv.shape[1]
    cdef Py_ssize_t nch = (n + RCH - 1) // RCH
    cdef Py_ssize_t c, q
    cdef double nn
    cdef Loop L
    out = np.zeros(d, dtype=np.float64)
    part = np.zeros((nch, d), dtype=np.float64)
    cdef double[::1] ov = out
    cdef double[:, ::1] pv = part
    if d == 0:
        return out
    memset(&L, 0, sizeof(Loop))
    L.kind = L_COLMEAN
    L.n = n
    L.d = d
    L.dout = &pv[0, 0]
    with nogil:
        _par(&L, &Xv[0, 0], nthreads, nch, 1)
        for q in range(d):
            ov[q] = 0.0
        for c in range(nch):
            for q in range(d):
                ov[q] = ov[q] + pv[c, q]
        nn = <double>n
        for q in range(d):
            ov[q] = ov[q] / nn
    return out


def hartigan_classify(X, w, labels, int k, bint shifted, n_threads, mu=None, rows=None,
                      stop_chunk=0):
    """Classification of every point of a partition: 0 certainly no improving
    transfer, 1 a certainly improving transfer, 2 undecided (within the
    rigorous rounding bound).

    ``rows`` (optional): classify only these rows, in this order (codes[t]
    of rows[t]), against the statistics of the whole partition.
    ``stop_chunk`` > 0: classify them in consecutive chunks of this many
    rows and stop after the first chunk with a code 1; the rows not reached
    get code 3.  Every code 0 / 1 / 2 is the full call's code of that row;
    chunks and codes do not depend on the thread count."""
    X = _data(X, "hartigan_classify")
    w = _vec64(w, "hartigan_classify")
    labels = _labels(labels, "hartigan_classify", False)
    mu = _problem_mu(X, w, k, _vec64(mu, "hartigan_classify"))
    if labels.shape[0] != X.shape[0]:
        raise ValueError("labels: wrong length")
    lab = np.asarray(labels)
    if lab.size and (lab.min() < 0 or lab.max() >= k):
        raise ValueError("label out of range")
    if w is not None and not (np.all(w > 0.0) and np.all(np.isfinite(w))):
        raise ValueError("weights must be finite and > 0")
    stop_chunk = int(stop_chunk)
    if stop_chunk < 0:
        raise ValueError("stop_chunk must be >= 0")
    if rows is not None or stop_chunk > 0:
        rows = (np.arange(X.shape[0], dtype=np.int64) if rows is None
                else np.ascontiguousarray(rows, dtype=np.int64))
        if rows.ndim != 1:
            raise ValueError("rows must be 1-d")
        if rows.size and (rows.min() < 0 or rows.max() >= X.shape[0]):
            raise ValueError("rows: index out of range")
    if X.dtype == np.float64:
        return _classify_typed[double](X, w, labels, k, shifted, _threads(n_threads), None,
                                       rows, stop_chunk)
    return _classify_typed[float](X, w, labels, k, shifted, _threads(n_threads), mu, rows,
                                  stop_chunk)


cdef object _classify_typed(const floating[:, ::1] Xv, object w, object labels, Py_ssize_t k,
                            bint shifted, int nthreads, object mu, object rows,
                            Py_ssize_t stop_chunk):
    cdef Py_ssize_t n = Xv.shape[0]
    cdef Py_ssize_t d = Xv.shape[1]
    cdef const double[::1] wv
    cdef const double[::1] muv
    cdef const floating* X
    cdef St s
    cdef int64_t nviol, nund
    cdef const int64_t[::1] rv
    cdef uint8_t[::1] cv
    cdef Py_ssize_t m, lo, hi
    cdef Loop L
    lab_copy = np.array(labels, dtype=np.int32, copy=True)   # the state may not modify it
    cdef int32_t[::1] lab = lab_copy
    if rows is None:
        codes = np.zeros(n, dtype=np.uint8)
    else:
        codes = np.full(rows.shape[0], 3, dtype=np.uint8)    # 3: not reached
    if n == 0 or codes.shape[0] == 0:
        return codes
    if st_alloc(&s, n, d, k) != 0:
        st_free(&s)
        raise MemoryError()
    X = &Xv[0, 0]
    s.nthreads = nthreads
    s.labels = &lab[0]
    if w is not None:
        wv = w
        s.w = &wv[0]
    if floating is float:
        muv = mu
        s.mu = &muv[0]
    try:
        with nogil:
            st_init_scales(&s, X, shifted)
            st_recompute(&s, X)
        if np.asarray(<int64_t[:k]>s.cnt).min() == 0:
            raise ValueError("partition has an empty cluster")
        if rows is None:
            _classify_into(&s, X, 1.0, codes, &nviol, &nund)
            return codes
        rv = rows
        cv = codes
        m = rows.shape[0]
        memset(&L, 0, sizeof(Loop))
        L.kind = L_CLASSIFY_ROWS
        L.s = &s
        L.rfac = 1.0
        lo = 0
        while lo < m:
            hi = m if stop_chunk <= 0 or lo + stop_chunk > m else lo + stop_chunk
            L.rows = &rv[lo]
            L.codes = &cv[lo]
            with nogil:
                _par(&L, X, nthreads, hi - lo, 16)
            if stop_chunk > 0 and np.any(codes[lo:hi] == 1):
                break
            lo = hi
    finally:
        st_free(&s)
    return codes
