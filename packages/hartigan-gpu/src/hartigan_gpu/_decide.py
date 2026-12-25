# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Rigorous transfer decisions in bulk: low-precision screen, exact float64 test.

For a point ``x`` (weight ``w``) in cluster ``a`` the CPU core's transfer test
(``transfer_test`` of ``hartigan/_core.pyx``) moves it to the *allowed*
cluster ``j`` (``cost_hi_j < thr``) of smallest computed cost ``fac_j D_j``
(lowest index on ties), where ``D_j`` is the float64 squared distance; with
no allowed cluster the point stays, *undecided* if some ``cost_lo_j < SH``
(only finite comparisons exclude a cluster: an overflowed or NaN distance,
cost or bound leaves the point undecided).
Here every point is decided in three steps:

1. exactly as the core: ``D_a``, the removal factor and ``SL``, ``SH``,
   ``thr`` (float64, the core's operations);
2. a screen finds a superset of the clusters that can matter: with
   ``psi_j = W_j / (W_j + w_ref)`` (``w_ref``: 1, or the largest weight),
   ``j`` can only be allowed if ``psi_j D_j < T = thr / w`` and only make the
   point undecided if ``psi_j D_j < T_und`` (from ``SH``, the largest error
   radius and insertion-factor error).  The screen evaluates
   ``c_j = psi_j ||x - C_j||^2 = x.W~_j + psi_j ||x||^2 + t_j`` with
   ``W~_j = -2 psi_j C_j`` and ``t_j = psi_j ||C_j||^2`` from operands
   rounded to bfloat16 / TF32 / float32 and float32 accumulation, and keeps
   every ``j`` with ``c^_j <= T' + E``: ``T'`` bounds ``c_j`` for a relevant
   ``j`` (the core's own error model of ``D``), and ``E`` bounds
   ``|c^_j - c_j|``::

       E = (1 + 2^-20) [ |e| RW + |x| RF + gamma |x^| RW + 2^-20 (|x^| RW + q + T_max) ] + A

   (``e = x^ - x``: measured rounding error of the row; ``RW = max |W^_j|``,
   ``RF = max |W^_j - W~_j|`` (measured), ``q = |x|^2``, ``T_max = max t_j``;
   ``gamma = d u_acc / (1 - d u_acc)`` bounds the float32 accumulation in
   any order, ``u_acc = 2^-22`` for tensor cores (their truncating block
   accumulation; Fasi, Higham, Mikaitis & Pranesh 2021) and ``2^-24`` for
   IEEE float32; the ``2^-20`` term covers the float32 norm terms and every
   float64 rounding of the operands; ``A = (d + 4) 2^-123`` the underflow of
   float32 operations, gradual or flushed to zero; derivation: DESIGN.md
   section 3);
3. the candidates' distances are computed exactly (float64, the core's
   order) and the test is evaluated on them, vectorised.

The screen only discards clusters that cannot change the decision, so the
decision is the core's whatever the precision; the precision only changes
how many candidates step 3 evaluates.
"""

from __future__ import annotations

import math

import torch

from ._ops import fmt

PRECISIONS = ("auto", "bf16", "tf32", "fp32")
_U_ACC = {"bf16": 2.0**-22, "tf32": 2.0**-22, "fp32": 2.0**-24}
_P20 = 2.0**-20
_P40 = 1.0 + 2.0**-40
_LAM = 2.0**-1074  # the cost bounds' absolute terms (_state)
_P1000 = 2.0**-1000
_BIG = 1e36  # rows whose float32 screen could overflow are evaluated densely
_PAIRS = 1 << 24  # candidate pairs per exact evaluation


def resolve_precision(precision: str, d: int) -> str:
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}; got {precision!r}")
    if precision == "auto":  # speed only: refined rows vs GEMM throughput (DESIGN.md 3)
        return "bf16" if d <= 256 else ("tf32" if d <= 2048 else "fp32")
    return precision


def _up32(x: torch.Tensor) -> torch.Tensor:
    """The smallest float32 values >= x."""
    y = x.to(torch.float32)
    return torch.where(y.to(torch.float64) < x, torch.nextafter(y, y.new_tensor(math.inf)), y)


class Screen:
    """The screen's column operands for the (frozen) state ``st``, or (``st``
    None) for the centres ``C`` with ``psi = 1`` (nearest-centre assignment).
    Their maxima stay on the device (no host synchronisation).  ``columns``
    False: only what the exact all-cluster kernel needs."""

    def __init__(self, st, prec: str, screen_fn, C=None, columns: bool = True) -> None:
        C = st.C if st is not None else C
        k, d = C.shape
        dev = C.device
        self.prec, self.fn = prec, screen_fn
        ua = _U_ACC[prec]
        self.gamma = d * ua / (1.0 - d * ua)
        self.abse = (d + 4.0) * 2.0**-123  # A: float32 underflow (DESIGN.md section 3)
        if st is not None:
            g = st.rfi < 1.0  # weighted only: clusters whose bounds are void
            psi = st.W / (st.W + st.sc.wmax)
        else:
            g = torch.ones(k, dtype=torch.bool, device=dev)
            psi = torch.ones(k, dtype=torch.float64, device=dev)
        self.good, self.good8 = g, g.to(torch.int8)
        self.nbad = (~g).sum()
        if not columns:
            return
        self.L = -(-d // 32) * 32
        kp = -(-k // 128) * 128
        Wt = (-2.0 * psi)[:, None] * C
        Wh = fmt(Wt, prec)
        self.Wh = torch.zeros(kp, self.L, dtype=Wh.dtype, device=dev)
        self.Wh[:k, :d] = Wh
        Whd = Wh.to(torch.float64)
        norm = torch.linalg.vector_norm
        rf = norm(Whd - Wt, dim=1) + 2.0**-52 * norm(Wt, dim=1)
        t = psi * (C * C).sum(1)
        anyg = g.any()

        def mx(v):  # over the clusters with valid bounds (0 if none)
            return torch.where(anyg, torch.where(g, v, -math.inf).amax(), 0.0)

        self.RF, self.RW = mx(rf), mx(torch.linalg.vector_norm(Whd, dim=1))
        self.T = mx(t) * (1.0 + _P20)
        ex = [mx(psi), mx(st.rho), mx(st.rfi)] if st is not None else [self.T] * 3
        self.psimax, self.rhomax, self.rfmax = ex
        # the smallest psi (1 if none): rows of weight w with w psimin or psimin
        # below 2^-1000 keep every cluster (the factors' absolute error, _candidates)
        self.psimin = torch.where(anyg, torch.where(g, psi, math.inf).amin(), 1.0)
        self.consts = torch.stack([self.RF, self.RW, self.T, *ex, self.psimin])
        self.psi = torch.zeros(kp, dtype=torch.float32, device=dev)
        self.psi[:k] = psi.to(torch.float32)
        self.t = torch.full((kp,), math.inf, dtype=torch.float32, device=dev)
        self.t[:k] = torch.where(g, t.to(torch.float32), math.inf)


def decide(st, scr: Screen, rows, lo: int, ri, rfac: float, need_und: bool, stats=None):
    """The core's ``decide_exact`` for the points ``lo + ri`` (rows ``ri`` of
    the chunk ``rows`` at ``lo``) against the state ``st``: ``(a, to, und,
    delta)`` (own cluster, target, undecided -- ``None`` without
    ``need_und`` --, and the change of the SSE of a transfer, ``cost - fa
    D_a``: the core's ``delta``)."""
    ops, mu = st.ops, st.data.mu
    if hasattr(ops, "decide"):  # fused kernels (they always count)
        if stats is None:
            stats = {"rows": 0, "pairs": torch.zeros((), dtype=torch.int64, device=rows.device)}
        to, und, delta = ops.decide(st, scr, rows, lo, ri, rfac, need_und, stats)
        return st.labels[lo + ri].long(), to.long(), und, delta
    m = ri.numel()
    a = st.labels[lo + ri].long()
    w = None if not st.weighted else st.data.w[lo + ri]
    fa, rfa = st.removal(a, w)
    af = st.fac_abs(w)
    da = ops.sqdist(rows, mu, ri, st.C, a)
    ra = st.rho[a]
    SL = st.cost_lo(fa, rfa, af, da, ra)
    SH = st.cost_hi(fa, rfa, af, da, ra)
    thr = SL * rfac
    act = torch.nonzero(fa != 0.0).squeeze(1)
    to = a.clone()
    und = torch.zeros(m, dtype=torch.bool, device=a.device)
    delta = torch.zeros(m, dtype=torch.float64, device=a.device)
    if act.numel() == 0:
        return a, to, und, delta
    R, j = _candidates(st, scr, rows, ri[act], a[act], None if w is None else w[act],
                       thr[act], SH[act], need_und)  # fmt: skip
    R = act[R]
    if stats is not None:
        stats["rows"] += m
        stats["pairs"] += R.numel()
    # step 3: the exact test on the candidates (in pieces of _PAIRS pairs)
    best = torch.full((m,), math.inf, dtype=torch.float64, device=a.device)
    keep = []
    for p0 in range(0, R.numel(), _PAIRS):
        Rp, jp = R[p0 : p0 + _PAIRS], j[p0 : p0 + _PAIRS]
        D = ops.sqdist(rows, mu, ri[Rp], st.C, jp)
        fac = st.insertion(jp, None if w is None else w[Rp])
        afp = 0.0 if w is None else af[Rp]
        rf, rj = st.rfi[jp], st.rho[jp]
        bound = st.abandon(jp, fac, afp, SH[Rp])
        ok = D < bound
        allowed = ok & (st.cost_hi(fac, rf, afp, D, rj) < thr[Rp]) & (thr[Rp] < math.inf)
        cost = fac * D
        best.scatter_reduce_(0, Rp[allowed], cost[allowed], "amin")
        keep.append((Rp[allowed], jp[allowed], cost[allowed]))
        if need_und:
            # excluded only by a finite comparison (the core's transfer_test):
            # D reaching a finite bound, or cost_lo >= SH with D and SH finite
            sh = SH[Rp]
            excl = ((D >= bound) & (bound < math.inf)) | (
                (D < math.inf) & (sh < math.inf) & (st.cost_lo(fac, rf, afp, D, rj) >= sh)
            )
            und[Rp[~excl]] = True
    if keep:  # the allowed candidate of smallest cost, lowest index on ties
        Ra, ja, ca = (torch.cat(v) for v in zip(*keep, strict=True))
        win = ca == best[Ra]
        jb = torch.full((m,), st.k, dtype=torch.int64, device=a.device)
        jb.scatter_reduce_(0, Ra[win], ja[win], "amin")
        to = torch.where(jb < st.k, jb, a)
        delta = torch.where(to != a, best - fa * da, 0.0)
    if need_und:
        # clusters with void bounds (rfi = inf) are never allowed and leave
        # every point undecided (cost_lo = 0 < SH: SH >= 2^-1074, cost_hi's
        # absolute term); SH = inf (or NaN): every cluster does
        bad = (scr.nbad - (~scr.good[a]).long()) > 0
        extra = ~(SH < math.inf) | bad
        und |= extra & (fa != 0.0)
        und &= to == a
    return a, to, und if need_und else None, delta


def _bound(scr: Screen, q, en, xhn):
    """The error bound ``E`` of the screen of rows with ``q = |x|^2``,
    ``en = |x^ - x|``, ``xhn = |x^|``."""
    return (1.0 + _P20) * (en * scr.RW + torch.sqrt(q) * scr.RF + scr.gamma * xhn * scr.RW
                           + _P20 * (xhn * scr.RW + q + scr.T)) + scr.abse  # fmt: skip


def _candidates(st, scr: Screen, rows, ri, a, w, thr, SH, need_und):
    """Step 2: pairs ``(r, j)`` (``r`` indexes ``ri``) containing every
    cluster that can be allowed (and, with ``need_und``, every one that can
    leave the point undecided)."""
    sc = st.sc
    wv = 1.0 if w is None else w
    # thr = inf (or NaN) allows nothing (decide: thr < inf): only Tu counts
    T = torch.where(thr < math.inf, thr / wv * _P40, 0.0)
    if need_und:
        Tu = torch.sqrt(scr.psimax) * scr.rhomax
        Tu = Tu + torch.sqrt((SH + 4.0 * _LAM) / (wv * (1.0 - scr.rfmax)))
        # the cost bounds' absolute terms, an underflowed quotient (DESIGN.md 3)
        Tu = Tu + 2.0**-535
        Tu = (Tu / sc.glo) ** 2 * (1.0 + 2.0**-30) + scr.psimax * sc.tiny
        T = torch.where(torch.isfinite(SH), torch.maximum(T, Tu), T)
    xp, q, en, xhn = st.ops.operands(rows, st.data.mu, ri, scr.L, scr.prec)
    thrS = ((T + sc.tiny) * sc.ghi2 * _P40 + _bound(scr, q, en, xhn)) * _P40
    thr32 = _up32(thrS)
    r, j = scr.fn(xp, scr.Wh, q.to(torch.float32), scr.psi, scr.t, thr32, a.to(torch.int32),
                  scr.prec)  # fmt: skip
    # a float32 threshold inf (or NaN) proves nothing, and inf passes the
    # padding columns j >= k (t = inf): such rows take every cluster
    dense = ~(xhn * scr.RW + q + scr.T < _BIG) | ~(thr32 < math.inf)
    if need_und and w is not None:  # factors near their absolute error: w psimin
        dense |= ~(torch.clamp_max(w, 1.0) * scr.psimin >= _P1000)  # or psimin < 2^-1000
    dense = torch.nonzero(dense).squeeze(1)
    keep = j < st.k  # never a padding column
    if dense.numel():  # magnitudes beyond the float32 screen, ...: every cluster
        keep &= ~torch.isin(r, dense)
        rd = dense.repeat_interleave(st.k)
        jd = torch.arange(st.k, device=a.device).repeat(dense.numel())
        sel = jd != a[rd]
        return torch.cat([r[keep], rd[sel]]), torch.cat([j[keep], jd[sel]])
    return r[keep], j[keep]


def classify_rows(X, w, labels, k: int, shifted: bool, mu, opts):
    """``hartigan``'s core ``hartigan_classify(X, w, labels, k, shifted, .,
    mu)`` on the device, bit for bit: the code of every row (uint8: 0
    certainly stays, 1 certainly improvable, 2 undecided) from
    :func:`decide` against the partition's statistics, as in a certificate
    of the search."""
    import numpy as np

    from ._data import DeviceData
    from ._hogwild import _block_rows, _kernels
    from ._state import State

    d = X.shape[1]
    dev = torch.device(opts["device"])
    ops, kname = _kernels(dev, opts["kernels"])
    prec = resolve_precision(opts["precision"], d)
    data = DeviceData(X, w, mu if X.dtype == np.float32 else None, dev, opts["storage"],
                      opts["placement"], opts.get("chunk_rows"))  # fmt: skip
    budget = opts.get("block_bytes") or (256 << 20 if dev.type != "cuda" else 1 << 30)
    blk = _block_rows(d, k, kname, budget)
    st = State(data, labels, k, shifted, ops, blk)
    scr = Screen(st, prec, ops.screen, columns=k > getattr(ops, "SMALL_K", 0))
    out = torch.empty(data.n, dtype=torch.uint8, device=dev)
    for lo, hi, rows in data.chunks():
        for b0 in range(0, hi - lo, blk):
            ri = torch.arange(b0, min(b0 + blk, hi - lo), device=dev)
            a, to, und, _ = decide(st, scr, rows, lo, ri, 1.0, True)
            out[lo + ri] = torch.where(to != a, 1, torch.where(und, 2, 0)).to(torch.uint8)
    return out.cpu().numpy()


def classify(st, scr: Screen, rfac: float, block_rows: int, stats=None):
    """The core's ``classify``: ``(n_violations, n_undecided, undecided)``
    over all points (``undecided``: their indices, increasing)."""
    dev = st.labels.device
    nv = torch.zeros((), dtype=torch.int64, device=dev)
    nu = torch.zeros((), dtype=torch.int64, device=dev)
    und_idx = []
    for lo, hi, rows in st.data.chunks():
        for b0 in range(0, hi - lo, block_rows):
            ri = torch.arange(b0, min(b0 + block_rows, hi - lo), device=dev)
            a, to, und, _ = decide(st, scr, rows, lo, ri, rfac, True, stats)
            nv += (to != a).sum()
            nu += und.sum()
            und_idx.append(lo + ri[und])
    return int(nv), int(nu), torch.cat(und_idx).cpu().numpy()
