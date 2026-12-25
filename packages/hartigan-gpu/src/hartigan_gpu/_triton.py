# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Triton kernels: the functions of :mod:`hartigan_gpu._ops`, fused.

The exact kernels (:func:`sqdist`, :func:`scan`, :func:`chunk_sums`) run in
float64 with ``enable_fp_fusion=False`` (no contraction into fused
multiply-adds), so every operation is the binary64 operation of the CPU core
in the core's order: their results are bitwise identical to ``_ops`` (tested
on the GPU and in Triton's CPU interpreter).

:func:`screen` is the fused low-precision screen: tiles of ``xh . Wh^T``
(tensor cores, float32 accumulation) get the norm terms added and are
compared with the per-row threshold in registers; only the hits are written
(per register position a hit count and the last hit, compacted per row at
the end).  Rows whose hits collided on a register position or exceed ``cap``
go through the dense screen of ``_ops`` (origin of the tiling:
PROVENANCE.md).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.compiler.errors import CompilationError
from triton.runtime.errors import OutOfResources

from . import _ops
from ._ops import SSE_CHUNK

try:  # Triton >= 3.3; older versions raise RuntimeError, which is not caught
    from triton.runtime.errors import PTXASError
except ImportError:  # pragma: no cover
    _CFG_ERRORS: tuple = (OutOfResources, CompilationError)
else:
    _CFG_ERRORS = (OutOfResources, CompilationError, PTXASError)

_EXACT = {"enable_fp_fusion": False}


# ---------------------------------------------------------------------------
# exact kernels
# ---------------------------------------------------------------------------
@triton.jit
def _lane(acc, lane, l: tl.constexpr):
    # lane l of acc (one non-zero term: the sum is exact)
    return tl.sum(tl.where(lane[None, :] == l, acc, 0.0), axis=1)


@triton.jit(do_not_specialize=["P"])
def _sqdist_kernel(X, MU, C, RI, CI, OUT, P, d, sx, sc,
                   HAS_MU: tl.constexpr, HAS_RI: tl.constexpr, BP: tl.constexpr):
    p = tl.program_id(0) * BP + tl.arange(0, BP)
    pm = p < P
    if HAS_RI:
        ri = tl.load(RI + p, mask=pm, other=0).to(tl.int64)
    else:
        ri = tl.where(pm, p, 0).to(tl.int64)
    ci = tl.load(CI + p, mask=pm, other=0).to(tl.int64)
    xrow = X + ri * sx
    crow = C + ci * sc
    lane = tl.arange(0, 16)
    total = tl.zeros([BP], dtype=tl.float64)
    for j0 in range(0, d, 128):
        end = tl.minimum(j0 + 128, d)
        m16 = j0 + (end - j0) // 16 * 16
        acc = tl.zeros([BP, 16], dtype=tl.float64)
        for g in range(j0, m16, 16):
            q = g + lane
            x = tl.load(xrow[:, None] + q[None, :]).to(tl.float64)
            if HAS_MU:
                x = x - tl.load(MU + q)[None, :]
            t = x - tl.load(crow[:, None] + q[None, :])
            acc = acc + t * t
        tail = tl.zeros([BP], dtype=tl.float64)
        for q in range(m16, end):
            x = tl.load(xrow + q).to(tl.float64)
            if HAS_MU:
                x = x - tl.load(MU + q)
            t = x - tl.load(crow + q)
            tail = tail + t * t
        a0 = _lane(acc, lane, 0) + _lane(acc, lane, 8)
        a1 = _lane(acc, lane, 1) + _lane(acc, lane, 9)
        a2 = _lane(acc, lane, 2) + _lane(acc, lane, 10)
        a3 = _lane(acc, lane, 3) + _lane(acc, lane, 11)
        a4 = _lane(acc, lane, 4) + _lane(acc, lane, 12)
        a5 = _lane(acc, lane, 5) + _lane(acc, lane, 13)
        a6 = _lane(acc, lane, 6) + _lane(acc, lane, 14)
        a7 = _lane(acc, lane, 7) + _lane(acc, lane, 15)
        total = total + ((((a0 + a4) + (a2 + a6)) + ((a1 + a5) + (a3 + a7))) + tail)
    tl.store(OUT + p, total, mask=pm)


def sqdist(rows, mu, ri, C, ci):
    P = ci.numel()
    out = torch.empty(P, dtype=torch.float64, device=C.device)
    if P == 0:
        return out
    BP = 32
    _sqdist_kernel[(triton.cdiv(P, BP),)](
        rows, mu if mu is not None else C, C, ri if ri is not None else ci, ci, out, P,
        rows.shape[1], rows.stride(0), C.stride(0),
        HAS_MU=mu is not None, HAS_RI=ri is not None, BP=BP, num_warps=4, **_EXACT)
    return out


@triton.jit
def _event(X, MU, WT, EV_ROW, EV_NEG, e, e1, q, qm, mu, sx,
           HAS_MU: tl.constexpr, HAS_W: tl.constexpr, HAS_NEG: tl.constexpr):
    """The value ``w x`` (negated for a removal) of event ``e``, and whether
    ``e`` is an event of the segment (``e < e1``)."""
    ok = e < e1
    r = tl.load(EV_ROW + e, mask=ok, other=0).to(tl.int64)
    v = tl.load(X + r * sx + q, mask=qm & ok, other=0).to(tl.float64)
    if HAS_MU:
        v = v - mu
    if HAS_W:
        v = tl.load(WT + r, mask=ok, other=1.0) * v
    if HAS_NEG:
        v = tl.where(tl.load(EV_NEG + e, mask=ok, other=0) != 0, -v, v)
    return v, ok


@triton.jit
def _two_sum(hi, lo, v, ok):
    s = hi + v
    bb = s - hi
    nlo = lo + ((hi - (s - bb)) + (v - bb))
    return tl.where(ok, s, hi), tl.where(ok, nlo, lo)


@triton.jit
def _scan_kernel(X, MU, WT, EV_ROW, EV_NEG, SEG_PTR, SEG_CL, S, SLO, dd, sx, ss,
                 HAS_MU: tl.constexpr, HAS_W: tl.constexpr, HAS_NEG: tl.constexpr,
                 BD: tl.constexpr):
    sid = tl.program_id(0)
    q = tl.program_id(1) * BD + tl.arange(0, BD)
    qm = q < dd
    c = tl.load(SEG_CL + sid).to(tl.int64)
    e0 = tl.load(SEG_PTR + sid)
    e1 = tl.load(SEG_PTR + sid + 1)
    hi = tl.load(S + c * ss + q, mask=qm, other=0.0)
    lo = tl.load(SLO + c * ss + q, mask=qm, other=0.0)
    mu = tl.zeros([BD], dtype=tl.float64)
    if HAS_MU:
        mu = tl.load(MU + q, mask=qm, other=0.0)
    # four events per step: their loads are independent of the TwoSum chain
    for e in range(e0, e1, 4):
        v0, k0 = _event(X, MU, WT, EV_ROW, EV_NEG, e, e1, q, qm, mu, sx, HAS_MU, HAS_W, HAS_NEG)
        v1, k1 = _event(X, MU, WT, EV_ROW, EV_NEG, e + 1, e1, q, qm, mu, sx, HAS_MU, HAS_W,
                        HAS_NEG)
        v2, k2 = _event(X, MU, WT, EV_ROW, EV_NEG, e + 2, e1, q, qm, mu, sx, HAS_MU, HAS_W,
                        HAS_NEG)
        v3, k3 = _event(X, MU, WT, EV_ROW, EV_NEG, e + 3, e1, q, qm, mu, sx, HAS_MU, HAS_W,
                        HAS_NEG)
        hi, lo = _two_sum(hi, lo, v0, k0)
        hi, lo = _two_sum(hi, lo, v1, k1)
        hi, lo = _two_sum(hi, lo, v2, k2)
        hi, lo = _two_sum(hi, lo, v3, k3)
    tl.store(S + c * ss + q, hi, mask=qm)
    tl.store(SLO + c * ss + q, lo, mask=qm)


def scan(rows, mu, wts, ev_row, ev_neg, seg_ptr, seg_cl, S, Slo):
    nseg = seg_cl.numel()
    if nseg == 0:
        return
    dd = rows.shape[1]
    BD = 16 if nseg * dd < (1 << 16) else min(128, triton.next_power_of_2(dd))
    _scan_kernel[(nseg, triton.cdiv(dd, BD))](
        rows, mu if mu is not None else S, wts if wts is not None else S, ev_row,
        ev_neg if ev_neg is not None else ev_row, seg_ptr, seg_cl, S, Slo, dd,
        rows.stride(0), S.stride(0), HAS_MU=mu is not None, HAS_W=wts is not None,
        HAS_NEG=ev_neg is not None, BD=BD, num_warps=max(1, BD // 32), **_EXACT)


@triton.jit(do_not_specialize=["n", "nch"])
def _chunk_sum_kernel(V, OUT, n, nch, CH: tl.constexpr, BC: tl.constexpr):
    c = tl.program_id(0) * BC + tl.arange(0, BC)
    cm = c < nch
    base = c.to(tl.int64) * CH
    acc = tl.zeros([BC], dtype=tl.float64)
    for i in range(0, CH):
        idx = base + i
        acc = acc + tl.load(V + idx, mask=cm & (idx < n), other=0.0)
    tl.store(OUT + c, acc, mask=cm)


def chunk_sums(vals):
    n = vals.numel()
    nch = -(-n // SSE_CHUNK)
    out = torch.empty(nch, dtype=torch.float64, device=vals.device)
    BC = 64
    _chunk_sum_kernel[(triton.cdiv(nch, BC),)](vals, out, n, nch, CH=SSE_CHUNK, BC=BC,
                                               num_warps=2, **_EXACT)
    return out


# ---------------------------------------------------------------------------
# screen operands
# ---------------------------------------------------------------------------
@triton.jit
def _row_operands(xrow, MU, XP, r, rm, d, L: tl.constexpr, HAS_MU: tl.constexpr,
                  PREC: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr):
    """Stores the rows ``xrow`` rounded to the screen format at ``XP + r``;
    returns ``q = |x|^2``, ``|x^ - x|^2``, ``|x^|^2`` (any order)."""
    q = tl.zeros([BM], dtype=tl.float64)
    en = tl.zeros([BM], dtype=tl.float64)
    xh2 = tl.zeros([BM], dtype=tl.float64)
    for c0 in range(0, L, BD):
        c = c0 + tl.arange(0, BD)
        cm = c < d
        x = tl.load(xrow[:, None] + c[None, :], mask=rm[:, None] & cm[None, :], other=0)
        x = x.to(tl.float64)
        if HAS_MU:
            x = x - tl.load(MU + c, mask=cm, other=0.0)[None, :]
        x32 = x.to(tl.float32)
        if PREC == "bf16":
            xh = x32.to(tl.bfloat16)
        elif PREC == "tf32":
            b = x32.to(tl.int32, bitcast=True)
            b = (b + (0xFFF + ((b >> 13) & 1))) & -0x2000
            xh = b.to(tl.float32, bitcast=True)
        else:
            xh = x32
        tl.store(XP + r[:, None].to(tl.int64) * L + c[None, :], xh, mask=rm[:, None])
        xhd = xh.to(tl.float64)
        e = xhd - x
        q += tl.sum(x * x, axis=1)
        en += tl.sum(e * e, axis=1)
        xh2 += tl.sum(xhd * xhd, axis=1)
    return q, en, xh2


@triton.jit(do_not_specialize=["m"])
def _operands_kernel(X, RI, MU, XP, Q, EN, XHN, m, d, sx, L: tl.constexpr,
                     HAS_MU: tl.constexpr, PREC: tl.constexpr, BM: tl.constexpr,
                     BD: tl.constexpr):
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    rm = r < m
    ri = tl.load(RI + r, mask=rm, other=0).to(tl.int64)
    q, en, xh2 = _row_operands(X + ri * sx, MU, XP, r, rm, d, L, HAS_MU, PREC, BM, BD)
    tl.store(Q + r, q, mask=rm)
    tl.store(EN + r, tl.sqrt(en), mask=rm)
    tl.store(XHN + r, tl.sqrt(xh2), mask=rm)


_FMT = {"bf16": torch.bfloat16, "tf32": torch.float32, "fp32": torch.float32}


def operands(rows, mu, ri, L, prec):
    m = ri.numel()
    dev = rows.device
    xp = torch.empty((m, L), dtype=_FMT[prec], device=dev)
    q, en, xhn = (torch.empty(m, dtype=torch.float64, device=dev) for _ in range(3))
    if m:
        BM, BD = 32, 64 if L % 64 == 0 else 32
        _operands_kernel[(triton.cdiv(m, BM),)](
            rows, ri, mu if mu is not None else q, xp, q, en, xhn, m, rows.shape[1],
            rows.stride(0), L=L, HAS_MU=mu is not None, PREC=prec, BM=BM, BD=BD, num_warps=4)
    return xp, q, en, xhn


# ---------------------------------------------------------------------------
# fused screen
# ---------------------------------------------------------------------------
@triton.jit
def _mm(x, w, acc, PREC: tl.constexpr):
    if PREC == "bf16":
        acc = tl.dot(x, tl.trans(w), acc)
    elif PREC == "tf32":
        acc = tl.dot(x, tl.trans(w), acc, input_precision="tf32")
    else:
        acc = tl.dot(x, tl.trans(w), acc, input_precision="ieee")
    return acc


@triton.jit
def _xt(xp, i: tl.constexpr, NK: tl.constexpr, BK: tl.constexpr, dummy):
    v = dummy
    if NK > i:
        v = tl.load(xp + i * BK)
    return v


@triton.jit
def _dot(x0, x1, x2, x3, x4, x5, x6, x7, xp, wp, L, BM: tl.constexpr, BN: tl.constexpr,
         BK: tl.constexpr, NK: tl.constexpr, PREC: tl.constexpr):
    """One tile of xh . Wh^T: rows resident in x0..x{NK-1}, or streamed (NK = 0)."""
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    if NK == 0:
        for k0 in range(0, L, BK):
            acc = _mm(tl.load(xp + k0), tl.load(wp + k0), acc, PREC)
    else:
        acc = _mm(x0, tl.load(wp), acc, PREC)
        if NK > 1:
            acc = _mm(x1, tl.load(wp + BK), acc, PREC)
        if NK > 2:
            acc = _mm(x2, tl.load(wp + 2 * BK), acc, PREC)
        if NK > 3:
            acc = _mm(x3, tl.load(wp + 3 * BK), acc, PREC)
        if NK > 4:
            acc = _mm(x4, tl.load(wp + 4 * BK), acc, PREC)
        if NK > 5:
            acc = _mm(x5, tl.load(wp + 5 * BK), acc, PREC)
        if NK > 6:
            acc = _mm(x6, tl.load(wp + 6 * BK), acc, PREC)
        if NK > 7:
            acc = _mm(x7, tl.load(wp + 7 * BK), acc, PREC)
    return acc


@triton.jit(do_not_specialize=["m", "kp"])
def _screen_kernel(X, W, Q, PSI, TT, THR, OWN, CNT, OVF, CJ, m, kp, L: tl.constexpr,
                   CAP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                   NK: tl.constexpr, PREC: tl.constexpr, ARGMIN: tl.constexpr):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rmask = rm < m
    rows = tl.where(rmask, rm, 0).to(tl.int64)
    xp = X + rows[:, None] * L + tl.arange(0, BK)[None, :]
    q = tl.load(Q + rows)[:, None]
    thr = tl.where(rmask, tl.load(THR + rows), float("-inf"))[:, None]
    own = tl.load(OWN + rows)[:, None]
    dummy = tl.zeros([BM, BK], dtype=X.dtype.element_ty)
    x0 = _xt(xp, 0, NK, BK, dummy)
    x1 = _xt(xp, 1, NK, BK, dummy)
    x2 = _xt(xp, 2, NK, BK, dummy)
    x3 = _xt(xp, 3, NK, BK, dummy)
    x4 = _xt(xp, 4, NK, BK, dummy)
    x5 = _xt(xp, 5, NK, BK, dummy)
    x6 = _xt(xp, 6, NK, BK, dummy)
    x7 = _xt(xp, 7, NK, BK, dummy)
    cols = tl.arange(0, BN)
    cnt = tl.zeros([BM, BN], tl.int32)
    last = tl.zeros([BM, BN], tl.int32)
    best = tl.full([BM], float("inf"), tl.float32)
    arg = tl.zeros([BM], tl.int32)
    for n0 in range(0, kp, BN):
        c = n0 + cols
        wp = W + c[:, None].to(tl.int64) * L + tl.arange(0, BK)[None, :]
        acc = _dot(x0, x1, x2, x3, x4, x5, x6, x7, xp, wp, L, BM, BN, BK, NK, PREC)
        v = acc + (q * tl.load(PSI + c)[None, :] + tl.load(TT + c)[None, :])
        if ARGMIN:  # the smallest value of the row (any column on ties)
            vm = tl.min(v, axis=1)
            vj = tl.argmin(v, axis=1)
            upd = vm < best
            best = tl.where(upd, vm, best)
            arg = tl.where(upd, n0 + vj, arg)
        else:
            hit = (v <= thr) & (c[None, :] != own)
            cnt += hit.to(tl.int32)
            last = tl.where(hit, n0, last)
    if ARGMIN:
        tl.store(CJ + rm.to(tl.int64) * CAP, arg, mask=rmask)
    else:
        # compaction: a row's hits are valid if no register position was hit twice
        has = cnt > 0
        tot = tl.sum(cnt, axis=1)
        slot = tl.cumsum(has.to(tl.int32), axis=1) - 1
        ok = has & (slot < CAP) & rmask[:, None]
        tl.store(CJ + rm[:, None].to(tl.int64) * CAP + slot, last + cols[None, :], mask=ok)
        tl.store(CNT + rm, tot, mask=rmask)
        tl.store(OVF + rm, ((tl.max(cnt, axis=1) > 1) | (tot > CAP)).to(tl.int8), mask=rmask)


# (BM, BN, warps, stages); the operands' padding (L: multiple of 32, kp:
# multiple of 128) fits every entry.  On CUDA, the first launch of a shape
# with m * kp * L >= _TUNE_WORK times every entry (_tune) and the fastest is
# kept for that shape for the rest of the process; other launches use the
# first entry the device can compile and run (_first_usable; devices with
# less shared memory per block than an A100, such as the L40S and the RTX /
# RTX A-series cards, cannot run every entry).  Speed only: every entry finds
# the same hits.
_CFGS = ((64, 64, 4, 2), (128, 64, 4, 2), (128, 128, 8, 2), (64, 128, 4, 2), (32, 64, 4, 2))
_TUNE_WORK = 1 << 31
_TUNED: dict = {}  # shape key -> timed configuration
_USABLE: dict = {}  # shape key -> first usable configuration (untimed launches)


def _run_screen(xh, Wh, q, psi, t, thr, own, prec, cap, argmin):
    """One launch of the fused screen (configuration tuned per shape):
    ``(cnt, ovf, cj)``, or with ``argmin`` the nearest columns in ``cj[:, 0]``."""
    m, L = xh.shape
    kp = Wh.shape[0]
    dev = xh.device
    cnt = torch.empty(m, dtype=torch.int32, device=dev)
    ovf = torch.empty(m, dtype=torch.int8, device=dev)
    cj = torch.empty((m, cap), dtype=torch.int32, device=dev)
    bk = 64 if L % 64 == 0 else 32

    def launch(cfg):
        BM, BN, nw, ns = cfg
        nk = L // bk if L <= 8 * bk and BM * L * xh.element_size() <= 65536 else 0
        _screen_kernel[(triton.cdiv(m, BM),)](
            xh, Wh, q, psi, t, thr, own, cnt, ovf, cj, m, kp, L=L, CAP=cap, BM=BM, BN=BN,
            BK=bk, NK=nk, PREC=prec, ARGMIN=argmin, num_warps=nw, num_stages=ns)

    key = (str(dev), kp, L, xh.dtype, Wh.dtype, prec, argmin)
    cfg = _TUNED.get(key) or _USABLE.get(key)
    if cfg is None:
        if m * kp * L >= _TUNE_WORK and dev.type == "cuda":
            cfg = _TUNED[key] = _tune(launch)
        else:  # launches the first usable configuration: done
            _USABLE[key] = _first_usable(launch)
            return cnt, ovf, cj
    launch(cfg)
    return cnt, ovf, cj


def screen(xh, Wh, q, psi, t, thr, own, prec, cap=16):
    """The candidate pairs of :func:`hartigan_gpu._ops.screen`, from a fused
    kernel (low-precision tiles of ``xh . Wh^T`` with float32 accumulation,
    compared in registers; per row at most ``cap`` hits are written, rows
    beyond that go through the dense screen)."""
    kp = Wh.shape[0]
    dev = xh.device
    cnt, ovf, cj = _run_screen(xh, Wh, q, psi, t, thr, own, prec, cap, False)
    ok = ovf == 0
    sel = (torch.arange(cap, device=dev)[None, :] < cnt[:, None]) & ok[:, None]
    r, s = torch.nonzero(sel, as_tuple=True)
    j = cj[r, s].long()
    rs, js = [r], [j]
    over = torch.nonzero(~ok).squeeze(1)
    step = max(1, (1 << 25) // kp)  # dense float64 blocks of <= 256 MiB
    for o in torch.split(over, step):
        r2, j2 = _ops.screen(xh[o], Wh, q[o], psi, t, thr[o], own[o], prec)
        rs.append(o[r2])
        js.append(j2)
    return torch.cat(rs), torch.cat(js)


def nearest(xh, Wh, q, psi, t, prec):
    """:func:`hartigan_gpu._ops.nearest` from the fused screen kernel."""
    own = torch.empty(xh.shape[0], dtype=torch.int32, device=xh.device)
    return _run_screen(xh, Wh, q, psi, t, q, own, prec, 1, True)[2][:, 0].long()


def screen_tiles(Wh, prec) -> str:
    """The tile configuration of the transfer screens with the column operands
    ``Wh`` (for ``fit_info_["gpu"]``): timed if a launch was large enough."""

    def match(table):
        for key, cfg in table.items():
            dev, kp, L, _, wdt, p, argmin = key
            if (dev, kp, L, wdt, p, argmin) == (str(Wh.device), *Wh.shape, Wh.dtype, prec, False):
                return cfg
        return None

    timed = match(_TUNED)
    BM, BN, nw, ns = timed or match(_USABLE) or _CFGS[0]
    return f"BM={BM}, BN={BN}, num_warps={nw}, num_stages={ns}" + (" (timed)" if timed else "")


def _first_usable(launch):
    """Launches the first configuration the device can compile and run and
    returns it.  A configuration that does not fit the device (shared memory,
    registers) fails before the kernel runs and is skipped; any other error
    propagates, and so does the last one if no configuration fits."""
    for i, cfg in enumerate(_CFGS):
        try:
            launch(cfg)
        except _CFG_ERRORS:
            if i == len(_CFGS) - 1:
                raise
            continue
        return cfg


def _tune(launch):
    """The fastest configuration (timed once per problem shape).  A
    configuration the device cannot compile or run is skipped; any other
    error propagates, and so does the last one if no configuration fits."""
    best, bt, err = None, float("inf"), None
    for cfg in _CFGS:
        try:
            launch(cfg)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            launch(cfg)
            e1.record()
            torch.cuda.synchronize()
            t = e0.elapsed_time(e1)
        except _CFG_ERRORS as e:
            err = e
            continue
        if t < bt:
            best, bt = cfg, t
    if best is None:
        raise err
    return best


# ---------------------------------------------------------------------------
# fused decisions: _decide.decide in two kernels around the screen (or one)
# ---------------------------------------------------------------------------
SMALL_K = 32  # k <= SMALL_K: every cluster exactly, in one kernel, no screen
_CAP = 16


@triton.jit
def _tile_dist(X, MU, sx, ri, C, j, d, sc, BM: tl.constexpr, JB: tl.constexpr,
               HAS_MU: tl.constexpr):
    """``D[r, s] = ||x[ri[r]] - C[j[r, s]]||^2`` (``HKC_SQDIST_BODY``)."""
    lane = tl.arange(0, 16)
    xrow = X + ri * sx
    crow = C + j.to(tl.int64) * sc
    total = tl.zeros([BM, JB], dtype=tl.float64)
    for j0 in range(0, d, 128):
        end = tl.minimum(j0 + 128, d)
        m16 = j0 + (end - j0) // 16 * 16
        acc = tl.zeros([BM, JB, 16], dtype=tl.float64)
        for g in range(j0, m16, 16):
            q = g + lane
            x = tl.load(xrow[:, None] + q[None, :]).to(tl.float64)
            if HAS_MU:
                x = x - tl.load(MU + q)[None, :]
            t = x[:, None, :] - tl.load(crow[:, :, None] + q[None, None, :])
            acc = acc + t * t
        tail = tl.zeros([BM, JB], dtype=tl.float64)
        for q in range(m16, end):
            x = tl.load(xrow + q).to(tl.float64)
            if HAS_MU:
                x = x - tl.load(MU + q)
            t = x[:, None] - tl.load(crow + q)
            tail = tail + t * t
        # the core's fold of the lanes: l + (l + 8), then ((0+4)+(2+6)) + ((1+5)+(3+7))
        s = tl.sum(tl.reshape(acc, [BM, JB, 2, 8]), axis=2)
        s = tl.sum(tl.reshape(s, [BM, JB, 2, 4]), axis=2)
        s = tl.sum(tl.reshape(s, [BM, JB, 2, 2]), axis=2)
        total = total + (tl.sum(s, axis=2) + tail)
    return total


# Float64 ``/`` and ``tl.sqrt`` are IEEE (correctly rounded; tested).
# float64 constants (State.consts; a literal in a kernel would be float32):
# 0 g_lo, 1 g_hi, 2 tiny, 3 1 + 4u, 4 16u, 5 u, 6 mu2n wmax + 2^-1074, 7 kAbandon,
# 8 rfac, 9 1 + 2^-40, 10 1 + 2^-20, 11 2^-20, 12 gamma, 13 g_hi^2, 14 _BIG,
# 15 1 + 2^-30, 16 1 + 2^-22, 17 2^-140, 18 A (Screen.abse), 19 2^-535 (see _decide),
# 20 2^-1074, 21 2^-1072, 22 2^-1071 (the cost bounds' absolute terms), 23 2^-1000
@triton.jit
def _k(K, i: tl.constexpr):
    return tl.load(K + i)


@triton.jit
def _weights(WT, ri, BM: tl.constexpr, HAS_W: tl.constexpr):
    if HAS_W:  # noqa: SIM108 (constexpr branch)
        w = tl.load(WT + ri)
    else:
        w = tl.full([BM], 1.0, tl.float64)
    return w


@triton.jit
def _cost_lo(f, rf, af, D, r, K):
    v = D - _k(K, 2)
    s = tl.sqrt(tl.where(v < 0.0, 0.0, v)) * _k(K, 0) - r
    sq = s * s - _k(K, 20)
    sq = tl.where((s > 0.0) & (sq > 0.0), sq, 0.0)
    c = f * (1.0 - rf) - af
    c2 = c * sq - _k(K, 20)
    return tl.where((rf < 1.0) & (c > 0.0) & (c2 > 0.0), c2, 0.0)


@triton.jit
def _cost_hi(f, rf, af, D, r, K):
    s = tl.sqrt(D + _k(K, 2)) * _k(K, 1) + r * _k(K, 3)
    return (f * (1.0 + rf) + af) * (s * s) + _k(K, 20)


@triton.jit
def _own(a, w, CNTC, W, RHO, Da, K, HAS_W: tl.constexpr):
    """Removal factor, ``SH`` and ``thr`` of the rows (``State.removal``)."""
    Wa = tl.load(W + a)
    rem = Wa - w
    fa = tl.where(tl.load(CNTC + a) > 1, tl.where(rem > 0.0, w * (Wa / rem), float("inf")), 0.0)
    if HAS_W:
        dW = _k(K, 5) * Wa + _k(K, 6)
        rfa = tl.where(rem > 4.0 * dW, _k(K, 4) + 2.0 * dW / rem, float("inf"))
        af = _k(K, 20) * (2.0 + w)
    else:
        rfa = tl.zeros_like(Wa) + _k(K, 4)
        af = tl.zeros_like(Wa)
    ra = tl.load(RHO + a)
    SH = _cost_hi(fa, rfa, af, Da, ra, K)
    return fa, SH, _cost_lo(fa, rfa, af, Da, ra, K) * _k(K, 8)


@triton.jit
def _consider(D, j, valid, w, SH, thr, best, bj, und, k, W, RHO, RFI, INS1, ABQ, ABC, K,
              HAS_W: tl.constexpr, NEED_UND: tl.constexpr):
    """The exact test of the candidates ``j`` (``decide``, step 3), merged
    into the running (smallest cost, lowest index) and ``und``."""
    rf = tl.load(RFI + j)
    rj = tl.load(RHO + j)
    abc = tl.load(ABC + j)
    if HAS_W:
        Wj = tl.load(W + j)
        fac = w[:, None] * (Wj / (Wj + w[:, None]))
        af = (_k(K, 20) * (2.0 + w))[:, None] + tl.zeros_like(fac)
        c = fac * (1.0 - rf) - af
        ab = ((SH[:, None] * _k(K, 7) + _k(K, 21)) / c + abc) + _k(K, 21)
        ab = tl.where((rf < 1.0) & (c > 0.0), ab, float("inf"))
    else:
        fac = tl.load(INS1 + j)
        af = tl.zeros_like(fac)
        ab = (SH[:, None] * tl.load(ABQ + j) + abc) + _k(K, 22)
    ok = valid & (D < ab)
    allowed = ok & (_cost_hi(fac, rf, af, D, rj, K) < thr[:, None]) & (thr[:, None] < float("inf"))
    cost = tl.where(allowed, fac * D, float("inf"))
    tb = tl.min(cost, axis=1)
    tj = tl.min(tl.where(allowed & (cost == tb[:, None]), j, k), axis=1)
    upd = (tb < best) | ((tb == best) & (tj < bj))
    if NEED_UND:  # excluded only by a finite comparison (transfer_test)
        fin = (D < float("inf")) & (SH[:, None] < float("inf"))
        ex = (fin & (_cost_lo(fac, rf, af, D, rj, K) >= SH[:, None])) | (
            (D >= ab) & (ab < float("inf")))
        und = und | (tl.max((valid & ~ex).to(tl.int32), axis=1) > 0)
    return tl.where(upd, tb, best), tl.where(upd, tj, bj), und


@triton.jit(do_not_specialize=["m"])
def _prologue_kernel(X, MU, WT, RI, LAB, CNTC, W, RHO, C, K, SK, XP, Q32, THR32, FULL, FA,
                     SHV, THRV, DA, m, d, sx, sc, L: tl.constexpr, HAS_MU: tl.constexpr,
                     HAS_W: tl.constexpr, NEED_UND: tl.constexpr, PREC: tl.constexpr,
                     BM: tl.constexpr, BD: tl.constexpr):
    """Steps 1 and 2 of ``decide`` up to the screen: the exact own-cluster
    quantities, the screen operands and threshold (``_candidates``)."""
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    rm = r < m
    ri = tl.load(RI + r, mask=rm, other=0).to(tl.int64)
    a = tl.load(LAB + ri).to(tl.int64)
    w = _weights(WT, ri, BM, HAS_W)
    Da = tl.sum(_tile_dist(X, MU, sx, ri, C, a[:, None], d, sc, BM, 1, HAS_MU), axis=1)
    fa, SH, thr = _own(a, w, CNTC, W, RHO, Da, K, HAS_W)
    q, en, xh2 = _row_operands(X + ri * sx, MU, XP, r, rm, d, L, HAS_MU, PREC, BM, BD)
    xhn = tl.sqrt(xh2)
    RF, RW, Tm = tl.load(SK + 0), tl.load(SK + 1), tl.load(SK + 2)
    T = tl.where(thr < float("inf"), thr / w * _k(K, 9), 0.0)  # thr inf allows nothing
    if NEED_UND:
        psim, rhom, rfm = tl.load(SK + 3), tl.load(SK + 4), tl.load(SK + 5)
        Tu = tl.sqrt(psim) * rhom + tl.sqrt((SH + _k(K, 21)) / (w * (1.0 - rfm))) + _k(K, 19)
        Tu = (Tu / _k(K, 0)) * (Tu / _k(K, 0)) * _k(K, 15) + psim * _k(K, 2)
        T = tl.where((SH < float("inf")) & (Tu > T), Tu, T)
    E = _k(K, 10) * (tl.sqrt(en) * RW + tl.sqrt(q) * RF + _k(K, 12) * xhn * RW
                     + _k(K, 11) * (xhn * RW + q + Tm)) + _k(K, 18)
    thrS = ((T + _k(K, 2)) * _k(K, 13) * _k(K, 9) + E) * _k(K, 9)
    act = fa != 0.0
    up = (thrS * _k(K, 16) + _k(K, 17)).to(tl.float32)  # >= thrS
    # every cluster where up is inf or NaN (it would pass the padding columns)
    full = act & (~(xhn * RW + q + Tm < _k(K, 14)) | ~(up < float("inf")))
    if HAS_W:  # noqa: SIM102 (constexpr branches)
        if NEED_UND:  # factors near their absolute error (_candidates)
            psin = tl.load(SK + 6)
            full = full | (act & ~(tl.minimum(w, 1.0) * psin >= _k(K, 23)))
    tl.store(Q32 + r, q.to(tl.float32), mask=rm)
    tl.store(THR32 + r, tl.where(act, up, float("-inf")), mask=rm)
    tl.store(FULL + r, full.to(tl.int8), mask=rm)
    tl.store(FA + r, fa, mask=rm)
    tl.store(SHV + r, SH, mask=rm)
    tl.store(THRV + r, thr, mask=rm)
    tl.store(DA + r, Da, mask=rm)


@triton.jit(do_not_specialize=["m"])
def _decide_kernel(X, MU, WT, RI, LAB, CNTC, W, RHO, RFI, INS1, ABQ, ABC, GOOD, NBAD, C, K,
                   CJ, NC, FULL, OVF, FA, SHV, THRV, DA, TO, UND, DELTA, PAIRS, m, k, d, sx,
                   sc,
                   SMALL: tl.constexpr, HAS_MU: tl.constexpr, HAS_W: tl.constexpr,
                   NEED_UND: tl.constexpr, BM: tl.constexpr, JB: tl.constexpr,
                   CAP: tl.constexpr):
    """``decide`` of a block of rows: every cluster (``SMALL``: ``k <= JB``,
    own distance included), or the screen's candidates (every cluster for
    rows marked ``FULL`` / ``OVF``)."""
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    rm = r < m
    ri = tl.load(RI + r, mask=rm, other=0).to(tl.int64)
    a = tl.load(LAB + ri).to(tl.int32)
    w = _weights(WT, ri, BM, HAS_W)
    best = tl.full([BM], float("inf"), tl.float64)
    bj = tl.zeros([BM], tl.int32) + k
    und = tl.zeros([BM], tl.int1)
    if SMALL:
        j = tl.zeros([BM, JB], tl.int32) + tl.arange(0, JB)[None, :]
        jm = j < k
        j = tl.where(jm, j, 0)
        D = _tile_dist(X, MU, sx, ri, C, j, d, sc, BM, JB, HAS_MU)
        Da = tl.sum(tl.where(jm & (j == a[:, None]), D, 0.0), axis=1)
        fa, SH, thr = _own(a, w, CNTC, W, RHO, Da, K, HAS_W)
        best, bj, und = _consider(D, j, jm & (j != a[:, None]), w, SH, thr, best, bj, und, k,
                                  W, RHO, RFI, INS1, ABQ, ABC, K, HAS_W, NEED_UND)
    else:
        fa = tl.load(FA + r, mask=rm, other=0.0)
        SH = tl.load(SHV + r, mask=rm, other=0.0)
        thr = tl.load(THRV + r, mask=rm, other=0.0)
        Da = tl.load(DA + r, mask=rm, other=0.0)
        full = tl.load(FULL + r, mask=rm, other=0) | tl.load(OVF + r, mask=rm, other=0)
        full = full != 0
        nc = tl.where(full, k, tl.load(NC + r, mask=rm, other=0))
        nc = tl.where(rm & (fa != 0.0), nc, 0)
        tl.atomic_add(PAIRS, tl.sum(nc.to(tl.int64)))
        for s0 in range(0, tl.max(nc), JB):
            s = s0 + tl.arange(0, JB)[None, :]
            sm = s < nc[:, None]
            cm = sm & (s < CAP) & ~full[:, None]
            jc = tl.load(CJ + r[:, None].to(tl.int64) * CAP + s, mask=cm, other=0)
            j = tl.where(sm, tl.where(full[:, None], s, jc), 0)
            jm = sm & (j < k)  # never a padding column of the screen
            j = tl.where(jm, j, 0)
            D = _tile_dist(X, MU, sx, ri, C, j, d, sc, BM, JB, HAS_MU)
            best, bj, und = _consider(D, j, jm & (j != a[:, None]), w, SH, thr, best, bj, und,
                                      k, W, RHO, RFI, INS1, ABQ, ABC, K, HAS_W, NEED_UND)
    act = fa != 0.0
    to = tl.where(act & (bj < k), bj, a)
    tl.store(TO + r, to, mask=rm)
    tl.store(DELTA + r, tl.where(to != a, best - fa * Da, 0.0), mask=rm)
    if NEED_UND:
        bad = tl.load(NBAD) - (tl.load(GOOD + a) == 0).to(tl.int64)
        extra = ~(SH < float("inf")) | (bad > 0)
        tl.store(UND + r, ((und | extra) & act & (to == a)).to(tl.int8), mask=rm)


def decide(st, scr, rows, lo, ri, rfac, need_und, stats):
    """:func:`hartigan_gpu._decide.decide` (the same results) in one launch
    (``k <= SMALL_K``) or three around the screen, without host
    synchronisation: ``(to, und, delta)``."""
    m, k, d = ri.numel(), st.k, rows.shape[1]
    dev = rows.device
    K = st.consts(rfac, scr.gamma)
    mu, w, lab = st.data.mu, st.data.w, st.labels[lo:]
    to = torch.empty(m, dtype=torch.int32, device=dev)
    und = torch.zeros(m if need_und else 1, dtype=torch.int8, device=dev)
    delta = torch.empty(m, dtype=torch.float64, device=dev)
    stats["rows"] += m
    if m == 0:
        return to, und != 0 if need_und else None, delta
    head = (rows, K if mu is None else mu, K if w is None else w[lo:], ri, lab, st.cnt, st.W,
            st.rho)  # fmt: skip
    mid = (st.rfi, st.ins1, st.abq, st.abc, scr.good8, scr.nbad, st.C, K)
    sizes = (d, rows.stride(0), st.C.stride(0))
    kw = dict(HAS_MU=mu is not None, HAS_W=w is not None, NEED_UND=need_und, num_warps=4,
              **_EXACT)  # fmt: skip
    if k <= SMALL_K:
        JB = max(2, triton.next_power_of_2(k))
        BM = max(1, min(64, 256 // JB))
        _decide_kernel[(triton.cdiv(m, BM),)](
            *head, *mid, *(K,) * 8, to, und, delta, K, m, k, *sizes, SMALL=True, BM=BM, JB=JB,
            CAP=_CAP, **kw)  # fmt: skip
        stats["pairs"] += m * (k - 1)
    else:
        L = scr.L
        xp = torch.empty((m, L), dtype=_FMT[scr.prec], device=dev)
        q32, thr32 = (torch.empty(m, dtype=torch.float32, device=dev) for _ in range(2))
        full = torch.empty(m, dtype=torch.int8, device=dev)
        fa, SH, thr, Da = (torch.empty(m, dtype=torch.float64, device=dev) for _ in range(4))
        _prologue_kernel[(triton.cdiv(m, 32),)](
            *head, st.C, K, scr.consts, xp, q32, thr32, full, fa, SH, thr, Da, m, *sizes, L=L,
            PREC=scr.prec, BM=32, BD=64 if L % 64 == 0 else 32, **kw)  # fmt: skip
        cnt, ovf, cj = _run_screen(xp, scr.Wh, q32, scr.psi, scr.t, thr32, lab[ri], scr.prec,
                                   _CAP, False)  # fmt: skip
        _decide_kernel[(triton.cdiv(m, 16),)](
            *head, *mid, cj, cnt, full, ovf, fa, SH, thr, Da, to, und, delta, stats["pairs"], m, k,
            *sizes,
            SMALL=False, BM=16, JB=_CAP, CAP=_CAP, **kw)  # fmt: skip
    return to, und != 0 if need_und else None, delta
