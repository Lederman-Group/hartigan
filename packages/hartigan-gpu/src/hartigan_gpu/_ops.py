# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""The exact device kernels in plain PyTorch (any device).

These are the reference implementations: every operation is one eager torch
op, i.e. one IEEE-754 binary64 operation per element (no fused multiply-add,
no reassociation), in exactly the order of the compiled CPU core
(``hartigan/_hk_kernels.h``).  :mod:`hartigan_gpu._triton` provides the same
functions as Triton kernels; both give bitwise identical results (tested).

* :func:`sqdist` -- squared distances of data rows to centroids: 16
  accumulator lanes per chunk of 128 coordinates, folded by the core's fixed
  tree, chunk totals added in order (``HKC_SQDIST_BODY``);
* :func:`scan` -- cascaded TwoSum of ``w_i x_i`` into double-double cluster
  sums, per cluster in event order (``hkc_csum_*``, ``st_move_sums``);
* :func:`chunk_sums` -- sequential sums over fixed chunks of 2048 values
  (``compute_sse``);
* :func:`operands` -- the screen's row operands, :func:`screen` -- the
  candidate screen as a dense float64 product of the format-rounded operands
  (the fallback of the fused Triton screen), and :func:`nearest` -- its
  smallest value per row.

A data row is read as ``fl64(x) - mu`` (``mu``: centring offset of float32
input, ``None`` for float64 input), as in the core.
"""

from __future__ import annotations

import torch

CHUNK = 128  # HKC_DIST_CHUNK
LANES = 16
SSE_CHUNK = 2048  # HKC_REDUCE_CHUNK


def ldx(rows: torch.Tensor, mu: torch.Tensor | None) -> torch.Tensor:
    """Rows in the core's float64 coordinates (the rows themselves for float64
    storage without offset: do not modify)."""
    x = rows.to(torch.float64)
    return x if mu is None else x - mu


def sqdist(
    rows: torch.Tensor,
    mu: torch.Tensor | None,
    ri: torch.Tensor | None,
    C: torch.Tensor,
    ci: torch.Tensor,
) -> torch.Tensor:
    """``D[p] = ||x[ri[p]] - C[ci[p]]||^2`` (``ri=None``: row ``p``), bit for bit."""
    x = ldx(rows if ri is None else rows[ri], mu)
    t = x - C[ci]
    t = t * t
    d = t.shape[1]
    total = torch.zeros(t.shape[0], dtype=torch.float64, device=t.device)
    for j0 in range(0, d, CHUNK):
        end = min(d, j0 + CHUNK)
        m16 = j0 + (end - j0) // LANES * LANES
        acc = torch.zeros(t.shape[0], LANES, dtype=torch.float64, device=t.device)
        for g in range(j0, m16, LANES):
            acc = acc + t[:, g : g + LANES]
        tail = torch.zeros_like(total)
        for q in range(m16, end):
            tail = tail + t[:, q]
        s8 = acc[:, :8] + acc[:, 8:]
        s4 = s8[:, :4] + s8[:, 4:]
        s2 = s4[:, :2] + s4[:, 2:]
        total = total + ((s2[:, 0] + s2[:, 1]) + tail)
    return total


def scan(
    rows: torch.Tensor,
    mu: torch.Tensor | None,
    wts: torch.Tensor | None,
    ev_row: torch.Tensor,
    ev_neg: torch.Tensor | None,
    seg_ptr: torch.Tensor,
    seg_cl: torch.Tensor,
    S: torch.Tensor,
    Slo: torch.Tensor,
) -> None:
    """In place: for every segment ``s`` (cluster ``seg_cl[s]``) and its
    events ``e`` in ``seg_ptr[s]:seg_ptr[s+1]`` in order, TwoSum
    ``(S, Slo) += v`` with ``v = w x`` of row ``ev_row[e]`` (negated where
    ``ev_neg[e]``)."""
    if seg_cl.numel() == 0:
        return
    lens = seg_ptr[1:] - seg_ptr[:-1]
    lens, o = torch.sort(lens, descending=True, stable=True)
    starts, cl = seg_ptr[:-1][o], seg_cl[o]
    hi, lo = S[cl].clone(), Slo[cl].clone()
    # active segments at step t: a prefix of the length-sorted segments
    steps = int(lens[0])
    asc = lens.flip(0).contiguous()
    ts = torch.arange(steps, device=lens.device, dtype=lens.dtype)
    n_act = (lens.numel() - torch.searchsorted(asc, ts, right=True)).tolist()
    for t in range(steps):
        m = n_act[t]
        e = starts[:m] + t
        r = ev_row[e]
        v = ldx(rows[r], mu)
        if wts is not None:
            v = wts[r][:, None] * v
        if ev_neg is not None:
            v = torch.where(ev_neg[e][:, None], -v, v)
        h = hi[:m]
        s = h + v
        bb = s - h
        lo[:m] = lo[:m] + ((h - (s - bb)) + (v - bb))
        hi[:m] = s
    S[cl] = hi
    Slo[cl] = lo


def chunk_sums(vals: torch.Tensor) -> torch.Tensor:
    """Sequential sums of consecutive chunks of :data:`SSE_CHUNK`
    non-negative values (the last chunk may be shorter; its zero padding
    adds exactly nothing)."""
    nch = -(-vals.numel() // SSE_CHUNK)
    v = torch.zeros(nch * SSE_CHUNK, dtype=torch.float64, device=vals.device)
    v[: vals.numel()] = vals
    v = v.view(nch, SSE_CHUNK)
    acc = torch.zeros(nch, dtype=torch.float64, device=vals.device)
    for c in range(SSE_CHUNK):
        acc = acc + v[:, c]
    return acc


def round_tf32(x: torch.Tensor) -> torch.Tensor:
    """float32 -> nearest TF32 value (ties to even), as float32."""
    b = x.view(torch.int32)
    b = (b + (0xFFF + ((b >> 13) & 1))) & -0x2000
    return b.view(torch.float32)


def fmt(x64: torch.Tensor, prec: str) -> torch.Tensor:
    """float64 values rounded to the screen format (via float32)."""
    x = x64.to(torch.float32)
    if prec == "bf16":
        return x.to(torch.bfloat16)
    return round_tf32(x) if prec == "tf32" else x


def operands(rows, mu, ri, L: int, prec: str):
    """The screen's row operands of the rows ``ri``: ``x^`` (the rows
    rounded to the screen format, zero-padded to ``L`` columns), ``q =
    |x|^2``, ``|x^ - x|`` and ``|x^|`` (float64, any summation order)."""
    xc = ldx(rows[ri], mu)
    xh = fmt(xc, prec)
    xhd = xh.to(torch.float64)
    xp = torch.zeros(xc.shape[0], L, dtype=xh.dtype, device=xh.device)
    xp[:, : xh.shape[1]] = xh
    q = (xc * xc).sum(1)
    return xp, q, torch.linalg.vector_norm(xhd - xc, dim=1), torch.linalg.vector_norm(xhd, dim=1)


def _values(xh, Wh, q, psi, t):
    c = xh.to(torch.float64) @ Wh.to(torch.float64).T
    c += q.to(torch.float64)[:, None] * psi.to(torch.float64)[None, :]
    return c + t.to(torch.float64)[None, :]


def screen(xh, Wh, q, psi, t, thr, own, prec=None):
    """Candidate pairs ``(r, j)`` of the screen: ``xh[r] . Wh[j] + q[r] psi[j]
    + t[j] <= thr[r]`` and ``j != own[r]``, evaluated densely in float64 on
    the format-rounded operands (exact products, float64 accumulation: within
    the error bound of every low-precision evaluation, see ``_decide``)."""
    hit = _values(xh, Wh, q, psi, t) <= thr.to(torch.float64)[:, None]
    hit[torch.arange(hit.shape[0], device=hit.device), own.long()] = False
    return torch.nonzero(hit, as_tuple=True)


def nearest(xh, Wh, q, psi, t, prec=None):
    """A column of smallest screen value of every row (any one on ties)."""
    return torch.argmin(_values(xh, Wh, q, psi, t), 1)
