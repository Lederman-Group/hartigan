# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Nearest centres on the device: the core's ``assign_nearest``, bit for bit.

The core returns, for every row, the centre of smallest float64 squared
distance (``HKC_SQDIST_BODY``; lowest index on ties, NaN never chosen;
centre 0 and ``inf`` when no distance is below ``inf``) and that distance.
Here, per block of rows: the screen of :mod:`hartigan_gpu._decide` with
``psi = 1`` gives a column ``j*`` of smallest screen value; its exact
distance ``D*`` bounds the smallest one, so every centre with ``D_j <= D*``
has ``c_j <= T' = (D* + tiny) g_hi^2`` and passes the screen at ``T' + E``
(DESIGN.md section 3).  The exact distances of these candidates (and of
``j*``) decide, lowest index on ties.  Rows whose magnitudes could overflow
the float32 screen, or whose ``D*`` is not finite, take every centre.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from ._data import DeviceData
from ._decide import _BIG, _P40, _PAIRS, Screen, _bound, _up32
from ._state import U


def assign_nearest(X, C, mu, opts) -> tuple[np.ndarray, np.ndarray]:
    """``(labels, mindist)`` of ``hartigan._core.assign_nearest(X, C, ..., mu)``."""
    from ._hogwild import _block_rows, _kernels, resolve_precision

    d, k = X.shape[1], C.shape[0]
    dev = torch.device(opts["device"])
    ops, kname = _kernels(dev, opts["kernels"])
    prec = resolve_precision(opts["precision"], d)
    data = DeviceData(X, None, mu if X.dtype == np.float32 else None, dev, opts["storage"],
                      opts["placement"], opts.get("chunk_rows"))  # fmt: skip
    Cd = torch.from_numpy(np.ascontiguousarray(C, dtype=np.float64)).to(dev)
    scr = Screen(None, prec, ops.screen, Cd)
    g = (float(d) + 8.0) * U * 1.01  # Scales.ghi2, Scales.tiny
    ghi2, tiny = (1.0 + g) * (1.0 + g), (float(d) + 1.0) * 2.0**-1070
    budget = opts.get("block_bytes") or (256 << 20 if dev.type != "cuda" else 1 << 30)
    blk = _block_rows(d, k, kname, budget)
    labs, mds = [], []
    for _, _, rows in data.chunks():
        for b0 in range(0, rows.shape[0], blk):
            ri = torch.arange(b0, min(b0 + blk, rows.shape[0]), device=dev)
            lab, md = _block(ops, scr, rows, data.mu, ri, Cd, ghi2, tiny)
            labs.append(lab)
            mds.append(md)
    lab = torch.cat(labs).to(torch.int32).cpu().numpy()
    return lab, torch.cat(mds).cpu().numpy()


def _block(ops, scr: Screen, rows, mu, ri, C, ghi2, tiny):
    m, k = ri.numel(), C.shape[0]
    dev = ri.device
    xp, q, en, xhn = ops.operands(rows, mu, ri, scr.L, scr.prec)
    q32 = q.to(torch.float32)
    js = ops.nearest(xp, scr.Wh, q32, scr.psi, scr.t, scr.prec)
    js = torch.where(js < k, js, 0)  # (NaN screen values)
    Ds = ops.sqdist(rows, mu, ri, C, js)
    thrS = ((Ds + tiny) * ghi2 * _P40 + _bound(scr, q, en, xhn)) * _P40
    thr32 = _up32(thrS)
    r, j = ops.screen(xp, scr.Wh, q32, scr.psi, scr.t, thr32, js.to(torch.int32),
                      scr.prec)  # fmt: skip
    # (a float32 threshold inf would pass the padding columns j >= k)
    dense = torch.nonzero(~(xhn * scr.RW + q + scr.T < _BIG) | ~(thr32 < math.inf)).squeeze(1)
    if dense.numel():
        keep = ~torch.isin(r, dense)
        r = torch.cat([r[keep], dense.repeat_interleave(k)])
        j = torch.cat([j[keep], torch.arange(k, device=dev).repeat(dense.numel())])
    r = torch.cat([r, torch.arange(m, device=dev)])
    j = torch.cat([j, js])
    best = torch.full((m,), math.inf, dtype=torch.float64, device=dev)
    lab = torch.full((m,), k, dtype=torch.int64, device=dev)
    for p0 in range(0, r.numel(), _PAIRS):  # smallest distance, then lowest index
        rp, jp = r[p0 : p0 + _PAIRS], j[p0 : p0 + _PAIRS]
        D = ops.sqdist(rows, mu, ri[rp], C, jp)
        D = torch.where(torch.isnan(D), math.inf, D)
        pb = torch.full_like(best, math.inf).scatter_reduce_(0, rp, D, "amin")
        win = D == pb[rp]
        pl = torch.full_like(lab, k).scatter_reduce_(0, rp[win], jp[win], "amin")
        upd = (pb < best) | ((pb == best) & (pl < lab))
        best, lab = torch.where(upd, pb, best), torch.where(upd, pl, lab)
    return torch.where(best < math.inf, lab, 0), best
