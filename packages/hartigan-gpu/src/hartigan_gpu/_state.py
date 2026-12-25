# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""The cluster state on the device: the CPU core's ``St``, operation for operation.

Double-double cluster sums ``(S, Slo)``, weights, counts and centroids, the
rounding-error model of ``hartigan/_core.pyx`` (error radius ``rho`` of a
centroid, relative error ``rfi`` of its insertion factors, abandoning
constants) and the bounds ``cost_lo`` / ``cost_hi`` of exact costs.  Every
float64 operation is the core's, in the core's order: torch eager ops are
single IEEE-754 operations (no contraction into fused multiply-adds, no
reassociation), so the values are the core's bit for bit.  Keep the
parenthesisation of the expressions when editing them.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from ._ops import ldx

U = 2.0**-53  # HKC_U
ETA = 2.0**-30  # HKC_ETA
LAM = 2.0**-1074  # HKC_P1074: absolute terms of the bounds for underflow
INF = math.inf


def _rdiv(a: float, t: torch.Tensor) -> torch.Tensor:
    """``a / t`` rounded once (torch's ``float / Tensor`` is ``t.reciprocal()
    * a``: two roundings)."""
    return torch.div(torch.full_like(t, a), t)


class Scales:
    """Data scales and error-model constants (``st_init_scales``)."""

    def __init__(self, data, block_rows: int, shifted: bool) -> None:
        n, d = data.n, data.d
        xm = pm = 0.0
        for lo, hi, rows in data.chunks():
            for b0 in range(0, hi - lo, block_rows):
                x = ldx(rows[b0 : b0 + block_rows], data.mu).abs()
                x = torch.where(torch.isnan(x), 0.0, x)  # NaN ignored, as the core's maxima
                xm = max(xm, float(x.max()))
                if data.w is not None:
                    wb = data.w[lo + b0 : lo + b0 + x.shape[0], None]
                    pm = max(pm, float((wb * x).max()))
        self.Xm = xm
        self.Pm = pm if data.w is not None else xm
        self.wmax = float(data.w.max()) if data.w is not None else 1.0
        m = 3.0 * n + 16.0
        self.mu2n = (m * U) * (m * U) * float(n) * 1.01
        self.dWc = self.mu2n * self.wmax + LAM
        self.sqd = math.sqrt(float(d)) * (1.0 + 4.0 * U)
        self.g = (float(d) + 8.0) * U * 1.01
        self.glo = 1.0 - self.g
        self.ghi = 1.0 + self.g
        self.glo2 = self.glo * self.glo
        self.ghi2 = self.ghi * self.ghi
        self.tiny = (float(d) + 1.0) * 2.0**-1070
        self.shift_term = 2.0 * U * self.Xm if shifted else 0.0
        self.kAbandon = (1.0 + 2.0**-30) / (self.glo2 * (1.0 - ETA))


class State:
    """Labels and cluster statistics of one local search on the device."""

    def __init__(self, data, labels: np.ndarray, k: int, shifted: bool, ops, block_rows: int):
        dev = data.device
        self.data, self.k, self.ops = data, k, ops
        self.weighted = data.w is not None
        self.sc = Scales(data, block_rows, shifted)
        self.labels = torch.from_numpy(np.ascontiguousarray(labels, dtype=np.int32)).to(dev)
        f64 = {"dtype": torch.float64, "device": dev}
        self.S = torch.zeros(k, data.d, **f64)
        self.Slo = torch.zeros(k, data.d, **f64)
        self.C = torch.zeros(k, data.d, **f64)
        self.Whi = torch.zeros(k, **f64)
        self.Wlo = torch.zeros(k, **f64)
        self.W = torch.zeros(k, **f64)
        self.cnt = torch.zeros(k, dtype=torch.int64, device=dev)
        bounds = (torch.zeros(k, **f64) for _ in range(5))
        self.rho, self.rfi, self.ins1, self.abq, self.abc = bounds
        self._dcnt = torch.zeros(k, dtype=torch.int64, device=dev)
        self._ks = torch.arange(k + 1, device=dev)
        self._consts: dict = {}
        self.recompute()

    def consts(self, rfac: float, gamma: float) -> torch.Tensor:
        """The float64 constants of the fused kernels (``_triton``)."""
        key = (rfac, gamma)
        if key not in self._consts:
            sc = self.sc
            v = (sc.glo, sc.ghi, sc.tiny, 1.0 + 4.0 * U, 16.0 * U, U, sc.dWc,
                 sc.kAbandon, rfac, 1.0 + 2.0**-40, 1.0 + 2.0**-20, 2.0**-20, gamma, sc.ghi2,
                 1e36, 1.0 + 2.0**-30, 1.0 + 2.0**-22, 2.0**-140,
                 (self.C.shape[1] + 4.0) * 2.0**-123, 2.0**-535, LAM, 4.0 * LAM, 8.0 * LAM,
                 2.0**-1000)  # fmt: skip
            self._consts[key] = torch.tensor(v, dtype=torch.float64, device=self.C.device)
        return self._consts[key]

    # ---- sums, weights, centroids ------------------------------------------
    def _scan(self, rows, lo, ev_row, ev_cl, ev_neg) -> None:
        """TwoSum of the events (rows ``ev_row`` of the chunk at ``lo``, sorted
        by cluster ``ev_cl``, in order within a cluster; clusters ``>= k``
        are skipped) into the sums."""
        ptr = torch.searchsorted(ev_cl, self._ks)
        cl = self._ks[:-1]
        wc = None if not self.weighted else self.data.w[lo : lo + rows.shape[0]]
        self.ops.scan(rows, self.data.mu, wc, ev_row, ev_neg, ptr, cl, self.S, self.Slo)
        if self.weighted:
            self.ops.scan(wc[:, None], None, None, ev_row, ev_neg, ptr, cl,
                          self.Whi[:, None], self.Wlo[:, None])  # fmt: skip

    def recompute(self) -> None:
        """``st_recompute``: sums, weights and counts from the labels (per
        cluster, TwoSum over the members in index order), then centroids and
        bounds."""
        for t in (self.S, self.Slo, self.Whi, self.Wlo):
            t.zero_()
        lab = self.labels.long()
        self.cnt = torch.zeros_like(self._dcnt).index_add_(0, lab, torch.ones_like(lab))
        for lo, hi, rows in self.data.chunks():
            lab = self.labels[lo:hi]
            order = torch.argsort(lab, stable=True)
            self._scan(rows, lo, order, lab[order].long(), None)
        if not self.weighted:
            self.Whi = self.cnt.to(torch.float64)
        self.W = self.Whi + self.Wlo
        self.refresh()

    def move(self, rows, lo: int, ri, a, b):
        """``st_move_sums`` of the points ``lo + ri`` (``ri`` increasing) from
        clusters ``a`` to ``b`` (``a == b``: no move), in order; returns the
        number of moves (on the device).  Counts, weights and centroids are
        updated by :meth:`end_pass` (decisions use the pass-start state)."""
        m = rows.shape[0]
        mv = a != b
        a, b = a.long(), b.long()
        end = self.k * m  # (no event)
        ev = torch.cat([torch.where(mv, a * m + ri, end), torch.where(mv, b * m + ri, end)])
        o = torch.argsort(ev)
        self._scan(rows, lo, torch.cat([ri, ri])[o], ev[o] // m, o < ri.numel())
        self.labels[lo + ri] = b.to(torch.int32)
        one = torch.ones_like(a)  # (bincount would wait for the device)
        self._dcnt.index_add_(0, b, one).index_add_(0, a, -one)
        return mv.sum()

    def end_pass(self) -> None:
        self.cnt += self._dcnt
        self._dcnt.zero_()
        if self.weighted:
            self.W = self.Whi + self.Wlo
        else:
            self.Whi = self.cnt.to(torch.float64)
            self.W = self.Whi.clone()
        self.refresh()

    def refresh(self) -> None:
        """``st_refresh`` of every non-empty cluster (the same values as a
        refresh of the clusters changed since the last one)."""
        ne = self.cnt > 0
        C = (self.S + self.Slo) / self.W[:, None]
        self.C = torch.where(ne[:, None], C, self.C)
        Ca = C.abs()
        new = self._bounds(torch.where(torch.isnan(Ca), 0.0, Ca).amax(1))  # hkc_absmax
        self.rho, self.rfi, self.ins1, self.abq, self.abc = (
            torch.where(ne, v, old)
            for v, old in zip(new, (self.rho, self.rfi, self.ins1, self.abq, self.abc), strict=True)
        )

    def _bounds(self, cmax):
        sc = self.sc
        Wj = self.W
        if not self.weighted:
            r = 3.0 * U * cmax + _rdiv(sc.mu2n * sc.Pm, Wj)
            rf = torch.full_like(Wj, 16.0 * U)
        else:
            dW = U * Wj + sc.dWc
            cnt = self.cnt.to(torch.float64)
            r = (
                4.0 * U * cmax
                + (sc.mu2n * sc.Pm + U * cnt * sc.Pm + (cnt + 4.0 + sc.wmax) * LAM) / Wj
                + cmax * sc.mu2n * sc.wmax / Wj
            ) / (1.0 - dW / Wj)
            rf = 16.0 * U + 2.0 * dW / Wj
        rho = sc.sqd * (r + sc.shift_term) * (1.0 + 2.0**-10)
        ins1 = 1.0 * (Wj / (Wj + 1.0))
        abq = _rdiv(sc.kAbandon, ins1 * (1.0 - rf))
        abc = ((rho * rho / ETA + sc.tiny) + 2.0**-1044) * sc.kAbandon
        if self.weighted:
            ok = dW <= 0.25 * Wj
            rho, rf, abq, abc = (torch.where(ok, v, INF) for v in (rho, rf, abq, abc))
        return rho, rf, ins1, abq, abc

    # ---- factors and cost bounds (elementwise) -------------------------------
    def removal(self, a, w):
        """``removal_factor`` and ``rf_removal`` of points in clusters ``a``
        with weights ``w`` (``None``: unit weights)."""
        Wa = self.W[a]
        wv = 1.0 if w is None else w
        rem = Wa - wv
        # 0: pinned (the only member); INF: W_a - w cancels although the
        # cluster has other members (the core's removal_factor)
        fa = torch.where(self.cnt[a] > 1, torch.where(rem > 0.0, wv * (Wa / rem), INF), 0.0)
        if not self.weighted:
            return fa, torch.full_like(Wa, 16.0 * U)
        dW = U * Wa + self.sc.dWc
        return fa, torch.where(rem > 4.0 * dW, 16.0 * U + 2.0 * dW / rem, INF)

    def insertion(self, j, w):
        if w is None:
            return self.ins1[j]
        Wj = self.W[j]
        return w * (Wj / (Wj + w))

    def fac_abs(self, w):
        """``fac_abs``: the absolute error of the factors of points of
        weights ``w`` (0 with unit weights)."""
        return 0.0 if w is None else LAM * (2.0 + w)

    def cost_lo(self, f, rf, af, D, r):
        s = torch.sqrt(torch.clamp_min(D - self.sc.tiny, 0.0)) * self.sc.glo - r
        sq = s * s - LAM
        sq = torch.where((s > 0.0) & (sq > 0.0), sq, 0.0)
        c = f * (1.0 - rf) - af
        c2 = c * sq - LAM
        return torch.where((rf < 1.0) & (c > 0.0) & (c2 > 0.0), c2, 0.0)

    def cost_hi(self, f, rf, af, D, r):
        s = torch.sqrt(D + self.sc.tiny) * self.sc.ghi + r * (1.0 + 4.0 * U)
        return (f * (1.0 + rf) + af) * (s * s) + LAM

    def abandon(self, j, f, af, SH):
        if not self.weighted:
            return (SH * self.abq[j] + self.abc[j]) + 8.0 * LAM
        rf = self.rfi[j]
        c = f * (1.0 - rf) - af
        ab = ((SH * self.sc.kAbandon + 4.0 * LAM) / c + self.abc[j]) + 4.0 * LAM
        return torch.where((rf < 1.0) & (c > 0.0), ab, INF)

    # ---- totals --------------------------------------------------------------
    def sse(self) -> float:
        """``compute_sse``: sums over fixed chunks of 2048 points in index
        order, chunk totals added in chunk order."""
        parts = []
        for lo, hi, rows in self.data.chunks():
            D = self.ops.sqdist(rows, self.data.mu, None, self.C, self.labels[lo:hi].long())
            if self.weighted:
                D = self.data.w[lo:hi] * D
            parts.append(self.ops.chunk_sums(D))
        p = torch.cat(parts).cpu().numpy()
        return float(np.cumsum(p)[-1]) if p.size else 0.0
