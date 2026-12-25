# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Mini-batch ("hogwild") Hartigan on the device: the CPU core's passes.

Per pass (``hogwild`` / ``_hogwild_body`` of ``hartigan/_core.pyx``): the
pass's random draws come from the core itself (``hogwild_ranks``: the
held-out member of every cluster; ``hogwild_mask``: the batch, drawn ahead
on CPU threads; from the run's ``hogwild_key``); the batch is decided on
the device against the frozen pass-start state (:mod:`hartigan_gpu._decide`);
the transfers are applied in index order (:meth:`State.move`); the host
synchronises once per pass; the state is recomputed when the moves since
the last recomputation reach ``n / 64``; after ``patience`` quiet passes
the partition is certified (or the exact polish starts), the ``tol`` rule
compares the predicted SSE decrease of the last ``patience`` passes (the
transfers' changes, summed in index order on the host) with the SSE (exact
at every recomputation, plus the changes since), and a stagnating run (the
opt-in ``few_moves`` rule) is polished.

The exact polish (``finish="polish"``, stagnation) runs on the device
(:func:`_polish`), on the CPU backend for streamed data; the trivial
problems ``k == 1`` / ``k == n`` and the exact resumption of
:mod:`hartigan._kmeans` (``algorithm="sequential"``) run on the CPU backend,
from the same partition: their decisions are the core's by construction.
"""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from hartigan._backends import BackendResult, CPUBackend
from hartigan._dispatch import builtin_core as _core

from ._data import DeviceData
from ._decide import Screen, classify, decide, resolve_precision


def triton_auto(device: torch.device) -> bool:
    """Does ``kernels="auto"`` use Triton on ``device``?  On CUDA devices of
    compute capability 8.0 or higher (bf16 / TF32 tensor cores)."""
    return device.type == "cuda" and torch.cuda.get_device_capability(device) >= (8, 0)


def _kernels(device: torch.device, kernels: str):
    """The kernel module (``_triton`` or ``_ops``) and its name."""
    if kernels not in ("auto", "triton", "torch"):
        raise ValueError(f"kernels must be 'auto', 'triton' or 'torch'; got {kernels!r}")
    if kernels == "triton" or (kernels == "auto" and triton_auto(device)):
        try:
            from . import _triton

            return _triton, "triton"
        except ImportError:
            if kernels == "triton":
                raise
    from . import _ops

    return _ops, "torch"


_STEP = 256  # visits of the first polish block after a transfer (doubling)


def _block_rows(d: int, k: int, kname: str, budget: int) -> int:
    """Points per decision block: its temporaries stay within ``budget``
    (PyTorch: float64 rows, operands and the dense screen's cost matrix;
    Triton: screen operands and per-row results only)."""
    if kname == "torch":
        per_row = 40 * d + 384 + 16 * (-(-k // 128) * 128)
    else:
        from ._triton import SMALL_K

        per_row = 256 if k <= SMALL_K else 4 * d + 384
    return int(max(2048, min(1 << 20, budget // per_row)))


class _Draws:
    """The core's pass draws (``hogwild_ranks``, ``hogwild_mask``).  The
    batch masks of the coming passes are drawn ahead on CPU threads for the
    usual use of the pass stream (one output per non-empty cluster); when
    the counts are known the ranks tell whether that held (else the mask is
    drawn again: a rejected bounded draw, probability ~ n / 2^64)."""

    def __init__(self, key: int, n: int, cnt: np.ndarray, B: int, last: int) -> None:
        self.key, self.n, self.B, self.last = key, n, B, last
        self.held = int(np.count_nonzero(cnt))
        self.depth = max(2, min(8, len(os.sched_getaffinity(0))))
        self.pool = ThreadPoolExecutor(self.depth)
        self.ahead = {p: self._submit(p) for p in range(1, min(last, self.depth) + 1)}

    def _submit(self, pas: int):
        held = self.held
        return self.pool.submit(_core.hogwild_mask, self.key, pas, held, self.n - held, self.B)

    def __call__(self, pas: int, cnt: np.ndarray):
        rank, used = _core.hogwild_ranks(self.key, pas, cnt)
        if pas + self.depth <= self.last:
            self.ahead[pas + self.depth] = self._submit(pas + self.depth)
        ahead = self.ahead.pop(pas)
        held = int(np.count_nonzero(rank >= 0))
        if used == held == self.held:
            return rank, ahead.result()
        ahead.cancel()
        return rank, _core.hogwild_mask(self.key, pas, used, self.n - held, self.B)

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)


class _Upload:
    """Host-to-device copies through a reused pinned buffer (no host
    synchronisation; the previous copy has completed when the next starts:
    one synchronisation per pass)."""

    def __init__(self, dev: torch.device) -> None:
        self.dev = dev
        self.buf = torch.empty(0, dtype=torch.uint8)

    def __call__(self, *arrays: np.ndarray) -> list[torch.Tensor]:
        if self.dev.type != "cuda":
            return [torch.from_numpy(np.ascontiguousarray(a)).to(self.dev) for a in arrays]
        nb = sum(a.nbytes for a in arrays)
        if self.buf.numel() < nb:
            self.buf = torch.empty(max(nb, 2 * self.buf.numel()), dtype=torch.uint8).pin_memory()
        out, o = [], 0
        for a in arrays:
            self.buf[o : o + a.nbytes].numpy()[:] = np.ascontiguousarray(a).view(np.uint8).ravel()
            dst = torch.empty(a.shape, dtype=torch.from_numpy(a[:0]).dtype, device=self.dev)
            dst.view(-1).view(torch.uint8).copy_(self.buf[o : o + a.nbytes], non_blocking=True)
            out.append(dst)
            o += a.nbytes
        return out


def _batch(st, up: _Upload, rank: np.ndarray, mask: np.ndarray, nb: int) -> torch.Tensor:
    """The batch (point indices, increasing) of the draws ``(rank, mask)``;
    ``nb``: its size."""
    dev = st.labels.device
    n = st.labels.numel()
    cl = np.flatnonzero(rank >= 0)
    held_at, bits = up(np.stack([cl, rank[cl]]), mask)
    start = torch.cumsum(st.cnt, 0) - st.cnt
    perm = torch.argsort(st.labels, stable=True)
    held = torch.sort(perm[start[held_at[0]] + held_at[1]]).values
    bits = (bits[:, None] >> torch.arange(8, device=dev, dtype=torch.uint8)) & 1
    csum = torch.cumsum(bits.flatten()[: n - cl.size], 0)
    pos = torch.searchsorted(csum, torch.arange(1, nb + 1, device=dev))
    # the p-th non-held point is p + #{held h_j : h_j - j <= p}
    return pos + torch.searchsorted(held - torch.arange(cl.size, device=dev), pos, right=True)


class _Log:
    """Pass history and callback (the core's ``_Run.epoch``)."""

    def __init__(self, callback) -> None:
        self.cb = callback
        self.moves: list[int] = []
        self.sse: list[float] = []
        self.phase: list[str] = []

    def epoch(self, phase: str, it: int, moves: int, sse: float) -> None:
        sse = 0.0 if sse < 0.0 else sse
        self.moves.append(moves)
        self.sse.append(sse)
        self.phase.append(phase)
        if self.cb is not None:
            self.cb(phase, it, moves, sse)


def hogwild(X, w, labels, k, params, callback, mu, opts) -> BackendResult:
    """One hogwild local search from ``labels`` (see :class:`CUDABackend`)."""
    n, d = X.shape
    max_iter = int(params.get("max_iter", 300))
    tie_tol = float(params.get("tie_tol", 0.0))
    p = float(params.get("batch_fraction", 0.75))
    finish = params.get("finish", "certify")
    if max_iter < 1:
        raise ValueError("max_iter must be >= 1")
    if not 0.0 <= tie_tol < 1.0:
        raise ValueError("tie_tol must be in [0, 1)")
    if not 0.0 < p <= 1.0:
        raise ValueError("batch_fraction must be in (0, 1]")
    if finish not in ("certify", "polish"):
        raise ValueError("unknown finish: " + str(finish))
    if k == 1 or k == n:  # trivial: the core's exact phase
        return CPUBackend().run(X, w, labels, k, params, callback=callback, mu=mu)
    t0 = time.perf_counter()
    dev = torch.device(opts["device"])
    ops, kname = _kernels(dev, opts["kernels"])
    prec = resolve_precision(opts["precision"], d)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    data = DeviceData(X, w, mu if X.dtype == np.float32 else None, dev, opts["storage"],
                      opts["placement"], opts.get("chunk_rows"))  # fmt: skip
    budget = opts.get("block_bytes") or (256 << 20 if dev.type != "cuda" else 1 << 30)
    blk = _block_rows(d, k, kname, budget)
    from ._state import State

    st = State(data, labels, k, bool(params.get("shifted", False)), ops, blk)
    B, patience, few_moves, stall = _core.hogwild_schedule(
        n, k, p, int(params.get("patience", 0)), float(params.get("stall_fraction", 0.0))
    )
    tol = float(params.get("tol", 0.0))
    key = int(params.get("hogwild_key", 0))
    rfac = 1.0 - tie_tol
    log = _Log(callback)
    stats = {"rows": 0, "pairs": torch.zeros((), dtype=torch.int64, device=dev)}
    quiet = few = since = passes = n_moves = n_cert = 0
    finished = stalled = False
    stable, n_und = -1, 0
    cols = k > getattr(ops, "SMALL_K", 0)  # the screen's operands are needed
    up = _Upload(dev)
    cnt = st.cnt.cpu().numpy()
    draws = _Draws(key, n, cnt, B, max_iter)
    run_sse = st.sse() if tol > 0.0 else 0.0  # the tol rule's SSE and pass gains
    gain: list[float] = []
    stop = "max_iter"
    for pas in range(1, max_iter + 1):
        rank, mask = draws(pas, cnt)
        nb = min(B, n - int(np.count_nonzero(rank >= 0)))
        idx = _batch(st, up, rank, mask, nb)
        scr = Screen(st, prec, ops.screen, columns=cols)
        if len(data.bounds) == 1:
            bounds = [0, nb]
        else:
            starts = torch.tensor([lo for lo, _ in data.bounds] + [n], device=dev)
            bounds = torch.searchsorted(idx, starts).tolist()
        mv_cnt = torch.zeros((), dtype=torch.int64, device=dev)
        gains = []  # tol > 0: the transfers' SSE changes, index order
        for c, (lo, _, rows) in enumerate(data.chunks()):
            ci = idx[bounds[c] : bounds[c + 1]] - lo
            out = []
            for b0 in range(0, bounds[c + 1] - bounds[c], blk):
                ri = ci[b0 : b0 + blk]
                a, to, _, dl = decide(st, scr, rows, lo, ri, rfac, False, stats)
                out.append((ri, a, to, dl))
            if out:
                ri, a, b, dl = (torch.cat(v) for v in zip(*out, strict=True))
                if tol > 0.0:
                    gains.append(dl[a != b])
                mv_cnt += st.move(rows, lo, ri, a, b)
        # the one synchronisation of the pass: the counts for the next draws
        # and the number of moves
        host = torch.cat([st.cnt + st._dcnt, mv_cnt[None]]).cpu().numpy()
        cnt = host[:k]
        st.end_pass()
        moves = int(host[k])
        passes += 1
        n_moves += moves
        since += moves
        if tol > 0.0:  # the core's sequential sum (cumsum is sequential)
            d = torch.cat(gains).cpu().numpy() if gains else np.zeros(0)
            gain.append(float(np.cumsum(np.concatenate(([0.0], d)))[-1]))
            run_sse += gain[-1]
        if since * 64 >= n:
            st.recompute()
            since = 0
            if tol > 0.0:
                run_sse = st.sse()
        quiet = quiet + 1 if moves == 0 else 0
        few = few + 1 if moves <= few_moves else 0
        log.epoch("hogwild", pas, moves, st.sse() if params.get("track_sse") else math.nan)
        if quiet >= patience:
            if finish == "polish":
                break
            st.recompute()
            n_cert += 1
            nviol, nund, _ = classify(st, Screen(st, prec, ops.screen, columns=cols), rfac, blk,
                                      stats)  # fmt: skip
            if nviol == 0:
                finished, stable, n_und = True, (1 if nund == 0 else -1), nund
                stop = "certified"
                break
            quiet = 0
        # the core's window sum, oldest first
        if tol > 0.0 and pas >= patience and -sum(gain[-patience:]) <= tol * run_sse:
            finished, stop = True, "tol"
            break
        if few_moves >= 0 and few >= stall:
            stalled = True
            break
    draws.close()
    info = {
        "n_passes": passes,
        "n_certificates": n_cert,
        "hogwild_stalled": stalled,
        "n_polish": 0,
    }
    gpu = {
        "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else str(dev),
        "storage": str(data.dtype).replace("torch.", ""),
        "placement": data.placement,
        "precision": prec,
        "kernels": kname,
        "screen_tiles": _tiles(ops, scr),
        "screened_rows": stats["rows"],
        "exact_pairs": int(stats["pairs"]),
    }
    n_polish = 0
    if not finished and (finish == "polish" or stalled) and max_iter - passes >= 1:
        if data.placement == "streamed":  # visits in random order: on the CPU backend
            return _cpu_polish(X, w, st, k, params, callback, mu, max_iter - passes, log, info,
                               n_moves, gpu, t0)  # fmt: skip
        n_polish, pm, finished, stop, stable, n_und = _polish(
            st, ops, prec, cols, blk, params, rfac, max_iter - passes, log, stats
        )
        n_moves += pm
    converged = finished
    st.recompute()
    inertia = st.sse()
    undecided = np.zeros(0, dtype=np.int64)
    nviol = 0
    if stable != 1 or tie_tol > 0.0:
        scr = Screen(st, prec, ops.screen, columns=cols)
        nviol, n_und, undecided = classify(st, scr, 1.0, blk, stats)
        stable = 0 if nviol > 0 else (-1 if n_und > 0 else 1)
    else:
        n_und = 0
    if not converged and stable == 1 and stop == "max_iter":
        converged, stop = True, "max_iter_at_fixed_point"
    gpu.update(_finish_stats(dev, t0, stats), screen_tiles=_tiles(ops, scr))
    info.update(
        n_iter=passes + n_polish,
        n_polish=n_polish,
        n_moves=n_moves,
        converged=converged,
        hartigan_stable=stable == 1,
        n_violations=nviol,
        n_undecided=n_und,
        undecided=undecided,
        inertia=inertia,
        stop_reason=stop,
        history_moves=log.moves,
        history_sse=log.sse,
        history_phase=log.phase,
        gpu=gpu,
    )
    return BackendResult(
        centers=st.C.cpu().numpy(),
        labels=st.labels.cpu().numpy(),
        inertia=inertia,
        n_iter=passes + n_polish,
        converged=converged,
        hartigan_stable=stable == 1,
        info=info,
    )


def _tiles(ops, scr):
    """The fused screen's tile configuration (Triton, ``k > SMALL_K``) or None."""
    if hasattr(ops, "screen_tiles") and hasattr(scr, "Wh"):
        return ops.screen_tiles(scr.Wh, scr.prec)
    return None


def _finish_stats(dev, t0, stats) -> dict:
    out = {"time_s": time.perf_counter() - t0}
    if dev.type == "cuda":
        out["peak_memory_bytes"] = int(torch.cuda.max_memory_allocated(dev))
    return out


def _polish(st, ops, prec, cols, blk, params, rfac, budget, log, stats):
    """The core's exact sequential epochs (``exact_epochs``, phase
    ``"polish"``) on the device.  Every visit is decided against the current
    state: the coming visits of the epoch are decided as a block, the
    block's first transfer is applied (``st_move``: sums, counts, the two
    centroids) and the visits after it are decided again.  The SSE is the
    core's running value (``compute_sse`` plus the transfers' changes).
    Returns ``(epochs, moves, converged, stop_reason, stable, n_undecided)``."""
    n, dev = st.labels.numel(), st.labels.device
    tol = float(params.get("tol", 0.0))
    mode, key = params.get("order", "reshuffle"), int(params.get("order_key", 0))
    _, _, rows = next(iter(st.data.chunks()))
    st.recompute()
    sse = st.sse()
    since = total = 0
    for ep in range(1, budget + 1):
        if mode == "reshuffle" or (mode == "permutation" and ep == 1):
            perm = _core.rng_permutations(_core.derive_seed(key, ep - 1), n, 1)[0]
            order = torch.from_numpy(perm).to(dev)
        elif ep == 1:
            order = torch.arange(n, device=dev)
        sse0, moves, p, step, scr = sse, 0, 0, _STEP, None
        while p < n:
            ri = order[p : p + step]
            scr = scr or Screen(st, prec, ops.screen, columns=cols)
            a, to, _, delta = decide(st, scr, rows, 0, ri, rfac, False, stats)
            mv = to != a
            f = torch.argmax(mv.to(torch.int8))  # the first transfer, if any
            hf, hm, hd = torch.stack([f.double(), mv[f].double(), delta[f]]).tolist()
            if not hm:
                p, step = p + ri.numel(), min(2 * step, blk)
                continue
            f = int(hf)
            st.move(rows, 0, ri[f : f + 1], a[f : f + 1], to[f : f + 1])
            st.end_pass()
            sse, moves, scr = sse + hd, moves + 1, None
            p, step = p + f + 1, min(max(_STEP, 2 * (f + 1)), blk)
        total += moves
        since += moves
        if moves == 0:
            changed = False
            if since > 0:  # eng_recompute: did a recomputation change any bit?
                old = (st.C.view(torch.int64).clone(), st.W.clone(), st.cnt.clone())
                st.recompute()
                new = (st.C.view(torch.int64), st.W, st.cnt)
                changed = not all(torch.equal(u, v) for u, v in zip(old, new, strict=True))
            since = 0
            if not changed:
                scr = Screen(st, prec, ops.screen, columns=cols)
                _, nund, _ = classify(st, scr, rfac, blk, stats)
                log.epoch("polish", ep, 0, sse)
                return ep, total, True, "converged", (1 if nund == 0 else -1), nund
        elif since * 64 >= n:
            st.recompute()
            since = 0
        if tol > 0.0 and moves > 0:
            sse = st.sse()
            if sse0 - sse <= tol * sse0:
                log.epoch("polish", ep, moves, sse)
                return ep, total, True, "tol", -1, 0
        log.epoch("polish", ep, moves, sse)
    return budget, total, False, "max_iter", -1, 0


def _cpu_polish(X, w, st, k, params, callback, mu, budget, log, info, n_moves, gpu, t0):
    """The exact polish on the CPU backend (streamed data), merged into the
    hogwild result."""

    def cb(phase, it, moves, sse):
        callback("polish", it, moves, sse)

    labels = st.labels.cpu().numpy()
    gpu.update(_finish_stats(st.labels.device, t0, {}))
    del st
    p = dict(params, algorithm="sequential", max_iter=budget)
    res = CPUBackend().run(X, w, labels, k, p, callback=None if callback is None else cb, mu=mu)
    ri = dict(res.info)
    passes = info["n_passes"]
    ri.update(info)
    ri.update(
        n_iter=passes + res.n_iter,
        n_moves=n_moves + int(ri["n_moves"]),
        n_polish=res.n_iter,
        history_moves=log.moves + list(ri["history_moves"]),
        history_sse=log.sse + list(ri["history_sse"]),
        history_phase=log.phase + ["polish"] * len(ri["history_phase"]),
        gpu=gpu,
    )
    res.n_iter = passes + res.n_iter
    res.info = ri
    return res
