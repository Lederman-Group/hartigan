# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""The data on the device: lossless storage, resident or streamed in chunks.

The engine reads a data row as the CPU core does: ``fl64(x) - mu`` for
float32 input (``mu``: the centring offset), ``x`` for float64 input.  Rows
are stored in the input's format; an explicit narrower ``storage`` (uint8,
float16, bfloat16; e.g. uint8 for SIFT descriptors given as float32) is
checked on every value, block by block (on the device when the input fits
there), and refused unless every value converts back exactly.  The storage
never changes a result, only memory and speed.

Placement: ``"resident"`` keeps all rows on the device; ``"streamed"`` keeps
them in host memory and copies one chunk at a time (every pass reads all
chunks once, in index order).  ``"auto"`` streams when the rows would take
more than half of the free device memory.
"""

from __future__ import annotations

import contextlib

import numpy as np
import torch

from ._ops import SSE_CHUNK

STORAGES = {
    "uint8": torch.uint8,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
}
_BLOCK = 1 << 22  # values per check (bounded temporary memory)


def _fits(x: torch.Tensor, dtype: torch.dtype) -> bool:
    """Whether every value of ``x`` is representable in ``dtype`` (bit for
    bit after conversion back: the sign of zero included)."""
    if dtype == torch.uint8:
        return bool(((x >= 0) & (x <= 255) & (x == torch.round(x)) & ~torch.signbit(x)).all())
    return bool((x.to(dtype).to(x.dtype) == x).all())


def choose_storage(x: torch.Tensor, storage: str | None) -> torch.dtype:
    """The storage format of the values ``x`` (float32 or float64): their own
    (``None``), or ``storage`` after a check of every value."""
    if storage is None:
        return x.dtype
    if storage not in STORAGES:
        raise ValueError(f"storage must be None or one of {sorted(STORAGES)}; got {storage!r}")
    dt = STORAGES[storage]
    flat = x.reshape(-1)
    if dt != x.dtype and not all(
        _fits(flat[lo : lo + _BLOCK], dt) for lo in range(0, flat.numel(), _BLOCK)
    ):
        raise ValueError(f"storage={storage!r} would change the data (not lossless)")
    return dt


class DeviceData:
    """Rows, weights and centring offset of one problem on ``device``."""

    def __init__(
        self,
        X: np.ndarray,
        w: np.ndarray | None,
        mu: np.ndarray | None,
        device: torch.device,
        storage: str | None = None,
        placement: str = "auto",
        chunk_rows: int | None = None,
    ) -> None:
        self.n, self.d = X.shape
        self.device = device
        self.mu = None if mu is None else torch.from_numpy(np.asarray(mu, np.float64)).to(device)
        self.w = None if w is None else torch.from_numpy(np.asarray(w, np.float64)).to(device)
        if placement not in ("auto", "resident", "streamed"):
            raise ValueError(f"placement must be 'auto', 'resident' or 'streamed': {placement!r}")
        free = torch.cuda.mem_get_info(device)[0] if device.type == "cuda" else 1 << 30
        host = torch.from_numpy(X)
        if (storage is not None and device.type == "cuda" and placement != "streamed"
                and host.nbytes <= 0.45 * free):  # fmt: skip
            host = host.to(device)  # the check and the narrowing on the device
        self.dtype = choose_storage(host, storage)
        host = host.to(self.dtype)
        if placement == "auto":
            placement = "streamed" if self.nbytes > free // 2 else "resident"
        self.placement = placement
        if placement == "resident":
            self._rows = host.to(device)
            self.bounds = [(0, self.n)]
            return
        if chunk_rows is None:  # chunks of <= 1 GiB (two on the device at a time)
            chunk_rows = min(free // 8, 1 << 30) // max(1, self.d * self.dtype.itemsize)
        step = max(SSE_CHUNK, chunk_rows // SSE_CHUNK * SSE_CHUNK)
        self._rows = host
        if device.type == "cuda":
            with contextlib.suppress(RuntimeError):  # no page-locked memory: pageable copies
                self._rows = host.pin_memory()
        self.bounds = [(lo, min(self.n, lo + step)) for lo in range(0, self.n, step)]

    @property
    def nbytes(self) -> int:
        return self.n * self.d * self.dtype.itemsize

    def chunks(self):
        """``(lo, hi, rows)`` over the row chunks in index order, ``rows`` on
        the device (streamed chunks: the next one is copied while the
        current one is processed)."""
        if self.placement == "resident":
            yield 0, self.n, self._rows
            return
        nxt = self._fetch(0)
        for c, (lo, hi) in enumerate(self.bounds):
            cur = nxt
            if self.device.type == "cuda":
                torch.cuda.current_stream(self.device).wait_stream(self._stream)
            nxt = self._fetch(c + 1) if c + 1 < len(self.bounds) else None
            yield lo, hi, cur

    def _fetch(self, c: int) -> torch.Tensor:
        lo, hi = self.bounds[c]
        src = self._rows[lo:hi]
        if self.device.type != "cuda":
            return src
        if not hasattr(self, "_stream"):
            self._stream = torch.cuda.Stream(self.device)
        self._stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self._stream):
            out = src.to(self.device, non_blocking=True)
        out.record_stream(torch.cuda.current_stream(self.device))
        return out
