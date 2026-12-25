# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
# Type stub of the compiled core (src/hartigan/_core.pyx; one module per
# ISA variant: _core_baseline, _core_x86_64_v3, _core_x86_64_v4).
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

variant: str
threading_layer: str

_F = np.float32 | np.float64

def run(
    X: npt.NDArray[_F],
    w: npt.NDArray[np.float64] | None,
    labels: npt.NDArray[np.int32],
    k: int,
    init_centers: npt.NDArray[np.float64] | None,
    params: dict[str, Any],
    callback: Callable[[str, int, int, float], Any] | None = ...,
    mu: npt.NDArray[np.float64] | None = ...,
) -> tuple[npt.NDArray[np.float64], dict[str, Any]]: ...
def kmeans_plusplus(
    X: npt.NDArray[_F],
    w: npt.NDArray[np.float64] | None,
    k: int,
    seed: int,
    n_local_trials: int,
    n_threads: int,
    mu: npt.NDArray[np.float64] | None = ...,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]: ...
def assign_nearest(
    X: npt.NDArray[_F],
    C: npt.NDArray[np.float64],
    n_threads: int,
    want_second: bool = ...,
    mu: npt.NDArray[np.float64] | None = ...,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float64], npt.NDArray[np.int32]]: ...
def pairwise_sqdist(
    X: npt.NDArray[_F], C: npt.NDArray[np.float64], n_threads: int
) -> npt.NDArray[np.float64]: ...
def refill_empty(
    X: npt.NDArray[_F],
    w: npt.NDArray[np.float64] | None,
    labels: npt.NDArray[np.int32],
    k: int,
    n_threads: int,
    key: int,
    mu: npt.NDArray[np.float64] | None = ...,
) -> int: ...
def column_mean(X: npt.NDArray[_F], n_threads: int) -> npt.NDArray[np.float64]: ...
def hartigan_classify(
    X: npt.NDArray[_F],
    w: npt.NDArray[np.float64] | None,
    labels: npt.NDArray[np.int32],
    k: int,
    shifted: bool,
    n_threads: int,
    mu: npt.NDArray[np.float64] | None = ...,
    rows: npt.NDArray[np.int64] | None = ...,
    stop_chunk: int = ...,
) -> npt.NDArray[np.uint8]: ...
def gemm_screen(
    X: npt.NDArray[_F],
    w: npt.NDArray[np.float64] | None,
    labels: npt.NDArray[np.int32],
    k: int,
    shifted: bool,
    float64: bool,
    mu: npt.NDArray[np.float64] | None = ...,
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...
def partition_moments(
    X: npt.NDArray[_F],
    w: npt.NDArray[np.float64] | None,
    labels: npt.NDArray[np.int32],
    k: int,
    n_threads: int,
    mu: npt.NDArray[np.float64] | None = ...,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...
def rng_permutations(seed: int, n: int, count: int) -> npt.NDArray[np.int64]: ...
def rng_raw(seed: int, count: int) -> npt.NDArray[np.uint64]: ...
def rng_bounded(seed: int, n: int, count: int) -> npt.NDArray[np.uint64]: ...
def derive_seed(key: int, counter: int) -> int: ...
def hogwild_schedule(
    n: int, k: int, batch_fraction: float, patience: int = ..., stall_fraction: float = ...
) -> tuple[int, int, int, int]: ...
def hogwild_draw(
    key: int, pas: int, cnt: npt.NDArray[np.int64], n: int, B: int
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.uint8]]: ...
def hogwild_ranks(
    key: int, pas: int, cnt: npt.NDArray[np.int64]
) -> tuple[npt.NDArray[np.int64], int]: ...
def hogwild_mask(key: int, pas: int, used: int, left: int, B: int) -> npt.NDArray[np.uint8]: ...
def cpu_features() -> dict[str, bool]: ...
def max_threads() -> int: ...
def wait_spin_rounds() -> int: ...
def parallel_regions() -> int: ...
