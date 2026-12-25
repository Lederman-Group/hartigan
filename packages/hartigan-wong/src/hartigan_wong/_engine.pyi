# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
# Type stub of the compiled engine (src/hartigan_wong/_engine.pyx).
from typing import Any, Final, Literal

import numpy as np
import numpy.typing as npt

LIVE_OFF: Final[int]
LIVE_EXACT: Final[int]
LIVE_BURKARDT: Final[int]
FAST_SINGLE_MIN_D: int
FAST_SCAN_MIN_D: int
FAST_SCAN_MAX_K: tuple[int, int]
FAST_SCAN_ANY_K_D: tuple[int, int]

_Float = np.float32 | np.float64
SimdLevel = Literal["scalar", "sse2/neon", "avx2", "avx512"]

def run(
    X: npt.NDArray[_Float],
    centers: npt.NDArray[_Float],
    iter_max: int,
    quick_transfer: bool = ...,
    live_sets: int = ...,
    qtran_cap: int = ...,
    safety_limit: int = ...,
    *,
    fast_distances: bool | Literal["auto", "single"] = ...,
    fast_error_scale: float = ...,
    history: bool = ...,
    mu: npt.ArrayLike | None = ...,
) -> dict[str, Any]: ...
def single_cluster_r(
    X: npt.NDArray[_Float],
    precision: npt.DTypeLike | None = ...,
) -> tuple[npt.NDArray[_Float], npt.NDArray[_Float]]: ...
def long_double_sum(a: npt.NDArray[np.float64]) -> float: ...
def long_double_digits() -> int: ...
def column_major_sq_sum_r(X: npt.NDArray[_Float]) -> float: ...
def all_finite(a: npt.NDArray[_Float]) -> bool: ...
def simd_level() -> SimdLevel: ...
def set_simd_level(level: SimdLevel | None = ...) -> SimdLevel: ...
def kernels_vectorized() -> bool: ...
def _set_scratch_bytes(nbytes: int) -> int: ...
def _aligned_zeros(n: int, dt: Any) -> npt.NDArray[Any]: ...
