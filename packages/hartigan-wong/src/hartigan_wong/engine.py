# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Low-level access to the compiled engine (for sibling packages and experts).

:func:`run` executes the algorithm with raw switches and no input validation
beyond shapes and dtypes; the working precision is the dtype of ``centers``
(float64 or float32); ``X`` has the same dtype, or is float32 with float64
centres (rows read as ``fl(fl64(x) - mu)`` without a copy).  Fault codes: 0
converged, 1 empty initial cluster, 2 iteration limit, 3 ``k`` out of range,
4 quick-transfer step cap, 5 safety limit.  Most users want
:func:`hartigan_wong.kmeans_hw`.

:func:`simd_level` / :func:`set_simd_level` report / select the vector width
of the distance kernels (chosen at import from the CPU; results never depend
on it); :func:`long_double_digits` reports the C ``long double`` format of
this build (it determines R-exactness of ``totss`` / ``tot_withinss``);
:func:`long_double_sum` is the sum used for ``tot_withinss``.
"""

from ._engine import (
    LIVE_BURKARDT,
    LIVE_EXACT,
    LIVE_OFF,
    long_double_digits,
    long_double_sum,
    run,
    set_simd_level,
    simd_level,
)

__all__ = [
    "LIVE_BURKARDT",
    "LIVE_EXACT",
    "LIVE_OFF",
    "long_double_digits",
    "long_double_sum",
    "run",
    "set_simd_level",
    "simd_level",
]
