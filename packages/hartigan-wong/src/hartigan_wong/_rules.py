# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""R's rules around the algorithm, shared with ``hartigan``.

The quick-transfer step limits (spec [HW-17], [HW-23]), R's wrapper
messages ([HW-22]), the fault codes' stop reasons and the live-set rule
names.  Private, but stable within a minor version: ``hartigan`` (which pins
``hartigan-wong>=0.1.0a1,<0.2``) imports these instead of keeping its own
copies, so that both packages behave and speak like R identically.
"""

from __future__ import annotations

#: the largest R / Fortran integer; R's cap and the safety limit saturate here
INT_MAX = 2**31 - 1
#: R's quick-transfer step cap per point: ``C = min(INT_MAX, 50 m)``
R_CAP_STEPS_PER_POINT = 50
#: default safety limit of a quick-transfer stage per point
#: (``S = min(INT_MAX, 1000 m)``)
SAFETY_STEPS_PER_POINT = 1000

#: live-set rules: 1979, Burkardt's ASA136, none
LIVE_SETS = ("exact", "burkardt", "off")

#: ``stop_reason`` of the fault codes of a completed run
STOP_REASONS = {
    0: "converged",
    2: "max_iter",
    4: "quick_transfer_cap",
    5: "quick_transfer_safety_limit",
}

# R's stats::kmeans messages, verbatim
R_NOT_DISTINCT = "initial centers are not distinct"
R_MORE_CENTERS = "more cluster centers than data points"
R_K_RANGE = "number of cluster centres must lie between 1 and nrow(x)"
R_ITER_MAX = "'iter.max' must be positive"
R_NCOL = "must have same number of columns in 'x' and 'centers'"
R_EMPTY = "empty cluster: try a better set of initial centers"


def r_cap_steps(m: int) -> int:
    """R's quick-transfer step cap for ``m`` points: ``min(2**31 - 1, 50 m)``."""
    return min(INT_MAX, R_CAP_STEPS_PER_POINT * int(m))


def safety_steps(m: int) -> int:
    """The default safety limit of a quick-transfer stage for ``m`` points:
    ``min(2**31 - 1, 1000 m)``."""
    return min(INT_MAX, SAFETY_STEPS_PER_POINT * int(m))


def r_not_converged(iter_max: int) -> str:
    """R's warning for fault 2."""
    return f"did not converge in {iter_max} iteration" + ("" if iter_max == 1 else "s")


def r_cap_exceeded(cap: int) -> str:
    """R's warning for fault 4."""
    return f"Quick-TRANSfer stage steps exceeded maximum (= {cap})"
