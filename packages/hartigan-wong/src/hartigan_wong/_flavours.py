# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Flavours: frozen presets of the engine switches plus the reporting rules.

The switches are those of ``specs/HARTIGAN_WONG_SPEC.md`` section 1:
``quick_transfer``, ``live_sets``, ``qtran_cap`` and ``precision``; two more
fields describe the behaviour around the algorithm: ``wrapper`` (R's
``stats::kmeans`` checks, messages and ``iter`` convention, or the faults of
the published program) and ``safety_limit`` (the safety stop of a
quick-transfer stage, spec [HW-17]: an uncapped stage can otherwise cycle
forever on rounding-level transfers, ``FLAVOURS.md`` D1).
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass, replace
from typing import Any

from ._rules import (
    INT_MAX,
    LIVE_SETS,
    R_CAP_STEPS_PER_POINT,
    SAFETY_STEPS_PER_POINT,
    r_cap_steps,
    safety_steps,
)

__all__ = [
    "FLAVOURS",
    "INT_MAX",
    "LIVE_SETS",
    "R_CAP_STEPS_PER_POINT",
    "SAFETY_STEPS_PER_POINT",
    "Flavour",
    "resolve_flavour",
]

PRECISIONS = ("float64", "float32")
WRAPPERS = ("r", "fortran")
#: largest explicit step limit / cap accepted (the engine counts in a signed
#: 64-bit integer)
_MAX_STEPS = 2**62


@dataclass(frozen=True)
class Flavour:
    """A complete, frozen description of one Hartigan-Wong variant.

    Parameters
    ----------
    name : str
        Label used in results and messages.
    quick_transfer : bool
        Run the quick-transfer stage after every optimal-transfer pass.
    live_sets : {"exact", "burkardt", "off"}
        Which clusters a point is tested against in the optimal-transfer pass:
        the 1979 rule (``"exact"``), Burkardt's rule (liveness of the running
        best cluster; can stop at a partition that is not a Hartigan fixed
        point), or every cluster (``"off"``).
    qtran_cap : None, "r" or int >= 1
        Step cap of one quick-transfer stage: R's ``min(2**31 - 1, 50 * m)``
        (``"r"``), a number of steps (at most ``2**62``), or none.  When it
        is reached the run stops with ``ifault = 4`` and a warning.
    precision : {"float64", "float32"}
        Working arithmetic (binary64, or binary32 as in the published 1979
        program: the data are rounded to float32 first).
    wrapper : {"r", "fortran"}
        ``"r"``: R's ``stats::kmeans`` behaviour around the algorithm (input
        checks and error messages, ``k = 1`` gives the single cluster, ``iter``
        is ``iter_max + 1`` when the iteration limit is hit).  ``"fortran"``:
        the faults of the published program (``k`` out of range and an empty
        initial cluster raise ``HartiganWongError``; ``iter`` is the iteration
        index at exit; ``ifault`` 0 on success, see the README).
    safety_limit : "auto", None or int >= 1
        Stop (``ifault = 5``, warning) when one quick-transfer stage reaches
        this many steps.  ``"auto"`` (default): ``S = min(2**31 - 1, 1000 * m)``
        whenever the quick-transfer stage is on, *whatever* the cap (spec
        [HW-17]; both limits are checked before every quick visit and the cap
        wins a tie, so R's cap, which is never above ``S``, is unaffected).
        An int (at most ``2**62``) replaces ``S``; ``None`` switches it off --
        an uncapped stage may then never end on near-duplicate data.  Runs
        with a non-default safety limit are outside the spec's conformance
        domain when the limit is reached.
    """

    name: str
    quick_transfer: bool = True
    live_sets: str = "exact"
    qtran_cap: Any = "r"
    precision: str = "float64"
    wrapper: str = "r"
    safety_limit: Any = "auto"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("Flavour.name must be a str")
        if not isinstance(self.quick_transfer, bool):
            raise TypeError(f"quick_transfer must be a bool; got {self.quick_transfer!r}")
        if self.live_sets not in LIVE_SETS:
            raise ValueError(f"live_sets must be one of {LIVE_SETS}; got {self.live_sets!r}")
        if not _cap_ok(self.qtran_cap, ("r",)):
            raise ValueError(
                f"qtran_cap must be None, 'r' or an int in [1, 2**62]; got {self.qtran_cap!r}"
            )
        if self.precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}; got {self.precision!r}")
        if self.wrapper not in WRAPPERS:
            raise ValueError(f"wrapper must be one of {WRAPPERS}; got {self.wrapper!r}")
        if not _cap_ok(self.safety_limit, ("auto",)):
            raise ValueError(
                f"safety_limit must be 'auto', None or an int in [1, 2**62]; "
                f"got {self.safety_limit!r}"
            )

    # ---- resolved step limits ------------------------------------------------
    def cap_steps(self, m: int) -> int:
        """The quick-transfer step cap for ``m`` points (0 = none); R's is
        ``min(2**31 - 1, 50 m)`` (spec [HW-17], [HW-23])."""
        if self.qtran_cap is None or not self.quick_transfer:
            return 0
        if isinstance(self.qtran_cap, str):
            return r_cap_steps(m)
        return int(self.qtran_cap)

    def safety_steps(self, m: int) -> int:
        """The safety limit for ``m`` points (0 = none): with ``"auto"``,
        ``min(2**31 - 1, 1000 m)`` whenever the quick-transfer stage is on,
        for every cap setting (spec [HW-17])."""
        if self.safety_limit is None or not self.quick_transfer:
            return 0
        if isinstance(self.safety_limit, str):
            return safety_steps(m)
        return int(self.safety_limit)

    def variant_key(self) -> str:
        """The hartigan-testkit key of the switch combination."""
        cap = "none" if self.qtran_cap is None else ("r" if self.qtran_cap == "r" else "int")
        if not self.quick_transfer:
            cap = "none"
        prec = "f64" if self.precision == "float64" else "f32"
        return f"qt={int(self.quick_transfer)},live={self.live_sets},cap={cap},prec={prec}"

    def replace(self, **changes: Any) -> Flavour:
        """A copy with some fields changed (``dataclasses.replace``)."""
        return replace(self, **changes)


def _cap_ok(v: Any, words: tuple[str, ...]) -> bool:
    if v is None:
        return True
    if isinstance(v, str):
        return v in words
    return isinstance(v, numbers.Integral) and not isinstance(v, bool) and 1 <= int(v) <= _MAX_STEPS


#: The named flavours.  ``"r"`` reproduces ``stats::kmeans(algorithm =
#: "Hartigan-Wong")``; ``"1979"`` is the published algorithm in binary64
#: (no step cap); ``"1979-f32"`` the same in binary32 as published;
#: ``"burkardt"`` Burkardt's live-set rule (for comparison only).
FLAVOURS: dict[str, Flavour] = {
    "r": Flavour("r"),
    "1979": Flavour("1979", qtran_cap=None, wrapper="fortran"),
    "1979-f32": Flavour("1979-f32", qtran_cap=None, wrapper="fortran", precision="float32"),
    "burkardt": Flavour("burkardt", live_sets="burkardt", qtran_cap=None, wrapper="fortran"),
}


def resolve_flavour(flavour: str | Flavour) -> Flavour:
    if isinstance(flavour, Flavour):
        return flavour
    if isinstance(flavour, str) and flavour in FLAVOURS:
        return FLAVOURS[flavour]
    raise ValueError(f"flavour must be one of {sorted(FLAVOURS)} or a Flavour; got {flavour!r}")
