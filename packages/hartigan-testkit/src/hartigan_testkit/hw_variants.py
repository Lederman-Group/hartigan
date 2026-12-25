# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Hartigan-Wong internal switches ("flavours"), see fixtures/FLAVOURS.md.

A variant is ``qt`` (quick-transfer stage 1/0), ``live`` (live-set test
``exact`` = 1979 per-candidate, ``burkardt`` = running-best candidate,
``off``), ``cap`` (quick-transfer step cap ``none`` or ``r`` = R's
min(2**31 - 1, 50 m) with ifault 4) and ``prec`` (``f64``; ``f32`` = single precision as published).
Canonical key: ``"qt=1,live=exact,cap=r,prec=f64"``; adapter ids carry the
switches as ``<pkg>.hw[qt=1,live=exact,cap=r]`` (``prec=f64`` implied).

Named flavours:

* ``r``        = qt=1, live=exact,    cap=r,    f64 (+ R's wrapper semantics)
* ``as136``    = qt=1, live=exact,    cap=none, f32 as published (``as136_f64``: same in double)
* ``burkardt`` = qt=1, live=burkardt, cap=none, f64

The package suites test the same switch matrix against other oracles
(``hartigan/tests/hw_switch_matrix.py``: the 1979 oracle build on fixture
inputs; ``hartigan-wong/tests/test_switch_matrix.py``: the specification
model).
"""

from __future__ import annotations

import re

__all__ = ["NAMED", "VARIANTS", "parse_variant", "variant_key"]


def _v(qt: int, live: str, cap: str, prec: str = "f64") -> dict:
    return {
        "qt": qt,
        "live": live,
        "cap": cap,
        "prec": prec,
        "file": f"qt{qt}_{live}_cap{cap}_{prec}",
    }


VARIANTS: list[dict] = (
    [_v(1, live, cap) for live in ("exact", "burkardt", "off") for cap in ("r", "none")]
    + [_v(0, live, "none") for live in ("exact", "burkardt", "off")]
    + [_v(1, "exact", "none", "f32")]
)


def variant_key(v: dict) -> str:
    return f"qt={v['qt']},live={v['live']},cap={v['cap']},prec={v['prec']}"


NAMED = {
    "r": "qt=1,live=exact,cap=r,prec=f64",
    "as136": "qt=1,live=exact,cap=none,prec=f32",
    "as136_f64": "qt=1,live=exact,cap=none,prec=f64",
    "burkardt": "qt=1,live=burkardt,cap=none,prec=f64",
}


def parse_variant(spec: str) -> str:
    """``"hw[qt=1,live=exact,cap=r]"``, ``"qt=1,live=exact,cap=r"`` or a
    named flavour -> canonical key."""
    if spec in NAMED:
        return NAMED[spec]
    m = re.search(r"\[([^\]]*)\]", spec)
    body = m.group(1) if m else spec
    kv = dict(p.split("=", 1) for p in body.split(",") if p)
    kv.setdefault("prec", "f64")
    if kv.get("qt") == "0":
        kv["cap"] = "none"
    key = f"qt={kv['qt']},live={kv['live']},cap={kv['cap']},prec={kv['prec']}"
    if key not in {variant_key(v) for v in VARIANTS}:
        raise ValueError(f"unknown Hartigan-Wong variant {spec!r}")
    return key
