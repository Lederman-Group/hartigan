# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""hartigan-testkit adapters (entry point group ``hartigan_testkit.adapters``).

``hartigan_gpu.hogwild`` and ``hartigan_gpu.hogwild_polish``: hartigan's own
adapters of ``algorithm="hogwild"`` with ``backend="cuda"``.  Their
capabilities are the CPU adapters': the backend makes the same decisions.
Without a usable CUDA device no adapter is registered.
"""

from __future__ import annotations

import dataclasses

from ._backend import _cuda_ready


def hartigan_testkit_adapters() -> list:
    if not _cuda_ready():
        return []
    from hartigan._testkit_adapters import hartigan_testkit_adapters as cpu_adapters

    out = []
    for a in cpu_adapters():
        if a.id not in ("hartigan.hogwild", "hartigan.hogwild_polish"):
            continue
        a.id = "hartigan_gpu" + a.id[len("hartigan") :]
        a.package = "hartigan_gpu"
        a.fixed = dict(a.fixed, backend="cuda")
        a.description += " (CUDA backend)"
        a.capabilities = dataclasses.replace(
            a.capabilities, notes="hartigan's hogwild adapter on backend='cuda'"
        )
        out.append(a)
    return out
