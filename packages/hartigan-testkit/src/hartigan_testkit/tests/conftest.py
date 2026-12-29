# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Shared configuration of the conformance tests.

* hypothesis profiles: ``hk-ci`` (PR profile, 40 examples) and
  ``hk-thorough`` (nightly profile, 2000 examples); chosen by the plugin from
  ``--hk-profile`` unless ``$HK_HYPOTHESIS_PROFILE`` is set.
* ``global_random_seed``: the scikit-learn convention used by the ported
  tests.  ``$SKLEARN_TESTS_GLOBAL_RANDOM_SEED`` (or ``$HK_GLOBAL_RANDOM_SEED``)
  may be an int, ``a-b`` (inclusive range) or ``all`` (0..99); default 42.
"""

from __future__ import annotations

import os

from hypothesis import HealthCheck, settings

_SUPPRESS = [HealthCheck.too_slow]
if hasattr(HealthCheck, "differing_executors"):  # not in older hypothesis 6.x
    _SUPPRESS.append(HealthCheck.differing_executors)

settings.register_profile(
    "hk-ci",
    max_examples=40,
    deadline=None,
    print_blob=True,  # a failure prints @reproduce_failure (kept in CI logs)
    suppress_health_check=_SUPPRESS,
)
settings.register_profile(
    "hk-thorough",
    max_examples=2000,
    deadline=None,
    print_blob=True,
    suppress_health_check=_SUPPRESS,
)
settings.load_profile(os.environ.get("HK_HYPOTHESIS_PROFILE", "hk-ci"))


def _seeds() -> list[int]:
    raw = os.environ.get("HK_GLOBAL_RANDOM_SEED") or os.environ.get(
        "SKLEARN_TESTS_GLOBAL_RANDOM_SEED"
    )
    if not raw:
        return [42]
    if raw == "all":
        return list(range(100))
    if "-" in raw:
        a, b = raw.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(raw)]


def pytest_generate_tests(metafunc):
    if "global_random_seed" in metafunc.fixturenames:
        metafunc.parametrize("global_random_seed", _seeds())
