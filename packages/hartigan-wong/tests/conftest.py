# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Shared helpers of the hartigan-wong tests.

The golden tests need the oracle fixtures of the repository (bundled with
``hartigan-testkit``); they are skipped when the testkit is not installed --
unless the environment variable ``HK_REQUIRE_FIXTURES=1`` is set (CI, wheel
tests): then a missing testkit or fixture set is an error.
Live R tests need ``Rscript`` with ``jsonlite`` (``$HK_RSCRIPT`` or the
testkit's discovery) and the oracle-differential tests the run-only builds
of the published AS 136 (not distributed; ``$HK_ORACLE_DIR``,
``$HK_ORACLE_BUILD``); both are skipped otherwise.

Platforms: the R fixtures were recorded on x86-64 Linux, where R's
extended-precision sums (``totss``, ``tot.withinss``) use the x87 80-bit
``long double``.  This package uses the C ``long double`` of its own build,
like R.  Where that is x87 (``LDBL_X87``) the golden tests compare these sums
bit for bit; elsewhere (MSVC: binary64; Linux aarch64: binary128; macOS arm64:
binary64) with the spec's tolerance ([HW-27]: relative 1e-12, ``betweenss``
absolute ``1e-12 * totss``).  Everything else is compared bit for bit on every
platform.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))  # spec_model, helpers

try:
    import hartigan_testkit  # noqa: F401
    from hartigan_testkit.fixtures import fixtures_dir

    HAVE_FIXTURES = fixtures_dir(required=False) is not None
except (ImportError, OSError):  # pragma: no cover - testkit/fixtures missing
    HAVE_FIXTURES = False

needs_fixtures = pytest.mark.skipif(
    not HAVE_FIXTURES, reason="oracle fixtures not available (install hartigan-testkit)"
)

#: this build's C ``long double`` is the x87 extended format of the fixtures
LDBL_X87 = __import__("hartigan_wong._engine", fromlist=["x"]).long_double_digits() == 64
#: [HW-27] tolerances for platforms with another extended format
SUMMARY_RTOL = 1e-12


def pytest_sessionstart(session):
    if os.environ.get("HK_REQUIRE_FIXTURES", "") not in ("", "0") and not HAVE_FIXTURES:
        raise pytest.UsageError(
            "HK_REQUIRE_FIXTURES is set but the oracle fixtures are not available: "
            "install hartigan-testkit (packages/hartigan-testkit of the repository) "
            "or set HARTIGAN_TESTKIT_FIXTURES"
        )


def check_summaries(res, totss: float, tot_withinss: float, exact: bool | None = None) -> None:
    """[HW-27]: ``totss``, ``tot.withinss`` and ``betweenss`` against R's
    values -- bit for bit when this build's ``long double`` is R's (``exact``
    defaults to ``LDBL_X87``, the format of the fixtures), otherwise within
    the spec's tolerances.  ``betweenss`` is always ``totss - tot.withinss``
    (one binary64 subtraction)."""
    if exact is None:
        exact = LDBL_X87
    assert res.betweenss == res.totss - res.tot_withinss
    if exact:
        assert res.totss == totss
        assert res.tot_withinss == tot_withinss
        return
    assert res.totss == pytest.approx(totss, rel=SUMMARY_RTOL, abs=0)
    assert res.tot_withinss == pytest.approx(tot_withinss, rel=SUMMARY_RTOL, abs=0)
    assert abs(res.betweenss - (totss - tot_withinss)) <= SUMMARY_RTOL * abs(totss)


def rscript() -> str | None:
    env = os.environ.get("HK_RSCRIPT")
    if env:
        return env
    try:
        from hartigan_testkit.builtin_adapters import find_rscript
    except ImportError:  # pragma: no cover
        import shutil

        return shutil.which("Rscript")
    return find_rscript()


def r_has_jsonlite(path: str) -> bool:
    """True if ``path`` runs and has the ``jsonlite`` package (used by the
    live batches of ``r_batch.py``)."""
    try:
        out = subprocess.run(
            [path, "--vanilla", "-e", 'cat(requireNamespace("jsonlite", quietly = TRUE))'],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return out.returncode == 0 and out.stdout.strip().endswith("TRUE")


def live_rscript() -> str | None:
    """``rscript()`` if it can run the live batches, else ``None``."""
    path = rscript()
    return path if path and r_has_jsonlite(path) else None


def oracle_available() -> bool:
    try:
        from hartigan_testkit.builtin_adapters import OracleHWAdapter
        from hartigan_testkit.hw_variants import VARIANTS
    except ImportError:  # pragma: no cover
        return False
    return all(OracleHWAdapter(v).available()[0] for v in VARIANTS)


def make_problem(rng: np.random.Generator, kind: str, m: int, d: int) -> np.ndarray:
    """Small datasets: generic Gaussian, small integers (exact ties and
    duplicates), repeated rows, rounding-level near-duplicates."""
    if kind == "gauss":
        return rng.normal(size=(m, d)) * rng.uniform(0.5, 3)
    if kind == "int":
        return rng.integers(0, 3, size=(m, d)).astype(np.float64)
    if kind == "dups":
        base = rng.normal(size=(max(2, m // 3), d))
        return base[rng.integers(0, len(base), m)]
    if kind == "neardup":
        return 1e4 + 1e-12 * rng.normal(size=(m, d))
    raise ValueError(kind)
