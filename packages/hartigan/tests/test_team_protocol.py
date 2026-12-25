# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Concurrency checks of the native thread team (``_hk_sync.h``,
``_hk_team.h``, ``_hk_pool.h``) through ``tools/concurrency/run_checks.sh``:
the HKC_TEAM_DEBUG
usage-rule checks, delay-injected native and ThreadSanitizer stress of the
team and of the pool (futex and condition-variable waits), GenMC model
checking with liveness (RC11 and IMM; skipped without a ``genmc`` binary,
see ``$GENMC``), a compile check of the Windows / macOS branches (skipped
without ``zig``) and package builds with the debug checks and with the
condition-variable fallback.  They need a source checkout, bash and a C
compiler; the same script is the Linux CI job's entry point."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "concurrency" / "run_checks.sh"
HEADER = ROOT / "src" / "hartigan" / "_hk_team.h"

pytestmark = [
    pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux checks"),
    pytest.mark.skipif(
        not (SCRIPT.exists() and HEADER.exists()), reason="needs the source checkout"
    ),
    pytest.mark.skipif(
        shutil.which("bash") is None or shutil.which(os.environ.get("CC", "cc")) is None,
        reason="needs bash and a C compiler",
    ),
]


def _run(check, tmp_path, timeout, **env):
    e = dict(os.environ, **env)
    out = subprocess.run(
        ["bash", str(SCRIPT), check, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=e,
    )
    text = out.stdout + out.stderr
    assert out.returncode == 0, text
    assert "FAIL" not in out.stdout, text
    if f"SKIP {check}" in out.stdout:
        pytest.skip(out.stdout.strip().splitlines()[-2])
    return text


def test_usage_rule_violations_abort_in_debug_builds(tmp_path):
    text = _run("misuse", tmp_path, 300)
    assert "PASS misuse" in text


def test_fork_child_reinitialises_condvar_buckets(tmp_path):
    """With the condition-variable waits, every module's
    buckets are re-initialised in a fork child (otherwise a parent thread
    inside a bucket's critical section at fork time would hang the child)."""
    text = _run("fork", tmp_path, 900)
    assert "PASS fork condvar: fork_condvar: 20 rounds, 0 failed" in text


@pytest.mark.slow
def test_delay_injected_stress(tmp_path):
    text = _run("stress", tmp_path, 1800, HKC_STRESS_ROUNDS="200", HKC_STRESS_SEEDS="2")
    assert text.count("PASS stress") == 8


@pytest.mark.slow
def test_delay_injected_tsan_stress(tmp_path):
    text = _run("tsan", tmp_path, 1800, HKC_STRESS_ROUNDS="150", HKC_STRESS_SEEDS="2")
    assert text.count("PASS tsan") == 8


@pytest.mark.slow
def test_genmc_model_check(tmp_path):
    text = _run("genmc", tmp_path, 4 * 3600, GENMC_TIMEOUT="900")
    # spin model: 5 protocol + 2 blocking team + 4 pool configurations (one
    # with the shrink policy) and 4 weakened variants; futex model: 2 team +
    # 3 pool configurations and 3 weakened variants; each under RC11 and IMM.
    # A correct configuration may hit the time limit (TIMEOUT, no error
    # found); every weakened variant must be detected.
    assert text.count("PASS genmc") + text.count("TIMEOUT genmc") == 2 * (11 + 4 + 5 + 3)
    assert text.count(" detected: Error") == 2 * (4 + 3)


@pytest.mark.slow
def test_cross_platform_branches_compile(tmp_path):
    text = _run("cross", tmp_path, 900)
    assert text.count("PASS cross") == 12


@pytest.mark.slow
@pytest.mark.skipif(
    any(importlib.util.find_spec(m) is None for m in ("pip", "mesonpy", "Cython")),
    reason="builds the package: needs pip, meson-python and Cython in this environment",
)
def test_package_with_condvar_waits(tmp_path):
    """The portable condition-variable fallback, built into the package."""
    text = _run("package_condvar", tmp_path, 3600, PYTHON=sys.executable)
    assert "PASS package_condvar: backend condvar" in text
