# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Wheel / sdist build check (slow; needs the source tree, ``build``,
``meson-python`` and Cython; the sdist is made by ``meson dist`` from the git
checkout, so only committed files are included)."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _git_checkout() -> bool:
    """``meson dist`` (the sdist) works only in a git checkout, not in an
    unpacked sdist or an exported tree."""
    if shutil.which("git") is None:
        return False
    proc = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--is-inside-work-tree"],
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0 and proc.stdout.strip() == "true"


pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not (ROOT / "pyproject.toml").is_file() or not (ROOT / "src").is_dir(),
        reason="source tree not available",
    ),
    pytest.mark.skipif(
        any(importlib.util.find_spec(m) is None for m in ("build", "mesonpy", "Cython")),
        reason="build, meson-python or Cython not installed",
    ),
    pytest.mark.skipif(not _git_checkout(), reason="the sdist needs a git checkout"),
]


def test_wheel_and_sdist_build(tmp_path):
    out = tmp_path / "dist"
    proc = subprocess.run(
        [sys.executable, "-m", "build", "--no-isolation", "--outdir", str(out), str(ROOT)],
        capture_output=True,
        text=True,
        cwd=tmp_path,  # a build/ directory in the caller's directory would shadow `build`
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    (sdist,) = out.glob("hartigan_wong-*.tar.gz")
    (wheel,) = out.glob("hartigan_wong-*.whl")

    with tarfile.open(sdist) as tf:
        names = {n.split("/", 1)[1] for n in tf.getnames() if "/" in n}
    for f in (
        "LICENSE",
        "README.md",
        "PROVENANCE.md",
        "CHANGELOG.md",
        "pyproject.toml",
        "meson.build",
        "src/hartigan_wong/_engine.pyx",
        "src/hartigan_wong/_kernels.h",
        "src/hartigan_wong/meson.build",
        "tests/conftest.py",
        "tests/spec_model.py",
        "tests/test_fast_distances.py",
        "src/hartigan_wong/_engine.pyi",
    ):
        assert f in names, f

    with zipfile.ZipFile(wheel) as zf:
        names = set(zf.namelist())
        entry_points = next(
            zf.read(n).decode() for n in names if n.endswith(".dist-info/entry_points.txt")
        )
    assert any(n.startswith("hartigan_wong/_engine.") for n in names)
    for f in (
        "__init__.py",
        "_api.py",
        "_flavours.py",
        "_testkit_adapters.py",
        "engine.py",
        "py.typed",
        "_engine.pyi",
    ):
        assert f"hartigan_wong/{f}" in names, f
    assert any(n.endswith(".dist-info/licenses/LICENSE") for n in names)
    assert "hartigan_testkit.adapters" in entry_points
    assert "hartigan_wong._testkit_adapters:hartigan_testkit_adapters" in entry_points
