# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Packaging: the wheel and the sdist ship every licence file and both
fixture sets; a build without the fixtures fails loudly.

The ported scikit-learn tests are BSD-3 licensed; clause 2 requires the
notice, conditions and disclaimer in binary redistributions, so
``LICENSES/scikit-learn-BSD-3-Clause.txt`` must be in both distributions.
Builds run on a copy of the repository layout (package directory and fixtures)
in a temporary directory, from that directory (a ``build/`` directory next to
the tests cannot shadow ``python -m build``); no network, no build isolation.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent.parent
FIXTURES = HERE.parent.parent / "fixtures"
LICENSE_FILES = ["LICENSE", "LICENSES/scikit-learn-BSD-3-Clause.txt"]
PARTS = ("r_kmeans", "hw_flavours")
_IGNORE = shutil.ignore_patterns("build", "dist", "_fixtures", "*.egg-info", "__pycache__", ".*")


def _build(root: Path, pkg: Path) -> subprocess.CompletedProcess:
    pytest.importorskip("setuptools")
    pytest.importorskip("build")
    cmd = [
        sys.executable,
        "-m",
        "build",
        "--no-isolation",
        "--outdir",
        str(root / "dist"),
        str(pkg),
    ]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=root)


@pytest.fixture(scope="module")
def dists(tmp_path_factory):
    if not all((FIXTURES / p / "manifest.json").is_file() for p in PARTS):
        pytest.skip("not a repository checkout (no fixtures)")
    root = tmp_path_factory.mktemp("repo")
    pkg = root / "packages" / "hartigan-testkit"
    shutil.copytree(HERE, pkg, ignore=_IGNORE)
    for p in PARTS:
        shutil.copytree(FIXTURES / p, root / "fixtures" / p)
    r = _build(root, pkg)
    if r.returncode != 0:
        pytest.fail(f"build failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    return root / "dist"


def test_wheel_contains_licence_files_and_fixtures(dists):
    (whl,) = dists.glob("*.whl")
    names = zipfile.ZipFile(whl).namelist()
    for f in LICENSE_FILES:
        assert any(n.endswith(".dist-info/licenses/" + f) for n in names), (f, names[:20])
    for p in PARTS:
        assert f"hartigan_testkit/_fixtures/{p}/manifest.json" in names, p


def test_sdist_contains_documents_licences_and_fixtures(dists):
    (sd,) = dists.glob("*.tar.gz")
    with tarfile.open(sd) as t:
        names = t.getnames()
    for f in LICENSE_FILES:
        assert any(n.endswith("/" + f) for n in names), f
    for f in ("CHANGELOG.md", "PROVENANCE.md", "TESTS_PORTED.md"):
        assert any(n.endswith("/" + f) for n in names), f
    for p in PARTS:
        assert any(n.endswith(f"/_fixtures/{p}/manifest.json") for n in names), p


def test_detached_package_directory_does_not_build(tmp_path):
    """A copy of the package directory alone (no fixtures) must not produce
    a wheel without the oracle manifests."""
    pkg = tmp_path / "pkg"
    shutil.copytree(HERE, pkg, ignore=_IGNORE)
    r = _build(tmp_path, pkg)
    assert r.returncode != 0
    assert "fixtures are missing" in r.stdout + r.stderr
    assert not list((tmp_path / "dist").glob("*.whl"))
