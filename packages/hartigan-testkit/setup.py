# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Build hooks: bundle the repository's R oracle fixtures into the wheel/sdist.

The fixtures live at ``<repository>/fixtures/{r_kmeans,hw_flavours}`` (with their
generator scripts).  When building from the repository, ``build_py`` copies the
two data directories into ``hartigan_testkit/_fixtures/``; ``sdist`` copies
them into the source tree of the archive, so a wheel built from the sdist
contains them too.  ``hartigan_testkit.fixtures.fixtures_dir`` finds them
there when neither ``$HARTIGAN_TESTKIT_FIXTURES`` nor a repository checkout is
available.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist

HERE = Path(__file__).resolve().parent
REPO_FIXTURES = HERE.parent.parent / "fixtures"
PARTS = ("r_kmeans", "hw_flavours")


def _copy(dest: Path) -> None:
    for part in PARTS:
        src = REPO_FIXTURES / part
        if not (src / "manifest.json").is_file():
            continue
        target = dest / part
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(src, target)


def _require_fixtures(dest: Path) -> None:
    """Fail the build unless ``dest`` holds both fixture sets complete: each
    manifest and every case file it lists (a detached copy of the package
    directory has neither)."""
    for part in PARTS:
        manifest = dest / part / "manifest.json"
        if not manifest.is_file():
            raise RuntimeError(
                f"hartigan-testkit: the {part} fixtures are missing ({manifest}); build from "
                "the repository or from the sdist, not from a copy of the package directory"
            )
        missing = [c for c in json.loads(manifest.read_text())["cases"]
                   if not (dest / part / f"{c}.npz").is_file()]  # fmt: skip
        if missing:
            raise RuntimeError(f"hartigan-testkit: {part} fixture files missing: {missing[:5]}")


class BuildPy(build_py):
    def run(self) -> None:
        super().run()
        dest = Path(self.build_lib) / "hartigan_testkit" / "_fixtures"
        if (REPO_FIXTURES / "r_kmeans" / "manifest.json").is_file():
            _copy(dest)
        else:  # building from an sdist that already bundles them
            bundled = HERE / "src" / "hartigan_testkit" / "_fixtures"
            if bundled.is_dir():
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.copytree(bundled, dest)
        _require_fixtures(dest)


class SDist(sdist):
    def make_release_tree(self, base_dir: str, files: list[str]) -> None:
        super().make_release_tree(base_dir, files)
        dest = Path(base_dir) / "src" / "hartigan_testkit" / "_fixtures"
        _copy(dest)
        _require_fixtures(dest)


setup(cmdclass={"build_py": BuildPy, "sdist": SDist})
