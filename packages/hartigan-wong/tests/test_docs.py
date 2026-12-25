# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""The README's Python examples and the package docstring run."""

from __future__ import annotations

import doctest
import re
from pathlib import Path

import pytest

import hartigan_wong

README = Path(__file__).resolve().parents[1] / "README.md"


def test_package_doctest():
    res = doctest.testmod(hartigan_wong, verbose=False)
    assert res.attempted >= 1 and res.failed == 0


@pytest.mark.skipif(not README.is_file(), reason="README not available (installed package)")
def test_readme_python_blocks_run():
    blocks = re.findall(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), flags=re.S)
    assert blocks
    for code in blocks:
        exec(compile(code, str(README), "exec"), {})


@pytest.mark.skipif(not README.is_file(), reason="README not available (installed package)")
def test_readme_links_are_absolute():
    """The README is the PyPI page; relative links break there."""
    links = re.findall(r"\]\(([^)]+)\)", README.read_text(encoding="utf-8"))
    assert links
    for url in links:
        assert url.startswith("https://github.com/lederman-group/hartigan/"), url


@pytest.mark.skipif(not README.is_file(), reason="README not available (installed package)")
def test_readme_states_cap_and_safety_limit():
    text = README.read_text(encoding="utf-8")
    cap, safety = "min(2³¹\u22121, 50·m)", "min(2³¹\u22121, 1000·m)"
    assert cap in text and safety in text
    assert "with every cap setting" in text
    for plat in ("Windows", "Linux aarch64", "macOS arm64"):
        assert plat in text
