# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""The documentation agrees with the code: the deviations table of
docs/conventions.md against the settings the code resolves, the stop-rule
tables, and the texts that must be identical across the repository."""

from __future__ import annotations

import inspect
import os
import re
import shutil
from pathlib import Path

import pytest

import hartigan
from hartigan import _kmeans

PKG = Path(__file__).resolve().parents[1]
REPO = PKG.parents[1]
CONVENTIONS = PKG / "docs" / "conventions.md"
needs_docs = pytest.mark.skipif(not CONVENTIONS.is_file(), reason="docs not available")
needs_repo = pytest.mark.skipif(
    not (REPO / "specs" / "CLEAN_ROOM.md").is_file(), reason="repository not available"
)


def _table(text: str, header_start: str) -> list[dict[str, str]]:
    """The rows of the first Markdown table whose header starts with
    ``header_start``, as dicts keyed by the header cells."""
    lines = text.splitlines()
    i = next(n for n, ln in enumerate(lines) if ln.startswith(header_start))
    head = [c.strip() for c in lines[i].strip("|").split("|")]
    rows = []
    for ln in lines[i + 2 :]:
        if not ln.startswith("|"):
            break
        rows.append(dict(zip(head, (c.strip() for c in ln.strip("|").split("|")), strict=True)))
    return rows


def _per_algo(cell: str, algos: list[str]) -> dict[str, str]:
    """``"no; `smartigan*`: yes"`` -> value per algorithm of the row."""
    first, *overrides = (part.strip() for part in cell.split(";"))
    out = dict.fromkeys(algos, first)
    for o in overrides:
        name, value = o.split(":")
        out[name.strip().strip("`")] = value.strip()
    return out


@needs_docs
def test_deviations_table_matches_resolved_settings():
    rows = _table(CONVENTIONS.read_text(encoding="utf-8"), "| `algorithm=` |")
    seen = []
    for row in rows:
        algos = re.findall(r"`([^`]+)`", row["`algorithm=`"])
        seen += algos
        cols = {c: _per_algo(row[c], algos) for c in row if c in _COLUMNS}
        for algo in algos:
            _cfg, center, finish = _kmeans._preset(algo)
            code = {
                "centring": center,
                "exact polish": finish == "polish",
                "fixed point": algo in _kmeans._FIXED_POINT,
                "returned moments": algo in _kmeans._FOREIGN_SEMANTICS,
            }
            for col, value in code.items():
                assert cols[col][algo] == _COLUMNS[col][value], (algo, col)
    assert sorted(seen) == sorted(_kmeans.ALGORITHMS)


_COLUMNS = {
    "centring": {True: "yes", False: "no"},
    "exact polish": {True: "yes", False: "no"},
    "fixed point": {True: "yes", False: "no"},
    "returned moments": {True: "program's own", False: "original X"},
}


@needs_docs
def test_smartigan_row_names_its_deviations():
    rows = _table(CONVENTIONS.read_text(encoding="utf-8"), "| `algorithm=` |")
    row = next(r for r in rows if "`smartigan`" in r["`algorithm=`"])
    assert row["reference"].startswith("Smartigan paper + centring (+ exact polish for smartigan*)")


def _docstring_stop_reasons() -> list[str]:
    doc = hartigan.HartiganKMeans.__doc__
    assert doc is not None
    doc = inspect.cleandoc(doc)  # Python 3.13+ already strips the indentation
    block = doc[doc.index("Stopping rules (") :]
    block = block[: block.index("A phase that hands over")]
    return re.findall(r"^``\"(\w+)\"``", block, flags=re.M)


@needs_docs
def test_stop_rule_tables_agree():
    rows = _table(CONVENTIONS.read_text(encoding="utf-8"), "| `stop_reason` |")
    docs = [r["`stop_reason`"].strip('`"') for r in rows]
    assert docs == _docstring_stop_reasons()
    # every reason the code can report is documented
    from hartigan._hwcore import _STOP

    src = PKG / "src" / "hartigan"
    code = set(_STOP.values())
    for f in [*src.glob("_core_*.pxi"), src / "_kmeans.py"]:
        text = f.read_text(encoding="utf-8")
        code |= set(re.findall(r'stop_reason = "(\w+)"', text))
        for pair in re.findall(r'stop_reason = "(\w+)" if .* else "(\w+)"', text):
            code |= set(pair)
    assert code <= set(docs), code - set(docs)


# --- texts that must be identical across the repository -------------------

AI_DISCLOSURE = (
    "Most of the code, tests and documentation in this repository were written by "
    "AI coding assistants (Anthropic's Claude), working under the direction of the "
    "Lederman group. Correctness is established by the test suites (bit-exact "
    "comparison with R's kmeans, independent reference implementations, "
    "exact-arithmetic fixed-point checks, differential and property-based tests), "
    "not by the provenance of the code."
)
_PACKAGES = ["hartigan", "hartigan-wong", "hartigan-gpu", "hartigan-testkit"]


def _flat(path: Path) -> str:
    return " ".join(path.read_text(encoding="utf-8").split())


@needs_repo
@pytest.mark.parametrize(
    "rel",
    [
        "README.md",
        *(f"packages/{p}/README.md" for p in _PACKAGES),
        *(f"packages/{p}/PROVENANCE.md" for p in _PACKAGES),
    ],
)
def test_ai_disclosure_everywhere(rel):
    assert AI_DISCLOSURE in _flat(REPO / rel)


def _section(path: Path, title: str) -> str:
    text = path.read_text(encoding="utf-8")
    i = text.index(f"## {title}\n")
    j = text.find("\n## ", i + 1)
    return text[i : j if j >= 0 else None].strip()


@needs_repo
def test_citing_section_is_the_same_in_both_readmes():
    root = _section(REPO / "README.md", "Citing")
    assert root == _section(PKG / "README.md", "Citing")
    assert "arXiv:2612.24756" in root and "CITATION.cff" in root


WHAT_RUNS = PKG / "docs" / "what-runs-where.md"
_WHAT_RUNS_URL = (
    "https://github.com/lederman-group/hartigan/blob/main/packages/hartigan/docs/what-runs-where.md"
)


@needs_repo
def test_what_runs_where_section_is_the_same_in_both_readmes():
    root = _section(REPO / "README.md", "What runs where")
    pkg = _section(PKG / "README.md", "What runs where")
    assert f"({_WHAT_RUNS_URL})" in pkg
    assert root == pkg.replace(_WHAT_RUNS_URL, "packages/hartigan/docs/what-runs-where.md")
    gpu = (REPO / "packages" / "hartigan-gpu" / "README.md").read_text(encoding="utf-8")
    assert _WHAT_RUNS_URL in gpu


@pytest.mark.skipif(not WHAT_RUNS.is_file(), reason="docs not available")
def test_what_runs_where_names_real_keys():
    """Every ``fit_info_["key"]`` and ``show_config()["key"]`` the page cites
    exists (keys present only in some fits: set somewhere in the code), and
    every environment variable the code reads is in its table."""
    import numpy as np

    text = WHAT_RUNS.read_text(encoding="utf-8")
    X = np.random.default_rng(0).normal(size=(200, 3))
    keys = set()
    for algo in ("hogwild", "hartigan-wong", "sequential"):
        keys |= set(hartigan.HartiganKMeans(3, algorithm=algo, random_state=0).fit(X).fit_info_)
    src = Path(_kmeans.__file__).read_text(encoding="utf-8")
    sometimes = {"gpu"}  # set by a GPU backend (hartigan-gpu)
    cited = set(re.findall(r'fit_info_\["([^"]+)"\]', text))
    assert {"summary", "backend_choice", "phases", "versions"} <= cited
    for key in sorted(cited - keys - sometimes):
        assert f'info["{key}"]' in src, key
    config = hartigan.show_config()
    for key in re.findall(r'show_config\(\)\["([^"]+)"\]', text):
        assert key in config, key
    env = {k for k in config if k.isupper()} | {"HARTIGAN_SPIN_ROUNDS"}
    table = {r["variable"].strip("`") for r in _table(text, "| variable |")}
    assert env == table


@pytest.mark.skipif(not WHAT_RUNS.is_file(), reason="docs not available")
def test_what_runs_where_pickle_free_route(tmp_path, monkeypatch):
    """The page's pickle-free route runs, and its NumPy prediction from the
    saved centres agrees with predict."""
    import json

    import numpy as np

    blocks = re.findall(
        r"```python\n(.*?)```", _section(WHAT_RUNS, "Saving and loading models"), re.S
    )
    assert len(blocks) == 2
    X = np.random.default_rng(0).normal(size=(500, 3))
    km = hartigan.HartiganKMeans(4, random_state=0).fit(X)
    monkeypatch.chdir(tmp_path)
    ns = {"km": km, "X": X}
    for block in blocks:
        exec(block, ns)
    np.testing.assert_array_equal(ns["labels"], km.predict(X))
    saved = json.loads((tmp_path / "model.json").read_text())
    assert saved["versions"] == km.fit_info_["versions"] and saved["params"]["n_clusters"] == 4


@needs_repo
def test_gpl_history_only_in_the_clean_room_statement():
    """The code's licence history is told once, in specs/CLEAN_ROOM.md;
    everything else points there."""
    pat = re.compile(r"translation of R|licensing\s+reasons|GPL\s+translation", re.I)
    public = [*REPO.glob("*.md")]
    for d in ("packages", "fixtures", "tools", ".github"):
        public += (REPO / d).rglob("*.md")
    for f in public:
        rel = f.relative_to(REPO).as_posix()
        if "/build/" in rel:
            continue
        assert not pat.search(f.read_text(encoding="utf-8")), rel


PLAIN = PKG / "examples" / "plain_hartigan.py"
PLAIN_PAGE = PKG / "docs" / "plain-hartigan.md"
needs_plain = pytest.mark.skipif(
    not (PLAIN.is_file() and PLAIN_PAGE.is_file()), reason="examples not available"
)


@pytest.fixture
def plain_hartigan(monkeypatch):
    monkeypatch.syspath_prepend(str(PLAIN.parent))
    import plain_hartigan as mod

    return mod.plain_hartigan


@needs_plain
def test_plain_hartigan_page_examples(plain_hartigan):
    """Every example of docs/plain-hartigan.md runs and prints what the page
    shows."""
    import doctest

    blocks = re.findall(r"^```pycon\n(.*?)^```", PLAIN_PAGE.read_text(), re.M | re.S)
    test = doctest.DocTestParser().get_doctest("\n".join(blocks), {}, "page", str(PLAIN_PAGE), 0)
    runner = doctest.DocTestRunner()
    res = runner.run(test)
    assert len(blocks) == 3 and res.attempted >= 10 and res.failed == 0


@needs_plain
@pytest.mark.parametrize("seed", range(12))
def test_plain_hartigan_makes_the_same_moves(plain_hartigan, seed):
    """docs/plain-hartigan.md: on ordinary data the 30 lines and the engine
    return the same labels after the same number of epochs (also float32
    input and data far from the origin)."""
    import numpy as np

    from hartigan import HartiganKMeans

    r = np.random.default_rng(seed)
    n, d, k = int(r.integers(200, 1500)), int(r.integers(1, 12)), int(r.integers(2, 20))
    X = r.normal(size=(k, d))[r.integers(k, size=n)] * r.uniform(0.5, 4) + r.normal(size=(n, d))
    if seed % 3 == 1:
        X = X * 1e3 + 1e4
    if seed % 4 == 2:
        X = X.astype(np.float32)
    C0 = X[r.choice(n, k, replace=False)].astype(np.float64)
    labels, _, epochs = plain_hartigan(X, C0)
    km = HartiganKMeans(k, algorithm="sequential", init=C0, n_init=1, order="index").fit(X)
    np.testing.assert_array_equal(km.labels_, labels)
    assert km.n_iter_ == epochs and km.hartigan_stable_


@needs_plain
def test_plain_hartigan_cycle_is_an_exact_tie(plain_hartigan):
    """docs/plain-hartigan.md: in the five-point example the two partitions
    the plain loop alternates between have the same exact SSE, 14/3."""
    from fractions import Fraction

    import numpy as np

    X = np.array([[2, 1], [3, 3], [3, 1], [3, 3], [0, 1]], dtype=float)
    C0 = np.array([[2, 1], [3, 1]], dtype=float)

    def exact_sse(labels):
        total = Fraction(0)
        for j in range(2):
            P = [[Fraction(v) for v in x] for x in X[labels == j]]
            m = [sum(col) / len(P) for col in zip(*P, strict=True)]
            total += sum((v - mv) ** 2 for x in P for v, mv in zip(x, m, strict=True))
        return total

    a = plain_hartigan(X, C0, 99)[0]
    b = plain_hartigan(X, C0, 100)[0]
    assert a.tolist() != b.tolist()
    assert exact_sse(a) == exact_sse(b) == Fraction(14, 3)


RSCRIPT = os.environ.get("HK_RSCRIPT") or shutil.which("Rscript")


@pytest.mark.skipif(RSCRIPT is None, reason="Rscript not available (set HK_RSCRIPT)")
@pytest.mark.parametrize(("seed", "n", "d", "k"), [(1, 300, 2, 5), (101, 20000, 3, 400)])
def test_matching_r_recipe(tmp_path, seed, n, d, k):
    """README "Matching R's kmeans": a seeded ``kmeans(x, k)`` starts from the
    rows ``sample.int(nrow(x), k)``; from those centres and with the default
    ``max_iter`` (``"auto"``: R's ``iter.max``, 10) ``"hartigan-wong-r"`` returns R's
    result bit for bit, warnings included, also when R stops at its limit
    (the second problem)."""
    import subprocess
    import warnings

    import numpy as np

    from hartigan import HartiganKMeans

    X = np.random.default_rng(seed).normal(size=(n, d))
    (tmp_path / "x.txt").write_text("\n".join(map(float.hex, X.ravel())) + "\n")
    (tmp_path / "run.R").write_text(
        f"""
x <- matrix(as.numeric(readLines("x.txt")), ncol = {d}, byrow = TRUE)
w <- character()
keep <- function(e) {{ w <<- c(w, conditionMessage(e)); invokeRestart("muffleWarning") }}
set.seed({seed})
a <- withCallingHandlers(kmeans(x, {k}, algorithm = "Hartigan-Wong"), warning = keep)
set.seed({seed}); C0 <- x[sample.int(nrow(x), {k}), , drop = FALSE]
b <- suppressWarnings(kmeans(x, C0, algorithm = "Hartigan-Wong"))
stopifnot(identical(a$cluster, b$cluster), identical(unname(a$centers), unname(b$centers)),
          identical(a$iter, b$iter), identical(a$ifault, b$ifault))
writeLines(sprintf("%a", t(C0)), "c0.txt")
writeLines(sprintf("%a", t(a$centers)), "centers.txt")
writeLines(as.character(c(a$iter, a$ifault, a$cluster)), "out.txt")
writeLines(w, "warnings.txt")
"""
    )
    subprocess.run([RSCRIPT, "--vanilla", "run.R"], cwd=tmp_path, check=True, timeout=600)

    def hexes(name):
        return np.array([float.fromhex(v) for v in (tmp_path / name).read_text().split()])

    C0 = hexes("c0.txt").reshape(k, d)
    it, ifault, *cluster = (int(v) for v in (tmp_path / "out.txt").read_text().split())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        km = HartiganKMeans(k, algorithm="hartigan-wong-r", init=C0, n_init=1).fit(X)
    r_warnings = (tmp_path / "warnings.txt").read_text().splitlines()
    assert [str(w.message) for w in caught] == r_warnings
    np.testing.assert_array_equal(km.labels_, np.array(cluster) - 1)
    R_centers = hexes("centers.txt").reshape(k, d)
    np.testing.assert_array_equal(km.cluster_centers_.view(np.int64), R_centers.view(np.int64))
    assert (km.fit_info_["iter"], km.fit_info_["ifault"]) == (it, ifault)
    assert ifault == (2 if seed == 101 else 0) and km.fit_info_["max_iter"] == 10
