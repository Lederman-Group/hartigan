# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Timing table: hartigan_wong.kmeans_hw (flavour "r") vs R's
stats::kmeans(algorithm = "Hartigan-Wong") vs the ``hartigan`` package's
``HartiganKMeans(algorithm="hartigan-wong-r")`` -- all black-box calls, same
data and initial centres, one thread, best of ``--repeat`` runs; labels are
checked to be identical.

R is timed inside the R process (``proc.time`` around ``kmeans``; no process
start-up or data transfer); the Python packages with ``time.perf_counter``
around the call (input validation included).

    python benchmarks/timing.py --out TIMING.md \
        [--compare-engine path/to/_engine.cpython-*.so]

Engine columns (``hartigan_wong.engine.run`` on the same arrays, quick-transfer
cap 50 m): this build's engine with exact sums only (``fast_distances=False``)
and with its default (certified fast distances where enabled) and, with
``--compare-engine PATH``, another build of the engine extension (its ``run``
with the same quick-transfer and live-set switches and cap, its own defaults
otherwise); these runs are interleaved within each repeat so that machine
load affects them alike.
"""

from __future__ import annotations

import argparse
import functools
import importlib.util
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tests"))

import hartigan_wong
import hartigan_wong.engine
from hartigan_wong import kmeans_hw

from conftest import rscript
from r_batch import run_r_batch

SIZES = [  # (m, d, k, true clusters)
    (1_000, 4, 5, 5),
    (20_000, 10, 100, 100),
    (3_000, 500, 20, 20),
    (100_000, 2, 10, 10),
    (100_000, 50, 50, 50),
    (1_000_000, 2, 5, 5),
    (1_000, 10_000, 10, 10),
    (100_000, 10, 1_000, 100),
    (20_000, 64, 50, 50),
    (5_000, 100, 200, 50),
    (2_000, 2_000, 30, 30),
]


def data(m, d, k, k0, seed=0):
    rng = np.random.default_rng(seed)
    means = rng.normal(scale=4.0, size=(k0, d))
    X = means[rng.integers(0, k0, m)] + rng.normal(size=(m, d))
    C = X[rng.choice(m, k, replace=False)]
    return X, C


def best(f, repeat):
    out, ts = None, []
    for _ in range(repeat):
        t = time.perf_counter()
        out = f()
        ts.append(time.perf_counter() - t)
    return min(ts), out


def interleaved(fs, repeat):
    """Best-of-``repeat`` times of the callables ``fs`` (run round-robin)."""
    ts = [[] for _ in fs]
    outs = [None] * len(fs)
    for _ in range(repeat):
        for i, f in enumerate(fs):
            t = time.perf_counter()
            outs[i] = f()
            ts[i].append(time.perf_counter() - t)
    return [min(t) for t in ts], outs


def load_engine(path):
    spec = importlib.util.spec_from_file_location("_engine", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--iter-max", type=int, default=100)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--quick", action="store_true", help="only the first four sizes")
    ap.add_argument(
        "--compare-engine",
        type=Path,
        default=None,
        metavar="PATH",
        help="another build of the engine extension (_engine.*.so) to time alongside this one",
    )
    ap.add_argument("--no-r", action="store_true")
    ap.add_argument("--no-hartigan", action="store_true")
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    try:
        from hartigan import HartiganKMeans
    except ImportError:
        HartiganKMeans = None
    if a.no_hartigan:
        HartiganKMeans = None
    rs = None if a.no_r else rscript()
    from hartigan_wong.engine import run as eng_run

    other = load_engine(a.compare_engine) if a.compare_engine else None
    rows = []
    erows = []
    for m, d, k, k0 in SIZES[:4] if a.quick else SIZES:
        X, C = data(m, d, k, k0)
        t_hw, r = best(lambda X=X, C=C: kmeans_hw(X, C, a.iter_max), a.repeat)
        t_hk = same_hk = None
        if HartiganKMeans is not None:
            est = lambda X=X, C=C, k=k: HartiganKMeans(  # noqa: E731
                n_clusters=k, algorithm="hartigan-wong-r", init=C, n_init=1, max_iter=a.iter_max
            ).fit(X)
            t_hk, km = best(est, a.repeat)
            same_hk = bool(np.array_equal(km.labels_, r.cluster))
        t_r = same_r = None
        if rs is not None:
            outs = run_r_batch(rs, [{"X": X, "centers": C, "iter_max": a.iter_max}] * a.repeat)
            t_r = min(o["elapsed"] for o in outs)
            same_r = bool(np.array_equal(outs[0]["labels"], r.cluster))
        rows.append((m, d, k, r.iter, r.ifault, t_hw, t_hk, same_hk, t_r, same_r))
        print(rows[-1], flush=True)
        Xc, Cc = np.ascontiguousarray(X), np.ascontiguousarray(C)
        kw = dict(quick_transfer=True, live_sets=1, qtran_cap=50 * m)
        this = functools.partial(eng_run, Xc, Cc, a.iter_max, **kw, safety_limit=1000 * m)
        fs = [functools.partial(this, fast_distances=False), this]
        if other is not None:
            fs.append(functools.partial(other.run, Xc, Cc, a.iter_max, **kw))
        ts, outs = interleaved(fs, a.repeat)
        same = all(
            np.array_equal(o["labels"], outs[0]["labels"])
            and np.array_equal(o["centers"], outs[0]["centers"])
            and o["iter"] == outs[0]["iter"]
            for o in outs
        )
        erows.append((m, d, k, ts, outs[1]["fast"], same))
        print(erows[-1][:4], same, flush=True)

    def f(t):
        return "–" if t is None else f"{t:.3f}"

    def ratio(t, ref):
        return "–" if t is None or ref is None or t == 0 or ref == 0 else f"{ref / t:.2f}×"

    cpu = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    lines = [
        "# Timing: hartigan-wong vs R vs `hartigan` (`hartigan-wong-r`)",
        "",
        f"* {cpu}, one thread; Python {platform.python_version()}, numpy {np.__version__}, "
        f"hartigan-wong {hartigan_wong.__version__} (vector kernels: "
        f"{hartigan_wong._engine.kernels_vectorized()})",
        f"* Gaussian mixtures, initial centres = k random rows, `iter_max = {a.iter_max}`, "
        f"best of {a.repeat}; seconds",
        "* R: `kmeans()` timed inside R (`proc.time`, 1 ms resolution); Python: wall time "
        "of the call including input checks",
        "* speed-up columns: time of the other implementation / time of hartigan-wong "
        "(> 1: hartigan-wong is faster)",
        "",
        "| m | d | k | iter | ifault | hartigan-wong | hartigan (hartigan-wong-r) | vs hartigan "
        "| same labels | R kmeans | vs R | same labels |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m, d, k, it, fault, t_hw, t_hk, s_hk, t_r, s_r in rows:
        lines.append(
            f"| {m:,} | {d:,} | {k:,} | {it} | {fault} | {f(t_hw)} | {f(t_hk)} | "
            f"{ratio(t_hw, t_hk)} | {s_hk} | {f(t_r)} | {ratio(t_hw, t_r)} | {s_r} |"
        )
    lines += [
        "",
        "## Engine: exact sums, certified fast distances and another build",
        "",
        f"* SIMD level {hartigan_wong.engine.simd_level()}; `engine.run`, same arrays, cap 50 m, "
        f"best of {a.repeat}, runs interleaved; seconds",
        "* *exact only*: `fast_distances=False` (this build); *default*: certified fast "
        "distances where enabled (auto: d >= 64; this build); *other build*: the engine "
        "extension given with `--compare-engine` (same quick-transfer and live-set switches "
        "and cap, its own defaults otherwise)" + ("" if other is not None else " (not given)"),
        "* *other / default*: time of the other build / time of this build's default "
        "(> 1: this build is faster)",
        "* *fast used*, *undecided*: of this build's default run; *undecided*: comparisons "
        "the certified intervals could not decide (resolved with exact sums); *same*: "
        "identical labels, centres and iter in all columns",
        "",
        "| m | d | k | other build | exact only | default | other / default | fast used "
        "| undecided | same |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m, d, k, ts, fast, same in erows:
        t_other = ts[2] if len(ts) > 2 else None
        lines.append(
            f"| {m:,} | {d:,} | {k:,} | {f(t_other)} | {f(ts[0])} | {f(ts[1])} | "
            f"{ratio(ts[1], t_other)} | {fast['used']} | {fast['n_undecided']:,} | {same} |"
        )
    text = "\n".join(lines) + "\n"
    print(text)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
