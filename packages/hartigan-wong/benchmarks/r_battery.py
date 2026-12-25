# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Live R agreement battery.

Draws fresh random problems (varied m, d, k, scales, offsets, duplicates,
integer ties, rounding-level near-duplicates, anisotropic scales, iteration
limits, k = 1 and R error cases), runs R's ``stats::kmeans(algorithm =
"Hartigan-Wong")`` on all of them in one R process (black box) and compares
``hartigan_wong.kmeans_hw`` field by field, bit for bit: cluster, centers,
withinss, size, iter, ifault, tot.withinss, totss, betweenss, warnings and
error messages.

    python benchmarks/r_battery.py --n-small 400 --n-large 60 --seed 1 \
        --out R_BATTERY.md
"""

from __future__ import annotations

import argparse
import collections
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tests"))

import hartigan_wong
import hartigan_wong.engine

from conftest import rscript
from r_batch import compare, random_problem, run_r_batch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-small", type=int, default=400)
    ap.add_argument("--n-large", type=int, default=60)
    ap.add_argument("--n-highd", type=int, default=0, help="problems with d in [64, 2048]")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    rs = rscript()
    if rs is None:
        print("Rscript not found", file=sys.stderr)
        return 2
    rng = np.random.default_rng(a.seed)
    probs = [random_problem(rng, "small") for _ in range(a.n_small)]
    probs += [random_problem(rng, "large") for _ in range(a.n_large)]
    probs += [random_problem(rng, "highd") for _ in range(a.n_highd)]
    t0 = time.perf_counter()
    outs = run_r_batch(rs, probs)
    t_r = time.perf_counter() - t0
    bad = []
    outcome = collections.Counter()
    kinds = collections.Counter()
    t1 = time.perf_counter()
    for i, (p, r) in enumerate(zip(probs, outs, strict=True)):
        kinds[p["kind"]] += 1
        if r.get("error"):
            outcome[f"R error: {r['error']}"] += 1
        else:
            key = "k = 1 (ifault NULL)" if r["ifault"] is None else f"ifault {r['ifault']}"
            outcome[key] += 1
        diffs = compare(p, r)
        if diffs:
            bad.append((i, p, diffs))
    t_py = time.perf_counter() - t1
    m = [p["X"].shape[0] for p in probs]
    d = [p["X"].shape[1] for p in probs]
    k = [p["centers"].shape[0] for p in probs]
    rv = subprocess.run([rs, "--version"], capture_output=True, text=True)
    lines = [
        "# Live R agreement battery (hartigan-wong)",
        "",
        f"* problems: **{len(probs)}** ({a.n_small} small, {a.n_large} large, "
        f"{a.n_highd} high-dimensional), seed {a.seed}",
        f"* R: `{(rv.stdout or rv.stderr).splitlines()[0]}`",
        f"* hartigan-wong {hartigan_wong.__version__}, Python {platform.python_version()}, "
        f"numpy {np.__version__}, {platform.machine()}",
        f"* m in [{min(m)}, {max(m)}], d in [{min(d)}, {max(d)}], k in [{min(k)}, {max(k)}]",
        "* compared bit for bit: cluster, centers, withinss, size, iter, ifault, "
        "tot.withinss, totss, betweenss, warnings, error messages",
        f"* SIMD level {hartigan_wong.engine.simd_level()}; certified fast distances "
        f"(auto: d >= 64) in {sum(x >= 64 for x in d)} problems",
        f"* time: R {t_r:.1f} s (one process), kmeans_hw + comparison {t_py:.1f} s",
        "* excluded by construction: one-column data with a single centre (R reads a "
        "length-one `centers` as the number of clusters; documented deviation)",
        "",
        f"## Result: {len(probs) - len(bad)} / {len(probs)} identical",
        "",
        "| outcome (R) | problems |",
        "|---|---|",
        *[f"| {key} | {n} |" for key, n in sorted(outcome.items())],
        "",
        "| data kind | problems |",
        "|---|---|",
        *[f"| {key} | {n} |" for key, n in sorted(kinds.items())],
        "",
    ]
    if bad:
        lines += ["## Differences", ""]
        for i, p, diffs in bad:
            lines.append(
                f"* problem {i} ({p['kind']}, X {p['X'].shape}, k={len(p['centers'])}, "
                f"iter_max={p['iter_max']}): {diffs}"
            )
    text = "\n".join(lines) + "\n"
    print(text)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
