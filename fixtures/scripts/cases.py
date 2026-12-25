# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Definition of the R oracle fixture cases.

Each case is one data matrix ``X`` plus one matrix of *fixed* initial centres
(``k`` distinct rows of ``X`` drawn with ``numpy.random.default_rng(seed)``
unless stated otherwise) and a list of ``stats::kmeans`` runs
``(algorithm, iter.max)``.  R never chooses centres itself here, so the
fixtures are independent of R's RNG.

The R datasets (iris, faithful, USArrests) are exported by
``export_r_datasets.R`` first; everything else is generated here from
``hartigan_testkit.datasets`` with fixed seeds.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "packages" / "hartigan-testkit" / "src"))

from hartigan_testkit import datasets as ds  # noqa: E402

HW, LLOYD, MACQ = "Hartigan-Wong", "Lloyd", "MacQueen"
DEFAULT_RUNS = [(HW, 100), (LLOYD, 100), (MACQ, 100)]


def _read_rdata(work: Path, name: str) -> np.ndarray:
    meta = json.loads((work / "rdata" / f"{name}.json").read_text())
    raw = np.fromfile(work / "rdata" / f"{name}.f64", dtype="<f8")
    return raw.reshape(meta["n"], meta["d"]).copy()


def build_cases(work: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    def add(name, X, k, seed=None, centers=None, runs=None, desc="", tags=()):
        X = np.ascontiguousarray(X, dtype=np.float64)
        if centers is None:
            centers, rows = ds.init_centers_from_rows(X, k, seed)
            init = {"method": "distinct_rows", "seed": seed, "rows": rows.tolist()}
        else:
            init = {"method": "explicit"}
        cases.append(
            dict(
                name=name,
                X=X,
                centers=np.ascontiguousarray(centers, dtype=np.float64),
                k=int(k),
                runs=[list(r) for r in (runs or DEFAULT_RUNS)],
                description=desc,
                tags=list(tags),
                init=init,
            )
        )

    iris = _read_rdata(work, "iris")
    faithful = _read_rdata(work, "faithful")
    usa = _read_rdata(work, "usarrests_scaled")

    # ---- classic R datasets ------------------------------------------------
    for s in range(3):
        add(f"iris_k3_s{s}", iris, 3, s, desc="iris[,1:4], k=3", tags=["real"])
        add(
            f"faithful_k2_s{s}",
            faithful,
            2,
            s,
            desc="faithful, k=2 (K=2 shortcut)",
            tags=["real", "k2"],
        )
        add(f"usarrests_k4_s{s}", usa, 4, s, desc="scale(USArrests), k=4", tags=["real"])
    add(
        "iris_k5_s0",
        iris,
        5,
        0,
        desc="iris, k=5 (iris has duplicate rows)",
        tags=["real", "duplicates"],
    )
    add("iris_k8_s1", iris, 8, 1, desc="iris, k=8", tags=["real", "duplicates"])
    add(
        "iris_k3_s0_iter1",
        iris,
        3,
        0,
        runs=[(HW, 1), (LLOYD, 1), (MACQ, 1)],
        desc="iris k=3 with iter.max=1",
        tags=["real", "iter_cap"],
    )

    # ---- synthetic ------------------------------------------------------------
    X, _ = ds.gaussian_mixture(600, 2, 6, seed=1)
    for s in range(2):
        add(f"blobs2d_k6_s{s}", X, 6, s, desc="well separated 2-d mixture", tags=["lowd"])
    X5, _ = ds.gaussian_mixture(1000, 5, 3, center_scale=1.0, seed=2)
    for s in range(2):
        add(f"overlap5d_k3_s{s}", X5, 3, s, desc="overlapping 5-d mixture", tags=["lowd"])
    add("overlap5d_k6_s0", X5, 6, 0, desc="overlapping 5-d mixture, k > true k", tags=["lowd"])

    hd = [  # (n, d, k, center_scale, data seed)
        (1000, 200, 8, 0.25, 3),
        (500, 500, 5, 0.12, 13),
        (300, 1000, 4, 0.08, 23),
        (200, 2000, 4, 0.06, 33),
    ]
    for n, d, k, cs, dseed in hd:
        Xh, _ = ds.gaussian_mixture(n, d, k, center_scale=cs, seed=dseed, float32_exact=True)
        add(
            f"highd_d{d}_k{k}_s0",
            Xh,
            k,
            0,
            desc=f"high-d noisy mixture n={n}, d={d}, center_scale={cs} (float32-exact values)",
            tags=["highd", "float32_exact"],
        )
        if d == 200:
            add(
                f"highd_d{d}_k{k}_s1",
                Xh,
                k,
                1,
                desc="as above, other init",
                tags=["highd", "float32_exact"],
            )
            add(
                f"highd_d{d}_k{k}_s0_iter2",
                Xh,
                k,
                0,
                runs=[(HW, 1), (HW, 2), (LLOYD, 2)],
                desc="high-d with iter.max = 1, 2 (ifault 2)",
                tags=["highd", "float32_exact", "iter_cap"],
            )

    Xk50, _ = ds.gaussian_mixture(3000, 8, 50, center_scale=3.0, seed=4)
    add("manyk_k50_s0", Xk50, 50, 0, desc="n=3000, d=8, k=50", tags=["manyk"])
    Xk100, _ = ds.gaussian_mixture(5000, 10, 100, center_scale=3.0, seed=14)
    add("manyk_k100_s0", Xk100, 100, 0, desc="n=5000, d=10, k=100", tags=["manyk"])
    add(
        "manyk_k100_s0_iter1",
        Xk100,
        100,
        0,
        runs=[(HW, 1), (LLOYD, 1)],
        desc="k=100 with iter.max=1",
        tags=["manyk", "iter_cap"],
    )

    Xd, _ = ds.duplicates(150, 3, 7, seed=5)
    for s in range(2):
        add(f"dups_k7_s{s}", Xd, 7, s, desc="every row repeated 1..5 times", tags=["duplicates"])
    Xg, _ = ds.integer_grid(5, 2, reps=2, seed=6)
    for s in range(3):
        add(
            f"grid_k4_s{s}",
            Xg,
            4,
            s,
            desc="integer lattice {0..4}^2, each point twice: exact ties",
            tags=["ties", "integer", "duplicates"],
        )
    add(
        "grid_k25_s0",
        Xg,
        25,
        0,
        desc="lattice, k = number of distinct points",
        tags=["ties", "integer", "duplicates"],
    )
    Xp, _ = ds.poisson_counts(400, 6, 5, seed=7)
    for s in range(2):
        add(f"poisson_k5_s{s}", Xp, 5, s, desc="Poisson counts", tags=["integer"])
    Xt, _ = ds.gaussian_mixture(6, 2, 2, seed=8)
    add("tiny_n6_k5", Xt, 5, 0, desc="n=6, k=5 (k = n-1)", tags=["edge"])

    # Rounding-level transfer gains: R's quick-transfer stage cycles and hits
    # its 50*n step cap (ifault 4, warning).
    Xq, _ = ds.near_duplicates(2000, 2, 50, offset=1e4, eps=1e-12, seed=9)
    for s in range(3):
        add(
            f"neardup_qtran_s{s}",
            Xq,
            20,
            s,
            desc="near-duplicates at offset 1e4, eps 1e-12 (quick-transfer cap expected)",
            tags=["qtran_cap", "near_duplicates"],
            runs=[(HW, 50), (LLOYD, 50)],
        )

    Xq5, _ = ds.near_duplicates(2000, 5, 50, offset=1e4, eps=1e-12, seed=19)
    for s in range(3):
        add(
            f"neardup5d_qtran_s{s}",
            Xq5,
            20,
            s,
            desc="5-d near-duplicates at offset 1e4, eps 1e-12 (rounding-dominated)",
            tags=["qtran_cap", "near_duplicates"],
            runs=[(HW, 50)],
        )

    # ---- R error / special paths -------------------------------------------
    c = np.vstack([X[:5], [[1e3, 1e3]]])
    add(
        "empty_cluster_err",
        X,
        6,
        centers=c,
        runs=[(HW, 10), (LLOYD, 10), (MACQ, 10)],
        desc="one initial centre far away: no point is closest (R: ifault 1 -> error for HW)",
        tags=["error", "empty_init"],
    )
    Xn, _ = ds.gaussian_mixture(8, 3, 2, seed=10)
    add(
        "k_equals_n_err",
        Xn,
        8,
        centers=Xn.copy(),
        runs=[(HW, 10), (LLOYD, 10)],
        desc="k = n (R: ifault 3 -> error for HW)",
        tags=["error", "k_eq_n"],
    )
    add(
        "iris_k1",
        iris,
        1,
        0,
        runs=[(HW, 10)],
        desc="k = 1 (R silently uses MacQueen)",
        tags=["k1", "real"],
    )
    cd = np.vstack([iris[:2], iris[:1]])
    add(
        "dup_centers_err",
        iris,
        3,
        centers=cd,
        runs=[(HW, 10)],
        desc="duplicated initial centres (R: error 'initial centers are not distinct')",
        tags=["error"],
    )
    return cases
