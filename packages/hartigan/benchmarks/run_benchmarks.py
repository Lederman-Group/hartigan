# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Benchmark hartigan against scikit-learn KMeans and a naive NumPy Hartigan.

Every method starts from the *same* initial centers (greedy k-means++ from
``hartigan.kmeans_plusplus`` with a per-repetition seed) so that differences
in inertia reflect the local search only; timings exclude the seeding
(k-means++ time is reported separately).

Usage::

    python benchmarks/run_benchmarks.py --suite small   # toy + synthetic
    python benchmarks/run_benchmarks.py --suite large   # 1e6 x 50 and 2e5 x 128
    python benchmarks/run_benchmarks.py --suite all --reps 3 --out results/bench.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")


def datasets(suite: str):
    from sklearn.datasets import load_digits, load_iris

    rng = np.random.default_rng(0)
    out = []
    if suite in ("small", "all"):
        out.append(("iris", load_iris().data, 3, "toy"))
        out.append(("digits", load_digits().data.astype(np.float64), 10, "toy"))
        c = rng.normal(size=(20, 16)) * 1.2
        X = c[rng.integers(0, 20, 20000)] + rng.normal(size=(20000, 16))
        out.append(("blobs-20k-16d-k20", X, 20, "synthetic, overlapping"))
        # Lederman et al. regime: high dimension, weak separation, many clusters
        n, d, k = 2000, 1000, 8
        c = rng.normal(size=(k, d)) * (6.0 / np.sqrt(d))
        X = c[rng.integers(0, k, n)] + rng.normal(size=(n, d))
        out.append(("highdim-2k-1000d-k8", X, k, "weak separation"))
    if suite in ("large", "all"):
        n, d, k = 1_000_000, 50, 64
        c = rng.normal(size=(k, d)) * 1.0
        X = (c[rng.integers(0, k, n)] + rng.normal(size=(n, d))).astype(np.float32)
        out.append(("synth-1M-50d-k64-f32", X, k, "float32"))
        n, d, k = 200_000, 128, 64
        c = rng.normal(size=(k, d)) * 1.0
        X = c[rng.integers(0, k, n)] + rng.normal(size=(n, d))
        out.append(("synth-200k-128d-k64", X, k, "float64"))
    return out


def methods(n, threads, include_naive):
    from sklearn.cluster import KMeans

    from hartigan import HartiganKMeans

    def sk(alg):
        return lambda k, init: KMeans(k, init=init, n_init=1, algorithm=alg, max_iter=1000, tol=0.0)

    def hk(alg, **kw):
        return lambda k, init: HartiganKMeans(
            k, init=init, algorithm=alg, max_iter=1000, n_threads=threads, random_state=0, **kw
        )

    ms = [
        ("sklearn-lloyd", sk("lloyd")),
        ("sklearn-elkan", sk("elkan")),
        ("hartigan-sequential", hk("sequential")),
        ("hartigan-sequential-pointwise", hk("sequential", engine="pointwise")),
        ("hartigan-sequential-relocate", hk("sequential", relocate=True)),
        ("hartigan-hartigan-wong", hk("hartigan-wong")),
        ("hartigan-hogwild", hk("hogwild")),
        ("hartigan-smartigan*", hk("smartigan*")),
    ]
    if include_naive:
        ms.append(("naive-numpy-hartigan", "naive"))
    return ms


def run_naive(X, k, init):
    from hartigan import reference as ref

    D = ((X[:, None, :] - init[None]) ** 2).sum(-1)
    lab0 = D.argmin(1)
    lab, C, info = ref.sequential_hartigan(X, lab0, k, order="reshuffle", max_iter=1000)
    return lab, C, info


def sse(X, labels, k):
    X = np.asarray(X, dtype=np.float64)
    tot = 0.0
    for j in range(k):
        m = labels == j
        if m.any():
            tot += float(((X[m] - X[m].mean(0)) ** 2).sum())
    return tot


def cpu_name() -> str:
    if sys.platform != "linux":
        return platform.processor() or "?"
    with open("/proc/cpuinfo") as f:
        for ln in f:
            if ln.startswith("model name"):
                return ln.split(":", 1)[1].strip()
    return "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="small", choices=["small", "large", "all"])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--report",
        nargs="+",
        default=None,
        help="only render markdown tables from existing JSON result files",
    )
    args = ap.parse_args()
    if args.report:
        for fn in args.report:
            with open(fn) as f:
                print(to_markdown(json.load(f)))
            print()
        return

    import sklearn
    from threadpoolctl import threadpool_limits

    import hartigan
    from hartigan import kmeans_plusplus

    threads = args.threads or hartigan._threads.cpu_count()
    meta = {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "cpu": cpu_name(),
        "threads": threads,
        "hartigan": hartigan.__version__,
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "variant": hartigan.show_config()["variant"],
    }
    rows = []
    with threadpool_limits(threads):
        for name, X, k, note in datasets(args.suite):
            n, d = X.shape
            include_naive = n * d * k <= 2_000_000
            for rep in range(args.reps):
                t0 = time.perf_counter()
                init, _ = kmeans_plusplus(X, k, random_state=rep, n_threads=threads)
                t_init = time.perf_counter() - t0
                for mname, make in methods(n, threads, include_naive):
                    if mname == "naive-numpy-hartigan":
                        t0 = time.perf_counter()
                        lab, _, info = run_naive(
                            np.asarray(X, np.float64), k, np.asarray(init, np.float64)
                        )
                        t = time.perf_counter() - t0
                        inertia, n_iter = sse(X, lab, k), info["n_iter"]
                    else:
                        est = make(k, np.asarray(init, dtype=X.dtype))
                        t0 = time.perf_counter()
                        est.fit(X)
                        t = time.perf_counter() - t0
                        inertia = sse(X, est.labels_, k)
                        n_iter = est.n_iter_
                    rows.append(
                        dict(
                            dataset=name,
                            n=n,
                            d=d,
                            k=k,
                            note=note,
                            rep=rep,
                            method=mname,
                            time=t,
                            inertia=inertia,
                            n_iter=int(n_iter),
                            t_init=t_init,
                        )
                    )
                    print(
                        f"{name:24s} rep{rep} {mname:22s} {t:9.3f}s inertia={inertia:.8e} "
                        f"iters={n_iter}",
                        flush=True,
                    )
    res = {"meta": meta, "rows": rows}
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
    print(to_markdown(res))


def to_markdown(res) -> str:
    rows = res["rows"]
    out = []
    meta = res["meta"]
    out.append(
        f"Machine: {meta['cpu']} ({meta['threads']} threads), Python {meta['python']}, "
        f"hartigan {meta['hartigan']} [{meta['variant']}], scikit-learn "
        f"{meta['sklearn']}, NumPy {meta['numpy']}.\n"
    )
    for ds in dict.fromkeys(r["dataset"] for r in rows):
        rs = [r for r in rows if r["dataset"] == ds]
        r0 = rs[0]
        out.append(
            f"\n**{ds}** (n={r0['n']}, d={r0['d']}, k={r0['k']}; {r0['note']}; "
            f"k-means++ seeding {np.median([r['t_init'] for r in rs]):.3f}s)\n"
        )
        out.append(
            "| method | best time [s] | median time [s] | mean inertia | rel. to sklearn-lloyd "
            "| median iters |"
        )
        out.append("|---|---:|---:|---:|---:|---:|")
        base = np.mean([r["inertia"] for r in rs if r["method"] == "sklearn-lloyd"])
        for m in dict.fromkeys(r["method"] for r in rs):
            mr = [r for r in rs if r["method"] == m]
            inert = np.mean([r["inertia"] for r in mr])
            times = [r["time"] for r in mr]
            out.append(
                f"| {m} | {np.min(times):.3f} | {np.median(times):.3f} | {inert:.6e} | "
                f"{inert / base:.5f} | {np.median([r['n_iter'] for r in mr]):.0f} |"
            )
    return "\n".join(out)


if __name__ == "__main__":
    main()
