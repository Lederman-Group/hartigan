# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""One hogwild run through the backend API, CPU or GPU, timed (one JSON line).

    python bench.py --data sift:1e6 --k 1024 --backend cuda --max-iter 50 --out runs.jsonl
    python bench.py --data deep:1e8 --k 1024 --backend cuda --placement streamed ...

``--data``: ``sift`` / ``deep`` (the public BigANN base sets of
https://big-ann-benchmarks.com, first n rows; files in ``$HK_BIGANN_DIR``),
``gauss`` (synthetic integer data).  The initial partition (nearest of k random rows,
seed 0) and the centring offset are cached, so that every backend starts
from the same labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import time

import numpy as np

_BIGANN_DIR = os.environ.get("HK_BIGANN_DIR", "bigann")
BIGANN = {"sift": (os.path.join(_BIGANN_DIR, "sift/base.100000000.u8bin"), np.uint8),
          "deep": (os.path.join(_BIGANN_DIR, "deep/base.100000000.fbin"), np.float32)}  # fmt: skip
CACHE = os.environ.get(
    "HK_BENCH_CACHE", os.path.join(os.environ.get("TMPDIR", "/tmp"), "hk_bench_cache")
)


def load(spec: str) -> np.ndarray:
    name, n = spec.split(":")
    n = int(float(n))
    if name == "gauss":
        r = np.random.default_rng(0)
        C = r.uniform(0, 200, size=(1000, 128))
        X = np.empty((n, 128), dtype=np.float32)
        for lo in range(0, n, 1 << 20):
            m = min(n, lo + (1 << 20)) - lo
            X[lo : lo + m] = np.clip(
                np.round(C[r.integers(1000, size=m)] + r.normal(size=(m, 128)) * 20), 0, 255
            )
        return X
    path, dt = BIGANN[name]
    total, d = np.fromfile(path, dtype=np.uint32, count=2)
    raw = np.memmap(path, dtype=dt, mode="r", offset=8, shape=(int(total), int(d)))
    X = np.empty((n, int(d)), dtype=np.float32)
    for lo in range(0, n, 1 << 22):
        X[lo : lo + (1 << 22)] = raw[lo : min(n, lo + (1 << 22))]
    return X


def init(X: np.ndarray, k: int, key: str):
    """(labels, mu): nearest of k random rows (exact float64 on the GPU if
    present, else the CPU core), column mean."""
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, f"{key}_k{k}.npz")
    if os.path.exists(f):
        z = np.load(f)
        return z["labels"], z["mu"]
    n = X.shape[0]
    rows = np.random.default_rng(0).choice(n, k, replace=False)
    mu = np.zeros(X.shape[1])
    for lo in range(0, n, 1 << 22):
        mu += X[lo : lo + (1 << 22)].astype(np.float64).sum(0)
    mu /= n
    C = X[rows].astype(np.float64)
    try:
        import torch

        assert torch.cuda.is_available()
        Ct = torch.from_numpy(C).cuda()
        lab = np.empty(n, dtype=np.int32)
        step = max(1024, (1 << 28) // k)  # a 2 GiB distance block
        for lo in range(0, n, step):
            xb = torch.from_numpy(X[lo : lo + step]).cuda().double()
            lab[lo : lo + xb.shape[0]] = torch.cdist(xb, Ct).argmin(1).int().cpu().numpy()
    except (ImportError, AssertionError):
        from hartigan._dispatch import builtin_core

        lab = np.asarray(builtin_core.assign_nearest(X, C, os.cpu_count(), False)[0], np.int32)
    lab[rows] = np.arange(k, dtype=np.int32)
    np.savez(f + ".tmp.npz", labels=lab, mu=mu)
    os.replace(f + ".tmp.npz", f)  # atomic: concurrent jobs share the cache
    return lab, mu


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--backend", default="cuda")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--finish", default="certify")
    ap.add_argument("--precision", default="auto")
    ap.add_argument("--placement", default="auto")
    ap.add_argument("--storage", default=None)
    ap.add_argument("--kernels", default="auto")
    ap.add_argument("--warmup", action="store_true", help="an untimed 2-pass run first")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="runs.jsonl")
    a = ap.parse_args()
    t0 = time.perf_counter()
    X = load(a.data)
    lab, mu = init(X, a.k, a.data.replace(":", "_"))
    t_setup = time.perf_counter() - t0
    params = {"algorithm": "hogwild", "max_iter": a.max_iter, "hogwild_key": 12345,
              "order_key": 678, "shifted": True, "finish": a.finish, "n_threads": a.threads}  # fmt: skip
    if a.backend == "cpu":
        from hartigan.backends import CPUBackend

        be = CPUBackend()
        sync = lambda: None  # noqa: E731
    else:
        import torch

        from hartigan_gpu import CUDABackend

        be = CUDABackend(precision=a.precision, placement=a.placement, storage=a.storage,
                         kernels=a.kernels)  # fmt: skip
        sync = torch.cuda.synchronize
    if a.warmup:
        be.run(X, None, lab.copy(), a.k, dict(params, max_iter=2), mu=mu)
    stamps = []

    def cb(phase, it, moves, sse):
        sync()
        stamps.append((phase, it, moves, time.perf_counter()))

    t1 = time.perf_counter()
    res = be.run(X, None, lab.copy(), a.k, params, mu=mu, callback=cb)
    t_run = time.perf_counter() - t1
    ts = [t1] + [s[3] for s in stamps]
    passes = [ts[i + 1] - ts[i] for i in range(len(stamps)) if stamps[i][0] == "hogwild"]
    rec = {
        "tag": a.tag, "data": a.data, "n": X.shape[0], "d": X.shape[1], "k": a.k,
        "backend": a.backend, "threads": a.threads, "max_iter": a.max_iter, "finish": a.finish,
        "time_s": t_run, "setup_s": t_setup, "first_pass_s": passes[0] if passes else None,
        "pass_s_median": float(np.median(passes[1:])) if len(passes) > 1 else None,
        "pass_s": [round(t, 4) for t in passes],
        "final_s": t1 + t_run - ts[-1],
        "n_iter": res.n_iter, "converged": res.converged, "stable": res.hartigan_stable,
        "stop_reason": res.info["stop_reason"], "inertia": res.inertia,
        "n_polish": res.info.get("n_polish"), "moves": res.info["history_moves"][:50],
        "labels_md5": hashlib.md5(res.labels.tobytes()).hexdigest(),
        "host_maxrss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        "gpu": res.info.get("gpu"),
    }  # fmt: skip
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
