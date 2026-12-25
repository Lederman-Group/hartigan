# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Generate ``robust_hw_golden.npz``: golden inputs and outputs of the
robust Hartigan-Wong rule (preset ``"hartigan-wong"`` v1, DESIGN.md §3.1(e)).

Run from anywhere with the compiled ``hartigan`` importable::

    python packages/hartigan/tests/data/make_robust_hw_golden.py

The file is a *frozen* reference: regenerate it only together with a new
preset version.  Families:

* ``stay_*``: the scan's best candidate B (a large cluster with a
  large tracked error radius) is not certainly better than staying, while
  another tested candidate L (a 2-point cluster) is.  The point stays
  (rule (e) 4): with ``finish="certify"`` the engine's partition is returned
  and is not a fixed point; with ``finish="polish"`` the exact finish moves it.
* ``thr_*``: one decisive optimal-transfer comparison bisected
  to adjacent inputs (``*_stay`` / ``*_move``) at which the decision
  flips: any deviation in a constant, a safety factor or the evaluation order
  of the bound moves the flip point.  float64 and float32 input, raw and
  centred, d = 2 and 64.
* ``rho_*``: as ``thr_*``, but x0 sits at B's centre, so the decision is
  dominated by B's error radius (sensitive to every term of it).
* ``qt_*``: as ``thr_*``, but the flip is decided in the quick-transfer stage,
  after a certain transfer has changed the candidate cluster (exercises the
  propagated error radius of rule (e) 2).
* ``nat_*``: the public preset (``HartiganKMeans(algorithm="hartigan-wong")``
  with given initial centres) on blobs with outliers and near-duplicates,
  float64 and float32.

Every case stores its inputs (``X`` in its dtype, ``labels0`` or ``centers0``,
the switches) and the outputs of the compiled ``hartigan`` core.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

import hartigan._dev as hd
from hartigan import HartiganKMeans

OUT = Path(__file__).with_name("robust_hw_golden.npz")
ROBUST = dict(tie_tol="rigorous", cycle_detection=True, live_sets="exact", qtran_cap="r")


# ---------------------------------------------------------------------------
# constructions
# ---------------------------------------------------------------------------
def build_stay(N: int, gap: float) -> tuple[np.ndarray, np.ndarray]:
    """A = {x0, a, a}, B = N copies,
    L = 2 points, D = an outlier at 1e6 (inflates B's error radius)."""
    x = np.array([0.0, 0.0])
    fb = N / (N + 1.0)
    Rb = fb * 1.0
    Rl = Rb + gap  # L's computed cost slightly above B's
    Dl = Rl / (2.0 / 3.0)
    r = Rl + gap  # removal cost above both
    Da = r / 1.5
    a = 1.5 * np.array([np.sqrt(Da), 0.0])
    rows, lab = [x, a.copy(), a.copy()], [0, 0, 0]
    rows += [np.array([-1.0, 0.0]) for _ in range(N)]
    lab += [1] * N
    cL = np.array([0.0, np.sqrt(Dl)])
    off = np.array([0.0, 0.5])
    rows += [cL + off, cL - off]
    lab += [2, 2]
    rows += [np.array([1e6, 0.0])]
    lab += [3]
    return np.array(rows), np.array(lab, dtype=np.int64)


def build_thr(gap: float, N: int, d: int) -> tuple[np.ndarray, np.ndarray]:
    """One candidate B."""
    x = np.zeros(d)
    r = N / (N + 1.0) + gap
    cA = np.zeros(d)
    cA[0] = np.sqrt(r / 1.5)
    a = 1.5 * cA
    rows, lab = [x, a.copy(), a.copy()], [0, 0, 0]
    cB = np.zeros(d)
    cB[0] = -1.0
    rows += [cB.copy() for _ in range(N)]
    lab += [1] * N
    far = np.zeros(d)
    far[1] = 50.0
    rows += [far + 0.5, far - 0.5]
    lab += [2, 2]
    o = np.zeros(d)
    o[0] = 1e6
    rows += [o]
    lab += [3]
    return np.array(rows), np.array(lab, dtype=np.int64)


def build_qt(gap: float, N: int) -> tuple[np.ndarray, np.ndarray]:
    """As build_thr (d = 2), but B also holds a point P = (-1, -1) that
    certainly leaves B for C (2 points near P) later in the first pass.
    Removing P makes B cheaper for x0 (insertion factor and distance), so
    for gaps below the optimal-transfer threshold the quick-transfer stage
    (point 0: q = B, B recent) can make the transfer."""
    h = 1.0
    Db = 1.0 + (h / (N + 1.0)) ** 2  # x0 to B's initial mean (-1, -h/(N+1))
    r = (N + 1.0) / (N + 2.0) * Db + gap
    a = 1.5 * np.array([np.sqrt(r / 1.5), 0.0])
    rows, lab = [np.zeros(2), a.copy(), a.copy()], [0, 0, 0]
    rows += [np.array([-1.0, 0.0]) for _ in range(N)]
    lab += [1] * N
    rows += [np.array([-1.0, -h])]  # P (index after 0)
    lab += [1]
    rows += [np.array([-1.1, -1.2]), np.array([-0.9, -1.2])]  # C
    lab += [2, 2]
    rows += [np.array([1e6, 0.0])]
    lab += [3]
    return np.array(rows), np.array(lab, dtype=np.int64)


def build_rho(Da: float, N: int, d: int) -> tuple[np.ndarray, np.ndarray]:
    """As build_thr, but B = N copies of x0 itself: x0's distance to B is
    (nearly) 0, so the decision compares the removal cost with B's error
    radius alone (cost_hi ~ a+_B rho_B^2): sensitive to every term of rho."""
    x = np.zeros(d)
    a = np.zeros(d)
    a[0] = 1.5 * np.sqrt(Da)
    rows, lab = [x, a.copy(), a.copy()], [0, 0, 0]
    rows += [x.copy() for _ in range(N)]
    lab += [1] * N
    far = np.zeros(d)
    far[1] = 50.0
    rows += [far + 0.5, far - 0.5]
    lab += [2, 2]
    o = np.zeros(d)
    o[0] = 1e6
    rows += [o]
    lab += [3]
    return np.array(rows), np.array(lab, dtype=np.int64)


# ---------------------------------------------------------------------------
def dev_run(X, lab, **kw) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return hd.hartigan_wong(X, int(lab.max()) + 1, labels=lab, **ROBUST, **kw)


def outputs(r: dict) -> dict:
    info = r["info"]
    return dict(
        labels=np.asarray(r["labels"], dtype=np.int64),
        inertia=float(r["inertia"]),
        iter=int(r["iter"]),
        ifault=int(r["ifault"]),
        n_iter=int(r["n_iter"]),
        converged=bool(r["converged"]),
        hartigan_stable=bool(r["hartigan_stable"]),
        n_optimal_transfers=int(info["n_optimal_transfers"]),
        n_quick_transfers=int(info["n_quick_transfers"]),
        n_polish=int(info.get("n_polish", 0)),
    )


def bisect(moved, lo: float, hi: float, build):
    """Bisect the gap to adjacent doubles; returns (lo, hi) with no move at
    build(lo) and a move at build(hi) (adjacent inputs)."""
    assert not moved(lo) and moved(hi), (lo, hi)
    for _ in range(400):
        mid = 0.5 * (lo + hi)
        if mid in (lo, hi):
            break
        if np.array_equal(build(mid), build(lo)):
            lo = mid
        elif np.array_equal(build(mid), build(hi)) or moved(mid):
            hi = mid
        else:
            lo = mid
    return lo, hi


cases: dict[str, dict] = {}
arrays: dict[str, np.ndarray] = {}


def add(name: str, X, *, labels0=None, centers0=None, call: dict, out: dict, note="", xref=None):
    """One case.  ``xref``: reuse the inputs (X, labels0/centers0) of that case."""
    if xref is None:
        arrays[f"{name}/X"] = X
        if labels0 is not None:
            arrays[f"{name}/labels0"] = np.asarray(labels0, dtype=np.int64)
        if centers0 is not None:
            arrays[f"{name}/centers0"] = np.asarray(centers0, dtype=np.float64)
    arrays[f"{name}/labels"] = out.pop("labels")
    cases[name] = dict(call=call, expect=out, note=note, inputs=xref or name)


def flip_family(prefix, configs, builder, lo0, hi0, note):
    """Bisected flip points of the first optimal visit of point 0, plus the
    same inputs through the full robust switches (quick transfer, polish)."""
    for N, d, center, dtype in configs:

        def build(g, N=N, d=d, dtype=dtype):
            return builder(g, N, d)[0].astype(dtype)

        lab = builder(lo0, N, d)[1]
        kw = dict(center=center, finish="certify", max_iter=1, quick_transfer=False)

        def moved(g, build=build, lab=lab, kw=kw):
            return int(dev_run(build(g), lab, **kw)["labels"][0]) != 0

        lo, hi = bisect(moved, lo0, hi0, build)
        tag = f"{prefix}_N{N}_d{d}_c{int(center)}_{np.dtype(dtype).name}"
        for side, g in (("stay", lo), ("move", hi)):
            X = build(g)
            out = outputs(dev_run(X, lab, **kw))
            assert (out["labels"][0] != 0) == (side == "move")
            add(
                f"{tag}_{side}",
                X,
                labels0=lab,
                call=dict(api="dev", **kw),
                out=out,
                note=f"{note}; parameter={g!r}",
            )
            full = dict(center=center, finish="polish", max_iter=10, quick_transfer=True)
            add(
                f"{tag}_{side}_full",
                None,
                call=dict(api="dev", **full),
                out=outputs(dev_run(X, lab, **full)),
                xref=f"{tag}_{side}",
            )


def main() -> None:
    # ---- stay: the scan's best is not certain; the point stays -------------
    for N, gap in [(100, 1e-8), (1000, 1e-8), (1000, 1e-6), (10000, 1e-6), (1000, 1e-10)]:
        X, lab = build_stay(N, gap)
        for center in (False, True):
            for finish in ("certify", "polish"):
                call = dict(
                    api="dev", center=center, finish=finish, max_iter=10, quick_transfer=True
                )
                r = dev_run(X, lab, center=center, finish=finish, max_iter=10)
                once = dev_run(
                    X, lab, center=center, finish="certify", max_iter=1, quick_transfer=False
                )
                stays = int(once["labels"][0]) == 0
                name = f"stay_N{N}_gap{gap:.0e}_c{int(center)}_{finish}"
                add(
                    name,
                    X,
                    labels0=lab,
                    call=call,
                    out=outputs(r),
                    note=(
                        "point 0 stays at its first visit (scan best B uncertain)"
                        if stays
                        else "contrast: B certainly better, point 0 moves to B"
                    ),
                )

    # ---- thr/rho: bisected decision thresholds of one optimal transfer ------
    f64, f32 = np.float64, np.float32
    flip_family(
        "thr",
        [
            (N, d, c, f64)
            for (N, d) in [(1000, 2), (1000, 64), (10000, 2), (300, 3), (3000, 16), (700, 5)]
            for c in (False, True)
        ]
        + [(1000, 2, c, f32) for c in (False, True)]
        + [(300, 7, True, f32)],
        build_thr,
        1e-12,
        1e-1,
        "first optimal visit of point 0 decides (gap = removal - insertion cost)",
    )
    flip_family(
        "rho",
        [(N, d, c, f64) for (N, d) in [(1000, 2), (300, 3), (3000, 16)] for c in (False, True)],
        build_rho,
        1e-22,
        1e-6,
        "first optimal visit of point 0 decides; x0 at B's centre (rho_B dominates; "
        "parameter = squared distance of x0 to A's centre)",
    )

    # ---- quick-transfer stage decides --------------------------------------
    for N, center in [(1000, False), (1000, True)]:

        def build(g, N=N):
            return build_qt(g, N)[0]

        lab = build_qt(0.0, N)[1]
        kw = dict(center=center, finish="certify", max_iter=1, quick_transfer=True)

        def moved(g, build=build, lab=lab, kw=kw):
            return int(dev_run(build(g), lab, **kw)["labels"][0]) != 0

        lo, hi = bisect(moved, -1e-5, 0.0, build)
        tag = f"qt_N{N}_c{int(center)}"
        for side, g in (("stay", lo), ("move", hi)):
            X = build(g)
            out = outputs(dev_run(X, lab, **kw))
            # decided in the quick-transfer stage: without it, point 0 stays
            no_qt = dev_run(X, lab, **dict(kw, quick_transfer=False))
            assert int(no_qt["labels"][0]) == 0
            assert out["n_optimal_transfers"] == 1, out  # P only
            assert out["n_quick_transfers"] == (1 if side == "move" else 0), out
            add(
                f"{tag}_{side}",
                X,
                labels0=lab,
                call=dict(api="dev", **kw),
                out=out,
                note=f"quick-transfer visit of point 0 after P left B; gap={g!r}",
            )

    # ---- natural data through the public preset ----------------------------
    rng = np.random.default_rng(20261212)
    for j, (n, d, k) in enumerate([(400, 3, 6), (600, 20, 8), (300, 2, 12)]):
        C = rng.normal(size=(k, d)) * 4.0
        X = C[rng.integers(0, k, n)] + rng.normal(size=(n, d))
        X[:5] *= 1e4  # outliers
        X[5:40] = X[40:75] + rng.normal(size=(35, d)) * 1e-13  # near-duplicates
        X += 1e3  # offset (centring matters)
        init = X[rng.choice(n, k, replace=False)]
        X32 = X.astype(np.float32)
        for tag, Xd in (("float64", X), ("float32", X32), ("f32asf64", X32.astype(np.float64))):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                km = HartiganKMeans(
                    k, algorithm="hartigan-wong", init=init, n_init=1, max_iter=100, n_threads=1
                ).fit(Xd)
            fi = km.fit_info_
            out = dict(
                labels=np.asarray(km.labels_, dtype=np.int64),
                inertia=float(km.inertia_),
                iter=int(fi["iter"]),
                ifault=int(fi["ifault"]),
                n_iter=int(km.n_iter_),
                converged=bool(km.converged_),
                hartigan_stable=bool(km.hartigan_stable_),
                n_optimal_transfers=int(fi["n_optimal_transfers"]),
                n_quick_transfers=int(fi["n_quick_transfers"]),
                n_polish=int(fi.get("n_polish", 0)),
            )
            add(
                f"nat{j}_{tag}",
                Xd,
                centers0=init,
                call=dict(api="estimator", max_iter=100),
                out=out,
                note="public preset, given initial centres",
            )

    arrays["cases.json"] = np.frombuffer(json.dumps(cases, sort_keys=True).encode(), dtype=np.uint8)
    np.savez_compressed(OUT, **arrays)
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes, {len(cases)} cases)")
    for name, c in cases.items():
        e = c["expect"]
        print(
            f"{name:40s} iter={e['iter']} n_iter={e['n_iter']} stable={e['hartigan_stable']} "
            f"ot={e['n_optimal_transfers']} qt={e['n_quick_transfers']} {c['note']}"
        )


if __name__ == "__main__":
    main()
