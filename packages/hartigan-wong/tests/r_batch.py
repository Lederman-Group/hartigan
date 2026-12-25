# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Run many ``stats::kmeans(algorithm = "Hartigan-Wong")`` calls in one R
process (R as a black box: inputs in, outputs recorded) and compare them with
``hartigan_wong.kmeans_hw`` field by field, bit for bit.

Used by ``tests/test_live_r.py`` and ``benchmarks/r_battery.py``.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import warnings
from pathlib import Path

import numpy as np

from hartigan_wong import HartiganWongError, _engine, kmeans_hw

R_SCRIPT = r"""
args <- commandArgs(trailingOnly = TRUE); dd <- args[1]
probs <- jsonlite::fromJSON(file.path(dd, "problems.json"), simplifyVector = FALSE)
rd <- function(f, n, p) matrix(readBin(file.path(dd, f), "double", n = n * p, size = 8,
                                       endian = "little"), nrow = n, ncol = p, byrow = TRUE)
wr <- function(v, f, size, what) { con <- file(file.path(dd, f), "wb")
  writeBin(what(v), con, size = size, endian = "little"); close(con) }
hx <- function(v) sprintf("%a", v)
for (p in probs) {
  x <- rd(p$x, p$m, p$d)
  cen <- rd(p$c, p$k, p$d)
  warns <- character(0); err <- NULL
  t0 <- proc.time()[["elapsed"]]
  res <- withCallingHandlers(
    tryCatch(kmeans(x, centers = cen, iter.max = p$iter_max, algorithm = "Hartigan-Wong"),
             error = function(e) { err <<- conditionMessage(e); NULL }),
    warning = function(w) { warns <<- c(warns, conditionMessage(w));
                            invokeRestart("muffleWarning") })
  el <- proc.time()[["elapsed"]] - t0
  ld <- .Machine$longdouble.digits
  out <- list(id = p$id, error = err, warnings = I(warns), elapsed = el,
              ldbl_digits = if (is.null(ld)) 53L else as.integer(ld))
  if (!is.null(res)) {
    wr(res$cluster, paste0(p$id, ".lab"), 4, as.integer)
    wr(t(res$centers), paste0(p$id, ".cen"), 8, as.double)
    out$withinss <- I(hx(res$withinss))
    out$size <- I(as.integer(res$size))
    out$iter <- res$iter
    out$ifault <- if (is.null(res$ifault)) NA else res$ifault
    out$tot_withinss <- hx(res$tot.withinss)
    out$totss <- hx(res$totss)
    out$betweenss <- hx(res$betweenss)
  }
  writeLines(jsonlite::toJSON(out, auto_unbox = TRUE, null = "null"),
             file.path(dd, paste0(p$id, ".json")))
}
"""


def run_r_batch(rscript: str, problems: list[dict], tmpdir: str | None = None) -> list[dict]:
    """``problems``: dicts with ``X`` (m, d), ``centers`` (k, d), ``iter_max``.
    Returns R's outputs (labels 0-based, centres, withinss, ..., elapsed)."""
    with tempfile.TemporaryDirectory(prefix="hw_rbatch_", dir=tmpdir) as tmp:
        t = Path(tmp)
        spec = []
        for i, p in enumerate(problems):
            X = np.ascontiguousarray(p["X"], dtype="<f8")
            C = np.ascontiguousarray(p["centers"], dtype="<f8")
            X.tofile(t / f"p{i}.x")
            C.tofile(t / f"p{i}.c")
            spec.append(
                {
                    "id": f"p{i}",
                    "x": f"p{i}.x",
                    "c": f"p{i}.c",
                    "m": X.shape[0],
                    "d": X.shape[1],
                    "k": C.shape[0],
                    "iter_max": int(p["iter_max"]),
                }
            )
        (t / "problems.json").write_text(json.dumps(spec))
        (t / "run.R").write_text(R_SCRIPT)
        proc = subprocess.run(
            [rscript, "--vanilla", str(t / "run.R"), str(t)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"{rscript} failed ({proc.returncode}):\n{proc.stderr[-2000:]}")
        outs = []
        for s in spec:
            o = json.loads((t / f"{s['id']}.json").read_text())
            if o.get("error") is None:
                o["labels"] = np.fromfile(t / f"{s['id']}.lab", dtype="<i4").astype(np.int64) - 1
                o["centers"] = np.fromfile(t / f"{s['id']}.cen", dtype="<f8").reshape(
                    s["k"], s["d"]
                )
                o["withinss"] = np.array([float.fromhex(h) for h in o["withinss"]])
                o["ifault"] = None if o["ifault"] in (None, "NA") else int(o["ifault"])
            outs.append(o)
        return outs


def compare(problem: dict, r: dict) -> list[str]:
    """Differences between R's output and ``kmeans_hw`` (empty = identical)."""
    X, C, it = problem["X"], problem["centers"], problem["iter_max"]
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        try:
            res = kmeans_hw(X, C, it)
            err = None
        except HartiganWongError as exc:
            res, err = None, str(exc)
    if r.get("error") is not None or err is not None:
        return [] if err == r.get("error") else [f"error: ours {err!r} vs R {r.get('error')!r}"]
    diffs = []
    ws = [str(w.message) for w in rec]
    if ws != list(r["warnings"]):
        diffs.append(f"warnings {ws} vs {r['warnings']}")
    if not np.array_equal(res.cluster, r["labels"]):
        diffs.append(f"labels ({int((res.cluster != r['labels']).sum())} differ)")
    if not np.array_equal(res.centers, r["centers"]):
        diffs.append("centers")
    if not np.array_equal(res.withinss, r["withinss"]):
        diffs.append("withinss")
    if res.size.tolist() != list(r["size"]):
        diffs.append("size")
    if res.iter != r["iter"]:
        diffs.append(f"iter {res.iter} vs {r['iter']}")
    if res.ifault != r["ifault"]:
        diffs.append(f"ifault {res.ifault} vs {r['ifault']}")
    # [HW-27]: R's extended sums use R's C long double; bit for bit when this
    # build's long double has the same format, else the spec's tolerance
    exact = r.get("ldbl_digits", 64) == _engine.long_double_digits()
    for f in ("tot_withinss", "totss", "betweenss"):
        ours, theirs = getattr(res, f), float.fromhex(r[f])
        if exact:
            ok = ours == theirs
        elif f == "betweenss":
            ok = abs(ours - theirs) <= 1e-12 * abs(float.fromhex(r["totss"]))
        else:
            ok = abs(ours - theirs) <= 1e-12 * abs(theirs)
        if not ok:
            diffs.append(f"{f} {ours.hex()} vs {r[f]}")
    return diffs


def random_problem(rng: np.random.Generator, size: str = "small") -> dict:
    """A random problem of varied shape, scale and structure (with some R
    error cases, k = 1 and iteration limits).  Never a single centre for
    one-column data: R reads a length-one ``centers`` as the *number* of
    clusters (a documented deviation of this package)."""
    while True:
        p = _random_problem(rng, size)
        if p["centers"].size > 1:
            return p


def _random_problem(rng: np.random.Generator, size: str) -> dict:
    if size == "small":
        m = int(rng.integers(5, 300))
        d = int(rng.integers(1, 8))
    elif size == "large":
        m = int(rng.choice([500, 1000, 2000, 5000, 10000]))
        d = int(rng.choice([1, 2, 3, 5, 10, 20, 50, 100]))
    elif size == "highd":  # the certified fast-distance paths (d >= 64)
        m = int(rng.choice([60, 200, 500, 1000, 3000]))
        d = int(rng.choice([64, 65, 100, 129, 256, 513, 1000, 2048]))
    else:
        raise ValueError(size)
    kind = rng.choice(["mixture", "mixture", "uniform", "int", "dups", "neardup", "aniso"])
    if kind == "mixture":
        k0 = int(rng.integers(1, 12))
        X = rng.normal(size=(k0, d))[rng.integers(0, k0, m)] * rng.uniform(1, 8) + rng.normal(
            size=(m, d)
        )
    elif kind == "uniform":
        X = rng.uniform(-1, 1, size=(m, d))
    elif kind == "int":
        X = rng.integers(0, int(rng.integers(2, 6)), size=(m, d)).astype(np.float64)
    elif kind == "dups":
        base = rng.normal(size=(max(2, m // int(rng.integers(2, 6))), d))
        X = base[rng.integers(0, len(base), m)]
    elif kind == "neardup":
        X = 1e4 + 1e-12 * rng.normal(size=(m, d))
    else:
        X = rng.normal(size=(m, d)) * np.logspace(-3, 3, d)
    X = X * 10.0 ** float(rng.uniform(-8, 8)) + float(rng.choice([0.0, 0.0, 1e3, -1e6]))
    U = np.unique(X, axis=0)
    kmax = max(1, min(40, len(U) - 1 if len(U) > 1 else 1, m - 1))
    k = (
        int(rng.integers(1, kmax + 1))
        if rng.uniform() < 0.1
        else int(rng.integers(2, max(3, kmax + 1)))
    )
    k = max(1, min(k, len(U)))
    C = U[rng.choice(len(U), k, replace=False)]
    r = rng.uniform()
    if r < 0.03:  # duplicated centres -> R error
        C = np.vstack([C, C[:1]])
    elif r < 0.06:  # far-away centre -> empty cluster (R error)
        C = np.vstack([C, np.full((1, d), np.abs(X).max() * 1e3 + 1)])
    elif r < 0.08 and m <= 50:  # k = m (R error)
        C = U[: min(len(U), m)] if len(U) == m else C
    it = int(rng.choice([1, 2, 3, 10, 10, 100, 100]))
    return {"X": X, "centers": C, "iter_max": it, "kind": str(kind)}
