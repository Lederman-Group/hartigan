# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Adapters shipped with the testkit itself.

* ``reference.sequential`` -- the slow pure-NumPy exact sequential Hartigan of
  :mod:`hartigan_testkit.reference`; anchor of the ``"sequential"``
  sequential class.  Selected by default.
* ``sklearn.lloyd`` -- ``sklearn.cluster.KMeans(algorithm="lloyd")``: a
  *non-Hartigan* baseline for the benchmark harness and a sanity check of the
  ported scikit-learn tests.  Only on request (``--hk-impl sklearn.lloyd``).
* ``r.hartigan_wong`` -- runs ``stats::kmeans(algorithm="Hartigan-Wong")`` in
  a subprocess (``Rscript`` from :func:`find_rscript`: ``$HK_RSCRIPT``, a
  conda R -- preferably the fixtures' R version -- or ``PATH``); the oracle
  itself, used to validate the oracle tests and for benchmarks.  Only on
  request.  R is executed as a black box; no R code is part of this package.
"""

from __future__ import annotations

import functools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .adapter import Adapter, Capabilities
from .checks import centroids, sq_distances
from .datasets import init_centers_from_rows
from .hw_variants import VARIANTS
from .reference import sequential_hartigan

__all__ = ["hartigan_testkit_adapters", "nearest_labels"]


def _as_dense_2d(X: Any) -> np.ndarray:
    if hasattr(X, "toarray") or type(X).__module__.startswith("scipy.sparse"):
        raise TypeError("sparse input is not supported by this adapter")
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError(f"Expected 2D array, got {X.ndim}D array instead")
    if not np.issubdtype(X.dtype, np.number) or np.iscomplexobj(X):
        raise ValueError(f"unsupported dtype {X.dtype}")
    X = X.astype(np.float64)
    if not np.all(np.isfinite(X)):
        raise ValueError("Input X contains NaN or infinity.")
    return X


def nearest_labels(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Nearest centre, ties to the lowest index (direct differences)."""
    return np.argmin(sq_distances(X, C), axis=1).astype(np.int64)


def _check_k(n: int, k: int) -> None:
    if k < 1:
        raise ValueError(f"n_clusters must be >= 1, got {k}")
    if n < k:
        raise ValueError(f"n_samples={n} should be >= n_clusters={k}.")


# ---------------------------------------------------------------------------
class ReferenceSequentialAdapter(Adapter):
    def __init__(self) -> None:
        super().__init__(
            id="reference.sequential",
            algorithm="sequential",
            package="hartigan-testkit",
            capabilities=Capabilities(
                sample_weight=True,
                float32=True,
                float32_as_float64=True,
                init_centers=True,
                init_labels=True,
                random_init=True,
                orders=("index", "permutation", "reshuffle"),
                default_order="index",
                exact=True,
                monotone=True,
                sequential_class="sequential",
                empty_init_cluster="error",
                duplicate_init_centers="error",
                notes="pure NumPy, O(n k d) per sweep in Python loops; slow",
            ),
            default_selected=True,
            description="testkit reference: exact sequential Hartigan (NumPy)",
        )

    def _fit(
        self,
        X,
        k,
        *,
        init_centers,
        init_labels,
        order,
        max_iter,
        random_state,
        sample_weight,
        tie_tol=None,
        **options,
    ):
        if options:
            raise TypeError(f"unknown options {sorted(options)}")
        X = _as_dense_2d(X)
        n = X.shape[0]
        _check_k(n, k)
        if sample_weight is not None:
            sample_weight = np.asarray(sample_weight, dtype=np.float64)
            if sample_weight.shape != (n,) or not np.all(np.isfinite(sample_weight)):
                raise ValueError("invalid sample_weight")
            if np.any(sample_weight <= 0):
                raise ValueError("reference adapter requires strictly positive weights")
        if init_labels is not None:
            lab0 = np.asarray(init_labels, dtype=np.int64)
        else:
            if init_centers is None:
                init_centers, _ = init_centers_from_rows(
                    X, k, 0 if random_state is None else int(random_state)
                )
            C0 = np.asarray(init_centers, dtype=np.float64)
            if C0.shape != (k, X.shape[1]):
                raise ValueError(
                    f"The shape of the initial centers {C0.shape} does not match "
                    f"the number of clusters {k}."
                )
            lab0 = nearest_labels(X, C0)
        if np.bincount(lab0, minlength=k).min() == 0:
            raise ValueError("empty cluster in the initial partition")
        return sequential_hartigan(
            X,
            lab0,
            k,
            sample_weight=sample_weight,
            order=order,
            max_iter=max_iter,
            # deterministic=True: unseeded calls use the fixed seed 0 (also
            # for the permutation / reshuffle orders)
            random_state=0 if random_state is None else random_state,
            tie_tol=tie_tol,
        )

    def versions(self) -> dict[str, str]:
        from . import __version__

        return {"hartigan-testkit": __version__, "numpy": np.__version__}


# ---------------------------------------------------------------------------
class SklearnLloydAdapter(Adapter):
    def __init__(self) -> None:
        super().__init__(
            id="sklearn.lloyd",
            algorithm="lloyd",
            package="scikit-learn",
            capabilities=Capabilities(
                sample_weight=True,
                float32=True,
                float32_preserved=True,
                sparse=True,
                init_centers=True,
                init_labels=False,
                orders=("index",),
                exact=False,
                monotone=True,
                reports_converged=True,
                threads=False,
                empty_init_cluster="repair",
                estimator=True,
                estimator_features=frozenset(
                    {
                        "predict",
                        "transform",
                        "score",
                        "fit_predict",
                        "fit_transform",
                        "n_init",
                        "init_random",
                        "init_kmeans++",
                        "init_callable",
                        "copy_x",
                        "verbose",
                        "kmeans_plusplus",
                        "feature_names_out",
                        "int_input_float64",
                    }
                ),
                notes="Lloyd baseline, not a Hartigan method",
            ),
            default_selected=False,
            description="sklearn.cluster.KMeans(algorithm='lloyd')",
        )

    def _fit(
        self,
        X,
        k,
        *,
        init_centers,
        init_labels,
        order,
        max_iter,
        random_state,
        sample_weight,
        **options,
    ):
        from sklearn.cluster import KMeans

        init = "k-means++" if init_centers is None else np.asarray(init_centers)
        km = KMeans(
            n_clusters=k,
            init=init,
            n_init=1,
            max_iter=max_iter,
            tol=0.0,
            # deterministic=True: unseeded calls use the fixed seed 0
            random_state=0 if random_state is None else random_state,
            **options,
        )
        km.fit(X, sample_weight=sample_weight)
        return {
            "labels": km.labels_,
            "centers": km.cluster_centers_,
            "n_iter": int(km.n_iter_),
            "converged": bool(km.n_iter_ < max_iter),
            "inertia": float(km.inertia_),
        }

    def make_estimator(self, **params):
        from sklearn.cluster import KMeans

        params.pop("algorithm", None)
        if params.get("random_state") is None:
            params["random_state"] = 0  # deterministic=True
        return KMeans(algorithm="lloyd", **params)

    def kmeans_plusplus(self, X, k, *, random_state=None, **kw):
        from sklearn.cluster import kmeans_plusplus

        return kmeans_plusplus(X, k, random_state=0 if random_state is None else random_state, **kw)

    def versions(self) -> dict[str, str]:
        import sklearn

        return {"scikit-learn": sklearn.__version__, "numpy": np.__version__}


# ---------------------------------------------------------------------------
_R_SCRIPT = r"""
args <- commandArgs(trailingOnly = TRUE); d <- args[1]
m <- jsonlite::fromJSON(file.path(d, "in.json"))
rd <- function(f, n, p) matrix(readBin(file.path(d, f), "double", n = n * p, size = 8,
                                       endian = "little"), nrow = n, ncol = p, byrow = TRUE)
x <- rd("X.f64", m$n, m$d); cen <- rd("C.f64", m$k, m$d)
warns <- character(0); err <- NULL
t0 <- proc.time()[["elapsed"]]
res <- withCallingHandlers(
  tryCatch(kmeans(x, centers = cen, iter.max = m$iter_max, algorithm = m$algorithm),
           error = function(e) { err <<- conditionMessage(e); NULL }),
  warning = function(w) { warns <<- c(warns, conditionMessage(w)); invokeRestart("muffleWarning") })
el <- proc.time()[["elapsed"]] - t0
out <- list(error = err, warnings = I(warns), elapsed_sec = el)
if (!is.null(res)) {
  con <- file(file.path(d, "lab.i32"), "wb"); writeBin(as.integer(res$cluster), con, size = 4,
                                                       endian = "little"); close(con)
  con <- file(file.path(d, "cen.f64"), "wb"); writeBin(as.double(t(res$centers)), con, size = 8,
                                                       endian = "little"); close(con)
  out$iter <- res$iter; out$ifault <- if (is.null(res$ifault)) NA else res$ifault
  out$tot_withinss_hex <- sprintf("%a", res$tot.withinss)
}
writeLines(jsonlite::toJSON(out, auto_unbox = TRUE, null = "null"), file.path(d, "out.json"))
"""


def _r_version(rscript: str) -> str | None:
    try:
        out = subprocess.run(
            [rscript, "--version"], capture_output=True, text=True, timeout=60, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"R scripting front-end version (\S+)", out.stdout + out.stderr)
    return m.group(1) if m else None


def _fixture_r_version() -> str | None:
    try:
        from .fixtures import load_manifest

        m = re.search(r"R version (\S+)", str(load_manifest().get("R", "")))
    except (FileNotFoundError, OSError, ValueError):
        return None
    return m.group(1) if m else None


@functools.cache
def find_rscript() -> str | None:
    """The ``Rscript`` used by the ``r.*`` adapters.

    1. ``$HK_RSCRIPT``;
    2. ``Rscript`` of the active conda environment (``$CONDA_PREFIX``) or of
       this interpreter's prefix;
    3. ``Rscript`` of a sibling conda environment (``<envs dir>/*/bin``),
       preferring the R version that generated the oracle fixtures
       (``fixtures/r_kmeans/manifest.json``);
    4. ``Rscript`` on ``PATH``.
    """
    env = os.environ.get("HK_RSCRIPT")
    if env:
        return env
    cands: list[str] = []
    for prefix in (os.environ.get("CONDA_PREFIX"), sys.prefix):
        if prefix:
            p = Path(prefix) / "bin" / "Rscript"
            if p.is_file() and os.access(p, os.X_OK):
                cands.append(str(p))
    if cands:
        return cands[0]
    envs_dir = Path(sys.prefix).parent
    siblings = sorted(
        str(p) for p in envs_dir.glob("*/bin/Rscript") if p.is_file() and os.access(p, os.X_OK)
    )
    if siblings:
        want = _fixture_r_version()
        if want:
            for c in siblings:
                if _r_version(c) == want:
                    return c
        return siblings[0]
    return shutil.which("Rscript")


class RKmeansAdapter(Adapter):
    """``stats::kmeans`` via ``Rscript`` (one process per fit)."""

    def __init__(self, r_algorithm: str = "Hartigan-Wong") -> None:
        ids = {"Hartigan-Wong": "r.hartigan_wong", "Lloyd": "r.lloyd", "MacQueen": "r.macqueen"}
        hw = r_algorithm == "Hartigan-Wong"
        super().__init__(
            id=ids[r_algorithm],
            algorithm="hartigan-wong" if hw else r_algorithm.lower(),
            package="R stats",
            capabilities=Capabilities(
                sample_weight=False,
                float32=True,
                float32_as_float64=True,
                init_centers=True,
                init_labels=False,
                random_init=True,
                orders=("index",),
                exact=hw,
                fixed_point="float64",  # R's strict floating-point tests
                monotone=hw,
                sequential_class="hartigan-wong-as136" if hw else None,
                r_compatible=hw,
                r_compatible_qtran_cap=hw,
                hw_variants=frozenset({"qt=1,live=exact,cap=r,prec=f64"}) if hw else frozenset(),
                k1=True,
                k_equals_n="error" if hw else "ok",
                empty_init_cluster="error" if hw else "keep",
                duplicate_init_centers="error",
                notes="R subprocess; ~0.2 s overhead per fit",
            ),
            default_selected=False,
            description=f"R stats::kmeans(algorithm='{r_algorithm}') via Rscript",
        )
        self.r_algorithm = r_algorithm

    def available(self) -> tuple[bool, str]:
        rs = find_rscript()
        if rs is None:
            return False, "Rscript not found (set HK_RSCRIPT)"
        return True, ""

    def _fit(
        self,
        X,
        k,
        *,
        init_centers,
        init_labels,
        order,
        max_iter,
        random_state,
        sample_weight,
        **options,
    ):
        if options:
            raise TypeError(f"unknown options {sorted(options)}")
        X = _as_dense_2d(X)
        n, d = X.shape
        _check_k(n, k)
        if init_centers is None:
            init_centers, _ = init_centers_from_rows(
                X, k, 0 if random_state is None else int(random_state)
            )
        C0 = np.ascontiguousarray(init_centers, dtype=np.float64)
        if C0.shape != (k, d):
            raise ValueError(
                f"The shape of the initial centers {C0.shape} does not match "
                f"the number of clusters {k}."
            )
        rscript = find_rscript()
        if rscript is None:
            raise RuntimeError("Rscript not found")
        with tempfile.TemporaryDirectory(prefix="hk_r_") as tmp:
            t = Path(tmp)
            X.astype("<f8").tofile(t / "X.f64")
            C0.astype("<f8").tofile(t / "C.f64")
            (t / "in.json").write_text(
                json.dumps(
                    {
                        "n": n,
                        "d": d,
                        "k": k,
                        "iter_max": int(max_iter),
                        "algorithm": self.r_algorithm,
                    }
                )
            )
            (t / "run.R").write_text(_R_SCRIPT)
            subprocess.run(
                [rscript, "--vanilla", str(t / "run.R"), str(t)],
                check=True,
                capture_output=True,
                text=True,
            )
            out = json.loads((t / "out.json").read_text())
            if out.get("error"):
                raise ValueError(f"R kmeans: {out['error']}")
            lab = np.fromfile(t / "lab.i32", dtype="<i4").astype(np.int64) - 1
            C = np.fromfile(t / "cen.f64", dtype="<f8").reshape(k, d)
        it, ifault = int(out["iter"]), out.get("ifault")
        ifault = None if ifault in (None, "NA") else int(ifault)
        converged = ifault in (0, None) and it <= max_iter
        stop = {0: "converged", 2: "max_iter", 4: "quick_transfer_cap"}.get(ifault, "converged")
        if it > max_iter:
            stop = "max_iter"
        return {
            "labels": lab,
            "centers": C,
            "n_iter": min(it, int(max_iter)),
            "converged": bool(converged),
            "inertia": float.fromhex(out["tot_withinss_hex"]),
            "stop_reason": stop,
            "info": {
                "r_iter": it,
                "ifault": ifault,
                "warnings": list(out["warnings"]),
                "elapsed_sec": out["elapsed_sec"],
            },
        }

    def versions(self) -> dict[str, str]:
        rs = find_rscript()
        if rs is None:
            return {}
        v = subprocess.run([rs, "--version"], capture_output=True, text=True)
        return {"R": (v.stdout or v.stderr).splitlines()[0]}


class OracleHWAdapter(Adapter):
    """The instrumented published AS 136 (run-only oracle build, not
    distributed) with one combination of switches; available when
    ``$HK_ORACLE_DIR`` points to its runner and the libraries are built
    (``$HK_ORACLE_BUILD``).  With ``prec=f32`` the centres and inertia are
    reported in float64 from the labels (as the ``hartigan-wong`` adapters);
    the program's own single-precision centres are in
    ``info["program_centers"]``."""

    def __init__(self, v: dict) -> None:
        from .hw_variants import NAMED, variant_key

        key = variant_key(v)
        sw = f"qt={v['qt']},live={v['live']},cap={v['cap']}"
        if v["prec"] != "f64":
            sw += f",prec={v['prec']}"
        is_r = key == NAMED["r"]
        f64 = v["prec"] == "f64"
        super().__init__(
            id=f"oracle.hw[{sw}]",
            algorithm="hartigan-wong",
            package="AS 136 (1979, StatLib) oracle build",
            capabilities=Capabilities(
                float32=True,
                float32_as_float64=f64,
                init_centers=True,
                random_init=True,
                orders=("index",),
                # Burkardt's live-set test can converge at a partition that is
                # not a Hartigan fixed point (FLAVOURS.md D3); single-precision
                # decisions are fixed points only up to binary32 rounding, and
                # rounding to binary32 can merge near-duplicate initial centres
                # (an empty initial cluster, D1) -- as the hartigan-wong adapters
                exact=f64 and v["live"] != "burkardt",
                monotone=f64,
                sequential_class="hartigan-wong-as136" if is_r else None,
                r_compatible=is_r,
                fixed_point="float64",
                r_compatible_qtran_cap=True,
                hw_variants=frozenset({key}),
                may_cycle_on_near_duplicates=v["qt"] == 0,  # FLAVOURS.md D1
                k1=False,
                k_equals_n="error",
                empty_init_cluster="error",
                duplicate_init_centers="error",
                notes="run-only oracle; not part of any package",
            ),
            default_selected=False,
            description=f"published AS 136 with switches {key}",
        )
        self.v = v

    def _mod(self):
        import importlib
        import sys

        from .fixtures import oracle_dir

        d = oracle_dir()
        if d is None:
            return None
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
        return importlib.import_module("hw_oracle")

    def available(self) -> tuple[bool, str]:
        try:
            mod = self._mod()
        except Exception as exc:
            return False, f"oracle module: {exc}"
        if mod is None:
            return False, "run-only oracle not available ($HK_ORACLE_DIR)"
        lib = mod.default_build_dir() / f"libas136_1979_{self.v['prec']}.so"
        if not lib.exists():
            return False, f"{lib} missing (oracle libraries not built)"
        return True, ""

    def _fit(
        self,
        X,
        k,
        *,
        init_centers,
        init_labels,
        order,
        max_iter,
        random_state,
        sample_weight,
        **options,
    ):
        if options:
            raise TypeError(f"unknown options {sorted(options)}")
        X = _as_dense_2d(X)
        n, d = X.shape
        _check_k(n, k)
        if init_centers is None:
            init_centers, _ = init_centers_from_rows(
                X, k, 0 if random_state is None else int(random_state)
            )
        C0 = np.ascontiguousarray(init_centers, dtype=np.float64)
        if C0.shape != (k, d):
            raise ValueError(
                f"The shape of the initial centers {C0.shape} does not match "
                f"the number of clusters {k}."
            )
        o = self._mod().run_as136(
            X,
            C0,
            max_iter,
            qt=self.v["qt"],
            live=self.v["live"],
            cap=self.v["cap"],
            prec=self.v["prec"],
            safety=1000,
        )
        if o["ifault"] in (1, 3):
            raise ValueError(
                f"AS 136 ifault {o['ifault']} "
                f"({'empty cluster' if o['ifault'] == 1 else 'k out of range'})"
            )
        lab = o["labels"]
        C = o["centers"]
        info: dict[str, Any] = {"ifault": o["ifault"]}
        if self.v["prec"] != "f64":
            info["program_centers"] = C  # the program's single-precision centres
            C = centroids(X, lab, k)  # float64 means of the labels
        diff = X - C[lab]
        stop = {0: "converged", 2: "max_iter", 4: "quick_transfer_cap", 5: "oracle_safety_stop"}[
            o["ifault"]
        ]
        return {
            "labels": lab,
            "centers": C,
            "n_iter": int(o["niter"]),
            "converged": o["ifault"] == 0,
            "inertia": float(np.einsum("ij,ij->", diff, diff)),
            "stop_reason": stop,
            "info": info,
        }


def hartigan_testkit_adapters() -> list[Adapter]:
    """Entry point of the testkit's own adapters."""
    return [
        ReferenceSequentialAdapter(),
        SklearnLloydAdapter(),
        RKmeansAdapter("Hartigan-Wong"),
        RKmeansAdapter("Lloyd"),
        *(OracleHWAdapter(v) for v in VARIANTS),
    ]
