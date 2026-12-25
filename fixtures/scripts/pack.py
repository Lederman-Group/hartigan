# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Pack R outputs + inputs into fixtures/r_kmeans/<case>.npz and manifest.json.

Usage: python pack.py <workdir> <outdir>
Conventions (see fixtures/README.md): labels are 0-based (R's cluster - 1);
centers/X are row-major float64 (X is stored as float32 when every value is
exactly representable in float32; the loader casts it back exactly).
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import date
from pathlib import Path

import numpy as np

FORMAT_VERSION = 1


def _rd(path: Path, dtype: str, shape) -> np.ndarray:
    return np.fromfile(path, dtype=dtype).reshape(shape)


def main(work: Path, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    for old in outdir.glob("*.npz"):
        old.unlink()
    session = json.loads((work / "r_session.json").read_text())
    cases_meta = {}
    seen_x: dict[str, str] = {}  # sha256 -> case that stores X (deduplication)
    for cdir in sorted((work / "cases").iterdir()):
        meta = json.loads((cdir / "case.json").read_text())
        n, d, k = meta["n"], meta["d"], meta["k"]
        X = _rd(cdir / "X.f64", "<f8", (n, d))
        C0 = _rd(cdir / "centers.f64", "<f8", (k, d))
        arrays = {"init_centers": C0}
        sha = hashlib.sha256(np.ascontiguousarray(X).tobytes()).hexdigest()
        X32 = X.astype(np.float32)
        x_from = seen_x.get(sha)
        if x_from is not None:
            x_storage = "shared"
        elif np.array_equal(X32.astype(np.float64), X):
            arrays["X"], x_storage = X32, "float32_exact"
        else:
            arrays["X"], x_storage = X, "float64"
        seen_x.setdefault(sha, meta["name"])
        runs = []
        for j, (alg, itmax) in enumerate(meta["runs"]):
            res = json.loads((cdir / f"r{j}_result.json").read_text())
            run = {
                "algorithm": alg,
                "iter_max": int(itmax),
                "error": res.get("error"),
                "warnings": list(res.get("warnings") or []),
                "elapsed_sec": res.get("elapsed_sec"),
            }
            if res.get("error") is None:
                lab = _rd(cdir / f"r{j}_cluster.i32", "<i4", (n,)).astype(np.int32) - 1
                arrays[f"r{j}_labels"] = lab
                arrays[f"r{j}_centers"] = _rd(cdir / f"r{j}_centers.f64", "<f8", (k, d))
                arrays[f"r{j}_withinss"] = _rd(cdir / f"r{j}_withinss.f64", "<f8", (k,))
                arrays[f"r{j}_size"] = _rd(cdir / f"r{j}_size.i32", "<i4", (k,))
                run.update(
                    iter=int(res["iter"]),
                    ifault=None if res.get("ifault") is None else int(res["ifault"]),
                    tot_withinss=float.fromhex(res["tot_withinss_hex"]),
                    tot_withinss_hex=res["tot_withinss_hex"],
                    totss=float.fromhex(res["totss_hex"]),
                )
            runs.append(run)
        np.savez_compressed(outdir / f"{meta['name']}.npz", **arrays)
        cases_meta[meta["name"]] = {
            "description": meta["description"],
            "tags": meta["tags"],
            "n": n,
            "d": d,
            "k": k,
            "init": meta["init"],
            "x_storage": x_storage,
            "x_from": x_from,
            "x_sha256": sha,
            "runs": runs,
        }
    manifest = {
        "format_version": FORMAT_VERSION,
        "generated": date.today().isoformat(),
        "generator": "fixtures/scripts/regenerate.sh",
        "R": session,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "label_base": 0,
        "cases": cases_meta,
    }
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=False) + "\n")
    print(f"packed {len(cases_meta)} cases into {outdir}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
