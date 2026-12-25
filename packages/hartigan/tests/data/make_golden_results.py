# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Golden results of ``HartiganKMeans`` on small fixed problems.

``golden_results.json`` (next to this script) holds, for every case of
:data:`CASES`, a hash of ``labels_``, ``n_iter_``, ``float.hex(inertia_)``,
``fit_info_["stop_reason"]`` and ``hartigan_stable_``.
``tests/test_golden_results.py`` recomputes them: any change of a result
must be deliberate.  After one, regenerate the file and add an entry under
"Changes that affect results" in ``CHANGELOG.md``::

    python tests/data/make_golden_results.py            # compare, write nothing
    python tests/data/make_golden_results.py --update   # rewrite the file

The data come from the uniform draws of NumPy's legacy ``RandomState`` (a
frozen stream) and IEEE arithmetic only (:func:`normal`), so they are the
same bits for every NumPy version and platform.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "golden_results.json"

#: (data seed, n, d, components of the mixture, scale of their centres; noise 1)
PROBLEMS = {
    "blobs": (1, 400, 4, 6, 4.0),  # well separated
    "overlap": (5, 800, 3, 10, 1.0),  # overlapping: many transfers
    "wide": (2, 300, 40, 8, 0.6),  # high-dimensional, weakly separated
    "dups": (3, 500, 2, 5, 2.0),  # rounded coordinates: duplicates and exact ties
    "large_k": (4, 1500, 8, 48, 1.5),
}


def normal(rs: np.random.RandomState, size: tuple[int, ...]) -> np.ndarray:
    """Approximately standard normal values from uniform draws only: the sum
    of 12 ``random_sample`` values minus 6, added one at a time.  Every step
    is an exact or correctly rounded IEEE operation, so the values are the
    same bits on every platform (``RandomState.normal`` calls the C
    library's ``log``, whose last bit differs between systems)."""
    u = rs.random_sample((12, *size))
    s = u[0]
    for i in range(1, 12):
        s = s + u[i]
    return s - 6.0


def problem(name: str, dtype: str = "float64", weighted: bool = False):
    """``(X, sample_weight)`` of a named problem (legacy RandomState)."""
    seed, n, d, m, scale = PROBLEMS[name]
    rs = np.random.RandomState(seed)
    C = scale * normal(rs, (m, d))
    X = C[rs.randint(0, m, size=n)] + normal(rs, (n, d))
    if name == "dups":
        X = np.round(X)
    w = 0.5 + 1.5 * rs.random_sample(n) if weighted else None
    return np.ascontiguousarray(X.astype(dtype)), w


def _case(cid: str, prob: str, k: int, *, dtype="float64", weighted=False, **params):
    params = dict(params, random_state=params.get("random_state", 0))
    return {"id": cid, "problem": prob, "k": k, "dtype": dtype, "weighted": weighted,
            "params": params}  # fmt: skip


#: the cases: every algorithm family, both dtypes, weights, both hogwild
#: engines, the finishes, a relocation, stops away from a fixed point
# fmt: off
CASES = [
    _case("sequential", "blobs", 6),
    _case("sequential-f32", "blobs", 6, dtype="float32"),
    _case("sequential-weighted", "blobs", 6, weighted=True),
    _case("sequential-wide", "wide", 8),
    _case("sequential-dups", "dups", 5, init="random", n_init=3),
    _case("sequential-pointwise", "blobs", 6, engine="pointwise", n_threads=1),
    _case("sequential-index-partition", "wide", 8, order="index", init="random_partition"),
    _case("sequential-relocate", "blobs", 9, relocate=True, init="random", n_init=2),
    _case("sequential-tol", "overlap", 12, tol=1e-3, init="random_partition"),
    _case("sequential-max-iter", "overlap", 12, max_iter=2, init="random_partition"),
    _case("hogwild-direct", "blobs", 6, algorithm="hogwild"),
    _case("hogwild-direct-f32", "wide", 8, algorithm="hogwild", dtype="float32"),
    _case("hogwild-direct-weighted", "blobs", 6, algorithm="hogwild", weighted=True),
    _case("hogwild-direct-polish", "dups", 5, algorithm="hogwild", finish="polish"),
    _case("hogwild-direct-max-iter", "overlap", 12, algorithm="hogwild", max_iter=3,
          init="random_partition"),
    _case("hogwild-gemm", "large_k", 40, algorithm="hogwild", hogwild_engine="gemm"),
    _case("hogwild-gemm-f32", "large_k", 40, algorithm="hogwild", hogwild_engine="gemm",
          dtype="float32"),
    _case("hogwild-gemm-weighted", "wide", 8, algorithm="hogwild", hogwild_engine="gemm",
          weighted=True),
    _case("hogwild-gemm-polish", "blobs", 6, algorithm="hogwild", hogwild_engine="gemm",
          finish="polish", batch_fraction=0.3),
    _case("hogwild-stall", "large_k", 40, algorithm="hogwild", stall_fraction=0.01),
    _case("hogwild-tol", "overlap", 12, algorithm="hogwild", tol=1e-3, patience=2),
    _case("smartigan", "overlap", 12, algorithm="smartigan", init="random_partition"),
    _case("smartigan-f32", "wide", 8, algorithm="smartigan", dtype="float32"),
    _case("smartigan-weighted", "dups", 5, algorithm="smartigan", weighted=True),
    _case("smartigan*", "overlap", 12, algorithm="smartigan*"),
    _case("smartigan*-f32", "large_k", 40, algorithm="smartigan*", dtype="float32"),
    _case("smartigan*-weighted", "wide", 8, algorithm="smartigan*", weighted=True),
    _case("hartigan-wong", "overlap", 12, algorithm="hartigan-wong"),
    _case("hartigan-wong-f32", "wide", 8, algorithm="hartigan-wong", dtype="float32"),
    _case("hartigan-wong-dups", "dups", 5, algorithm="hartigan-wong", init="random", n_init=3),
    _case("hartigan-wong-r", "blobs", 6, algorithm="hartigan-wong-r", init="random"),
    _case("hartigan-wong-1979", "wide", 8, algorithm="hartigan-wong-1979", init="random"),
]
# fmt: on


def result(case: dict) -> dict:
    """The golden record of one case."""
    from hartigan import HartiganKMeans

    X, w = problem(case["problem"], case["dtype"], case["weighted"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # ConvergenceWarning of the max_iter case, ...
        km = HartiganKMeans(case["k"], **case["params"]).fit(X, sample_weight=w)
    labels = np.ascontiguousarray(km.labels_, dtype="<i4")
    return {
        "labels_sha256": hashlib.sha256(labels.tobytes()).hexdigest(),
        "n_iter": int(km.n_iter_),
        "inertia": float(km.inertia_).hex(),
        "stop_reason": str(km.fit_info_["stop_reason"]),
        "hartigan_stable": bool(km.hartigan_stable_),
    }


def compute() -> dict[str, dict]:
    return {c["id"]: result(c) for c in CASES}


def load() -> dict[str, dict]:
    return json.loads(GOLDEN.read_text(encoding="utf-8"))["cases"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--update", action="store_true", help=f"rewrite {GOLDEN.name}")
    args = ap.parse_args(argv)
    import hartigan

    new = compute()
    old = load() if GOLDEN.is_file() else {}
    changed = sorted(c for c in new if old.get(c) != new[c])
    for c in changed:
        print(f"{c}: {old.get(c)} -> {new[c]}")
    print(f"{len(changed)} of {len(new)} cases differ from {GOLDEN.name}")
    if args.update:
        doc = {
            "about": "golden results of HartiganKMeans; see make_golden_results.py",
            "hartigan": hartigan.__version__,
            "cases": new,
        }
        GOLDEN.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {GOLDEN}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
