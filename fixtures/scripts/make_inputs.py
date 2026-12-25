# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Write the inputs of every oracle case for run_kmeans.R.

Usage: python make_inputs.py <workdir>   (after export_r_datasets.R)
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases import build_cases


def main(work: Path) -> None:
    out = work / "cases"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    cases = build_cases(work)
    names = [c["name"] for c in cases]
    assert len(set(names)) == len(names), "duplicate case names"
    for c in cases:
        cdir = out / c["name"]
        cdir.mkdir()
        c["X"].astype("<f8").tofile(cdir / "X.f64")
        c["centers"].astype("<f8").tofile(cdir / "centers.f64")
        n, d = c["X"].shape
        meta = {k: v for k, v in c.items() if k not in ("X", "centers")}
        meta.update(n=n, d=d)
        (cdir / "case.json").write_text(json.dumps(meta))
    print(f"{len(cases)} cases written to {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "work"))
