# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Pickled models saved by released versions of ``hartigan``.

``pickled_models/hartigan-<version>.pkl`` (next to this script) holds a
small :class:`hartigan.HartiganKMeans` fitted by that version on
:func:`data`.  ``tests/test_pickled_models.py`` loads every file with the
installed version: a model saved by another version must load with a
``HartiganVersionWarning`` and predict from its saved centres; one saved
by this version must load silently.  Add the file of a new version once,
when it is released (an existing file is never rewritten)::

    python tests/data/make_pickled_model.py           # show what would be written
    python tests/data/make_pickled_model.py --write   # add this version's file

The data come from the uniform draws of NumPy's legacy ``RandomState`` (a
frozen stream) and IEEE arithmetic only: the same bits on every platform.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = HERE / "pickled_models"
PROTOCOL = 4  # readable by every supported Python


def data() -> np.ndarray:
    """60 points in 2-d around 3 centres (legacy RandomState: frozen; noise:
    the sum of 12 uniform draws minus 6, platform-independent bits)."""
    rs = np.random.RandomState(7)
    centres = np.array([[0.0, 0.0], [6.0, 0.0], [0.0, 6.0]])
    u = rs.random_sample((12, 60, 2))
    noise = u[0]
    for i in range(1, 12):
        noise = noise + u[i]
    return np.ascontiguousarray(centres[np.arange(60) % 3] + (noise - 6.0))


def model():
    """The model every version saves (parameters an old version understands)."""
    from hartigan import HartiganKMeans

    return HartiganKMeans(3, algorithm="hogwild", random_state=0).fit(data())


def main(argv: list[str] | None = None) -> int:
    import hartigan

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true", help="add this version's file")
    args = ap.parse_args(argv)
    path = MODELS / f"hartigan-{hartigan.__version__}.pkl"
    if path.exists():
        print(f"{path.name} exists: an existing file is never rewritten")
        return 0
    blob = pickle.dumps(model(), protocol=PROTOCOL)
    if not args.write:
        print(f"would write {path.name} ({len(blob)} bytes); pass --write")
        return 0
    MODELS.mkdir(exist_ok=True)
    path.write_bytes(blob)
    print(f"wrote {path.name} ({len(blob)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
