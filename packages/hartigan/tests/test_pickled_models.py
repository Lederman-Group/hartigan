# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Models pickled by released versions load with the installed one
(``tests/data/pickled_models``, written by ``tests/data/make_pickled_model.py``):
silently when saved by this version, with a ``HartiganVersionWarning``
when saved by another; either way they predict from their saved centres."""

from __future__ import annotations

import importlib.util
import pickle
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

import hartigan
from hartigan import HartiganKMeans, HartiganVersionWarning

SCRIPT = Path(__file__).resolve().parent / "data" / "make_pickled_model.py"


def _script():
    spec = importlib.util.spec_from_file_location("make_pickled_model", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


saver = _script() if SCRIPT.is_file() else None
pytestmark = pytest.mark.skipif(saver is None, reason="test data not available")
FILES = [] if saver is None else sorted(saver.MODELS.glob("hartigan-*.pkl"))


def _load(path: Path) -> HartiganKMeans:
    try:
        return pickle.loads(path.read_bytes())
    except ModuleNotFoundError as exc:  # NumPy 2 pickles name numpy._core
        if "numpy._core" in str(exc) and int(np.__version__.split(".")[0]) < 2:
            pytest.skip(f"{path.name} was written with NumPy 2: {exc}")
        raise


def test_a_model_of_this_version_family_is_committed():
    assert FILES, "no pickled models: run tests/data/make_pickled_model.py --write"


@pytest.mark.parametrize("path", FILES, ids=[f.stem for f in FILES])
def test_pickled_model_loads_and_predicts(path):
    saved = re.fullmatch(r"hartigan-(.+)", path.stem).group(1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        km = _load(path)
    ours = [w for w in caught if issubclass(w.category, HartiganVersionWarning)]
    if saved == hartigan.__version__:
        assert not ours, [str(w.message) for w in ours]
    else:  # the version moved on: the warning names both versions
        assert len(ours) == 1
        msg = str(ours[0].message)
        assert f"hartigan {saved}" in msg and f"hartigan {hartigan.__version__}" in msg
    assert isinstance(km, HartiganKMeans) and "_hartigan_version" not in km.__dict__
    X = saver.data()
    C = km.cluster_centers_
    assert C.shape == (3, 2) and C.dtype == np.float64
    # nearest saved centre (lowest index on ties): what predict computes
    d2 = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
    np.testing.assert_array_equal(km.predict(X), d2.argmin(axis=1))
    np.testing.assert_array_equal(km.labels_, d2.argmin(axis=1))  # a fixed point
    assert np.isfinite(km.score(X)) and km.transform(X).shape == (60, 3)
    assert km.get_params()["random_state"] == 0
    assert isinstance(km.fit_info_["summary"], str)
    if saved == hartigan.__version__:  # the same version refits to the same model
        again = saver.model()
        np.testing.assert_array_equal(again.labels_, km.labels_)
        np.testing.assert_array_equal(again.cluster_centers_, km.cluster_centers_)
        assert again.inertia_ == km.inertia_ and again.n_iter_ == km.n_iter_
