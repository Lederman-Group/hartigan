# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Golden tests: the frozen presets ``"hartigan-wong-r"`` and
``"hartigan-wong-1979"`` are pinned bit for bit to the oracle fixtures of the
repository (``fixtures/r_kmeans``: R 4.6.2 ``stats::kmeans``;
``fixtures/hw_flavours``: the published 1979 program run as a black box).
Labels, iteration counts and fault codes must be identical; any behavioural
drift of the engine or of a preset fails here.

The fixtures are found through ``hartigan_testkit.fixtures`` (repository
checkout or ``$HARTIGAN_TESTKIT_FIXTURES``); without them the module is
skipped.  The expected numbers of compared runs are asserted, so the tests
cannot silently become vacuous.
"""

import dataclasses
import warnings

import numpy as np
import pytest

from hartigan import HartiganKMeans
from hartigan._hw import PRESETS, HWConfig

fx = pytest.importorskip("hartigan_testkit.fixtures")
if fx.fixtures_dir(required=False) is None or not fx.hw_flavour_cases():
    pytest.skip("oracle fixtures not available", allow_module_level=True)

R_KEY = "qt=1,live=exact,cap=r,prec=f64"
F1979_KEY = "qt=1,live=exact,cap=none,prec=f64"


def test_presets_are_frozen():
    """Changing a preset in place is forbidden: bump its version instead
    (and keep the old golden tests)."""
    assert {name: (p.version, p.config) for name, p in PRESETS.items()} == {
        "hartigan-wong": (
            1,
            HWConfig(True, "exact", "r", "rigorous", True, "polish", True, "repair", True),
        ),
        "hartigan-wong-r": (
            1,
            HWConfig(True, "exact", "r", 0.0, False, "certify", False, "r", True),
        ),
        "hartigan-wong-1979": (
            1,
            HWConfig(True, "exact", None, 0.0, False, "certify", False, "1979", True),
        ),
    }
    with pytest.raises(dataclasses.FrozenInstanceError):
        PRESETS["hartigan-wong-r"].config.tie_tol = 1e-9  # type: ignore[misc]


def _fit(algo, X, C, it):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        km = HartiganKMeans(len(C), algorithm=algo, init=C, max_iter=it, n_threads=1).fit(X)
    return km, [str(x.message) for x in w]


def test_hartigan_wong_r_reproduces_r_kmeans():
    """Every Hartigan-Wong run of fixtures/r_kmeans: labels, R's ``iter``,
    ``ifault``, R's warnings and errors, centres and tot.withinss."""
    n = n_err = 0
    for name in fx.oracle_cases():
        c = fx.load_case(name)
        for r in c.runs:
            if r.algorithm != "Hartigan-Wong":
                continue
            if r.error is not None:
                with pytest.raises(ValueError) as ei:
                    _fit("hartigan-wong-r", c.X, c.init_centers, r.iter_max)
                assert str(ei.value) in r.error, (name, str(ei.value), r.error)
                n_err += 1
                continue
            km, msgs = _fit("hartigan-wong-r", c.X, c.init_centers, r.iter_max)
            fi = km.fit_info_
            assert np.array_equal(km.labels_, r.labels), name
            assert (fi["iter"], fi["ifault"]) == (r.iter, r.ifault), name
            assert km.n_iter_ == r.expected_n_iter and km.converged_ == r.converged, name
            assert sorted(msgs) == sorted(r.warnings), (name, msgs, r.warnings)
            np.testing.assert_allclose(km.cluster_centers_, r.centers, rtol=1e-12, atol=0)
            assert km.inertia_ == pytest.approx(r.tot_withinss, rel=1e-12)
            assert fi["hartigan_wong"]["preset"] == "hartigan-wong-r/v1"
            n += 1
    assert (n, n_err) == (43, 3)


@pytest.mark.parametrize(
    ("algo", "key", "expected"),
    [("hartigan-wong-r", R_KEY, (50, 8)), ("hartigan-wong-1979", F1979_KEY, (50, 8))],
)
def test_presets_reproduce_flavour_oracle(algo, key, expected):
    """Every input of fixtures/hw_flavours with the preset's switches:
    labels, iteration index and fault code; oracle faults 1 and 3 are
    errors; oracle safety stops (fault 5) are safety stops here too."""
    n = n_err = 0
    for name in fx.hw_flavour_cases():
        c = fx.load_hw_case(name)
        for r in c.runs:
            if r.variant != key:
                continue
            if r.ifault in (1, 3) and not (algo == "hartigan-wong-r" and c.k == 1):
                with pytest.raises(ValueError):
                    _fit(algo, c.X, c.init_centers, r.iter_max)
                n_err += 1
                continue
            km, _ = _fit(algo, c.X, c.init_centers, r.iter_max)
            fi = km.fit_info_
            if r.ifault == 3:  # k = 1: R runs MacQueen (one cluster, iter 1)
                assert (fi["ifault"], fi["iter"]) == (None, 1)
                n_err += 1
                continue
            assert fi["ifault"] == r.ifault, (name, fi["ifault"], r.ifault)
            if r.ifault != 5:
                assert np.array_equal(km.labels_, r.labels), name
                assert km.n_iter_ == r.niter, name
            n += 1
    assert (n, n_err) == expected
