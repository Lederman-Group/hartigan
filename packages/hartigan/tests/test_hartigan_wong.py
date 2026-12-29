# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Hartigan-Wong: public algorithms, developer API, engine invariants, and
the extended engine ``_hwext`` against the published one.

The bit-for-bit comparisons with R and the published program are in
test_hartigan_wong_golden.py (one cluster: here, also against live R); the
switch matrix in test_hw_switch_matrix.py.
"""

import os
import shutil
import subprocess
import warnings

import numpy as np
import pytest
from hartigan_wong import engine as hwe
from hartigan_wong import kmeans_hw
from sklearn.exceptions import ConvergenceWarning

from conftest import blobs
from hartigan import HartiganKMeans, is_hartigan_stable
from hartigan import reference as ref
from hartigan._dev import hartigan_wong
from hartigan._dispatch import core
from hartigan._hwext import HWExt

HW = ["hartigan-wong", "hartigan-wong-r", "hartigan-wong-1979"]


def near_duplicates():
    """Rounding-dominated data (FLAVOURS.md D1, the input of fixture
    ``min_qtran_cap``): 10 near-duplicate points; transfer gains are at
    rounding level and the published quick-transfer stage cycles."""
    ds = pytest.importorskip("hartigan_testkit.datasets")
    X, _ = ds.near_duplicates(10, 2, 3, offset=1e4, eps=1e-12, seed=24)
    C, _ = ds.init_centers_from_rows(X, 4, 24)
    return X, C


def _fit(algo, X, k_or_C, **kw):
    init = k_or_C if not isinstance(k_or_C, int) else "k-means++"
    k = k_or_C if isinstance(k_or_C, int) else len(k_or_C)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        km = HartiganKMeans(k, algorithm=algo, init=init, random_state=0, **kw).fit(X)
    return km, w


def _kinds(w):
    return sorted({x.category.__name__ for x in w})


# --------------------------- public algorithms -------------------------------
def test_robust_is_quiet_and_certified_on_rounding_dominated_data():
    X, C = near_duplicates()
    km, w = _fit("hartigan-wong", X, C, max_iter=100)
    assert _kinds(w) == []
    assert km.converged_ and km.hartigan_stable_
    assert km.fit_info_["hartigan_wong"]["preset"] == "hartigan-wong/v1"
    assert is_hartigan_stable(X, km.labels_)


def test_r_stops_at_its_cap_like_r():
    X, C = near_duplicates()
    km, w = _fit("hartigan-wong-r", X, C, max_iter=100)
    assert (km.fit_info_["ifault"], km.fit_info_["iter"]) == (4, 1)  # R: ifault 4, iter 1
    assert [str(x.message) for x in w] == ["Quick-TRANSfer stage steps exceeded maximum (= 500)"]
    assert not km.converged_


def test_1979_warns_up_front_and_stops_by_safety_limit():
    X, C = near_duplicates()
    km, w = _fit("hartigan-wong-1979", X, C, max_iter=100)
    assert "UserWarning" in _kinds(w)
    assert "no step cap" in str(next(x.message for x in w if x.category is UserWarning))
    assert km.fit_info_["ifault"] == 5
    assert not km.converged_ and "ConvergenceWarning" in _kinds(w)


def test_r_iteration_cap_warning_and_iter_convention():
    X = blobs(n=600, d=3, k=8, sep=1.0, seed=1)
    C = X[:8]
    for it, word in [(1, "iteration"), (2, "iterations")]:
        km, w = _fit("hartigan-wong-r", X, C, max_iter=it)
        if km.fit_info_["ifault"] == 2:
            assert [str(x.message) for x in w] == [f"did not converge in {it} {word}"]
            assert km.fit_info_["iter"] == it + 1 and km.n_iter_ == it
            assert not km.converged_


def test_r_wrapper_errors():
    X = np.array([[0.0], [1.0], [3.0]])
    with pytest.raises(ValueError, match="initial centers are not distinct"):
        _fit("hartigan-wong-r", X, np.array([[0.0], [0.0]]))
    with pytest.raises(ValueError, match="empty cluster: try a better set of initial centers"):
        _fit("hartigan-wong-r", X, np.array([[0.0], [100.0]]))
    with pytest.raises(ValueError, match="must lie between 1 and nrow"):
        _fit("hartigan-wong-r", X, X.copy())
    km, _ = _fit("hartigan-wong-r", X, np.array([[1.0]]))  # k = 1: R runs MacQueen
    assert km.fit_info_["iter"] == 1 and km.fit_info_["ifault"] is None
    with pytest.raises(ValueError, match="IFAULT = 3"):
        _fit("hartigan-wong-1979", X, np.array([[1.0]]))
    with pytest.raises(ValueError, match="empty cluster"):
        _fit("hartigan-wong-1979", X, np.array([[0.0], [0.0]]))
    # the robust default repairs instead (package policy)
    km, _ = _fit("hartigan-wong", X, np.array([[0.0], [0.0]]))
    assert km.fit_info_["restarted"] and np.bincount(km.labels_).min() == 1


@pytest.mark.parametrize("algo", HW)
def test_sample_weights_rejected(algo, X_blobs):
    with pytest.raises(ValueError, match="sample weights"):
        HartiganKMeans(3, algorithm=algo).fit(X_blobs, sample_weight=np.arange(300) + 1.0)


@pytest.mark.parametrize("algo", HW)
def test_float32_equals_float64_and_threads(algo):
    X = blobs(n=500, d=20, k=6, sep=0.8, seed=5).astype(np.float32)
    C = X[:6].astype(np.float64)
    a, _ = _fit(algo, X, C, n_threads=1)
    b, _ = _fit(algo, X.astype(np.float64), C, n_threads=4)
    np.testing.assert_array_equal(a.labels_, b.labels_)
    assert a.cluster_centers_.dtype == np.float32
    assert a.fit_info_["iter"] == b.fit_info_["iter"]


@pytest.mark.parametrize("variant", ["baseline", "x86_64_v3", "x86_64_v4"])
def test_isa_variants_identical(variant):
    from hartigan._dispatch import available_variants, get_variant

    if variant not in available_variants():
        pytest.skip(f"{variant} not available")
    mod = get_variant(variant)
    X = blobs(n=400, d=40, k=6, sep=0.6, seed=2)
    lab = (np.arange(400) % 6).astype(np.int32)
    outs = []
    for m in (core, mod):
        lab_c = lab.copy()
        C, info = m.run(X, None, lab_c, 6, X[:6].copy(), {"algorithm": "hartigan-wong"}, None)
        outs.append((lab_c, np.asarray(C), info["iter"]))
    np.testing.assert_array_equal(outs[0][0], outs[1][0])
    np.testing.assert_array_equal(outs[0][1], outs[1][1])
    assert outs[0][2] == outs[1][2]


# --------------------------- engine invariants -------------------------------
@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("d", [16, 64, 300])
def test_fast_distances_never_change_a_decision(seed, d):
    """The certified vectorised distances decide on intervals and fall back to
    the sequential sum; integer data creates many exact ties."""
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 3, size=(300, d)).astype(np.float64)
    X[150:] += rng.normal(scale=1e-9, size=(150, d))
    C = X[rng.choice(300, 8, replace=False)]
    if len(np.unique(C, axis=0)) < 8:
        C = C + np.arange(8)[:, None] * 1e-3
    for live in ("exact", "off"):
        a = hartigan_wong(X, 8, C, max_iter=50, live_sets=live, fast_distances=True)
        b = hartigan_wong(X, 8, C, max_iter=50, live_sets=live, fast_distances=False)
        np.testing.assert_array_equal(a["labels"], b["labels"])
        np.testing.assert_array_equal(a["centers"], b["centers"])
        assert (a["iter"], a["ifault"]) == (b["iter"], b["ifault"])
        assert b["info"]["n_dist_fast"] == 0


def _ref_problem(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(20, 120))
    d = int(rng.integers(1, 5))
    k = int(rng.integers(2, 7))
    X = rng.normal(size=(k, d))[rng.integers(0, k, n)] * 2 + rng.normal(size=(n, d))
    if seed % 3 == 0:
        X = np.round(X)  # ties and duplicates
    return X, k


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize(
    "sw",
    [
        dict(quick_transfer=False),
        dict(qtran_cap=7),
        dict(qtran_cap=None, live_sets="burkardt"),
        dict(tie_tol=1e-6),
        dict(tie_tol=1e-6, cycle_detection=True, live_sets="off"),
        dict(rigorous=True),
        dict(rigorous=True, quick_transfer=False, live_sets="off"),
        dict(rigorous=True, live_sets="burkardt", qtran_cap=None, tie_tol=1e-9),
        dict(cycle_detection=True, quick_transfer=False, live_sets="off"),
    ],
    ids=lambda s: ",".join(f"{k}={v}" for k, v in s.items()),
)
def test_engine_matches_reference(seed, sw):
    """The compiled engine equals the pure-Python reference written from the
    specification, including the extensions (tie tolerance, cycle detection)."""
    X, k = _ref_problem(seed)
    lab0 = (np.random.default_rng(seed).permutation(len(X)) % k).astype(np.int32)
    cap = sw.get("qtran_cap", "r")
    params = {
        "algorithm": "hartigan-wong",
        "order": "index",
        "max_iter": 30,
        "finish": "certify",
        "quick_transfer": sw.get("quick_transfer", True),
        "live_sets": sw.get("live_sets", "exact"),
        "qtran_cap": 50 * len(X) if cap == "r" else (cap or 0),
        "hw_tie_tol": sw.get("tie_tol", 0.0),
        "hw_rigorous": sw.get("rigorous", False),
        "hw_cycle_detection": sw.get("cycle_detection", False),
    }
    lab = lab0.copy()
    C, info = core.run(np.ascontiguousarray(X), None, lab, k, None, params, None)
    rl, rc, rinfo = ref.hartigan_wong(
        X,
        lab0,
        k,
        max_iter=30,
        quick_transfer=params["quick_transfer"],
        live_sets=params["live_sets"],
        qtran_cap=params["qtran_cap"] or None,
        tie_tol=params["hw_tie_tol"],
        rigorous=params["hw_rigorous"],
        cycle_detection=params["hw_cycle_detection"],
        quick_safety=1000 * len(X),
    )
    np.testing.assert_array_equal(lab, rl)
    np.testing.assert_array_equal(np.asarray(C), rc)
    assert (info["ifault"], info["iter"]) == (rinfo["ifault"], rinfo["iter"])
    np.testing.assert_array_equal(np.asarray(info["withinss"]), rinfo["withinss"])


def test_tie_tol_zero_is_the_published_rule():
    X, C = near_duplicates()
    a = hartigan_wong(X, len(C), C, max_iter=20, tie_tol=0.0)
    b = hartigan_wong(X, len(C), C, max_iter=20)
    np.testing.assert_array_equal(a["labels"], b["labels"])


def test_cycle_detection_fires_and_robust_finishes():
    X, C = near_duplicates()
    with pytest.warns(ConvergenceWarning, match="cycle detected"):
        res = hartigan_wong(X, len(C), C, max_iter=100, qtran_cap=None, cycle_detection=True)
    assert res["ifault"] == 6 and res["stop_reason"] == "cycle"
    with pytest.warns(ConvergenceWarning, match="cycle detected"):
        res = hartigan_wong(
            X, len(C), C, max_iter=100, qtran_cap=None, cycle_detection=True, finish="polish"
        )
    assert res["converged"] and res["hartigan_stable"]


def test_safety_limit_of_an_uncapped_stage():
    X, C = near_duplicates()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = hartigan_wong(X, len(C), C, max_iter=100, qtran_cap=None)
    assert res["ifault"] == 5 and res["stop_reason"] == "quick_transfer_safety_limit"
    assert res["info"]["n_quick_steps"] == 1000 * len(X)  # the step that hit the limit
    assert {x.category for x in w} == {UserWarning, ConvergenceWarning}


@pytest.mark.parametrize("n", [1000, 2_147_483, 42_949_673, 42_949_674, 10**9])
def test_step_limits_saturate_like_r(n):
    """Spec [HW-17]/[HW-23]: R's cap min(2**31 - 1, 50 n) and the safety
    limit min(2**31 - 1, 1000 n) saturate at INT_MAX, as in hartigan-wong
    (the limits only; no run of that size)."""
    from hartigan_wong import FLAVOURS

    from hartigan import _hw, _hwcore

    int_max = 2**31 - 1
    cap = _hw.cap_steps(_hw.PRESETS["hartigan-wong-r"].config, n)
    assert cap == min(int_max, 50 * n) == FLAVOURS["r"].cap_steps(n)
    assert _hw.cap_steps(_hw.PRESETS["hartigan-wong"].config, n) == cap
    assert _hw.cap_steps(_hw.PRESETS["hartigan-wong-1979"].config, n) == 0
    safety = min(int_max, 1000 * n)  # every stage, whatever the cap ([HW-17])
    assert _hwcore.safety_limit(n) == safety == FLAVOURS["1979"].safety_steps(n)
    assert safety == FLAVOURS["r"].safety_steps(n) >= cap
    assert (n > 42_949_672) == (cap == int_max)


@pytest.mark.parametrize("cap_of_m", [None, "50m", "1000m", "1000m+1", "2000m"])
def test_integer_cap_above_the_safety_limit(cap_of_m):
    """Spec [HW-17]: the safety limit S = 1000 m stops every stage, the
    cap C winning a tie -- fault 4 at C <= S, fault 5 at S for C > S or no
    cap -- identically in both engines of ``hartigan`` (the published path
    and ``HWExt``, from centres and from a partition), the reference model
    and ``hartigan_wong.kmeans_hw``."""
    from hartigan_wong import FLAVOURS, kmeans_hw

    X, C = near_duplicates()  # the quick-transfer stage cycles
    m, k = len(X), len(C)
    caps = {"50m": 50 * m, "1000m": 1000 * m, "1000m+1": 1000 * m + 1, "2000m": 2000 * m}
    cap = caps.get(cap_of_m)
    S = 1000 * m
    fault = 4 if cap is not None and cap <= S else 5
    kw = dict(max_iter=100, qtran_cap=cap)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pub = hartigan_wong(X, k, C, **kw)  # the published engine (hartigan_wong.engine)
        ext = hartigan_wong(X, k, C, order="permutation", **kw)  # HWExt (an extension on)
        part = hartigan_wong(X, k, labels=pub["labels"].copy(), **kw)  # HWExt, partition start
        flavour = FLAVOURS["1979"].replace(name="cap", qtran_cap=cap)
        hw = kmeans_hw(X, C, 100, flavour=flavour)
    lab_ref, _, info_ref = ref.hartigan_wong(X, None, k, init_centers=C, quick_safety=S, **kw)
    assert pub["ifault"] == ext["ifault"] == part["ifault"] == hw.ifault == fault
    assert info_ref["ifault"] == fault
    np.testing.assert_array_equal(pub["labels"], hw.cluster)
    np.testing.assert_array_equal(pub["labels"], lab_ref)
    np.testing.assert_array_equal(pub["centers"], hw.centers)
    assert pub["iter"] == hw.iter == info_ref["iter"]
    _, _, info_part = ref.hartigan_wong(X, pub["labels"].copy(), k, quick_safety=S, **kw)
    assert info_part["ifault"] == fault


@pytest.mark.parametrize(
    ("sw", "risky"),
    [
        (dict(), False),  # R's switches
        (dict(qtran_cap=None), True),
        (dict(qtran_cap=None, cycle_detection=True), False),
        (dict(qtran_cap=None, tie_tol=1e-9), True),  # a relative margin does not protect
        (dict(qtran_cap=None, tie_tol="rigorous"), False),
        (dict(quick_transfer=False), True),
        (dict(live_sets="off"), True),
        (dict(live_sets="off", tie_tol="rigorous"), False),
        (dict(live_sets="burkardt"), True),
        (dict(live_sets="burkardt", finish="polish"), False),
    ],
)
def test_risky_settings_warn_once_at_start(sw, risky):
    X = blobs(n=200, d=2, k=4, seed=3)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        hartigan_wong(X, 4, X[:4], max_iter=50, **sw)
    assert sum(x.category is UserWarning for x in w) == int(risky)


def test_duplicate_rows_are_reported_in_the_risk_warning():
    X = np.repeat(blobs(n=50, d=2, k=3, seed=1), 2, axis=0)
    with pytest.warns(UserWarning, match="50 exact duplicate rows"):
        hartigan_wong(X, 3, X[[0, 2, 4]], max_iter=20, qtran_cap=None)


def test_dev_api_validation():
    X = blobs(n=50, d=2, k=3, seed=1)
    for bad in (
        dict(live_sets="all"),
        dict(qtran_cap=0),
        dict(tie_tol=1.0),
        dict(quick_transfer="yes"),
        dict(finish="resume"),
        dict(errors="raise"),
        dict(max_iter=0),
    ):
        with pytest.raises(ValueError):
            hartigan_wong(X, 3, X[:3], **bad)
    with pytest.raises(ValueError, match="exactly one"):
        hartigan_wong(X, 3)
    with pytest.raises(ValueError, match="same number of columns"):
        hartigan_wong(X, 3, np.zeros((3, 5)))


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("d", [16, 24, 33, 128, 130, 300])
def test_robust_screen_never_changes_a_decision(seed, d):
    """The robust engine (``_hwext``) decides on
    certified enclosures of the sequential sums (16-lane sums of the same
    terms) and caches the own-cluster enclosure; every decision, the
    counters and the radii equal those of the plain sequential sums."""
    rng = np.random.default_rng(100 + seed)
    n = 260
    if seed % 3 == 0:
        X = rng.integers(0, 3, size=(n, d)).astype(np.float64)  # exact ties
    elif seed % 3 == 1:
        X = 1e4 + rng.normal(size=(n, d)) * 1e-11  # rounding-dominated
    else:
        X = rng.normal(size=(n, d)) + 4 * rng.integers(0, 4, size=(n, 1))
    C = X[rng.choice(n, 9, replace=False)] + rng.normal(size=(9, d)) * 1e-3
    kw = dict(max_iter=50, tie_tol="rigorous", cycle_detection=True, live_sets="exact")
    for order in ("index", "permutation"):
        a = hartigan_wong(X, 9, C, order=order, fast_distances=True, **kw)
        b = hartigan_wong(X, 9, C, order=order, fast_distances=False, **kw)
        np.testing.assert_array_equal(a["labels"], b["labels"])
        np.testing.assert_array_equal(a["centers"], b["centers"])
        assert (a["iter"], a["ifault"]) == (b["iter"], b["ifault"])
        # the counters, the switches themselves and the wall times
        skip = ("n_dist", "hartigan_wong", "phases")
        ia = {key: v for key, v in a["info"].items() if not key.startswith(skip)}
        ib = {key: v for key, v in b["info"].items() if not key.startswith(skip)}
        assert repr(ia) == repr(ib)
        assert b["info"]["n_dist_fast"] == 0
        assert a["info"]["n_dist_fast"] > 0


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("d", [16, 40, 200])
def test_robust_enclosures_on_float32_partition_start_and_ties(seed, d):
    """The enclosure path (``fast_distances``) against the
    sequential sums with float32 input read as fl64(x) - mu (no copy), with
    centring, a partition start, and inputs made of exact ties / rounding-
    level differences (overlapping enclosures force the sequential sums)."""
    rng = np.random.default_rng(700 + seed)
    n = 240
    if seed % 4 == 0:
        X = rng.integers(0, 2, size=(n, d)).astype(np.float32)
    elif seed % 4 == 1:
        X = (1e3 + rng.normal(size=(n, d)) * 1e-4).astype(np.float32)
    elif seed % 4 == 2:
        X = np.repeat(rng.normal(size=(n // 4, d)), 4, axis=0).astype(np.float32)
    else:
        X = (rng.normal(size=(n, d)) + 3 * rng.integers(0, 3, size=(n, 1))).astype(np.float32)
    lab = np.arange(n) % 7
    rng.shuffle(lab)
    kw = dict(max_iter=40, tie_tol="rigorous", cycle_detection=True, center=True)
    for start in ("labels", "centers"):
        extra = (
            dict(labels=lab)
            if start == "labels"
            else dict(centers=X[rng.choice(n, 7, replace=False)].astype(np.float64) + 1e-3)
        )
        a = hartigan_wong(X, 7, fast_distances=True, **kw, **extra)
        b = hartigan_wong(X, 7, fast_distances=False, **kw, **extra)
        c = hartigan_wong(X.astype(np.float64), 7, fast_distances=True, **kw, **extra)
        for r in (b, c):
            np.testing.assert_array_equal(a["labels"], r["labels"])
            np.testing.assert_array_equal(
                a["centers"], np.asarray(r["centers"]).astype(a["centers"].dtype)
            )
            assert (a["iter"], a["ifault"]) == (r["iter"], r["ifault"])
        assert a["info"]["n_dist_fast"] > 0


# --------------------------- the extended engine (_hwext) ---------------------
def _problem(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(5, 250))
    d = int(rng.integers(1, 7))
    kind = seed % 4
    if kind == 0:
        X = rng.normal(size=(n, d))
    elif kind == 1:
        X = rng.integers(0, 3, size=(n, d)).astype(float)  # exact ties
    elif kind == 2:
        X = 1e4 + rng.normal(size=(n, d)) * 1e-11  # rounding-dominated
    else:
        X = np.repeat(rng.normal(size=(max(1, n // 4), d)), 4, axis=0)[:n] + 0.0
    n = len(X)
    k = int(rng.integers(2, max(3, min(n, 12))))
    C = X[rng.choice(n, k, replace=False)] + rng.normal(size=(k, d)) * 0.01
    return np.ascontiguousarray(X), np.ascontiguousarray(C)


def _ext_run(X, C, iter_max, quick, live, cap, safety):
    live_sets = ("off", "exact", "burkardt")[live]  # the engine's live-set codes
    e = HWExt(X, len(C), quick_transfer=quick, live_sets=live_sets, qtran_cap=cap, safety=safety)
    if not e.start_from_centers(C):
        return {"fault": 1, "labels": e.labels.copy()}
    fault, it, hist = 2, iter_max, []
    for j in range(1, iter_max + 1):
        st, mv = e.iterate()
        hist.append(mv)
        if st is not None:
            fault, it = st, j
            break
    Cf, W = e.finish()
    c = e.counters
    return dict(
        fault=fault,
        iter=it,
        labels=e.labels.copy(),
        centers=Cf,
        withinss=W,
        history=hist,
        n_optimal_transfers=c["n_optimal_transfers"],
        n_quick_transfers=c["n_quick_transfers"],
        n_quick_visits=c["n_quick_visits"],
    )


# _hwext with the extensions off == the published engine (bit for bit)
@pytest.mark.parametrize("seed", range(40))
def test_hwext_published_mode_matches_hartigan_wong_engine(seed):
    X, C = _problem(seed)
    m = len(X)
    for quick, live, cap, iter_max in [
        (True, 1, 50 * m, 10), (True, 1, 0, 10), (False, 1, 0, 10), (True, 2, 50 * m, 10),
        (True, 0, 50 * m, 10), (True, 1, 50 * m, 1), (True, 1, 7, 10),
    ]:  # fmt: skip
        safety = 1000 * m  # every stage, whatever the cap ([HW-17])
        a = hwe.run(X, C, iter_max, quick, live, cap, safety, history=True)
        b = _ext_run(X, C, iter_max, quick, live, cap, safety)
        assert a["fault"] == b["fault"]
        np.testing.assert_array_equal(a["labels"], b["labels"])
        if a["fault"] == 1:
            continue
        assert a["iter"] == b["iter"]
        assert list(a["history"]) == b["history"]
        np.testing.assert_array_equal(a["centers"], b["centers"])
        np.testing.assert_array_equal(a["withinss"], b["withinss"])
        for key in ("n_optimal_transfers", "n_quick_transfers", "n_quick_visits"):
            assert a[key] == b[key], key


@pytest.mark.parametrize("seed", range(12))
def test_hwext_partition_start_at_fixed_point_makes_no_transfer(seed):
    X, C = _problem(seed)
    a = hwe.run(X, C, 100, True, 1, 50 * len(X), 0)
    if a["fault"] != 0:
        pytest.skip("not converged")
    e = HWExt(X, len(C), qtran_cap=50 * len(X))
    e.start_from_labels(a["labels"])
    st, mv = e.iterate()
    assert (st, mv) == (0, 0)  # every cluster live in pass 1: a full fixed-point check


def test_hwext_rejects_bad_arguments():
    X, C = _problem(0)
    with pytest.raises(ValueError):
        HWExt(X, 1)
    with pytest.raises(ValueError):
        HWExt(X, 3, live_sets="all")
    with pytest.raises(ValueError):
        HWExt(X, 3, order="random")
    with pytest.raises(ValueError):
        HWExt(X, 3, tie_tol=1.0)
    e = HWExt(X, 3)
    with pytest.raises(RuntimeError):
        e.iterate()
    with pytest.raises(ValueError):
        e.start_from_labels(np.zeros(len(X), dtype=np.int64))  # empty clusters


# the extensions (switches beyond R and 1979) on rounding-dominated fixtures;
# the expected values are recorded outputs
def _case(name):
    fx = pytest.importorskip("hartigan_testkit.fixtures")
    c = fx.load_case(name)
    return np.ascontiguousarray(c.X, dtype=np.float64), np.asarray(c.init_centers, float)


@pytest.mark.parametrize(
    ("kw", "ifault", "iter_", "steps"),
    [
        (dict(qtran_cap="r"), 4, 1, 100000),
        (dict(qtran_cap=None), 5, 1, 2000000),
        (dict(qtran_cap=None, cycle_detection=True), 6, 1, 78000),
        (dict(live_sets="off", cycle_detection=True), 6, 1, 78000),
        (dict(tie_tol="rigorous"), 0, 3, 7491),
    ],
)
def test_hw_faults_on_rounding_dominated_fixture(kw, ifault, iter_, steps):
    X, C = _case("neardup_qtran_s1")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = hartigan_wong(X, len(C), C, max_iter=30, **kw)
    assert (r["ifault"], r["iter"], r["info"]["n_quick_steps"]) == (ifault, iter_, steps)


def test_robust_preset_ends_at_verified_fixed_point_on_neardup():
    for name in ("neardup_qtran_s1", "neardup5d_qtran_s2"):
        X, C = _case(name)
        km = HartiganKMeans(len(C), algorithm="hartigan-wong", init=C, n_init=1).fit(X)
        assert km.converged_ and km.hartigan_stable_
        assert km.fit_info_["ifault"] == 0


def test_reshuffle_converges_with_a_transfer_free_pass():
    X, C = _case("dups_k7_s0")
    r = hartigan_wong(X, len(C), C, max_iter=100, order="reshuffle", seed=3)
    assert r["ifault"] == 0 and r["info"]["history_moves"][-1] == 0


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_hwext_finish_spare_columns(dtype):
    """Large m: finish() writes its coordinate-major column groups into the
    run's dead per-point arrays (no m-sized buffer).  Same bits as the
    coordinate-major sums done directly; afterwards iterate() needs a new
    start, and a new start works (the enclosure cache was invalidated)."""
    rng = np.random.default_rng(5)
    m, d, k = 70000, 5, 6  # (2 MiB) // (8 m) < 4 columns: spare path
    X = (rng.normal(size=(m, d)) * [1, 10, 100, 0.1, 3]).astype(dtype)
    C = X[:k].astype(np.float64)
    e = HWExt(X, k, qtran_cap=50 * m)
    assert e.start_from_centers(C)
    for _ in range(3):
        if e.iterate()[0] is not None:
            break
    lab = e.labels.copy()
    Cf, W = e.finish()
    Xd = X.astype(np.float64)
    ref = np.zeros(k)
    for j in range(d):  # [HW-20]: j outer, i inner, one running sum per cluster
        t = (Xd[:, j] - Cf[lab, j]) ** 2
        for i in range(m):
            ref[lab[i]] += t[i]
    np.testing.assert_array_equal(W, ref)
    with pytest.raises(RuntimeError):
        e.iterate()
    assert e.start_from_labels(lab)
    st, _ = e.iterate()
    assert st in (None, 0)


@pytest.mark.parametrize("algo", ["hartigan-wong-r", "hartigan-wong-1979"])
def test_reproducing_presets_return_the_programs_moments(algo):
    """The R / 1979 presets return the program's centres, withinss and SSE
    bit for bit (not the compensated original-coordinate moments)."""
    from hartigan_wong import kmeans_hw

    X = blobs(n=300, d=3, k=4, seed=5) + 1e4  # an offset: the sums differ
    C = X[[0, 100, 200, 299]]
    km = HartiganKMeans(4, algorithm=algo, init=C, n_init=1, max_iter=50).fit(X)
    hw = kmeans_hw(X, C, 50, flavour=algo.removeprefix("hartigan-wong-"))
    np.testing.assert_array_equal(km.labels_, hw.cluster)
    np.testing.assert_array_equal(km.cluster_centers_, hw.centers)
    np.testing.assert_array_equal(km.fit_info_["withinss"], hw.withinss)
    assert km.fit_info_["tot_withinss"] == hw.tot_withinss
    assert km.inertia_ == hw.tot_withinss


# --------------------------- one cluster with R's semantics ---------------------
#: R runs MacQueen's algorithm for k = 1: ordinary data; a column whose mean
#: R rounds differently from the compensated mean (R: centre 1e16, SSE 8);
#: a single row (R accepts one centre there); large offsets
K1_DATA = {
    "normal_20x3": np.random.default_rng(0).standard_normal((20, 3)),
    "1e16_column": np.array([[1e16], [1e16 + 2], [1e16 + 2]]),
    "one_row": np.array([[1.0]]),
    "offsets_200x4": np.random.default_rng(1).normal(size=(200, 4)) * [1, 1e-3, 1e3, 7]
    + [1e8, 0.0, -1e12, 3.0],
}


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("name", sorted(K1_DATA))
def test_r_preset_one_cluster_is_kmeans_hw(name, dtype):
    """``hartigan-wong-r`` with k = 1 returns ``kmeans_hw``'s one-cluster
    result bit for bit: labels, centres, ``inertia_``, ``withinss``,
    ``tot_withinss``, ``iter``, ``ifault`` (None), ``n_iter_`` and
    ``converged_``, whatever the start and the number of restarts.  float32
    data are read as their float64 values (as with more clusters); the
    centres are returned in float32."""
    X = K1_DATA[name].astype(dtype)
    hw = kmeans_hw(X, X[:1], 10)
    C = hw.centers.astype(dtype)
    starts = ({}, {"init": "random", "n_init": 3}, {"init": X[-1:] + 1})
    for kw in starts:
        km = HartiganKMeans(1, algorithm="hartigan-wong-r", random_state=0, **kw).fit(X)
        fi = km.fit_info_
        np.testing.assert_array_equal(km.labels_, hw.cluster)
        assert km.cluster_centers_.dtype == dtype
        assert km.cluster_centers_.tobytes() == C.tobytes(), (kw, km.cluster_centers_, C)
        assert km.inertia_ == hw.tot_withinss
        assert fi["withinss"] == [float(hw.withinss[0])]
        assert fi["tot_withinss"] == hw.tot_withinss
        assert (fi["iter"], fi["ifault"]) == (hw.iter, hw.ifault) == (1, None)
        assert (km.n_iter_, km.converged_) == (hw.n_iter, hw.converged)
        assert [r["inertia"] for r in fi["restarts"]] == [hw.tot_withinss] * km.fit_info_["n_init"]


def test_r_preset_one_cluster_examples():
    """R's values: withinss filled in on ordinary data; R's centre 1e16 and
    SSE 8 (not the compensated mean 1e16 + 2 and SSE 4); one row accepted,
    k = n > 1 still R's error."""
    km = HartiganKMeans(1, algorithm="hartigan-wong-r").fit(K1_DATA["normal_20x3"])
    assert km.fit_info_["withinss"] == [km.inertia_] and km.inertia_ > 40
    assert km.fit_info_["tot_withinss"] == km.inertia_
    km = HartiganKMeans(1, algorithm="hartigan-wong-r").fit(K1_DATA["1e16_column"])
    assert (km.cluster_centers_[0, 0], km.inertia_) == (1e16, 8.0)
    km = HartiganKMeans(1, algorithm="hartigan-wong-r").fit([[1.0]])
    assert (km.cluster_centers_[0, 0], km.inertia_, km.labels_.tolist()) == (1.0, 0.0, [0])
    assert (km.fit_info_["iter"], km.fit_info_["ifault"]) == (1, None)
    with pytest.raises(ValueError, match="must lie between 1 and nrow"):
        HartiganKMeans(2, algorithm="hartigan-wong-r").fit([[0.0], [1.0]])
    with pytest.raises(ValueError, match="IFAULT = 3"):
        HartiganKMeans(1, algorithm="hartigan-wong-1979").fit([[1.0]])


def test_dev_api_errors_r_reports_r_one_cluster_fields():
    """The developer API with ``errors="r"``: R's ``withinss``,
    ``tot_withinss``, ``iter`` and ``ifault`` for k = 1 (its centres and
    inertia are the compensated moments, as with more clusters)."""
    X = K1_DATA["1e16_column"]
    hw = kmeans_hw(X, X[:1], 10)
    r = hartigan_wong(X, 1, X[:1], errors="r")
    np.testing.assert_array_equal(r["withinss"], hw.withinss)
    assert r["tot_withinss"] == hw.tot_withinss
    assert (r["iter"], r["ifault"]) == (1, None)


RSCRIPT = os.environ.get("HK_RSCRIPT") or shutil.which("Rscript")


@pytest.mark.skipif(RSCRIPT is None, reason="Rscript not available (set HK_RSCRIPT)")
def test_r_preset_one_cluster_matches_live_r(tmp_path):
    """``kmeans(x, 1)`` in live R on the one-cluster inputs, random problems
    with offsets (the order of R's sums matters) and float32 data (R gets
    their float64 values): centre, withinss, tot.withinss, iter and ifault
    (NULL) bit for bit."""
    rng = np.random.default_rng(20261227)
    probs = [K1_DATA[name] for name in sorted(K1_DATA)]
    for _ in range(12):
        m, d = int(rng.integers(1, 60)), int(rng.integers(1, 6))
        scale = 10.0 ** rng.integers(-3, 4, size=d)
        offset = 10.0 ** rng.integers(0, 17, size=d) * rng.choice([-1.0, 1.0], size=d)
        probs.append(rng.normal(size=(m, d)) * scale + offset)
    probs += [K1_DATA["normal_20x3"].astype(np.float32), probs[-1].astype(np.float32)]
    for i, X in enumerate(probs):
        vals = np.asarray(X, dtype=np.float64).ravel()
        (tmp_path / f"x{i}.txt").write_text("\n".join(map(float.hex, vals)) + "\n")
    dims = ", ".join(str(X.shape[1]) for X in probs)
    (tmp_path / "run.R").write_text(
        f"""
d <- c({dims})
for (i in seq_along(d)) {{
  x <- matrix(as.numeric(readLines(sprintf("x%d.txt", i - 1))), ncol = d[i], byrow = TRUE)
  set.seed(i)
  r <- kmeans(x, 1)
  writeLines(c(sprintf("%a", c(r$centers, r$withinss, r$tot.withinss)), r$iter,
               is.null(r$ifault)), sprintf("out%d.txt", i - 1))
}}
"""
    )
    subprocess.run([RSCRIPT, "--vanilla", "run.R"], cwd=tmp_path, check=True, timeout=600)
    for i, X in enumerate(probs):
        d = X.shape[1]
        *hexes, it, null = (tmp_path / f"out{i}.txt").read_text().split()
        centre = np.array([float.fromhex(v) for v in hexes[:d]])
        withinss, tot = (float.fromhex(v) for v in hexes[d:])
        km = HartiganKMeans(1, algorithm="hartigan-wong-r").fit(X)
        fi = km.fit_info_
        ctx = f"problem {i}, X {X.shape} {X.dtype}"
        assert km.cluster_centers_.tobytes() == centre.astype(X.dtype).tobytes(), ctx
        assert fi["withinss"] == [withinss] and fi["tot_withinss"] == tot == km.inertia_, ctx
        assert (fi["iter"], fi["ifault"], null) == (int(it), None, "TRUE"), ctx
