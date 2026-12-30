# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Behaviour of the public estimator and functional API."""

import pickle
import re
import warnings

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import adjusted_rand_score

import hartigan
from conftest import ALL_ALGOS, EXACT_ALGOS, blobs, lloyd_stable
from hartigan import (
    HartiganKMeans,
    hartigan_kmeans,
    hartigan_violations,
    is_hartigan_stable,
    kmeans_plusplus,
)
from hartigan import reference as ref
from hartigan._kmeans import _check_partition


def test_version_and_exports():
    assert re.match(r"\d+\.\d+\.\d+", hartigan.__version__)
    for name in hartigan.__all__:
        assert hasattr(hartigan, name)


def test_show_config(capsys, monkeypatch):
    from hartigan import _backends
    from hartigan.backends import BACKEND_INTERFACE, list_backends

    list_backends()  # the entry points; then only the backends of this test

    class Fake:
        interface_version = BACKEND_INTERFACE

        def __init__(self, name, priority, describe=None):
            self.name, self.priority = name, priority
            if describe is not None:
                self.describe = describe

        def supports(self, **problem):
            return True

        def run(self, *a, **kw):
            raise AssertionError

    def broken():
        raise OSError("no driver")

    stale = Fake("stale", 7, lambda: {"versions": {"lib": "1.0"}, "devices": []})
    stale.interface_version = BACKEND_INTERFACE + 1
    reg = {"cpu": _backends._registry["cpu"], "stale": stale, "broken": Fake("broken", 3, broken)}
    monkeypatch.setattr(_backends, "_registry", reg)
    monkeypatch.setattr(_backends, "_load_errors", {"gone": "ImportError: no module"})
    info = hartigan.show_config()
    assert info["variant"].startswith("_core_")
    assert "baseline" in info["available_variants"]
    out = capsys.readouterr().out
    assert "variant" in out
    assert [b["name"] for b in info["backends"]] == ["stale", "broken", "cpu"]  # auto's order
    stale_row, broken_row, cpu_row = info["backends"]
    assert cpu_row == {"name": "cpu", "priority": 0, "interface": 1, "interface_ok": True}
    assert stale_row["interface_ok"] is False and stale_row["versions"] == {"lib": "1.0"}
    assert broken_row["describe_error"] == "OSError: no driver"
    assert info["backend_load_errors"] == {"gone": "ImportError: no module"}
    line = "stale (priority 7, interface 2: does not match this hartigan): lib 1.0; devices: none"
    assert line in out
    assert "describe() raised OSError: no driver" in out


def test_show_config_imports_no_gpu_library_without_a_plugin():
    """show_config() asks only registered backends: without hartigan-gpu
    (no entry points) it imports neither PyTorch nor Triton."""
    import subprocess
    import sys

    code = (
        "import sys\n"
        "from importlib import metadata\n"
        "metadata.entry_points = lambda **kw: []\n"
        "import hartigan\n"
        "info = hartigan.show_config()\n"
        "assert [b['name'] for b in info['backends']] == ['cpu'], info['backends']\n"
        "assert not {'torch', 'triton'} & set(sys.modules)\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("algorithm", ALL_ALGOS)
def test_fitted_attributes(algorithm, X_blobs):
    km = HartiganKMeans(5, algorithm=algorithm, random_state=0).fit(X_blobs)
    n, d = X_blobs.shape
    assert km.cluster_centers_.shape == (5, d)
    assert km.labels_.shape == (n,)
    assert km.labels_.dtype == np.int32
    assert set(np.unique(km.labels_)) == set(range(5))
    assert km.n_iter_ >= 1
    assert km.algorithm_ == algorithm
    assert km.n_features_in_ == d
    assert isinstance(km.converged_, bool) and isinstance(km.hartigan_stable_, bool)
    # labels_ == predict(X) always; inertia_ = SSE w.r.t. cluster_centers_[labels_]
    np.testing.assert_array_equal(km.predict(X_blobs), km.labels_)
    resid = X_blobs - km.cluster_centers_[km.labels_]
    assert km.inertia_ == pytest.approx(float((resid**2).sum()), rel=1e-10)
    if algorithm in EXACT_ALGOS:
        assert km.fit_info_["n_relabelled"] == 0
        # at a fixed point: centres are the means of labels_, inertia its SSE
        assert km.inertia_ == pytest.approx(ref.sse(X_blobs, km.labels_), rel=1e-10)
        for j in range(5):
            np.testing.assert_allclose(
                km.cluster_centers_[j], X_blobs[km.labels_ == j].mean(0), rtol=1e-10, atol=1e-12
            )
        assert km.converged_ and km.hartigan_stable_
        assert is_hartigan_stable(X_blobs, km.labels_)
        assert lloyd_stable(X_blobs, km.labels_, km.cluster_centers_)
        # Lloyd-stable => predict on the training data returns labels_
        np.testing.assert_array_equal(km.predict(X_blobs), km.labels_)


@pytest.mark.parametrize(
    ("k", "d", "threads", "engine"),
    [
        (16, 8, 1, "pointwise"),
        (16, 8, 2, "batched"),
        (2, 1024, 1, "pointwise"),
        (2, 1024, 2, "batched"),
    ],
)
def test_auto_engine(k, d, threads, engine):
    # engine="auto": batched with more than one thread
    X = np.random.default_rng(0).normal(size=(4 * k, d))
    km = HartiganKMeans(k, random_state=0, n_threads=threads).fit(X)
    assert km.fit_info_["engine"] == engine
    km2 = HartiganKMeans(k, random_state=0, n_threads=2, engine="batched").fit(X)
    assert km2.fit_info_["engine"] == "batched"
    np.testing.assert_array_equal(km.labels_, km2.labels_)
    assert km.n_iter_ == km2.n_iter_


def test_default_algorithm(X_blobs):
    km = HartiganKMeans(4, random_state=0).fit(X_blobs)
    assert km.algorithm == "sequential" and km.algorithm_ == "sequential"
    assert km.fit_info_["order"] == "reshuffle"
    # engine="auto": batched with more than one thread, pointwise with one
    assert km.fit_info_["engine"] == ("batched" if km.fit_info_["n_threads"] > 1 else "pointwise")
    assert km.backend_ == "cpu"
    assert km.fit_info_["variant"].startswith("_core_")


def test_transform_score_predict_consistency(X_blobs):
    km = HartiganKMeans(5, random_state=1).fit(X_blobs)
    D = km.transform(X_blobs)
    assert D.shape == (len(X_blobs), 5)
    np.testing.assert_array_equal(D.argmin(1), km.predict(X_blobs))
    expected = np.sqrt(((X_blobs[:, None] - km.cluster_centers_[None]) ** 2).sum(-1))
    np.testing.assert_allclose(D, expected, rtol=1e-12)
    assert km.score(X_blobs) == pytest.approx(-km.inertia_, rel=1e-10)
    w = np.full(len(X_blobs), 2.0)
    assert km.score(X_blobs, sample_weight=w) == pytest.approx(-2 * km.inertia_, rel=1e-10)
    np.testing.assert_allclose(km.fit_transform(X_blobs), D)
    np.testing.assert_array_equal(km.fit_predict(X_blobs), km.labels_)
    assert list(km.get_feature_names_out()) == [f"hartigankmeans{i}" for i in range(5)]


def test_float32_preserved():
    X = blobs(dtype=np.float32)
    km = HartiganKMeans(4, random_state=0).fit(X)
    assert km.cluster_centers_.dtype == np.float32
    assert km.transform(X).dtype == np.float32
    km64 = HartiganKMeans(4, random_state=0).fit(X.astype(np.float64))
    # float32 data are processed in float64 arithmetic: identical decisions
    np.testing.assert_array_equal(km.labels_, km64.labels_)
    np.testing.assert_array_equal(km.cluster_centers_, km64.cluster_centers_.astype(np.float32))


def test_functional_api(X_blobs):
    c, lab, inertia = hartigan_kmeans(X_blobs, 3, random_state=0)
    km = HartiganKMeans(3, random_state=0).fit(X_blobs)
    np.testing.assert_array_equal(lab, km.labels_)
    np.testing.assert_array_equal(c, km.cluster_centers_)
    assert inertia == km.inertia_
    *_, n_iter = hartigan_kmeans(X_blobs, 3, random_state=0, return_n_iter=True)
    assert n_iter == km.n_iter_


def test_kmeans_plusplus_function(X_blobs):
    centers, idx = kmeans_plusplus(X_blobs, 6, random_state=0)
    assert centers.shape == (6, X_blobs.shape[1])
    np.testing.assert_array_equal(centers, X_blobs[idx])
    assert len(set(idx.tolist())) == 6
    c2, idx2 = kmeans_plusplus(X_blobs, 6, random_state=0, n_threads=1)
    np.testing.assert_array_equal(idx, idx2)
    w = np.zeros(len(X_blobs))
    w[:10] = 1.0
    _, idx3 = kmeans_plusplus(X_blobs, 5, sample_weight=w, random_state=0)
    assert np.all(idx3 < 10)
    with pytest.raises(ValueError):
        kmeans_plusplus(X_blobs[:3], 5)


def test_kmeans_plusplus_spreads_centers():
    # k well separated tight clusters: k-means++ finds one seed in each
    rng = np.random.default_rng(0)
    centers = np.arange(8)[:, None] * 100.0 * np.ones((1, 2))
    X = centers.repeat(50, 0) + rng.normal(size=(400, 2))
    _, idx = kmeans_plusplus(X, 8, random_state=0)
    assert len(set((idx // 50).tolist())) == 8


@pytest.mark.parametrize("init", ["k-means++", "random", "random_partition"])
def test_init_strings(init, X_blobs):
    km = HartiganKMeans(5, init=init, random_state=0).fit(X_blobs)
    assert km.hartigan_stable_
    assert km.fit_info_["n_init"] == (1 if init == "k-means++" else 10)


def test_init_array_and_callable(X_blobs):
    init = X_blobs[:4].copy()
    km = HartiganKMeans(4, init=init, random_state=0).fit(X_blobs)
    with pytest.warns(RuntimeWarning, match="Explicit initial center"):
        km2 = HartiganKMeans(4, init=init, n_init=3, random_state=0).fit(X_blobs)
    np.testing.assert_array_equal(km.labels_, km2.labels_)

    calls = []

    def my_init(X, k, random_state):
        calls.append((X.shape, k))
        return X[:k] + 0.0

    km3 = HartiganKMeans(4, init=my_init, n_init=2, random_state=0).fit(X_blobs)
    assert calls == [(X_blobs.shape, 4)] * 2
    np.testing.assert_array_equal(km3.labels_, km.labels_)
    with pytest.raises(ValueError, match="shape"):
        HartiganKMeans(4, init=X_blobs[:3]).fit(X_blobs)
    with pytest.raises(ValueError, match="shape"):
        HartiganKMeans(2, init=lambda X, k, rs: X[:3]).fit(X_blobs)


@pytest.mark.parametrize("kind", ["callable", "view"])
@pytest.mark.parametrize("center", [True, False])
def test_init_in_original_coordinates_with_copy_x_false(kind, center):
    """A callable init sees the original values, and a view of X given as
    init does not move with X, when X is centred in place (copy_x=False):
    the result is that of copy_x=True."""
    x0 = np.array([100.0, 101.0, 105.0, 106.0, 111.0])[:, None]
    seen = []

    def first_last(X, k, random_state):
        seen.append(X.copy())
        return X[[0, -1]]

    fits = []
    for copy_x in (True, False):
        x = x0.copy()
        init = first_last if kind == "callable" else x[:2]
        km = HartiganKMeans(
            2, init=init, n_init=1, order="index", random_state=2, n_threads=1,
            copy_x=copy_x, center=center,
        )  # fmt: skip
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # copy_x=False: centred in place
            fits.append(km.fit(x))
    a, b = fits
    np.testing.assert_array_equal(b.labels_, a.labels_)
    np.testing.assert_array_equal(a.labels_, [0, 0, 1, 1, 1])
    assert b.inertia_ == a.inertia_ == pytest.approx(127 / 6, rel=1e-15)
    np.testing.assert_array_equal(b.cluster_centers_, a.cluster_centers_)
    assert b.fit_info_["n_refilled"] == a.fit_info_["n_refilled"] == 0
    for X in seen:
        np.testing.assert_array_equal(X, x0)


def test_callable_init_gets_the_restart_init_stream():
    """The callable receives, for restart r, the RandomState of the init
    stream of restart r, with copy_x True and False."""
    from hartigan._random import Streams, root_sequence

    X = blobs(n=60, d=2, k=3, seed=4) + 50.0
    for copy_x in (True, False):
        draws = []

        def init(Xa, k, random_state, draws=draws):
            draws.append(random_state.randint(1 << 30, size=3).tolist())
            return Xa[:k]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            HartiganKMeans(3, init=init, n_init=3, random_state=7, copy_x=copy_x).fit(X.copy())
        want = [
            Streams(root_sequence(7), r).random_state("init").randint(1 << 30, size=3).tolist()
            for r in range(3)
        ]
        assert draws == want


def test_n_init_keeps_best(X_blobs):
    single = [
        HartiganKMeans(8, init="random", n_init=1, random_state=s).fit(X_blobs).inertia_
        for s in range(5)
    ]
    best = HartiganKMeans(8, init="random", n_init=10, random_state=0).fit(X_blobs)
    assert best.inertia_ <= np.median(single) + 1e-9


@pytest.mark.parametrize("algo", [*ALL_ALGOS, "hartigan-wong-r", "hartigan-wong-1979"])
@pytest.mark.parametrize("copy_x", [True, False])
def test_n_init_compares_returned_inertia(algo, copy_x):
    # The kept restart has the lowest *returned* inertia (original coordinates,
    # after the final assignment step), the first one on ties.  On these data
    # Smartigan's final assignment lowers restart 1 below restart 0, although
    # the search's own SSE of restart 0 is lower.
    rng = np.random.default_rng(0)
    X = (rng.normal(size=(6, 3)) * 2)[rng.integers(0, 6, 500)] + rng.normal(size=(500, 3))
    if algo in ("hartigan-wong-r", "hartigan-wong-1979"):
        X = X + 100.0  # raw coordinates: R's own SSE is returned and compared
    km = HartiganKMeans(
        6, algorithm=algo, init="random", n_init=6, random_state=0, max_iter=60, copy_x=copy_x
    ).fit(X.copy())
    inertias = [r["inertia"] for r in km.fit_info_["restarts"]]
    assert km.inertia_ == min(inertias)
    best = inertias.index(min(inertias))
    if best == 0:  # restart 0 is a fit with n_init=1 (same random stream)
        one = HartiganKMeans(
            6, algorithm=algo, init="random", n_init=1, random_state=0, max_iter=60
        ).fit(X)
        np.testing.assert_array_equal(km.labels_, one.labels_)
        assert km.inertia_ == one.inertia_
    if algo == "smartigan":
        assert best == 1


def test_reproducibility_and_random_state(X_blobs):
    a = HartiganKMeans(6, init="random", random_state=42).fit(X_blobs)
    b = HartiganKMeans(6, init="random", random_state=42).fit(X_blobs)
    np.testing.assert_array_equal(a.labels_, b.labels_)
    np.testing.assert_array_equal(a.cluster_centers_, b.cluster_centers_)
    rs = np.random.RandomState(42)
    c = HartiganKMeans(6, init="random", random_state=rs).fit(X_blobs)
    np.testing.assert_array_equal(a.labels_, c.labels_)


def test_clone_get_set_params_pickle(X_blobs):
    km = HartiganKMeans(3, algorithm="hogwild", batch_fraction=0.3, random_state=0)
    params = km.get_params()
    assert params["batch_fraction"] == 0.3 and params["algorithm"] == "hogwild"
    c = clone(km)
    assert c.get_params() == params
    km.set_params(n_clusters=4)
    assert km.n_clusters == 4
    km.fit(X_blobs)
    km2 = pickle.loads(pickle.dumps(km))
    np.testing.assert_array_equal(km2.predict(X_blobs), km.predict(X_blobs))
    np.testing.assert_array_equal(km2.labels_, km.labels_)


def test_pickle_records_the_hartigan_version(X_blobs, monkeypatch, tmp_path):
    """A pickle carries the hartigan version that saved it: loading it with
    the same version is silent (pickle, joblib, deepcopy), with another one
    (or none recorded) a HartiganVersionWarning names both versions."""
    import copy

    import joblib

    from hartigan import HartiganVersionWarning, _version

    km = HartiganKMeans(3, algorithm="hogwild", random_state=0).fit(X_blobs)
    state = km.__getstate__()
    assert state["_hartigan_version"] == hartigan.__version__
    assert "_hartigan_version" not in km.__dict__  # the estimator is not changed
    joblib.dump(km, tmp_path / "km.joblib")
    with warnings.catch_warnings():
        warnings.simplefilter("error", HartiganVersionWarning)
        loaded = [
            pickle.loads(pickle.dumps(km)),
            joblib.load(tmp_path / "km.joblib"),
            copy.deepcopy(km),
        ]
    for m in loaded:
        assert "_hartigan_version" not in m.__dict__ and m.get_params() == km.get_params()
        np.testing.assert_array_equal(m.predict(X_blobs), km.predict(X_blobs))
        assert m.fit_info_["summary"] == km.fit_info_["summary"]
    refit = loaded[0].fit(X_blobs)
    np.testing.assert_array_equal(refit.labels_, km.labels_)

    monkeypatch.setattr(_version, "__version__", "0.0.1")
    old = pickle.dumps(km)  # saved by "hartigan 0.0.1"
    monkeypatch.undo()
    msg = rf"hartigan 0\.0\.1 and is loaded with hartigan {re.escape(hartigan.__version__)}"
    with pytest.warns(HartiganVersionWarning, match=msg + ".*Refitting"):
        m = pickle.loads(old)
    np.testing.assert_array_equal(m.predict(X_blobs), km.predict(X_blobs))
    del state["_hartigan_version"]  # a pickle without the stamp
    fresh = HartiganKMeans.__new__(HartiganKMeans)
    with pytest.warns(HartiganVersionWarning, match="recorded none"):
        fresh.__setstate__(state)
    assert issubclass(HartiganVersionWarning, UserWarning)


@pytest.mark.parametrize(
    "name",
    ["online", "batched", "auto", "smartigan_star", "hartigan_wong", "minibatch", "as136"],
)
def test_no_aliases(name, X_blobs):
    """Only the documented names are accepted (no "online", no "auto")."""
    with pytest.raises(ValueError, match="algorithm must be one of"):
        HartiganKMeans(3, algorithm=name).fit(X_blobs)
    assert "online" not in hartigan.ALGORITHMS and "auto" not in hartigan.ALGORITHMS


@pytest.mark.parametrize(
    ("param", "value"),
    [
        ("n_clusters", 0),
        ("n_clusters", 2.5),
        ("max_iter", 0),
        ("n_init", 0),
        ("algorithm", "lloyd"),
        ("order", "sorted"),
        ("tol", -1.0),
        ("tie_tol", 1.0),
        ("batch_fraction", 0.0),
        ("batch_fraction", 1.5),
        ("finish", "resume"),
        ("engine", "fast"),
        ("relocate", "yes"),
        ("algorithm", "as136"),
        ("algorithm", "hartigan-wong-burkardt"),
        ("center", "yes"),
        ("init", "kmeans++"),
        ("smartigan_sweeps", 0),
        ("patience", 0),
        ("backend", "does-not-exist"),
    ],
)
def test_invalid_params(param, value, X_blobs):
    with pytest.raises((ValueError, TypeError)):
        HartiganKMeans(3, **{param: value}).fit(X_blobs)


def test_invalid_combinations(X_blobs):
    with pytest.raises(ValueError, match="weights"):
        HartiganKMeans(3, algorithm="hartigan-wong").fit(
            X_blobs, sample_weight=np.arange(300) + 1.0
        )
    with pytest.raises(ValueError, match="order"):
        HartiganKMeans(3, order="fixed").fit(X_blobs)
    with pytest.raises(ValueError, match="n_samples=2 should be >= n_clusters=3"):
        HartiganKMeans(3).fit(X_blobs[:2])
    with pytest.raises(ValueError, match="n_threads"):
        HartiganKMeans(3, n_threads=0).fit(X_blobs)
    with pytest.raises(TypeError):
        HartiganKMeans(3, n_threads=1.5).fit(X_blobs)


def test_unit_weights_hartigan_wong_allowed(X_blobs):
    km = HartiganKMeans(3, algorithm="hartigan-wong", random_state=0).fit(
        X_blobs, sample_weight=np.ones(len(X_blobs))
    )
    km2 = HartiganKMeans(3, algorithm="hartigan-wong", random_state=0).fit(X_blobs)
    np.testing.assert_array_equal(km.labels_, km2.labels_)


def test_negative_threads_joblib_convention(X_blobs):
    km = HartiganKMeans(3, n_threads=-1, random_state=0).fit(X_blobs)
    assert km.fit_info_["n_threads"] >= 1


def test_env_threads(monkeypatch, X_blobs):
    monkeypatch.setenv("HARTIGAN_NUM_THREADS", "2")
    km = HartiganKMeans(3, random_state=0).fit(X_blobs)
    assert km.fit_info_["n_threads"] == 2


def plain(obj, path="fit_info_"):
    """``obj`` holds only plain Python values and numeric NumPy arrays /
    scalars (no objects of other libraries), so that a pickled model loads
    with hartigan and NumPy alone."""
    t = type(obj)
    if t is dict:
        for key, v in obj.items():
            assert type(key) is str, path
            plain(v, f"{path}[{key!r}]")
    elif t in (list, tuple):
        for i, v in enumerate(obj):
            plain(v, f"{path}[{i}]")
    elif t is np.ndarray:
        assert obj.dtype.kind in "biuf", (path, obj.dtype)
    else:
        assert t in (str, int, float, bool, type(None)) or isinstance(obj, np.generic), (path, t)


def test_run_record(X_blobs):
    """fit_info_ says what ran: versions, the resolved options, the phases
    (wall time by part and device) and a one-line summary."""
    import scipy
    import sklearn

    km = HartiganKMeans(4, random_state=0).fit(X_blobs)
    info = km.fit_info_
    assert info["versions"]["hartigan"] == hartigan.__version__
    assert info["versions"]["numpy"] == np.__version__
    assert info["versions"]["scipy"] == scipy.__version__
    assert info["versions"]["scikit-learn"] == sklearn.__version__
    assert info["center"] is True and info["tie_tol"] == 0.0
    assert info["patience"] is None and info["batch_size"] is None  # hogwild only
    phases = info["phases"]
    names = [p["phase"] for p in phases]
    assert names[:4] == ["centring", "backend selection", "init", "search"]
    assert {"exact check", "moments"} <= set(names) and len(set(names)) == len(names)
    for p in phases:
        assert sorted(p) == ["calls", "device", "phase", "time_s"] and p["device"] == "cpu"
        assert type(p["time_s"]) is float and p["time_s"] >= 0 and type(p["calls"]) is int
    assert isinstance(info["summary"], str)
    assert info["summary"].startswith(f"sequential on cpu ({info['variant'][6:]}, ")
    assert "verified fixed point" in info["summary"]
    plain(info)

    n, p = len(X_blobs), 0.5
    hw = HartiganKMeans(4, algorithm="hogwild", batch_fraction=p, random_state=0).fit(X_blobs)
    assert hw.fit_info_["patience"] == 4  # the paper's rule: ceil(1 / p**2)
    assert hw.fit_info_["batch_size"] == min(int(np.ceil(p * n)), n - 4)
    assert HartiganKMeans(4, algorithm="hogwild", batch_fraction=0.2, patience=3).fit(
        X_blobs
    ).fit_info_["patience"] == 3  # fmt: skip
    assert hw.fit_info_["summary"].startswith("hogwild on cpu (")
    assert HartiganKMeans(4, tie_tol=1e-6).fit(X_blobs).fit_info_["tie_tol"] == 1e-6
    r = HartiganKMeans(4, algorithm="hartigan-wong-r", init="random", random_state=0)
    assert r.fit(X_blobs).fit_info_["center"] is False  # raw coordinates, as R

    # a stop away from a fixed point (final assignment), zero weights, relocation
    w = np.ones(n)
    w[:5] = 0
    m = HartiganKMeans(6, algorithm="hogwild", max_iter=1, random_state=0)
    with pytest.warns(ConvergenceWarning):
        m.fit(X_blobs, sample_weight=w)
    names = [p["phase"] for p in m.fit_info_["phases"]]
    assert "final assignment" in names
    assert "not a fixed point" in m.fit_info_["summary"] or m.hartigan_stable_
    rel = HartiganKMeans(8, relocate=True, init="random", n_init=2, random_state=1).fit(X_blobs)
    assert "relocation" in [p["phase"] for p in rel.fit_info_["phases"]]
    plain(rel.fit_info_)


def test_fit_logs_backend_choice_and_resolved_options(X_blobs, caplog, capsys):
    """logging.getLogger("hartigan"): an INFO record of the backend choice,
    a DEBUG record of the resolved options (as in fit_info_); silent by
    default (a NullHandler, nothing printed)."""
    import logging

    log = logging.getLogger("hartigan")
    assert any(isinstance(h, logging.NullHandler) for h in log.handlers)
    HartiganKMeans(3, random_state=0).fit(X_blobs)
    assert capsys.readouterr() == ("", "")
    with caplog.at_level(logging.INFO, logger="hartigan"):
        km = HartiganKMeans(3, algorithm="hogwild", random_state=0).fit(X_blobs)
    (rec,) = [r for r in caplog.records if r.name == "hartigan"]
    assert rec.levelno == logging.INFO
    assert rec.getMessage() == "HartiganKMeans(algorithm='hogwild'): backend 'cpu' (default)"
    assert rec.backend_choice == km.fit_info_["backend_choice"]
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="hartigan"):
        km = HartiganKMeans(3, algorithm="hogwild", n_init=2, random_state=0).fit(X_blobs)
    info, debug = [r for r in caplog.records if r.name == "hartigan"]
    assert (info.levelno, debug.levelno) == (logging.INFO, logging.DEBUG)
    opts = debug.resolved_options
    assert opts == {key: km.fit_info_[key] for key in opts}
    assert {"n_init", "n_threads", "variant", "center", "tie_tol", "patience"} <= set(opts)
    assert opts["n_init"] == 2 and opts["batch_size"] == km.fit_info_["batch_size"] > 0
    seed = km.fit_info_["random_state"]
    assert f"random_state {seed}" in debug.getMessage()


def test_run_record_does_not_change_results(X_blobs):
    """The record is diagnostics only: fits are bit-identical with and
    without it (the phases' clock reads are the only addition)."""
    from hartigan import _kmeans

    a = HartiganKMeans(5, algorithm="hogwild", n_init=3, init="random", random_state=0)
    a.fit(X_blobs)
    real = _kmeans._Phases.time

    def untimed(self, phase, device="cpu"):  # the same code paths, no clock
        import contextlib

        return contextlib.nullcontext()

    _kmeans._Phases.time = untimed
    try:
        b = HartiganKMeans(5, algorithm="hogwild", n_init=3, init="random", random_state=0)
        b.fit(X_blobs)
    finally:
        _kmeans._Phases.time = real
    assert np.array_equal(a.labels_, b.labels_) and a.inertia_ == b.inertia_
    assert a.n_iter_ == b.n_iter_ and a.fit_info_["restarts"] == b.fit_info_["restarts"]


def test_verbose_output(capsys, X_blobs):
    HartiganKMeans(3, algorithm="sequential", verbose=1, random_state=0).fit(X_blobs)
    out = capsys.readouterr().out
    assert "[hartigan]" in out and "transfers" in out and "done" in out


def test_callback_exception_propagates(X_blobs):
    from hartigan._dispatch import core

    lab = (np.arange(len(X_blobs)) % 3).astype(np.int32)

    def boom(*args):
        raise RuntimeError("stop!")

    with pytest.raises(RuntimeError, match="stop!"):
        core.run(X_blobs, None, lab, 3, None, {"algorithm": "sequential"}, boom)


def test_max_iter_hit_warns_and_flags():
    X = blobs(n=2000, d=2, k=20, sep=1.0, seed=3)
    for algo, extra in [
        ("sequential", {}),
        ("sequential", {"engine": "pointwise"}),
        ("hartigan-wong", {}),
        ("hogwild", {}),
    ]:
        with pytest.warns(ConvergenceWarning, match="did not converge"):
            km = HartiganKMeans(
                20,
                algorithm=algo,
                init="random_partition",
                n_init=1,
                max_iter=1,
                random_state=0,
                **extra,
            ).fit(X)
        assert not km.converged_
        assert km.n_iter_ == 1
        np.testing.assert_array_equal(km.predict(X), km.labels_)
        assert km.fit_info_["stop_reason"] in ("max_iter",)
        if algo != "hogwild":
            assert not km.hartigan_stable_
        assert km.fit_info_["n_violations"] > 0 or algo == "hogwild"


def test_tol_early_stop():
    X = blobs(n=2000, d=2, k=20, sep=1.0, seed=3)
    km = HartiganKMeans(
        20, algorithm="sequential", init="random_partition", n_init=1, tol=0.5, random_state=0
    ).fit(X)
    assert km.converged_ and km.fit_info_["stop_reason"] == "tol"
    assert km.n_iter_ <= 3


def test_smartigan_plain_reports_stability():
    X = blobs(n=400, d=3, k=8, sep=1.0, seed=5)
    km = HartiganKMeans(8, algorithm="smartigan", smartigan_sweeps=3, random_state=0).fit(X)
    assert km.converged_ == km.fit_info_["search_stable"]
    assert km.hartigan_stable_ == is_hartigan_stable(X, km.labels_)
    assert km.fit_info_["search_stable"] == (km.fit_info_["n_violations"] == 0)


def test_violations_function(X_blobs):
    km = HartiganKMeans(4, random_state=0).fit(X_blobs)
    assert not hartigan_violations(X_blobs, km.labels_).any()
    bad = km.labels_.copy()
    bad[:20] = (bad[:20] + 1) % 4
    m = hartigan_violations(X_blobs, bad)
    np.testing.assert_array_equal(m, ref.hartigan_violations(X_blobs, bad))
    assert m.any() and not is_hartigan_stable(X_blobs, bad)
    with pytest.raises(ValueError, match="shape"):
        hartigan_violations(X_blobs, bad[:-1])
    with pytest.raises(ValueError, match="empty"):
        hartigan_violations(X_blobs, np.where(bad == 1, 2, bad))


@pytest.mark.parametrize("v", [0.75, -0.2, 4294967296, -1, 6, True, 1 + 1j])
def test_violations_reject_invalid_labels_before_narrowing(v):
    """Labels are checked (integer dtype, range 0..n-1) before any
    conversion, so 0.75, -0.2 or 2**32 cannot become cluster 0 and earn a
    certificate; the same check guards the reference and the exact path."""
    X = np.arange(6.0)[:, None]
    lab = np.array([0, v, 0, 1, 1, 1])
    if isinstance(v, bool):
        lab = lab.astype(bool)
    for f in (
        hartigan_violations,
        lambda X, lab: hartigan_violations(X, lab, exact=True),
        is_hartigan_stable,
        ref.hartigan_classify,
        ref.hartigan_violations,
    ):
        with pytest.raises(ValueError, match="labels"):
            f(X, lab)
    with pytest.raises(ValueError, match="labels"):  # integral floats are not labels either
        hartigan_violations(X, np.array([0.0, 0, 0, 1, 1, 1]))
    assert not hartigan_violations(X, np.array([0, 0, 0, 1, 1, 1], dtype=np.uint8)).any()


def test_large_sparse_label_ids_are_rejected_without_allocation():
    X = np.arange(6.0)[:, None]
    with pytest.raises(ValueError, match="labels must be in 0..5"):
        hartigan_violations(X, np.array([0, 2**40, 0, 1, 1, 1]))


@pytest.mark.parametrize("bad", [0, -1, True, 2.0, 1.5, "3"])
def test_kmeans_plusplus_validates_n_local_trials(bad):
    X = np.random.default_rng(0).normal(size=(50, 2))
    with pytest.raises(ValueError, match="n_local_trials"):
        kmeans_plusplus(X, 3, random_state=0, n_local_trials=bad)
    kmeans_plusplus(X, 3, random_state=0, n_local_trials=np.int64(1))


def test_init_labels_must_be_integer_labels():
    for bad in ([0, 0.5, 0, 1, 1, 1], [0, 0, 0, 1, 1, 2], [True, False] * 3):
        with pytest.raises(ValueError, match="init_labels"):
            _check_partition(np.array(bad), 6, 2)


def test_hartigan_beats_or_matches_lloyd_from_same_init():
    """Hartigan-stable ⊂ Lloyd-stable: starting from a Lloyd fixed point,
    Hartigan can only improve it."""
    X = blobs(n=600, d=10, k=12, sep=1.0, seed=7)
    lloyd = KMeans(12, n_init=1, random_state=0).fit(X)
    km = HartiganKMeans(12, init=lloyd.cluster_centers_, random_state=0).fit(X)
    assert km.inertia_ <= lloyd.inertia_ * (1 + 1e-12)


def test_iris_quality():
    X = load_iris().data
    km = HartiganKMeans(3, n_init=10, init="random", random_state=0).fit(X)
    assert km.inertia_ == pytest.approx(78.85, abs=0.01)  # known optimum
    assert adjusted_rand_score(load_iris().target, km.labels_) > 0.7


def test_no_warnings_on_regular_fit(X_blobs):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        HartiganKMeans(5, random_state=0).fit(X_blobs)


@pytest.mark.parametrize(
    "kw",
    [
        {"max_iter": 2**31},
        {"n_threads": 2**40},
        {"patience": 2**31, "algorithm": "hogwild"},
        {"smartigan_sweeps": 2**31, "algorithm": "smartigan"},
    ],
)
def test_huge_parameters_raise_value_error(kw):
    """Parameters beyond the C int range are rejected with a clear message."""
    X = np.random.default_rng(0).normal(size=(100, 2))
    with pytest.raises(ValueError, match="2\\*\\*31"):
        HartiganKMeans(3, random_state=0, **kw).fit(X)


def test_huge_kmeans_plusplus_parameters_raise_value_error():
    X = np.random.default_rng(0).normal(size=(100, 2))
    for kw in ({"n_local_trials": 2**40}, {"n_threads": 2**40}):
        with pytest.raises(ValueError, match="2\\*\\*31"):
            kmeans_plusplus(X, 3, random_state=0, **kw)


@pytest.mark.parametrize(
    ("category", "fit"),
    [
        (UserWarning, lambda X: HartiganKMeans(3, copy_x=False, n_init=1).fit(X.copy())),
        (RuntimeWarning, lambda X: HartiganKMeans(3, init=X[:3], n_init=2).fit(X)),
        (
            ConvergenceWarning,
            lambda X: HartiganKMeans(20, init="random_partition", n_init=1, max_iter=1).fit(X),
        ),
        (UserWarning, lambda X: HartiganKMeans(3, copy_x=False, n_init=1).fit_transform(X.copy())),
        (
            ConvergenceWarning,
            lambda X: (
                HartiganKMeans(20, init="random_partition", n_init=1, max_iter=1)
                .set_output(transform="default")
                .fit_transform(X)
            ),
        ),
    ],
)
def test_warnings_of_fit_point_at_the_callers_line(category, fit):
    """A warning of fit is attributed to the line that called fit (here the
    lambda in this file; also through scikit-learn's wrapper of
    fit_transform), not to a frame of the package."""
    X = blobs(n=2000, d=2, k=20, sep=1.0, seed=3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit(X)
    ours = [w for w in caught if issubclass(w.category, category)]
    assert ours
    assert {w.filename for w in ours} == {__file__}
