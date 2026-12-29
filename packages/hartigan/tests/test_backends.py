# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Backend registry / extension point."""

import numpy as np
import pytest

from conftest import blobs
from hartigan import HartiganKMeans, backends


class EchoBackend:
    """Toy backend: delegates to the CPU backend and records calls."""

    name = "echo"
    priority = 10
    interface_version = 1

    def __init__(self):
        self.calls = 0
        self._cpu = backends.get_backend("cpu")

    def supports(self, *, algorithm, dtype, n_samples, n_features, n_clusters, weighted):
        return algorithm == "sequential"

    def run(
        self,
        X,
        sample_weight,
        labels,
        n_clusters,
        params,
        *,
        init_centers=None,
        callback=None,
        mu=None,
    ):
        self.calls += 1
        return self._cpu.run(
            X,
            sample_weight,
            labels,
            n_clusters,
            params,
            init_centers=init_centers,
            callback=callback,
            mu=mu,
        )


def test_cpu_backend_listed():
    assert "cpu" in backends.list_backends()
    be = backends.get_backend("cpu")
    assert isinstance(be, backends.Backend)
    assert be.variant.startswith("_core_")


def test_register_and_select_custom_backend():
    be = EchoBackend()
    backends.register_backend(be, overwrite=True)
    try:
        X = blobs(n=100)
        km = HartiganKMeans(3, algorithm="sequential", backend="echo", random_state=0).fit(X)
        assert km.backend_ == "echo" and be.calls == 1
        with pytest.raises(ValueError, match="does not support"):
            HartiganKMeans(3, algorithm="hogwild", backend="echo").fit(X)
        with pytest.raises(ValueError, match="already registered"):
            backends.register_backend(EchoBackend())
    finally:
        from hartigan import _backends

        _backends._registry.pop("echo", None)


def test_default_is_cpu_auto_opts_in():
    """The default backend is "cpu" even when a registered backend of higher
    priority accepts the problem; "auto" selects that backend (same result),
    and falls back to the CPU for problems it does not support."""
    be = EchoBackend()
    backends.register_backend(be, overwrite=True)
    try:
        X = blobs(n=100)
        assert HartiganKMeans(3).backend == "cpu"
        km = HartiganKMeans(3, algorithm="sequential", random_state=0).fit(X)
        assert km.backend_ == "cpu" and be.calls == 0
        auto = HartiganKMeans(3, algorithm="sequential", backend="auto", random_state=0).fit(X)
        assert auto.backend_ == "echo" and be.calls == 1
        np.testing.assert_array_equal(km.labels_, auto.labels_)
        assert km.inertia_ == auto.inertia_
        km3 = HartiganKMeans(3, algorithm="hogwild", backend="auto", random_state=0).fit(X)
        assert km3.backend_ == "cpu" and be.calls == 1
    finally:
        from hartigan import _backends

        _backends._registry.pop("echo", None)


def test_auto_respects_prefers():
    """'auto' skips a backend whose optional prefers() declines the problem;
    selection by name ignores prefers()."""

    class Picky(EchoBackend):
        name = "picky"

        def prefers(self, **problem):
            return problem["n_samples"] >= 1000

    be = Picky()
    backends.register_backend(be, overwrite=True)
    try:
        X, big = blobs(n=100), blobs(n=1200)
        assert HartiganKMeans(3, backend="auto", random_state=0).fit(X).backend_ == "cpu"
        assert HartiganKMeans(3, backend="picky", random_state=0).fit(X).backend_ == "picky"
        assert HartiganKMeans(3, backend="auto", random_state=0).fit(big).backend_ == "picky"
        assert HartiganKMeans(3, random_state=0).fit(big).backend_ == "cpu"
    finally:
        from hartigan import _backends

        _backends._registry.pop("picky", None)


def test_backend_choice_record(capsys):
    """fit_info_["backend_choice"]: the backend requested, the one that ran
    and why; under "auto" every registered backend's answers, by decreasing
    priority, with its explain_preference (or why it was skipped)."""

    class NoSupport(EchoBackend):
        name, priority = "nosupport", 40

        def supports(self, **problem):
            return False

        def explain_preference(self, **problem):
            raise RuntimeError("broken explainer")

    class Declines(EchoBackend):
        name, priority = "declines", 30

        def prefers(self, **problem):
            return False

        def explain_preference(self, **problem):
            return f"n = {problem['n_samples']} is too small"

    class Stale(EchoBackend):
        name, priority, interface_version = "stale2", 50, 2

    class Lower(EchoBackend):
        name, priority = "lower", 5

    added = [Stale(), NoSupport(), Declines(), EchoBackend(), Lower()]
    for be in added:
        backends.register_backend(be, overwrite=True)
    try:
        X = blobs(n=100)
        km = HartiganKMeans(3, random_state=0).fit(X)
        assert km.fit_info_["backend_choice"] == {
            "requested": "cpu", "ran": "cpu", "reason": "default", "considered": []
        }  # fmt: skip
        km = HartiganKMeans(3, backend="lower", random_state=0).fit(X)
        assert km.fit_info_["backend_choice"]["reason"] == "requested by name"
        assert km.fit_info_["backend_choice"]["ran"] == km.backend_ == "lower"
        capsys.readouterr()
        with pytest.warns(RuntimeWarning, match="'stale2' implements"):
            km = HartiganKMeans(3, backend="auto", verbose=1, random_state=0).fit(X)
        choice = km.fit_info_["backend_choice"]
        assert choice["requested"] == "auto" and choice["ran"] == km.backend_ == "echo"
        rows = {c["name"]: c for c in choice["considered"]}
        assert set(rows) >= {"stale2", "nosupport", "declines", "echo", "lower", "cpu"}
        prio = [c["priority"] for c in choice["considered"]]
        assert prio == sorted(prio, reverse=True)
        assert rows["stale2"]["supports"] is None and "interface 2" in rows["stale2"]["note"]
        assert rows["nosupport"]["supports"] is False and rows["nosupport"]["prefers"] is None
        assert "explain_preference raised RuntimeError" in rows["nosupport"]["note"]
        assert rows["declines"] == {
            "name": "declines", "priority": 30, "supports": True, "prefers": False,
            "note": "n = 100 is too small",
        }  # fmt: skip
        assert rows["echo"]["supports"] is True and rows["echo"]["prefers"] is None
        for name in ("lower", "cpu"):  # below the chosen backend: not asked
            assert rows[name]["supports"] is None and rows[name]["note"].startswith("not asked")
        assert "declines: n = 100 is too small" in choice["reason"]
        assert "backend='auto' passed over " in km.fit_info_["summary"]
        out = capsys.readouterr().out
        assert out.count("[hartigan] backend 'echo' (auto: ") == 1
        assert out.index("[hartigan] backend") < out.index("transfers")  # at the start
    finally:
        from hartigan import _backends

        for be in added:
            _backends._registry.pop(be.name, None)


def test_backend_choice_reports_failed_entry_points(monkeypatch):
    """An entry point that fails to load (a UserWarning at discovery, at the
    line that called fit) is listed under "auto" with its error."""
    from hartigan import _backends

    class EP:
        name = "broken-ep"

        def load(self):
            raise ImportError("missing dependency xyz")

    real = _backends.metadata.entry_points

    def entry_points(**kw):  # other libraries' groups (narwhals' plugins in fit) as they are
        return [EP()] if kw.get("group") == "hartigan.backends" else real(**kw)

    monkeypatch.setattr(_backends, "_entry_points_loaded", False)
    monkeypatch.setattr(_backends, "_load_errors", {})
    monkeypatch.setattr(_backends.metadata, "entry_points", entry_points)
    with pytest.warns(UserWarning, match="could not load hartigan backend 'broken-ep'") as rec:
        km = HartiganKMeans(3, backend="auto", random_state=0).fit(blobs(n=100))
    assert {w.filename for w in rec if "broken-ep" in str(w.message)} == {__file__}
    assert km.backend_ == "cpu"
    (row,) = [c for c in km.fit_info_["backend_choice"]["considered"] if c["name"] == "broken-ep"]
    assert row["priority"] is None and row["supports"] is None
    assert row["note"] == "entry point failed to load: ImportError: missing dependency xyz"


def test_concurrent_first_use_registers_cpu_once(monkeypatch):
    """Threads that use the registry for the first time at once all get the
    one CPU backend (no "already registered" error)."""
    import threading
    import time

    from hartigan import _backends

    real = _backends.CPUBackend

    def slow_cpu_backend():  # widen the window between the check and the registration
        time.sleep(0.05)
        return real()

    monkeypatch.setattr(_backends, "_registry", {})
    monkeypatch.setattr(_backends, "_entry_points_loaded", True)
    monkeypatch.setattr(_backends, "CPUBackend", slow_cpu_backend)
    barrier = threading.Barrier(8)
    got, errors = [], []

    def first_use():
        barrier.wait()
        try:
            got.append(backends.get_backend("cpu"))
        except Exception as exc:  # pragma: no cover - the failure being tested
            errors.append(exc)

    threads = [threading.Thread(target=first_use) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert len(got) == 8 and all(b is got[0] for b in got)


def test_register_rejects_non_backend():
    with pytest.raises(TypeError):
        backends.register_backend(object())


def test_unknown_backend():
    with pytest.raises(ValueError, match="unknown backend"):
        backends.get_backend("nope")


def test_entry_point_loading(monkeypatch):
    from hartigan import _backends

    class EP:
        name = "ep-backend"

        def load(self):
            class B(EchoBackend):
                name = "ep-backend"
                priority = -1

            return B

    monkeypatch.setattr(_backends, "_entry_points_loaded", False)
    monkeypatch.setattr(_backends.metadata, "entry_points", lambda group=None: [EP()])
    try:
        assert "ep-backend" in backends.list_backends()
    finally:
        _backends._registry.pop("ep-backend", None)


def test_hogwild_track_sse():
    """Core option ``track_sse`` (hartigan-gpu's differential compares it):
    the exact SSE after every hogwild pass; the decisions do not change."""
    rng = np.random.default_rng(0)
    X, k = rng.normal(size=(400, 5)), 6
    labels = (np.arange(400) % k).astype(np.int32)
    p = {"algorithm": "hogwild", "max_iter": 50, "hogwild_key": 1, "order_key": 2, "n_threads": 2}
    a = backends.CPUBackend().run(X, None, labels.copy(), k, p)
    b = backends.CPUBackend().run(X, None, labels.copy(), k, dict(p, track_sse=True))
    assert np.array_equal(a.labels, b.labels) and a.info["history_moves"] == b.info["history_moves"]
    assert np.isnan(a.info["history_sse"]).all()
    sse = np.asarray(b.info["history_sse"])
    assert np.isfinite(sse).all() and sse[-1] == b.inertia


def test_backend_of_another_interface_version():
    """A plugin written for another interface version (or without one) is
    never run: by name a ValueError naming both versions, under "auto" a
    RuntimeWarning and the CPU backend."""
    from hartigan import _backends

    assert backends.BACKEND_INTERFACE == 1
    X = blobs(n=100)
    for version in (0, 2, None):

        class Stale(EchoBackend):
            name = "stale"
            priority = 100
            interface_version = version

            def supports(self, **problem):
                raise AssertionError("a stale backend must not be asked")

        be = Stale()
        backends.register_backend(be, overwrite=True)
        try:
            with pytest.raises(
                ValueError, match=f"interface {version}, this hartigan implements 1"
            ):
                HartiganKMeans(3, backend="stale").fit(X)
            with pytest.warns(RuntimeWarning, match="'stale' implements"):
                km = HartiganKMeans(3, backend="auto", random_state=0).fit(X)
            assert km.backend_ == "cpu" and be.calls == 0
            assert HartiganKMeans(3, random_state=0).fit(X).backend_ == "cpu"  # not asked
        finally:
            _backends._registry.pop("stale", None)


def test_template_backend():
    """The template plugin of docs/backend_template runs and matches the CPU."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "docs" / "backend_template" / "hartigan_template_backend.py"
    if not path.exists():
        pytest.skip("not a source checkout")
    spec = importlib.util.spec_from_file_location("hartigan_template_backend", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from hartigan import _backends

    backends.register_backend(mod.make_backend(), overwrite=True)
    try:
        X = blobs(n=300)
        a = HartiganKMeans(4, backend="template", random_state=0).fit(X)
        b = HartiganKMeans(4, backend="cpu", random_state=0).fit(X)
        assert a.backend_ == "template"
        np.testing.assert_array_equal(a.labels_, b.labels_)
        assert a.fit_info_["stop_reason"] == b.fit_info_["stop_reason"]
        assert [x.id for x in mod.hartigan_testkit_adapters()] == [
            "hartigan_template_backend.sequential"
        ]
    finally:
        _backends._registry.pop("template", None)
