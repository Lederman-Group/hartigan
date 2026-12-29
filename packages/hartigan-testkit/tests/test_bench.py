# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""The benchmark harness's loops."""

from types import SimpleNamespace

from hartigan_testkit import bench
from hartigan_testkit.bench import BenchCase, run_bench


def test_run_bench_accepts_a_one_shot_iterable_of_threads(monkeypatch):
    """Every case x thread count x repeat is run, also when ``threads`` is an
    iterator (it is traversed once per case)."""
    runs = []

    def fake_fit_once(adapter, X, k, C, case, threads):
        runs.append((case.name, threads))
        return {"inertia": 1.0, "n_iter": 1, "converged": True}, 0.0

    monkeypatch.setattr(bench, "_fit_once", fake_fit_once)
    adapter = SimpleNamespace(
        id="fake",
        package="fake",
        algorithm="fake",
        available=lambda: (True, ""),
        versions=lambda: {},
    )
    cases = [BenchCase("a", "blobs_2d"), BenchCase("b", "blobs_2d", init_seed=1)]
    records = list(
        run_bench([adapter], cases, threads=iter([1, 2]), repeats=1, log=lambda *_: None)
    )
    assert runs == [("a", 1), ("a", 2), ("b", 1), ("b", 2)]
    assert [(r["case"], r["threads"]) for r in records] == runs
