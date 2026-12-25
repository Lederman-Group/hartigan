# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""The exact check of relabelled ``labels_`` (``fit_info_["final_check"]``).

After the final assignment step changed labels, ``hartigan_stable_`` needs
only a yes or no: the check classifies the samples in fixed chunks
(``CHECK_CHUNK``; the relabelled samples first, then the rest in index
order) and stops after the first chunk with a violation.  The core's
``hartigan_classify(..., rows, stop_chunk)`` gives every classified row the
code of the full classification; the answer is the full check's, and the
record does not depend on the thread count.
"""

import numpy as np
import pytest

from hartigan import HartiganKMeans, hartigan_violations, is_hartigan_stable
from hartigan import _kmeans as K
from hartigan._dispatch import builtin_core as core

pytestmark = pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")


def _case(seed):
    """(X, w, labels, k): fixed points, fixed points with one sample moved,
    random partitions; float64 or float32; unit, non-uniform or tiny
    weights; exact ties (small integers: undecided samples)."""
    r = np.random.default_rng(seed)
    n, d, k = int(r.integers(40, 400)), int(r.integers(1, 9)), int(r.integers(2, 12))
    kind = seed % 4
    if kind == 0:
        X = r.normal(size=(n, d))
    elif kind == 1:
        X = r.integers(0, 3, size=(n, 1 + seed % 2)).astype(float)  # exact ties
    elif kind == 2:
        X = r.normal(size=(n, d)) * 1e3 + 1e6
    else:
        X = np.repeat(r.normal(size=(n // 2 + 1, d)), 2, axis=0)[:n]
    w = (None, r.uniform(0.1, 3.0, n), 10.0 ** r.uniform(-30, 3, n))[seed // 4 % 3]
    if seed % 3 == 2:
        lab = r.integers(0, k, n).astype(np.int32)
        lab[r.permutation(n)[:k]] = np.arange(k, dtype=np.int32)  # no empty cluster
    else:  # a fixed point; seed % 3 == 1: one sample moved
        lab = HartiganKMeans(k, random_state=seed).fit(X, sample_weight=w).labels_
        lab = lab.astype(np.int32)
        if seed % 3 == 1:
            i = int(np.flatnonzero(np.bincount(lab, minlength=k)[lab] > 1)[seed % 7])
            lab[i] = (lab[i] + 1) % k
    if seed % 2:
        X = X.astype(np.float32)
    return X, w, lab, k


def _rows(X, shifted):
    """The engine rows ``(Xc, mu)``: float32 stored as is with the offset."""
    mu = X.mean(0, dtype=np.float64) if shifted else np.zeros(X.shape[1])
    if X.dtype == np.float32:
        return X, mu
    return X - mu, None


@pytest.mark.parametrize("seed", range(24))
def test_classified_rows_have_the_full_codes(seed):
    X, w, lab, k = _case(seed)
    shifted = seed % 3 != 1
    Xc, mu = _rows(X, shifted)
    full = core.hartigan_classify(Xc, w, lab, k, shifted, 1, mu)
    assert full.max() <= 2
    default = core.hartigan_classify(Xc, w, lab, k, shifted, 3, mu, rows=None, stop_chunk=0)
    assert default.tobytes() == full.tobytes()
    r = np.random.default_rng(seed)
    n = len(lab)
    for rows in (r.permutation(n), r.integers(0, n, n // 3), np.arange(n)[::-1].copy()):
        for nt in (1, 4):
            got = core.hartigan_classify(Xc, w, lab, k, shifted, nt, mu, rows=rows)
            assert np.array_equal(got, full[rows])
            for chunk in (1, 7, 64, n):
                got = core.hartigan_classify(
                    Xc, w, lab, k, shifted, nt, mu, rows=rows, stop_chunk=chunk
                )
                done = got != 3
                assert np.array_equal(got[done], full[rows][done])
                ones = np.flatnonzero(full[rows] == 1)
                end = (
                    len(rows) if ones.size == 0 else min(len(rows), (ones[0] // chunk + 1) * chunk)
                )
                assert done[:end].all() and not done[end:].any()


def test_classify_rows_arguments():
    X, w, lab, k = _case(2)
    Xc, mu = _rows(X, True)
    with pytest.raises(ValueError, match="rows"):
        core.hartigan_classify(Xc, w, lab, k, True, 1, mu, rows=np.array([0, len(lab)]))
    with pytest.raises(ValueError, match="rows"):
        core.hartigan_classify(Xc, w, lab, k, True, 1, mu, rows=np.array([-1]))
    with pytest.raises(ValueError, match="rows"):
        core.hartigan_classify(Xc, w, lab, k, True, 1, mu, rows=np.zeros((2, 2), np.int64))
    with pytest.raises(ValueError, match="stop_chunk"):
        core.hartigan_classify(Xc, w, lab, k, True, 1, mu, stop_chunk=-1)
    got = core.hartigan_classify(Xc, w, lab, k, True, 1, mu, rows=np.zeros(0, np.int64))
    assert got.shape == (0,)


def test_check_order():
    assert K._check_order(6, None).tolist() == [0, 1, 2, 3, 4, 5]
    assert K._check_order(6, np.array([4, 1])).tolist() == [1, 4, 0, 2, 3, 5]


@pytest.mark.parametrize("chunk", [1, 5, 64, K.CHECK_CHUNK])
def test_answer_is_the_full_checks(monkeypatch, chunk):
    """The answer of the chunked check is the full exact check's; the counts
    cover the chunks checked (all of them when ``complete``)."""
    monkeypatch.setattr(K, "CHECK_CHUNK", chunk)
    seen = {"stable": 0, "unstable": 0, "undecided": 0, "incomplete": 0}
    for seed in range(32):
        X, w, lab, k = _case(seed)
        shifted = seed % 3 != 1
        Xc, mu = _rows(X, shifted)
        X64 = X.astype(np.float64)
        rows = (Xc, mu, shifted)
        full = K._violations(rows, X64, lab, k, w, 2)
        first = np.random.default_rng(seed).permutation(len(lab))[: seed % 9]
        records = []
        for nt in (1, 3):
            stable, rec = K._stable_check(rows, X64, lab, k, w, nt, first)
            assert stable == (not full.any())
            records.append(rec)
        assert records[0] == records[1]  # no dependence on the thread count
        rec = records[0]
        assert rec["by"] == "cpu"
        assert (rec["n_violations"] > 0) == (not stable)
        assert rec["n_violations"] <= int(full.sum())
        if rec["complete"]:
            assert rec["n_violations"] == int(full.sum())
        else:
            assert rec["n_violations"] > 0
            seen["incomplete"] += 1
        seen["stable" if stable else "unstable"] += 1
        seen["undecided"] += rec["n_undecided"] > 0
    assert seen["stable"] and seen["unstable"] and seen["undecided"]
    if chunk < 64:
        assert seen["incomplete"]


def _relabelled_fit(n_threads, **kw):
    """A hogwild stop after one pass: the final assignment relabels samples."""
    X = np.random.default_rng(5).normal(size=(3000, 4))
    return X, HartiganKMeans(
        8, algorithm="hogwild", max_iter=1, random_state=0, n_threads=n_threads, **kw
    ).fit(X)


def test_final_check_record(monkeypatch):
    monkeypatch.setattr(K, "CHECK_CHUNK", 32)
    X, km = _relabelled_fit(1)
    fc = km.fit_info_["final_check"]
    assert km.fit_info_["n_relabelled"] > 0 and not km.hartigan_stable_
    assert fc["by"] == "cpu" and fc["n_violations"] > 0 and not fc["complete"]
    assert km.hartigan_stable_ == is_hartigan_stable(X, km.labels_)
    for nt in (2, 4):
        assert _relabelled_fit(nt)[1].fit_info_["final_check"] == fc
    km = HartiganKMeans(8, random_state=0).fit(X)  # a verified fixed point
    fc = km.fit_info_["final_check"]
    assert km.hartigan_stable_ and fc["by"] == "search"
    assert fc == {"by": "search", "n_undecided": km.fit_info_["n_undecided"],
                  "n_violations": 0, "complete": True}  # fmt: skip


def test_results_do_not_depend_on_the_chunk(monkeypatch):
    """The chunk only changes how soon the check stops: labels, centres,
    inertia, iterations, stop reason and ``hartigan_stable_`` are the same."""
    out = []
    for chunk in (1, 16, K.CHECK_CHUNK):
        monkeypatch.setattr(K, "CHECK_CHUNK", chunk)
        for algo in ("hogwild", "smartigan", "sequential"):
            X, _ = _relabelled_fit(2)
            km = HartiganKMeans(8, algorithm=algo, max_iter=2, n_init=2, random_state=1).fit(X)
            out.append((chunk, algo, km.labels_.tobytes(), km.cluster_centers_.tobytes(),
                        km.inertia_, km.n_iter_, km.fit_info_["stop_reason"],
                        km.hartigan_stable_))  # fmt: skip
    by_algo = {}
    for _chunk, algo, *res in out:
        by_algo.setdefault(algo, []).append(res)
    for res in by_algo.values():
        assert all(r == res[0] for r in res)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_final_check_zero_weights(monkeypatch, dtype):
    """Zero-weight samples are not checked (the relabelled samples map to
    the positive-weight rows); float32 rows with the centring offset."""
    monkeypatch.setattr(K, "CHECK_CHUNK", 64)
    r = np.random.default_rng(3)
    X = r.normal(size=(3000, 4)).astype(dtype)
    w = r.uniform(0.5, 2.0, 3000)
    w[r.permutation(3000)[:500]] = 0.0
    km = HartiganKMeans(8, algorithm="hogwild", max_iter=1, random_state=0).fit(X, sample_weight=w)
    fc = km.fit_info_["final_check"]
    assert km.fit_info_["n_relabelled"] > 0 and fc["by"] == "cpu"
    pos = w > 0
    full = hartigan_violations(X[pos], km.labels_[pos], sample_weight=w[pos])
    assert km.hartigan_stable_ == (not full.any())
    assert 0 < fc["n_violations"] <= int(full.sum())


# ------------------------------------------- a backend's optional hartigan_classify
class _Classifier:
    """A backend that runs the CPU search and classifies with the core
    (``mode``: ``"ok"``; ``"decline"`` returns ``None``; ``"short"`` a wrong
    shape; ``"int64"`` a wrong dtype; ``"raise"`` raises; ``"bare"`` also
    strips the classification from its run's info; ``"bare+raise"`` both)."""

    name = "classifier"
    priority = 0
    interface_version = 1
    device = "dev"

    def __init__(self, mode="ok"):
        from hartigan import backends

        self.modes, self.calls, self._cpu = set(mode.split("+")), 0, backends.get_backend("cpu")

    def supports(self, **_):
        return True

    def run(self, X, w, labels, k, params, **kw):
        res = self._cpu.run(X, w, labels, k, params, **kw)
        if "bare" in self.modes:
            for key in ("n_violations", "n_undecided", "undecided"):
                res.info.pop(key, None)
        return res

    def hartigan_classify(self, X, w, labels, k, *, shifted, mu=None, n_threads=None):
        self.calls += 1
        if "decline" in self.modes:
            return None
        if "raise" in self.modes:
            raise RuntimeError(f"device lost (call {self.calls})")
        codes = core.hartigan_classify(X, w, labels, k, shifted, 1, mu)
        if "int64" in self.modes:
            return np.asarray(codes).astype(np.int64)
        return codes[:-1] if "short" in self.modes else codes


@pytest.fixture
def classifier():
    from hartigan import _backends, backends

    def make(mode):
        be = _Classifier(mode)
        backends.register_backend(be, overwrite=True)
        return be

    yield make
    _backends._registry.pop("classifier", None)


def _fit(backend, X, algo="hogwild", max_iter=1):
    return HartiganKMeans(8, algorithm=algo, max_iter=max_iter, random_state=0, backend=backend)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_backend_classification(monkeypatch, classifier, dtype):
    """With the backend's codes the check walks the same chunks: the same
    record (but ``by``), the same results; its time is on its device."""
    monkeypatch.setattr(K, "CHECK_CHUNK", 64)
    X = np.random.default_rng(5).normal(size=(3000, 4)).astype(dtype)
    w = np.random.default_rng(6).uniform(0.5, 2.0, 3000)
    ref = _fit("cpu", X).fit(X, sample_weight=w)
    be = classifier("ok")
    km = _fit("classifier", X).fit(X, sample_weight=w)
    assert be.calls == 1 and ref.fit_info_["n_relabelled"] > 0
    assert km.fit_info_["final_check"] == dict(ref.fit_info_["final_check"], by="dev")
    assert km.labels_.tobytes() == ref.labels_.tobytes() and km.inertia_ == ref.inertia_
    assert km.hartigan_stable_ == ref.hartigan_stable_
    assert any(r["phase"] == "exact check" and r["device"] == "dev" for r in km.fit_info_["phases"])
    assert km.fit_info_["backend_classify_error"] is None
    be = classifier("decline")
    km = _fit("classifier", X).fit(X, sample_weight=w)
    assert be.calls == 1 and km.fit_info_["final_check"] == ref.fit_info_["final_check"]


@pytest.mark.parametrize("mode", ["short", "int64", "raise"])
def test_backend_classification_failure_falls_back(classifier, caplog, mode):
    """A backend's hartigan_classify that raises or returns anything but
    uint8 codes of shape (n,) does not decide: a RuntimeWarning and a
    WARNING log record name it, the CPU core classifies, and the fit equals
    the CPU backend's (``final_check["by"] == "cpu"``); the warning is
    ``fit_info_["backend_classify_error"]``."""
    import logging

    X = np.random.default_rng(5).normal(size=(3000, 4))
    ref = _fit("cpu", X).fit(X)
    be = classifier(mode)
    with (
        caplog.at_level(logging.WARNING, logger="hartigan"),
        pytest.warns(RuntimeWarning, match="hartigan_classify failed.*CPU core"),
    ):
        km = _fit("classifier", X).fit(X)
    assert be.calls == 1 and ref.fit_info_["n_relabelled"] > 0
    assert any("hartigan_classify failed" in r.getMessage() for r in caplog.records)
    assert km.fit_info_["final_check"] == ref.fit_info_["final_check"]
    assert km.labels_.tobytes() == ref.labels_.tobytes() and km.inertia_ == ref.inertia_
    assert km.hartigan_stable_ == ref.hartigan_stable_
    msg = km.fit_info_["backend_classify_error"]
    assert msg.startswith("backend 'classifier': hartigan_classify failed") and "CPU core" in msg
    assert ref.fit_info_["backend_classify_error"] is None


def test_backend_classification_failure_warns_once_per_fit(classifier, caplog):
    """A backend whose runs lack the classification is asked once per
    restart; after its first failure the fit's later classifications go to
    the CPU core: one warning and one log record per fit, whatever the
    error text, and the restarts' results are the CPU backend's."""
    import logging
    import warnings

    X = np.random.default_rng(5).normal(size=(3000, 4))

    def fit(backend):
        return HartiganKMeans(
            8, algorithm="sequential", n_init=5, random_state=0, backend=backend
        ).fit(X)

    ref = fit("cpu")
    be = classifier("bare+raise")
    for n in (1, 2):  # a new fit tries the backend again
        caplog.clear()
        with (
            caplog.at_level(logging.WARNING, logger="hartigan"),
            warnings.catch_warnings(record=True) as got,
        ):
            warnings.simplefilter("always")
            km = fit("classifier")
        failed = [w for w in got if "hartigan_classify failed" in str(w.message)]
        assert len(failed) == 1 and failed[0].category is RuntimeWarning
        assert sum("hartigan_classify failed" in r.getMessage() for r in caplog.records) == 1
        assert be.calls == n
        assert km.fit_info_["backend_classify_error"] == str(failed[0].message)
        assert f"device lost (call {n})" in km.fit_info_["backend_classify_error"]
        assert km.labels_.tobytes() == ref.labels_.tobytes() and km.inertia_ == ref.inertia_
        assert km.hartigan_stable_ == ref.hartigan_stable_
        assert km.fit_info_["restarts"] == ref.fit_info_["restarts"]


def test_backend_classifies_its_result(classifier):
    """A run without the classification in its info: the front end
    classifies the result with the backend's method (same certificate)."""
    X = np.random.default_rng(5).normal(size=(3000, 4))
    ref = _fit("cpu", X, "sequential", 300).fit(X)
    be = classifier("bare")
    km = _fit("classifier", X, "sequential", 300).fit(X)
    assert be.calls >= 1 and km.hartigan_stable_ == ref.hartigan_stable_
    assert km.labels_.tobytes() == ref.labels_.tobytes()
    for key in ("n_violations", "n_undecided", "final_check"):
        assert km.fit_info_[key] == ref.fit_info_[key], key
