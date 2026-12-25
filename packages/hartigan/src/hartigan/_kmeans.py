# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""scikit-learn compatible estimator and functional API."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import logging
import math
import numbers
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from sklearn.base import (
    BaseEstimator,
    ClassNamePrefixFeaturesOutMixin,
    ClusterMixin,
    TransformerMixin,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils.validation import check_array, check_is_fitted

from . import _dispatch, _hw, _threads, _version
from ._backends import BackendResult, CPUBackend, choose_backend
from ._random import Streams, root_sequence
from ._relocate import relocation_round

try:  # scikit-learn >= 1.6
    from sklearn.utils.validation import validate_data as _sk_validate_data
except ImportError:  # pragma: no cover - old scikit-learn
    _sk_validate_data = None

__all__ = [
    "ALGORITHMS",
    "ENGINES",
    "FINISHES",
    "HOGWILD_ENGINES",
    "ORDERS",
    "HartiganKMeans",
    "HartiganVersionWarning",
    "hartigan_kmeans",
    "hartigan_violations",
    "is_hartigan_stable",
    "kmeans_plusplus",
]

#: Algorithms accepted by ``algorithm=`` (no aliases).
ALGORITHMS = (
    "sequential",
    "hartigan-wong",
    "hartigan-wong-r",
    "hartigan-wong-1979",
    "hogwild",
    "smartigan",
    "smartigan*",
)
#: Engines of the exact sequential search (identical decisions; speed only).
ENGINES = ("auto", "batched", "pointwise")
#: Engines of hogwild's passes (identical decisions; speed only).
HOGWILD_ENGINES = ("direct", "gemm", "auto")
#: Point-visiting orders.
ORDERS = ("index", "permutation", "reshuffle")
#: How hogwild / hartigan-wong finish.
FINISHES = ("auto", "certify", "polish")
_INITS = ("k-means++", "random", "random_partition")
_DTYPES = [np.float64, np.float32]
#: Algorithms whose result is defined by another program (R / the 1979
#: paper): ``labels_`` is the algorithm's own partition, no final assignment.
_FOREIGN_SEMANTICS = ("hartigan-wong-r", "hartigan-wong-1979")
#: Algorithms that promise a Hartigan fixed point: an exactly improving
#: transfer left by rounding is applied and the search resumed; they accept
#: ``relocate=True``.
_FIXED_POINT = ("sequential", "hartigan-wong", "hogwild", "smartigan*")
#: Upper limit on relocation rounds per restart.
MAX_RELOCATION_ROUNDS = 50

AlgorithmName = Literal[
    "sequential",
    "hartigan-wong",
    "hartigan-wong-r",
    "hartigan-wong-1979",
    "hogwild",
    "smartigan",
    "smartigan*",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def default_order(algorithm: str) -> str:
    """``order=None``: ``"index"`` for the Hartigan-Wong algorithms (the
    published algorithm), ``"reshuffle"`` otherwise."""
    return "index" if algorithm in _hw.PRESETS else "reshuffle"


#: ``max_iter="auto"``: R's ``iter.max`` default for ``"hartigan-wong-r"``,
#: this budget for every other algorithm.
R_ITER_MAX = 10
DEFAULT_MAX_ITER = 300


def default_max_iter(algorithm: str) -> int:
    """``max_iter="auto"``: 10 for ``"hartigan-wong-r"`` (R's ``kmeans``
    default ``iter.max``, so that the preset matches a default R run), 300
    otherwise."""
    return R_ITER_MAX if algorithm == "hartigan-wong-r" else DEFAULT_MAX_ITER


def resolve_engine(engine: str, n_threads: int) -> str:
    """``engine="auto"``: ``"batched"`` with more than one thread, else
    ``"pointwise"`` (identical decisions; speed and CPU use only).  The
    batched engine is faster than the pointwise one on several threads
    (DESIGN.md §2.1 has the measurements) and falls back to pointwise when
    its workers get no CPU; with one thread the engines are the same code
    path."""
    if engine != "auto":
        return engine
    return "batched" if n_threads > 1 else "pointwise"


#: ``hogwild_engine="auto"`` takes ``"gemm"`` from this many clusters (the
#: measurements: DESIGN.md §2.5).
GEMM_MIN_CLUSTERS = 32


def resolve_hogwild_engine(engine: str, n_clusters: int) -> str:
    """``hogwild_engine="auto"``: ``"gemm"`` if ``n_clusters >=
    GEMM_MIN_CLUSTERS``, else ``"direct"`` (a fixed rule on the problem's
    shape; identical decisions, speed only)."""
    if engine != "auto":
        return engine
    return "gemm" if n_clusters >= GEMM_MIN_CLUSTERS else "direct"


def _validate_weights(sample_weight: Any, n_samples: int) -> np.ndarray | None:
    if sample_weight is None:
        return None
    if isinstance(sample_weight, numbers.Real):
        w = np.full(n_samples, float(sample_weight), dtype=np.float64)
    else:
        w = check_array(
            sample_weight, ensure_2d=False, dtype=np.float64, order="C", input_name="sample_weight"
        )
        if w.ndim != 1:
            raise ValueError("Sample weights must be 1D array or scalar")
        if w.shape[0] != n_samples:
            raise ValueError(f"sample_weight.shape == {w.shape}, expected {(n_samples,)}!")
        w = np.array(w, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(w)):
        raise ValueError("sample_weight contains NaN or infinity.")
    if np.any(w < 0):
        raise ValueError("Negative values in data passed to sample_weight.")
    return w


def _as_core_array(X: np.ndarray) -> np.ndarray:
    if X.dtype not in (np.float32, np.float64):
        X = X.astype(np.float64)
    return np.ascontiguousarray(X)


def _rows64(X: np.ndarray, idx: np.ndarray, mu: np.ndarray | None) -> np.ndarray:
    """Rows of the (centred) data in float64 coordinates."""
    R = X[idx].astype(np.float64)
    if mu is not None:
        R -= mu
    return R


class _Phases:
    """Wall time of the parts of a fit by (phase, device), in order of first
    appearance (``fit_info_["phases"]``).  Time inside a nested :meth:`time`
    block or an :meth:`add` within a block counts for that part only (it is
    taken out of the enclosing block's), so the rows add up to the time
    measured.  About a microsecond per part."""

    def __init__(self) -> None:
        self.rows: dict[tuple[str, str], list[Any]] = {}
        self._inner: list[float] = []  # time of the parts inside open blocks

    def add(self, phase: str, device: str, seconds: float, calls: int = 1) -> None:
        row = self.rows.setdefault((phase, device), [0.0, 0])
        row[0] += seconds
        row[1] += calls
        if self._inner:
            self._inner[-1] += seconds

    def time(self, phase: str, device: str = "cpu") -> _Timer:
        """A ``with`` block timed as ``phase`` on ``device``."""
        return _Timer(self, phase, device)

    def run(self, phase: str, device: str, seconds: float, reported: Any) -> None:
        """A backend run of ``seconds``: as one part on ``device``, or as the
        parts the backend reported (``info["phases"]``: dicts with
        ``time_s`` and optionally ``device`` and ``phase``)."""
        if not reported:
            self.add(phase, device, seconds)
            return
        for e in reported:
            self.add(str(e.get("phase") or phase), str(e.get("device") or device),
                     float(e.get("time_s", 0.0)))  # fmt: skip

    def records(self) -> list[dict[str, Any]]:
        return [
            {"phase": p, "device": d, "time_s": float(t), "calls": int(c)}
            for (p, d), (t, c) in self.rows.items()
        ]


class _Timer:
    """The context manager of :meth:`_Phases.time` (a class: cheaper than a
    generator-based one)."""

    __slots__ = ("device", "phase", "rec", "t0")

    def __init__(self, rec: _Phases, phase: str, device: str) -> None:
        self.rec, self.phase, self.device, self.t0 = rec, phase, device, 0.0

    def __enter__(self) -> None:
        self.rec._inner.append(0.0)
        self.t0 = time.perf_counter()

    def __exit__(self, *exc: object) -> None:
        dt = time.perf_counter() - self.t0
        inner = self.rec._inner.pop()
        self.rec.add(self.phase, self.device, max(0.0, dt - inner))
        if self.rec._inner:
            self.rec._inner[-1] += inner


def _device(be: Any) -> str:
    """Where backend ``be`` computes, for ``fit_info_["phases"]``: ``"cpu"``
    for the compiled core, else the backend's optional ``device`` label
    (e.g. ``"cuda"``) or its name."""
    if isinstance(be, CPUBackend):
        return "cpu"
    return str(getattr(be, "device", None) or be.name)


@functools.cache
def _version_items() -> tuple[tuple[str, str | None], ...]:
    import platform

    import hartigan_wong
    import scipy
    import sklearn

    from ._version import __version__

    hw = getattr(hartigan_wong, "__version__", None)
    return (
        ("hartigan", str(__version__)),
        ("hartigan-wong", None if hw is None else str(hw)),
        ("numpy", str(np.__version__)),
        ("scipy", str(scipy.__version__)),
        ("scikit-learn", str(sklearn.__version__)),
        ("python", platform.python_version()),
    )


def _versions() -> dict[str, str | None]:
    """``fit_info_["versions"]``: the versions of the packages a fit ran with."""
    return dict(_version_items())


@dataclass
class _FitResult:
    centers: np.ndarray  # input dtype, original coordinates
    labels: np.ndarray  # int32
    inertia: float
    n_iter: int
    converged: bool
    hartigan_stable: bool
    algorithm: str
    backend: str
    info: dict[str, Any] = field(default_factory=dict)


def _init_shape_error(shape: tuple[int, ...], n_clusters: int, n_features: int) -> ValueError:
    """scikit-learn's messages for a wrong ``init`` array shape."""
    if len(shape) != 2 or shape[0] != n_clusters:
        return ValueError(
            f"The shape of the initial centers {shape} does not match the number of "
            f"clusters {n_clusters}."
        )
    return ValueError(
        f"The shape of the initial centers {shape} does not match the number of features "
        f"of the data {n_features}."
    )


def _check_init(init: Any, n_clusters: int) -> None:
    if isinstance(init, str):
        if init not in _INITS:
            raise ValueError(f"init must be one of {_INITS}, a callable or an array; got {init!r}")
    elif not callable(init):
        arr = np.asarray(init)
        if arr.ndim != 2 or arr.shape[0] != n_clusters:
            raise _init_shape_error(arr.shape, n_clusters, -1)


def _assign(
    be: Any,
    X: np.ndarray,
    C: np.ndarray,
    threads: int,
    mu: np.ndarray | None = None,
    rec: _Phases | None = None,
    phase: str = "",
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest centre of every row (lowest index on ties) and its squared
    distance: the backend's optional ``assign_nearest`` (bit-identical to the
    core's; ``None`` declines), else the core's.  ``rec``: the time of an
    assignment by the backend is recorded as ``phase`` on its device."""
    f = getattr(be, "assign_nearest", None)
    t0 = time.perf_counter()
    out = None if f is None else f(X, C, mu=mu, n_threads=threads)
    if out is None:
        lab, md, _ = _dispatch.core.assign_nearest(X, C, threads, False, mu)
        out = lab, md
    elif rec is not None:
        rec.add(phase, _device(be), time.perf_counter() - t0)
    return np.array(out[0], dtype=np.int32), np.array(out[1], dtype=np.float64)


class _ClassifyFailure:
    """The first failure of the backend's ``hartigan_classify`` in a fit
    (``fit_info_["backend_classify_error"]``): after it, the fit's later
    classifications go to the CPU core without trying the backend again."""

    __slots__ = ("message",)

    def __init__(self) -> None:
        self.message: str | None = None


def _backend_codes(
    be: Any,
    X: np.ndarray,
    w: np.ndarray | None,
    labels: np.ndarray,
    k: int,
    shifted: bool,
    threads: int,
    mu: np.ndarray | None,
    rec: _Phases | None = None,
    failure: _ClassifyFailure | None = None,
) -> np.ndarray | None:
    """The rigorous classification of every row of a partition (0 certainly
    no improving transfer, 1 a certainly improving one, 2 undecided) by the
    backend's optional ``hartigan_classify`` (bit-identical to the core's),
    or ``None``: no such method, it declines, or it fails (raises, or
    returns anything but ``uint8`` codes 0-2 of shape ``(n,)``).  A failure
    is not silent: a ``RuntimeWarning`` and a WARNING record of the
    ``"hartigan"`` logger name the backend and the error, and the caller
    classifies with the CPU core (``fit_info_["final_check"]["by"]`` is then
    ``"cpu"``).  ``failure``: the fit's record; once it holds a failure the
    backend is not called again (one warning per fit).  ``rec``: its time is
    recorded as ``"exact check"`` on the backend's device."""
    f = getattr(be, "hartigan_classify", None)
    if f is None or (failure is not None and failure.message is not None):
        return None
    lab = np.ascontiguousarray(labels, dtype=np.int32)
    t0 = time.perf_counter()
    try:
        out = f(X, w, lab, k, shifted=shifted, mu=mu, n_threads=threads)
        if out is None:
            return None
        codes = np.asarray(out)
        if codes.shape != lab.shape or codes.dtype != np.uint8 or (codes.size and codes.max() > 2):
            raise ValueError(
                f"returned {codes.dtype} {codes.shape}, expected codes 0, 1, 2 as uint8 of "
                f"shape {lab.shape}"
            )
    except Exception as e:  # a verification aid: the core decides instead
        msg = (
            f"backend {be.name!r}: hartigan_classify failed ({type(e).__name__}: {e}); "
            "the exact check uses the CPU core instead"
        )
        _log.warning(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        if failure is not None:
            failure.message = msg
        return None
    if rec is not None:
        rec.add("exact check", _device(be), time.perf_counter() - t0)
    return codes


def _init_labels(
    Xc: np.ndarray,
    w: np.ndarray | None,
    n_clusters: int,
    init: Any,
    streams: Streams,
    n_threads: int,
    X_mean: np.ndarray,
    X_orig: np.ndarray,
    mu: np.ndarray | None,
    hartigan_wong: bool = False,
    be: Any = None,
    rec: _Phases | None = None,
) -> tuple[np.ndarray, np.ndarray | None, int]:
    """Return ``(labels, init_centers, n_refilled)`` in centred coordinates.

    ``labels`` is the nearest-centre partition with empty clusters refilled
    (``refill_empty``); ``init_centers`` is None for ``"random_partition"``.
    For the Hartigan-Wong engine, which assigns the points to the centres
    itself (and refills only on demand), ``labels`` is a placeholder when
    centres are returned.  All draws come from the ``init`` stream."""
    n, d = Xc.shape
    k = n_clusters
    centers: np.ndarray
    if isinstance(init, str) and init == "random_partition":
        labels = (streams.generator("init").permutation(n) % k).astype(np.int32)
        return labels, None, 0
    if isinstance(init, str) and init == "k-means++":
        centers, _ = _dispatch.core.kmeans_plusplus(
            Xc, w, k, streams.key("init"), 2 + int(math.log(k)), n_threads, mu
        )
    elif isinstance(init, str) and init == "random":
        p = None if w is None else w / w.sum()
        idx = streams.generator("init").choice(n, size=k, replace=False, p=p)
        centers = _rows64(Xc, np.sort(idx), mu)
    else:
        raw = init(X_orig, k, streams.random_state("init")) if callable(init) else init
        centers = check_array(raw, dtype=np.float64, input_name="init")
        if centers.shape != (k, d):
            raise _init_shape_error(centers.shape, k, d)
        centers = centers - X_mean
    centers = np.ascontiguousarray(centers, dtype=np.float64)
    if hartigan_wong:
        return (np.arange(n) % k).astype(np.int32), centers, 0
    labels, _ = _assign(be, Xc, centers, n_threads, mu, rec, "init")
    n_refilled = int(
        _dispatch.core.refill_empty(Xc, w, labels, k, n_threads, streams.key("refill"), mu)
    )
    return labels, centers, n_refilled


def _column_mean(X: np.ndarray, threads: int, core: Any) -> np.ndarray:
    """The core's column means (a fixed order: identical for float32/float64
    storage and any thread count); zeros if they overflow."""
    mean = np.asarray(core.column_mean(X, threads), dtype=np.float64)
    return mean if np.all(np.isfinite(mean)) else np.zeros(X.shape[1])


def _centre(
    X: np.ndarray, center: bool, copy_x: bool, threads: int
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, bool]:
    """Centring (translation invariance; accuracy of ``x - c``).

    Returns ``(Xs, mu, X_mean, restore)``.  float64: ``Xs`` holds ``fl(x -
    mean)``, a copy, or ``X`` itself centred in place when ``copy_x=False``
    (with a warning; ``restore``: it must be undone).  float32: ``X`` is
    never copied or modified; ``mu = mean`` is passed to the core, which
    forms ``fl64(fl64(x) - mu)`` on the fly -- bit-identical to the float64
    path for the same values.  (Reading float64 rows with an offset as well
    was measured 7-30 % slower on one thread.)  Without centring ``X`` is
    used as is.
    """
    f32 = X.dtype == np.float32
    if not center:
        zero = np.zeros(X.shape[1])
        return X, zero if f32 else None, zero, False
    X_mean = _column_mean(X, threads, _dispatch.core)
    _warn_merged_values(X, X_mean)
    if f32:
        return X, X_mean, X_mean, False
    if copy_x or not X.flags.writeable:
        return np.ascontiguousarray(X - X_mean), None, X_mean, False
    warnings.warn(
        "copy_x=False: X is centred in place during the fit and restored afterwards; "
        "the restored values can differ from the original ones by rounding",
        UserWarning,
        stacklevel=4,
    )
    X -= X_mean
    return X, None, X_mean, True


#: lost significant bits of a value (log2 of |x - mu| / |x|) from which the
#: merge check of _warn_merged_values looks at a column
_MERGE_CHECK_BITS = 26


def _warn_merged_values(X: np.ndarray, mu: np.ndarray) -> None:
    """``UserWarning`` if centring maps distinct values of a column to the
    same ``fl(x - mu)`` (e.g. 0, 1, 2, 3 next to 1e20: the search would see
    them as one point).  A value can lose at most about ``log2(1 + |mu| /
    |x|)`` bits, so only columns where that exceeds ``_MERGE_CHECK_BITS``
    for some value are checked, exactly (distinct values before and after).
    The results stay correct either way (moments and ``hartigan_stable_``
    are computed in the original coordinates); the search may stop earlier."""
    rows = max(1, (1 << 16) // max(1, X.shape[1]))  # bounded scratch memory
    small = np.full(X.shape[1], np.inf)
    for i in range(0, X.shape[0], rows):
        a = np.abs(X[i : i + rows], dtype=np.float64)
        a[a == 0] = np.inf
        np.minimum(small, a.min(axis=0), out=small)
    risky = np.flatnonzero(np.abs(mu) >= small * 2.0**_MERGE_CHECK_BITS)
    merged = [
        int(j)
        for j in risky
        if np.unique(X[:, j]).size > np.unique(X[:, j].astype(np.float64) - mu[j]).size
    ]
    if merged:
        warnings.warn(
            f"centring merges distinct values in column(s) {merged[:10]} (values much "
            "smaller than the column mean): the search treats them as equal; the returned "
            "moments and hartigan_stable_ are still exact for X.  Use center=False to search "
            "in the original coordinates.",
            UserWarning,
            stacklevel=5,
        )


def _final_assignment(
    X: np.ndarray,
    centers: np.ndarray,
    partition: np.ndarray,
    pos: np.ndarray | None,
    threads: int,
    be: Any = None,
    rec: _Phases | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """scikit-learn's final assignment step, computed with predict()'s kernel.

    A sample keeps its cluster of the algorithm's partition unless another
    centre is *strictly* nearer (then it takes predict()'s label).  On exact
    distance ties (e.g. duplicate points split across clusters with identical
    centres) predict() picks the lowest index; keeping the partition there is
    what guarantees that no cluster is empty.  Returns (labels, the
    relabelled samples in increasing order, distance of every sample to its
    centre)."""
    Xa = _as_core_array(X)
    C = np.ascontiguousarray(centers, dtype=np.float64)
    labels, md = _assign(be, Xa, C, threads, rec=rec, phase="final assignment")
    idx_pos = np.arange(len(labels)) if pos is None else np.flatnonzero(pos)
    diff = idx_pos[labels[idx_pos] != partition]
    moved = []
    for b in range(0, len(diff), 4096):
        sub = diff[b : b + 4096]
        own = partition[np.searchsorted(idx_pos, sub)]
        D = np.asarray(_dispatch.core.pairwise_sqdist(np.ascontiguousarray(Xa[sub]), C, threads))
        d_own = D[np.arange(len(sub)), own]
        keep = d_own <= md[sub]  # exact tie with the nearest centre
        labels[sub[keep]] = own[keep]
        moved.append(sub[~keep])
    return labels, np.concatenate(moved, dtype=np.int64) if moved else np.zeros(0, np.int64), md


#: Upper limit on exact-arithmetic resumption rounds per local search.
MAX_EXACT_ROUNDS = 20
_EXACT_ROUND_BASE = 10_000  # stream round ids of resumptions (relocation uses 1..50)


@dataclass
class _Search:
    """What every backend call of one restart shares.

    ``X`` / ``w``: the engine rows (centred; positive weights only) and their
    weights (``None``: uniform); ``exact_X`` / ``exact_w``: the caller's
    coordinates of the same rows for the exact verification; ``resume``:
    whether a result that is not a fixed point may be resumed (algorithms
    that promise one); ``shifted``: the rows are centred copies;
    ``classify_failure``: the fit's record of a failed backend
    classification (shared by the restarts)."""

    be: Any
    X: np.ndarray
    w: np.ndarray | None
    k: int
    params: dict[str, Any]
    mu: np.ndarray | None
    threads: int
    exact_X: np.ndarray
    exact_w: np.ndarray | None
    resume: bool
    shifted: bool
    streams: Streams | None = None
    callback: Any = None
    phases: _Phases = field(default_factory=_Phases)
    classify_failure: _ClassifyFailure = field(default_factory=_ClassifyFailure)

    def run(
        self,
        labels: np.ndarray,
        round_id: int,
        centers: np.ndarray | None = None,
        *,
        phase: str = "search",
        **changes: Any,
    ) -> BackendResult:
        """One backend run from ``labels`` (or ``centers``) with the random
        streams of ``round_id`` and parameter ``changes``, recorded as
        ``phase`` (or as the parts the backend reports in ``info["phases"]``,
        which is removed from the result)."""
        assert self.streams is not None
        p = dict(self.params, **self.streams.core_keys(round_id), **changes)
        t0 = time.perf_counter()
        res = self.be.run(
            self.X, self.w, labels, self.k, p,
            init_centers=centers, callback=self.callback, mu=self.mu,
        )  # fmt: skip
        dt = time.perf_counter() - t0
        reported = res.info.pop("phases", None) if isinstance(res.info, dict) else None
        self.phases.run(phase, _device(self.be), dt, reported)
        return res


def _certify(s: _Search, res: BackendResult) -> tuple[list[int], Any]:
    """Make ``res.hartigan_stable`` exact.

    The engine classifies every point with a rigorous rounding-error bound:
    certainly stable, certainly improvable, or *undecided* (its best gain is
    within the bound of zero; rare: exact ties, duplicates).  Undecided
    points are decided here in exact rational arithmetic on the caller's
    coordinates (:mod:`hartigan._exact`).  Returns the indices of points with
    an exactly improving transfer among the undecided ones and the
    :class:`~hartigan._exact.ExactPartition` (or ``None``)."""
    with s.phases.time("exact check"):
        return _certify_body(s, res)


def _certify_body(s: _Search, res: BackendResult) -> tuple[list[int], Any]:
    from ._exact import ExactPartition

    info = res.info
    if "n_undecided" not in info:  # backend without the classification: run it
        codes = _backend_codes(s.be, s.X, s.w, res.labels, s.k, s.shifted, s.threads, s.mu,
                               s.phases, s.classify_failure)  # fmt: skip
        if codes is None:
            codes = np.asarray(
                _dispatch.core.hartigan_classify(
                    s.X, s.w, res.labels, s.k, s.shifted, s.threads, s.mu
                )
            )
        info["n_violations"] = int(np.count_nonzero(codes == 1))
        info["undecided"] = np.flatnonzero(codes == 2)
        info["n_undecided"] = int(info["undecided"].size)
    und = np.asarray(info.get("undecided", []), dtype=np.int64)
    info["n_exact_checked"] = 0
    if int(info["n_violations"]) > 0:
        res.hartigan_stable = False
        return [], None
    if und.size == 0:
        res.hartigan_stable = True
        return [], None
    if np.bincount(res.labels, minlength=s.k).min() == 0:
        res.hartigan_stable = False
        return [], None
    ep = ExactPartition(s.exact_X, res.labels, s.k, s.exact_w)
    viol = und[ep.violations(und)]
    info["n_exact_checked"] = int(und.size)
    info["n_violations"] = int(viol.size)
    res.hartigan_stable = viol.size == 0
    return [int(i) for i in viol], ep


def _local_search(
    s: _Search, labels0: np.ndarray, centers0: np.ndarray | None, relocate: bool
) -> BackendResult:
    """One restart: local search, then (``relocate``) relocation rounds, each
    resumed by the local search, within one ``max_iter`` budget.

    Every result is verified exactly (:func:`_certify`).  If rounding-level
    gains left an exactly improving transfer (algorithms that promise a fixed
    point only), it is applied in exact arithmetic and the exact sequential
    search resumes within the budget, until the result is a verified
    Hartigan fixed point."""
    max_iter = int(s.params["max_iter"])
    res = _exact_finish(s, s.run(labels0, 0, centers0), max_iter)
    if not relocate:
        return res
    assert s.streams is not None
    used = int(res.n_iter)
    rounds: list[dict[str, Any]] = []
    rng = s.streams.generator("relocate")
    for r in range(1, MAX_RELOCATION_ROUNDS + 1):
        if used >= max_iter or not (res.hartigan_stable or res.info.get("stop_reason") == "tol"):
            break  # relocate from verified fixed points / tol stops, within the budget
        with s.phases.time("relocation"):
            new, rinfo = relocation_round(
                s.X, s.w, res.labels, s.k, mu=s.mu, rng=rng, n_threads=s.threads
            )
        rounds.append(rinfo)
        if new is None:
            break
        nxt = s.run(new.astype(np.int32), r, phase="relocation search", max_iter=max_iter - used)
        nxt = _exact_finish(s, nxt, max_iter - used)
        used += int(nxt.n_iter)
        rinfo["sse_after"] = float(nxt.inertia)
        if not nxt.inertia < res.inertia:  # guard (non-monotone engines): keep the old point
            rinfo["guard"] = True
            break
        res = nxt
    res.n_iter = used
    res.info = dict(res.info)
    res.info["n_iter"] = used
    res.info["relocation"] = rounds
    res.info["n_relocations"] = int(sum(r.get("n_accepted", 0) for r in rounds))
    return res


def _exact_finish(s: _Search, res: BackendResult, budget: int) -> BackendResult:
    """Exact verification of ``res`` and, if allowed, exact resumption (see
    :func:`_local_search`).  ``n_iter`` of the result includes resumptions."""
    viol, ep = _certify(s, res)
    if not viol or not s.resume:
        return res
    used = int(res.n_iter)
    base = dict(res.info)
    rounds = 0
    n_moves = 0
    n_resumed = 0
    while viol and rounds < MAX_EXACT_ROUNDS and used < budget:
        rounds += 1
        with s.phases.time("exact resumption"):
            for i in viol:  # exact sequential transfers (each strictly lowers the SSE)
                b = ep.exact_best(i)
                if b >= 0:
                    ep.move(i, b)
                    n_moves += 1
        nxt = s.run(
            ep.labels.astype(np.int32), _EXACT_ROUND_BASE + rounds, phase="exact resumption",
            algorithm="sequential", max_iter=budget - used,
        )  # fmt: skip
        used += int(nxt.n_iter)
        n_resumed += int(nxt.n_iter)
        nxt.info = dict(nxt.info)
        viol, ep = _certify(s, nxt)
        res = nxt
    res.n_iter = used
    # keep the fields of the first run that the resumed runs do not report
    # (Hartigan-Wong's ifault / iter / withinss: of its own result)
    res.info = {**base, **res.info}
    res.info["n_polish"] = int(base.get("n_polish", 0)) + n_resumed
    res.info["n_iter"] = used
    res.info["n_exact_rounds"] = rounds
    res.info["n_exact_moves"] = n_moves
    if viol:  # budget or round limit exhausted
        res.converged = False
        res.info["stop_reason"] = "max_iter"
    return res


#: The estimator parameters of the search itself (keyword arguments of _plan).
_SEARCH_PARAMS = (
    "max_iter",
    "tol",
    "tie_tol",
    "order",
    "batch_fraction",
    "patience",
    "stall_fraction",
    "finish",
    "smartigan_sweeps",
    "center",
    "engine",
    "hogwild_engine",
)


def _preset(
    algo: str,
    center: bool | str = "auto",
    finish: str = "auto",
    hw_config: _hw.HWConfig | None = None,
) -> tuple[_hw.HWConfig | None, bool, str]:
    """``center`` and ``finish`` resolved for ``algo``, and its Hartigan-Wong
    configuration with them: ``hw_config`` (developer switches) or the
    preset's (``None`` for the other algorithms)."""
    cfg = hw_config
    if cfg is None and algo in _hw.PRESETS:
        cfg = _hw.PRESETS[algo].config
    if algo in _FOREIGN_SEMANTICS and center is not False and center != "auto":
        raise ValueError(
            f"algorithm={algo!r} reproduces another program in raw coordinates; center=True "
            "is not available (use algorithm='hartigan-wong', which centres)"
        )
    if center == "auto":  # bit-reproducing Hartigan-Wong presets: raw coordinates
        center = cfg.center if cfg is not None else True
    if finish == "auto":
        finish = cfg.finish if cfg is not None else "certify"
    if algo == "smartigan*":
        finish = "polish"  # Smartigan* = Smartigan + exact polish (by definition)
    if cfg is not None:
        cfg = dataclasses.replace(cfg, finish=finish, center=bool(center))
    return cfg, bool(center), finish


def _plan(
    algo: str,
    n_samples: int,
    n_features: int,
    n_clusters: int,
    threads: int,
    *,
    max_iter: int | str = "auto",
    tol: float = 0.0,
    tie_tol: float | str = "auto",
    order: str | None = None,
    batch_fraction: float = 0.75,
    patience: int | None = None,
    stall_fraction: float = 0.0,
    finish: str = "auto",
    smartigan_sweeps: int = 20,
    center: bool | str = "auto",
    engine: str = "auto",
    hogwild_engine: str = "direct",
    hw_config: _hw.HWConfig | None = None,
) -> tuple[dict[str, Any], _hw.HWConfig | None]:
    """Resolve the estimator's search parameters for ``algo`` (``"auto"`` /
    ``None`` values, presets) into the parameter dict of the backends.
    Returns it and the Hartigan-Wong configuration (``hw_config`` or the
    preset's; ``None`` for the other algorithms)."""
    cfg, center, finish = _preset(algo, center, finish, hw_config)
    hw_params: dict[str, Any] = {}
    if cfg is not None:
        hw_params = _hw.core_params(cfg, n_samples, n_features, tie_tol)
    params = {
        "algorithm": "hartigan-wong" if cfg is not None else algo,
        "engine": resolve_engine(engine, threads),
        "hogwild_engine": resolve_hogwild_engine(hogwild_engine, n_clusters),
        "order": default_order(algo) if order is None else order,
        "max_iter": default_max_iter(algo) if max_iter == "auto" else int(max_iter),
        "tol": float(tol),
        "tie_tol": _hw.tie_margin(tie_tol),
        "shifted": bool(center),
        "n_threads": threads,
        "batch_fraction": float(batch_fraction),
        "patience": 0 if patience is None else int(patience),
        "stall_fraction": float(stall_fraction),
        "finish": finish,
        "smartigan_sweeps": int(smartigan_sweeps),
        **hw_params,
    }
    return params, cfg


def _positive_samples(w: np.ndarray | None, n: int, k: int) -> np.ndarray | None:
    """Mask of the samples with a positive weight (``None``: all)."""
    pos = None if w is None else w > 0
    n_pos = n if pos is None else int(pos.sum())
    if n_pos < k:
        if n_pos < n:
            raise ValueError(
                f"n_samples={n_pos} (with non-zero sample_weight) should be >= n_clusters={k}."
            )
        raise ValueError(f"n_samples={n} should be >= n_clusters={k}.")
    return None if n_pos == n else pos


def _resolve_n_init(n_init: int | str, init: Any, warn_name: str) -> int:
    explicit_centers = not isinstance(init, str) and not callable(init)
    if n_init == "auto":
        return 1 if (explicit_centers or init == "k-means++") else 10
    if explicit_centers and int(n_init) != 1:
        warnings.warn(
            "Explicit initial center position passed: performing only one init in "
            f"{warn_name} instead of n_init={int(n_init)}.",
            RuntimeWarning,
            stacklevel=4,
        )
        return 1
    return int(n_init)


def _progress(r: int) -> Callable[[str, int, int, float], None]:
    """``verbose`` callback of the backends for restart ``r``."""

    def cb(phase: str, it: int, moves: int, sse: float) -> None:
        sse_s = "n/a" if math.isnan(sse) else f"{sse:.6g}"
        print(f"[hartigan] init {r}: {phase} iteration {it}: {moves} transfers, SSE={sse_s}")

    return cb


@dataclass
class _Returned:
    labels: np.ndarray  # int32, every sample
    centers: np.ndarray  # input dtype, original coordinates
    inertia: float
    withinss: np.ndarray | None  # of the algorithm's partition (None: the engine's)
    n_relabelled: int
    stable: bool  # labels (positive-weight samples) are a Hartigan fixed point
    check: dict[str, Any] | None  # the check of relabelled labels (None: the search's)


def _returned(
    X: np.ndarray,
    Xp: np.ndarray,
    w: np.ndarray | None,
    ww: np.ndarray | None,
    pos: np.ndarray | None,
    best: BackendResult,
    k: int,
    own_partition: bool,
    threads: int,
    be: Any,
    rows: tuple[np.ndarray, np.ndarray | None, bool],
    engine_moments: bool = False,
    rec: _Phases | None = None,
    failure: _ClassifyFailure | None = None,
) -> _Returned:
    """The returned labels and moments, computed from the original ``X``.

    ``cluster_centers_`` are the means of the algorithm's partition
    (compensated sums of the original rows, :func:`partition_moments` of the
    built-in core); ``inertia_`` is the SSE of ``labels_`` about them.
    ``engine_moments`` (the R / 1979 presets): the engine's centres and SSE
    as they are, bit for bit those of the reproduced program.
    ``labels_`` is the partition, except after a stop at a point that is not
    a verified Hartigan fixed point (``max_iter``, ``tol``, Smartigan):
    then scikit-learn's final assignment step makes ``labels_ ==
    predict(X)`` (``own_partition``: R's / the 1979 program's ``cluster``,
    kept as is).  A verified fixed point is Lloyd-stable, so it already
    agrees with ``predict(X)`` up to rounding-level ties between
    (near-)identical centres, where the partition is kept.  Zero-weight
    samples get their nearest centre, as ``predict``.  ``stable``: the
    search's certificate, or, if the final assignment changed labels, the
    exact verification of the returned labels (:func:`_stable_check` of the
    search's ``rows``, the relabelled samples first; its record is
    ``check``).  ``rec``: the phases of the restart; ``failure``: the fit's
    record of a failed backend classification."""
    rec = _Phases() if rec is None else rec
    partition = np.ascontiguousarray(best.labels, dtype=np.int32)
    if engine_moments:  # raw coordinates (X_mean = 0), the program's own sums
        C, withinss, inertia = best.centers, None, best.inertia
    else:
        with rec.time("moments"):
            C, withinss = _dispatch.builtin_core.partition_moments(Xp, ww, partition, k, threads)
        try:
            inertia = math.fsum(withinss)
        except OverflowError:  # finite terms, an overflowing sum
            inertia = math.inf
    stable = bool(best.hartigan_stable)
    centers = np.asarray(C).astype(X.dtype, copy=False)
    C = np.ascontiguousarray(centers, dtype=np.float64)  # predict()'s centres
    n_relabelled = 0
    check = None
    if own_partition:
        labels = partition
    elif not stable:
        with rec.time("final assignment"):
            labels, moved, md = _final_assignment(X, C, partition, pos, threads, be, rec)
        n_relabelled = int(moved.size)
        if n_relabelled:
            inertia = float(md.sum() if w is None else np.dot(w, md))
            lp = labels if pos is None else labels[pos]
            with rec.time("exact check"):
                if np.bincount(lp, minlength=k).all():
                    first = moved if pos is None else np.searchsorted(np.flatnonzero(pos), moved)
                    stable, check = _stable_check(
                        rows, Xp, lp, k, ww, threads, first, be, rec, failure
                    )
                else:  # an empty cluster: not a fixed point, nothing classified
                    stable = False
                    check = {"by": None, "n_undecided": 0, "n_violations": 0, "complete": False}
    elif pos is None:
        labels = partition
    else:
        labels = np.empty(X.shape[0], dtype=np.int32)
        labels[pos] = partition
        with rec.time("final assignment"):
            labels[~pos] = _assign(
                be, _as_core_array(X[~pos]), C, threads, rec=rec, phase="final assignment"
            )[0]
    if not math.isfinite(inertia):
        warnings.warn(
            "inertia_ overflows the float64 range (inf): distances this large are not "
            "representable; rescale the data",
            RuntimeWarning,
            stacklevel=4,
        )
    return _Returned(labels, centers, float(inertia), withinss, n_relabelled, stable, check)


def _violations(
    rows: tuple[np.ndarray, np.ndarray | None, bool],
    X: np.ndarray,
    lab: np.ndarray,
    k: int,
    w: np.ndarray | None,
    threads: int,
) -> np.ndarray:
    """Exact violation mask of a partition of ``X`` with every cluster
    non-empty: the built-in core's rigorous classification of the engine
    ``rows`` = ``(Xc, mu, shifted)`` (``shifted``: centred, the centring term
    in the error bound), the undecided samples in exact rational arithmetic
    on ``X``."""
    from ._exact import ExactPartition

    Xc, mu, shifted = rows
    lab32 = np.ascontiguousarray(lab, dtype=np.int32)
    codes = np.asarray(
        _dispatch.builtin_core.hartigan_classify(Xc, w, lab32, k, shifted, threads, mu)
    )
    out = codes == 1
    und = np.flatnonzero(codes == 2)
    if und.size:
        out[und] = ExactPartition(X, lab, k, w).violations(und)
    return out


#: Samples per chunk of the exact check of relabelled ``labels_``
#: (:func:`_stable_check`).  A fixed schedule: the samples checked, and
#: ``fit_info_["final_check"]``, do not depend on the thread count, the ISA
#: variant or the backend.
CHECK_CHUNK = 1 << 16


def _check_order(n: int, first: np.ndarray | None) -> np.ndarray:
    """The samples ``first`` in increasing order, then the rest in index order."""
    if first is None or first.size == 0:
        return np.arange(n, dtype=np.int64)
    first = np.sort(np.asarray(first, dtype=np.int64))
    rest = np.ones(n, dtype=bool)
    rest[first] = False
    return np.concatenate([first, np.flatnonzero(rest)])


def _stable_check(
    rows: tuple[np.ndarray, np.ndarray | None, bool],
    X: np.ndarray,
    lab: np.ndarray,
    k: int,
    w: np.ndarray | None,
    threads: int,
    first: np.ndarray | None = None,
    be: Any = None,
    rec: _Phases | None = None,
    failure: _ClassifyFailure | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Whether a partition of ``X`` with every cluster non-empty is a
    Hartigan fixed point, and the record of the check.

    The same decision as ``not _violations(...).any()``, stopped as soon as
    it is known: the samples are checked in chunks of :data:`CHECK_CHUNK`
    (``first``, then the rest in index order), each chunk classified by the
    built-in core and its undecided samples settled in exact rational
    arithmetic on ``X``; the check ends after the first chunk with a
    violation.  A backend ``be`` with the optional ``hartigan_classify``
    classifies every sample at once (the same codes; the same chunks are
    then walked, so the record is the same).  The record: ``by`` (``"cpu"``
    or the backend's device), ``n_undecided`` and ``n_violations`` of the
    chunks checked, ``complete`` (every sample checked: then
    ``n_violations`` counts every violation, else it is a lower bound)."""
    from ._exact import ExactPartition

    Xc, mu, shifted = rows
    n = len(lab)
    order = _check_order(n, first)
    lab32 = np.ascontiguousarray(lab, dtype=np.int32)
    by = "cpu"
    codes = _backend_codes(be, Xc, w, lab32, k, shifted, threads, mu, rec, failure)
    if codes is not None:
        codes, by = codes[order], _device(be)
    else:
        codes = np.asarray(
            _dispatch.builtin_core.hartigan_classify(
                Xc, w, lab32, k, shifted, threads, mu, rows=order, stop_chunk=CHECK_CHUNK
            )
        )
    ep = None
    n_und = n_viol = 0
    end = 0
    for lo in range(0, n, CHECK_CHUNK):
        end = min(n, lo + CHECK_CHUNK)
        c = codes[lo:end]
        if np.any(c == 3):  # cannot happen: the core stops only after this chunk
            raise RuntimeError("exact check: a chunk was not classified")
        n_viol += int(np.count_nonzero(c == 1))
        und = order[lo:end][c == 2]
        n_und += int(und.size)
        if und.size:
            if ep is None:
                ep = ExactPartition(X, lab, k, w)
            n_viol += int(np.count_nonzero(ep.violations(und)))
        if n_viol:
            break
    record = {"by": by, "n_undecided": n_und, "n_violations": n_viol, "complete": end == n}
    return n_viol == 0, record


def _check_partition(labels: Any, n: int, k: int) -> np.ndarray:
    """An initial partition: shape (n,), every cluster 0..k-1 non-empty."""
    from ._exact import check_labels

    try:
        lab = check_labels(labels, n, k)
    except ValueError as e:
        raise ValueError(f"init_labels: {e}") from None
    if np.bincount(lab, minlength=k).min() == 0:
        raise ValueError("init_labels must use every cluster 0..k-1")
    return lab.astype(np.int32)


def _fit(
    X: np.ndarray,
    n_clusters: int,
    *,
    sample_weight: Any = None,
    algorithm: str = "sequential",
    init: Any = "k-means++",
    n_init: int | str = "auto",
    relocate: bool = False,
    random_state: Any = None,
    n_threads: int | None = None,
    copy_x: bool = True,
    verbose: int = 0,
    backend: str = "cpu",
    init_labels: Any = None,
    hw_config: _hw.HWConfig | None = None,
    _warn_name: str = "HartiganKMeans",
    **search: Any,
) -> _FitResult:
    """Fit with validated estimator parameters (``search``: those of
    :func:`_plan`).

    Internal starts and switches (one pipeline for the estimator, the
    developer API and the testkit adapters): ``init_labels`` starts the
    single restart from this partition instead of ``init`` and returns the
    search's own partition (no final assignment, so the SSE never increases
    with ``max_iter``); ``hw_config``
    runs ``algorithm="hartigan-wong"`` with these developer switches instead
    of the preset (the result is the engine's own partition, resumed exactly
    only with ``finish="polish"``)."""
    n, d = X.shape
    k = int(n_clusters)
    algo = algorithm
    w = _validate_weights(sample_weight, n)
    weighted = w is not None and not np.all(w == 1.0)
    pos = _positive_samples(w, n, k)
    n_pos = n if pos is None else int(pos.sum())
    if algo not in ALGORITHMS:
        raise ValueError(f"algorithm must be one of {ALGORITHMS}; got {algorithm!r}")
    hw = algo in _hw.PRESETS
    if hw and weighted:
        raise ValueError(
            f"algorithm={algo!r} (Hartigan-Wong) does not support non-uniform sample weights; "
            "use 'sequential'."
        )
    if relocate and algo not in _FIXED_POINT:
        raise ValueError(
            f"relocate=True is not available for algorithm={algo!r} (supported: {_FIXED_POINT})"
        )
    if init_labels is not None:
        if pos is not None:
            raise ValueError("init_labels requires positive sample weights")
        init_labels = _check_partition(init_labels, n, k)
    threads = _threads.resolve(n_threads)
    params, cfg = _plan(algo, n_pos, d, k, threads, hw_config=hw_config, **search)
    if cfg is not None:
        explicit = None
        if not (isinstance(init, str) or callable(init) or init_labels is not None):
            explicit = init
        _hw.check_wrapper(
            cfg.errors, n_pos, k, None if explicit is None else np.asarray(explicit, np.float64)
        )
        risks = _hw.risks(cfg)
        if risks:
            who = _warn_name if hw_config is not None else f"{_warn_name}(algorithm={algo!r})"
            warnings.warn(
                _hw.risk_message(who, risks, X if pos is None else X[pos]),
                UserWarning,
                stacklevel=3,
            )
    n_init_r = 1 if init_labels is not None else _resolve_n_init(n_init, init, _warn_name)
    root = root_sequence(random_state)

    Xp = X if pos is None else np.ascontiguousarray(X[pos])  # positive-weight rows
    fit_phases = _Phases()  # of the whole fit (fit_info_["phases"]: + the selected restart's)
    with fit_phases.time("centring") if params["shifted"] else contextlib.nullcontext():
        Xs, mu, X_mean, restore = _centre(X, params["shifted"], copy_x, threads)
    in_place = restore and pos is None  # Xp is X, centred during the search
    restarts: list[dict[str, Any]] = []
    foreign = algo in _FOREIGN_SEMANTICS
    own_partition = foreign or hw_config is not None or init_labels is not None
    # restarts not yet compared: (restart, result, refilled, phases)
    pending: list[tuple[int, BackendResult, int, _Phases]] = []
    best: tuple[_Returned, BackendResult, int, _Phases] | None = None
    failure = _ClassifyFailure()  # the backend's hartigan_classify failed (warned once)

    def compare_pending() -> None:
        """Keep the restart with the lowest returned inertia (the first on
        ties): the inertia of ``labels_`` about ``cluster_centers_`` in the
        original coordinates (R's own value for the R / 1979 presets)."""
        nonlocal best
        for r, res, refilled, rec in pending:
            o = _returned(X, Xp, w, ww, pos, res, k, own_partition, threads, be, rows, foreign,
                          rec, failure)  # fmt: skip
            restarts[r]["inertia"] = o.inertia
            if best is None or o.inertia < best[0].inertia:
                best = (o, res, refilled, rec)
        pending.clear()

    try:
        Xw = Xs if pos is None else np.ascontiguousarray(Xs[pos])  # engine rows
        # the search's rows verify relabelled labels (restored in place: X itself)
        rows = (Xp, None, False) if in_place else (Xw, mu, bool(params["shifted"]))
        ww = None
        if weighted:
            assert w is not None
            ww = np.ascontiguousarray(w if pos is None else w[pos])
        with fit_phases.time("backend selection"):
            be, choice = choose_backend(
                backend,
                algorithm=algo,
                dtype=Xw.dtype,
                n_samples=Xw.shape[0],
                n_features=d,
                n_clusters=k,
                weighted=weighted,
            )
        if verbose:
            print(f"[hartigan] backend {choice['ran']!r} ({choice['reason']})")
        _log.info(
            "%s(algorithm=%r): backend %r (%s)", _warn_name, algo, choice["ran"],
            choice["reason"], extra={"backend_choice": choice},
        )  # fmt: skip
        opts = _resolved(algo, params, n_init_r, threads, be, n_pos, k)
        if _log.isEnabledFor(logging.DEBUG):
            seed = {"entropy": root.entropy, "spawn_key": tuple(root.spawn_key)}
            _log.debug(
                "%s(algorithm=%r): resolved options %s, random_state %s", _warn_name, algo,
                opts, seed, extra={"resolved_options": opts},
            )  # fmt: skip
        search_ctx = _Search(
            be=be,
            X=Xw,
            w=ww,
            k=k,
            params=params,
            mu=mu,
            threads=threads,
            exact_X=Xw if in_place else Xp,
            exact_w=ww,
            resume=algo in _FIXED_POINT if hw_config is None else cfg.finish == "polish",
            shifted=params["shifted"] and not in_place,
            classify_failure=failure,
        )
        for r in range(n_init_r):
            streams = Streams(root, r)
            rec = _Phases()
            with rec.time("init"):
                if init_labels is not None:
                    labels0, centers0, n_refilled = init_labels.copy(), None, 0
                else:
                    labels0, centers0, n_refilled = _init_labels(
                        Xw, ww, k, init, streams, threads, X_mean, Xp, mu,
                        hartigan_wong=hw, be=be, rec=rec,
                    )  # fmt: skip
            s = dataclasses.replace(
                search_ctx, streams=streams, callback=_progress(r) if verbose else None, phases=rec
            )
            res = _local_search(s, labels0, centers0 if hw else None, bool(relocate))
            if verbose:
                print(
                    f"[hartigan] init {r}: done ({res.info.get('stop_reason')}), "
                    f"inertia={res.inertia:.6g}, n_iter={res.n_iter}"
                )
            restarts.append({"inertia": None, "n_iter": int(res.n_iter)})  # see compare_pending
            pending.append((r, res, n_refilled, rec))
            if not restore:  # else X is centred in place until the loop ends
                compare_pending()
    finally:
        if restore:
            X += X_mean
    compare_pending()
    assert best is not None
    out, best, best_refilled, best_phases = best

    max_iter = params["max_iter"]
    r_msg = None
    if cfg is not None:
        if cfg.errors == "r" and k == 1:
            _hw.r_k1_info(best.info)  # R runs MacQueen for k = 1
        r_msg = _hw.runtime_warning(best.info, max_iter, int(params["qtran_cap"]))
    if r_msg is not None:
        warnings.warn(r_msg, ConvergenceWarning, stacklevel=3)
    elif not best.converged and algo != "smartigan":
        warnings.warn(
            f"{_warn_name} ({algo}) did not converge: stopped because of "
            f"'{best.info.get('stop_reason')}' after {best.n_iter} iterations. Consider "
            "increasing max_iter.",
            ConvergenceWarning,
            stacklevel=3,
        )
    info = dict(best.info)
    for key in ("n_init", "n_threads", "order", "engine", "hogwild_engine", "finish", "variant"):
        info[key] = opts[key]
    info["n_refilled"] = best_refilled
    info["n_relabelled"] = out.n_relabelled
    info["search_stable"] = bool(best.hartigan_stable)
    info["final_check"] = out.check if out.check is not None else _search_check(info)
    if out.withinss is not None and cfg is not None and params["shifted"] and "withinss" in info:
        # R's fields, in the original coordinates (of the returned partition)
        info["withinss"] = [float(v) for v in out.withinss]
        from hartigan_wong.engine import long_double_sum  # R's tot.withinss sum

        info["tot_withinss"] = float(long_double_sum(np.ascontiguousarray(out.withinss)))
    info["restarts"] = restarts
    info["random_state"] = {"entropy": root.entropy, "spawn_key": tuple(root.spawn_key)}
    for key in ("center", "tie_tol", "max_iter", "patience", "batch_size"):
        info[key] = opts[key]
    info["backend_choice"] = choice
    info["backend_classify_error"] = failure.message
    info["versions"] = _versions()
    if cfg is not None:
        tie_tol = search.get("tie_tol", "auto")
        preset = None if hw_config is not None else _hw.PRESETS[algo].id
        info["hartigan_wong"] = dict(_hw.describe(cfg, n_pos, d, tie_tol), preset=preset)
    info["phases"] = fit_phases.records() + best_phases.records()
    info["summary"] = _summary(algo, be, info, int(best.n_iter), out.stable)
    return _FitResult(
        centers=out.centers,
        labels=out.labels,
        inertia=out.inertia,
        n_iter=int(best.n_iter),
        converged=bool(best.converged),
        hartigan_stable=out.stable,
        algorithm=algo,
        backend=be.name,
        info=info,
    )


def _search_check(info: dict[str, Any]) -> dict[str, Any]:
    """``fit_info_["final_check"]`` when ``hartigan_stable_`` is the search's
    certificate: the classification of the search's result, complete unless
    certain violations made the exact check of its undecided points
    unnecessary."""
    n_und = int(info.get("n_undecided", 0))
    return {
        "by": "search",
        "n_undecided": n_und,
        "n_violations": int(info.get("n_violations", 0)),
        "complete": n_und == int(info.get("n_exact_checked", 0)) or n_und == 0,
    }


def _resolved(
    algo: str, params: dict[str, Any], n_init: int, threads: int, be: Any, n_pos: int, k: int
) -> dict[str, Any]:
    """The options a fit resolved (``"auto"`` values and defaults): in
    ``fit_info_`` and the DEBUG record of the ``"hartigan"`` logger."""
    out: dict[str, Any] = {
        "n_init": n_init,
        "n_threads": threads,
        "order": params["order"],
        "engine": params["engine"],
        "hogwild_engine": params["hogwild_engine"] if algo == "hogwild" else None,
        "finish": params["finish"],
        "variant": getattr(be, "variant", None),
        "center": bool(params["shifted"]),
        "tie_tol": float(params["tie_tol"]),
        "max_iter": int(params["max_iter"]),
        "patience": None,  # hogwild only
        "batch_size": None,
    }
    if algo == "hogwild":
        try:
            B, patience, _, _ = _dispatch.builtin_core.hogwild_schedule(
                n_pos, k, params["batch_fraction"], params["patience"], params["stall_fraction"]
            )
        except OverflowError:  # beyond the C int range: the search rejects it (ValueError)
            return out
        out["patience"], out["batch_size"] = int(patience), int(B)
    return out


def _seconds(t: float) -> str:
    return f"{t:.3g} s"


def _summary(algo: str, be: Any, info: dict[str, Any], n_iter: int, stable: bool) -> str:
    """``fit_info_["summary"]``: one line for people saying what ran
    (informational; the format may change)."""
    gpu = info.get("gpu")
    cpu = isinstance(be, CPUBackend)
    details = []
    if isinstance(gpu, dict):
        details.append(
            f"{gpu.get('device')}; {gpu.get('kernels')} kernels, {gpu.get('precision')} screen, "
            f"{gpu.get('placement')} {gpu.get('storage')} rows"
        )
    elif cpu:
        where = [str(info.get("variant") or "").removeprefix("_core_")]
        if algo == "hogwild":
            where.append(f"{info.get('hogwild_engine')} engine")
        elif algo == "sequential":
            where.append(f"{info.get('engine')} engine")
        nt = int(info.get("n_threads", 1))
        where.append(f"{nt} thread{'s' if nt != 1 else ''}")
        details.append(", ".join(w for w in where if w))
    choice = info.get("backend_choice") or {}
    if choice.get("requested") == "auto":
        passed = []
        for c in choice.get("considered", []):
            if c["name"] == be.name:
                break
            passed.append(f"{c['name']}: {c['note']}")
        details.append("backend='auto'" + (" passed over " + "; ".join(passed) if passed else ""))
    head = f"{algo} on {be.name}" + (f" ({'; '.join(details)})" if details else "")
    unit = "iterations"
    if algo == "hogwild" and not info.get("n_polish") and not info.get("relocation"):
        unit = "passes"
    text = f"{head}; {n_iter} {unit}, {info.get('stop_reason')}, "
    text += "verified fixed point" if stable else "not a fixed point"
    if info.get("n_relabelled"):
        text += f", {info['n_relabelled']} samples relabelled by the final assignment"
    if not cpu:  # what of a fit on another backend ran on the CPU, and how long
        on_cpu: dict[str, float] = {}
        for p in info.get("phases", []):
            if p["device"] == "cpu":
                on_cpu[p["phase"]] = on_cpu.get(p["phase"], 0.0) + p["time_s"]
        top = sorted(on_cpu.items(), key=lambda kv: -kv[1])
        if top:
            text += "; CPU phases: " + ", ".join(f"{n} {_seconds(t)}" for n, t in top[:3])
            if len(top) > 3:
                text += f" (+{len(top) - 3} more, {_seconds(sum(t for _, t in top[3:]))})"
    return text


def _check_common_params(est: Any) -> None:
    def _int(name: str, lo: int, allow_none: bool = False) -> None:
        v = getattr(est, name)
        if v is None and allow_none:
            return
        if not isinstance(v, numbers.Integral) or isinstance(v, bool) or v < lo:
            raise ValueError(f"{name} must be an integer >= {lo}; got {v!r}")

    _int("n_clusters", 1)
    if est.max_iter != "auto":
        _int("max_iter", 1)
    if est.n_init != "auto":
        _int("n_init", 1)
    _int("smartigan_sweeps", 1)
    _int("patience", 1, allow_none=True)
    if est.algorithm not in ALGORITHMS:
        raise ValueError(f"algorithm must be one of {ALGORITHMS}; got {est.algorithm!r}")
    if est.order is not None and est.order not in ORDERS:
        raise ValueError(f"order must be None or one of {ORDERS}; got {est.order!r}")
    if est.engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}; got {est.engine!r}")
    if est.hogwild_engine not in HOGWILD_ENGINES:
        raise ValueError(
            f"hogwild_engine must be one of {HOGWILD_ENGINES}; got {est.hogwild_engine!r}"
        )
    if est.finish not in FINISHES:
        raise ValueError(f"finish must be one of {FINISHES}; got {est.finish!r}")
    if not isinstance(est.relocate, (bool, np.bool_)):
        raise ValueError(f"relocate must be a bool; got {est.relocate!r}")
    if not (isinstance(est.center, (bool, np.bool_)) or est.center == "auto"):
        raise ValueError(f"center must be 'auto' or a bool; got {est.center!r}")
    for name, lo, hi in (
        ("tol", 0.0, math.inf),
        ("tie_tol", 0.0, 1.0),
        ("stall_fraction", 0.0, 1.0),
    ):
        v = getattr(est, name)
        if name == "tie_tol" and v == "auto":
            continue
        if not isinstance(v, numbers.Real) or not (lo <= float(v) < hi):
            raise ValueError(f"{name} must be a float in [{lo}, {hi}); got {v!r}")
    bf = est.batch_fraction
    if not isinstance(bf, numbers.Real) or not (0.0 < float(bf) <= 1.0):
        raise ValueError(f"batch_fraction must be in (0, 1]; got {bf!r}")
    _check_init(est.init, est.n_clusters)


# ---------------------------------------------------------------------------
# Estimator
# ---------------------------------------------------------------------------
#: ``logging.getLogger("hartigan")``: an INFO record of each fit's backend
#: choice (``extra``: ``backend_choice``) and a DEBUG record of its resolved
#: options (``extra``: ``resolved_options``).
_log = logging.getLogger("hartigan")


class HartiganVersionWarning(UserWarning):
    """A pickled :class:`HartiganKMeans` is loaded with another version of
    ``hartigan`` than the one that saved it (or one that recorded no
    version).  The fitted attributes may not match the installed code;
    refitting with the installed version is the safe route.  (scikit-learn's
    ``InconsistentVersionWarning`` covers scikit-learn's own estimators
    only.)"""


def _version_mismatch(name: str, saved: Any, current: str) -> str:
    who = "a hartigan version that recorded none" if saved is None else f"hartigan {saved}"
    return (
        f"{name} was pickled with {who} and is loaded with hartigan {current}: its fitted "
        "attributes may not match this version's code. Refitting with hartigan "
        f"{current} is the safe route"
        + ("." if saved is None else f" (or load it with hartigan {saved}).")
    )


class HartiganKMeans(
    ClassNamePrefixFeaturesOutMixin, TransformerMixin, ClusterMixin, BaseEstimator
):
    """K-means clustering with Hartigan's single-point transfer method.

    Hartigan's method moves one point at a time to the cluster that most
    decreases the sum of squared errors (SSE), using the exact SSE change

    ``n_b/(n_b+1)·||x-c_b||² - n_a/(n_a-1)·||x-c_a||²``

    for a transfer of ``x`` from cluster ``a`` to ``b``.  Its fixed points are a
    subset of Lloyd's fixed points (Telgarsky & Vattani 2010); from the same
    start it often ends at a lower SSE than Lloyd/Elkan, but not always.

    Every algorithm follows a published reference; how this implementation
    differs from each (centring, float64 decisions with rigorous rounding
    bounds, the returned moments, exact certification and polish, stop rules)
    is listed in one table, ``docs/conventions.md`` ("References, deviations
    and numerical conventions").

    Parameters
    ----------
    n_clusters : int, default=8
        Number of clusters.
    algorithm : {"sequential", "hartigan-wong", "hartigan-wong-r", \
"hartigan-wong-1979", "hogwild", "smartigan", "smartigan*"}, default="sequential"
        Local-search algorithm (see the README's "which algorithm when"):

        * ``"sequential"`` - exact Hartigan: one point at a time, every
          transfer that lowers the SSE (best target), until no single
          transfer lowers it.  Ends at a Hartigan fixed point verified in
          exact arithmetic.  Its engines (``engine=``) make identical
          decisions.
        * ``"hartigan-wong"`` - Hartigan & Wong (1979): optimal-transfer passes
          over live clusters alternating with quick-transfer stages (unit
          weights only), made safe against rounding: a transfer is made only
          if it certainly lowers the exact SSE (rigorous rounding-error
          bound), R's quick-transfer step cap is kept as a safety net, cycles
          are detected, and a result that is not a verified Hartigan fixed
          point is finished by exact sequential passes.
        * ``"hartigan-wong-r"`` - R's results bit for bit from the same
          initial centres and the same ``iter.max`` (``max_iter="auto"``
          is R's default, 10; tested on R's fixtures and random problems):
          ``stats::kmeans(x, centers, iter.max, algorithm="Hartigan-Wong")``
          (labels, iteration count ``fit_info_["iter"]``, ``ifault``,
          warnings and R's errors for empty initial clusters, ``k = n`` and
          non-distinct initial centres; raw coordinates).  For
          interoperability; on near-duplicate points it can stop at R's step
          cap away from a fixed point, like R.
        * ``"hartigan-wong-1979"`` - the published algorithm (Applied
          Statistics 28, 1979; binary64 arithmetic): no step cap -- it can
          cycle on near-duplicate points, where a safety limit stops it (a
          ``UserWarning`` says so at ``fit``).  For reference/research.
        * ``"hogwild"`` - Hogwild Hartigan (Pfeffer, Silva-Sánchez, Chen &
          Lederman, arXiv:2612.24756); implementation ours.  Each pass
          evaluates a random fraction ``batch_fraction`` of the points in
          parallel against frozen centroids and applies all transfers at
          once (one random member of every cluster is held out); see
          ``finish``.  The SSE is not monotone across passes.
        * ``"smartigan"`` - Clément & Steinerberger's relaxed acceptance rule
          (arXiv:2604.21798)
          ``f(t) = 3/2 - t/(2 N)``; the final state need **not** be a Hartigan
          fixed point (see ``hartigan_stable_``).
        * ``"smartigan*"`` - Smartigan followed by an exact sequential polish.

        No other names or aliases are accepted.
    init : {"k-means++", "random", "random_partition"}, callable or array of \
shape (n_clusters, n_features), default="k-means++"
        Initialisation. ``"k-means++"`` is greedy k-means++ (``2 + log k`` local
        trials), ``"random"`` picks ``n_clusters`` samples,
        ``"random_partition"`` assigns samples to a balanced random partition.
        A callable is called as ``init(X, n_clusters, random_state)`` (a
        ``RandomState`` from the restart's init stream) and must return
        centers.  Clusters left empty by the initial centres (e.g. duplicate
        rows chosen as seeds, duplicate explicit centres) are refilled
        deterministically: each empty cluster receives the point with the
        largest weighted squared distance to its centre from the cluster
        with the largest SSE (ties broken by the seeded ``refill`` stream).
        Clusters never become empty afterwards.  Exceptions:
        ``"hartigan-wong-r"`` raises R's error, ``"hartigan-wong-1979"``
        raises (IFAULT 1).
    n_init : "auto" or int, default="auto"
        Number of restarts; the restart with the lowest returned inertia
        (the ``inertia_`` it would return, in the original coordinates; R's
        own value for ``"hartigan-wong-r"`` / ``"hartigan-wong-1979"``) is
        kept, the first one on ties.  ``fit_info_["restarts"]`` lists each
        restart's returned inertia and ``n_iter``.  ``"auto"`` means 1 for
        ``"k-means++"`` / explicit centers, 10 otherwise.
    max_iter : int or "auto", default="auto"
        Budget of iterations over all phases of one restart: exact epochs
        (``"sequential"``, polish phases), Hartigan-Wong iterations (R's
        ``iter.max``), hogwild passes, Smartigan sweeps; relocation rounds
        resume the search within the same budget.  ``"auto"`` means 10 for
        ``"hartigan-wong-r"`` (R's default ``iter.max``, so the preset
        matches a default R run) and 300 for every other algorithm;
        ``fit_info_["max_iter"]`` records the value used.  ``n_iter_ <= max_iter``
        always.  Hogwild's certificate checks (``fit_info_["n_certificates"]``)
        are not counted.
    tol : float, default=0.0
        Stop when the SSE decreases by at most ``tol`` times the SSE: over an
        exact epoch (``"sequential"``, the polish phases), or over the last
        ``patience`` hogwild passes (the sum of the transfers' SSE changes
        as decided against each pass-start state, compared with the SSE
        recomputed at the state's periodic recomputation plus the changes
        since; no extra sweep).  ``0`` means: iterate to an exact Hartigan
        fixed point.  See "Stopping rules" below.
    tie_tol : float or "auto", default="auto"
        Extra *relative* margin of the transfer test.  A transfer is always
        made only if it certainly lowers the exact SSE: the computed gain
        must exceed a rigorous bound on its own rounding error (DESIGN.md
        §3.1).  This never blocks an improvement above rounding level, for
        any offset or scale of the data, and rounding-level "gains" (exact
        duplicates split across clusters) cannot cause cycles.  With
        ``tie_tol > 0`` a transfer must moreover satisfy
        ``cost_upper < (1 - tie_tol) * removal_lower``.  ``"auto"`` = ``0``.
        The fixed-point verification (``hartigan_stable_``) is exact and does
        not use ``tie_tol``.  ``"hartigan-wong-r"`` and
        ``"hartigan-wong-1979"`` use the published strict tests (``tie_tol``
        is ignored).
    order : {None, "index", "permutation", "reshuffle"}, default=None
        Point-visiting order of every epoch/pass: ``"index"`` = data order
        every time (the papers' pseudocode), ``"permutation"`` = one random
        permutation reused every time, ``"reshuffle"`` = a fresh random
        permutation every time.  ``None`` = ``"reshuffle"``, except
        ``"index"`` for the ``"hartigan-wong*"`` algorithms (the published
        algorithm).  Semantics per algorithm: ``"sequential"`` -- every epoch;
        ``"hartigan-wong*"`` -- both stages (``"permutation"`` is identical to
        running on permuted rows; ``"reshuffle"`` re-permutes before every
        optimal-transfer pass, makes every cluster live and needs a whole
        pass without transfers to converge -- both are extensions);
        ``"smartigan"`` -- every sweep (the paper reshuffles);
        ``"hogwild"`` -- its mini-batches are always uniformly random, so
        ``order`` only affects ``finish="polish"``; exact polish phases of
        ``"smartigan*"`` / ``"hartigan-wong"`` follow ``order``.
    relocate : bool, default=False
        Split/merge relocation after each verified fixed point: remove a
        cluster and split another one (2-means) whenever the exactly
        recomputed SSE decreases, then resume the local search; repeats until
        no such pair exists (at most 50 rounds, within ``max_iter``).  Repairs
        seeding errors (two centres in one cluster, one centre covering two);
        does not help with diffuse poor optima.  The result is still a
        verified Hartigan fixed point (unless the ``max_iter`` budget runs out
        during a resumed search: then ``converged_=False``) and its SSE is
        never higher than without relocation from the same start.  With
        ``tol > 0`` relocation also starts from ``tol`` stops.  Available for
        ``"sequential"``, ``"hartigan-wong"``, ``"hogwild"``,
        ``"smartigan*"``.  Rounds are reported in ``fit_info_["relocation"]``.
    verbose : int, default=0
        Print the backend choice at the start of ``fit``, then per-iteration
        progress.  Independently of ``verbose``, every fit logs to
        ``logging.getLogger("hartigan")``: an INFO record of the backend
        choice (the record's ``backend_choice`` attribute holds
        ``fit_info_["backend_choice"]``) and a DEBUG record of the resolved
        options (``resolved_options``: ``n_init``, ``n_threads``,
        ``order``, ``engine``, ``hogwild_engine``, ``finish``, ``variant``,
        ``center``, ``tie_tol``, ``patience``, ``batch_size``) and the root
        seed; silent unless the application configures logging.
    random_state : int, RandomState instance or None, default=None
        The only source of randomness.  It seeds a
        ``numpy.random.SeedSequence`` whose independent child streams serve
        each restart and purpose (init, visiting orders, hogwild batches,
        Smartigan, relocation, refill), so changing one option (e.g.
        ``order``) never changes the draws of another (e.g. the initial
        centres), and results never depend on ``n_threads``.
    copy_x : bool, default=True
        With centring, float64 data are centred in a copy (as much memory
        again as ``X``).  ``copy_x=False`` (and ``X`` writeable) centres
        ``X`` in place during the fit, with a ``UserWarning``, and restores
        it afterwards: the restored values can differ from the original ones
        by rounding (``(x - m) + m``), and values merged by the centring
        (see ``center``) stay merged.  The returned moments and
        ``hartigan_stable_`` are then computed from the restored ``X``.
        float32 data are never copied or modified (the centring is applied
        on the fly in float64), nor is uncentred data.
    n_threads : int or None, default=None
        Number of threads (``None``: all available cores or the environment
        variable ``HARTIGAN_NUM_THREADS``; negative values follow joblib's
        convention).  Results do not depend on this value.
    batch_fraction : float, default=0.75
        Mini-batch fraction ``p`` of ``"hogwild"``: each pass evaluates
        ``B = min(ceil(p * n_samples), n_samples - n_clusters)`` points
        (the paper's rule; 0.75 is the value of its experiments).  Larger
        ``p`` moves more points simultaneously (fewer passes, more
        oscillation near the end); smaller ``p`` approaches sequential
        Hartigan.
    patience : int or None, default=None
        Number of consecutive passes without transfers after which hogwild
        finishes (``None``: the paper's rule ``ceil(1/p²)`` if ``p > 0.33``,
        else 10); also the window of hogwild's ``tol`` rule.  Affects run
        time only when ``finish="certify"``.
    stall_fraction : float, default=0.0
        Opt-in stagnation exit of hogwild (not one of the paper's rules): the
        passes end after ``max(patience, 3)`` consecutive passes with at
        most ``floor(stall_fraction * n_samples)`` transfers, and exact
        sequential epochs finish the run (``fit_info_["hogwild_stalled"]``).
        At large ``n`` a handful of points can keep moving for many passes
        and the zero-move patience rule is rarely met; ``1e-5`` is a good
        value there.  ``0``: off.
    finish : {"auto", "certify", "polish"}, default="auto"
        How ``"hogwild"`` and ``"hartigan-wong"`` finish.  ``"certify"``:
        hogwild follows the paper's certificate loop (an exact check of every
        point; if some point can still improve, the movers are *not* applied
        and passes resume); Hartigan-Wong returns its own result
        (``hartigan_stable_`` reports the verification).  ``"polish"``:
        hogwild ends with exact sequential epochs (the first one is the exact
        certificate); Hartigan-Wong results that are not a verified fixed
        point (possible after the quick-transfer cap) are finished by exact
        epochs.  ``"auto"``: ``"polish"`` for ``"hartigan-wong"``,
        ``"certify"`` otherwise.  Both use the remaining ``max_iter`` budget.
    smartigan_sweeps : int, default=20
        ``N_iter`` of Smartigan's acceptance schedule.
    center : "auto" or bool, default="auto"
        Run the local search on centred coordinates ``fl(x - mean)`` (column
        means; see ``copy_x``).  Centring
        makes the search translation invariant and improves the accuracy of
        ``x - c``; it changes rounding only.  The returned moments
        (``cluster_centers_``, ``inertia_``, ``score``) and
        ``hartigan_stable_`` are always computed from the original ``X``.
        A ``UserWarning`` says when centring merges distinct values of a
        column (values far below the column mean, e.g. 0, 1, 2, 3 next to
        1e20).  ``"auto"``: centring, except for ``"hartigan-wong-r"`` and
        ``"hartigan-wong-1979"`` (raw coordinates, as R and the published
        program), where
        ``center=True`` is an error (``"hartigan-wong"`` centres).
    engine : {"auto", "batched", "pointwise"}, default="auto"
        Expert option: the engine of the exact sequential search (algorithm
        ``"sequential"`` and every exact polish phase).  ``"batched"``
        evaluates blocks of points in parallel and certifies each sequential
        decision with triangle-inequality bounds (after Raff & Slawinski, NeurIPS 2026);
        ``"pointwise"`` evaluates one point at a time with live sets and
        Hamerly-type bounds.  Both make identical decisions (same labels,
        same iterations); only speed differs.  ``"auto"``: ``"batched"``
        with more than one thread, ``"pointwise"`` with one (where both
        run the same code); the batched engine falls back to pointwise for
        the rest of an epoch when its worker threads get less than half
        their share of the work (a machine shared with other processes).
    hogwild_engine : {"direct", "gemm", "auto"}, default="direct"
        Expert option: how ``algorithm="hogwild"`` evaluates the points of
        its passes and certificates on the CPU backend.  ``"direct"``
        computes every distance it needs directly (with the live sets and
        bounds of the exact search).  ``"gemm"`` screens the points that
        need a full evaluation in blocks with one BLAS matrix product
        (SciPy's BLAS; float32, then float64 for the rows that float32
        cannot settle) and a rigorous bound on its rounding error, and
        computes directly only the distances to the clusters that the bound
        cannot exclude.  Both make identical decisions (same draws,
        transfers, labels, iterations and returned values); only speed
        differs.  In our measurements ``"gemm"`` was 1.05-12x faster with
        32 or more clusters (0.96x with 2 features) and up to 1.2x slower
        with 16 or fewer (2.5x on millisecond problems; README, "Hogwild
        engines").  BLAS runs on one thread inside each of the
        ``n_threads`` workers (threadpoolctl): while a gemm fit runs, BLAS
        is single-threaded process-wide (as in scikit-learn's ``KMeans``).
        ``"auto"``: ``"gemm"`` if ``n_clusters >= 32``, else ``"direct"``
        -- a fixed rule on the shape of the problem.
        ``fit_info_["hogwild_engine"]`` reports the engine that ran
        (``None`` for the other algorithms).  Other backends (``"cuda"``)
        ignore it.
    backend : str, default="cpu"
        Compute backend (see :mod:`hartigan.backends`).  ``"cpu"`` runs on
        the compiled CPU core, always, whatever else is installed.  The name
        of a backend registered by another distribution runs on that backend
        (``"cuda"`` from ``hartigan-gpu``: the GPU).  ``"auto"`` (opt-in)
        runs on the CPU unless a registered backend supports the problem and
        does not decline it (its ``prefers``); the highest priority wins.
        With ``hartigan-gpu`` that moves ``algorithm="hogwild"`` on
        float32/float64 data to the GPU when a CUDA device is available and
        ``n * n_clusters * n_features >= 2**33`` (``n``: the samples with
        positive weight; the GPU backend's ``min_work``).  Without
        ``hartigan-gpu``, PyTorch or a CUDA device, or for another
        algorithm or a smaller problem, ``"auto"`` runs on the CPU without
        a warning: ``fit_info_["backend_choice"]`` says what was requested,
        what ran and why (with ``verbose >= 1`` also printed at the start
        of ``fit``).  The results are
        identical on every backend, bit for bit (same draws, decisions,
        partition and returned values); only speed, memory and the
        ``fit_info_["gpu"]`` diagnostics differ.  ``backend_`` reports the
        backend that ran.  Parts of a fit always run on the CPU (seeding,
        the exact checks and resumption; see ``fit_info_["phases"]``), and
        so do :meth:`predict`, :meth:`transform` and :meth:`score`.

    Attributes
    ----------
    cluster_centers_ : ndarray of shape (n_clusters, n_features)
        Means of the algorithm's final partition, computed from the original
        ``X`` (compensated float64 sums), in the dtype of the training data
        (float64 for integer input).  ``hartigan-wong-r`` /
        ``hartigan-wong-1979``: the reproduced program's centres, bit for bit.
    labels_ : ndarray of shape (n_samples,), dtype int32
        Cluster of every training sample.  At a verified Hartigan fixed
        point (``hartigan_stable_``) this is the algorithm's partition, which
        is Lloyd-stable, so ``labels_ == predict(X)`` except for samples at a
        rounding-level tie between (near-)identical centres (e.g. duplicate
        points split across clusters), where the partition is kept so that
        no cluster is empty.  After a stop at a non-fixed point (``max_iter``,
        ``tol``, plain Smartigan) scikit-learn's final assignment step is
        applied with :meth:`predict`'s kernel: every sample whose centre is
        not the nearest one moves to the nearest
        (``fit_info_["n_relabelled"]``), so ``labels_ == predict(X)`` (exact
        distance ties keep the partition); as in scikit-learn, a cluster can
        then lose all its members.
        Exception: ``"hartigan-wong-r"`` / ``"hartigan-wong-1979"`` return the
        algorithm's partition (R's ``cluster``), which may differ from
        ``predict(X)`` when the run did not converge.
    inertia_ : float
        Weighted sum of squared distances of the samples to their centre
        ``cluster_centers_[labels_]`` (original ``X``, float64);
        ``hartigan-wong-r`` / ``hartigan-wong-1979``: the program's own SSE.
    n_iter_ : int
        Iterations used (all phases and relocation rounds of the selected
        restart); ``<= max_iter``.
    converged_ : bool
        Whether the stopping rule was met (``False`` when ``max_iter`` or the
        Hartigan-Wong quick-transfer cap was hit).  For plain Smartigan equals
        ``fit_info_["search_stable"]``.
    hartigan_stable_ : bool
        Whether ``labels_`` (of the positive-weight samples) is a Hartigan
        fixed point of the training data: no single-point transfer strictly
        lowers the SSE of that partition, decided *exactly* (rigorous
        floating-point classification, with the undecided rounding-level
        cases settled in rational arithmetic on the original ``X``;
        ``fit_info_["n_exact_checked"]``).  Implies Lloyd stability.  This is
        the search's own certificate (``fit_info_["search_stable"]``) unless
        the final assignment step changed labels; then ``labels_`` is
        verified separately (in chunks, stopping at the first violation:
        ``fit_info_["final_check"]``) and ``cluster_centers_`` (the means of
        the algorithm's partition) are not its means.
    algorithm_ : str
        The algorithm used.
    backend_ : str
        The backend that ran the search: ``"cpu"`` or a registered backend's
        name (e.g. ``"cuda"``); see ``backend``.
    fit_info_ : dict
        Diagnostics of the selected run (stop reason, per-iteration transfers
        and SSE, certificate statistics, ISA variant, threads, refill and
        relocation records, the root seed).  For the ``"hartigan-wong*"``
        algorithms also R's fields ``ifault`` (0 converged, 2 ``max_iter``
        reached, 3 ``k`` is 1 or ``n_samples`` (trivial partition), 4
        quick-transfer cap; package extensions: 5 safety stop of a
        quick-transfer stage after ``min(2**31 - 1, 1000 n)`` steps, reached
        only without a step cap or with a larger one, 6 cycle detected), ``iter`` (R's convention:
        ``max_iter + 1`` on fault 2), ``withinss``, ``tot_withinss`` (of the
        Hartigan-Wong result, before any polish; with centring, of the
        returned partition in the original coordinates) and the frozen preset
        (``fit_info_["hartigan_wong"]``).  ``fit_info_["search_stable"]``: the
        certificate of the algorithm's partition (see ``hartigan_stable_``).
        ``fit_info_["final_check"]``: the check behind ``hartigan_stable_``, a
        dict: ``by`` (``"search"``: the search's certificate, its
        classification's counts; ``"cpu"``: the check of relabelled
        ``labels_`` on the compiled core, or the backend's device, e.g.
        ``"cuda"``, when the backend classified them; ``None``: a cluster
        of ``labels_`` is empty), ``n_undecided`` (samples settled in exact arithmetic),
        ``n_violations`` and ``complete``.  The check of relabelled labels
        takes chunks of 2**16 samples (the relabelled ones first, then index
        order) and stops after the first chunk with a violation, so when
        ``complete`` is ``False``, ``n_violations`` is a lower bound
        (``hartigan_violations(X, labels_)`` gives the full mask); the same
        for every thread count and backend.
        What ran (docs/what-runs-where.md): ``"backend_choice"`` (a dict:
        ``requested``, ``ran``, ``reason`` and, for ``backend="auto"``,
        ``considered``: each registered backend's ``name``, ``priority``,
        ``supports``, ``prefers`` and ``note``); ``"backend_classify_error"``
        (``None``, or the warning issued when the backend's optional
        classification failed and the CPU core classified instead, for the
        rest of the fit); ``"versions"`` (``hartigan``,
        ``hartigan-wong``, ``numpy``, ``scipy``, ``scikit-learn``,
        ``python``); the resolved options ``"n_init"``, ``"order"``,
        ``"finish"``, ``"engine"``, ``"hogwild_engine"``, ``"center"``,
        ``"tie_tol"``, ``"max_iter"``, and for hogwild ``"patience"`` and ``"batch_size"``
        (``None`` otherwise); ``"phases"``: the wall time of the fit's parts
        (centring, backend selection and every part of the selected
        restart: ``"init"``, ``"search"``, ``"exact check"``, ``"exact
        resumption"``, ``"relocation"``, ``"moments"``, ``"final
        assignment"``, ...), a list of dicts ``phase``, ``device``
        (``"cpu"``: the compiled CPU core; e.g. ``"cuda"``), ``time_s`` and
        ``calls``; ``"summary"``: one line for people (informational; its
        format may change).  GPU fits add ``"gpu"`` (``hartigan-gpu``:
        device, kernels, precision, placement, storage, versions, ...).
    n_features_in_ : int
    feature_names_in_ : ndarray of shape (n_features_in_,)

    Notes
    -----
    Precision: all distances, sums, decisions and the inertia are computed in
    float64, also for float32 input; float32 data are used as stored (no
    float64 copy: the centring offset is applied on the fly), and give a
    bit-identical partition of the positive-weight samples to the same
    values in float64.  Samples labelled
    with :meth:`predict`'s kernel (zero weights; the final assignment step
    after a stop at a non-fixed point) use the returned centres, which have
    the input dtype, so ``labels_ == predict(X)`` holds but those labels can
    differ between float32 and float64 input.

    Stopping rules (``fit_info_["stop_reason"]``, and ``converged_``):

    =================================  ==========  ===========================
    stop_reason                        converged_  rule
    =================================  ==========  ===========================
    ``"converged"``                    True        an exact epoch without
                                                   transfers: a verified fixed
                                                   point (``"sequential"``,
                                                   polish phases,
                                                   ``"smartigan*"``,
                                                   Hartigan-Wong)
    ``"certified"``                    True        hogwild: ``patience``
                                                   passes without transfers,
                                                   then no point can improve
    ``"tol"``                          True        ``tol``: an exact epoch, or
                                                   the last ``patience``
                                                   hogwild passes, lowered the
                                                   SSE by at most ``tol``
                                                   times the SSE
    ``"max_iter"``                     False       the ``max_iter`` budget ran
                                                   out
    ``"max_iter_at_fixed_point"``      True        the budget ran out at a
                                                   verified fixed point (not
                                                   for Hartigan-Wong)
    ``"no_transfers"``                 see rule    Smartigan: a sweep without
                                                   transfers (``converged_`` =
                                                   ``search_stable``)
    ``"schedule_complete"``            see rule    Smartigan: the acceptance
                                                   schedule ended
    ``"quick_transfer_cap"``           False       Hartigan-Wong: R's ifault 4
    ``"quick_transfer_safety_limit"``  False       Hartigan-Wong: ifault 5
                                                   ([HW-17])
    ``"cycle"``                        False       Hartigan-Wong: cycle
                                                   detection (extension)
    ``"interrupted"``                  False       the ``verbose`` callback
                                                   raised
    =================================  ==========  ===========================

    A phase that hands over to exact epochs (``finish="polish"``, hogwild's
    opt-in stagnation exit ``stall_fraction``, the exact resumption after a
    rounding-level violation) reports the reason of those epochs.  No rule
    depends on the size of the data unless asked for.

    Examples
    --------
    >>> import numpy as np
    >>> from hartigan import HartiganKMeans
    >>> X = np.array([[1, 2], [1, 4], [1, 0], [10, 2], [10, 4], [10, 0]])
    >>> km = HartiganKMeans(n_clusters=2, random_state=0).fit(X)
    >>> sorted(np.bincount(km.labels_).tolist())
    [3, 3]
    """

    def __init__(
        self,
        n_clusters: int = 8,
        *,
        algorithm: AlgorithmName | str = "sequential",
        init: str | Callable[..., Any] | np.ndarray = "k-means++",
        n_init: int | Literal["auto"] = "auto",
        max_iter: int | Literal["auto"] = "auto",
        tol: float = 0.0,
        tie_tol: float | Literal["auto"] = "auto",
        order: Literal["index", "permutation", "reshuffle"] | None = None,
        relocate: bool = False,
        verbose: int = 0,
        random_state: int | np.random.RandomState | None = None,
        copy_x: bool = True,
        n_threads: int | None = None,
        batch_fraction: float = 0.75,
        patience: int | None = None,
        stall_fraction: float = 0.0,
        finish: Literal["auto", "certify", "polish"] = "auto",
        smartigan_sweeps: int = 20,
        center: bool | Literal["auto"] = "auto",
        engine: Literal["auto", "batched", "pointwise"] = "auto",
        hogwild_engine: Literal["direct", "gemm", "auto"] = "direct",
        backend: str = "cpu",
    ) -> None:
        self.n_clusters = n_clusters
        self.algorithm = algorithm
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.tie_tol = tie_tol
        self.order = order
        self.relocate = relocate
        self.verbose = verbose
        self.random_state = random_state
        self.copy_x = copy_x
        self.n_threads = n_threads
        self.batch_fraction = batch_fraction
        self.patience = patience
        self.stall_fraction = stall_fraction
        self.finish = finish
        self.smartigan_sweeps = smartigan_sweeps
        self.center = center
        self.engine = engine
        self.hogwild_engine = hogwild_engine
        self.backend = backend

    # -- pickling ---------------------------------------------------------------
    def __getstate__(self) -> dict[str, Any]:
        """scikit-learn's state and the ``hartigan`` version that saves it
        (checked by :meth:`__setstate__`)."""
        state = dict(super().__getstate__())  # a copy: it can be self.__dict__ itself
        state["_hartigan_version"] = _version.__version__
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore a pickled estimator; :class:`HartiganVersionWarning` if it
        was saved by another ``hartigan`` version."""
        state = dict(state)
        saved = state.pop("_hartigan_version", None)
        if saved != _version.__version__:
            warnings.warn(
                _version_mismatch(type(self).__name__, saved, _version.__version__),
                HartiganVersionWarning,
                stacklevel=2,
            )
        super().__setstate__(state)

    # -- validation helpers ---------------------------------------------------
    def _validate(self, X: Any, *, reset: bool, copy: bool = False) -> np.ndarray:
        kw: dict[str, Any] = dict(
            accept_sparse=False, dtype=_DTYPES, order="C", copy=copy, reset=reset
        )
        if _sk_validate_data is not None:
            return _sk_validate_data(self, X, **kw)
        return self._validate_data(X, **kw)  # pragma: no cover

    def __sklearn_tags__(self):  # type: ignore[no-untyped-def,unused-ignore]
        tags = super().__sklearn_tags__()
        tags.transformer_tags.preserves_dtype = ["float64", "float32"]
        return tags

    def _more_tags(self) -> dict[str, Any]:  # pragma: no cover - scikit-learn < 1.6
        # Like sklearn's KMeans: with shuffled rows, index-based seeding picks
        # other points, so "zero weight == removed sample" holds only up to
        # the seeding (the clustering of the same rows is identical).
        xfail = {
            "check_sample_weights_invariance": (
                "zero sample_weight is not equivalent to removing samples after shuffling"
            )
        }
        if self.algorithm in _hw.PRESETS:
            reason = "hartigan-wong supports unit sample weights only."
            xfail["check_sample_weights_list"] = reason
            xfail["check_sample_weights_not_overwritten"] = reason
        return {"preserves_dtype": [np.float64, np.float32], "_xfail_checks": xfail}

    # -- API --------------------------------------------------------------------
    def fit(self, X: Any, y: Any = None, sample_weight: Any = None) -> HartiganKMeans:
        """Compute the clustering.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.  float32 data are used as stored (no float64
            copy); all arithmetic is float64.  Integer / boolean input is
            converted to float64.  Sparse input is not supported.
        y : Ignored
        sample_weight : array-like of shape (n_samples,) or None
            Non-negative weights. Zero-weight samples do not influence the
            clustering and are labelled by their nearest center.
        """
        _check_common_params(self)
        X = self._validate(X, reset=True)
        return self._set_fitted(_fit(X, sample_weight=sample_weight, **self._fit_params()))

    def _fit_params(self) -> dict[str, Any]:
        """The keyword arguments of :func:`_fit` (without ``sample_weight``)."""
        return dict(
            n_clusters=self.n_clusters,
            algorithm=self.algorithm,
            init=self.init,
            n_init=self.n_init,
            max_iter=self.max_iter,
            tol=self.tol,
            tie_tol=self.tie_tol,
            order=self.order,
            relocate=bool(self.relocate),
            random_state=self.random_state,
            n_threads=self.n_threads,
            copy_x=self.copy_x,
            batch_fraction=self.batch_fraction,
            patience=self.patience,
            stall_fraction=self.stall_fraction,
            finish=self.finish,
            smartigan_sweeps=self.smartigan_sweeps,
            center=self.center,
            engine=self.engine,
            hogwild_engine=self.hogwild_engine,
            verbose=self.verbose,
            backend=self.backend,
            _warn_name=type(self).__name__,
        )

    def _set_fitted(self, res: _FitResult) -> HartiganKMeans:
        self.cluster_centers_ = res.centers
        self.labels_ = res.labels
        self.inertia_ = res.inertia
        self.n_iter_ = res.n_iter
        self.converged_ = res.converged
        self.hartigan_stable_ = res.hartigan_stable
        self.algorithm_ = res.algorithm
        self.backend_ = res.backend
        self.fit_info_ = res.info
        self._n_features_out = self.cluster_centers_.shape[0]
        return self

    def fit_predict(self, X: Any, y: Any = None, sample_weight: Any = None) -> np.ndarray:
        """Fit and return ``labels_``."""
        return self.fit(X, sample_weight=sample_weight).labels_

    def _centers64(self) -> np.ndarray:
        return np.ascontiguousarray(self.cluster_centers_, dtype=np.float64)

    def predict(self, X: Any) -> np.ndarray:
        """Index of the nearest cluster center for each sample (lowest index on
        exact ties).  Computed on the CPU (the compiled core), whatever the
        backend of the fit."""
        check_is_fitted(self)
        X = _as_core_array(self._validate(X, reset=False))
        labels, _, _ = _dispatch.core.assign_nearest(
            X, self._centers64(), _threads.resolve(self.n_threads), False
        )
        return np.asarray(labels, dtype=np.int32)

    def transform(self, X: Any) -> np.ndarray:
        """Euclidean distances to the cluster centers, shape (n_samples,
        n_clusters).  Computed on the CPU (the compiled core), whatever the
        backend of the fit."""
        check_is_fitted(self)
        X = _as_core_array(self._validate(X, reset=False))
        D = _dispatch.core.pairwise_sqdist(X, self._centers64(), _threads.resolve(self.n_threads))
        return np.sqrt(np.asarray(D)).astype(X.dtype, copy=False)

    def fit_transform(self, X: Any, y: Any = None, sample_weight: Any = None) -> np.ndarray:
        """Fit and return the distances to the cluster centers."""
        return self.fit(X, sample_weight=sample_weight).transform(X)

    def score(self, X: Any, y: Any = None, sample_weight: Any = None) -> float:
        """Opposite of the (weighted) SSE of ``X`` w.r.t. the nearest centers.
        Computed on the CPU (the compiled core), whatever the backend of the
        fit."""
        check_is_fitted(self)
        X = _as_core_array(self._validate(X, reset=False))
        w = _validate_weights(sample_weight, X.shape[0])
        _, md, _ = _dispatch.core.assign_nearest(
            X, self._centers64(), _threads.resolve(self.n_threads), False
        )
        md = np.asarray(md)
        return -float(md.sum() if w is None else np.dot(w, md))


# ---------------------------------------------------------------------------
# Functional API
# ---------------------------------------------------------------------------
def hartigan_kmeans(
    X: Any,
    n_clusters: int,
    *,
    sample_weight: Any = None,
    return_n_iter: bool = False,
    **kwargs: Any,
) -> tuple[Any, ...]:
    """Functional interface: Hartigan k-means clustering.

    Accepts the same keyword arguments as :class:`HartiganKMeans`.

    Returns
    -------
    centers : ndarray of shape (n_clusters, n_features)
    labels : ndarray of shape (n_samples,)
    inertia : float
    n_iter : int
        Only if ``return_n_iter`` is True.
    """
    est = HartiganKMeans(n_clusters=n_clusters, **kwargs).fit(X, sample_weight=sample_weight)
    out: tuple[Any, ...] = (est.cluster_centers_, est.labels_, est.inertia_)
    if return_n_iter:
        out += (est.n_iter_,)
    return out


def kmeans_plusplus(
    X: Any,
    n_clusters: int,
    *,
    sample_weight: Any = None,
    random_state: Any = None,
    n_local_trials: int | None = None,
    n_threads: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Greedy k-means++ seeding (multithreaded, thread-count invariant).

    Returns ``(centers, indices)`` like :func:`sklearn.cluster.kmeans_plusplus`.
    Draws come from the ``init`` stream of restart 0 of ``random_state``.
    """
    X = _as_core_array(check_array(X, dtype=_DTYPES, order="C"))
    n = X.shape[0]
    if not isinstance(n_clusters, numbers.Integral) or n_clusters < 1:
        raise ValueError("n_clusters must be a positive integer")
    if n < n_clusters:
        raise ValueError(f"n_samples={n} should be >= n_clusters={n_clusters}.")
    w = _validate_weights(sample_weight, n)
    if w is not None and np.count_nonzero(w) < n_clusters:
        raise ValueError("fewer samples with positive weight than n_clusters")
    if n_local_trials is None:
        n_local_trials = 2 + int(math.log(n_clusters))
    elif (
        not isinstance(n_local_trials, numbers.Integral)
        or isinstance(n_local_trials, bool)
        or n_local_trials < 1
    ):
        raise ValueError(f"n_local_trials must be a positive integer; got {n_local_trials!r}")
    key = Streams(root_sequence(random_state), 0).key("init")
    centers, idx = _dispatch.core.kmeans_plusplus(
        X, w, int(n_clusters), key, int(n_local_trials), _threads.resolve(n_threads)
    )
    return np.asarray(centers).astype(X.dtype, copy=False), np.asarray(idx)


def hartigan_violations(
    X: Any,
    labels: Any,
    *,
    sample_weight: Any = None,
    exact: bool = False,
    n_threads: int | None = None,
) -> np.ndarray:
    """Boolean mask of samples for which a single transfer strictly lowers the
    SSE (exactly, for the given coordinates).

    A partition is a Hartigan fixed point iff the mask is all False.
    ``labels`` must be an integer array (floats are rejected, even integral
    ones) with values in ``0..n_samples-1``; the clusters are
    ``0..labels.max()`` and all must be non-empty.

    The answer is exact in both modes.  ``exact=False`` (default): the
    compiled classification with a rigorous rounding-error bound (DESIGN.md
    §3.1) decides almost every sample; samples whose gain is within the bound of
    zero are decided in exact rational arithmetic.  ``exact=True``: the
    independent pure NumPy / integer implementation
    (:mod:`hartigan._exact`), which shares no code or tolerance model with
    the compiled engines (slower; for tests and audits).
    """
    from ._exact import ExactPartition, check_labels

    X = _as_core_array(check_array(X, dtype=_DTYPES, order="C"))
    lab = np.ascontiguousarray(check_labels(labels, X.shape[0]), dtype=np.int32)
    k = int(lab.max()) + 1 if lab.size else 0
    w = _validate_weights(sample_weight, X.shape[0])
    if w is not None and np.any(w == 0):
        raise ValueError("hartigan_violations requires strictly positive weights")
    if np.bincount(lab, minlength=k).min(initial=1) == 0:
        raise ValueError("partition has an empty cluster")
    if exact:
        return ExactPartition(X, lab, k, w).violations()
    threads = _threads.resolve(n_threads)
    mu = _column_mean(X, threads, _dispatch.builtin_core)
    rows = (X, mu, True) if X.dtype == np.float32 else (np.ascontiguousarray(X - mu), None, True)
    return _violations(rows, X, lab, k, w, threads)


def is_hartigan_stable(X: Any, labels: Any, **kwargs: Any) -> bool:
    """True iff ``labels`` is a Hartigan fixed point of ``X``: no single-point
    transfer strictly lowers the SSE, decided exactly (see
    :func:`hartigan_violations`; ``exact=True`` uses the independent
    pure-Python implementation)."""
    return not bool(np.any(hartigan_violations(X, labels, **kwargs)))
