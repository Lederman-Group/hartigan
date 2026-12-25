# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""The adapter interface every implementation exposes to the testkit.

An *adapter* wraps one algorithm variant of one implementation behind a single
function-style entry point::

    adapter.fit(X, k, *, init_centers=None, init_labels=None, algorithm=None,
                order=None, max_iter=300, random_state=None,
                sample_weight=None, **options) -> FitResult (a dict)

and declares what it supports through :class:`Capabilities`.  Tests consult the
capabilities and *skip* (never silently pass) when a feature is missing; the
skip reasons name the adapter and the capability, so the skip list of a run is
the feature matrix of the implementation.

Distributions register adapters with an entry point in the group
``hartigan_testkit.adapters`` whose object is a zero-argument callable
(conventionally named ``hartigan_testkit_adapters``) returning an iterable of
adapters::

    [project.entry-points."hartigan_testkit.adapters"]
    hartigan = "hartigan._testkit_adapters:hartigan_testkit_adapters"
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Any, TypedDict

import numpy as np

__all__ = [
    "ORDERS",
    "Adapter",
    "Capabilities",
    "FitResult",
    "Unsupported",
    "validate_result",
]

#: Point-visiting orders (see README):
#: ``index`` = 0..n-1 every sweep; ``permutation`` = one random permutation
#: (from ``random_state``) reused every sweep; ``reshuffle`` = fresh permutation
#: every sweep.
ORDERS = ("index", "permutation", "reshuffle")


class Unsupported(NotImplementedError):
    """Raised by an adapter for a request outside its capabilities.

    Tests translate it into a skip; it must never be used for genuine input
    errors (those raise ``ValueError``/``TypeError`` like scikit-learn)."""


class FitResult(TypedDict, total=False):
    """Result of :meth:`Adapter.fit`.

    Required keys
    -------------
    labels : int ndarray (n,)
        Cluster of every sample, values in ``0..k-1``.  With ``init_centers``
        (or ``init_labels``), label ``j`` must refer to the cluster seeded by
        initial centre ``j`` (no relabelling), so results are comparable
        label-by-label with R and with other implementations.
    centers : float ndarray (k, d)
        Final cluster means.
    n_iter : int
        Number of iterations as defined by the algorithm (sweeps / AS 136
        optimal-transfer passes / passes); ``<= max_iter`` (R's ``iter.max+1``
        convention for non-convergence is *not* used: report ``max_iter`` and
        ``converged=False``).
    converged : bool
        The algorithm's own stopping rule was met (no cap was hit).
    inertia : float
        (Weighted) SSE of ``labels`` w.r.t. ``centers``.

    Optional keys
    -------------
    hartigan_stable : bool  -- implementation's own fixed-point verification
    stop_reason : str       -- e.g. ``"converged"``, ``"max_iter"``, ``"quick_transfer_cap"``
    info : dict             -- free-form diagnostics
    """

    labels: np.ndarray
    centers: np.ndarray
    n_iter: int
    converged: bool
    inertia: float
    hartigan_stable: bool
    stop_reason: str
    info: dict[str, Any]


@dataclass(frozen=True)
class Capabilities:
    """What an adapter supports.  Defaults describe a minimal exact,
    deterministic, sequential, dense, unweighted implementation."""

    # ---- input ---------------------------------------------------------------
    sample_weight: bool = False
    """Accepts non-uniform ``sample_weight``."""
    float32: bool = True
    """Accepts float32 input (it may compute in float64)."""
    float32_preserved: bool = False
    """For float32 input the returned centres are float32."""
    float32_as_float64: bool = False
    """float32 input gives *exactly* the result of the same values in float64
    (the implementation upcasts / accumulates in float64)."""
    sparse: bool = False
    """Accepts scipy.sparse CSR input."""
    # ---- initialisation --------------------------------------------------------
    init_centers: bool = True
    """Accepts ``init_centers`` (initial partition = nearest centre)."""
    init_labels: bool = False
    """Accepts ``init_labels`` (initial partition given directly)."""
    random_init: bool = True
    """Accepts ``init_centers=init_labels=None`` with ``random_state``."""
    orders: tuple[str, ...] = ("index",)
    """Supported ``order=`` values (subset of :data:`ORDERS`)."""
    default_order: str = "index"
    # ---- semantics --------------------------------------------------------------
    exact: bool = True
    """A converged result is a Hartigan fixed point: no single-point transfer
    strictly lowers the SSE (verified by the testkit in exact rational
    arithmetic, :func:`hartigan_testkit.checks.hartigan_violations`)."""
    monotone: bool = True
    """Deterministic and the inertia after ``max_iter=t+1`` is <= that after
    ``max_iter=t`` from the same initialisation (exact sequential variants)."""
    deterministic: bool = True
    """Same inputs and ``random_state`` give identical results; an adapter
    that declares it maps ``random_state=None`` to a fixed seed (in ``fit``
    and in :meth:`Adapter.make_estimator`), so unseeded calls repeat too."""
    restart_is_fixed_point: bool = True
    """Refitting from the returned centres (``init=cluster_centers_``,
    ``n_init=1``) returns the same centres.  Methods that may accept
    SSE-increasing transfers (Smartigan's relaxed schedule) can walk away
    from a converged solution and set False."""
    sequential_class: str | None = None
    """Adapters sharing a class make *identical decisions* for
    ``order='index'`` from the same initial partition (labels must agree
    exactly on generic data).  Known classes: ``"sequential"`` (textbook
    sequential best-improvement Hartigan, see README), ``"hartigan-wong-as136"``
    (Hartigan & Wong 1979 as run by R's ``kmeans``)."""
    r_compatible: bool = False
    """Reproduces ``stats::kmeans(..., algorithm="Hartigan-Wong")``: labels,
    ``iter`` and ifault-derived convergence, from the same initial centres."""
    r_compatible_qtran_cap: bool = False
    """Also reproduces rounding-dominated runs bit for bit (R's quick-transfer
    step cap, ifault 4; flavour-oracle safety stops are never compared)."""
    hw_variants: frozenset[str] = frozenset()
    """Hartigan-Wong switch combinations reproduced exactly (labels, iteration
    count, convergence) on the flavour fixtures, as canonical keys
    ``"qt=1,live=exact,cap=r,prec=f64"`` (:mod:`hartigan_testkit.hw_variants`)."""
    fixed_point: str = "exact"
    """How ``exact`` results are verified.  ``"exact"``: no single transfer
    strictly lowers the SSE, decided in rational arithmetic.  ``"float64"``:
    the implementation decides with the published *strict floating-point*
    tests (R's ``kmeans`` and the 1979 program), which can stop at a
    partition with a rounding-level improving transfer; such results are
    checked with the documented relaxation
    :func:`hartigan_testkit.checks.float64_violations`."""
    may_cycle_on_near_duplicates: bool = False
    """The algorithm can transfer points back and forth on rounding-level gains
    until ``max_iter`` on near-duplicate inputs (e.g. the optimal-transfer
    stage of Hartigan-Wong without the quick-transfer stage, FLAVOURS.md D1).
    Only then is a ``max_iter`` stop on inputs tagged ``near_duplicates``
    accepted by the fixed-point tests."""
    threads: bool = False
    """Accepts ``n_threads=`` in ``options``; results must not depend on it."""
    reports_converged: bool = True
    strict_improvement: bool = True
    """Only transfers that strictly lower the SSE are made: a sample whose
    best transfer has gain exactly 0 never moves.  Relaxed-acceptance methods
    (Smartigan) set False."""
    n_iter_le_max_iter: bool = True
    """``n_iter <= max_iter`` always holds.  Multi-phase algorithms whose
    ``max_iter`` applies per phase (e.g. passes + exact polish) set False."""
    final_assignment: bool = False
    """The estimator's ``labels_`` equal ``predict(X)`` after every fit, also
    after a ``max_iter`` stop (scikit-learn's final assignment step)."""
    # ---- edge-case policies ---------------------------------------------------------
    k1: bool = True
    """Supports ``k == 1``."""
    k_equals_n: str = "ok"
    """``"ok"`` (singleton clusters) or ``"error"`` (raises ``ValueError``)."""
    empty_init_cluster: str = "repair"
    """Initial centre with no nearest point: ``"repair"`` (deterministically
    re-seeded), ``"error"`` (raises ``ValueError``, like R's Hartigan-Wong) or
    ``"keep"`` (the cluster may stay empty, like R's Lloyd)."""
    duplicate_init_centers: str = "ok"
    """``"ok"`` or ``"error"`` (R refuses non-distinct initial centres)."""
    max_iter_warning: bool = False
    """Emits a ``sklearn.exceptions.ConvergenceWarning`` when a cap is hit."""
    # ---- scikit-learn estimator ---------------------------------------------------------
    estimator: bool = False
    """:meth:`Adapter.make_estimator` returns a scikit-learn compatible
    estimator (used by the ported scikit-learn KMeans tests)."""
    estimator_features: frozenset[str] = frozenset()
    """Subset of ``{"predict", "transform", "score", "fit_predict",
    "fit_transform", "n_init", "init_random", "init_kmeans++", "init_callable",
    "copy_x", "verbose", "n_threads", "kmeans_plusplus", "feature_names_out",
    "int_input_float64"}``."""
    notes: str = ""

    def as_dict(self) -> dict[str, Any]:
        out = {}
        for f in fields(self):
            v = getattr(self, f.name)
            out[f.name] = sorted(v) if isinstance(v, frozenset) else v
        return out


@dataclass
class Adapter:
    """Base class; subclasses override :meth:`_fit` (and optionally
    :meth:`make_estimator`, :meth:`kmeans_plusplus`, :meth:`versions`).

    Attributes
    ----------
    id : str
        Unique id ``"<package>.<variant>"``, e.g. ``"hartigan.sequential_batched"``.
    algorithm : str
        Algorithm family (``"sequential"``, ``"hartigan-wong"``, ...).
    package : str
        Distribution name, for reports.
    default_selected : bool
        Run when ``--hk-impl`` is not given (slow or reference-only adapters
        set this to False).
    """

    id: str
    algorithm: str
    package: str
    capabilities: Capabilities = field(default_factory=Capabilities)
    default_selected: bool = True
    description: str = ""

    # ---- public entry point (validation shared by all adapters) ----------------
    def fit(
        self,
        X: Any,
        k: int,
        *,
        init_centers: Any = None,
        init_labels: Any = None,
        algorithm: str | None = None,
        order: str | None = None,
        max_iter: int = 300,
        random_state: int | None = None,
        sample_weight: Any = None,
        **options: Any,
    ) -> FitResult:
        cap = self.capabilities
        if algorithm is not None and algorithm != self.algorithm:
            raise Unsupported(
                f"{self.id}: algorithm {algorithm!r} (adapter runs {self.algorithm!r})"
            )
        if init_centers is not None and init_labels is not None:
            raise ValueError("pass at most one of init_centers / init_labels")
        if init_centers is not None and not cap.init_centers:
            raise Unsupported(f"{self.id}: init_centers")
        if init_labels is not None and not cap.init_labels:
            raise Unsupported(f"{self.id}: init_labels")
        if init_centers is None and init_labels is None and not cap.random_init:
            raise Unsupported(f"{self.id}: random initialisation")
        order = cap.default_order if order is None else order
        if order not in ORDERS:
            raise ValueError(f"order must be one of {ORDERS}; got {order!r}")
        if order not in cap.orders:
            raise Unsupported(f"{self.id}: order={order!r}")
        if sample_weight is not None and not cap.sample_weight:
            w = np.asarray(sample_weight, dtype=float)
            if not np.all(w == 1.0):
                raise Unsupported(f"{self.id}: sample_weight")
        if "n_threads" in options and not cap.threads:
            raise Unsupported(f"{self.id}: n_threads")
        return self._fit(
            X,
            int(k),
            init_centers=init_centers,
            init_labels=init_labels,
            order=order,
            max_iter=int(max_iter),
            random_state=random_state,
            sample_weight=sample_weight,
            **options,
        )

    def _fit(self, X: Any, k: int, **kw: Any) -> FitResult:  # pragma: no cover - abstract
        raise NotImplementedError

    # ---- optional hooks -------------------------------------------------------
    def available(self) -> tuple[bool, str]:
        """``(True, "")`` or ``(False, reason)`` (e.g. a missing executable);
        tests of unavailable adapters are skipped with the reason."""
        return True, ""

    def make_estimator(self, **params: Any) -> Any:
        """A fresh scikit-learn compatible estimator running this variant.

        ``params`` use scikit-learn ``KMeans`` names (``n_clusters``, ``init``,
        ``n_init``, ``max_iter``, ``tol``, ``random_state``, ``copy_x``,
        ``verbose``); adapters translate or reject (``Unsupported``) them."""
        raise Unsupported(f"{self.id}: make_estimator")

    def kmeans_plusplus(self, X: Any, k: int, *, random_state: Any = None, **kw: Any) -> Any:
        """``(centers, indices)`` like :func:`sklearn.cluster.kmeans_plusplus`."""
        raise Unsupported(f"{self.id}: kmeans_plusplus")

    def versions(self) -> dict[str, str]:
        """Versions of the implementation and its key dependencies (reports)."""
        return {}

    def __repr__(self) -> str:
        return f"<Adapter {self.id} ({self.algorithm}, {self.package})>"


def validate_result(
    res: Mapping[str, Any], n: int, k: int, d: int, max_iter: int, n_iter_bounded: bool = True
) -> FitResult:
    """Check the structural contract of a :class:`FitResult`; return it with
    normalised types.  Raises ``AssertionError`` with a precise message."""
    for key in ("labels", "centers", "n_iter", "converged", "inertia"):
        assert key in res, f"FitResult lacks required key {key!r}"
    labels = np.asarray(res["labels"])
    assert labels.shape == (n,), f"labels shape {labels.shape} != {(n,)}"
    assert np.issubdtype(labels.dtype, np.integer), f"labels dtype {labels.dtype} is not integer"
    if n:
        assert labels.min() >= 0 and labels.max() < k, "labels outside 0..k-1"
    centers = np.asarray(res["centers"])
    assert centers.shape == (k, d), f"centers shape {centers.shape} != {(k, d)}"
    assert np.issubdtype(centers.dtype, np.floating), f"centers dtype {centers.dtype}"
    n_iter = res["n_iter"]
    assert isinstance(n_iter, (int, np.integer)) and not isinstance(n_iter, bool), (
        f"n_iter must be an int, got {type(n_iter)}"
    )
    assert int(n_iter) >= 0, f"n_iter={n_iter} < 0"
    if n_iter_bounded:
        assert int(n_iter) <= max_iter, f"n_iter={n_iter} > max_iter={max_iter}"
    assert isinstance(res["converged"], (bool, np.bool_)), "converged must be a bool"
    inertia = float(res["inertia"])
    assert np.isfinite(inertia) and inertia >= 0, f"inertia={inertia}"
    out: FitResult = dict(res)  # type: ignore[assignment]
    out["labels"] = labels.astype(np.int64, copy=False)
    out["n_iter"] = int(n_iter)
    out["converged"] = bool(res["converged"])
    out["inertia"] = inertia
    return out
