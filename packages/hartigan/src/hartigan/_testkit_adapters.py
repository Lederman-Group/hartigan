# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Adapters exposing every algorithm variant of ``hartigan`` to hartigan-testkit.

Loaded only by the testkit (entry point group ``hartigan_testkit.adapters``),
so importing :mod:`hartigan` never requires the testkit.

Ids: ``hartigan.sequential`` (default engine), ``hartigan.sequential_batched`` /
``hartigan.sequential_pointwise`` (``engine=`` forced), ``hartigan.sequential_relocate``
(``relocate=True``),
``hartigan.hartigan_wong`` (robust Hartigan-Wong), ``hartigan.hartigan_wong_r``
(R bit for bit), ``hartigan.hartigan_wong_1979`` (the published algorithm),
``hartigan.hogwild`` (``finish="certify"``), ``hartigan.hogwild_polish``,
``hartigan.hogwild_gemm`` / ``hartigan.hogwild_polish_gemm`` (``hogwild_engine="gemm"``),
``hartigan.smartigan_star``, ``hartigan.smartigan`` -- all through the public estimator -- and
``hartigan.hw[qt=..,live=..,cap=..]``: every binary64 switch
combination of hartigan_testkit.hw_variants / fixtures/FLAVOURS.md through the
private developer API :func:`hartigan._dev.hartigan_wong`.

* ``init_centers`` / random init go through the public estimator
  :class:`hartigan.HartiganKMeans`;
* ``init_labels`` (an explicit initial partition, which the estimator does not
  accept) goes through the public backend API
  (:func:`hartigan.backends.get_backend`) with the same centring and parameter
  resolution as the estimator.

:func:`hartigan_testkit_adapters` takes a namespace and a core name, so that
another core module can register the same adapters under its own namespace,
running this Python layer on its core (:func:`hartigan._dispatch.using_core`).
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib
from typing import Any

import numpy as np
from hartigan_testkit import Adapter, Capabilities, Unsupported
from hartigan_testkit.hw_variants import VARIANTS, variant_key

__all__ = ["HartiganAdapter", "hartigan_testkit_adapters"]

_ORDERS = ("index", "permutation", "reshuffle")
HW_R = "qt=1,live=exact,cap=r,prec=f64"
HW_1979_F64 = "qt=1,live=exact,cap=none,prec=f64"
_EST_FEATURES = frozenset(
    {
        "predict",
        "transform",
        "score",
        "fit_predict",
        "fit_transform",
        "n_init",
        "init_random",
        "init_kmeans++",
        "init_callable",
        "copy_x",
        "verbose",
        "n_threads",
        "kmeans_plusplus",
        "feature_names_out",
        "int_input_float64",
    }
)


def _seed(random_state: Any) -> Any:
    """The adapters declare ``deterministic=True``: an unseeded call
    (``random_state=None``) uses the fixed seed 0, as the developer-API
    adapters do, so repeated unseeded fits agree (Smartigan's sweep orders
    and k-means++ come from ``random_state``)."""
    return 0 if random_state is None else random_state


def _no_restart_fixed_point() -> dict[str, Any]:
    """``restart_is_fixed_point=False`` if the installed testkit knows it."""
    if "restart_is_fixed_point" in Capabilities.__dataclass_fields__:
        return {"restart_is_fixed_point": False}
    return {}


class _CoreBound:
    """The core an adapter runs on (``None``: the active core of the process)
    and the estimator class it builds."""

    hk_core: str | None = None
    hk_estimator: str = "hartigan:HartiganKMeans"

    def _ctx(self):
        if self.hk_core is None:
            return contextlib.nullcontext()
        from hartigan._dispatch import using_core

        return using_core(self.hk_core)

    def _estimator_cls(self):
        mod, _, name = self.hk_estimator.partition(":")
        return getattr(importlib.import_module(mod), name)

    def _versions(self) -> dict[str, str]:
        import sklearn

        import hartigan
        from hartigan import _dispatch

        with self._ctx():
            core = _dispatch.core
            return {
                "hartigan": hartigan.__version__,
                "hartigan.core": _dispatch.core_name(core),
                "hartigan.isa_variant": str(core.variant),
                "numpy": np.__version__,
                "scikit-learn": sklearn.__version__,
            }


class HartiganAdapter(_CoreBound, Adapter):
    def __init__(
        self,
        variant: str,
        algorithm: str,
        family: str,
        caps: Capabilities,
        fixed: dict[str, Any] | None = None,
        description: str = "",
    ) -> None:
        super().__init__(
            id=f"hartigan.{variant}",
            algorithm=family,
            package="hartigan",
            capabilities=caps,
            default_selected=True,
            description=description,
        )
        self.hk_algorithm = algorithm
        self.fixed = dict(fixed or {})

    # -- helpers ---------------------------------------------------------------
    def _params(self, order: str, max_iter: int, random_state: Any, options: dict) -> dict:
        p = dict(self.fixed)
        p.update(options)
        p.update(
            algorithm=self.hk_algorithm,
            order=order,
            max_iter=max_iter,
            random_state=_seed(random_state),
        )
        return p

    def _fit(
        self,
        X,
        k,
        *,
        init_centers,
        init_labels,
        order,
        max_iter,
        random_state,
        sample_weight,
        **options,
    ):
        with self._ctx():
            params = self._params(order, max_iter, random_state, options)
            if init_labels is None:
                init = "k-means++" if init_centers is None else np.asarray(init_centers)
                est = self._estimator_cls()(n_clusters=k, init=init, n_init=1, **params)
                est.fit(X, sample_weight=sample_weight)
            else:
                est = self._fit_labels(X, k, init_labels, params, sample_weight)
        return {
            "labels": est.labels_,
            "centers": est.cluster_centers_,
            "n_iter": int(est.n_iter_),
            "converged": bool(est.converged_),
            "inertia": float(est.inertia_),
            "hartigan_stable": bool(est.hartigan_stable_),
            "stop_reason": str(est.fit_info_.get("stop_reason")),
            "info": dict(est.fit_info_),
        }

    def _fit_labels(self, X, k, init_labels, params, sample_weight):
        """The estimator's pipeline started from a partition (one restart)."""
        from hartigan._kmeans import _check_common_params, _fit

        if sample_weight is not None and np.any(np.asarray(sample_weight) <= 0):
            raise Unsupported("init_labels with zero weights")
        est = self._estimator_cls()(n_clusters=k, n_init=1, **params)
        _check_common_params(est)
        X = est._validate(X, reset=True)
        res = _fit(X, sample_weight=sample_weight, init_labels=init_labels, **est._fit_params())
        return est._set_fitted(res)

    def make_estimator(self, **params: Any) -> Any:
        params.pop("algorithm", None)
        merged = dict(self.fixed)
        merged.update(params)
        merged["random_state"] = _seed(merged.get("random_state"))
        return self._estimator_cls()(algorithm=self.hk_algorithm, **merged)

    def kmeans_plusplus(self, X, k, *, random_state=None, **kw):
        from hartigan import kmeans_plusplus

        with self._ctx():
            return kmeans_plusplus(X, k, random_state=_seed(random_state), **kw)

    def versions(self) -> dict[str, str]:
        return self._versions()


class DevHWAdapter(_CoreBound, Adapter):
    """One switch combination through the developer API (no estimator)."""

    def __init__(self, v: dict, key: str, caps: dict[str, Any]) -> None:
        sw = f"qt={v['qt']},live={v['live']},cap={v['cap']}"
        super().__init__(
            id=f"hartigan.hw[{sw}]",
            algorithm="hartigan-wong",
            package="hartigan",
            capabilities=Capabilities(
                **dict(caps, random_init=False),
                # Burkardt's live-set test can converge at a partition that is
                # not a Hartigan fixed point (FLAVOURS.md D3)
                exact=v["live"] != "burkardt",
                fixed_point="float64",  # the published strict floating-point tests
                sequential_class="hartigan-wong-as136" if key == HW_R else None,
                r_compatible=key == HW_R,
                r_compatible_qtran_cap=True,
                hw_variants=frozenset({key}),
                # the optimal-transfer stage alone ping-pongs on rounding-level
                # gains of near-duplicate points (FLAVOURS.md D1)
                may_cycle_on_near_duplicates=v["qt"] == 0,
                notes="hartigan._dev.hartigan_wong (developer API)",
            ),
            default_selected=True,
            description=f"Hartigan-Wong engine with switches {key} (developer API)",
        )
        self.switches = dict(
            quick_transfer=v["qt"] == 1,
            live_sets=v["live"],
            qtran_cap="r" if v["cap"] == "r" else None,
        )

    def _fit(
        self,
        X,
        k,
        *,
        init_centers,
        init_labels,
        order,
        max_iter,
        random_state,
        sample_weight,
        **options,
    ):
        from hartigan._dev import hartigan_wong

        with self._ctx():
            res = hartigan_wong(
                X,
                k,
                init_centers,
                labels=init_labels,
                max_iter=max_iter,
                order=order,
                seed=0 if random_state is None else random_state,
                n_threads=int(options.pop("n_threads", 1)),
                **self.switches,
                **options,
            )
        return {
            "labels": res["labels"],
            "centers": res["centers"],
            "n_iter": res["n_iter"],
            "converged": res["converged"],
            "inertia": res["inertia"],
            "hartigan_stable": res["hartigan_stable"],
            "stop_reason": res["stop_reason"],
            "info": res["info"],
        }

    def versions(self) -> dict[str, str]:
        return self._versions()


def hartigan_testkit_adapters(
    namespace: str = "hartigan",
    core: str | None = None,
    estimator: str = "hartigan:HartiganKMeans",
) -> list[Adapter]:
    """Every adapter, with ids ``<namespace>.<variant>``, running on ``core``
    (``None``: the active core) through the estimator class ``estimator``
    (``"module:Class"``, a subclass of :class:`hartigan.HartiganKMeans`)."""
    out = _adapters()
    for a in out:
        a.hk_core = core
        a.hk_estimator = estimator
        if namespace != "hartigan":
            a.id = namespace + a.id[len("hartigan") :]
            a.package = namespace
            a.capabilities = dataclasses.replace(
                a.capabilities,
                notes=a.capabilities.notes.replace("hartigan.", f"{namespace}: hartigan.", 1),
            )
    return out


def _adapters() -> list[Adapter]:
    common: dict[str, Any] = dict(
        sample_weight=True,
        float32=True,
        float32_preserved=True,
        float32_as_float64=True,
        init_centers=True,
        init_labels=True,
        random_init=True,
        orders=_ORDERS,
        threads=True,
        max_iter_warning=True,
        estimator=True,
        estimator_features=_EST_FEATURES,
        n_iter_le_max_iter=True,
        final_assignment=True,
    )
    exact_seq = dict(
        common,
        exact=True,
        monotone=True,
        sequential_class="sequential",
        default_order="reshuffle",
    )
    hwc = dict(common, sample_weight=False, default_order="index", monotone=True)
    out: list[Adapter] = [
        HartiganAdapter(
            "sequential",
            "sequential",
            "sequential",
            Capabilities(**exact_seq),
            description="exact sequential Hartigan (default; engine='auto')",
        ),
        HartiganAdapter(
            "sequential_batched",
            "sequential",
            "sequential",
            Capabilities(**exact_seq),
            fixed={"engine": "batched"},
            description="exact sequential Hartigan, batched engine (identical decisions)",
        ),
        HartiganAdapter(
            "sequential_pointwise",
            "sequential",
            "sequential",
            Capabilities(**exact_seq),
            fixed={"engine": "pointwise"},
            description="exact sequential Hartigan, pointwise engine (identical decisions)",
        ),
        HartiganAdapter(
            "sequential_relocate",
            "sequential",
            "sequential-relocate",
            # relocation rounds change the partition after a fixed point: same
            # class only up to the first fixed point, so no sequential_class
            Capabilities(**dict(exact_seq, sequential_class=None)),
            fixed={"relocate": True},
            description="exact sequential Hartigan + split/merge relocation",
        ),
        HartiganAdapter(
            "hartigan_wong",
            "hartigan-wong",
            "hartigan-wong-robust",
            Capabilities(**hwc, exact=True),
            description="Hartigan-Wong (robust; the package's recommended flavour)",
        ),
        HartiganAdapter(
            "hartigan_wong_r",
            "hartigan-wong-r",
            "hartigan-wong",
            Capabilities(
                **dict(hwc, final_assignment=False),
                exact=True,
                fixed_point="float64",  # R's strict floating-point tests
                sequential_class="hartigan-wong-as136",
                r_compatible=True,
                r_compatible_qtran_cap=True,
                hw_variants=frozenset({HW_R}),
                empty_init_cluster="error",
                k_equals_n="error",
                duplicate_init_centers="error",
            ),
            description="Hartigan-Wong, R's stats::kmeans bit for bit",
        ),
        HartiganAdapter(
            "hartigan_wong_1979",
            "hartigan-wong-1979",
            "hartigan-wong",
            Capabilities(
                **dict(hwc, final_assignment=False),
                exact=True,
                fixed_point="float64",  # the published strict floating-point tests
                hw_variants=frozenset({HW_1979_F64}),
                r_compatible_qtran_cap=True,
                k1=False,
                empty_init_cluster="error",
                k_equals_n="error",
                duplicate_init_centers="error",
                notes="no step cap: a cycling quick-transfer stage is stopped after 1000 n "
                "steps (ifault 5)",
            ),
            description="Hartigan-Wong, the published 1979 algorithm (binary64)",
        ),
    ]
    for v in VARIANTS:
        if v["prec"] != "f64":
            continue  # single precision (the 1979 program as published) is not offered
        key = variant_key(v)
        out.append(
            DevHWAdapter(
                v,
                key,
                dict(hwc, estimator=False, estimator_features=frozenset(), final_assignment=False),
            )
        )
    return [
        *out,
        HartiganAdapter(
            "hogwild",
            "hogwild",
            "minibatch-hartigan",
            Capabilities(**common, exact=True, monotone=False, default_order="reshuffle"),
            description="Hogwild Hartigan (Pfeffer et al. 2026), the paper's certificate loop",
        ),
        HartiganAdapter(
            "hogwild_polish",
            "hogwild",
            "minibatch-hartigan",
            Capabilities(**common, exact=True, monotone=False, default_order="reshuffle"),
            fixed={"finish": "polish"},
            description="multithreaded mini-batch Hartigan + exact polish",
        ),
        HartiganAdapter(
            "hogwild_gemm",
            "hogwild",
            "minibatch-hartigan",
            Capabilities(**common, exact=True, monotone=False, default_order="reshuffle"),
            fixed={"hogwild_engine": "gemm"},
            description="Hogwild Hartigan, GEMM-screen engine",
        ),
        HartiganAdapter(
            "hogwild_polish_gemm",
            "hogwild",
            "minibatch-hartigan",
            Capabilities(**common, exact=True, monotone=False, default_order="reshuffle"),
            fixed={"finish": "polish", "hogwild_engine": "gemm"},
            description="mini-batch Hartigan (GEMM-screen engine) + exact polish",
        ),
        HartiganAdapter(
            "smartigan_star",
            "smartigan*",
            "smartigan-star",
            Capabilities(
                **common,
                exact=True,
                monotone=False,
                default_order="reshuffle",
                strict_improvement=False,
                # the relaxed sweeps may leave a converged solution before the
                # polish ends at another fixed point
                **_no_restart_fixed_point(),
            ),
            description="Smartigan followed by exact polish",
        ),
        HartiganAdapter(
            "smartigan",
            "smartigan",
            "smartigan",
            Capabilities(
                **dict(common, max_iter_warning=False),  # a schedule, not a convergence loop
                exact=False,  # the relaxed schedule may end at a non-fixed point
                monotone=False,
                default_order="reshuffle",
                strict_improvement=False,
                **_no_restart_fixed_point(),
            ),
            description="Smartigan (relaxed acceptance schedule, no polish)",
        ),
    ]
