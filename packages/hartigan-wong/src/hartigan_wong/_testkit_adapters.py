# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Adapters exposing :func:`hartigan_wong.kmeans_hw` to hartigan-testkit.

Loaded only through the ``hartigan_testkit.adapters`` entry point, so
importing :mod:`hartigan_wong` never needs the testkit.

Ids:

* ``hartigan_wong.r``, ``hartigan_wong.1979``, ``hartigan_wong.1979_f32``,
  ``hartigan_wong.burkardt`` -- the named flavours (:data:`hartigan_wong.FLAVOURS`);
* ``hartigan_wong.hw[qt=..,live=..,cap=..]`` (and ``...,prec=f32]``) -- every
  switch combination of ``hartigan_testkit.hw_variants``, with the reporting
  of the published program (faults 1 and 3 raise).

Capabilities are declared honestly: the strict floating-point tests of the
published algorithm (``fixed_point="float64"``); Burkardt's live-set rule can
stop at a non-fixed point (``exact=False``); the binary32 variants decide in
single precision (``exact=False``, ``monotone=False``) and report float64
centres and inertia recomputed from their labels.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from hartigan_testkit import Adapter, Capabilities
from hartigan_testkit.hw_variants import VARIANTS, variant_key

from . import __version__
from ._api import kmeans_hw
from ._flavours import FLAVOURS, Flavour

__all__ = ["HartiganWongAdapter", "hartigan_testkit_adapters"]

R_KEY = "qt=1,live=exact,cap=r,prec=f64"


def _caps(fl: Flavour, key: str, **extra: Any) -> Capabilities:
    f64 = fl.precision == "float64"
    base: dict[str, Any] = dict(
        sample_weight=False,
        float32=True,
        float32_preserved=False,
        float32_as_float64=f64,  # float32 input is converted exactly to float64
        sparse=False,
        init_centers=True,
        init_labels=False,
        random_init=True,
        orders=("index",),
        default_order="index",
        # Burkardt's rule can converge at a non-fixed point (FLAVOURS.md D3);
        # binary32 decisions are fixed points only up to single precision
        exact=f64 and fl.live_sets != "burkardt",
        fixed_point="float64",  # the published strict floating-point tests
        monotone=f64,
        deterministic=True,
        sequential_class="hartigan-wong-as136" if key == R_KEY else None,
        r_compatible=key == R_KEY,
        r_compatible_qtran_cap=True,
        hw_variants=frozenset({key}),
        # the optimal-transfer stage alone ping-pongs on rounding-level gains
        # of near-duplicate points (FLAVOURS.md D1)
        may_cycle_on_near_duplicates=not fl.quick_transfer,
        threads=False,
        reports_converged=True,
        strict_improvement=True,
        n_iter_le_max_iter=True,
        final_assignment=False,
        k1=fl.wrapper == "r",
        k_equals_n="error",
        empty_init_cluster="error",
        duplicate_init_centers="error",
        max_iter_warning=False,  # warns with hartigan_wong.ConvergenceWarning (no sklearn)
        estimator=False,
    )
    base.update(extra)
    return Capabilities(**base)


class HartiganWongAdapter(Adapter):
    """One :class:`~hartigan_wong.Flavour` through :func:`kmeans_hw`."""

    def __init__(self, adapter_id: str, fl: Flavour, description: str, notes: str = "") -> None:
        key = fl.variant_key()
        super().__init__(
            id=adapter_id,
            algorithm="hartigan-wong",
            package="hartigan-wong",
            capabilities=_caps(fl, key, notes=notes),
            default_selected=True,
            description=description,
        )
        self.flavour = fl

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
        if options:
            raise TypeError(f"unknown options {sorted(options)}")
        Xa = np.asarray(X)
        if init_centers is not None:
            C = np.asarray(init_centers)
            if C.ndim != 2 or C.shape[0] != k:
                raise ValueError(
                    f"The shape of the initial centers {C.shape} does not match "
                    f"the number of clusters {k}."
                )
            centers: Any = C
        else:
            centers = int(k)
        # deterministic=True: an unseeded call uses the fixed seed 0 (the
        # random initial centres would otherwise differ between calls)
        res = kmeans_hw(
            Xa,
            centers,
            iter_max=max_iter,
            flavour=self.flavour,
            random_state=0 if random_state is None else random_state,
        )
        labels = res.cluster
        if self.flavour.precision == "float32":
            Xd = np.asarray(Xa, dtype=np.float64).reshape(len(labels), -1)
            centers_out = np.zeros((k, Xd.shape[1]))
            np.add.at(centers_out, labels, Xd)
            centers_out /= np.bincount(labels, minlength=k)[:, None]
            diff = Xd - centers_out[labels]
            inertia = float(np.einsum("ij,ij->", diff, diff))
        else:
            centers_out = res.centers
            inertia = res.tot_withinss
        return {
            "labels": labels,
            "centers": centers_out,
            "n_iter": res.n_iter,
            "converged": res.converged,
            "inertia": inertia,
            "stop_reason": res.stop_reason,
            "info": {"iter": res.iter, "ifault": res.ifault, **res.info},
        }

    def versions(self) -> dict[str, str]:
        return {"hartigan-wong": __version__, "numpy": np.__version__}


def _variant_flavour(v: dict) -> Flavour:
    return Flavour(
        name=f"hw[{variant_key(v)}]",
        quick_transfer=v["qt"] == 1,
        live_sets=v["live"],
        qtran_cap="r" if v["cap"] == "r" else None,
        precision="float64" if v["prec"] == "f64" else "float32",
        wrapper="fortran",
    )


def hartigan_testkit_adapters() -> list[Adapter]:
    f32_note = "binary32 decisions; centres and inertia reported in float64 from the labels"
    out: list[Adapter] = [
        HartiganWongAdapter(
            "hartigan_wong.r",
            FLAVOURS["r"],
            "kmeans_hw(flavour='r'): R's stats::kmeans Hartigan-Wong, bit for bit",
        ),
        HartiganWongAdapter(
            "hartigan_wong.1979",
            FLAVOURS["1979"],
            "kmeans_hw(flavour='1979'): the published algorithm in binary64",
            notes="no step cap: a cycling quick-transfer stage stops at the safety "
            "limit of 1000 m steps (ifault 5)",
        ),
        HartiganWongAdapter(
            "hartigan_wong.1979_f32",
            FLAVOURS["1979-f32"],
            "kmeans_hw(flavour='1979-f32'): the published algorithm in binary32",
            notes=f32_note,
        ),
        HartiganWongAdapter(
            "hartigan_wong.burkardt",
            FLAVOURS["burkardt"],
            "kmeans_hw(flavour='burkardt'): Burkardt's live-set rule (comparison only)",
            notes="can stop at a partition that is not a Hartigan fixed point (D3)",
        ),
    ]
    for v in VARIANTS:
        fl = _variant_flavour(v)
        sw = f"qt={v['qt']},live={v['live']},cap={v['cap']}"
        if v["prec"] != "f64":
            sw += f",prec={v['prec']}"
        out.append(
            HartiganWongAdapter(
                f"hartigan_wong.hw[{sw}]",
                fl,
                f"Hartigan-Wong engine with switches {variant_key(v)}",
                notes=f32_note if v["prec"] != "f64" else "",
            )
        )
    return out
