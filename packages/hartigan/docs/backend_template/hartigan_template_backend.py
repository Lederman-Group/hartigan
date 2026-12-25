# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""A minimal hartigan backend (template; see hartigan's docs/backends.md).

``TemplateBackend`` runs ``algorithm="sequential"`` by handing the problem
to the CPU backend: replace the body of :meth:`TemplateBackend.run` with
your engine and keep the conventions of the result.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from hartigan.backends import BackendResult, CPUBackend


class TemplateBackend:
    name = "template"
    priority = -1  # backend="auto" tries higher priorities first ("cpu": 0)
    interface_version = 1  # the literal version this code implements

    def supports(self, *, algorithm, dtype, n_samples, n_features, n_clusters, weighted):
        return algorithm == "sequential" and np.dtype(dtype) in (np.float32, np.float64)

    def prefers(self, *, algorithm, dtype, n_samples, n_features, n_clusters, weighted):
        """Optional: backend="auto" uses this backend only if True."""
        return True

    def run(self, X, sample_weight, labels, n_clusters, params, *, init_centers=None,
            callback=None, mu=None):  # fmt: skip
        # X: C-contiguous; float32 rows are read as float64(X[i]) - mu, float64
        # rows are the engine coordinates (mu is None).  labels: int32, every
        # cluster non-empty.  Stop within params["max_iter"] passes and call
        # callback(phase, iteration, moves, sse) after each.
        res = CPUBackend().run(X, sample_weight, labels, n_clusters, params,
                               callback=callback, mu=mu)  # fmt: skip
        return BackendResult(
            centers=res.centers,  # (k, d) float64, engine coordinates
            labels=res.labels,  # (n,) int32
            inertia=res.inertia,  # SSE in engine coordinates
            n_iter=res.n_iter,  # <= params["max_iter"]
            converged=res.converged,  # the algorithm's own stopping rule was met
            hartigan_stable=res.hartigan_stable,  # re-verified exactly by hartigan
            info={"stop_reason": res.info["stop_reason"]},  # becomes fit_info_
        )


def make_backend() -> TemplateBackend:
    """The entry point of the ``hartigan.backends`` group."""
    return TemplateBackend()


def hartigan_testkit_adapters() -> list:
    """hartigan's own testkit adapter of the algorithm, on this backend."""
    from hartigan._testkit_adapters import hartigan_testkit_adapters as cpu_adapters

    out = []
    for a in cpu_adapters():
        if a.id != "hartigan.sequential":
            continue
        a.id = "hartigan_template_backend.sequential"
        a.package = "hartigan_template_backend"
        a.fixed = dict(a.fixed, backend="template")
        a.capabilities = dataclasses.replace(a.capabilities, notes="template backend")
        out.append(a)
    return out
