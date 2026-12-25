# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Hartigan-Wong flavour oracle tests (fixtures/hw_flavours, FLAVOURS.md).

For every switch combination an adapter declares in ``hw_variants``, every
flavour fixture run (all R-fixture inputs plus the minimal difference inputs)
must be reproduced: identical labels, ``n_iter`` == the oracle's iteration
index, ``converged`` == (oracle ifault 0).  Oracle runs ending with an error
(ifault 1, 3) require ``ValueError`` from adapters whose policy is
``"error"``; rounding-dominated runs (ifault 4) need
``r_compatible_qtran_cap`` (as do the minimal inputs flagged
``rounding_sensitive``); runs stopped by the oracle's safety cap (ifault 5:
the uncapped quick-transfer stage cycles forever) are not compared.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from hartigan_testkit import Unsupported
from hartigan_testkit.fixtures import hw_flavour_cases, load_hw_case
from hartigan_testkit.hw_variants import VARIANTS, variant_key

pytestmark = pytest.mark.hk_oracle

CASES = hw_flavour_cases()
KEYS = [variant_key(v) for v in VARIANTS]


@pytest.mark.skipif(not CASES, reason="fixtures/hw_flavours not found")
@pytest.mark.parametrize("variant", KEYS)
def test_hw_flavour(hk_adapter, variant):
    cap = hk_adapter.capabilities
    if variant not in cap.hw_variants:
        pytest.skip(f"[hk-skip {hk_adapter.id} capability] hw_variants: {variant}")
    bad, n = [], 0
    for name in CASES:
        c = load_hw_case(name)
        if c.meta.get("rounding_sensitive") and not cap.r_compatible_qtran_cap:
            continue  # outcome decided by rounding / near-ties (see FLAVOURS.md)
        for r in c.runs:
            if r.variant != variant:
                continue
            kw = dict(init_centers=c.init_centers, max_iter=r.iter_max, order="index")
            if r.ifault in (1, 3):
                if r.ifault == 1:
                    must_raise = cap.empty_init_cluster == "error"
                elif c.k == 1:
                    must_raise = not cap.k1
                else:  # k >= n
                    must_raise = cap.k_equals_n == "error"
                if not must_raise:
                    continue
                n += 1
                try:
                    hk_adapter.fit(c.X, c.k, **kw)
                    bad.append(f"{name}/it{r.iter_max}: no ValueError (oracle ifault {r.ifault})")
                except ValueError:
                    pass
                continue
            if r.ifault == 5 or (r.ifault == 4 and not cap.r_compatible_qtran_cap):
                continue
            n += 1
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = hk_adapter.fit(c.X, c.k, **kw)
            except Unsupported as exc:
                pytest.skip(f"[hk-skip {hk_adapter.id} unsupported] {exc}")
            lab = np.asarray(res["labels"])
            msg = []
            if not np.array_equal(lab, r.labels):
                msg.append(f"{int((lab != r.labels).sum())} labels")
            if int(res["n_iter"]) != r.niter:
                msg.append(f"n_iter {res['n_iter']} vs {r.niter}")
            if bool(res["converged"]) != r.converged:
                msg.append(f"converged {res['converged']} vs ifault {r.ifault}")
            if msg:
                bad.append(f"{name}/it{r.iter_max}: " + ", ".join(msg))
    assert n > 0
    assert not bad, f"{len(bad)} of {n} runs differ:\n" + "\n".join(bad)
