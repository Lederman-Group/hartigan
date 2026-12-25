# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""The Hartigan-Wong switch matrix (see hw_switch_matrix.py): 36 combinations
of quick_transfer x live_sets x qtran_cap x tie_tol on every fixture input;
bit-equality with the run-only oracle build of the published program where
it is available (tie_tol = 0), properties otherwise.
"""

import pytest

from hw_switch_matrix import COMBOS, combo_id, inputs, oracle_module, run_combo

fx = pytest.importorskip("hartigan_testkit.fixtures")
if fx.fixtures_dir(required=False) is None or not fx.hw_flavour_cases():
    pytest.skip("oracle fixtures not available", allow_module_level=True)

_ORACLE = oracle_module()
_CASES = inputs()


@pytest.mark.parametrize("combo", COMBOS, ids=combo_id)
def test_switch_combination(combo):
    out = run_combo(combo, _ORACLE, _CASES)
    assert out.terminated == out.runs == len(_CASES)
    assert not out.failures, "\n".join(out.failures[:20])
    if combo[3] == "0" and _ORACLE is not None:
        assert out.oracle_equal == out.oracle_compared == out.runs
