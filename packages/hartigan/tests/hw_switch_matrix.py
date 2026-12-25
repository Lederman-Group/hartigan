# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Hartigan-Wong switch matrix: every combination of

    quick_transfer {on, off} x live_sets {exact, burkardt, off}
    x qtran_cap {None, "r", 50} x tie_tol {0, robust}

on every fixture input of the repository (``fixtures/r_kmeans`` inputs and the
minimal inputs of ``fixtures/hw_flavours``, each with its ``iter.max``
values).

All runs go through the developer API :func:`hartigan._dev.hartigan_wong`.

The switch matrix is tested in three places, each against a different oracle
(not duplicates): here (the run-only 1979 oracle build and result
properties), ``hartigan-wong/tests/test_switch_matrix.py`` (the literal
specification model) and the testkit's ``hartigan.hw[...]`` /
``hartigan_wong.hw[...]`` adapters (``hartigan_testkit.hw_variants``).

* ``tie_tol = 0`` (the published decision rules; raw coordinates, no finish,
  no cycle detection): **bit-equality**
  with the run-only oracle build of the published program (black box, not
  distributed; ``$HK_ORACLE_DIR``, skipped without it) with the same switches --
  labels, iteration index and fault code (oracle fault 1 <-> the package's
  restart from the repaired partition; 3 <-> the trivial k = 1 / k = n path;
  oracle safety stops are run with the same 1000 n step limit as ours).
* ``tie_tol = robust`` (the robustness machinery of ``"hartigan-wong"``:
  rigorous transfer test, cycle detection, exact finish, centred data): no oracle
  exists; **properties**: termination, Hartigan-Wong iterations <= max_iter,
  an exactly verified Hartigan fixed point unless max_iter was reached, SSE not above
  the initial partition's, and the warnings.

Both: the risky-setting ``UserWarning`` is emitted iff the documented rule
says so, and a ``ConvergenceWarning`` iff the run did not converge.

Run as a script to print the markdown matrix (``--out FILE`` to write it).
"""

from __future__ import annotations

import itertools
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from hartigan._dev import hartigan_wong

QT = (True, False)
LIVE = ("exact", "burkardt", "off")
CAP = (None, "r", 50)
TIE = ("0", "robust")
COMBOS = list(itertools.product(QT, LIVE, CAP, TIE))


def combo_id(c) -> str:
    qt, live, cap, tie = c
    return f"qt={int(qt)},live={live},cap={cap if cap is not None else 'none'},tie={tie}"


def risky(qt: bool, live: str, cap, tie: str, finish: str) -> bool:
    """The documented rule of the UserWarning (README / DESIGN.md)."""
    if tie == "0":
        if qt and cap is None:
            return True
        if not qt or live == "off":
            return True
    return live == "burkardt" and finish != "polish"


def oracle_module():
    """The oracle wrapper, or None if it is not available (``$HK_ORACLE_DIR``)."""
    try:
        from hartigan_testkit.fixtures import oracle_dir

        d = oracle_dir()
        if d is None:
            return None
        path = str(d)
        if path not in sys.path:
            sys.path.insert(0, path)
        import hw_oracle  # type: ignore[import-not-found]

        hw_oracle.run_as136(np.array([[0.0], [1.0], [3.0]]), np.array([[0.0], [3.0]]), 2)
        return hw_oracle
    except Exception:
        return None


def inputs():
    """(name, X, init_centers, k, iter_max) for every fixture input."""
    from hartigan_testkit.fixtures import hw_flavour_cases, load_hw_case

    out = []
    for name in hw_flavour_cases():
        c = load_hw_case(name)
        for it in sorted({r.iter_max for r in c.runs}):
            out.append((name, c.X, c.init_centers, c.k, it))
    return out


@dataclass
class Outcome:
    runs: int = 0
    oracle_equal: int = 0
    oracle_compared: int = 0
    fixed_point: int = 0
    fixed_point_checked: int = 0
    monotone: int = 0
    terminated: int = 0
    warnings_ok: int = 0
    faults: dict = field(default_factory=dict)
    failures: list = field(default_factory=list)
    seconds: float = 0.0

    def ok(self) -> bool:
        return not self.failures


def switches(qt, live, cap, tie) -> dict:
    sw = dict(quick_transfer=qt, live_sets=live, qtran_cap=cap)
    if tie == "0":
        return dict(sw, tie_tol=0.0, cycle_detection=False, finish="certify", center=False)
    return dict(sw, tie_tol="rigorous", cycle_detection=True, finish="polish", center=True)


def _fit(X, C, k, it, qt, live, cap, tie):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = hartigan_wong(X, k, C, max_iter=it, **switches(qt, live, cap, tie))
    return res, w


def run_combo(c, oracle=None, cases=None) -> Outcome:
    from hartigan_testkit.checks import hartigan_violations

    qt, live, cap, tie = c
    out = Outcome()
    t0 = time.time()
    for name, X, C, k, it in cases if cases is not None else inputs():
        tag = f"{name}/it{it}"
        out.runs += 1
        try:
            res, w = _fit(X, C, k, it, qt, live, cap, tie)
        except Exception as exc:  # pragma: no cover - reported in the matrix
            out.failures.append(f"{tag}: {type(exc).__name__}: {exc}")
            continue
        out.terminated += 1
        f = res["ifault"]
        out.faults[f] = out.faults.get(f, 0) + 1
        hw_iter = res["iter"]
        finish = res["config"]["finish"]
        # --- warnings ---------------------------------------------------------
        user = [x for x in w if x.category is UserWarning]
        conv = [x for x in w if issubclass(x.category, ConvergenceWarning)]
        want_user = risky(qt, live, cap, tie, finish)
        want_conv = f in (2, 4, 5, 6) or not res["converged"]
        if bool(user) == want_user and bool(conv) == want_conv:
            out.warnings_ok += 1
        else:
            out.failures.append(
                f"{tag}: warnings user={len(user)} (want {want_user}) "
                f"conv={len(conv)} (want {want_conv}, ifault {f})"
            )
        # --- termination within max_iter ---------------------------------------
        if f != 3 and not (1 <= hw_iter <= it + 1 and (hw_iter == it + 1) == (f == 2)):
            out.failures.append(f"{tag}: iter {hw_iter} / max_iter {it} / ifault {f}")
        # --- SSE not above the initial partition's ------------------------------
        d0 = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)
        lab0 = d0.argmin(1)
        sse0 = sum(
            float(((X[lab0 == j] - X[lab0 == j].mean(0)) ** 2).sum())
            for j in range(k)
            if np.any(lab0 == j)
        )
        if res["restarted"] or f == 3 or res["inertia"] <= sse0 * (1 + 1e-9) + 1e-12:
            out.monotone += 1
        else:
            out.failures.append(f"{tag}: inertia {res['inertia']} > initial SSE {sse0}")
        # --- fixed point (exact live-set tests / robust finish) -----------------
        expect_fp = f == 0 and (live != "burkardt" or finish == "polish") and k > 1
        if tie == "robust":
            # robust: verified fixed point whenever it reports convergence; it
            # converges unless the max_iter budget (shared by the Hartigan-Wong
            # phase and the exact finish, n_iter <= max_iter) runs out
            expect_fp = res["converged"] and k > 1
            if res["n_iter"] > it:
                out.failures.append(f"{tag}: n_iter {res['n_iter']} > max_iter {it}")
            if f in (0, 3, 4, 5, 6) and not res["converged"] and res["n_iter"] < it:
                out.failures.append(f"{tag}: robust run not converged (ifault {f})")
        if expect_fp:
            out.fixed_point_checked += 1
            viol = hartigan_violations(X, res["labels"], k)  # exact
            if not viol.any():
                out.fixed_point += 1
            elif tie == "robust" or live != "burkardt":
                out.failures.append(f"{tag}: {int(viol.sum())} improving transfers at the end")
        # --- oracle bit-equality ------------------------------------------------
        if tie == "0" and oracle is not None:
            o = oracle.run_as136(
                X,
                C,
                it,
                qt=int(qt),
                live=live,
                cap=cap if cap is not None else None,
                safety=1000,
            )
            out.oracle_compared += 1
            of = o["ifault"]
            if of == 1:
                same = res["restarted"]
            elif of == 3:
                same = f == 3
            elif of == 5:
                same = f == 5
            else:
                same = (
                    of == f
                    and np.array_equal(res["labels"], o["labels"])
                    and min(hw_iter, it) == o["niter"]
                )
            if same:
                out.oracle_equal += 1
            else:
                out.failures.append(
                    f"{tag}: oracle ifault {of} niter {o['niter']} vs ifault {f} iter {hw_iter}"
                    + (
                        f", {int((res['labels'] != o['labels']).sum())} labels differ"
                        if o.get("labels") is not None
                        else ""
                    )
                )
    out.seconds = time.time() - t0
    return out


def markdown(results: dict) -> str:
    lines = [
        "| quick_transfer | live_sets | qtran_cap | tie_tol | runs | oracle bit-equal | "
        "verified fixed point | SSE <= initial | warnings as documented | faults | result |",
        "|---|---|---|---|---:|---|---|---|---|---|---|",
    ]
    for c, o in results.items():
        qt, live, cap, tie = c
        orc = f"{o.oracle_equal}/{o.oracle_compared}" if o.oracle_compared else "no oracle"
        fp = f"{o.fixed_point}/{o.fixed_point_checked}"
        faults = ", ".join(f"{k}: {v}" for k, v in sorted(o.faults.items()))
        lines.append(
            f"| {'on' if qt else 'off'} | {live} | {cap if cap is not None else 'None'} | "
            f"{tie} | {o.runs} | {orc} | {fp} | {o.monotone}/{o.runs} | "
            f"{o.warnings_ok}/{o.runs} | {faults} | {'pass' if o.ok() else 'FAIL'} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    orc = oracle_module()
    cases = inputs()
    res = {}
    for c in COMBOS:
        res[c] = run_combo(c, orc, cases)
        o = res[c]
        print(f"{combo_id(c)}: {'pass' if o.ok() else 'FAIL'} ({o.seconds:.1f}s)", flush=True)
        for f in o.failures[:10]:
            print("   ", f, flush=True)
    md = markdown(res)
    print(md)
    if args.out:
        args.out.write_text(md + "\n")
