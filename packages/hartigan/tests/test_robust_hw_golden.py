# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Golden tests of the robust Hartigan-Wong rule (preset ``"hartigan-wong"``
v1, DESIGN.md §3.1(e)).

``tests/data/robust_hw_golden.npz`` (generator: ``make_robust_hw_golden.py``
next to it) holds inputs and recorded outputs of the engine:

* ``stay_*`` -- the scan's best candidate is not certainly better than
  staying, another tested candidate is: the point stays (no rescue);
* ``thr_*`` / ``rho_*`` / ``qt_*`` -- adjacent inputs at which one
  optimal-transfer / quick-transfer decision flips (``rho_*``: the point
  sits at the candidate's centre, so the candidate's error radius decides);
  a change of a bound constant or of the evaluation order typically moves
  some of these flips; ``*_full``: the same inputs with the preset's
  switches (quick transfer, ``finish="polish"``);
* ``nat*`` -- the public preset on data with outliers and near-duplicates,
  float64 and float32.

Two checks:

1. the core reproduces the stored outputs (another implementation can be
   checked by loading the file the same way);
2. the decisions at the flip points follow from DESIGN.md §3.1(e) *as
   written*: a direct evaluation of the formulas of the document
   (``_Spec``, written from the text, not from the engine) must agree.  This
   keeps the document exact.
"""

from __future__ import annotations

import importlib
import json
import math
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

DATA = Path(__file__).parent / "data" / "robust_hw_golden.npz"


def _load():
    z = np.load(DATA)
    cases = json.loads(bytes(z["cases.json"]).decode())
    return z, cases


Z, CASES = _load()


def _inp(name: str, key: str) -> np.ndarray:
    return Z[f"{CASES[name]['inputs']}/{key}"]


def test_golden_file_is_complete():
    fam: dict[str, int] = {}
    for name in CASES:
        f = name.split("_")[0].rstrip("0123456789")
        fam[f] = fam.get(f, 0) + 1
    assert fam == {"stay": 20, "thr": 60, "rho": 24, "qt": 4, "nat": 9}
    # the 'stay' construction really leaves the point in place (certify) ...
    stays = [n for n in CASES if n.startswith("stay") and n.endswith("certify")]
    assert sum(int(Z[f"{n}/labels"][0]) == 0 for n in stays) == 8
    # ... and both flip families contain both sides
    for n in CASES:
        if n.startswith(("thr", "rho", "qt")) and n.endswith(("_stay", "_move")):
            assert (int(Z[f"{n}/labels"][0]) != 0) == n.endswith("_move")


def _exact_sse(X: np.ndarray, labels: np.ndarray) -> float:
    tot = Fraction(0)
    for j in np.unique(labels):
        for col in X[labels == j].T:
            s1 = sum(map(Fraction, col.tolist()))
            tot += sum(Fraction(v) ** 2 for v in col.tolist()) - s1 * s1 / len(col)
    return float(tot)


def _run(name: str) -> dict:
    case = CASES[name]
    call = dict(case["call"])
    X = _inp(name, "X")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if call.pop("api") == "dev":
            dev = importlib.import_module("hartigan._dev")
            lab0 = _inp(name, "labels0")
            r = dev.hartigan_wong(
                X,
                int(lab0.max()) + 1,
                labels=lab0,
                tie_tol="rigorous",
                cycle_detection=True,
                live_sets="exact",
                qtran_cap="r",
                **call,
            )
            info = r["info"]
            return dict(
                labels=np.asarray(r["labels"]),
                inertia=float(r["inertia"]),
                iter=int(r["iter"]),
                ifault=int(r["ifault"]),
                n_iter=int(r["n_iter"]),
                converged=bool(r["converged"]),
                hartigan_stable=bool(r["hartigan_stable"]),
                n_optimal_transfers=int(info["n_optimal_transfers"]),
                n_quick_transfers=int(info["n_quick_transfers"]),
                n_polish=int(info.get("n_polish", 0)),
            )
        est = importlib.import_module("hartigan").HartiganKMeans
        C0 = _inp(name, "centers0")
        km = est(len(C0), algorithm="hartigan-wong", init=C0, n_init=1, n_threads=1, **call).fit(X)
        fi = km.fit_info_
        assert fi["hartigan_wong"]["preset"] == "hartigan-wong/v1"
        return dict(
            labels=np.asarray(km.labels_),
            inertia=float(km.inertia_),
            iter=int(fi["iter"]),
            ifault=int(fi["ifault"]),
            n_iter=int(km.n_iter_),
            converged=bool(km.converged_),
            hartigan_stable=bool(km.hartigan_stable_),
            n_optimal_transfers=int(fi["n_optimal_transfers"]),
            n_quick_transfers=int(fi["n_quick_transfers"]),
            n_polish=int(fi.get("n_polish", 0)),
        )


@pytest.mark.parametrize("name", sorted(CASES))
def test_reproduces_golden(name):
    got = _run(name)
    exp = CASES[name]["expect"]
    np.testing.assert_array_equal(got.pop("labels"), Z[f"{name}/labels"], err_msg=name)
    # the file stores the engine's SSE (centred coordinates; it cancels next to
    # the 1e6 outliers of the c1 cases); the returned inertia is computed from
    # the original X: compare it with the exact SSE of the (golden) labels
    inertia = got.pop("inertia")
    exact = _exact_sse(_inp(name, "X"), Z[f"{name}/labels"])
    assert math.isclose(inertia, exact, rel_tol=1e-14), (name, inertia, exact)
    assert math.isclose(inertia, exp["inertia"], rel_tol=1e-12), (name, inertia, exp["inertia"])
    assert got == {k: v for k, v in exp.items() if k != "inertia"}, name


def test_float32_equals_float64_of_the_same_values():
    for j in range(3):
        a, b = CASES[f"nat{j}_float32"]["expect"], CASES[f"nat{j}_f32asf64"]["expect"]
        assert a == b
        np.testing.assert_array_equal(Z[f"nat{j}_float32/labels"], Z[f"nat{j}_f32asf64/labels"])


# ---------------------------------------------------------------------------
# DESIGN.md §3.1(e), evaluated from the text
# ---------------------------------------------------------------------------
U = 2.0**-53


class _Spec:
    """State of the robust engine after the start from a partition, with the
    constants, error radii and rule of DESIGN.md §3.1(e).  Plain Python
    floats (binary64, round to nearest, no FMA)."""

    def __init__(self, X: np.ndarray, labels: np.ndarray, center: bool):
        from hartigan._dispatch import core

        X = np.ascontiguousarray(X)
        mu = np.asarray(core.column_mean(X, 1), dtype=np.float64) if center else 0.0
        self.X = X.astype(np.float64) - mu  # fl(fl64(x) - mu), float32 or float64
        n, d = self.X.shape
        self.p = [int(v) for v in labels]
        self.k = max(self.p) + 1
        # 1. constants
        self.sd = math.sqrt(d) * (1.0 + 2.0**-51)
        self.g = ((d + 8) * U) * 1.01
        self.gm, self.gp = 1.0 - self.g, 1.0 + self.g
        self.td = (d + 1) * 2.0**-1070
        Xm = float(np.abs(self.X).max())
        self.sigma = ((2.0 * U * self.sd) * Xm) * (1.0 + 2.0**-10) if center else 0.0
        # [HW-5]: member sums in increasing point order, one division
        self.n = [0] * self.k
        S = np.zeros((self.k, d))
        for i in range(n):
            S[self.p[i]] += self.X[i]
            self.n[self.p[i]] += 1
        self.C = [S[l] / float(self.n[l]) for l in range(self.k)]
        # 2. start radii
        self.e = []
        for l in range(self.k):
            nu = self.n[l] * U
            gam = nu / (1.0 - nu)
            M = float(np.abs(self.C[l]).max())
            self.e.append((self.sd * ((U * M) + (gam * Xm))) * (1.0 + 2.0**-10))

    def D(self, i: int, l: int) -> float:  # [HW-1]
        s = 0.0
        for xq, cq in zip(self.X[i].tolist(), self.C[l].tolist(), strict=True):
            t = xq - cq
            s += t * t
        return s

    def ins(self, l):
        return self.n[l] / (self.n[l] + 1.0)

    def rem(self, l):
        return self.n[l] / (self.n[l] - 1.0)

    def rho(self, l):
        return self.e[l] + self.sigma

    # 3. cost bounds
    def cost_lo(self, f, D, l):
        s = math.sqrt(max(D - self.td, 0.0)) * self.gm - self.rho(l)
        return (f * (1.0 - 2.0**-49)) * (s * s) if s > 0.0 else 0.0

    def cost_hi(self, f, D, l):
        s = math.sqrt(D + self.td) * self.gp + self.rho(l) * (1.0 + 2.0**-51)
        return (f * (1.0 + 2.0**-49)) * (s * s)

    # 4. the rule (tau = 0)
    def move(self, i, a, b) -> bool:
        return self.cost_hi(self.ins(b), self.D(i, b), b) < self.cost_lo(
            self.rem(a), self.D(i, a), a
        )

    def second(self, i) -> int:  # start from a partition: nearest other mean
        a = self.p[i]
        return min((l for l in range(self.k) if l != a), key=lambda l: (self.D(i, l), l))

    def scan(self, i) -> int:  # [HW-8] 2-4, first pass (every cluster live)
        a = self.p[i]
        b = q0 = self.second(i)
        R = self.D(i, b) * self.ins(b)
        for l in range(self.k):
            if l in (a, q0):
                continue
            Dl = self.D(i, l)
            if Dl < R / self.ins(l):
                R, b = Dl * self.ins(l), l
        return b

    def transfer(self, i, a, b):  # [HW-9] and the radius update of 2.
        x = self.X[i]
        na, nb = float(self.n[a]), float(self.n[b])
        M0a, M0b = float(np.abs(self.C[a]).max()), float(np.abs(self.C[b]).max())
        self.C[a] = ((self.C[a] * na) - x) / (na - 1.0)
        self.C[b] = ((self.C[b] * nb) + x) / (nb + 1.0)
        M1a, M1b = float(np.abs(self.C[a]).max()), float(np.abs(self.C[b]).max())
        fa, fb = na / (na - 1.0), nb / (nb + 1.0)
        us = U * self.sd
        self.e[a] = ((self.e[a] * fa) + (us * ((M0a * fa) + (2.0001 * M1a)))) * (1.0 + 2.0**-20)
        self.e[b] = ((self.e[b] * fb) + (us * ((M0b * fb) + (2.0001 * M1b)))) * (1.0 + 2.0**-20)
        self.n[a] -= 1
        self.n[b] += 1
        self.p[i] = b


def _flip_cases(prefix):
    return sorted(n for n in CASES if n.startswith(prefix) and n.endswith(("_stay", "_move")))


@pytest.mark.parametrize("name", _flip_cases("thr") + _flip_cases("rho"))
def test_design_formulas_decide_optimal_transfer_flip(name):
    """First optimal-transfer visit of point 0 (nothing moved before it)."""
    s = _Spec(_inp(name, "X"), _inp(name, "labels0"), CASES[name]["call"]["center"])
    b = s.scan(0)
    assert s.move(0, 0, b) == name.endswith("_move")


@pytest.mark.parametrize("name", _flip_cases("qt"))
def test_design_formulas_decide_quick_transfer_flip(name):
    """Point 0 stays at its optimal visit (q_0 := B); P certainly leaves B
    for C later in the pass (propagated radius of B); the first quick visit
    of point 0 then decides with the rule (and the published strict test)."""
    X, lab0 = _inp(name, "X"), _inp(name, "labels0")
    s = _Spec(X, lab0, CASES[name]["call"]["center"])
    B = 1
    assert s.scan(0) == B and not s.move(0, 0, B)
    P = int(np.flatnonzero(lab0 == B)[-1])
    assert s.scan(P) == 2 and s.move(P, B, 2)
    s.transfer(P, B, 2)
    strict = s.D(0, B) < (s.D(0, 0) * s.rem(0)) / s.ins(B)
    assert (strict and s.move(0, 0, B)) == name.endswith("_move")


@pytest.mark.parametrize("name", sorted(n for n in CASES if n.startswith("stay")))
def test_design_formulas_stay_construction(name):
    """Where the engine keeps point 0 at its first visit, the scan's best
    B is not certainly better; for gaps >= 1e-8 the other candidate L is
    (DESIGN.md §3.1(e) 5: the point stays all the same, no rescue); at
    gap 1e-10 neither is."""
    s = _Spec(_inp(name, "X"), _inp(name, "labels0"), CASES[name]["call"]["center"])
    b = s.scan(0)
    assert b == 1
    if not CASES[name]["note"].startswith("point 0 stays"):  # contrast: B certain
        assert s.move(0, 0, 1)
        return
    assert not s.move(0, 0, 1)
    assert s.move(0, 0, 2) == ("gap1e-10" not in name)
