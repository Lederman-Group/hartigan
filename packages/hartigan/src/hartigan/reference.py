# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Slow pure-Python / NumPy reference implementations.

These follow the compiled algorithms decision-for-decision (same visiting
orders, same random streams via a pure-Python replica of the core's
xoshiro256** generator and of its counter-based stream derivation
:func:`derive_seed`) and serve three purposes:

* executable specification and cross-check for the test-suite,
* the "naive NumPy Hartigan" baseline of the benchmarks,
* reading the exact rules of the engine.  For the algorithm itself in
  plain NumPy, see docs/plain-hartigan.md ("Hartigan's method in 30 lines").

They are O(n k d) Python-level loops per epoch: use only for small problems.
All functions take an initial partition ``labels`` (every cluster non-empty)
and return ``(labels, centers, info)``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

__all__ = [
    "Rng",
    "derive_seed",
    "hartigan_classify",
    "hartigan_violations",
    "hartigan_wong",
    "hogwild",
    "permutation",
    "sequential_hartigan",
    "smartigan",
    "sse",
]

_M64 = (1 << 64) - 1


class Rng:
    """Bit-exact replica of the core's RNG: xoshiro256** seeded by splitmix64
    (both Blackman & Vigna), bounded draws by Lemire's method."""

    def __init__(self, seed: int) -> None:
        x = seed & _M64
        s = []
        for _ in range(4):
            x = (x + 0x9E3779B97F4A7C15) & _M64
            z = x
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M64
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M64
            s.append(z ^ (z >> 31))
        self.s = s

    @staticmethod
    def _rotl(x: int, k: int) -> int:
        return ((x << k) | (x >> (64 - k))) & _M64

    def next(self) -> int:
        s = self.s
        result = (self._rotl((s[1] * 5) & _M64, 7) * 9) & _M64
        t = (s[1] << 17) & _M64
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = self._rotl(s[3], 45)
        return result

    def uniform(self) -> float:
        return (self.next() >> 11) * (1.0 / 9007199254740992.0)

    def bounded(self, n: int) -> int:
        """Lemire's multiply-shift method (replica of ``Rng::bounded``)."""
        m = self.next() * n
        if (m & _M64) < n:
            threshold = ((1 << 64) - n) % n
            while (m & _M64) < threshold:
                m = self.next() * n
        return m >> 64

    def shuffle(self, a: list[int] | np.ndarray) -> None:
        for i in range(len(a) - 1, 0, -1):
            j = self.bounded(i + 1)
            a[i], a[j] = a[j], a[i]


def _splitmix64(x: int) -> tuple[int, int]:
    x = (x + 0x9E3779B97F4A7C15) & _M64
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M64
    return x, z ^ (z >> 31)


def derive_seed(key: int, counter: int) -> int:
    """Seed of stream ``counter`` of the 64-bit stream key ``key`` (replica of
    ``hkc_derive_seed`` in ``_hk_kernels.h``)."""
    _, a = _splitmix64(key & _M64)
    y = a ^ ((counter * 0xD1B54A32D192ED03 + 0x632BE59BD9B4E019) & _M64)
    _, z = _splitmix64(y)
    return z


def permutation(key: int, counter: int, n: int) -> list[int]:
    """Visiting order of pass ``counter`` (0-based) for ``order="reshuffle"``."""
    p = list(range(n))
    Rng(derive_seed(key, counter)).shuffle(p)
    return p


# ---------------------------------------------------------------------------
# shared state: double-double cluster sums and the rigorous transfer test
# (replica of the cluster state and transfer test of the compiled core; DESIGN.md §3.1)
# ---------------------------------------------------------------------------
_U = 2.0**-53
_ETA = 2.0**-30
_LAM = 2.0**-1074  # the smallest subnormal: absolute terms for underflow


def _two_sum(a: Any, b: Any) -> tuple[Any, Any]:
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


class _State:
    def __init__(
        self,
        X: np.ndarray,
        w: np.ndarray | None,
        labels: np.ndarray,
        k: int,
        shifted: bool = False,
    ) -> None:
        self.X = np.asarray(X, dtype=np.float64)
        self.n, self.d = self.X.shape
        self.weighted = w is not None
        self.w = np.ones(self.n) if w is None else np.asarray(w, dtype=np.float64)
        self.labels = np.array(labels, dtype=np.int64)
        self.k = k
        n, d = self.n, self.d
        self.Xm = float(np.abs(self.X).max()) if self.X.size else 0.0
        self.Pm = float(np.abs(self.w[:, None] * self.X).max()) if self.X.size else 0.0
        self.wmax = float(self.w.max()) if self.weighted else 1.0
        m = 3.0 * n + 16.0
        self.mu2n = (m * _U) * (m * _U) * float(n) * 1.01
        self.dWc = self.mu2n * self.wmax + _LAM
        self.sqd = float(np.sqrt(float(d))) * (1.0 + 4.0 * _U)
        self.g = (float(d) + 8.0) * _U * 1.01
        self.glo, self.ghi = 1.0 - self.g, 1.0 + self.g
        self.glo2, self.ghi2 = self.glo * self.glo, self.ghi * self.ghi
        self.tiny = (float(d) + 1.0) * 2.0**-1070
        self.shift_term = 2.0 * _U * self.Xm if shifted else 0.0
        self.C: np.ndarray = np.zeros((k, d))
        self.W: np.ndarray = np.zeros(k)
        self.cnt: np.ndarray = np.zeros(k, dtype=np.int64)
        self.rho = np.zeros(k)
        self.rfi = np.zeros(k)
        self._fresh = True
        self.recompute()

    # -- error radius of a centroid, relative error of its insertion factors --
    def _set_bounds(self, j: int, cmax: float) -> None:
        Wj = float(self.W[j])
        rf = 16.0 * _U
        if not self.weighted:
            r = 3.0 * _U * cmax + self.mu2n * self.Pm / Wj
        else:
            dW = _U * Wj + self.dWc
            if not dW <= 0.25 * Wj:
                self.rho[j] = self.rfi[j] = np.inf
                return
            cnt = float(self.cnt[j])
            r = (
                4.0 * _U * cmax
                + (self.mu2n * self.Pm + _U * cnt * self.Pm + (cnt + 4.0 + self.wmax) * _LAM) / Wj
                + cmax * self.mu2n * self.wmax / Wj
            ) / (1.0 - dW / Wj)
            rf += 2.0 * dW / Wj
        self.rho[j] = self.sqd * (r + self.shift_term) * (1.0 + 2.0**-10)
        self.rfi[j] = rf

    def _refresh(self, j: int) -> None:
        if self.cnt[j] <= 0:
            return
        self.C[j] = (self.S[j] + self.Slo[j]) / self.W[j]
        self._set_bounds(j, float(np.abs(self.C[j]).max()))

    def recompute(self) -> bool:
        """Recompute statistics from the labels (TwoSum over the members in
        index order); True if centroids, weights or counts changed."""
        old = None if self._fresh else (self.C.copy(), self.W.copy(), self.cnt.copy())
        self._fresh = False
        k, d = self.k, self.d
        self.S = np.zeros((k, d))
        self.Slo = np.zeros((k, d))
        self.Whi = np.zeros(k)
        self.Wlo = np.zeros(k)
        self.cnt = np.bincount(self.labels, minlength=k).astype(np.int64)
        for i in range(self.n):  # index order, like the core
            a = self.labels[i]
            self.S[a], e = _two_sum(self.S[a], self.w[i] * self.X[i])
            self.Slo[a] += e
            if self.weighted:
                self.Whi[a], ew = _two_sum(self.Whi[a], self.w[i])
                self.Wlo[a] += ew
        if not self.weighted:
            self.Whi = self.cnt.astype(np.float64)
        self.W = self.Whi + self.Wlo
        for j in range(k):
            self._refresh(j)
        if old is None:
            return True
        return not (
            np.array_equal(old[0], self.C)
            and np.array_equal(old[1], self.W)
            and np.array_equal(old[2], self.cnt)
        )

    def move(self, i: int, a: int, b: int) -> None:
        v = self.w[i] * self.X[i]
        self.S[a], e = _two_sum(self.S[a], -v)
        self.Slo[a] += e
        self.S[b], e = _two_sum(self.S[b], v)
        self.Slo[b] += e
        if self.weighted:
            self.Whi[a], e = _two_sum(self.Whi[a], -self.w[i])
            self.Wlo[a] += e
            self.Whi[b], e = _two_sum(self.Whi[b], self.w[i])
            self.Wlo[b] += e
            self.W[a] = self.Whi[a] + self.Wlo[a]
            self.W[b] = self.Whi[b] + self.Wlo[b]
        else:
            self.Whi[a] -= 1.0
            self.Whi[b] += 1.0
            self.W[a], self.W[b] = self.Whi[a], self.Whi[b]
        self.cnt[a] -= 1
        self.cnt[b] += 1
        self.labels[i] = b
        self._refresh(a)
        self._refresh(b)

    # -- bounds of exact costs (absolute terms: underflow, DESIGN.md 3.1) -------
    def sq_lo(self, D: float, r: float) -> float:
        s = float(np.sqrt(max(D - self.tiny, 0.0))) * self.glo - r
        if not s > 0.0:
            return 0.0
        s = s * s - _LAM
        return s if s > 0.0 else 0.0

    def sq_hi(self, D: float, r: float) -> float:
        s = float(np.sqrt(D + self.tiny)) * self.ghi + r * (1.0 + 4.0 * _U)
        return s * s

    def fac_abs(self, w: float) -> float:
        """Absolute error of a computed factor (underflow); 0 for unit weights."""
        return _LAM * (2.0 + w) if self.weighted else 0.0

    def cost_lo(self, f: float, rf: float, af: float, D: float, r: float) -> float:
        if not rf < 1.0:
            return 0.0
        c = f * (1.0 - rf) - af
        if not c > 0.0:
            return 0.0
        c = c * self.sq_lo(D, r) - _LAM
        return c if c > 0.0 else 0.0

    def cost_hi(self, f: float, rf: float, af: float, D: float, r: float) -> float:
        return (f * (1.0 + rf) + af) * self.sq_hi(D, r) + _LAM

    def abandon(self, f: float, rf: float, af: float, r: float, SH: float) -> float:
        c = f * (1.0 - rf) - af
        if not (rf < 1.0 and c > 0.0):
            return np.inf
        return (
            ((SH + 4.0 * _LAM) / c + 4.0 * _LAM + (r * r / _ETA + 2.0**-1044) + self.tiny)
            / (self.glo2 * (1.0 - _ETA))
            * (1.0 + 2.0**-30)
        )

    def rf_removal(self, a: int, w: float) -> float:
        if not self.weighted:
            return 16.0 * _U
        Wa = float(self.W[a])
        dW = _U * Wa + self.dWc
        rem = Wa - w
        if not rem > 4.0 * dW:
            return np.inf
        return 16.0 * _U + 2.0 * dW / rem

    def removal_factor(self, i: int) -> float:
        a = int(self.labels[i])
        if self.cnt[a] <= 1:
            return 0.0
        w = float(self.w[i])
        rem = float(self.W[a]) - w
        if not rem > 0:
            # the other members' weights are absorbed by rounding: the exact
            # factor is unknown, so no test decides the point
            return math.inf
        return w * (float(self.W[a]) / rem)

    def decide(self, i: int, rfac: float) -> tuple[int, bool]:
        """The rigorous transfer test: ``(target, undecided)``."""
        a = int(self.labels[i])
        fa = self.removal_factor(i)
        if fa == 0.0:
            return a, False
        w = float(self.w[i])
        dist = ((self.X[i] - self.C) ** 2).sum(axis=1)
        da = float(dist[a])
        rfa = self.rf_removal(a, w)
        af = self.fac_abs(w)
        ra = float(self.rho[a])
        SL = self.cost_lo(fa, rfa, af, da, ra)
        SH = self.cost_hi(fa, rfa, af, da, ra)
        thr = SL * rfac
        to, und, best = a, False, np.inf
        for j in range(self.k):
            if j == a:
                continue
            Wj = float(self.W[j])
            fac = w * (Wj / (Wj + w))
            rf, rj = float(self.rfi[j]), float(self.rho[j])
            if to == a:
                bound = self.abandon(fac, rf, af, rj, SH)
            else:  # the core's IEEE quotient (fac can underflow to 0)
                with np.errstate(divide="ignore", invalid="ignore"):
                    q = float(np.float64(min(best, thr)) / np.float64(fac))
                bound = q * (1.0 + 1e-12) + _LAM
            dj = float(dist[j])
            # j cannot leave the point undecided only by a finite comparison:
            # dj reaching a finite bound, or cost_lo_j >= SH with dj, SH finite
            excluded = (
                math.isfinite(dj) and math.isfinite(SH) and self.cost_lo(fac, rf, af, dj, rj) >= SH
            )
            if not dj < bound:
                if to == a and not und and not (dj >= bound and bound < np.inf) and not excluded:
                    und = True
                continue
            cost = fac * dj
            if thr < np.inf and cost < best and self.cost_hi(fac, rf, af, dj, rj) < thr:
                best, to = cost, j
                continue
            if to == a and not und and not excluded:
                und = True
        return to, (und and to == a)

    def costs(self, i: int) -> tuple[int, float, np.ndarray] | None:
        """(current cluster, removal cost, insertion costs) or None if pinned
        (computed values; used by Smartigan's relaxed rule)."""
        a = int(self.labels[i])
        fa = self.removal_factor(i)
        if fa == 0.0 or not float(self.W[a]) - float(self.w[i]) > 0:
            return None
        w = self.w[i]
        dist = ((self.X[i] - self.C) ** 2).sum(axis=1)
        stay = fa * dist[a]
        cost = (w * (self.W / (self.W + w))) * dist
        cost[a] = np.inf
        return a, stay, cost


def sse(X: np.ndarray, labels: np.ndarray, sample_weight: np.ndarray | None = None) -> float:
    """Weighted SSE of a partition w.r.t. its (weighted) means."""
    X = np.asarray(X, dtype=np.float64)
    w = np.ones(len(X)) if sample_weight is None else np.asarray(sample_weight, float)
    tot = 0.0
    for j in np.unique(labels):
        m = labels == j
        c = np.average(X[m], axis=0, weights=w[m])
        tot += float((w[m] * ((X[m] - c) ** 2).sum(1)).sum())
    return tot


def hartigan_classify(
    X: np.ndarray,
    labels: np.ndarray,
    sample_weight: np.ndarray | None = None,
    shifted: bool = False,
) -> np.ndarray:
    """Replica of the core's classification (codes 0 certainly stable,
    1 certainly improvable, 2 undecided) in the given coordinates."""
    from ._exact import check_labels

    lab = check_labels(labels, len(X))
    st = _State(X, sample_weight, lab, int(lab.max()) + 1, shifted)
    out = np.zeros(st.n, dtype=np.uint8)
    for i in range(st.n):
        to, und = st.decide(i, 1.0)
        out[i] = 1 if to != lab[i] else (2 if und else 0)
    return out


def hartigan_violations(
    X: np.ndarray,
    labels: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> np.ndarray:
    """Exact mask of points for which a single transfer strictly lowers the SSE
    (rational arithmetic, :mod:`hartigan._exact`)."""
    from ._exact import exact_violations

    return exact_violations(X, labels, None, sample_weight)


class _Orders:
    def __init__(self, mode: str, key: int, n: int) -> None:
        self.mode, self.key, self.n, self.ord, self.pass_ = mode, key, n, list(range(n)), 0

    def next(self) -> list[int]:
        if self.mode == "reshuffle" or (self.mode == "permutation" and self.pass_ == 0):
            self.ord = permutation(self.key, self.pass_, self.n)
        self.pass_ += 1
        return self.ord


def _exact_epochs(
    st: _State, order: str, key: int, budget: int, tie_tol: float, info: dict[str, Any]
) -> None:
    st.recompute()
    og = _Orders(order, key, st.n)
    rfac = 1.0 - tie_tol
    since = 0
    for _ep in range(budget):
        moves = 0
        for i in og.next():
            a = int(st.labels[i])
            b, _ = st.decide(i, rfac)
            if b != a:
                st.move(i, a, b)
                moves += 1
        info["n_iter"] += 1
        info["history_moves"].append(moves)
        info["history_sse"].append(sse(st.X, st.labels, st.w))
        since += moves
        if moves == 0:
            changed = since > 0 and st.recompute()
            since = 0
            if not changed:
                info["converged"] = True
                return
        elif since * 64 >= st.n:
            st.recompute()
            since = 0
    info["converged"] = False


def _info() -> dict[str, Any]:
    return {"n_iter": 0, "converged": False, "history_moves": [], "history_sse": []}


def sequential_hartigan(
    X: np.ndarray,
    labels: np.ndarray,
    k: int,
    *,
    sample_weight: np.ndarray | None = None,
    order: str = "index",
    order_key: int = 0,
    max_iter: int = 300,
    tie_tol: float = 0.0,
    shifted: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Exact sequential Hartigan (``algorithm="sequential"``, both engines)."""
    st = _State(X, sample_weight, labels, k, shifted)
    info = _info()
    _exact_epochs(st, order, order_key, max_iter, tie_tol, info)
    st.recompute()
    return st.labels.astype(np.int32), st.C, info


def smartigan(
    X: np.ndarray,
    labels: np.ndarray,
    k: int,
    *,
    sample_weight: np.ndarray | None = None,
    sweeps: int = 20,
    smartigan_key: int = 0,
    order_key: int = 0,
    star: bool = False,
    order: str = "reshuffle",
    max_iter: int = 300,
    tie_tol: float = 0.0,
    shifted: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Smartigan (Clément & Steinerberger), optionally followed by exact polish
    (within the remaining ``max_iter`` budget)."""
    st = _State(X, sample_weight, labels, k, shifted)
    info = _info()
    og = _Orders(order, smartigan_key, st.n)  # the paper reshuffles every sweep
    for t in range(min(sweeps, max_iter)):
        f = 1.5 - t / (2.0 * sweeps)
        moves = 0
        for i in og.next():
            r = st.costs(i)
            if r is None:
                continue
            a, stay, cost = r
            j = int(np.argmin(cost))
            if cost[j] <= f * stay:
                st.move(i, a, j)
                moves += 1
        info["n_iter"] += 1
        info["history_moves"].append(moves)
        st.recompute()
        if moves == 0:
            break
    if star:
        _exact_epochs(st, order, order_key, max_iter - info["n_iter"], tie_tol, info)
    st.recompute()
    return st.labels.astype(np.int32), st.C, info


def hogwild(
    X: np.ndarray,
    labels: np.ndarray,
    k: int,
    *,
    sample_weight: np.ndarray | None = None,
    batch_fraction: float = 0.75,
    patience: int | None = None,
    hogwild_key: int = 0,
    order_key: int = 0,
    finish: str = "certify",
    order: str = "reshuffle",
    max_iter: int = 300,
    tie_tol: float = 0.0,
    shifted: bool = False,
    stall_fraction: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Mini-batch ("hogwild") Hartigan with hold-outs (pass t draws from
    ``Rng(derive_seed(hogwild_key, t))``), then the paper's certificate loop
    (``finish="certify"``) or an exact polish (``"polish"``).  With
    ``stall_fraction > 0`` passes also end after ``max(patience, 3)``
    consecutive passes with at most ``floor(stall_fraction n)`` transfers
    (stagnation), followed by exact epochs."""
    st = _State(X, sample_weight, labels, k, shifted)
    n = st.n
    polish = finish == "polish"
    rfac = 1.0 - tie_tol
    info = _info()
    info["n_passes"] = 0
    B = max(1, int(np.ceil(batch_fraction * n)))
    B = min(B, max(1, n - k))
    peff = B / n
    if patience is None:
        patience = int(np.ceil(1.0 / peff**2)) if peff > 0.33 else 10
    quiet = since = few = 0
    few_moves = int(stall_fraction * n) if stall_fraction > 0 else -1
    stall = max(patience, 3)
    stalled = False
    for p in range(max_iter):
        rng = Rng(derive_seed(hogwild_key, p))
        ranks = [int(rng.bounded(int(st.cnt[c]))) if st.cnt[c] > 0 else -1 for c in range(k)]
        seen = [0] * k
        held = set()
        for i in range(n):
            c = int(st.labels[i])
            if seen[c] == ranks[c]:
                held.add(i)
            seen[c] += 1
        batch: list[int] = []  # selection sampling (Algorithm S), index order
        left = n - len(held)
        need = min(B, left)
        for i in range(n):
            if need == 0:
                break
            if i in held:
                continue
            if rng.bounded(left) < need:
                batch.append(i)
                need -= 1
            left -= 1
        new = [st.decide(i, rfac)[0] for i in batch]  # frozen state
        moves = 0
        for i, b in zip(batch, new, strict=True):
            a = int(st.labels[i])
            if b != a:
                st.move(i, a, b)
                moves += 1
        info["n_iter"] += 1
        info["n_passes"] += 1
        info["history_moves"].append(moves)
        since += moves
        if since * 64 >= n:
            st.recompute()
            since = 0
        quiet = quiet + 1 if moves == 0 else 0
        few = few + 1 if moves <= few_moves else 0
        if quiet >= patience:
            if polish:
                break
            st.recompute()
            if not any(st.decide(i, 1.0 - tie_tol)[0] != st.labels[i] for i in range(n)):
                info["converged"] = True
                st.recompute()
                return st.labels.astype(np.int32), st.C, info
            quiet = 0
        if few_moves >= 0 and few >= stall:
            stalled = True
            break
    if polish or stalled:
        _exact_epochs(st, order, order_key, max_iter - info["n_iter"], tie_tol, info)
    st.recompute()
    return st.labels.astype(np.int32), st.C, info


# ---------------------------------------------------------------------------
# Hartigan-Wong (1979), clean-room reference written from the behavioural
# specification specs/HARTIGAN_WONG_SPEC.md of the repository (requirement
# numbers [HW-x] below refer to it).  Plain Python floats are IEEE binary64
# without fused multiply-add, so every rounded operation is exactly the one
# the specification prescribes.
# ---------------------------------------------------------------------------
_NEVER = -math.inf  # stamp of a cluster that has not changed


def _sq_dists(x: np.ndarray, C: np.ndarray) -> np.ndarray:
    """[HW-1] δ(x, c) over the last axis: the squared coordinate differences
    summed left to right (``accumulate`` is sequential, unlike ``sum``;
    starting from +0 changes nothing as every term is >= +0)."""
    t = x - C
    return np.add.accumulate(t * t, axis=-1)[..., -1]


def _a_plus(n: int) -> float:
    """Insertion factor a⁺ = n ⊘ (n + 1)."""
    return float(n) / float(n + 1)


def _a_minus(n: int) -> float:
    """Removal factor a⁻ = n ⊘ (n − 1), n >= 2."""
    return float(n) / float(n - 1)


def _max_abs(c: np.ndarray) -> float:
    return float(np.abs(c).max())


def _member_means(X: np.ndarray, p: list[int], k: int) -> tuple[list[int], np.ndarray | None]:
    """[HW-5], [HW-20] Sizes and centres: the members summed in increasing
    point order, then one division by n_l.  Centres are None if a cluster
    is empty."""
    n = np.bincount(p, minlength=k)
    if not n.all():
        return n.tolist(), None
    S = np.zeros((k, X.shape[1]))
    for x, l in zip(X, p, strict=True):
        S[l] += x
    return n.tolist(), S / n[:, None]


def _withinss(X: np.ndarray, p: list[int], C: np.ndarray) -> np.ndarray:
    """[HW-20] W_l accumulated coordinate-major (j outer, members inner)."""
    lab = np.asarray(p)
    W = np.zeros(len(C))
    for l in range(len(C)):
        T = X[lab == l] - C[l]
        W[l] = np.add.accumulate((T * T).T.ravel())[-1]
    return W


def _hw_start(
    X: np.ndarray, labels: np.ndarray | None, k: int, Z: np.ndarray | None
) -> tuple[list[int], list[int], list[int], np.ndarray | None]:
    """(p, q, n, C): [HW-4]/[HW-5] from initial centres Z, or (extension)
    from a partition with q_i = the nearest *other* member mean.  Ties go
    to the lowest index (``argmin`` returns the first minimum)."""
    if labels is None:
        D = _sq_dists(X[:, None, :], Z[None, :, :])
        p = D.argmin(axis=1)
    else:
        p = np.asarray(labels, dtype=np.int64)
    n, C = _member_means(X, p.tolist(), k)
    if C is None:
        return p.tolist(), [], n, None
    if labels is not None:
        D = _sq_dists(X[:, None, :], C[None, :, :])
    D[np.arange(len(X)), p] = np.inf
    return p.tolist(), D.argmin(axis=1).tolist(), n, C


class _HWRadii:
    """The rigorous transfer test of DESIGN.md §3.1(e): an error radius
    e_l >= ‖ĉ_l − c_l‖ of every incremental centre (item 2) and the rule
    "transfer only if the exact SSE certainly decreases" (items 3-4)."""

    def __init__(self, X: np.ndarray, C: np.ndarray, n: list[int], shifted: bool, keep: float):
        d = X.shape[1]
        self.sd = math.sqrt(d) * (1.0 + 2.0**-51)
        g = ((d + 8) * _U) * 1.01
        self.g_lo, self.g_hi = 1.0 - g, 1.0 + g
        self.td = (d + 1) * 2.0**-1070
        self.Xm = float(np.abs(X).max())
        self.sigma = ((2.0 * _U * self.sd) * self.Xm) * (1.0 + 2.0**-10) if shifted else 0.0
        self.keep = keep  # fl(1 − τ)
        self.e = [self._start(C[l], n[l]) for l in range(len(n))]

    def _start(self, c: np.ndarray, n: int) -> float:
        gamma = (n * _U) / (1.0 - n * _U)
        return (self.sd * ((_U * _max_abs(c)) + (gamma * self.Xm))) * (1.0 + 2.0**-10)

    def update(self, l: int, f: float, M0: float, M1: float) -> None:
        """Radius of cluster l after a transfer (f: its factor before the move)."""
        drift = (_U * self.sd) * ((M0 * f) + (2.0001 * M1))
        self.e[l] = ((self.e[l] * f) + drift) * (1.0 + 2.0**-20)

    def cost_lo(self, f: float, D: float, l: int) -> float:
        s = (math.sqrt(max(D - self.td, 0.0)) * self.g_lo) - (self.e[l] + self.sigma)
        return (f * (1.0 - 2.0**-49)) * (s * s) if s > 0.0 else 0.0

    def cost_hi(self, f: float, D: float, l: int) -> float:
        s = (math.sqrt(D + self.td) * self.g_hi) + ((self.e[l] + self.sigma) * (1.0 + 2.0**-51))
        return (f * (1.0 + 2.0**-49)) * (s * s)

    def allows(self, a: int, na: int, Da: float, b: int, nb: int, Db: float) -> bool:
        """move(i, a, b): cost⁺ of the insertion < cost⁻ of the removal ⊗ fl(1 − τ)."""
        return self.cost_hi(_a_plus(nb), Db, b) < self.cost_lo(_a_minus(na), Da, a) * self.keep


class _HWRun:
    """State of one run: partition p, second clusters q, sizes n, incremental
    centres C, and stamps encoding the predicates of [HW-6] (spec §6a):
    v = optimal-visit clock, opt_stamp[l] = v of l's last change at an
    optimal visit, quick_stamp[l] = quick visit t of its last change in the
    latest quick-transfer stage."""

    def __init__(self, X, p, q, n, C, *, live_sets, keep, radii, reshuffle, cycles):
        self.X, self.p, self.q, self.n, self.C = X, p, q, n, C
        self.m, self.k = len(p), len(n)
        self.live_sets, self.keep, self.radii, self.reshuffle = live_sets, keep, radii, reshuffle
        self.v = self.pass_no = self.pass_start = 0
        self.opt_stamp = [_NEVER] * self.k
        self.quick_stamp = [_NEVER] * self.k
        self.quiet = 0  # consecutive transfer-free optimal visits, [HW-11]
        self.records = {tuple(p)} if cycles else None  # partitions seen (cycle detection)
        self.moved = False  # a transfer since the last record

    # -- [HW-9] transfer ----------------------------------------------------------
    def transfer(self, i: int, a: int, b: int) -> None:
        x, n, C = self.X[i], self.n, self.C
        fa, fb, M0a, M0b = _a_minus(n[a]), _a_plus(n[b]), _max_abs(C[a]), _max_abs(C[b])
        C[a] = (C[a] * n[a] - x) / (n[a] - 1)
        C[b] = (C[b] * n[b] + x) / (n[b] + 1)
        n[a] -= 1
        n[b] += 1
        self.p[i], self.q[i] = b, a
        if self.radii:
            self.radii.update(a, fa, M0a, _max_abs(C[a]))
            self.radii.update(b, fb, M0b, _max_abs(C[b]))
        self.quiet, self.moved = 0, True

    def removal_cost(self, a: int, Da: float) -> float:
        """r_i = δ(x_i, c_a) ⊗ a⁻_a ([HW-2]), lowered to r_i ⊗ fl(1 − τ) (extension)."""
        return Da * _a_minus(self.n[a]) * self.keep

    def certain(self, a: int, b: int, Da: float, Db: float) -> bool:
        """The rigorous rule move(i, a, b), or True without it."""
        return self.radii is None or self.radii.allows(a, self.n[a], Da, b, self.n[b], Db)

    # -- [HW-7], [HW-8] optimal-transfer pass -----------------------------------
    def live(self, l: int) -> bool:
        return (
            self.reshuffle  # extension: every cluster live in a reshuffled pass
            or self.pass_no == 1
            or self.quick_stamp[l] != _NEVER  # changed in the preceding quick stage
            or self.v - self.opt_stamp[l] < self.m
        )

    def tested(self, l: int, a_live: bool, best: int) -> bool:
        if self.live_sets == "off":
            return True
        return a_live or self.live(l if self.live_sets == "exact" else best)

    def optimal_visit(self, i: int) -> bool:
        a, n = self.p[i], self.n
        if n[a] == 1:
            return False
        D = _sq_dists(self.X[i], self.C).tolist()
        b = q0 = self.q[i]
        R = D[b] * _a_plus(n[b])
        a_live = self.live(a)
        for l in range(self.k):
            if l != a and l != q0 and self.tested(l, a_live, b) and D[l] < R / _a_plus(n[l]):
                R, b = D[l] * _a_plus(n[l]), l
        # DESIGN.md §3.1(e) 5: with radii the rule replaces R < r_i
        move = self.certain(a, b, D[a], D[b]) if self.radii else self.removal_cost(a, D[a]) > R
        if not move:
            self.q[i] = b
            return False
        self.transfer(i, a, b)
        self.opt_stamp[a] = self.opt_stamp[b] = self.v
        return True

    def optimal_pass(self, order: list[int]) -> bool:
        """One pass; True if the run converged ([HW-11]; reshuffle: a whole
        pass without transfers)."""
        self.pass_no += 1
        self.pass_start = self.v
        if self.reshuffle:
            self.quiet = 0
        for i in order:
            self.v += 1
            if not self.optimal_visit(i):
                self.quiet += 1
                if self.quiet >= self.m:
                    return True
        return False

    # -- [HW-13], [HW-14] quick-transfer stage ----------------------------------
    def recent(self, l: int, t: int) -> bool:
        return t - self.quick_stamp[l] < self.m or t < self.opt_stamp[l] - self.pass_start

    def quick_visit(self, i: int, t: int) -> bool:
        a, b, n = self.p[i], self.q[i], self.n
        if n[a] == 1 or not (self.recent(a, t) or self.recent(b, t)):
            return False
        Da, Db = _sq_dists(self.X[i], self.C[[a, b]]).tolist()
        if not (Db < self.removal_cost(a, Da) / _a_plus(n[b]) and self.certain(a, b, Da, Db)):
            return False
        self.transfer(i, a, b)
        self.quick_stamp[a] = self.quick_stamp[b] = t
        return True

    def quick_stage(self, order: list[int], limit: int | None, limit_fault: int) -> int:
        """Run the stage; returns 0 when it ends by itself, else the fault
        (limit_fault when about to make quick visit t = limit, [HW-17];
        6 on a cycle)."""
        self.quick_stamp = [_NEVER] * self.k
        quiet, t = 0, 0
        while True:
            t += 1
            if limit is not None and t >= limit:
                return limit_fault
            quiet = 0 if self.quick_visit(order[(t - 1) % self.m], t) else quiet + 1
            ended = quiet >= self.m
            if (ended or t % self.m == 0) and self.recurred():
                return 6
            if ended:
                return 0

    # -- extension: cycle detection ---------------------------------------------
    def recurred(self) -> bool:
        """Record the partition if it changed since the last record; True if
        it had been recorded before."""
        if self.records is None or not self.moved:
            return False
        self.moved = False
        key = tuple(self.p)
        if key in self.records:
            return True
        self.records.add(key)
        return False


def hartigan_wong(
    X: np.ndarray,
    labels: np.ndarray | None,
    k: int,
    *,
    init_centers: np.ndarray | None = None,
    max_iter: int = 10,
    quick_transfer: bool = True,
    live_sets: str = "exact",
    qtran_cap: int | None = None,
    order: str = "index",
    order_key: int = 0,
    tie_tol: float = 0.0,
    cycle_detection: bool = False,
    quick_safety: int | None = None,
    rigorous: bool = False,
    shifted: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Hartigan & Wong's optimal-transfer / quick-transfer algorithm.

    Start either from ``init_centers`` ([HW-4]: nearest and second-nearest
    centre, ties to the lowest index; ``labels`` must be None) or from an
    initial partition ``labels`` (extension: ``q_i`` = nearest *other*
    partition mean).  ``qtran_cap``: ``None`` (no cap) or the step cap ``C``
    (R uses ``50 * n``).  ``order``: ``"index"`` is the published algorithm;
    ``"permutation"`` visits the points in one random order (identical to
    running on permuted rows; pass 0 of ``order_key``), ``"reshuffle"``
    draws a fresh order (pass ``it - 1`` of ``order_key``) before
    every optimal-transfer pass, makes every cluster live and requires a
    whole pass without transfers for convergence (an extension).  Robustness
    extensions (``0`` / ``False``: the published algorithm): ``tie_tol``
    lowers the transfer threshold from the removal cost ``r`` to
    ``r (1 - tie_tol)``; ``rigorous`` transfers only if the exact SSE
    certainly decreases (tracked centre errors, DESIGN.md §3.1; ``shifted``:
    the rows are centred copies); ``cycle_detection`` stops
    (fault 6) when a partition recurs at the end of an optimal-transfer
    pass or quick-transfer sweep; ``quick_safety`` stops a quick-transfer
    stage after that many steps (fault 5; the compiled core uses
    ``min(2**31 - 1, 1000 * n)``), whatever the cap; when both limits are
    reached at the same step the cap wins (fault 4, spec [HW-17]).
    Returns ``(labels, centers, info)``;
    ``info["ifault"]`` is 0 (converged), 1 (empty initial cluster),
    2 (``max_iter`` reached), 3 (k out of range), 4 (quick-transfer cap),
    5 or 6; ``info["iter"]`` is the iteration index at exit (R's convention:
    ``max_iter + 1`` on fault 2).
    """
    if (labels is None) == (init_centers is None):
        raise ValueError("give exactly one of labels and init_centers")
    X = np.asarray(X, dtype=np.float64)
    m = len(X)
    info: dict[str, Any] = {"ifault": 3, "iter": 0, "n_iter": 0, "converged": False}
    if not 1 < k < m:  # [HW-3]
        lab = np.zeros(m, dtype=np.int32) if labels is None else np.asarray(labels, np.int32)
        return lab, np.zeros((max(k, 0), X.shape[1])), info
    Z = None if init_centers is None else np.asarray(init_centers, dtype=np.float64)
    p, q, n, C = _hw_start(X, labels, k, Z)
    if C is None:  # [HW-5] empty cluster
        info["ifault"] = 1
        return np.asarray(p, dtype=np.int32), np.zeros((k, X.shape[1])), info
    keep = 1.0 - tie_tol
    run = _HWRun(
        X, p, q, n, C,
        live_sets=live_sets,
        keep=keep,
        radii=_HWRadii(X, C, n, shifted, keep) if rigorous else None,
        reshuffle=order == "reshuffle",
        cycles=cycle_detection,
    )  # fmt: skip
    orders = _Orders(order, order_key, m)
    # step limit of a quick-transfer stage: the cap or the safety limit, whichever
    # comes first (the cap wins a tie) [HW-17]
    cap_first = qtran_cap is not None and (quick_safety is None or qtran_cap <= quick_safety)
    limit, limit_fault = (qtran_cap, 4) if cap_first else (quick_safety, 5)
    fault, it = 2, max_iter + 1  # [HW-19]
    for j in range(1, max_iter + 1):
        visit = orders.next()
        if run.optimal_pass(visit):
            fault, it = 0, j
            break
        if run.recurred():
            fault, it = 6, j
            break
        if quick_transfer:
            stop = run.quick_stage(visit, limit, limit_fault)
            if stop or k == 2:  # [HW-17], [HW-15]
                fault, it = stop, j
                break
    n, C = _member_means(X, run.p, k)  # [HW-20]
    info.update(
        ifault=fault,
        iter=it,
        n_iter=min(it, max_iter),
        converged=fault == 0,
        withinss=_withinss(X, run.p, C),
        sizes=np.asarray(n),
    )
    return np.asarray(run.p, dtype=np.int32), C, info
