# Hartigan-Wong flavours

Three published "Hartigan-Wong" codes behave differently.  This file lists
every behavioural difference found, each with a minimal input, and the
fixtures/tests that pin them down.

| flavour | source | used here as |
|---|---|---|
| **1979 AS 136** | Hartigan & Wong, *Applied Statistics* 28:100-108; Fortran from StatLib `lib.stat.cmu.edu/apstat/136` (sha256 `c1b464c9...`) | run-only oracle (built outside the repository; not distributed) |
| **R** | `stats::kmeans(algorithm = "Hartigan-Wong")`, R 4.6.2 | black-box oracle (`fixtures/r_kmeans`) |
| **Burkardt** | J. Burkardt's FORTRAN77 ASA136 (only its recorded outputs are in this repository) | run-only oracle (unmodified build) |

None of these sources is copied into any package.  Their code was *read* by
the spec writer to understand behaviour (`specs/CLEAN_ROOM.md`); the
clean-room implementations are written from `specs/HARTIGAN_WONG_SPEC.md`,
this document, the paper and the fixtures, by someone who has not read them.
This document uses the spec's notation and behavioural terms only: `p_i`
(current cluster of point `i`), `q_i` (its second cluster), `r_i` (removal
cost), *live* ([HW-7]), *recent* ([HW-13]), "optimal-transfer pass",
"quick-transfer stage", "fault" (the spec's fault codes, section 7).

## Switches

All three codes perform the same algorithm (spec sections 3-6: initial
assignment of `p_i` / `q_i`, then iterations of an optimal-transfer pass over
the live clusters and a quick-transfer stage that tests each point only
against `q_i`) and differ in four switches (spec section 1):

| switch | values | 1979 | R | Burkardt |
|---|---|---|---|---|
| `qt` quick-transfer stage | 1 / 0 (optimal-transfer passes only) | 1 | 1 | 1 |
| `live` live-set test of the optimal-transfer pass ([HW-8] 4) | `exact` (candidate `l` is tested iff `p_i` or `l` is live), `burkardt` (iff `p_i` or the current best candidate is live), `off` (every cluster is tested) | exact | exact | burkardt |
| `cap` quick-transfer step cap ([HW-17]) | none / `r` (`C = min(2^31 − 1, 50 m)`, fault 4) | none | r | none |
| `prec` arithmetic | f32 / f64 | f32 (single precision) | f64 | f64 |

plus R's wrapper semantics (D2, D8; spec section 7.1).  Canonical key:
`qt=1,live=exact,cap=r,prec=f64` (module `hartigan_testkit.hw_variants`);
adapter ids carry it, e.g. `hartigan.hw[qt=1,live=exact,cap=r]`,
`oracle.hw[qt=0,live=off,cap=none]`.

`qt=0` is our definition (not in any of the codes; [HW-18]): no
quick-transfer stage and no `k = 2` stop; the removal costs `r_i` stay
current per [HW-2].

The run-only oracle build (not distributed) adds these
switches, an iteration counter and an oracle-only safety limit to the
downloaded 1979 code: fault 5 when a quick-transfer stage reaches
`S = 1000 m` steps, so that uncapped runs that cycle terminate ([HW-17]).
Validation: with `qt=1,live=exact,cap=r,prec=f64` the build reproduces
**all 42 completed R Hartigan-Wong runs** of `fixtures/r_kmeans` (labels,
`iter`, fault incl. both fault-4 runs); with `live=burkardt,cap=none` it
reproduces the unmodified Burkardt build on every input on which that
terminates.

## Fixtures

`fixtures/hw_flavours/` (2.3 MB; computed with run-only oracle builds, not distributed): all 10
switch combinations (`qt=1` x live{exact,burkardt,off} x cap{r,none}, `qt=0` x
live{exact,burkardt,off}, and `qt=1,live=exact,cap=none,prec=f32`) on the
inputs of all 45 R-fixture cases (same initial centres, same `iter.max`
values) and on the 11 minimal inputs below.

Format: `hw_flavours/manifest.json` has `format_version`, `generated`,
`oracle_build` (compiler, flags, source URLs and checksums),
`safety_steps_per_point` (1000, [HW-17]), `variants` (canonical key ->
switches) and per case `source` (`r_kmeans` or `minimal`; minimal cases also
`difference` (D1-D9), `description`, `rounding_sensitive`), `k`, `n`, `d` and
`runs`.  A run with a canonical-key `variant` has `iter_max`, `ifault`
(normalised, D9), `ifault_raw`, `niter` (iteration index at exit; null on
fault 1/3), `tot_withinss` and `key`; `hw_flavours/<case>.npz` holds `X`,
`init_centers` and, per run without fault 1/3, `<key>__labels` (0-based) and
`<key>__centers`.  A `pristine_burkardt` run records `timed_out`, `ifault`
and `agrees_with_live_burkardt_cap_none`; on minimal cases a run with
`variant = "R"` records R's `labels` (0-based), `iter`, `ifault`, `warnings`
and `error`.
Loader: `hartigan_testkit.fixtures.load_hw_case`; tests:
`test_hw_flavours.py` (adapters declare `Capabilities.hw_variants`); matrix:
`python -m hartigan_testkit.oracle_report --flavours --hk-impl ...`.

Testkit capabilities: every adapter of a switch combination -- the
implementations' and the run-only `oracle.hw[...]` builds alike -- declares
`exact` (a converged run ends at a Hartigan fixed point) only with
`prec=f64` and `live` other than `burkardt` (D3; in binary32 the decisions
are fixed points only up to single precision, and rounding the data can
merge near-duplicate initial centres, an empty initial cluster, D1), and
`monotone` only with `prec=f64`.  The general fixed-point and monotonicity
tests skip the other combinations; their runs stay compared directly with
the recorded outputs (`test_hw_flavours.py`) and, in `hartigan-wong`'s
suite, with the oracle builds on random problems.

How often the switches matter on the 42 completed R-fixture inputs (vs the R
flavour): `live=burkardt` and `live=off` never changed labels or iterations;
`cap=none` differs only where R hits its cap (2 runs; the uncapped code never
finishes there); `prec=f32` changed the labels in 6/42; `qt=0` changed labels
in 18/42 (labels, iteration count or fault in 37/42).

## Differences, each with a minimal input

All inputs are in `fixtures/hw_flavours/<name>.npz` (`X`, `init_centers`);
labels are 0-based (label j = cluster of initial centre j).

### D1 Quick-transfer cap (R only) -- `min_qtran_cap`
10 near-duplicate points in 2-d (offset 1e4, noise 1e-12;
`near_duplicates(10, 2, 3, offset=1e4, eps=1e-12, seed=24)`, centres = 4
distinct rows, seed 24).  Transfer gains are at rounding level; the
quick-transfer stage keeps moving points back and forth.
* R: stops after 500 = 50 m quick-transfer steps in iteration 1, **fault 4**,
  warning *"Quick-TRANSfer stage steps exceeded maximum (= 500)"*.
* 1979 and Burkardt: no cap -- the quick-transfer stage **never ends**
  (oracle safety limit, fault 5; unmodified Burkardt killed after 20 s).  The
  same happens on the R fixtures `neardup_qtran_s1` (d = 2) and
  `neardup5d_qtran_s2` (d = 5).
* `qt=0`: the optimal-transfer passes alone move points back and forth until
  `iter.max` (fault 2).
* `prec=f32`: the points collapse to duplicates in single precision, the
  duplicated initial centres leave a cluster empty: fault 1.

### D2 Iteration count and non-convergence reporting -- `min_iter_cap`
Same input as D3, `iter.max = 1` and `2`.
* R: `iter` = index of the last iteration; on fault 2 the wrapper reports
  `iter = iter.max + 1` and warns *"did not converge in N iteration(s)"*.
* 1979: the iteration limit is an input only, no count is returned; fault 2.
* Burkardt: no count; prints a warning that the maximum number of iterations
  was reached without convergence; fault 2.
* With `iter.max = 2` the `burkardt` live-set test *converges* (fault 0, see
  D3) while the exact test still reports fault 2.

### D3 Burkardt's live-set test is not exact -- `min_live_burkardt`
X = (10.9,-3.8), (2.2,1.3), (-6.8,4.8), (-0.3,2.3), (-10.6,6.3), (-2.1,-3.3),
(-3.9,2.6); centres (6.3,7.0), (-9.9,4.3), (-0.7,-5.2), (-6.8,4.8).
* exact (1979, R): `[0,3,1,3,1,2,3]` after 3 iterations -- a Hartigan fixed point.
* Burkardt: `[0,2,1,3,1,2,3]` after 2 iterations, fault 0, but **not a
  Hartigan fixed point**: moving point 1 from cluster 2 to cluster 3 lowers
  the SSE by 6.62.  Testing a candidate only when `p_i` or the current best
  candidate is live can skip a live cluster that would have been the best
  target, and the run is declared converged without it.

### D4 Live sets and rounding ties -- `min_live_off`
X = (0,2), (1,1), (1,1), (0,2), (5,3), (0,5), (2,3); centres (0,5), (4,2),
(0,2), (1,1).  Point 6 has a transfer whose gain is -4.4e-16 (rounding of an
exact tie).
* exact / burkardt live sets: converge in 2 iterations (the tie is never
  re-examined once the clusters involved are no longer live).
* `live=off`: the optimal-transfer pass and the quick-transfer stage move the
  point back and forth until `iter.max` (fault 2).  So the live-set test is
  not a pure acceleration: it also changes the second clusters `q_i` and
  termination under rounding ties.

### D5 Quick-transfer stage on/off -- `min_qt_off`
14 small-integer points, k = 3 (see npz).  With the quick-transfer stage:
`[2,1,2,2,2,0,0,2,0,2,2,0,2,1]`; optimal-transfer passes only:
`[2,1,2,2,1,0,0,1,0,1,2,0,2,1]` -- two different Hartigan fixed points (the
quick-transfer stage changes the order of transfers).

### D6 Precision -- `min_prec_f32`
X = 3.8, -1.3, 0.8, -0.7, -4.2, 1.4 (1-d), centres 3.8, -4.7, -1.3.
Double: `[0,2,0,2,1,0]` (2 iterations); single precision as published:
`[0,2,2,2,1,2]` (3 iterations).  Both final partitions have zero-gain
transfers (an exact tie in exact arithmetic), so rounding decides.

### D7 `k = 2` stop ([HW-15])
All `qt=1` flavours stop after the first quick-transfer stage when `k = 2`
(`iter = 1`, e.g. `faithful_k2_*`); `qt=0` does not.  No difference between
the three codes.

### D8 R wrapper vs the programs' fault codes -- `min_k1`, `min_k_equals_n`, `min_dup_centers`, `min_empty_cluster`
X = 0, 1, 3 (1-d).
| input | 1979 / Burkardt | R |
|---|---|---|
| k = 1 (centre 1) | fault 3 | runs **MacQueen** instead: all in one cluster, `iter = 1` ([HW-26]) |
| k = n (centres = X) | fault 3 | error *"number of cluster centres must lie between 1 and nrow(x)"* |
| centres 0, 0 | fault 1 (second centre gets no point; ties go to the lower index) | error *"initial centers are not distinct"* (checked before the algorithm runs) |
| centres 0, 100 | fault 1 | error *"empty cluster: try a better set of initial centers"* |

### D9 The 1979 program's fault code on success -- `min_success_ifault`
The published program sets fault 3 before its range check of `k` and never
resets it, so a normal converged run returns **fault 3** (indistinguishable
from the range error by the code alone).  R and Burkardt return 0.  The
fixtures store the raw value (`ifault_raw`) and a normalised `ifault`
(3 -> 0 when 1 < k < m).

### Non-behavioural differences (no observable effect)
* The initial assignment of `p_i` / `q_i` and the final recomputation of the
  centres and within-cluster sums ([HW-4], [HW-20]) are the same in all three
  (ties to the lower index).
* Burkardt computes full distances where the 1979 code abandons partial sums
  early (allowed by [HW-1]; partial sums are monotone, so decisions are
  identical); R adds a `trace` option.
* No flavour can empty a cluster during the iterations (a point alone in its
  cluster is never moved).

## Effect of the switches on results and speed (larger problems)

One run each of the oracle build (column-major Fortran, `-O2`, one thread,
same initial centres = k distinct rows, seed 0; Gaussian mixtures from
`hartigan_testkit.datasets`).  "SSE" is relative to the R flavour.

| switches | n=20000, d=10, k=100: time / iter / SSE | n=3000, d=500, k=20: time / iter / SSE |
|---|---|---|
| `qt=1,live=exact,cap=r` (R) | 0.21 s / 7 / 0 | 1.40 s / 18 / 0 |
| `qt=1,live=exact,cap=none` (1979, f64) | 0.21 s / 7 / 0 | 1.43 s / 18 / 0 |
| `qt=1,live=burkardt` | 0.21 s / 7 / **+7.8e-5** | 1.43 s / 18 / 0 |
| `qt=1,live=off` | 0.29 s / 7 / 0 | 1.45 s / 18 / 0 |
| `qt=0,live=exact` | 0.37 s / 18 / +4.7e-4 | 2.43 s / 60 / -5.4e-4 |
| `qt=0,live=burkardt` | 0.38 s / 18 / +5.4e-4 | 2.39 s / 60 / -5.4e-4 |
| `qt=0,live=off` | 0.66 s / 18 / +4.7e-4 | 2.52 s / 60 / -5.4e-4 |
| `qt=1,live=exact,cap=none,prec=f32` (1979 as published) | 0.21 s / 7 / +3e-13 | 1.06 s / 14 / +7.6e-5 |

* The quick-transfer stage is the main speed device: without it the optimal-transfer passes need
  2.5-3x more passes and 1.7-1.8x the time; the end point is a different
  Hartigan fixed point (better or worse).
* Live sets save ~30 % with many clusters (k = 100) and nothing with k = 20;
  the exact test never changed the result on our data, Burkardt's test did
  (k = 100: a different, worse end point -- consistent with D3).
* The cap only matters in rounding-dominated cycles (D1).
* Single precision changes the trajectory in high dimension.
