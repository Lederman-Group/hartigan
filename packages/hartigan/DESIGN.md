# Design of `hartigan`

This document describes the architecture, the algorithms as implemented, the
numerical and determinism contract, and what remains before a 1.0 release.

## 1. Architecture

```
hartigan/                      (Python, pure)
  _kmeans.py      HartiganKMeans estimator, hartigan_kmeans(), kmeans_plusplus(),
                  hartigan_violations(); validation, centring, zero-weight
                  handling, initialisation, n_init restarts, final assignment,
                  warnings
  _random.py      random_state -> SeedSequence child streams (per restart/purpose)
  _relocate.py    split/merge relocation rounds (relocate=True)
  _hw.py, _dev.py Hartigan-Wong presets; private developer API with raw switches
  _hwcore.py      Hartigan-Wong driver of the core: hartigan_wong.engine (the
                  published presets) or _hwext (robust preset, developer switches)
  _backends.py    backend registry (extension point), CPUBackend
  _dispatch.py    the active core: best compiled ISA variant, or a plug-in core
  reference.py    slow pure-Python/NumPy reference implementations + RNG replica
_core_baseline / _core_x86_64_v3 / _core_x86_64_v4   (compiled, Cython + C)
  _core.pyx       module glue (externs, ISA variant, thread pool) including,
                  as one compilation unit, the parts
    _core_state.pxi     cluster state (double-double sums), error model,
                        transfer test, SSE, classification, visiting orders
    _core_exact.pxi     exact engine: live-set clocks, bounds, eval/commit,
                        the pointwise epoch
    _core_batched.pxi   block speculation and drift certificate (batched engine)
    _core_par.pxi       parallel loops (pool) and long-lived team regions
    _core_epochs.pxi    run record, parameters, the exact epoch driver
    _core_hogwild.pxi   hogwild (mini-batch rounds + certificate loop)
    _core_gemm.pxi      hogwild's GEMM screen (hogwild_engine="gemm"; SciPy BLAS)
    _core_smartigan.pxi Smartigan
    _core_kmeanspp.pxi  greedy k-means++
    _core_run.pxi       argument handling and run()
    _core_misc.pxi      assign, pairwise distances, refill, column mean, classify
  _hk_kernels.h   distance kernels (fixed summation order), RNG, CPU features,
                  the per-point record, the GEMM screen's scan
  _hk_team.h      work distribution inside one parallel region (team protocol)
_hwext            (compiled, Cython) Hartigan-Wong with the robust extensions
hartigan_wong     (dependency) the clean-room Hartigan-Wong engine
```

* **Build: Cython 3 + meson-python**, the toolchain of `hartigan-wong` and
  scikit-learn. `pip install .` needs a C compiler (Cython, meson and NumPy
  come from the build requirements).
* **One Python layer, one core interface.** The Python layer reaches
  compiled code only through `_dispatch.core` (`run`, `kmeans_plusplus`,
  `assign_nearest`, `pairwise_sqdist`, `refill_empty`, `column_mean`,
  `hartigan_classify`, RNG hooks). The built-in core is the Cython one;
  `_dispatch.using_core(module)` replaces it for one thread, a testing hook
  for running another implementation of the same functions through the same
  Python layer.  There is no public core plug-in mechanism; extensions plug
  in as backends (`hartigan.backends`).
* **Threading (no OpenMP).** A native thread pool (`_hk_pool.h`, in the
  single module `hartigan._hk_threads`, handed to every core variant as a
  capsule of function pointers) runs the parallel work: pthreads or Win32
  threads, persistent per process (created lazily, shared by concurrent
  callers through a free list, idle workers blocked in the OS; when a
  region ends, idle workers beyond `keep_idle` – the usable CPUs – are
  stopped, so oversized or concurrent fits do not leave threads behind), fork-safe
  through `pthread_atfork` (a fork child starts with an empty pool). Long-lived
  parallel regions run a team protocol (`_hk_team.h`: publish / claim / done
  / wait) with fixed chunks whose results are combined in a fixed order, so
  results never depend on the thread count. Waiters spin briefly, yield, then
  block on an event count (`_hk_sync.h`) over futex (Linux),
  `os_sync_wait_on_address` / `__ulock_wait` (macOS), `WaitOnAddress`
  (Windows) or a condition-variable fallback. Thread count: §4.
* **ISA dispatch.** The same sources are compiled three times on x86-64
  (baseline SSE2, `x86-64-v3` = AVX2/FMA/BMI2, `x86-64-v4` = AVX-512) into
  *separate extension modules*; `_dispatch.py` asks the baseline module for
  CPU features (`__builtin_cpu_supports` / `cpuid`+`xgetbv`) and imports the
  best one. Separate shared objects avoid the ODR/COMDAT hazard of mixing
  ISA-specific inline code in one binary (each module has its own copy of
  the static C helpers). On aarch64 (NEON is baseline) and on
  non-x86 platforms only the baseline module is built. Override with
  `HARTIGAN_ARCH`. The meson option `-Disa_variants=false` builds the
  baseline module only.
* **SIMD.** No intrinsics: the distance kernel uses 16 independent
  accumulator lanes in fixed chunks of 128 dimensions, which GCC/Clang/MSVC
  auto-vectorise without `-ffast-math`. Float32 data
  are converted on the fly (`vcvtps2pd`) and shifted by the centring offset
  in float64 (§3); centroids and sums are float64.
* **No BLAS in decisions.** Batched distance blocks are computed directly as
  `Σ (x_j − c_j)²` in cache tiles (~256 KB of centroids per tile). The GEMM
  expansion `‖x‖² + ‖c‖² − 2x·c` would be ≈ 1.5× fewer flops but suffers
  catastrophic cancellation exactly where Hartigan decisions are delicate
  (margins of order 1/n); it would also make results depend on the BLAS
  implementation and its threading.  The one BLAS user is the optional GEMM
  screen of `hogwild` (`hogwild_engine="gemm"`, §2.5, §3.3): it only
  excludes clusters, with a rigorous bound on its error, and every decision
  is still made from direct differences, so results do not depend on the
  BLAS.

### Data flow of `fit`

1. Validate (`check_array`, dtype float32/float64 preserved; ints → float64;
   NaN/inf/complex/sparse rejected), validate weights (finite, ≥ 0).
2. Drop zero-weight samples (they cannot influence any centroid): every
   later step sees the positive-weight rows only (a copy), and the positive
   weights decide whether the weighted code paths run, so the fit equals
   that of those rows alone.  The dropped samples are labelled by their
   nearest centre at the end and add nothing to `inertia_` or `score`.
3. Centre (translation invariance; accuracy of `x − c`): the column means of
   the positive-weight rows are computed by the core in a fixed order;
   float64 data are centred in a copy (with `copy_x=False` and no zero
   weights in place, with a warning, restored after the fit), float32 data
   are *not* copied – the core reads `fl64(x) − μ` on the fly (§3); reading
   float64 rows with an offset as well is slower on one thread at high d,
   so the copy stays.  A `UserWarning` reports columns where centring
   merges distinct values (`_kmeans._warn_merged_values`).  A column holding
   a value with `|x| ≥ 2¹⁰²²` keeps offset 0 (`|x − μ| ≤ 2 max|x|` could
   overflow; a `RuntimeWarning`), decided before anything is modified, for
   the copy and the in-place path alike.
4. One root `SeedSequence` from `random_state` (§4). For each of `n_init`
   restarts: seed (greedy k-means++ / random rows / balanced random partition
   / array / callable; `init` stream) → nearest-centre partition → seeded
   empty-cluster refill (§2.8) → backend local search within the `max_iter`
   budget → optional relocation rounds (§2.9).
5. The returned moments come from the **original `X`**: `cluster_centers_`
   are the means of the partition (compensated sums of the original rows,
   `partition_moments` of the built-in core, the weights first scaled by a
   power of two so that the largest is about 1: exact, and no sum of huge
   weights or product of huge values and weights overflows, no tiny weight
   underflows; a cluster whose mean or SSE is still not finite is
   recomputed in rational arithmetic, `_exact.exact_moments`), cast to
   `X.dtype`; final
   assignment step if the result is not a verified fixed point (§2.10);
   `inertia_` is the SSE of `labels_` about the centres; R's `withinss` of a
   centred Hartigan–Wong run are recomputed the same way.  Exception:
   `hartigan-wong-r` / `-1979` return the engine's centres, `withinss` and
   SSE as they are -- bit for bit R's / the 1979 program's.
6. Keep the restart with the lowest *returned* inertia (step 5; the first on
   ties), so that the reported best restart is the one with the lowest
   `inertia_`.

## 2. Algorithms

Full references for the papers cited below (Hartigan & Wong, Telgarsky &
Vattani, Raff & Slawinski, Pfeffer et al., Clément & Steinerberger, Lederman
et al.) are listed in [docs/conventions.md](https://github.com/lederman-group/hartigan/blob/main/packages/hartigan/docs/conventions.md#references),
with the deviations of each algorithm from its reference.

Notation: point *i* with weight *wᵢ* in cluster *a*; cluster *j* has total
weight *Wⱼ*, count *nⱼ*, sums *Sⱼ* (float64) and centroid *cⱼ = Sⱼ/Wⱼ*.

* removal cost `stay_i = wᵢ·W_a/(W_a − wᵢ)·‖xᵢ − c_a‖²`
* insertion cost `cost_ij = wᵢ·W_j/(W_j + wᵢ)·‖xᵢ − c_j‖²`

Moving *i* from *a* to *j* changes the SSE by exactly `cost_ij − stay_i`.

**Transfer test** (all exact engines): a transfer of *i* to *j* is
*allowed* if it certainly lowers the exact SSE,

    cost_hi(i, j) < stay_lo(i)·(1 − τ)        (τ = tie_tol, default 0)

where `cost_hi` / `stay_lo` are rigorous upper / lower bounds of the exact
costs computed from the floating-point costs and a bound on their rounding
error (§3.1); *i* moves to the allowed *j* with the smallest computed cost
(lowest index on ties).  So every transfer strictly lowers the exact SSE and
no partition can recur, while every improvement larger than the rounding
error of the computed gain is made.  Singletons (*n_a = 1*) never move, so
clusters never become empty.

### 2.0 Visiting order (`order=`)
All variants share one ordering facility.  Pass *p* (0-based) of a phase
visits `index` = 0..n−1; `permutation` = the Fisher–Yates shuffle of 0..n−1
drawn from `Rng(derive_seed(key, 0))`, reused every pass; `reshuffle` = the
shuffle of 0..n−1 drawn from `Rng(derive_seed(key, p))` (counter-based: the
order of pass *p* depends only on the stream key and *p*, §4).  Semantics per
algorithm:

* `sequential` / exact polish phases – order of the sequential sweep; for the
  `batched` engine also the order in which consecutive batches are formed
  (decisions are identical to the `pointwise` engine with the same order);
* `hartigan-wong*` – processing order of the optimal- and quick-transfer
  stages. The published algorithm fixes the order: its live-set and
  quick-transfer step counters are defined relative to a fixed cyclic order,
  so `index` and `permutation` (= the algorithm run on permuted rows) are
  faithful. `reshuffle` re-permutes before every optimal-transfer pass;
  because live sets cannot be carried across a change of order, every
  cluster is treated as live at the start of such a pass and convergence
  requires one full pass without transfers. This variant is our extension;
* `smartigan` – sweep order (the paper reshuffles every sweep), from its own
  stream; the polish of `smartigan*` uses the order stream;
* `hogwild` – the mini-batches are uniformly random by construction (hogwild
  stream), and decisions inside a pass are order-free; `order` only applies
  to `finish="polish"`.

Default (`order=None`): `reshuffle`, except `hartigan-wong*`: `index` (the
published algorithm; required for R reproduction). Reasons for `reshuffle`: it
is the choice of the Smartigan paper and of Telgarsky–Vattani's analysis, it
removes the dependence on how the input rows are sorted, and it costs
nothing extra per epoch.  `index`
remains available for exact reproduction of the papers and of
`hartigan.reference`; tests check determinism and thread invariance for every
mode, verified fixed points for every mode, and exact equality with the
reference for every mode.

### 2.1 `sequential` – exact sequential Hartigan (default)
Epochs over the points in the chosen `order` (§2.0); every accepted transfer
updates *S, W, n* of the two clusters and recomputes their centroids from the
sums. Stops after an epoch without transfers (exact fixed point; see §3 for the
bitwise subtlety), at the `tol` criterion, or when the `max_iter` budget is
used up.  Two internal engines make **identical decisions** (same labels,
same iteration count, bit-identical centres; tested against each other and
against `hartigan.reference`) and differ only in speed; they are selected
with the expert option `engine=`:

* `"batched"` – blocked, multithreaded distance evaluation with sequential
  certificates (§2.3);
* `"pointwise"` – one point at a time with live sets and bounds (§2.2).

With one thread both run the pointwise search.  `"auto"` (default) takes
`"batched"` with more than one thread and `"pointwise"` with one.  On a
machine shared with other processes the batched engine falls back to
pointwise by itself (§2.3, *adaptive fallback*); `n_threads` (or
threadpoolctl / `HARTIGAN_NUM_THREADS`) still bounds the threads used.
There is no automatic switch to `hogwild`: it makes different decisions,
so it is opt-in.

### 2.2 Exact accelerations (used by both `sequential` engines, `hogwild`, polish)
All three skip only work whose outcome is provably "the point stays", hence
results are bit-identical to full evaluation (the tests check identical
labels against `hartigan.reference`, which evaluates everything).

1. **Live sets** (generalising Hartigan & Wong's). A logical clock ticks whenever any bit
   of a cluster's statistics changes (the error radius of §3.1 is a function
   of those bits). If neither the point's cluster nor any candidate changed
   since its last "certainly stable" evaluation, all costs would be
   recomputed bitwise identically → skip. If only a few candidates changed
   (< k/16), only those are evaluated: unchanged candidates were certainly
   excluded (`cost_lo ≥ stay_hi`), so they can neither be allowed nor leave
   the point undecided.  Undecided points (§3.1) are never skipped.
2. **Hamerly-type bounds adapted to Hartigan weights.** Each point keeps
   `u ≥ ‖x − c_a‖` and `l ≤ min_{j≠a}‖x − c_j‖`, aged by centroid drift:
   own-cluster drift via a per-cluster cumulative drift, other clusters via
   drift *checkpoints* (snapshots of the cumulative drift vector every n/32
   visits; `max_j` drift since the checkpoint is maintained incrementally),
   which is far tighter than Hamerly's per-update maximum in the sequential
   setting. Since every insertion factor is ≥ `w·W_min/(W_min + w)`, the
   point is certainly stable (every `cost_lo ≥ stay_hi`, §3.1) if a
   sqrt-free lower bound of `cost_lo` built from `W_min`, `l − δ_other` and the
   largest error radius exceeds an upper bound of `stay_hi` built from
   `u + δ_own` (with a relative safety slack `s = 1e-10 + 8(d+16)ε` for the
   rounding of the bookkeeping).
3. **Early abandoning** of candidate distances in chunks of 128 dimensions
   (partial sums of non-negative terms are monotone, also in floating point).

With a random visiting order the O(1) tests are memory-latency bound, so all
per-point bookkeeping (clock, cached own distance, bounds, references,
undecided flag) is packed into one 64-byte cache line and the next points
of the visiting order are software-prefetched.

### 2.3 The `batched` engine – after Raff & Slawinski
For a block of *B* consecutive points the O(1)
tests run, and the points they cannot certify get their distances to all
centroids computed, in one parallel cache-tiled region (with too little
expected work to amortise the synchronisation, the block is decided
pointwise instead, see below). The sequential scan then decides each point: if no
cluster has been touched yet in the batch, the batch distances are exact;
otherwise lower/upper bounds `(√D ∓ drift)²` (drift = exact ‖c − c_batchstart‖)
of the current computed distances certify "certainly stable" (the rule of
§3.1 is monotone in every computed distance) or "move to j\*" (allowed on
the upper bound, and its upper cost below every other lower cost);
otherwise the exact test is evaluated, reusing the (bitwise exact) batch
distances of untouched clusters. Decisions therefore equal the `pointwise`
engine's for the same order. (The paper's further "parallel-safe split" is not implemented.)

*Block size.*  A block starts with `B = ⌊2¹⁸/k⌋` points clamped to
[64, 4096] (a distance table of about 2 MiB); it doubles while blocks see no
transfer, up to `max(B, min(n, ⌊2²¹/k⌋))`, halves (down to 64, or the floor
below) while more than 1/8 of a block's points need an exact re-evaluation
after a transfer, and drifts back to the default when that becomes rare.

*Batch-size floor, certificate threshold.*  With more than one thread the
adaptive block size never falls below max(`batch_min`, ⌈1e5 / (k·d + 32)⌉)
points: about 1e5 distance terms, the work that amortises one parallel
region.  Blocks still below that work (the tail of an epoch, or `batch_min`
above k·d·B) are decided pointwise directly, which makes the same decisions
without the speculative evaluation.  The drift certificate (the
`(√D ∓ drift)²` bounds above) is tried only from d ≥ 4096: below, its square
roots and per-cluster drift norms cost more than the exact low-d
re-evaluations it saves.  Both thresholds affect speed only: every decision
is the exact one.

*Adaptive fallback.*  The parallel region
is self-scheduled: the master takes chunks like every worker, so a region
whose workers are descheduled (more runnable threads than CPUs) completes
on the master alone, and the speculative work is then pure overhead.  The
engine counts, over windows of 4 parallel blocks, the chunks the master ran
itself; when the workers together ran less than half their fair share
((total − master)·2·T < (T − 1)·total with T threads), the rest of the epoch
from the next block boundary is decided pointwise, and the next 4 epochs run
pointwise before batched is probed again.  The decisions are identical by
construction – both engines decide every point by the same exact test in the
same order, and the switch happens between two points – which the tests
check by forcing alternation (`engine_alternate`, every second epoch
switching after 1–4 blocks) against pointwise runs (same labels, iterations,
moves and inertia bits); `fit_info_["n_engine_fallbacks"]` counts the
switches.

### 2.4 `hartigan-wong`, `hartigan-wong-r`, `hartigan-wong-1979` – Hartigan & Wong (1979)

**Provenance.** Clean-room implementation, see `specs/CLEAN_ROOM.md`:
written from the behavioural specification `specs/HARTIGAN_WONG_SPEC.md`
(requirements `[HW-1]`..`[HW-28]`), the fixtures and the published paper, by
implementers who did not read R's `kmns.f`, the StatLib AS 136 file,
Burkardt's ASA136 or any translation of them, apart from the incidental
exposures listed in `specs/CLEAN_ROOM.md`; R and the published program were
run only as black boxes.  Two engines: the bit-reproducing presets with
their published semantics run the engine of the `hartigan-wong` package
(`hartigan_wong.engine.run`, Cython + C kernels); the robust preset, the
developer switches and every extension (rigorous test, cycle detection,
orders, partition start) run `hartigan._hwext` (Cython).  Both read float32
data as `fl(fl64(x) − μ)` without a float64 copy.  The pure-Python
`hartigan.reference.hartigan_wong`, written from the current specification
by a separate implementer, is the readable model; the tests compare both
engines with it.

**Algorithm.** Initial partition: nearest and second-nearest initial centre of
every point (ties to the lowest index); centres = member means. Each
iteration is an *optimal-transfer pass* (points in order; point *i* in
cluster *a* is tested against its second cluster and every *live* cluster,
moving to the cluster with the smallest insertion cost if that is below its
removal cost; a cluster is live for *m* steps after it changed) followed by a
*quick-transfer stage* (points cyclically, each only against its second
cluster, while one of the two changed within the last *m* steps; ends after
*m* steps without a transfer). Convergence: *m* consecutive optimal-transfer
visits without a transfer; with *k* = 2 the algorithm stops after the first
quick-transfer stage. Centres are updated incrementally on each transfer and
recomputed from the final partition at the end. Every rounded operation
(distance accumulation order, the comparison forms `δ < R ⊘ a⁺` and
`δ < r ⊘ a⁺`, the incremental update `(c·n ∓ x)/(n ∓ 1)`) follows the
specification, so `hartigan-wong-r` reproduces R bit for bit (on the R
fixtures and random problems, Linux x86-64; deviations table:
[docs/conventions.md](https://github.com/lederman-group/hartigan/blob/main/packages/hartigan/docs/conventions.md)).

**Two engines, one set of switches, frozen presets.** The published presets
run on the engine of `hartigan-wong` (`hartigan_wong.engine`), the robust
preset and every extension on `hartigan._hwext`: two clean-room
implementations of the same specification (not one engine). Both take the
switches `quick_transfer`, `live_sets` (`exact` | `burkardt` | `off`),
`qtran_cap` (none | R's `min(2³¹−1, 50 n)` | C), `tie_tol`, `cycle_detection` plus the estimator's
`finish`/`center` and the error semantics. Each public name maps to a frozen,
versioned preset (`hartigan._hw.PRESETS`, reported in
`fit_info_["hartigan_wong"]["preset"]`, e.g. `"hartigan-wong-r/v1"`):

| `algorithm=` | switches | for whom |
|---|---|---|
| `"hartigan-wong"` (v1) | quick transfer, exact live sets, R's cap as a safety net, `tie_tol="rigorous"` (§3.1), cycle detection, exact finish (`finish="polish"`, within the `max_iter` budget), centred data, empty initial clusters refilled | everyone: the robust Hartigan-Wong |
| `"hartigan-wong-r"` (v1) | quick transfer, exact live sets, R's cap, `tie_tol=0`, raw coordinates, R's errors / `iter` / `ifault` / warnings | interoperability with R `stats::kmeans` |
| `"hartigan-wong-1979"` (v1) | quick transfer, exact live sets, no cap, `tie_tol=0`, raw coordinates, faults 1/3 are errors | reference / research (published behaviour, binary64) |

Golden tests (`tests/test_hartigan_wong_golden.py`) pin the two
bit-reproducing presets to the oracle fixtures; a preset is never changed in
place (a change gets a new version).  The raw switches are reachable only
through the private developer API `hartigan._dev.hartigan_wong`
([developer guide](https://github.com/lederman-group/hartigan/blob/main/packages/hartigan/docs/developer.md)), which is tested on every combination
(36: `quick_transfer` × `live_sets` × `qtran_cap` ∈ {none, R, 50} ×
`tie_tol` ∈ {0, rigorous}) against the oracle where one exists.

**Robustness extensions** (only in `hartigan-wong`; all `0`/off in the
bit-reproducing presets):

* *Rigorous transfer test.* Both stages transfer only if the exact SSE
  certainly decreases (§3.1(e), which specifies the rule exactly; the error
  radius of each centre is tracked through the incremental updates).  The
  candidate is still chosen by the published scan on computed costs; if it
  is not certainly better, the point stays.  Rounding-level "gains"
  (near-duplicate points) therefore cannot drive cycles; improvements the
  engine leaves (rounding level, or to a candidate other than the scan's
  best) are made by the certified end below.
* *Step cap* `50 n` per quick-transfer stage as a safety net.
* *Cycle detection.* A 64-bit Zobrist hash of the partition is recorded at
  the end of every optimal-transfer pass and every full quick-transfer sweep
  with transfers. In exact arithmetic every transfer lowers the SSE, so a
  partition can never recur; a recurrence means rounding-driven cycling →
  stop (fault 6, `ConvergenceWarning`).
* *Certified end.* The result is classified against recomputed centroids
  (§3.1); if any transfer is certainly allowed (incremental-update drift, a
  cap or cycle stop, a certain candidate other than the scan's uncertain
  best, §3.1(e) 8), exact sequential passes finish the run; undecided
  points are settled in exact arithmetic (§3.2). The result is an exactly
  verified Hartigan fixed point unless `max_iter` stops it.

**Faults and reporting.** `fit_info_` holds R's `ifault` (0 converged; 2
`max_iter` reached; 3 `k` ∉ (1, n) — the trivial partition; 4 quick-transfer
cap; package extensions: 5 = safety stop of a quick-transfer stage after
`S = min(2³¹−1, 1000 n)` steps — applied to every stage whatever the cap, the
cap winning a tie, so only stages without a cap or with an integer cap
`C > S` reach it (spec [HW-17]) — 6 = cycle detected) and R's `iter` (`max_iter + 1` on
fault 2); `n_iter_ = min(iter, max_iter)` + exact finish epochs, at most
`max_iter` in total. Warnings
for faults 2 and 4 use R's texts. `hartigan-wong-r` raises R's errors
(*"empty cluster: try a better set of initial centers"*, *"number of cluster
centres must lie between 1 and nrow(x)"*, *"initial centers are not
distinct"*) and reports R's MacQueen result for `k = 1` (`iter = 1`, no
`ifault`); `hartigan-wong-1979` raises for its faults 1 and 3;
`hartigan-wong` refills empty initial clusters like every other algorithm.

**Speed.** Point-contiguous storage (row-major `X`, centre rows contiguous).
The specification's distance is a sequential sum (a single dependency chain);
both engines evaluate the same rounded terms with vectorised kernels (`_hwext`:
16 lanes, chunks of 128 terms, for d ≥ 16, ISA variants like the core;
`hartigan-wong`: run-time AVX-512/AVX2/SSE2 dispatch) and early abandoning,
and decide every comparison on certified
intervals: any summation order of *d* non-negative terms lies within a factor
`1 ± γ_{d−1}` of the exact sum, so the sequential value is within
`v (1 ± e)`, `e ≈ 2(d+4)u`, of the fast value `v`. The rounded operations
applied afterwards (`× a`, `/ a`, `− c`) are monotone, so interval end points
map to end points. Only overlapping intervals (exact ties, rounding-level
differences) trigger the sequential sum. Removal costs are cached while
the point's cluster is unchanged. Decisions are bit-identical with and
without these accelerations (tested; `fast_distances=False` in the developer
API).  `packages/hartigan-wong/benchmarks/timing.py` times the engine
against R on the same machine.

**Not offered.** Single-precision arithmetic of the published program
(fixtures `prec=f32` are not reproduced); the published program's `IFAULT =
3` on success (`fixtures/FLAVOURS.md` D9) is reported as 0.

### 2.5 `hogwild` – Hogwild Hartigan (Pfeffer et al. 2026)
The Hogwild Hartigan algorithm of Pfeffer, Silva-Sánchez, Chen and Lederman
(arXiv:2612.24756, 2026); the implementation is ours: no code of the
authors' release (MIT-licensed) is used.  Each pass *t*: one uniformly random member of every non-empty cluster
is held out; a uniform batch of `B = min(⌈p·n⌉, n − k)` other points
(`p = batch_fraction`, default 0.75, the value of the paper's experiments) is evaluated **in
parallel** against the frozen pass-start state (exact test with pass-start
centroids and weights, with the accelerations above); all transfers are then
applied at once (sequentially in batch order).  All draws of pass *t* come
from `Rng(derive_seed(hogwild_key, t))`.  The hold-out guarantees no cluster
empties.  SSE is *not* monotone across passes.  After `patience` consecutive
passes without transfers (default `⌈1/p²⌉` if p > 0.33 else 10, the
paper's rule):

* `finish="certify"` (default; the paper's certificate loop) – full exact check of every point; if
  some point would move, nothing is applied and passes resume, until the
  certificate holds or `max_iter` passes have run;
* `finish="polish"` – exact sequential epochs with the remaining budget; the
  first one is the exact all-points certificate.

**Stagnation exit** (ours, opt-in: `stall_fraction`, default 0 = off).  At
large *n* the tail of a run can move a handful of points per pass for many
passes, so the paper's rule (`patience` passes with *no* transfer) is rarely
met and each pass costs a full scan.  With `stall_fraction = f > 0`, after
`max(patience, 3)` consecutive passes with at most `⌊f n⌋` transfers the
passes end and exact sequential epochs finish the run
(`fit_info_["hogwild_stalled"]`); their live sets make the tail cheap.

**`tol`** (ours; default 0 = off): the passes stop when the transfers of the
last `patience` passes lowered the SSE by at most `tol` times the SSE
(tracked from the transfers' changes, re-anchored at every recomputation of
the state; `stop_reason="tol"`).

`n_iter_` counts passes (+ polish epochs); certificate checks are reported in
`fit_info_["n_certificates"]` and not counted.
As `p → 1` the passes approach naive batch Hartigan, which can oscillate;
the budget bounds it.

**Engines (`hogwild_engine`, CPU backend).**  How the passes and the
certificates evaluate their points; the polish and the exact resumption
always use the sequential search's `engine`.  Both engines make identical
decisions (same draws, transfers, labels, iterations, returned values; only
the work counters `n_skip_*`, `n_partial`, `n_full` and the batched polish's
`n_certified` / `n_engine_fallbacks` differ, as diagnostics).

* `"direct"` (default): each point goes through the accelerations of §2.2
  and, if they do not settle it, a full evaluation (every cluster, early
  abandoning).
* `"gemm"`: the same O(1) tests first (single member, live set, bound,
  partial evaluation); the points that need a full evaluation are collected
  in blocks of `R = clamp(2²¹/(d + k), 16, 256)` rows and screened with one
  float32 GEMM per block, `v_ij = ‖x̂_i‖² + ‖ŵ_j‖² − 2 x̂_i·ŵ_j`.  A
  cluster is removed only if a rigorous lower bound of the core's computed
  distance `D̂_ij`, derived from `v_ij` (§3.3), reaches the abandoning
  bound of the transfer test (early abandoning, §2.2 item 3: a cluster whose
  `D̂_ij` reaches it can neither win nor make the point undecided).  Rows
  with more than `8 + ⌊k/8⌋` survivors are screened again by a float64
  GEMM (exact rows and centroids, a near-tight bound).  The survivors go
  to the unchanged transfer test as its candidate list, so its verdict is
  the verdict on all clusters.  The bounds kept for later passes
  (`l` of §2.2 item 2) come from the computed distances and the screen's
  lower bound of the removed clusters' distances: valid but different
  from the direct engine's, hence the different work counters (and, as
  the batched polish starts from them, its drift-certificate count).
  SciPy's BLAS (`scipy.linalg.cython_blas`, pointers fetched at run time;
  no build dependency) runs on one thread inside each worker of the
  native pool, which decide blocks in parallel (a cached threadpoolctl
  controller limits the BLAS libraries to one thread, process-wide and
  reference-counted across overlapping fits, while any gemm fit runs;
  threadpoolctl cannot limit Apple's Accelerate, SciPy's BLAS on macOS,
  which may then use threads of its own: speed only).  The
  screen pays off when the full evaluations dominate a pass, i.e. at large
  `k·d` with weakly separated clusters (README, "Hogwild engines").
* `"auto"`: `"gemm"` iff `k ≥ GEMM_MIN_CLUSTERS = 32` (`hartigan._kmeans`)
  – a fixed rule on the shape, never on timings; not the default.  The
  crossover is in *k*, not in `n·k·d` or *d*: the direct engine's full
  evaluation abandons most of its k − 1 distances early, so with few
  clusters there is little for the screen to save, while from a few dozen
  clusters on the screen wins at every *n* and *d* measured (8 threads,
  1 thread; d = 2 … 5·10⁴, n = 40 … 6·10⁵): ≥ 1.05× for k ≥ 32 except
  0.96× at d = 2, 0.83–1.0× for k ≤ 16 on problems of well under a
  second, up to 12× at k = 1000 (README, "Hogwild engines").

### 2.6 `smartigan`, `smartigan*` – Clément & Steinerberger (2026)
Sweep *t = 0..N−1* (N = `smartigan_sweeps`, default 20; the paper states no
value) over a fresh random permutation; a point (not a singleton) moves to the
best other cluster *j* iff `cost_ij ≤ f(t)·stay_i`, `f(t) = 3/2 − t/(2N)`.
Stops early after a sweep without transfers. Because *f > 1* until the end,
loss-increasing transfers are accepted, and the final partition **need not be
a Hartigan (or even Lloyd) fixed point**; `hartigan_stable_` reports an exact
verification and `converged_` equals it. In the high-noise / high-dimensional
regime any *f ≥ 1 + O(signal/noise)* accepts nearly every transfer, so plain
Smartigan degenerates into churn there. `smartigan*` appends exact epochs and
restores the Hartigan guarantee.

### 2.7 Default
`algorithm="sequential"`, `order="reshuffle"`, `engine="auto"` (§2.1),
k-means++ seeding.  It is exact (every decision is the textbook transfer
test), deterministic given `random_state`, thread-count invariant, and ends at
a verified Hartigan fixed point.  There is no automatic algorithm choice:
`hogwild` makes different decisions and is opt-in.  See the README's "which
algorithm when" table.

### 2.8 Initialisation and empty-cluster refill
Greedy k-means++ (`2 + ⌊ln k⌋` local trials, weighted), computed in one pass
over `X` per centre (distances to all trials at once), with fixed-chunk
reductions so the choice is thread-count invariant. Also `"random"` rows,
`"random_partition"` (balanced random labels — the init under which Lloyd
fails catastrophically in the high-dimensional regime of Lederman et al.,
ICML 2026, arXiv:2602.09936), arrays, callables (they
receive a `RandomState` built from the restart's init stream).

**Refill.** Empty clusters (duplicate centres; duplicate rows chosen as seeds;
k > #distinct points) never persist, for every algorithm: in index order, each
empty cluster receives the point with the largest weighted cost
`w‖x − c‖²` from the cluster with the largest SSE among clusters with ≥ 2
members (ties: more members, then a random choice from the `refill` stream);
the source cluster's statistics are updated before the next empty cluster is
served.  This is deterministic given `random_state`, never empties another
cluster, and reproduces scikit-learn's expected result in its
`test_kmeans_empty_cluster_relocated`.  Afterwards clusters cannot become
empty (singletons never move; hogwild holds one member of every cluster out).
Exceptions: `hartigan-wong-r` raises R's error, `hartigan-wong-1979` its
fault 1 (both define that behaviour).

### 2.9 Split/merge relocation (`relocate=True`)
Single-point transfers cannot repair a seeding error (two centres in one true
cluster, one centre covering two).  After each verified fixed point a
relocation round (`_relocate.py`) looks for pairs (remove cluster *a*, split
cluster *c*): split candidates are the `max(8, ⌈k/8⌉)` largest-SSE clusters,
split by 2-means started on their top principal direction (power iteration
from the member farthest from the mean; ≤ 65536 sampled members for huge
clusters, from the `relocate` stream) with an exact gain `G_c`; removal
candidates are the `2·n_split` cheapest by the closed-form merge cost, with an
exact cost `R_a` of sending every member to its nearest other centre with the
receivers' means updated.  Pairs with `G_c − R_a > 0` are applied one by one
(disjoint touched clusters) and kept only if the exactly recomputed SSE of
all touched clusters drops by more than `1e-9 · SSE`; then the local search
resumes from the new partition (stream keys of round *r*), within the same
`max_iter` budget.  Rounds stop when no pair is accepted (≤ 50 rounds); a
guard keeps the previous fixed point should a non-monotone engine end higher.
Hence: SSE strictly decreases across rounds, the result is a verified
Hartigan fixed point, and without an accepted pair the result equals the run
without relocation.  Not available for `smartigan` (no fixed point)
and the bit-reproducing `hartigan-wong-r` / `-1979`.

### 2.10 Iteration budget and `labels_`
`max_iter` is one budget per restart for all phases (sequential epochs,
Hartigan-Wong iterations, hogwild passes, Smartigan sweeps, exact polish /
finish epochs, resumed searches after relocation), so `n_iter_ ≤ max_iter`
always.  A phase that finds the budget exhausted stops with
`converged_=False` and a `ConvergenceWarning`.

`labels_` follows scikit-learn: if the selected run is a verified Hartigan
fixed point, `labels_` is its partition (Lloyd-stable, hence equal to
`predict(X)` except at rounding-level ties between (near-)identical centres,
where the partition is kept so no cluster empties).  Otherwise (`max_iter`,
`tol`, plain Smartigan) a final assignment step runs with `predict`'s kernel
on the original `X` and the returned `cluster_centers_`: samples whose centre
is not the nearest move to it (exact ties keep the partition);
`fit_info_["n_relabelled"]` counts them and `inertia_` is then the distance
sum to those centres.  `hartigan-wong-r` / `-1979` keep their partition
(R's `cluster`).  `hartigan_stable_` always describes `labels_`: the
search's certificate (`fit_info_["search_stable"]`) when `labels_` is the
partition, else an exact verification of `labels_` (rigorous classification
with the centring term, undecided points in rational arithmetic on `X`).
That verification needs only a yes or no: it takes fixed chunks of 2¹⁶
samples (the relabelled samples first, then the rest in index order) and
stops after the first chunk with a violation, so a stop away from a fixed
point costs a chunk or two instead of a pass over every sample.  The chunks
do not depend on the thread count or the backend; `fit_info_["final_check"]`
reports the counts of the chunks checked and whether the check was
complete.  A backend with the optional `hartigan_classify` (the GPU)
classifies every sample at once, bit for bit as the core; the same chunks
are then walked, so the answer and the counts are the same.  If that
classification fails (raises, or returns anything but `uint8` codes 0-2 of
the right shape), a `RuntimeWarning` and a WARNING log record name the
backend and the error, and the CPU core classifies (`by` is then `"cpu"`).
The backend is not asked again in the same fit (its restarts and exact
rounds), so a fit warns once; `fit_info_["backend_classify_error"]` keeps
the warning (`None` when nothing failed).

## 3. Numerics

* **Precision policy.** Cluster sums, centroids, distances, costs, decisions
  and the inertia are float64 for every algorithm and both input dtypes.
  float32 input is used as stored (no float64 copy of `X`): every engine
  (the core's kernels, `_hwext`, the `hartigan-wong` engine) reads a
  row element as `fl64(x) − μ` (μ = the centring
  offset, zeros when not centring), which is bit-identical to the float64
  path, whose centred copy holds exactly `fl64(x − μ)`.  The column means are
  computed by the core in a fixed chunked order, identical for both dtypes.
  Hence float32 input gives a *bit-identical* partition (of the
  positive-weight samples), iteration counts and inertia to the same values
  in float64 (tested for every algorithm, with and without an offset).
  Centring only changes the search's rounding; when it merges distinct
  values of a column (0, 1, 2, 3 next to 1e20) the search sees them as one
  point, but the returned moments and `hartigan_stable_` are computed from
  the original values (the centring term of §3.1 makes the certificate
  rigorous for `X`, undecided points are decided on `X`; with
  `copy_x=False`, on the restored `X` and the centred coordinates).
  `cluster_centers_` are returned in the input dtype (scikit-learn's
  convention; float64 for integer input).  Labels assigned with `predict()`'s
  kernel -- zero-weight samples and the final assignment step after a stop
  at a non-fixed point -- use these returned centres, so that
  `labels_ == predict(X)`; for float32 input they can differ from the
  float64 run (we chose consistency with `predict`).  There is
  no reduced-precision decision mode.
* **Sums and drift control.** Cluster sums and weights are double-double
  pairs updated with the error-free TwoSum (`S ∓= w·x`), and recomputed from
  the labels (per cluster, members in index order, cascaded TwoSum) whenever
  `64·transfers ≥ n` since the last recomputation; centroids are
  `fl(fl(S + S_lo)/W)`, within a few ulps of the exact means (§3.1). An epoch
  without transfers certifies the *current* statistics; the result is only
  declared converged if the recomputation leaves every bit of the centroids,
  weights and counts unchanged, otherwise another (cheap, accelerated) epoch
  runs.
* **Transfer test and termination.** The textbook strict test can cycle in
  floating point: e.g. exact duplicate points split over two clusters have a
  removal cost that is pure rounding noise (~1e-31) and an insertion cost of
  exactly 0 (found by the property tests). The rigorous rule (§3.1) makes a
  transfer only if the *exact* SSE decreases, so no partition repeats; in
  addition every loop is capped (`max_iter`, the Hartigan-Wong quick-transfer
  cap, Smartigan's schedule).  `tie_tol` is an optional *relative* margin on
  top (default 0).  Rescaling `X` by a power of two changes nothing; other
  factors and translations (through centring) change decisions only for
  transfers whose gain is within the rounding bound (tested).
* **Hartigan-Wong and rounding.** Implementations of Hartigan-Wong that run
  the arithmetic in single precision can fail to terminate (rounding makes a
  transfer and its reverse both look improving), and in double precision the
  quick-transfer stage cycles on near-duplicate points (R stops it with its
  step cap). `hartigan-wong` computes in float64 with the rigorous test, the
  cap, cycle detection and an exact finish, so this cannot happen; we test a
  hard float32 high-dimensional case and the near-duplicate fixtures. The
  bit-reproducing presets keep the published behaviour (see the developer
  guide for which settings can cycle).
* **Scale.** Data are centred; values of magnitude 1e±30 work (tested).
  From about 1e154 squared distances overflow: the rigorous test then
  decides nothing that depends on an infinite value (§3.1(d)), so
  `hartigan_stable_` stays exact, but the floating-point search stalls and
  the exact rounds of §3.2 do the work (slow; rescale such data).
* **Certificates.** The batched and bound certificates include a relative
  slack `s = 1e-10 + 8(d+16)ε` covering rounding of the stored distances, the
  drift norms and the exact test's own evaluation; ambiguous cases fall back
  to exact evaluation.

### 3.1 Rigorous transfer test: a bound on the rounding error of the computed gain

Notation: `u = 2⁻⁵³`, `γ_m = mu/(1 − mu)`; engine coordinates `x̃` (float64
input as stored, or the centred copy `fl(x − μ)`; float32 input read as
`fl(fl64(x) − μ)`); `Xm = max |x̃_iq|`, `Pm = max |fl(w_i x̃_iq)|`; exact
cluster statistics `W_j = Σ w_i`, `c_j = Σ w_i x̃_i / W_j` of the current
members.

**(a) Centroid error radius ρ_j.** Sums are double-double pairs
`(S, S_lo)`.  TwoSum is error-free (`s + e = a + b` exactly), so only the
additions into `S_lo` round, each by at most `u |S_lo|`, and `|S_lo| ≤ m u n
Pm` after `m` steps: `|S + S_lo − Σ fl(w x̃)| ≤ m² u² n Pm` per coordinate.  A
recomputation runs at least every `n/64` transfers plus one epoch (≤ n
transfers) and itself adds `n_j` terms, so `m ≤ 3n + 16`.  With unit weights
the products are exact and `W_j` is an exact count, so
`ĉ = fl(fl(S + S_lo)/W_j)` (two roundings) satisfies
`|ĉ_q − c_q| ≤ 3u|ĉ_q| + m²u² n Pm / W_j`.  With weights add the product
rounding `(u n_j Pm + (n_j + 4 + w_max)·2⁻¹⁰⁷⁴) / W_j` (products `w x̃`
that underflow are off by up to `2⁻¹⁰⁷⁵` each, and division by a small
`W_j` amplifies that) and the weight-sum error
`δW = uŴ_j + m²u² n w_max + 2⁻¹⁰⁷⁴` (relative `δW/Ŵ_j` on the centroid;
ρ = ∞ if `δW > Ŵ_j/4`).  Taking 2-norms through `√d · max_q`:

    ρ_j = √d · [ 3u max|ĉ_j| + m²u² n Pm / W_j  (+ weight terms) + 2u Xm·[centred] ] · (1 + 2⁻¹⁰)

The last term covers the rounding of the centring itself
(`|x̃ − (x − μ)| ≤ u|x̃|` moves the point and the exact mean by at most
`u √d Xm` each), so all statements below hold for the **caller's
coordinates**, not only for the centred copy.  ρ_j is a function of the
stored centroid, weight and count only, so unchanged clusters keep
bit-identical bounds (live sets stay valid).

**(b) Distance bounds.** Distances are always formed from direct differences
`t̂_q = fl(x̃_q − ĉ_q)` (never the `‖x‖² − 2x·c + ‖c‖²` expansion), and
`D̂ = Σ fl(t̂_q²)` in any summation order satisfies
`|D̂ − ‖t̂‖²| ≤ γ_d ‖t̂‖²` (plus `d·2⁻¹⁰⁷⁴` for underflow).  The exact
difference vector `t = x̃ − c_j` has `‖t − t̂‖ ≤ ρ_j + u‖t̂‖`.  Hence the exact
squared distance `D` satisfies

    √D ∈ [ √D̂ (1 − g) − ρ_j ,  √(D̂ + tiny) (1 + g) + ρ_j ],   g = 1.01 (d + 8) u,

with `g` covering `γ_d/2`, the subtraction rounding and the rounding of the
`sqrt` and of the bound arithmetic.  The error is therefore
`≈ 2√D ρ_j + 2gD`: proportional to `u ‖c‖ ‖x − c‖` (and `u ‖x‖ ‖x − c‖`
for centred data), far below an absolute tie term `τ ‖x‖²` when
`‖x‖ ≫ ‖x − c‖`.

**(c) Factors.** The computed `f̂ = fl(w · fl(W / fl(W ± w)))` is within a
relative `3u` of the exact factor for unit weights (exact counts); weights add
`2δW/W_j` (insertion) or `2δW/(W_a − w)` (removal).  `rf = 16u` (+ those)
also covers the roundings of the bound products below.  With weights a
factor (and its product with `1 ± rf`) can also underflow: absolute error
`a_f = (2 + w)·2⁻¹⁰⁷⁴` (0 for unit weights: factors ≥ 1/2).  The only
member of a cluster has removal factor 0 (*pinned*: it certainly stays).  If
the computed `W_a − w` is not positive although the cluster has other
members (their weights are absorbed by rounding: weights more than `2⁵³`
apart), the exact factor is unknown: it is ∞, so `stay_hi = ∞` and the point
is undecided.

**(d) The rule.**  With `λ = 2⁻¹⁰⁷⁴`, `s_lo = (√D̂_j (1 − g) − ρ_j)₊` and
`s_hi = √(D̂_j + tiny) (1 + g) + ρ_j`:

    cost_lo_j = ((f̂_j (1 − rf_j) − a_f)₊ (s_lo² − λ)₊ − λ)₊
    cost_hi_j = (f̂_j (1 + rf_j) + a_f) s_hi² + λ

and likewise `stay_lo`, `stay_hi` for the own cluster.  A transfer to *j* is
allowed iff `cost_hi_j < stay_lo (1 − τ)`; the allowed candidate with the
smallest computed cost wins.  A point is *certainly stable* if
`cost_lo_j ≥ stay_hi` for every *j*, *certainly improvable* if some transfer
is allowed (τ = 0), and *undecided* otherwise (its best exact gain is within
the rounding bound of zero: exact ties, duplicates).

*Underflow.* With tiny or subnormal weights, or tiny data, factors, squares
and costs can round to subnormals or to 0, where a relative error bound
fails (round to nearest gives `|fl(xy) − xy| ≤ u|xy| + λ/2`; additions are
exact in the subnormal range).  Every product and quotient that can
underflow therefore gets an absolute term (`a_f`, the `λ`s above, those of
(a)).  `stay_hi ≥ λ`, so a point whose costs all compute to 0 is undecided,
not certainly stable.  The abandoning bound of §2.2 item 3, which proves
`cost_lo_j ≥ stay_hi` from `D̂_j` alone, is
`fl(stay_hi·abq_j) + abc_j + 8λ` for unit weights and
`(fl(stay_hi·kAbandon) + 4λ)/(f̂_j (1 − rf_j) − a_f) + abc_j + 4λ` with
weights (∞ unless the divisor is positive), with
`abc_j = (ρ_j²/η + tiny + 2⁻¹⁰⁴⁴)·kAbandon` (`ρ_j²` can underflow, and
`1/η` amplifies that).  The bound skip of §2.2 item 2 decides only from
normal products (squares of values of at least `2⁻⁵¹¹`) and factors of at
least `2⁻¹⁰⁰⁰`, whose relative errors its slack covers (the absolute terms
are below `2⁻⁴⁶` of them).  Each term is below half an ulp of the value it is added to (or
subtracted from), so rounding absorbs it, unless that value is below
`2⁻¹⁰¹⁷` (for `a_f`: unless `f̂ (1 ± rf)/(2 + w) < 2⁻¹⁰²¹`; for `2⁻¹⁰⁴⁴`:
unless `ρ_j²/η < 2⁻⁹⁹¹`).  At normal scales the decisions are therefore
bit-identical to those without the terms (`tests/test_underflow.py` covers
the small scales).

*Non-finite values.* An overflowed (or NaN) distance, cost or bound proves
nothing (exact squared distances of float64 data can exceed the float64
range), so only finite comparisons decide: a transfer is allowed only if
`stay_lo (1 − τ)` is finite, and *j* is excluded (can neither be allowed
nor leave the point undecided) only if `D̂_j` reaches a finite abandoning
bound (an overflowed sum exceeds it in exact arithmetic too) or
`cost_lo_j ≥ stay_hi` with `D̂_j` and `stay_hi` finite.  Any other
candidate leaves the point undecided, and the exact check decides (§3.2).
For finite values this is the rule above, so nothing changes below the
overflow threshold.  Bounds built from an overflowed distance (the lower
bound of §2.2 item 2, the batched certificate's drift bounds) are 0.  The
bound skip of §2.2 item 2 proves exact stability on its own; above the
threshold it can keep a point that the full test would leave undecided
(both sound).  Consequences:

* every transfer strictly lowers the exact SSE → no cycling, also on exact
  duplicates (cycle detection, the quick-transfer cap and `max_iter` remain
  as safety nets);
* only improvements smaller than `cost_hi − cost_lo + stay_hi − stay_lo`
  (rounding level) can be missed by the floating-point engines, and those are
  found and applied by the exact check (§3.2);
* far-apart groups and large offsets converge to exactly verified fixed
  points (`tests/test_exact_fixed_point.py`).

Sqrt-free *prefilters* (`(a ± b)² ≤/≥ (1 ± η) a² + (1 ± 1/η) b²`,
`η = 2⁻³⁰`, far above the rounding of these few operations) are used only as sufficient conditions (live-set and bound skips,
early abandoning of distance sums, batch certificates), so every engine makes
exactly the decisions of the rule (tested bit for bit against
`hartigan.reference`, which evaluates the rule in full).

**(e) Hartigan–Wong (`"hartigan-wong"` preset v1).**  This engine does not
use the statistics of (a): it keeps the specification's incremental centres
([HW-5], [HW-9] of `specs/HARTIGAN_WONG_SPEC.md`) and tracks a bound on
their error through every update.  Its test has the shape of (d), but with
its own radius, constants and evaluation order, and it is applied to **one
candidate per visit**.  The following is the complete, normative definition
of the preset's decisions: an implementation that follows it reproduces the
engine bit for bit (golden inputs: `tests/data/robust_hw_golden.npz`, see the
end of this section).

*Arithmetic.*  binary64, round to nearest even, no fused multiply–add and no
extended precision.  `⊕ ⊖ ⊗ ⊘` are the rounded operations, `√̂` the correctly
rounded square root; an expression is evaluated exactly in the order of its
parentheses.  `u = 2⁻⁵³`.  Products with a power of two (`2u s_d`, `u s_d`,
`u M_l`, `(d + 8)u`, `n_l u`) are written unrounded: they are rounded like
every other operation, which changes nothing unless they underflow.
`1 ± 2⁻⁴⁹` (= `1 ± 16u`),
`1 + 2⁻⁵¹` (= `1 + 4u`), `1 + 2⁻¹⁰`, `1 + 2⁻²⁰` are exact constants;
`fl(1.01)` and `fl(2.0001)` are the doubles nearest to those decimals.

*Coordinates and distances.*  All quantities live in **engine coordinates**
`x̃` (§3): float64 input as stored (`center=False`) or the centred copy
`x̃ = x ⊖ μ`; float32 input is never copied, each element is read as
`x̃ = fl64(x) ⊖ μ` (μ = 0 without centring), which is the same double as for
float64 storage of the same values, so float32 and float64 input give
identical results.  μ is the column mean of §3 (computed by the core in a
fixed order; replaced by 0 if it overflows).  The squared distance of point
*i* to centre *l* is always the specification's sequential sum ([HW-1])
`D̂_il = (…((0 ⊕ t̂₁⊗t̂₁) ⊕ t̂₂⊗t̂₂) …) ⊕ t̂_d⊗t̂_d`, `t̂_q = x̃_iq ⊖ ĉ_lq`.
(The engine evaluates other summation orders first, but only as certified
intervals; every decision equals the one made with `D̂`, §2.4.)  `n_l` is
the current size of cluster *l*, `a⁺_l = n_l ⊘ (n_l + 1)` and
`a⁻_l = n_l ⊘ (n_l − 1)` its current factors ([HW-9]).

**1. Constants** (fixed for the run; *d* = number of features):

* `s_d = √̂d ⊗ (1 + 2⁻⁵¹)`;
* `g = ((d + 8)u) ⊗ fl(1.01)`, `g⁻ = 1 ⊖ g`, `g⁺ = 1 ⊕ g`;
* `t_d = (d + 1)·2⁻¹⁰⁷⁰` (exact; covers underflow of the squares);
* `X_m = max_{i,q} |x̃_iq|` over all rows given to the engine;
* centring term `σ = ((2u s_d) ⊗ X_m) ⊗ (1 + 2⁻¹⁰)` if the run is centred,
  `σ = 0` otherwise.  "Centred" is the switch `center` (True in the preset),
  also when μ was replaced by 0 and also for float64 input centred in place
  (`copy_x=False`).

**2. Error radius** `e_l ≥ ‖ĉ_l − c_l‖₂` (`c_l` the exact mean of the
current members, engine coordinates):

* *Start.*  After the member means of [HW-5] (in the preset: after the
  nearest-centre start; again after the restart from the refilled partition
  when an initial cluster is empty), with `M_l = max_q |ĉ_lq|`:

      γ_l = (n_l u) ⊘ (1 ⊖ n_l u),
      e_l = (s_d ⊗ ((u M_l) ⊕ (γ_l ⊗ X_m))) ⊗ (1 + 2⁻¹⁰).

* *Transfer* of a point from *a* to *b* ([HW-9]; `n_a ≥ 2`, `n_a`, `n_b` the
  sizes before the move): after the centre updates, with
  `f_a = n_a ⊘ (n_a − 1)` and `f_b = n_b ⊘ (n_b + 1)` (the factors `a⁻_a`,
  `a⁺_b` before the move), and `M⁰_l`, `M¹_l` = `max_q |ĉ_lq|` before and
  after the update of cluster *l*:

      e_a ← ((e_a ⊗ f_a) ⊕ ((u s_d) ⊗ ((M⁰_a ⊗ f_a) ⊕ (fl(2.0001) ⊗ M¹_a)))) ⊗ (1 + 2⁻²⁰),

  and the same for *b* with `f_b`.  The radius of every other cluster is
  unchanged (bit for bit), and radii are never recomputed during the run.
* `ρ_l = e_l ⊕ σ`.

  Why this bounds the error: a naive sum of `n_l` terms followed by one
  division has `|ĉ_q − c_q| ≤ u|ĉ_q| + γ_{n_l} X_m`; an update
  `ĉ' = fl(fl(fl(ĉ n) ∓ x)/(n ∓ 1))` satisfies per coordinate
  `|ĉ' − c'| ≤ |ĉ − c| n/(n∓1) + u|ĉ| n/(n∓1) + 2.0001 u|ĉ'|`; `√d`
  converts maxima to 2-norms; the factors `1 + 4u`, `fl(1.01)`, `1 + 2⁻¹⁰`,
  `1 + 2⁻²⁰` absorb the rounding of the bound arithmetic itself; σ is the
  centring term of (a) (statements hold in the caller's coordinates).

**3. Cost bounds.**  For a squared distance `D̂` to centre *l* and a factor
`f` (`a⁺_l` for an insertion, `a⁻_l` for the removal from the own cluster):

    s⁻ = (√̂(max(D̂ ⊖ t_d, 0)) ⊗ g⁻) ⊖ ρ_l,     cost⁻(f, D̂, l) = (f ⊗ (1 − 2⁻⁴⁹)) ⊗ (s⁻ ⊗ s⁻)  if s⁻ > 0, else 0;
    s⁺ = (√̂(D̂ ⊕ t_d) ⊗ g⁺) ⊕ (ρ_l ⊗ (1 + 2⁻⁵¹)),   cost⁺(f, D̂, l) = (f ⊗ (1 + 2⁻⁴⁹)) ⊗ (s⁺ ⊗ s⁺).

The exact cost `f_exact · ‖x̃_i − c_l‖²` lies in `[cost⁻, cost⁺]`.
Differences from (b)–(d) of the other engines: ρ comes from 2 (not from
(a)); `t_d` is also subtracted inside the lower root; ρ is inflated by
`1 + 4u` in the upper bound; the factor's relative error is a flat `16u`
(unit weights: the preset accepts weights 0 and 1 only, and the zero-weight
rows never reach the engine); σ includes `s_d` and
`1 + 2⁻¹⁰`.

**4. The rule.**  Point *i* in cluster *a*, candidate *b*:

    move(i, a, b)  ⟺  cost⁺(a⁺_b, D̂_ib, b)  <  cost⁻(a⁻_a, D̂_ia, a) ⊗ fl(1 − τ)

(strict), with τ the estimator's `tie_tol` margin (`"auto"`, the default,
is τ = 0, and then the product is exact; the developer API uses τ = 0).
`move` implies that the exact SSE decreases.  If `s⁻ ≤ 0` for the own
cluster, no transfer out of *a* is possible.

**5. Optimal-transfer visit** ([HW-8] with its step 5 replaced).  Steps 1–4
are unchanged: points with `n_a = 1` are skipped; the scan starts from
`b = q_i` and visits the live candidates in increasing index order with the
published comparisons on computed costs (`D̂_il < R ⊘ a⁺_l` strictly,
`R = D̂_ib ⊗ a⁺_b`; the earlier candidate is kept on ties).  **The rounding
bounds play no part in choosing *b*.**  Then exactly one test is made:

* if `move(i, a, b)`: transfer *i* to *b* ([HW-9], [HW-10]);
* otherwise the point **stays** and `q_i := b` – also when *b* is not
  certainly better than staying while another scanned candidate is (its
  radius may be much smaller).  No other candidate is tested ("no rescue");
  the published comparison `R < r_i` is not evaluated.

**6. Quick-transfer visit** ([HW-14] 3 replaced).  For `b = q_i` (when the
pair is examined, [HW-14] 1–2): transfer iff the published strict test
`D̂_ib < r_i ⊘ a⁺_b` holds, with `r_i = D̂_ia ⊗ a⁻_a` (and
`r_i ← r_i ⊗ fl(1 − τ)` if τ > 0), **and** `move(i, a, b)`.  Whenever the
squared distances are normal numbers, `move` implies the strict test, so
this is the rule alone; the conjunction fixes only the subnormal corner.

**7. Everything else** is the published algorithm on the sequential sums
`D̂` with its strict comparisons: the start (nearest and second-nearest
initial centre, ties to the lowest index; from a given partition, `q_i` =
nearest *other* mean), live sets, the convergence window [HW-11], the end of
the quick-transfer stage, [HW-15] (`k = 2`), [HW-19]/[HW-20].  Preset
extensions: R's step cap `50 n` per quick-transfer stage (fault 4) and
cycle detection (fault 6): the partition is recorded at the start, and
compared with all earlier records at the end of every optimal-transfer pass
that did not converge and after every quick-transfer sweep (also the last,
partial one), each time only if a transfer happened since the previous
record.  (The engine compares 64-bit Zobrist hashes; only a hash collision
could make it differ from exact recurrence.)  Since every transfer lowers
the exact SSE, no partition can recur and no transfer is ever undone by
rounding: the engine terminates (by [HW-11], the cap or `max_iter`), and
fault 6 cannot occur under the rule.

**8. End of the run** (`finish`).  Because only the scan's best candidate
is tested (5), and because the tracked radii (2) are typically larger
than those of recomputed statistics (a), the engine can converge ([HW-11]) at a partition
where some point still has a **certainly** improving transfer (golden cases
`stay_*`: B uncertain, L certain).  The engine's convergence is therefore
not a fixed-point certificate; the finish provides it:

* `finish="polish"` (the preset): unless the engine stopped at `max_iter`
  (fault 2) or was interrupted, the statistics are recomputed (§3, (a)) and
  every point is classified with rule (d) (margin τ).  If some point is
  certainly improvable, exact sequential epochs (the `sequential` engine's
  polish, §2.1–§2.2, budget `max_iter − n_iter` with
  `n_iter = min(iter, max_iter)`) finish the run, and their centres and
  inertia replace the engine's; otherwise the engine's [HW-20] centres and
  `tot.withinss` are kept and the run counts as converged (also after a
  fault 4 stop).  Then §3.2 as for every algorithm (classification with
  τ = 0, exact check of undecided points, exact resumption).  The result is
  a verified Hartigan fixed point unless `max_iter` stops it.
* `finish="certify"` (developer API only): the engine's partition is
  returned as is; `hartigan_stable` is §3.2's exact verdict (False in the
  `stay_*` cases, although the engine converged).

*Why this rule (and not "the certainly better candidate with the smallest
computed cost").*  It is the published visit (one candidate, `q_i` = the
cheapest computed alternative) with the published decision replaced by a
certain one, so the engine never makes a transfer the published algorithm
would not consider, and both choices are equally sound (every transfer
lowers the exact SSE).  A "rescue" would move points to a candidate whose
computed cost is *higher* than the scan's best, only in rounding-dominated
situations that the exact finish resolves anyway; the frozen preset keeps
the simpler, more conservative rule.  The R and 1979 presets keep the
published strict tests.

*Golden tests* (`tests/test_robust_hw_golden.py`,
`tests/data/robust_hw_golden.npz`, generator
`tests/data/make_robust_hw_golden.py`): inputs and this engine's outputs
(labels, `iter`, `ifault`, `n_iter`, inertia, `converged`,
`hartigan_stable`, transfer counts) for a construction where the scan's best candidate is not certainly
better and the point stays (`stay_*`),
decision flips bisected to adjacent inputs for one optimal-transfer
decision (`thr_*`; `rho_*` with the point at the candidate's centre, where
the radius decides; float64/float32, raw/centred, d = 2…64), one
quick-transfer decision after a propagated radius (`qt_*`), and the public
preset on data with outliers and near-duplicates (`nat*`).  The test also
re-derives every flip decision from items 1–6 of this section as written.

### 3.2 Exact verification and `hartigan_stable_`

Every run ends with a classification of every point against freshly
recomputed statistics (rule (d) with τ = 0; the last exact epoch is reused
when it already evaluated or provably skipped every point and found none
undecided).  `hartigan_stable_` is then **exact**: it is True iff no point
is certainly improvable and every undecided point is shown in exact
arithmetic to have no strictly improving transfer.  The exact check
(`hartigan._exact`, pure NumPy + Python integers, no shared code or tolerance
model with the engines) works on the caller's coordinates (for float64 input
with `copy_x=False`, the search checks the centred copy and every restart's
result is checked again, and finished, on the restored `X`):

* floats are dyadic rationals, so `x = X 2^e`, `w = ω 2^f` with integers;
  cluster sums `S_j = Σ ω X` and `Ω_j = Σ ω` are exact integers, and the
  transfer of *i* from *a* to *b* improves iff
  `‖Ω_b X_i − S_b‖² Ω_a (Ω_a − ω_i) < ‖Ω_a X_i − S_a‖² Ω_b (Ω_b + ω_i)`;
* a float filter decides most pairs first: centroids from correctly rounded
  sums (`math.fsum`, |ĉ − c| ≤ 2u|ĉ|, plus `u Σ|w x|/W` with weights),
  per-pair error `|D − D̂| ≤ γ_d T + 2√T r + r² + d·2⁻¹⁰⁷⁴`
  (`T ≥ ‖t̂‖²`, `r = ρ + u√T`), factors within `8u` (normal numbers only:
  a pair whose factor or weight ratio `W_b/(W_b + w)` is subnormal or 0 is
  left undecided), and the whole bound
  doubled; exact integer sums are formed on demand for the clusters of the
  remaining pairs only.  Where a float sum overflows (coordinates or
  weights near the float64 maximum), the cluster's float view comes from
  its exact sums: the correctly rounded centroid (a mean of finite values
  is finite) and weight (∞ if it overflows, which decides nothing).

If the exact check finds an improving transfer (rounding-level gain) and the
algorithm promises a fixed point (`sequential`, `hartigan-wong`, `hogwild`,
`smartigan*`), the transfer is applied in exact arithmetic and the exact
sequential search resumes from that partition within the `max_iter` budget
(at most 20 rounds; `fit_info_["n_exact_rounds"]`, `["n_exact_moves"]`).
Each round is bounded by the budget, and each exact move and each move of
the search strictly lowers the exact SSE, so the resumption cannot cycle.
Above the overflow threshold (§3.1(d)) most points can be undecided; each
round then decides them exactly (O(nkd) big-integer operations) and the
search can end at the round limit (`converged_=False`, `stop_reason
"max_iter"`).
For `hartigan-wong-r` / `-1979` the flag reports whether R's / the published
program's partition is a fixed point; nothing is changed.
`is_hartigan_stable(X, labels)` / `hartigan_violations` use the same
classification + exact check; `exact=True` runs the independent exact
implementation alone.  The testkit's verifier is a third, independent
implementation (rational arithmetic with `fractions.Fraction`).

### 3.3 The GEMM screen of `hogwild`: a lower bound of the computed distance

The transfer test (§3.1(d), §2.2 item 3) abandons cluster *j* for point *i*
once `D̂_ij ≥ A_j(SH_i)`, where `SH_i` is an upper bound of the stay cost
and `A_j = SH β_j + abc_j` is non-decreasing in `SH` (`β_j = abq_j`; with
weights `β_j` uses `W_j/(W_j + w_max)` for the insertion factor and
`SH/w_i` per row).  The screen removes *j* only if it proves
`D̂_ij ≥ A_j`; the transfer test then cannot be affected (§2.5).

* The distance kernel's computed value satisfies
  `D̂ ≥ glo2 ‖x̃_i − ĉ_j‖² − tiny` (§3.1(b)), so it suffices to show
  `‖x̃_i − ĉ_j‖² ≥ T_j = (SH β_j + abc_j + tiny)/glo2`.
* float32 screen: `σ` is a power of two with `σ max(Xm, max|ĉ|) < 1`
  (clamped, see below);
  rows `x̂ = fl32(σ x̃)`, centroids `ŵ = fl32(σ ĉ)`; `q = ‖x̂‖²`,
  `t = ‖ŵ‖²` (float64 sums of exact products); `ĝ` = the GEMM's `x̂·ŵ`,
  in any summation order `|ĝ − x̂·ŵ| ≤ γ_d(2⁻²⁴) ‖x̂‖ ‖ŵ‖` (+ underflow
  `d 2⁻¹²⁶`).  Then `v = q + t − 2ĝ` satisfies `|v − ‖x̂ − ŵ‖²| ≤ err`
  with `err = 2γ_d(2⁻²⁴)√q r_w + (γ_{d+1} + 4u)(q + t_max) + 4d 2⁻¹²⁶`
  (`r_w ≥ max ‖ŵ‖`).  The roundings to float32 move the difference by
  `e ≥ ‖x̂ − σx̃‖ + ‖ŵ − σĉ‖` (relative `2⁻²⁴`, subnormal `2⁻¹⁴⁹`), so
  `σ ‖x̃ − ĉ‖ ≥ √(v − err) − e`.  With `(a − b)² ≥ a²/(1 + η) − b²/η`,
  `η = 2⁻²⁰`, *j* is removed iff
  `v ≥ err + e²(1 + 2²⁰) + σ² T_j (1 + 2⁻²⁰)` (a relative `2⁻⁴⁰` more on
  both terms covers the rounding of this test itself).
* float64 screen: the exact `x̃` and `ĉ` (`σ = 1`, `e = 0`), the float64
  GEMM, `γ_d(u)` and underflow `d 2⁻¹⁰²²`.
* For the bookkeeping, the smallest `v` among the removed clusters gives a
  lower bound of their computed distances by the same inequalities.
* Non-finite values: where the transfer test's own abandoning bound
  overflows it excludes nothing (§3.1(d)) and the point can be undecided,
  so the screen must not remove that cluster either (same decisions and
  counters as the direct engine).  A cluster is therefore removed only if
  `v` is finite (and at least a finite threshold), and only for rows whose
  threshold is finite for every cluster:
  `SH max_j β_j + max_j abc_j ≤ 2¹⁰²³` over the clusters of finite `β_j`
  and, with weights, also `fl(SH·kAbandon) + 2⁻¹⁰⁷²` finite.  That second
  condition is the transfer test's numerator; it overflows near the
  float64 maximum whatever `w_i` is, while `SH/w_i` can be far below it.
  Other rows keep every cluster.  The float64 screen does not scale, so for
  uncentred data with `‖x‖²` near the float64 maximum `q + t` can
  overflow while `D̂` is finite; such rows keep every cluster (slower, not
  wrong).  `σ` is clamped to `[2⁻⁵¹¹, 2⁵¹¹]` so that `σ²` is a normal
  number: for data below `2⁻⁵¹¹` the float32 rows underflow (covered by
  `e`), above `2⁵¹¹` they may overflow (inf: nothing is removed).  Without
  overflow the analysis needs no `σ·max < 1`; a finite GEMM result means
  no product or sum overflowed.
* The threshold's own roundings: relative ones are covered by the `2⁻⁴⁰`
  margins; below the normal range they are not (a subnormal `SH/w` is
  off by up to half an ulp, and so is the core's `fl(SH·kAbandon)` in its
  bound), so `SH/w` is rounded upward, `abc_j + tiny` gets an absolute
  `2⁻¹⁰⁷²` (with the kernel bound's slack in `tiny ≥ 32·2⁻¹⁰⁷⁴` this
  covers the bound's own absolute terms, §3.1), and with weights `β_j = kAbandon (W_j + w_max)/W_j/(1 − rf_j)`
  (no subnormal intermediate); points or clusters of weight below `2⁻⁹⁰⁰`
  are never removed.
* Assumption on the BLAS: `sgemm`/`dgemm` compute every entry as a
  classical sum of the `d` products, in any order and blocking, in IEEE
  single/double precision (the `γ_d` bound; fused multiply-adds round
  less and are covered) – no Strassen-type algorithm, no reduced-precision
  (TF32/bf16) products or accumulation.

Unit tests (`tests/test_hogwild_gemm.py`) check the bound against the
kernel's distances on adversarial data (offsets 10⁴–10⁶ without centring,
d up to 2·10⁴, scales 10^±20, float32 with the centring offset, weights,
ties and duplicates, k ≥ n/2), and the differential tests check identity
with the direct engine on the testkit data sets and random adversarial
problems.

## 4. Threading and determinism

Guarantee: **for fixed data, parameters and `random_state`, every output
(labels, centres, inertia, iteration counts) is bit-identical for any
`n_threads` and for every ISA variant** (tested for all algorithms, both
dtypes).

Randomness: one public `random_state` (scikit-learn convention; also a
`SeedSequence` or `Generator`) gives 128 bits of entropy for a root
`numpy.random.SeedSequence` (`_random.py`).  Restart *r* and purpose *q* use
the child with spawn key `(r, q[, round])`, purposes `init`, `order`,
`hogwild`, `smartigan`, `relocate`, `refill`.  Children are derived by key,
not drawn in sequence, so changing one option never shifts another stream's
draws (e.g. the initial centres of every restart are the same for any
`order`, `algorithm`, `batch_fraction`, `relocate`, `engine`, `max_iter`,
`n_threads`; restart *r* draws the same for any `n_init > r`; hogwild's
passes are the same for any `order`) – all tested.  The core gets one 64-bit
key per purpose and derives pass *t*'s generator as
`xoshiro256**(splitmix-mixed(key, t))` (`derive_seed`), so per-pass draws are
counter-based.

Thread count (`_threads.py`): `n_threads=None` resolves to a threadpoolctl
limit (hartigan registers a controller, `user_api="openmp"`), else
`HARTIGAN_NUM_THREADS`, else `OMP_NUM_THREADS`, else the usable CPUs
(`joblib.cpu_count()`: affinity mask, Linux cgroup quota,
`LOKY_MAX_CPU_COUNT`); the limit and
`OMP_NUM_THREADS` are capped by the usable CPUs like scikit-learn's
`_openmp_effective_n_threads`.  A region uses at most 1024 threads and runs
with fewer if threads cannot be created.

How determinism is achieved: (i) all random numbers are drawn on the calling
thread from the streams above (portable integer arithmetic; replicated in
`hartigan.reference`);
(ii) parallel regions compute per-point results into per-point slots (batch
distances, hogwild decisions, assignments) and never race on shared state
(checked with ThreadSanitizer: `tools/concurrency/run_checks.sh tsan`);
(iii) every floating-point reduction uses fixed chunks of 2048 points combined
in chunk order, and cluster sums are accumulated per cluster in index order;
(iv) hogwild applies its simultaneous transfers sequentially in batch order;
(v) the compiler may not contract `a*b+c` into FMA (`-ffp-contract=off`), no
fast-math, and the summation order of the distance kernel is fixed in the
source, so AVX2/AVX-512/SSE2 builds produce the same bits.  (vi) The GEMM
screen of `hogwild` (§3.3) may compute other values with another BLAS
library, block size or thread count; it only removes clusters whose removal
it proves, so no decision depends on them. Across operating
systems/compilers we expect identical results as well (IEEE-754 operations
only, correctly rounded `sqrt`, no libm calls in decisions); continuous
integration checks the golden results bit for bit on Linux (x86-64, arm64),
macOS (arm64, x86-64) and Windows. Results do differ between algorithms and between
`random_state`s, and k-means++ results differ from scikit-learn's (different
RNG).

## 5. Extension point: backends

`hartigan.backends` defines a small `Backend` protocol:
`supports(algorithm=, dtype=, n_samples=, n_features=, n_clusters=, weighted=)`
and `run(X, sample_weight, labels, n_clusters, params, init_centers=,
callback=, mu=) -> BackendResult`. The estimator does validation, centring,
seeding, refill, restarts, relocation and the final assignment and hands the
backend a C-contiguous float32/float64 array (float64: centred; float32: as
stored, with the centring offset `mu` to apply in float64), strictly positive
float64 weights (or `None`), an initial partition without empty clusters, the
iteration budget and one 64-bit key per random stream (`params`). Backends are registered with `register_backend()` or discovered via
the `hartigan.backends` entry-point group, and selected by name
(`backend="cuda"`; the default is `"cpu"`) or, with the opt-in
`backend="auto"`, by `priority` among those whose
`supports()` accepts the problem and whose optional `prefers(**problem)`
does not decline it (the CPU backend has priority 0 and supports
everything; `prefers` lets a GPU backend decline problems too small to pay
for the device, and is not consulted for a backend selected by name).
Seeding stays on the CPU; a backend-provided seeding hook is future work.

`hartigan-gpu` (`backend="cuda"`) runs `hogwild` with the CPU core's
decisions: the core exports the pass draws (`hogwild_draw(key, pas, cnt, n,
B)`: held-out ranks and the batch bit mask) and the schedule
(`hogwild_schedule(n, k, batch_fraction, patience)`) so that the GPU passes
use the same mini-batches; the polish runs on the device (on the CPU backend
for streamed data), the exact resumption and trivial problems on the CPU
backend (packages/hartigan-gpu, DESIGN.md there).

`fit_info_["backend_choice"]` records the choice (under `"auto"` with every
backend's answers and the optional `explain_preference`), and
`fit_info_["phases"]` the wall time of each part of a fit and where it ran
(a backend names its `device` and may split a run in `info["phases"]`).
`docs/what-runs-where.md` lists every automatic choice.

## 6. Known limitations

* Sparse input is not supported (dense only; `TypeError` like scikit-learn's
  dense-only estimators).
* The `hartigan-wong*` algorithms support unit weights only (weights 0 and 1:
  zero weights remove samples).
* Sample weights are not equivalent to repeated samples (transfers are
  per-sample) – scikit-learn's `KMeans` has the same documented exception.
* The Hamerly-type single lower bound weakens for large *k*; Elkan-style
  per-cluster bounds (O(nk) memory) are not implemented. In the
  weak-separation high-dimensional regime certificates rarely apply and the
  exact engines fall back to full evaluation (the cost of plain Hartigan).
* The `batched` engine implements the sequential-batch certificate scheme
  only, not the paper's aggregate "parallel-safe" split.
* Relocation (`relocate=True`) is implemented in Python/NumPy on top of the
  compiled assignment kernel; its k × k centroid screen and per-cluster
  float64 row copies make it expensive for very large k or huge clusters.
* Smartigan sweeps are sequential and unaccelerated (O(nkd) per sweep, only
  early abandoning); the bound/live-set machinery could be extended to its
  relaxed rule (f(t) is non-increasing, so "stayed" decisions stay valid).
* Interrupts (Ctrl-C) are checked once per epoch/pass.
* Squared distances that overflow (|x| ≳ 1e154) leave the points undecided
  for the exact check (§3.1(d)): correct, but slow.
* Continuous integration (`.github/workflows/`) builds and tests Linux
  (x86-64, arm64), macOS (x86-64, arm64) and Windows (x86-64); the GPU
  backend is tested on CUDA devices outside it (§7, item 7).

## 7. Before 1.0

1. API review (parameter names `n_threads` vs `n_jobs`, `fit_info_` keys),
   deprecation policy.
2. Elkan-style bounds or a k-d/ball-tree pre-filter for large *k*; the
   GEMM screen of `hogwild` (§2.5) for the sequential engines; parallel-safe
   batch split; parallel exact evaluation of single points for huge *d*.
3. Sparse CSR support (distances via norms + sparse dot, with care).
4. Memory: the exact engines keep ~72 bytes/point of bookkeeping (live-set
   clock, cached own distance, two bounds and their references, undecided
   flag, member index) and greedy k-means++ a transient
   n·(2 + ln k)·8-byte buffer; offer a low-memory mode. No algorithm copies
   the data (float64 with centring and `copy_x=True`: the documented centred
   copy);
   the Hartigan–Wong engines add at most a quarter of the input for their
   coordinate-major final sums (`tests/test_memory.py` bounds tracemalloc
   and peak RSS for every algorithm and dtype).
5. Documentation site (API reference is generated with mkdocstrings; add
   tutorials and the benchmark report), logo.
6. Security/robustness: fuzzing of the compiled entry points; ASan/UBSan in
   continuous integration (TSan already runs there, through
   `tools/concurrency/run_checks.sh`, for the Cython core).
7. GPU tests in continuous integration on a schedule (needs a GPU runner).
