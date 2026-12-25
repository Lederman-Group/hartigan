# Hartigan–Wong k-means: behavioural specification

Status: v5, 2026-12-20 (versions v1–v5, 2026-12-10 to 2026-12-20; requirement
numbers are stable across versions, new ones are appended).  Audience: an implementer who has **not** read R's
`kmns.f`, the StatLib AS 136 file, Burkardt's ASA136 or any translation of them
(see `CLEAN_ROOM.md`).  This document describes *what* the algorithm does and
which results it must produce, in mathematical terms.  The authorities are, in
this order: the fixtures (`fixtures/r_kmeans`, `fixtures/hw_flavours`, which
record what R and the published 1979 program actually output), this document,
and the published description of the method (J. A. Hartigan and M. A. Wong,
"Algorithm AS 136: A K-Means Clustering Algorithm", *Applied Statistics* 28(1),
1979, 100–108).  Where this document and a fixture disagree, the fixture wins
and this document has a bug.

Requirements are numbered **[HW-x]**; section 9 maps each to the fixtures that
test it.

---------------------------------------------------------------------------
## 1. Scope and flavours

One algorithm with four switches (see `fixtures/FLAVOURS.md` for their effect):

| switch | values | meaning |
|---|---|---|
| `quick_transfer` | on / off | run the quick-transfer stage (section 5) after each optimal-transfer pass |
| `live_sets` | `exact` / `burkardt` / `off` | which clusters a point is tested against in the optimal-transfer stage (section 4.2) |
| `qtran_cap` | none / R (`min(2147483647, 50 m)`) / integer | limit on the number of steps of one quick-transfer stage (section 5.4) |
| precision | binary64 / binary32 | arithmetic format (section 2) |

Presets: **R** = on / exact / R / binary64 plus R's reporting (section 7.1);
**1979** = on / exact / none / binary32 (published) or binary64; **Burkardt** =
on / burkardt / none / binary64.  The default of the packages is R.

Not in this specification: the *robust* variant (its transfer test, cycle
handling, polishing).  It is this suite's own design, not a flavour of AS 136
or of R; it is defined by the `hartigan` package's robust preset and is
specified in that package's design document.  Nothing in this document
defines or constrains it.

---------------------------------------------------------------------------
## 2. Notation and arithmetic

* Data: points `x_1 … x_m` in `R^d` (rows of `X`, `m ≥ 1`, `d ≥ 1`), initial
  centres `z_1 … z_k`.  Points and clusters are numbered from 1; the order of
  the points is the row order and is never changed (no shuffling).
* `fl(·)` is IEEE-754 rounding to nearest, ties to even, in the working
  format (binary64 unless the binary32 flavour is requested; in the binary32
  flavour every input value is first rounded to binary32 and every quantity
  below is binary32).  Integers used in formulas (cluster sizes, step counts)
  are converted exactly to the working format.  **No fused multiply-add** and
  no reassociation: every `fl` is applied exactly as written.
* `⊕ ⊖ ⊗ ⊘` denote rounded `+ − × /`.
* **[HW-1] Squared distance.** For a point `x` and a centre `c`,
  `δ(x, c) = (…((0 ⊕ t_1) ⊕ t_2) ⊕ … ) ⊕ t_d` with `t_j = (x_j ⊖ c_j) ⊗ (x_j ⊖ c_j)`,
  i.e. the coordinates are accumulated left to right, starting from +0.
  Whenever `δ` is only *compared* with a bound `b` ("is `δ < b`?"), an
  implementation may stop accumulating as soon as the partial sum is `≥ b`
  (partial sums of non-negative rounded terms never decrease, so the answer is
  unchanged).  Any value of `δ` that is *stored or used in arithmetic* must be
  the complete sum in this order.
* Cluster state (for `l = 1..k`): size `n_l` (integer), centre `c_l ∈ R^d`,
  and the two factors
  `a⁺_l = fl(n_l ⊘ (n_l + 1))` (insertion factor) and
  `a⁻_l = fl(n_l ⊘ (n_l − 1))` for `n_l ≥ 2` (removal factor; undefined and
  never used for `n_l = 1`).
  The SSE change of moving point `x` from cluster `a` to cluster `b` is, in
  exact arithmetic, `a⁺_b·‖x − c_b‖² − a⁻_a·‖x − c_a‖²` (the paper's
  criterion).  The algorithm evaluates it in the specific rounded forms of
  sections 4 and 5.
* Point state (for `i = 1..m`): current cluster `p_i`, "second" cluster
  `q_i ≠ p_i`, and the removal cost `r_i = fl(δ(x_i, c_{p_i}) ⊗ a⁻_{p_i})`
  (for `n_{p_i} ≥ 2`).

**[HW-2] Removal cost is always current.**  Every time the algorithm uses
`r_i` (sections 4 and 5), it equals `fl(δ(x_i, c_{p_i}) ⊗ a⁻_{p_i})` computed
from the *current* centre and size.  (The published program caches `r_i` and
refreshes it only when cluster `p_i` may have changed; the refresh conditions
are such that the cached value always equals the current one, so recomputing
it on every use is a valid implementation and gives identical bits.)

---------------------------------------------------------------------------
## 3. Preconditions and initialisation

**[HW-3] Preconditions.**  `X` and the centres are finite real matrices with
the same number of columns; `1 < k < m`.  If `k ≤ 1` or `k ≥ m`: fault 3
(section 7).  (R's wrapper handles `k = 1` and some invalid inputs before the
algorithm; section 7.1.)

**[HW-4] Initial assignment.**  For every point `i`, compute `δ(x_i, z_l)`
for all `l` (exactly as in [HW-1]).
* `p_i` = the **smallest index** `l` attaining the minimum of `δ(x_i, z_l)`;
* `q_i` = the **smallest index** `l ≠ p_i` attaining the minimum of
  `δ(x_i, z_l)` over `l ≠ p_i`.

(The initial centres are only used here.)

**[HW-5] Initial centres and factors.**  `n_l = |{i : p_i = l}|`.  If some
`n_l = 0`: fault 1 (no clustering is returned by R).  Otherwise, for every
cluster and coordinate,
`c_{l,j} = (…((0 ⊕ x_{i_1,j}) ⊕ x_{i_2,j}) ⊕ …) ⊘ n_l`
summing the members `i_1 < i_2 < …` of cluster `l` in increasing point order,
then one rounded division by `n_l`.  Then `a⁺_l`, `a⁻_l` as in section 2.

**[HW-6] Clocks, changes and the bookkeeping predicates.**  The decisions
of sections 4 and 5 depend on the history of the run only through four
predicates -- *live* ([HW-7]), *recent* ([HW-13]), *converged* ([HW-11])
and *end of the quick stage* ([HW-14] 4) -- defined from the following
observable notions:
* an **optimal visit** is the processing of one point in an optimal-transfer
  pass (section 4); the optimal visits of the whole run are numbered
  consecutively `v = 1, 2, 3, …` (every pass except a converging one visits all
  `m` points, so the visit of point `i` in pass `p` is `v = (p − 1)·m + i`);
* a **quick visit** is the processing of one point in a quick-transfer stage
  (section 5), numbered `t = 1, 2, …` within each stage;
* a cluster **changes** at a visit when that visit transfers a point into or
  out of it.

How an implementation stores what it needs to evaluate the predicates is free
(section 6a); only the predicate values are specified.

---------------------------------------------------------------------------
## 4. One iteration, part 1: the optimal-transfer pass

An iteration starts with an optimal-transfer pass.  The pass visits the points
`i = 1, 2, …, m` in order (a "step" per point).

### 4.1 Live clusters
**[HW-7]** At optimal visit `v`, in pass `p`, cluster `l` is **live** iff
1. `p = 1` (in the first pass every cluster is live), or
2. `l` changed during the quick-transfer stage that immediately precedes
   pass `p`, or
3. `l` changed at an optimal visit `u` with `v − m < u < v`, i.e. at one of
   the `m − 1` optimal visits before the current one (quick visits are not
   counted; a change in the previous pass at the visit of point `i'` keeps
   the cluster live in the current pass exactly for the points `i < i'`).

A change made *at* visit `v` (by the transfer of [HW-8] 5) affects only later
visits.

### 4.2 The step for point i
**[HW-8]** Let `a = p_i`.
1. If `n_a = 1`: nothing happens for this point (go to the convergence check
   [HW-11]).
2. Start the search with the candidate `b := q_i` and
   `R := fl(δ(x_i, c_b) ⊗ a⁺_b)`.  Remember `q° := q_i`.
3. Scan the clusters `l = 1, 2, …, k` in **increasing index order**, skipping
   `l = a` and `l = q°` and every `l` that fails the live-set test below.  For
   each remaining `l`: let `T := fl(R ⊘ a⁺_l)`; if `δ(x_i, c_l) < T` (strict)
   then `R := fl(δ(x_i, c_l) ⊗ a⁺_l)` and `b := l`.  (Note the order: the
   distance is compared with `R ⊘ a⁺_l`; it is **not** `δ ⊗ a⁺_l < R`.  On an
   exact tie the earlier candidate is kept.)
4. **Live-set test** for candidate `l` (live per [HW-7], evaluated at the
   current visit):
   * `exact`: test `l` iff cluster `a` is live **or** cluster `l` is live;
   * `burkardt`: test `l` iff cluster `a` is live **or** the *current best*
     `b` (the value of `b` at the moment `l` is examined) is live;
   * `off`: test every `l`.
5. **Decision.**  If `R ≥ r_i` (with `r_i` per [HW-2]): no transfer; set
   `q_i := b` (the best candidate found, possibly unchanged).
   Otherwise (`R < r_i`, strict): **transfer** `i` from `a` to `b` [HW-9].

### 4.3 Transfer (shared with the quick-transfer stage)
**[HW-9]** Moving point `x = x_i` from cluster `a` (size `n_a ≥ 2`) to
cluster `b` (size `n_b`), with `n_a`, `n_b` the sizes *before* the move:
* for every coordinate `j`:
  `c_{a,j} := fl( fl( fl(c_{a,j} ⊗ n_a) ⊖ x_j ) ⊘ (n_a − 1) )` and
  `c_{b,j} := fl( fl( fl(c_{b,j} ⊗ n_b) ⊕ x_j ) ⊘ (n_b + 1) )`
  (the centres are updated incrementally in exactly this form; they are
  **not** recomputed from the members during the iterations);
* `n_a := n_a − 1`, `n_b := n_b + 1`, and the factors of both clusters are
  recomputed from the new sizes: `a⁺_a = fl(n_a ⊘ (n_a+1))`,
  `a⁻_a = fl(n_a ⊘ (n_a−1))` (if `n_a ≥ 2`), `a⁺_b = fl(n_b ⊘ (n_b+1))`,
  `a⁻_b = fl(n_b ⊘ (n_b−1))` (all with the new sizes);
* `p_i := b`, `q_i := a`.

**[HW-10]** (Bookkeeping of a transfer.)  A transfer at an optimal visit
`v` is a change of both clusters at `v` for [HW-7] 3 and, if it is in the
pass preceding a quick-transfer stage, for [HW-13] 2.  A transfer at a quick
visit is a change of both clusters for [HW-13] 1 and for [HW-7] 2 in the
next pass.

### 4.4 Convergence and end of the pass
**[HW-11] Convergence.**  After every optimal visit `v` (also a visit with
`n_a = 1`): the run has **converged** iff `v ≥ m` and no transfer happened
anywhere -- at optimal visits `v − m + 1, …, v` or at any quick visit in
between -- i.e. the last `m` optimal visits were transfer-free and no quick
stage between them moved a point.  Then stop immediately (no quick-transfer
stage, the rest of the pass is not visited).  Pass and iteration boundaries do
not restart this window; consequently a pass that makes no transfer usually
ends the run in its middle, at the visit that completes `m` transfer-free
optimal visits.

**[HW-12]** (No separate end-of-pass step is required: [HW-7] and [HW-11] are
stated on the global visit clock.)

---------------------------------------------------------------------------
## 5. One iteration, part 2: the quick-transfer stage

Runs after an optimal-transfer pass that did not converge, if
`quick_transfer = on`.

### 5.1 Recent clusters
**[HW-13]** For a quick-transfer stage, number the visits of the preceding
(complete) optimal pass `w = 1, …, m` and continue with the stage's visits:
quick visit `t` is `w = m + t`.  At quick visit `t`, cluster `l` is
**recent** iff it changed at some `w'` with `(m + t) − w' < m`, i.e.
1. at a quick visit `t'` of this stage with `t − t' < m`, or
2. at the visit of point `i'` in the preceding optimal pass with `t < i'`.

(Changes in earlier passes or earlier quick stages do not make a cluster
recent.)

### 5.2 The quick visit
**[HW-14]** The stage visits the points `i = 1, 2, …, m, 1, 2, …`
cyclically.  For the visit of point `i` at quick visit `t` (after the cap
check [HW-17]):
1. Let `a = p_i`, `b = q_i`.  If `n_a = 1`: nothing happens.
2. The pair is examined only if `a` **or** `b` is recent at `t` ([HW-13]);
   otherwise nothing happens.
3. Examination: `T := fl(r_i ⊘ a⁺_b)` (with `r_i` per [HW-2]); transfer
   iff `δ(x_i, c_b) < T` (strict).  The transfer is performed per [HW-9].
   There is no search over other clusters in this stage, and `q_i` is not
   otherwise changed.
4. **End of the stage:** after quick visit `t`, the stage ends iff `t ≥ m`
   and the quick visits `t − m + 1, …, t` made no transfer (the last `m`
   quick visits were transfer-free).

### 5.3 End of the iteration
**[HW-15]** After the quick-transfer stage: if `k = 2`, the run has
**converged** -- stop (with two clusters the quick-transfer stage already
examined every possible transfer).  Otherwise start the next iteration
(section 4).

**[HW-16]** (Formerly the start values of internal stamps.)  Whether a
cluster did not change in the pass because it is the first pass or a later
one makes no observable difference to [HW-13] or, given [HW-2], to anything
else; no such distinction is part of this specification.

### 5.4 Step cap
**[HW-17]** With `qtran_cap = C`: when the stage is about
to make quick visit `t = C`, it is aborted *before* processing that point, and
the **whole algorithm stops** with fault 4 in the current iteration (no
further optimal-transfer pass).  Hence at most `C − 1` quick visits are
processed in one stage.  R's cap is `C = min(2147483647, 50 m)`: R computes
`50 m` and limits it to the largest R integer `2³¹ − 1 = 2147483647`, so
`C = 50 m` for `m ≤ 42,949,672` and `C = 2147483647` for larger `m` (the
value printed in the warning of [HW-23] is this `C`).  With `qtran_cap = none` there is no limit; the stage can then cycle
forever when transfer gains are at rounding level (`FLAVOURS.md` D1).
Implementations offering `none` must document this (or add their own,
clearly separate safety limit, below).

*Safety limit (fault 5; a construct of this suite, not R behaviour).*  R
always caps and never reports fault 5; the 1979 program and Burkardt's have
no limit at all.  The run-only oracles `oracle.hw[...]` add a safety limit
`S` so that runs that cycle terminate, and the `fixtures/hw_flavours` runs
were generated with **`S = min(2147483647, 1000 m)`** (manifest field
`safety_steps_per_point = 1000`; `S = 1000 m` for every fixture and for all
`m ≤ 2,147,483`).  It acts exactly like the cap: when the
stage is about to make quick visit `t = S`, it is aborted before processing
that point and the whole algorithm stops in the current iteration, with fault
5 instead of 4 (iteration reported per [HW-19], centres and `W_l` per
[HW-20]).

The oracle applies `S` to **every** quick-transfer stage, whatever the cap
setting (none, R, or an integer `C`); both limits are checked before each
quick visit, and when both are reached at the same visit the cap wins
(fault 4).  Hence:

| cap setting | outcome of a stage that does not end by itself | conformance |
|---|---|---|
| `none` | fault 5 at `t = S` | **required** (fixtures: the 9 fault-5 runs) |
| R (`min(2147483647, 50 m)`) | fault 4 at `t = C`; `S` is never reached because `C ≤ S` | **required** (fixtures: the fault-4 runs) |
| integer `C ≤ S` | fault 4 at `t = C` | required for implementations offering integer caps; no fixture (differential testing against `oracle.hw`) |
| integer `C > S` | fault 5 at `t = S` (the cap is never reached) | as the previous row |

An implementation may expose `S` as a parameter; with its default it must
behave as the table (`S = min(2147483647, 1000 m)`).  An implementation that offers a way to
switch the safety limit off (or to change it) leaves the conformance domain
for the affected runs only, and documents this.  (Both `S` and R's cap saturate at
`2147483647`, so R's `C ≤ S` holds for every `m`.)

### 5.5 Without the quick-transfer stage
**[HW-18]** With `quick_transfer = off`, each iteration is one optimal-transfer
pass; the `k = 2` stop of [HW-15] does not apply; [HW-7] 2 never applies (there
are no quick stages), so after the first pass a cluster is live only through
[HW-7] 3; [HW-11] counts only optimal visits; [HW-2] keeps the removal costs
current.  (This switch is defined by this suite, not by any published code;
the oracle `oracle.hw[qt=0,...]` implements exactly this definition.)

---------------------------------------------------------------------------
## 6. Iterations and result

**[HW-19] Iteration loop.**  Iterations are numbered `1, 2, …, iter_max`.
The algorithm stops in iteration `j` when the optimal-transfer pass converges
([HW-11]), when the cap aborts the quick stage ([HW-17]), or after the quick
stage when `k = 2` ([HW-15]); the reported iteration number is then `j`.  If
iteration `iter_max` completes without any of these: fault 2 (no convergence)
-- the state after `iter_max` iterations is returned.

**[HW-20] Final centres and sums of squares.**  After stopping (any fault
other than 1 and 3), the centres are **recomputed from the final partition**
exactly as in [HW-5] (sum of members in increasing point order, one division by
`n_l`), discarding the incrementally updated ones.  The within-cluster sums of
squares are
`W_l = Σ_{j=1..d} Σ_{i: p_i = l} (x_{i,j} ⊖ c_{l,j})²`, accumulated
**coordinate-major**: for `j = 1..d`, for `i = 1..m` in increasing order, the
term `(x_{i,j} ⊖ c_{p_i,j}) ⊗ (x_{i,j} ⊖ c_{p_i,j})` is added to `W_{p_i}`
(each `W_l` starts at +0).  The labels are `p_i`; cluster sizes `n_l`.

**[HW-21] Invariants** (useful as assertions): no cluster ever becomes empty
(a point alone in its cluster never moves); every transfer decreases the SSE in
exact arithmetic; a converged result (fault 0) of the `exact` and `off`
live-set variants is a Hartigan fixed point up to rounding (no single-point
transfer lowers the SSE); the `burkardt` variant may converge at a
non-fixed point (`FLAVOURS.md` D3).

---------------------------------------------------------------------------
## 6a. Encodings of the bookkeeping (non-normative)

Any representation that yields the same values of *live* ([HW-7]), *recent*
([HW-13]), *converged* ([HW-11]) and *end of stage* ([HW-14] 4) at every visit
is conforming: these predicates, together with the arithmetic of sections 2,
4.2, 4.3 and 5.2, determine every decision, hence every observable output.
Encodings therefore fall into equivalence classes by the predicate values they
produce, and all members of the class of this document are interchangeable.
Examples of members (not recommendations):
* per cluster, the global optimal-visit number of its last optimal change and
  a flag "changed in the last quick stage"; live = flag or `v − last < m`;
* counters of consecutive transfer-free visits for [HW-11] and [HW-14] 4
  (reset by transfers, compared with `m`).
Likewise caching of the removal costs `r_i` is free under [HW-2].  An
implementation's choice of encoding, names and loop structure is its own; the
verification of section 9 does not depend on it.

---------------------------------------------------------------------------
## 7. Faults, iteration counts, warnings

Internal fault codes: 0 converged; 1 empty cluster after the initial
assignment; 2 `iter_max` reached; 3 `k` out of range; 4 quick-transfer cap
reached; 5 safety limit reached (this suite only, [HW-17]; never R).

### 7.1 R flavour (`stats::kmeans(x, centers, iter.max, algorithm = "Hartigan-Wong")`)
**[HW-22]** Before the algorithm, R's wrapper: coerces `x` to a double matrix;
with a centre matrix, stops with *"initial centers are not distinct"* if two
centre rows are identical, and with *"more cluster centers than data
points"* if `m < k`; *"'iter.max' must be positive"* if `iter.max < 1`;
*"must have same number of columns in 'x' and 'centers'"*.  If `k = 1` it
does **not** run Hartigan-Wong but MacQueen's algorithm (result: [HW-26]).
R reads a `centers` argument of length one as a number of clusters
([HW-28]).
**[HW-23]** After the algorithm: fault 1 -> error *"empty cluster: try a
better set of initial centers"*; fault 3 -> error *"number of cluster centres
must lie between 1 and nrow(x)"*; fault 2 -> warning *"did not converge in N
iteration"* / *"... iterations"* (N = `iter.max`, singular for 1) and the
reported `iter` is `iter.max + 1`; fault 4 -> warning *"Quick-TRANSfer stage
steps exceeded maximum (= C)"* with R's `C = min(2147483647, 50 m)` of [HW-17]
printed as an integer, and
`iter` = the iteration of [HW-19].  Otherwise `iter` = [HW-19].  `ifault` is
returned as above (0, 2 or 4).  Warnings do not stop the run: the result is
returned in full; at most one of the two warnings occurs (fault 4 stops
before `iter.max` is exceeded).  The summary components are [HW-27].

**[HW-26] `k = 1` in the R flavour** (one explicit centre row, `d ≥ 2`; for
`d = 1` see [HW-28]).  The result does not depend on the value of the given
centre (only on its column count, checked per [HW-22]):
* labels all 1, `size = m`;
* centre `c_j = (…((0 ⊕ x_{1,j}) ⊕ x_{2,j}) ⊕ … ⊕ x_{m,j}) ⊘ m` -- binary64
  sum in increasing point order, **no** extended precision, one division;
* `withinss` = `W` accumulated **point-major**: for `i = 1..m`, for
  `j = 1..d`, `W := W ⊕ ((x_{i,j} ⊖ c_j) ⊗ (x_{i,j} ⊖ c_j))`, from `W = +0`.
  This order differs from the coordinate-major order of [HW-20] and can give
  a different last bit;
* `iter = 1` for every `iter.max ≥ 1`; `ifault` is absent (`NULL`); no
  warning.  Package convention: fault 0, converged, `n_iter = 1`.

**[HW-27] Summary components of R's result** (every run that returns,
including [HW-26]).  "Extended precision" below is the accumulator R uses in
`sum()` and `colMeans()` (`?sum`, `?colMeans`): the platform's C `long double`,
on x86-64 Linux -- where all fixtures were made -- the x87 format with a
64-bit significand.  Each extended result is rounded once to binary64.
* `size_l = n_l` (integers); `withinss` = the `W_l` of [HW-20] ([HW-26] for
  `k = 1`); `cluster`, `centers`, `iter`, `ifault` as above.
* `tot.withinss` = `W_1 + … + W_k` accumulated in extended precision in the
  order `l = 1..k`.
* `totss` (depends on `x` only): for each column `j`, the mean
  `μ_j` = (extended sum of `x_{1,j} … x_{m,j}` in increasing `i`) divided by
  `m` *in extended precision*, then rounded to binary64; the deviations
  `e_{i,j} = (x_{i,j} ⊖ μ_j) ⊗ (x_{i,j} ⊖ μ_j)` in binary64; `totss` = the
  extended sum of all `e_{i,j}` in column-major order (`j = 1..d` outer,
  `i = 1..m` inner).
* `betweenss = totss ⊖ tot.withinss` (one binary64 subtraction).  It is not
  clamped: e.g. for `k = 1` it is usually a tiny non-zero number of either
  sign (`iris_k1`: `totss = 681.3706`, `tot.withinss = 681.3705999999993`),
  because `totss` and `W` are computed differently.
Bit-exact reproduction requires the extended accumulations; an implementation
that does not reproduce them (or runs where `long double` is binary64)
compares `tot.withinss` and `totss` with a relative tolerance of 1e-12 and
`betweenss` with an absolute tolerance of `1e-12 · totss`.

**[HW-28] Length-one `centers` (out of scope).**  R decides between "number
of clusters" and "initial centres" by the *length* of `centers`: any
length-one value, including a 1×1 matrix (the only explicit-centre call with
`k = 1` and `d = 1`), is read as a number of clusters, which R then draws at
random with its own RNG (or fails with *"cannot take a sample larger than the
population when 'replace = FALSE'"* if the value exceeds `m`).  This is a
property of R's argument dispatch, not of the algorithm, and depends on R's
RNG; conformance does **not** require it.  For an array API the conforming
reading is: an array is always the initial centres (so `k = 1`, `d = 1` gives
[HW-26]), an integer is a number of clusters; an implementation documents
this as a deviation from R.  The random initialisation of the
number-of-clusters form (R: distinct rows drawn with R's RNG, error *"more
cluster centers than distinct data points."*) is likewise outside this
specification; no fixture uses either form.

**Package convention (testkit):** `n_iter = min(iter, iter_max)`,
`converged = (fault == 0)`, labels 0-based.

### 7.2 1979 flavour (published program)
**[HW-24]** Single precision as published; no iteration count is returned;
faults 1, 2, 3 as above, no fault 4.  The published program sets fault 3
before its range check and does not reset it, so a *successful* run returns
fault code 3 (a documented quirk; `FLAVOURS.md` D9).  A reimplementation may
report 0 and document the quirk; the fixtures store both (`ifault_raw`,
normalised `ifault`).

### 7.3 Burkardt flavour
**[HW-25]** Faults 0, 1, 2, 3; no count; prints a non-convergence warning on
fault 2; no cap (may not terminate, D1).

---------------------------------------------------------------------------
## 8. Freedom of implementation

Not specified and free: data layout, early abandoning of distance sums under [HW-1], caching of
`r_i` as long as [HW-2] holds, skipping work whose outcome is provably "no
transfer" as long as every decision and every stored value is bit-identical,
parallelism outside the sequential decision chain, the encoding of and
memory for the bookkeeping (section 6a).  Everything that changes a decision or a rounded value is
specified above and is not free.

---------------------------------------------------------------------------
## 9. Verification

All fixtures are produced by running R or the published program (`fixtures/`
README files); the testkit compares labels (label j = cluster seeded by
centre j), iteration counts and convergence exactly, centres to `rtol 1e-9`
(bit-identical in practice), `tot.withinss` to `rel 1e-9`.

| requirement | tested by |
|---|---|
| [HW-1] distance order, no FMA | every fixture; decisive in rounding-sensitive inputs: `r_kmeans/neardup_qtran_s1`, `neardup5d_qtran_s2`, `hw_flavours/min_qtran_cap`, `min_prec_f32`, `min_live_off`; high-d cases `highd_d{200,500,1000,2000}_*` |
| [HW-2] current removal costs | all; rounding-sensitive inputs as above |
| [HW-3] k range | `r_kmeans/k_equals_n_err`, `iris_k1`; `hw_flavours/min_k1`, `min_k_equals_n` |
| [HW-4] initial assignment, ties to the lowest index | `grid_k4_s{0,1,2}`, `grid_k25_s0` (exact distance ties), `dups_k7_*`, `iris_*` (duplicate rows), `poisson_k5_*` |
| [HW-5] initial centres, fault 1 | all; `empty_cluster_err`, `dup_centers_err` (R refuses earlier), `hw_flavours/min_empty_cluster`, `min_dup_centers` |
| [HW-6]–[HW-12] optimal-transfer pass, candidate scan order and comparison form, live predicate, convergence predicate | all `Hartigan-Wong` runs (labels **and** `iter`); live-set switches: `hw_flavours/min_live_burkardt` (exact vs burkardt), `min_live_off`, plus all 10 switch combinations on every R-fixture input; many candidates: `manyk_k50_s0`, `manyk_k100_s0` |
| [HW-11] convergence window across passes/stages (mid-pass convergence) | the `iter` value of every converged run (an off-by-one in the counter changes `iter` or labels in most cases) |
| [HW-9] incremental centre update form | all; decisive: `neardup*` (rounding-level gains), `min_prec_f32` |
| [HW-13]–[HW-16] quick-transfer stage, recent predicate, end of stage | all runs; `hw_flavours/min_qt_off` and the `qt=0` runs (stage switched off) |
| [HW-15] k = 2 stop | `faithful_k2_s{0,1,2}` (`iter = 1`) |
| [HW-17] cap | `r_kmeans/neardup_qtran_s1` (cap in iteration 1), `neardup5d_qtran_s2` (iteration 2), `hw_flavours/min_qtran_cap` (m = 10, C = 500) |
| [HW-17] safety limit `S = 1000 m` (fault 5), cap `none` | the 9 `hw_flavours` runs with `ifault = 5`: `neardup_qtran_s1` (iteration 1), `neardup5d_qtran_s2` (iteration 2), `min_qtran_cap` (iteration 1), each with cap `none` and live sets `exact`/`burkardt`/`off` |
| [HW-17] safety limit with an integer cap | no fixture; differential test against `oracle.hw` with `cap=<int>` (e.g. `min_qtran_cap`, m = 10: cap 9999 and 10000 -> fault 4, cap 10001 and 20000 -> fault 5; `hartigan-wong`'s `tests/test_regressions.py`) |
| [HW-17] R's cap above `2³¹ − 1` | no fixture (needs `m ≥ 42,949,673` and `2147483647` quick visits); R-level formula checked in R 4.6.2's `stats::kmeans` as printed by R; `hartigan-wong`'s `tests/test_regressions.py` |
| [HW-18] quick transfer off | `hw_flavours` runs with `qt=0` |
| [HW-19] iteration limit | `iris_k3_s0_iter1`, `highd_d200_k8_s0_iter2` (iter.max 1 and 2), `manyk_k100_s0_iter1`, `hw_flavours/min_iter_cap` |
| [HW-20] final centres / W_l | `r{j}_centers`, `r{j}_withinss`, `tot_withinss` of every R run |
| [HW-21] invariants | `test_properties.py`, `test_r_oracle.py::test_r_inputs_fixed_point`; D3 counterexample `min_live_burkardt` |
| [HW-22]–[HW-23] R wrapper, messages, `iter.max + 1` | `r_kmeans` `error`/`warnings`/`iter`/`ifault` fields; `hw_flavours/min_*` R runs |
| [HW-24] binary32 and fault 3 on success | `hw_flavours` `prec=f32` runs, `min_prec_f32`, `ifault_raw` of every 1979 run, `min_success_ifault` |
| [HW-25] Burkardt reporting | `hw_flavours` `pristine_burkardt` entries |
| [HW-26] R `k = 1` result | `r_kmeans/iris_k1` (`r0_centers`, `r0_withinss` bit-exact, `iter = 1`, `ifault = null`, no warnings) |
| [HW-27] `size`, `tot.withinss`, `totss`, `betweenss` | `r_kmeans` `r{j}_size`, `tot_withinss_hex`, `totss` of every R run; `betweenss` is not stored (derive per [HW-27] and compare with live R) |
| [HW-28] length-one `centers` | out of scope; no fixture |

Spec check (v2): a model written from this text alone, with an encoding of
the bookkeeping different from v1's (global visit clocks, last-change times),
reproduces all 571 comparable runs of `fixtures/hw_flavours` (513 binary64,
58 binary32; labels, iteration counts, faults) -- see `fixtures/FLAVOURS.md`.
Spec check (v3): the same model with the safety limit of [HW-17]
(`S = 1000 m`) reproduces the 9 fault-5 runs (labels, iteration, fault); the
formulas of [HW-26]–[HW-27] reproduce, bit for bit, live R 4.6.2 on 673
random problems (330 with `k = 1`; offsets up to 1e8, scales 1e-6..1e3, so
that the extended accumulations matter: binary64 summation for `totss` fails
on 215 of them, coordinate-major `W` for `k = 1` on 187).
Spec check (v4): the integer-cap rows of the [HW-17] table were checked
against the oracle on `min_qtran_cap` (all 3 live-set settings; cap 9999,
10000 -> fault 4, 10001, 20000 -> fault 5, none -> fault 5, R -> fault 4).

How to check an implementation: give it an adapter declaring
`hw_variants` (and `r_compatible`, `r_compatible_qtran_cap` for the R preset),
then

```
pytest --pyargs hartigan_testkit.tests --hk-impl '<pkg>.*' -m hk_oracle
python -m hartigan_testkit.oracle_report --flavours --hk-impl '<pkg>.*'
```

The run-only oracles `oracle.hw[...]` (builds of the published program,
not distributed) can be used **as black boxes** for differential testing on
new inputs (call them; do not read the build directory or the
instrumentation script; see `fixtures/FLAVOURS.md`).
