# References, deviations and numerical conventions

Every algorithm of `hartigan` follows a published reference.  This page
lists, for every algorithm and preset, the reference and **every** way in
which the package differs from it.  It is the single place where these
differences are listed; the READMEs, the docstrings and the `PROVENANCE.md`
files point here.  A test (`tests/test_docs.py`) checks the columns
"centring", "exact polish", "fixed point" and "returned moments" against the
settings the code resolves.

Only `"hartigan-wong-r"` and `"hartigan-wong-1979"` are bit-comparable to a
reference implementation.  The other algorithms make the reference's
decisions in exact arithmetic; in floating point they differ from a plain
implementation only where the computed gain of a transfer is within its
rounding error (conventions C1–C2 below).

## Deviations table

Columns: *centring* = `center="auto"` resolves to centring; *exact polish* =
`finish="auto"` ends with exact sequential epochs; *fixed point* = with
`tol=0` the result is an exactly verified Hartigan fixed point unless
`max_iter` runs out; *returned moments* = how `cluster_centers_`,
`inertia_` and `withinss` are computed (C3).  "C1"–"C9" refer to the
numerical conventions below; none of the reference implementations centres
the data (C1).

| `algorithm=` | reference | centring | exact polish | fixed point | returned moments | deviations from the reference |
|---|---|---|---|---|---|---|
| `sequential` | Hartigan's method: Hartigan (1975), as analysed by Telgarsky & Vattani (2010); the `batched` engine after Raff & Slawinski (2026) | yes | no | yes | original X | C1 centring; C2 float64 decisions with a rigorous rounding bound, double-double cluster sums; C4 exact certification and resumption; C5 stop rules (`tol`, `max_iter`); C6 randomness; C7 initialisation and refill; C8 final assignment; C9 restarts.  Visiting order `reshuffle` by default (`index` = the textbook order).  The `batched` engine makes the `pointwise` engine's decisions (same labels and iterations); the paper's parallel-safe split is not implemented |
| `hartigan-wong` | Hartigan & Wong (1979), Algorithm AS 136, as specified in `specs/HARTIGAN_WONG_SPEC.md`, with robustness extensions | yes | yes | yes | original X | C1 centring; C2 rigorous transfer test with a centre error radius tracked through the incremental updates (DESIGN.md §3.1(e)): the candidate is still the published scan's, and the point stays unless the gain is certain; R's quick-transfer step cap `min(2³¹−1, 50 n)` as a safety net; safety limit `S = min(2³¹−1, 1000 n)` (fault 5); cycle detection (fault 6); C4 exact polish; empty initial clusters refilled (C7) and `k = 1` / `k = n` give the trivial partition instead of faults; `order` other than `index` is an extension; C6, C8, C9 |
| `hartigan-wong-r` | R's `stats::kmeans(algorithm = "Hartigan-Wong")` (R 4.6.2 fixtures) | no | no | no | program's own | none in the decisions, the centres (`cluster_centers_` in the input dtype: for float32 input R's centres rounded to float32), `withinss` and `tot.withinss`: bit for bit R's on the R fixtures and on random problems against live R (Linux x86-64; float32 input is read as `fl64(x)`, R's `as.double`).  Random starts use this package's generator (C6), not R's: only explicit initial centres reproduce an R run (README, "Matching R's `kmeans`").  `max_iter="auto"` is R's default `iter.max`, 10, for this preset (300 for the other algorithms).  Added: `hartigan_stable_` (exact verification, C4; nothing is changed).  R's errors are `ValueError`s, R's warnings `ConvergenceWarning`s; `n_iter_ = min(iter, max_iter)`; C9 restarts |
| `hartigan-wong-1979` | Hartigan & Wong (1979), the published program | no | no | no | program's own | binary64 arithmetic (the published program computes in single precision); safety limit `S` on the uncapped quick-transfer stage (fault 5; the program has none and can cycle forever); the program's `IFAULT = 3` on success is reported as 0; faults 1 and 3 raise errors; `hartigan_stable_` added (C4); C6, C9 |
| `hogwild` | Hogwild Hartigan: Pfeffer, Silva-Sánchez, Chen & Lederman (2026), [code](https://github.com/AdarPfeffer/hogwild-hartigan-k-means-clustering) | yes | no | yes | original X | C1 centring (the authors' code does not centre); C2 float64 decisions with a rigorous rounding bound against the pass-start state, transfers applied in batch order to double-double sums, state recomputed when `64·transfers ≥ n`; C4 exact certification (the certificate loop classifies with the rigorous bound, undecided points in exact arithmetic) and resumption; `finish="polish"` (exact sequential epochs) is an option of ours; `tol` window over `patience` passes and the stagnation exit `stall_fraction` are opt-in additions (default off: the paper's rules only); C6 counter-based pass draws; C7, C8, C9 |
| `smartigan`, `smartigan*` | Smartigan paper + centring (+ exact polish for smartigan*): Clément & Steinerberger (2026) | yes | no; `smartigan*`: yes | no; `smartigan*`: yes | original X | C1 centring; `N = smartigan_sweeps = 20` by default (the paper states no value); costs in float64 from double-double sums recomputed after every sweep (`f(t) > 1`, so no rounding bound is needed); singletons stay; the run also ends after a sweep without transfers (the same result: nothing can move later); `smartigan`: C8 final assignment, `hartigan_stable_` is an exact verification (C4); `smartigan*`: C4 exact polish; C6, C7, C9 |

Other implementations in this repository:

| implementation | reference | deviations |
|---|---|---|
| `hartigan-gpu` (`backend="cuda"`, `algorithm="hogwild"`) | the `hogwild` row | the CPU backend's decisions bit for bit; a low-precision screen (bf16 / TF32 / float32) with a rigorous bound on its rounding error only selects the candidates of the float64 test |
| `hartigan_wong.kmeans_hw` (package `hartigan-wong`) | R's `stats::kmeans(algorithm = "Hartigan-Wong")` and the published program (flavours) | raw coordinates (no centring, no `center` parameter), R's own moments; differences in the interface (0-based labels, NumPy random starts, errors as exceptions) are listed in its README |

## Numerical conventions

**C1 Centring.**  With centring the search runs on `fl(x − μ)`, `μ` = the
column means (computed by the core in a fixed chunked order).  float64 data
are centred in a copy (`copy_x=True`) or in place and restored afterwards
(`copy_x=False`, with a `UserWarning`; the restored values can differ by
rounding); float32 data are never copied: every engine reads
`fl(fl64(x) − μ)` on the fly, bitwise the float64 path.  Uncentred data are
used as stored.  Centring makes the search translation invariant and changes
rounding only; a `UserWarning` reports columns in which it merges distinct
values (e.g. 0, 1, 2, 3 next to 1e20).  R's `kmns.f`, the published AS 136
program and the code of the Hogwild Hartigan paper do not centre; the
papers state the algorithms in exact arithmetic, where centring changes
nothing.

**C2 Decisions in float64 with rigorous rounding bounds.**  All distances,
sums, costs and decisions are float64 for both input dtypes.  A transfer is
made only if it lowers the exact SSE for certain: the computed gain must
exceed a rigorous bound on its own rounding error (DESIGN.md §3.1(d); for
the `hartigan-wong` preset §3.1(e)).  So no partition can recur and rounding
noise cannot cause cycles; improvements below the bound are left to C4.
`tie_tol` adds an optional relative margin (default 0).  Cluster sums are
double-double pairs (error-free TwoSum updates), recomputed from the labels
in a fixed order whenever `64·transfers ≥ n`; an epoch without transfers
counts as convergence only if that recomputation leaves every bit of the
centroids unchanged.  The bit-reproducing presets use the published strict
comparisons in binary64 instead (no bound), exactly as R.

**C3 Returned moments.**  `cluster_centers_`, `inertia_`, `score` and
`fit_info_["withinss"]` / `["tot_withinss"]` are computed from the
**original** `X` and the returned labels with compensated sums, whatever
`center` is, for every algorithm except `hartigan-wong-r` and
`hartigan-wong-1979`.  Those two return the engine's centres, `withinss`,
`tot.withinss` and SSE as they are: bit for bit R's / the published
program's (raw coordinates, nothing to undo).  `cluster_centers_` have the
input dtype.  Which centres each value uses: the partition (`labels_`,
`hartigan_stable_`) is decided for the exact means, `inertia_` is the SSE
about the float64 means (after a final assignment step that relabelled
samples: about `cluster_centers_`), and `cluster_centers_` holds those
means in the input dtype, which `predict`, `transform` and `score` use.
For float64 data these are the same centres.  For float32 data the
rounding to float32 can separate them: one cluster on the float32 values
`[2**24, 2**24 + 2]` has `inertia_ = 2` (mean `2**24 + 1`) but SSE 4 at
the exported centre `2**24` (`-score(X)`), and at a verified fixed point
`predict(X)` can differ from `labels_` (a sample strictly nearer to
another exported centre).  Fitting `X.astype(np.float64)` avoids both.

**C4 Exact certification and polish.**  Every run ends with a classification
of every point against freshly recomputed statistics with the rigorous
bound; points it cannot decide (exact ties, rounding-level gains) are decided
in exact rational arithmetic (DESIGN.md §3.2).  `hartigan_stable_` is
therefore exact, for every algorithm, and describes the returned `labels_`
(limit: with differences between coordinates, or weights times
coordinates, smaller than about 1e-150 but not zero, the bound can be too
small, and in rare cases a transfer is misjudged: an improving one missed,
or one that does not improve reported; rescale such data by a power of
two).
For the algorithms with "fixed point = yes", an exactly improving transfer
found there is applied in exact arithmetic and the exact sequential search
resumes (at most 20 rounds, within `max_iter`).  *Polish* (`finish="polish"`)
= exact sequential epochs after the algorithm's own phase.  For
`hartigan-wong-r`, `hartigan-wong-1979` and `smartigan` the verification is
reported and nothing is changed.

**C5 Stop rules and the iteration budget.**  `max_iter` is one budget per
restart for every phase: epochs, Hartigan-Wong iterations, hogwild passes,
Smartigan sweeps, polish and exact resumption epochs and the searches after
relocation, so `n_iter_ ≤ max_iter` always.  The finishing phases share the
budget; when it runs out before a verified fixed point, the fit stops with
`converged_=False` and a `ConvergenceWarning`.  There is no separate polish
budget.  The stop rules are in the table below.

**C6 Randomness.**  `random_state` seeds one `numpy.random.SeedSequence`;
each restart and purpose (initialisation, visiting order, hogwild batches,
Smartigan, relocation, refill) draws from its own child stream, and
per-pass draws come from counter-based xoshiro256\*\* generators, so results
never depend on `n_threads` and one option never shifts another's draws.
None of this reproduces the random numbers of R or of the authors' code.

**C7 Initialisation and empty clusters.**  Default `init="k-means++"`
(greedy, `2 + ⌊ln k⌋` local trials, scikit-learn's convention); also random
rows, balanced random partitions, arrays and callables.  Empty clusters
after initialisation are refilled deterministically (DESIGN.md §2.8);
afterwards singletons never move, so clusters cannot become empty.
`hartigan-wong-r` raises R's error and `hartigan-wong-1979` its fault 1
instead.

**C8 `labels_`.**  After a stop at a point that is not a verified fixed point
(`max_iter`, `tol`, plain Smartigan) a final assignment step makes
`labels_ == predict(X)`, as in scikit-learn (`fit_info_["n_relabelled"]`).
The R / 1979 presets keep the program's partition.  Zero-weight samples get
their nearest centre.

**C9 Restarts.**  With `n_init > 1` the restart with the lowest returned
inertia (C3; R's own value for the R / 1979 presets) is kept, the first one
on ties.

## Stop rules

`fit_info_["stop_reason"]` and `converged_` (the same table as in the
`HartiganKMeans` docstring):

| `stop_reason` | `converged_` | rule |
|---|---|---|
| `"converged"` | True | an exact epoch without transfers: a verified fixed point (`sequential`, polish phases, `smartigan*`, Hartigan-Wong) |
| `"certified"` | True | hogwild: `patience` passes without transfers, then no point can improve |
| `"tol"` | True | `tol`: an exact epoch, or the last `patience` hogwild passes, lowered the SSE by at most `tol` times the SSE |
| `"max_iter"` | False | the `max_iter` budget ran out (`"hartigan-wong-r"`: R's ifault 2) |
| `"max_iter_at_fixed_point"` | True | the budget ran out at a verified fixed point (not for Hartigan-Wong) |
| `"no_transfers"` | see rule | Smartigan: a sweep without transfers (`converged_` = `search_stable`) |
| `"schedule_complete"` | see rule | Smartigan: the acceptance schedule ended |
| `"quick_transfer_cap"` | False | Hartigan-Wong: R's ifault 4 |
| `"quick_transfer_safety_limit"` | False | Hartigan-Wong: ifault 5 ([HW-17]) |
| `"cycle"` | False | Hartigan-Wong: cycle detection (extension) |
| `"interrupted"` | False | the `verbose` callback raised |

A phase that hands over to exact epochs (`finish="polish"`, hogwild's
opt-in stagnation exit `stall_fraction`, the exact resumption of C4) reports
the reason of those epochs.  No rule depends on the size of the data unless
asked for.

## References

* J. A. Hartigan, *Clustering Algorithms*, Wiley, 1975.
* J. A. Hartigan and M. A. Wong, Algorithm AS 136: A K-Means Clustering
  Algorithm, *Journal of the Royal Statistical Society, Series C (Applied
  Statistics)* 28(1):100–108, 1979.
* M. Telgarsky and A. Vattani, Hartigan's method: k-means clustering
  without Voronoi, *AISTATS* 2010.
* A. Pfeffer, D. Silva-Sánchez, Z. Chen and R. R. Lederman, Hogwild
  Hartigan k-means Clustering, [arXiv:2612.24756](https://arxiv.org/abs/2612.24756), 2026; code:
  https://github.com/AdarPfeffer/hogwild-hartigan-k-means-clustering.
* F. Clément and S. Steinerberger, An effective variant of the Hartigan
  k-means algorithm, [arXiv:2604.21798](https://arxiv.org/abs/2604.21798), 2026 (Smartigan).
* E. Raff and M. Slawinski, A Batched Hartigan's k-Means Clustering,
  *NeurIPS* 2026, [arXiv:2611.01207](https://arxiv.org/abs/2611.01207).
* R. R. Lederman, D. Silva-Sánchez, Z. Chen, G. Mordant, A. Balanov and
  T. Bendory, The Catastrophic Failure of the k-Means Algorithm in High
  Dimensions, and How Hartigan's Algorithm Avoids It, *ICML* 2026,
  [arXiv:2602.09936](https://arxiv.org/abs/2602.09936) (the `random_partition` initialisation).
* R Core Team, R: A Language and Environment for Statistical Computing,
  `stats::kmeans`.
