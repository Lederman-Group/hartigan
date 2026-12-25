# Oracle fixtures

* `r_kmeans/` -- R `stats::kmeans` outputs (this file).
* `hw_flavours/` -- Hartigan-Wong switch combinations (1979 AS 136 / R /
  Burkardt) on the same inputs plus minimal difference inputs: see
  [FLAVOURS.md](FLAVOURS.md); recorded with run-only oracle builds (built
  outside the repository; not distributed).

## R oracle fixtures

`r_kmeans/` holds reference outputs of R's `stats::kmeans` on fixed inputs.
R is used strictly as a **black box**: the scripts call `kmeans()` and record
what it returns.  No R source code is copied, translated or shipped anywhere
in this repository.

* R 4.6.2 (2026-10-29), conda-forge build, x86_64 Linux, OpenBLAS 0.3.34
  (`kmeans` does not use BLAS); full `sessionInfo()` in `r_kmeans/manifest.json`.
* Data: synthetic inputs (`scripts/make_inputs.py`) and three data sets of
  R's `datasets` package -- `iris` (E. Anderson 1935; R. A. Fisher 1936),
  `faithful` (W. Härdle 1991; A. Azzalini and A. W. Bowman 1990) and
  `USArrests` (World Almanac and Book of Facts 1975; D. R. McNeil 1977) --
  exported by `scripts/export_r_datasets.R`.
* 45 cases, 120 `kmeans` runs (46 Hartigan-Wong incl. 3 R errors, 40 Lloyd, 34 MacQueen); 5.7 MB.
* Regenerate: `RSCRIPT=... PYTHON=... fixtures/scripts/regenerate.sh`
  (`export_r_datasets.R` -> `make_inputs.py` -> `run_kmeans.R` -> `pack.py`;
  ~15 s).  The Python side needs `numpy` and `packages/hartigan-testkit/src`
  (datasets); R needs `jsonlite`.

## Format

`r_kmeans/manifest.json`: `format_version` (1), R version/platform/
`sessionInfo`, and per case: `description`, `tags`, `n`, `d`, `k`, `init`
(how the initial centres were drawn), `x_sha256`, `x_storage`, `x_from`
(cases sharing the same `X` store it once), and `runs`: one entry per
`kmeans` call with `algorithm`, `iter_max`, `error` (R's error message or
null), `warnings` (list of R warning messages), `iter`, `ifault`,
`tot_withinss` (+ exact hex `tot_withinss_hex`), `totss`, `elapsed_sec`.

`r_kmeans/<case>.npz`: `X` (float64, or float32 when every value is exactly
representable -- the loader casts back exactly), `init_centers` (k, d),
and per run `j` without error: `r{j}_labels` (**0-based**: R's `cluster - 1`;
label j = the cluster seeded by row j of `init_centers`), `r{j}_centers`,
`r{j}_withinss`, `r{j}_size`.

Loader: `hartigan_testkit.fixtures.load_case(name)` / `oracle_cases(tag)`.

## Inventory

| group | cases | n x d, k | what it exercises |
|---|---|---|---|
| iris (`iris[,1:4]`) | `iris_k3_s{0,1,2}`, `iris_k5_s0`, `iris_k8_s1`, `iris_k3_s0_iter1`, `iris_k1` | 150 x 4, k = 1, 3, 5, 8 | real data with duplicate rows; iter.max = 1 (ifault 2); k = 1 |
| faithful | `faithful_k2_s{0,1,2}` | 272 x 2, k = 2 | the K = 2 shortcut |
| USArrests | `usarrests_k4_s{0,1,2}` | 50 x 4 (`scale()`d in R), k = 4 | real data |
| low-d mixtures | `blobs2d_k6_s{0,1}`, `overlap5d_k3_s{0,1}`, `overlap5d_k6_s0` | 600 x 2, 1000 x 5 | separated / overlapping, k above truth |
| high-d noisy | `highd_d{200,500,1000,2000}_k*_s0`, `highd_d200_k8_s1`, `highd_d200_k8_s0_iter2` | 1000 x 200 ... 200 x 2000 | weak separation, float32-exact values; iter.max = 1, 2 |
| many clusters | `manyk_k50_s0`, `manyk_k100_s0`, `manyk_k100_s0_iter1` | 3000 x 8 (k = 50), 5000 x 10 (k = 100) | live sets, many candidates; iter.max = 1 |
| duplicates | `dups_k7_s{0,1}` | 469 x 3 | every row repeated 1..5 times |
| ties / integer | `grid_k4_s{0,1,2}`, `grid_k25_s0`, `poisson_k5_s{0,1}` | lattice {0..4}^2 twice (50 x 2); Poisson counts 400 x 6 | exact distance ties; k = number of distinct points |
| tiny | `tiny_n6_k5` | 6 x 2, k = 5 | k = n - 1 |
| rounding-dominated | `neardup_qtran_s{0,1,2}` (d = 2), `neardup5d_qtran_s{0,1,2}` (d = 5) | 2000 x d, k = 20 | near-duplicates at offset 1e4, noise 1e-12: **R hits its quick-transfer cap (ifault 4) in `neardup_qtran_s1` and `neardup5d_qtran_s2`** |
| R errors | `empty_cluster_err`, `k_equals_n_err`, `dup_centers_err` | | ifault 1, ifault 3, "initial centers are not distinct" |

Each case has runs `Hartigan-Wong`, and (except error/special cases)
`Lloyd` and `MacQueen` with `iter.max = 100` unless the case name says
otherwise.  Initial centres: `k` distinct rows drawn with
`numpy.random.default_rng(seed).choice` (`hartigan_testkit.datasets.init_centers_from_rows`),
or explicit matrices for the error cases.

## How R's `kmeans` treats the input (what the oracle tests rely on)

Established from R's documentation (`?kmeans`), R's R-level wrapper, the
1979 paper's description of AS 136 and black-box experiments; R's Fortran was
read by the spec writer for *understanding only* (nothing copied or
translated).  The normative statement is `specs/HARTIGAN_WONG_SPEC.md`
(requirement numbers in brackets); this section is a summary in the same
terms.

* **Input** ([HW-22], [HW-28]).  `x` is coerced with `as.matrix` and stored
  as double; a `centers` matrix is used as given, `k = nrow(centers)`.
  Duplicated rows in `centers` -> error *"initial centers are not distinct"*;
  `nrow(x) < k` -> error.  When `centers` has length one (a number, or a 1x1
  matrix) R reads it as a number of clusters and draws rows with its own RNG
  -- never used here.  `k = 1` silently runs **MacQueen** ([HW-26]).
* **No shuffling.** Both stages visit the points in row order 1..m, every
  pass (our `order="index"`).
* **Initial partition** ([HW-4], [HW-5]).  For every point `i` the nearest
  (`p_i`) and second-nearest (`q_i`) *initial centre*; ties go to the lower
  index.  Then each centre is replaced by the mean of its points.  An empty
  cluster at this point is **fault 1** -> error *"empty cluster: try a better
  set of initial centers"*.  `k >= m` (e.g. k = n) is **fault 3** -> error
  *"number of cluster centres must lie between 1 and nrow(x)"* (AS 136
  requires 1 < k < m).
* **Iterations** ([HW-7]-[HW-16], [HW-19]).  One iteration = an
  optimal-transfer pass (each point may move to the cluster with the largest
  SSE reduction, among the clusters its live-set test admits) followed by a
  quick-transfer stage (each point `i` tested only against `q_i`, until `m`
  consecutive visits without a transfer).  The run converges when `m`
  consecutive optimal-transfer visits make no transfer; `iter` is the index
  of that iteration.  With **k = 2** it stops after the first quick-transfer
  stage (`iter = 1`, as in AS 136).  Transfers require a *strict* SSE
  decrease (exact ties never move).
* **Iteration cap** ([HW-19], [HW-23]).  If `iter.max` iterations do not
  converge: **fault 2**, warning *"did not converge in N iteration(s)"*, and
  the wrapper reports `iter = iter.max + 1` (the testkit maps this to
  `n_iter = iter.max`, `converged = False`).  The result is the state after
  `iter.max` iterations.
* **Quick-transfer cap** ([HW-17], [HW-23]; R addition, not in the 1979
  algorithm).  R limits each quick-transfer stage to
  `C = min(2147483647, 50 m)` steps (an R integer: `50 m` saturates at
  `.Machine$integer.max` for `m >= 42,949,673`).  When reached: **fault 4**,
  warning *"Quick-TRANSfer stage steps exceeded maximum (= C)"* with `C`
  printed as an integer, and the algorithm stops at once (no further
  optimal-transfer pass); `iter` is the current iteration.  It happens when
  transfer gains are at rounding level (near-duplicate points), where AS 136
  in floating point can cycle.
* **Output** ([HW-20], [HW-27]).  Final centres and `withinss` are recomputed
  from the final labels (column sums over the points in row order, divided by
  the size).  `size` = cluster sizes; `tot.withinss`, `totss` and
  `betweenss` use R's extended-precision sums as stated in [HW-27].
* **Differences from the published 1979 algorithm** (as far as observable):
  double instead of single precision (R's own documentation of its port
  says "a minimal modification of AS136 to use double precision"), the
  quick-transfer cap / fault 4 above, `iter` as an output (the 1979 program
  takes the iteration limit as an input only), optional tracing, and the
  wrapper's k = 1 MacQueen path and error/warning messages.
* **Lloyd / MacQueen** (reference only): plain C code; an empty cluster is
  kept (warning *"empty cluster: try a better set of initial centers"*);
  non-convergence gives `ifault = 2` and a warning.
