# hartigan-wong

Hartigan–Wong k-means (Algorithm AS 136, Hartigan & Wong 1979) for NumPy: a
narrow, MIT-licensed, clean-room Cython implementation that reproduces R's
`stats::kmeans(algorithm = "Hartigan-Wong")` **bit for bit** from given
initial centres — labels, centres, `withinss`, `tot.withinss`, `totss`,
`betweenss`, `size`, `iter`, `ifault`, warnings and error messages (verified
on Linux x86-64; see "Platforms" below).

```python
import numpy as np
from hartigan_wong import kmeans_hw

rng = np.random.default_rng(0)
X = np.vstack([rng.normal(0, 1, (50, 2)), rng.normal(6, 1, (50, 2))])
res = kmeans_hw(X, X[[0, 99]], iter_max=10)  # R: kmeans(X, X[c(1,100),], 10)
print(res.cluster[:5], res.size, res.iter, res.ifault)
```

This is the same as `kmeans(X, centers = X[c(1, 100), ], iter.max = 10)` in
R, except that `res.cluster` is **0-based** (R's `cluster - 1`): cluster `j`
is the one seeded by row `j` of the initial centres.

## Install

```
pip install --pre hartigan-wong     # alpha releases need --pre
```

Runtime dependency: NumPy only (≥ 1.23, a floor: no result depends on the
NumPy version; tested with NumPy 1.23–2.5 on Python 3.10–3.14).  Building
from source needs a C compiler, Cython ≥ 3.0.8 and meson-python
(`pip install .`).

## API

`kmeans_hw(X, centers, iter_max=10, *, flavour="r", random_state=None)`
returns a `KMeansHWResult` with R's fields:

| field | meaning |
|---|---|
| `cluster` | int64 labels, **0-based** |
| `centers` | (k, d) cluster means, recomputed from the final partition |
| `totss`, `withinss`, `tot_withinss`, `betweenss` | sums of squares as R reports them |
| `size` | points per cluster |
| `iter` | iterations; R flavour: `iter_max + 1` when the limit was hit (as R) |
| `ifault` | 0 converged, 2 iteration limit, 4 quick-transfer step cap, 5 quick-transfer safety limit; `None` for `k = 1` in the R flavour |

plus `converged`, `n_iter` (= `min(iter, iter_max)`), `stop_reason`,
`flavour`, `iter_max` and `info` (numbers of transfers and visits).

* `centers` may be a (k, d) array of initial centres or an integer `k`: then
  `k` distinct rows of `X` are drawn with `numpy.random.default_rng(random_state)`
  (`random_state`: `None`, an int, a `Generator`, `BitGenerator` or
  `SeedSequence`, or a legacy `numpy.random.RandomState`, whose own `choice`
  is used).  This does **not** reproduce R's random numbers; pass explicit
  centres to reproduce an R run.
* Non-convergence and the quick-transfer step cap emit
  `hartigan_wong.ConvergenceWarning` with R's message text
  (`"did not converge in 10 iterations"`,
  `"Quick-TRANSfer stage steps exceeded maximum (= 5000)"`).
* Conditions under which R stops with an error raise
  `hartigan_wong.HartiganWongError` (a `ValueError`) with R's message:
  `"initial centers are not distinct"`, `"more cluster centers than data
  points"`, `"number of cluster centres must lie between 1 and nrow(x)"`
  (`k >= m`), `"empty cluster: try a better set of initial centers"` (an
  initial centre is nearest to no point); `exc.ifault` holds the fault code.
* Invalid input raises `ValueError`/`TypeError`: NaN or infinite values,
  wrong shapes, non-real dtypes (complex, object, string, `datetime64`,
  `timedelta64`: `TypeError`), sparse matrices, `iter_max < 1` or
  `iter_max > 2**62` (`ValueError`, as are out-of-range integer `centers`,
  `qtran_cap` and `safety_limit`).  Integer and boolean input is converted to float64
  (exactly); float32 input is **not copied**: the engine reads every element as
  `fl64(x)` (exact, R's `as.double`), so the result is bitwise that of the
  float64 copy, without the copy (peak memory: per-point arrays plus, for the
  final coordinate-major sums, a scratch buffer of at most 2 MiB or at most
  32 bytes per row, never more than a quarter of the input).  1-D input is one
  column (like R's `as.matrix`); any memory layout (Fortran order, strided
  views, read-only arrays, memmaps) is accepted (non-C-contiguous input is
  copied once, float32 as float32).
  The `"1979-f32"` flavour rejects values beyond the float32 range.
* `k = 1`: like R, the single-cluster result (`iter = 1`, `ifault = None`).

## Flavours

| `flavour=` | what | step cap | arithmetic | reporting |
|---|---|---|---|---|
| `"r"` (default) | R's `stats::kmeans` Hartigan-Wong | min(2³¹−1, 50·m) quick-transfer steps (`ifault` 4) | binary64 | R's checks, messages, `iter` convention |
| `"1979"` | the published algorithm (Hartigan & Wong 1979) | none (safety limit, `ifault` 5) | binary64 | faults 1 and 3 raise; `iter` = iteration index |
| `"1979-f32"` | the published algorithm in single precision, as published | none (safety limit) | binary32 (data rounded to float32) | as `"1979"`; centres/withinss float32 |
| `"burkardt"` | Burkardt's ASA136 live-set rule (comparison only) | none (safety limit) | binary64 | as `"1979"` |

A `Flavour` is a frozen description of the switches; build variants with
`hartigan_wong.FLAVOURS["r"].replace(live_sets="off", qtran_cap=None)` or
`Flavour(name, quick_transfer=..., live_sets=..., qtran_cap=..., precision=...,
wrapper=..., safety_limit=...)`:

* `quick_transfer` (`True`/`False`): run the quick-transfer stage after every
  optimal-transfer pass.  Without it, near-duplicate points can move back and
  forth on rounding-level gains until `iter_max`.
* `live_sets`: `"exact"` (1979), `"burkardt"` (can stop at a partition that is
  not a Hartigan fixed point) or `"off"` (test every cluster; can repeat
  rounding-level ties until `iter_max`).
* `qtran_cap`: `None`, `"r"` (min(2³¹−1, 50·m), as R) or an integer in
  [1, 2⁶²]: step cap of one quick-transfer stage (`ifault` 4, warning).
* `safety_limit`: `"auto"` (default: S = min(2³¹−1, 1000·m) quick-transfer
  steps, `ifault` 5, warning) is in force **with every cap setting**; a cap
  C ≤ S stops first (`ifault` 4; the cap wins a tie C = S), an integer cap
  C > S never takes effect (`ifault` 5 at S).  The R flavour's cap is far
  below S, so S never shows there.  `None` (no limit — **an uncapped stage
  can then cycle forever** on near-duplicate data) or an integer change S;
  such flavours are outside the specification's conformance domain (spec
  [HW-17]).

  | `qtran_cap` | with `safety_limit="auto"` the stage stops at |
  |---|---|
  | `None` | S steps, `ifault` 5 |
  | `"r"` | min(2³¹−1, 50·m) steps, `ifault` 4 |
  | integer C ≤ S | C steps, `ifault` 4 |
  | integer C > S | S steps, `ifault` 5 |
* `precision`: `"float64"` or `"float32"`.
* `wrapper`: `"r"` (R's behaviour around the algorithm) or `"fortran"` (the
  published program's faults).  The published program returns `IFAULT = 3`
  even on success (a known quirk); this package reports 0.

The switch semantics and the differences between the flavours are described
in the repository's [`fixtures/FLAVOURS.md`](https://github.com/lederman-group/hartigan/blob/main/fixtures/FLAVOURS.md) and
[`specs/HARTIGAN_WONG_SPEC.md`](https://github.com/lederman-group/hartigan/blob/main/specs/HARTIGAN_WONG_SPEC.md).

Large data with the R flavour: R's cap of 50·m steps per quick-transfer
stage often ends the run in iteration 1 on large data (`ifault` 4 with R's
warning; e.g. m = 10⁶, d = 10, k = 20) — exactly as R does.  The `"1979"`
flavour (no cap, safety limit only) runs to convergence instead; both end at
local optima, and which one is lower depends on the data.

Expert/low-level access: `hartigan_wong.engine.run(X, centers, iter_max,
quick_transfer, live_sets, qtran_cap, safety_limit, *, fast_distances="auto",
mu=None)` runs the compiled engine on C-contiguous arrays without the wrapper
logic; it is meant for sibling packages.  The dtype of `centers` is the
working precision (float64 or float32); `X` has the same dtype, or is float32
with float64 centres: the rows are then read as `fl(fl64(x_j) - mu_j)`
(`mu` = None: `fl64(x_j)`) -- bitwise the run on the float64 copy
`X.astype(float64) - mu`, without the copy.

## Exactness

Every rounded operation follows the specification's order (left-to-right
distance sums from +0, the incremental centre update form, the comparison
forms of the transfer tests); the extension is compiled without fused
multiply-add (`-ffp-contract=off`) and without fast-math.  SIMD is used only
*across* candidate clusters for the exact sums; the optional fast sums
(see Performance) are only used where a proven error bound decides a
comparison, and the exact sum decides otherwise, so they never change a
decision or a reported bit.  Do not run in a process that has enabled
flush-to-zero/denormals-are-zero (some fast-math libraries do).

### Platforms

Everything except `totss`, `tot_withinss` and `betweenss` (labels, centres,
`withinss`, `size`, `iter`, `ifault`, warnings, errors) is binary64/binary32
arithmetic and identical on every IEEE-754 platform.  Those three sums are
accumulated, like R's `sum()`, in the C `long double`
(`hartigan_wong.engine.long_double_digits()` reports its precision), which
differs between platforms:

| platform | `long double` | vs R on the same platform | vs the x86-64 fixtures |
|---|---|---|---|
| Linux x86-64, macOS x86-64 | 80-bit x87 (64-bit significand) | bit for bit | bit for bit |
| macOS arm64 | binary64 (as R there) | bit for bit (expected) | sums within 1e-12 relative (expected) |
| Linux aarch64 | binary128 (as R there) | bit for bit (expected) | sums within 1e-12 relative (expected) |
| Windows (MSVC build) | binary64; R's mingw build uses 80-bit | sums within 1e-12 relative (expected) | sums within 1e-12 relative (expected) |

The package's golden tests compare the sums exactly where the platform's
`long double` is x87 and within the tolerance of spec [HW-27] (relative
1e-12; `betweenss` absolute 1e-12·`totss`) elsewhere; the live-R tests
compare exactly when R and the package report the same `long double`
precision.  Only Linux x86-64 has been verified; the other platforms are
configured for cibuildwheel, and the entries marked "expected" follow from
the arithmetic but have not been tested yet.

Verified on Linux x86-64: all 46 Hartigan–Wong runs of the R fixtures
(R 4.6.2) bit for bit, including errors and warnings; every run of the
flavour fixtures (650 runs on 56 inputs: 10 switch combinations, binary64
and binary32, including faults); random problems against live R
(`tests/test_live_r.py`; larger batteries with `benchmarks/r_battery.py`),
bit for bit.

## Differences from R (deliberate)

* `cluster` is 0-based.
* `centers=int` draws with NumPy, not R's RNG; R's `nstart` is not offered.
* R treats *any* length-one `centers` (e.g. a 1×1 matrix) as the number of
  clusters; here a 2-D (or, for 1-D `X`, 1-D) array is always a matrix of
  centres.
* NaN/infinite values are rejected before R's other input checks (R reports
  them later, as "NA/NaN/Inf in foreign function call").
* Errors are Python exceptions (`HartiganWongError`, `ValueError`,
  `TypeError`), warnings are `ConvergenceWarning`s.

## Performance

Point-contiguous (row-major) data; removal costs are cached; one thread,
the GIL is released during the run.  Exact distances to candidate clusters
are computed several at a time in SIMD lanes (each sum still sequential) and
abandoned early once they cannot win.

For d ≥ 64 the engine additionally uses *certified fast distances*: each
squared distance is summed in a vectorised, reassociated order, and a proven
bound on the rounding error (relative 4·(d+2)·u) turns the result into an
interval that contains the exact left-to-right sum.  A comparison the
intervals decide is decided correctly; one they cannot decide (near-ties,
exact ties, overflow/underflow ranges) falls back to the exact sequential
sums.  Results are therefore bit-identical with or without the fast path
(`engine.run(..., fast_distances=False)` disables it).  The vector width is
chosen at run time (scalar, SSE2/NEON, AVX2, AVX-512;
`hartigan_wong.engine.simd_level()`, override with `set_simd_level()` or the
environment variable `HARTIGAN_WONG_SIMD=scalar|sse2/neon|avx2|avx512`).
`benchmarks/timing.py` in the repository prints a timing table against R.

## Testing

```
pip install --pre "hartigan-wong[test]"   # pytest + hartigan-testkit
pytest --pyargs hartigan_testkit.tests --hk-impl 'hartigan_wong.*'
pytest packages/hartigan-wong/tests        # golden, switch matrix, pathologies, live R
```

The live R tests need an `Rscript` with the `jsonlite` package
(`$HK_RSCRIPT` or the testkit's discovery) and are skipped otherwise; the
oracle-differential tests need run-only builds of the published program
(`$HK_ORACLE_DIR`), which are not distributed, and are skipped otherwise.
The golden tests need the R fixtures of `hartigan-testkit` (or
`$HARTIGAN_TESTKIT_FIXTURES`); with `HK_REQUIRE_FIXTURES=1` (set in the
cibuildwheel test step) missing fixtures are an error instead of a skip.
Wheels are built from the repository root with
`cibuildwheel packages/hartigan-wong`; the test step installs the testkit
from the repository and runs the package tests and the testkit.

## Licence and provenance

MIT.  Clean-room implementation, see
[`specs/CLEAN_ROOM.md`](https://github.com/lederman-group/hartigan/blob/main/specs/CLEAN_ROOM.md).  How the flavours relate to R and the published program:
[References and deviations](https://github.com/lederman-group/hartigan/blob/main/packages/hartigan/docs/conventions.md).  See
also [PROVENANCE.md](https://github.com/lederman-group/hartigan/blob/main/packages/hartigan-wong/PROVENANCE.md).

Most of the code, tests and documentation in this repository were written by
AI coding assistants (Anthropic's Claude), working under the direction of the
Lederman group. Correctness is established by the test suites (bit-exact
comparison with R's kmeans, independent reference implementations,
exact-arithmetic fixed-point checks, differential and property-based tests),
not by the provenance of the code.

Reference: J. A. Hartigan and M. A. Wong (1979), Algorithm AS 136: A K-Means
Clustering Algorithm, *Journal of the Royal Statistical Society, Series C
(Applied Statistics)* 28(1), 100–108.  If you use this package, please cite
it and that paper (see the repository's
[Citing](https://github.com/lederman-group/hartigan/blob/main/README.md#citing) section).
