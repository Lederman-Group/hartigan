# hartigan-testkit

Implementation-agnostic conformance suite for Hartigan-type k-means
implementations: one adapter per algorithm variant, R oracle fixtures, ported
scikit-learn `KMeans` tests, property tests, pathologies, cross-implementation
agreement, and a shared benchmark harness.  Pure Python; MIT, with tests
ported from scikit-learn under BSD-3-Clause.

```bash
pip install hartigan-testkit
pip install -e packages/hartigan-testkit          # or in a repository checkout
pytest --hk-list-adapters                          # what is installed + capability matrix
pytest --pyargs hartigan_testkit.tests --hk-impl 'hartigan.*'      # test one package
pytest --pyargs hartigan_testkit.tests --hk-impl reference.sequential,sklearn.lloyd
python -m hartigan_testkit.oracle_report --hk-impl 'hartigan.hartigan_wong*'   # R agreement table
```

## Adapters

An adapter wraps **one algorithm variant** of one implementation
(`src/hartigan_testkit/adapter.py`):

```python
adapter.fit(X, k, *, init_centers=None, init_labels=None, algorithm=None,
            order=None, max_iter=300, random_state=None, sample_weight=None,
            **options) -> dict(labels, centers, n_iter, converged, inertia,
                               [hartigan_stable, stop_reason, info])
```

* `labels`: ints in `0..k-1`; with explicit initialisation label `j` is the
  cluster seeded by initial centre `j` (no relabelling) -- this is what makes
  label-by-label comparison with R and between implementations possible.
* `n_iter <= max_iter` (unless the capability `n_iter_le_max_iter=False`);
  R's `iter.max + 1` convention is *not* used.
* `converged`: the algorithm's own stopping rule was met (no cap hit).
* `order`: `"index"` (0..n-1 each sweep), `"permutation"` (one random
  permutation reused), `"reshuffle"` (fresh permutation each sweep); `None` =
  the adapter's default.
* A request outside the capabilities raises `hartigan_testkit.Unsupported`
  (becomes a skip); invalid input raises `ValueError`/`TypeError`.
* Optional hooks: `make_estimator(**KMeans_params)` (scikit-learn compatible
  estimator, used by the ported tests), `kmeans_plusplus(X, k, ...)`,
  `versions()`, `available()`.

Register adapters from your distribution:

```toml
[project.entry-points."hartigan_testkit.adapters"]
mypkg = "mypkg._testkit_adapters:hartigan_testkit_adapters"   # -> list[Adapter]
```

`--hk-impl` accepts ids (`hartigan.sequential_batched`, `hartigan.hw[qt=1,live=exact,cap=r]`;
commas inside brackets are part of the id), globs (`hartigan.*`),
`default` (all adapters with `default_selected=True`) and `module:attr`
(adapters not registered as entry points); also `$HK_IMPL`.

Built-in adapters: `reference.sequential` (pure NumPy exact sequential
Hartigan; default), `sklearn.lloyd` (scikit-learn `KMeans`, a non-Hartigan
baseline), `r.hartigan_wong` / `r.lloyd` (R's `stats::kmeans` through
`Rscript`; R is only run, never copied -- see "Finding R" below), and
`oracle.hw[qt=..,live=..,cap=..(,prec=f32)]` -- the published 1979 AS 136
with one combination of Hartigan-Wong switches (run-only oracle builds that
are not distributed; available when `$HK_ORACLE_DIR` names the directory of
their runner `hw_oracle.py` and the libraries are in `$HK_ORACLE_BUILD`; see
`fixtures/FLAVOURS.md`).

### Capabilities

`Capabilities` (see the docstrings in `adapter.py`) declare input support
(`sample_weight`, `float32`, `float32_preserved`, `float32_as_float64`,
`sparse`), initialisation (`init_centers`, `init_labels`, `random_init`,
`orders`, `default_order`), semantics (`exact`, `monotone`,
`strict_improvement`, `deterministic`, `restart_is_fixed_point`,
`sequential_class`, `r_compatible`,
`r_compatible_qtran_cap`, `threads`, `reports_converged`,
`n_iter_le_max_iter`), edge-case policies (`k1`, `k_equals_n`,
`empty_init_cluster`, `duplicate_init_centers`, `max_iter_warning`) and the
estimator (`estimator`, `estimator_features`).  Tests call
`require(adapter, "cap", name=value)`; the skip reason
`[hk-skip <adapter> capability] <cap>` is aggregated in the terminal summary,
so **the skip list of a run is the feature matrix of the implementation**.
An adapter that declares `deterministic` must map `random_state=None` to a
fixed seed (in `fit`, `make_estimator` and `kmeans_plusplus`);
`test_unseeded_calls_repeat` checks it.

### Sequential classes (exact cross-implementation agreement)

* `"sequential"` -- textbook exact sequential Hartigan, defined by
  `hartigan_testkit.reference.sequential_hartigan`: visit samples in order;
  skip singletons; best target = lowest-index argmin of the insertion cost
  `w W_j/(W_j+w) ||x-c_j||^2`; move iff it is below the removal cost
  `w W_a/(W_a-w) ||x-c_a||^2` (strict; every comparison decided exactly);
  update both means; stop after a sweep without moves.
  Implementations may spend one extra quiet sweep after an exact
  recomputation of the means (`n_iter` compared with tolerance 1).
* `"hartigan-wong-as136"` -- Hartigan & Wong (1979) AS 136 exactly as R's
  `kmeans(algorithm = "Hartigan-Wong")` runs it (see `fixtures/README.md`).

### Hartigan-Wong flavours

`hartigan_testkit.hw_variants` names the internal switches of Hartigan-Wong
(`qt` quick transfer 1/0, `live` = exact/burkardt/off, `cap` = none/r,
`prec`); canonical keys like `qt=1,live=exact,cap=r,prec=f64`, adapter ids like
`pkg.hw[qt=1,live=exact,cap=r]`.  An adapter lists the combinations it
reproduces in `Capabilities.hw_variants`; `test_hw_flavours.py` then requires
identical labels, iteration counts and convergence on every run of
`fixtures/hw_flavours` (R-fixture inputs + minimal difference inputs).
`python -m hartigan_testkit.oracle_report --flavours --hk-impl ...` prints the
adapter x switch agreement matrix.

### Verifiers (exact)

`hartigan_testkit.checks.hartigan_violations` decides for every sample whether
a single transfer strictly lowers the SSE **exactly**, for the data as given:
cluster sums are kept as `fractions.Fraction`; a float64 filter with a
rigorous per-coordinate rounding-error bound classifies almost every
(sample, cluster) pair, and the remaining near-ties are evaluated in rational
arithmetic.  There is no tolerance: exact ties are not violations, every
genuine improvement is.  Singletons are exempt (moving them would empty a
cluster).  Implementations that compute in float32 arithmetic may be checked
with `rtol=TIE_RTOL_F32` (gain must exceed `1e-5` times the removal cost).

Adapters whose decisions are the *published strict floating-point tests*
(R's Hartigan-Wong, the 1979 program, the developer switch combinations)
declare `Capabilities(fixed_point="float64")`: such programs, R included,
can stop at, or cycle around, partitions with rounding-level improving
transfers, so their results are checked with the documented relaxation
`checks.float64_violations` (gain must exceed `1e-9 (removal + w‖x − x̄‖²)`),
and the property tests discard examples where they do not converge on data
with exact ties.  Every other adapter is verified exactly.

## Test layers, markers, profiles

| module | marker | what it checks |
|---|---|---|
| `test_contract.py` | `hk_contract` | result structure, determinism, validation |
| `test_r_oracle.py` | `hk_oracle` | R `stats::kmeans` oracle (Hartigan-Wong exact; Lloyd for Lloyd adapters; fixed points for all exact adapters) |
| `test_hw_flavours.py` | `hk_oracle` | Hartigan-Wong switch combinations (1979 AS 136 / R / Burkardt recorded outputs) |
| `test_cross_impl.py` | `hk_cross` | pairs within a `sequential_class` |
| `test_properties.py` | `hk_property` | hypothesis properties |
| `test_pathologies.py` | `hk_pathology` | edge cases |
| `test_sklearn_ported.py` | `hk_sklearn_port` | ported scikit-learn tests ([TESTS_PORTED.md](https://github.com/lederman-group/hartigan/blob/main/packages/hartigan-testkit/TESTS_PORTED.md)) |

Reserved markers for later layers: `hk_metamorphic`, `hk_numerical`,
`hk_determinism`, `hk_quality` (registered in `plugin.py:LAYERS`).  A new layer
is one new module `hartigan_testkit/tests/test_<layer>.py` using the
`hk_adapter` / `hk_adapter_pair` parametrisation, `require(...)` and, if
needed, new `Capabilities` fields (with conservative defaults) -- nothing
else changes.

Profiles: `--hk-profile pr` (default; hypothesis profile `hk-ci`, 40
examples) and `--hk-profile nightly` (`hk-thorough`, 2000 examples, and
tests marked `hk_nightly` are enabled); also `$HK_PROFILE`.  Select layers
with `-m`, e.g. `-m "hk_oracle or hk_pathology"`.

Other options: `--hk-fixtures-dir DIR` (sets `$HARTIGAN_TESTKIT_FIXTURES`) to
use another copy of the fixtures; `--hk-report FILE` writes per-adapter
outcome and skip counts as JSON (outcomes as in pytest's summary: an error
in a test's setup or teardown counts as `error`).  A test counts once for
each adapter it runs (its `hk_adapter` parameter and both adapters of an
`hk_adapter_pair`), so the counts of all adapters can add up to more than
the number of tests; the report describes every counted adapter and is
written for every run, also when no test ran an adapter (when the adapter
selection fails, without adapters and with the error under `error`).

## R oracle fixtures

`fixtures/r_kmeans` and `fixtures/hw_flavours` at the repository root (format,
inventory and R's semantics in `fixtures/README.md`); loader
`hartigan_testkit.fixtures`.  Where they are found, in order:

1. `$HARTIGAN_TESTKIT_FIXTURES` -- path of an `r_kmeans` directory (containing
   `manifest.json`; `hw_flavours` is its sibling);
2. the copy bundled in the wheel/sdist (`hartigan_testkit/_fixtures/`, copied
   from the repository by `setup.py` at build time, about 15 MB);
3. the repository checkout (editable installs, CI).

If none is found, the fixture-based tests skip ("R oracle fixtures not found").
The `oracle.hw[...]` adapters and the tests that compare with run-only builds
of the published AS 136 program need those builds (`$HK_ORACLE_DIR`), which
are not distributed; without them these tests skip.

## Finding R

The `r.*` adapters run `Rscript` from, in order: `$HK_RSCRIPT`; the active
conda environment (`$CONDA_PREFIX/bin`) or this interpreter's prefix; a
sibling conda environment (`<envs>/*/bin/Rscript`), preferring the R version
that generated the fixtures (R 4.6.2); `Rscript` on `PATH`.  Mismatched R
versions can differ in the last bits of `tot.withinss`.

## Benchmark harness

`hartigan_testkit.bench` drives adapters on datasets of
`hartigan_testkit.datasets` from identical initial centres and records time,
implementation-internal time (R), inertia, `n_iter`, convergence, adapter
versions, CPU model, threads (`run_bench`, `summarize`, `dump_jsonl`,
`machine_info`; adapters are selected with
`hartigan_testkit.registry.select_adapters`, as for the test suite).

## License and provenance

MIT.  `test_sklearn_ported.py` (and `test_same_partition`) contain
code ported from scikit-learn (BSD-3-Clause, `LICENSES/scikit-learn-BSD-3-Clause.txt`).
See [PROVENANCE.md](https://github.com/lederman-group/hartigan/blob/main/packages/hartigan-testkit/PROVENANCE.md).
Citing: see the repository's [Citing](https://github.com/lederman-group/hartigan/blob/main/README.md#citing) section.

Most of the code, tests and documentation in this repository were written by
AI coding assistants (Anthropic's Claude), working under the direction of the
Lederman group. Correctness is established by the test suites (bit-exact
comparison with R's kmeans, independent reference implementations,
exact-arithmetic fixed-point checks, differential and property-based tests),
not by the provenance of the code.
