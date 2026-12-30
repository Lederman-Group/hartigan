# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

Every release lists, under **Changes that affect results**, each change
that alters `labels_`, `cluster_centers_`, `inertia_` or `n_iter_` for
the same data, parameters and `random_state` (a fix, a new default, a
changed rule), with the settings it affects.  Within a release, results
do not depend on the thread count, the instruction-set variant or the
backend (`docs/what-runs-where.md`).
`tests/test_golden_results.py` holds the results of fixed problems, so no
such change goes unnoticed.

## [0.1.0a2] - 2026-12-29

Bug fixes.

### Changes that affect results
- Samples with zero weight act as removed samples (every algorithm, any
  `sample_weight` with zeros): a fit equals the fit of the positive-weight
  rows alone, and `kmeans_plusplus` seeds on the positive-weight samples
  only.  Before, zero-weight rows could change the result through the
  centring offset or the sampler, and one whose squared distance overflowed
  could make `inertia_` NaN.  (With `copy_x=False` and no zero weights `X` is centred in place,
  so that fit can differ from the zero-padded one by rounding.)
- `copy_x=False` (float64 data): an `init` array or callable received the
  centred data, so the initial centres were translated twice; they now
  use the original coordinates.  Each restart is also verified, and for
  the algorithms that promise a fixed point finished, on the restored `X`
  (one more classification pass per restart).
- `algorithm="hartigan-wong-r"` with `n_clusters=1` returns R's result bit
  for bit (centre, `inertia_`, `fit_info_["withinss"]` and
  `["tot_withinss"]`) and, as R, accepts a single sample.
- Data or weights at the limits of float64 (squared distances, or their
  products with the weights, that overflow or fall below the float range,
  e.g. coordinates beyond about 1e150 or below about 1e-150; weights whose
  ratios or sums leave the float range; subnormal weights): the centring, `cluster_centers_`,
  `inertia_` and the choice among restarts, `init="random"`, k-means++,
  the refill of empty clusters, the final assignment step, `predict`,
  `transform` and the exact check now give correct results where 0.1.0a1
  could give NaN, `inf`, a wrong centre or nearest centre, seed one
  location twice, crash (identical rows of 1e308), report a partition
  that is not a fixed point as stable, or run extra exact rounds
  (`n_iter_` can be lower).  Ordinary data and weights give the same
  results as before.

### Fixed
- `hartigan_violations` and `is_hartigan_stable`: no nonexistent improving
  transfer with subnormal or zero weight factors; `exact=False` no longer
  overflows on a column holding a value with `|x| >= 2**1022` (it is not
  centred, as in a fit).
- `score(X, sample_weight=w)` leaves out zero-weight samples (one whose
  squared distance overflowed gave NaN) and is exact where terms leave the
  float range.
- `converged_` and `fit_info_["stop_reason"]`, `["converged"]` and
  `["hartigan_stable"]` follow the documented stopping rules with the
  search's exact certificate (they could disagree with it, e.g. a stop at
  `max_iter` on a verified fixed point).
- `fit_info_["random_state"]` includes the root seed's `pool_size`, so fits
  seeded with a `SeedSequence` of another pool size can be replayed.
- The CPU backend is registered once when several threads use the backend
  registry for the first time at once.
- `fit`, `predict`, `transform`, `score`, `kmeans_plusplus` and
  `hartigan_violations` work under `np.errstate(under="raise")` (mixed
  extreme weights raised `FloatingPointError`): they run with underflow
  ignored.  A callable `init` still runs with the caller's NumPy settings;
  other code of the caller run inside them (e.g. a warning handler) sees
  underflow ignored.
- The exact check reads the data in small blocks: e.g. a fit on 128
  identical rows of 8192 values used about 60 MiB on top of `X`, now
  about 2 MiB.

### Changed
- The `hartigan-wong*` algorithms accept sample weights 0 and 1 (zero
  weights remove samples); with zero weights `X` is no longer modified or
  copied in full.
- The `cuda` extra requires `hartigan-gpu>=0.1.0a2`.

### Documentation
- Installation without `--pre`; the platforms tested in continuous
  integration; the release steps.
- `random_state` accepts a `SeedSequence` or a `Generator`.
- For float32 input: which centres `inertia_`, `cluster_centers_`,
  `predict`, `transform` and `score` use, and which steps copy rows to
  float64.
- The limit of the exact check: with differences between coordinates, or
  weights times coordinates, smaller than about 1e-150 but not zero, it
  can in rare cases misjudge a transfer (as in 0.1.0a1); rescale such data
  by a power of two.
- Citing: the high-dimensional paper right after the software (README,
  `CITATION.cff`).

## [0.1.0a1] - 2026-12-25

First release (alpha).

### Changes that affect results
- None (first release).  `tests/test_golden_results.py` records the
  results of this release on fixed problems.

### Added
- `HartiganKMeans`, a scikit-learn estimator (`fit`, `predict`,
  `fit_predict`, `transform`, `fit_transform`, `score`,
  `get_feature_names_out`; passes `sklearn.utils.estimator_checks` with the
  documented sample-weight exception), and the functional API
  `hartigan_kmeans`, `kmeans_plusplus`, `hartigan_violations`,
  `is_hartigan_stable`.
- Algorithms: `sequential` (exact sequential Hartigan, the default; engines
  `batched` and `pointwise` with identical decisions), `hartigan-wong`
  (robust: rigorous transfer test, cycle detection, exact polish; ends at a
  verified fixed point), `hartigan-wong-r` (R's `stats::kmeans(algorithm =
  "Hartigan-Wong")` bit for bit from the same initial centres, via
  `hartigan-wong`), `hartigan-wong-1979` (the published algorithm), `hogwild`
  (Hogwild Hartigan, Pfeffer et al. 2026), `smartigan` and `smartigan*`
  (Clément & Steinerberger 2026).
- Exact fixed points: a transfer is made iff its computed gain exceeds a
  rigorous bound on its rounding error; the remaining rounding-level cases
  are decided in exact rational arithmetic and the search resumes.
  `hartigan_stable_` is the exact verification of the returned `labels_`.
  The verification (`hartigan_stable_`, `is_hartigan_stable`,
  `hartigan_violations`) is exact for every finite input, including tiny
  or subnormal coordinates and sample weights, sample weights more than
  2⁵³ apart, and data whose squared distances or cluster sums exceed the
  float64 range (|x| ≳ 1e154: correct but slow; rescale such data).
- Centres, inertia and `score` are computed from the original `X` with
  compensated sums (the R presets return R's own values).
- One `random_state` gives independent streams per restart and purpose;
  results do not depend on the thread count or the ISA variant.
- `n_init` keeps the restart with the lowest returned inertia (the value the
  estimator reports; R's for the R presets); `fit_info_["restarts"]` lists
  them.
- One `max_iter` budget for all phases (`"auto"`: 10 for
  `"hartigan-wong-r"`, R's default `iter.max`; 300 otherwise), a table of
  stopping rules (`fit_info_["stop_reason"]`) and a `ConvergenceWarning`
  when the budget runs out before a fixed point.
- `relocate=True`: split/merge relocation, applied only if the exact SSE
  decreases.
- float32 input is never copied and gives the partition of the same values
  in float64.
- `hogwild_engine` (`"direct"` default, `"gemm"`, `"auto"`): an optional
  GEMM-screen engine for hogwild's passes and certificates (SciPy's BLAS,
  rigorous error bound, identical decisions); `fit_info_["hogwild_engine"]`.
  Declared dependencies `scipy>=1.10.1` and `threadpoolctl>=3.1`
  (scikit-learn already depends on both).
- Native thread pool (no OpenMP), `HARTIGAN_NUM_THREADS`, threadpoolctl
  support.  `show_config()`: versions, build, threads, and the registered
  backends (with any that failed to load); it imports no GPU library unless
  a GPU backend is installed.
- Backends: a versioned plugin interface (`hartigan.backends`, interface 1;
  guide and template in `docs/backends.md`).  `backend="cpu"`, the default,
  never leaves the CPU; a plugin backend runs when named (`backend="cuda"`,
  from `hartigan-gpu`) or under the opt-in `backend="auto"` (the
  highest-priority backend that accepts the problem, else the CPU).
  `predict`, `transform` and `score` run on the CPU whatever the backend of
  the fit.
- A record of what ran, in `fit_info_`: `"backend_choice"` (requested, ran,
  why; for `backend="auto"` every backend's answer), `"versions"`, the
  resolved `"center"` and `"tie_tol"` (and hogwild's `"patience"` and
  `"batch_size"`), `"phases"` (wall time and device of each part of the
  fit), `"final_check"` (how `hartigan_stable_` was decided) and
  `"summary"` (one line).  `verbose >= 1` prints the backend choice; every
  fit logs to `logging.getLogger("hartigan")` (silent by default).
- When the final assignment step changes labels, `hartigan_stable_` is an
  exact check of the returned `labels_` that takes chunks of 2¹⁶ samples
  (the relabelled ones first) and stops at the first chunk with a
  violation; then `fit_info_["final_check"]["n_violations"]` is a lower
  bound (`hartigan_violations(X, labels_)` gives every violation).  A
  backend may run the check's classification (optional backend member
  `hartigan_classify`); if it fails, a `RuntimeWarning` says so, the CPU
  core classifies for the rest of the fit, and
  `fit_info_["backend_classify_error"]` records the warning.
- Pickled models record the `hartigan` version that saved them; loading one
  saved by another version warns (`hartigan.HartiganVersionWarning`).
  `tests/data/pickled_models` keeps a model pickled by each release.
- Pure-Python reference implementations (`hartigan.reference`), the private
  developer API `hartigan._dev.hartigan_wong`, and `hartigan-testkit`
  adapters.
- Documentation: algorithm guide, references and deviations
  (`docs/conventions.md`), what runs where and how to check
  (`docs/what-runs-where.md`), backend guide, design notes, benchmarks;
  `CITATION.cff`.
