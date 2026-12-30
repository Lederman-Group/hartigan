# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0a2] - 2026-12-29

Bug fixes.

### Fixed
- `--hk-report` counts a test once for each adapter it runs (its
  `hk_adapter` parameter and both adapters of an `hk_adapter_pair`); the
  counts of all adapters can add up to more than the number of tests.  The
  report describes every counted adapter (also a pair's peer that was not
  selected) and is written for every run, also one without adapter results
  or without the terminal plugin (before, an earlier report was left in
  place).  An error in a test's setup or teardown counts as `error`, as in
  pytest's summary (before, a teardown error was not counted and a setup
  error counted as `failed`).  A test skipped by the profile (`hk_nightly`)
  is listed under the skips of its adapters, as in its outcomes (before,
  under `-`, which is not an adapter), and so is a skip of a pair as a
  whole (before, under `a~b`).  When the adapter selection (`--hk-impl`)
  fails, the report has no adapters and the error under `error`.
- `run_bench` accepts a one-shot iterable (e.g. a generator) of thread
  counts.
- The hypothesis profiles work with hypothesis versions without
  `HealthCheck.differing_executors` (older 6.x).
- `checks.hartigan_violations` decides pairs with a subnormal or zero
  weight factor in exact arithmetic (it could report a nonexistent
  improving transfer) and no longer raises `OverflowError` when a
  cluster's total weight exceeds the float range.  Costs beyond the float
  range are decided exactly too: an infinite bound missed a violation
  (e.g. data of 1e152 with weights 1e5) or, with `rtol > 0`, reported a
  transfer that does not improve by the `rtol` share.
- The `oracle.hw[...]` adapters declare `exact` only for binary64 switch
  combinations without Burkardt's live-set test, and `monotone` only for
  binary64, as the `hartigan-wong` adapters (FLAVOURS.md D1, D3); the
  fixed-point tests no longer fail on the documented behaviour of those
  combinations.  The binary32 adapter reports the float64 means of its
  labels and the SSE about them, as the `hartigan-wong` adapters (the
  program's single-precision centres are in `info["program_centers"]`).

### Documentation
- Installation without `--pre`.

## [0.1.0a1] - 2026-12-25

First release (alpha).

### Added
- An implementation-agnostic conformance suite for Hartigan-type k-means:
  one adapter per algorithm variant (`hartigan_testkit.Adapter`), registered
  through the `hartigan_testkit.adapters` entry point; `Capabilities`
  declare what an adapter supports, and a test outside them skips.
- A pytest plugin: `--hk-impl` (adapter ids, globs, `default`,
  `module:attr`; also `$HK_IMPL`), `--hk-list-adapters`, `--hk-profile`
  (`pr`, `nightly`), `--hk-fixtures-dir` and `--hk-report`.
- Test layers: R oracle fixtures (recorded by running R's `stats::kmeans`,
  bundled in the wheel and sdist), scikit-learn's `KMeans` tests ported
  (BSD-3-Clause; `TESTS_PORTED.md`), property tests, pathologies, exact
  verifiers and cross-implementation agreement.
- Built-in adapters: `reference.sequential` (pure NumPy exact sequential
  Hartigan), `sklearn.lloyd`, `r.hartigan_wong` and `r.lloyd` (R through
  `Rscript`, run only), and `oracle.hw[...]` (run-only builds of the
  published AS 136 program, when `$HK_ORACLE_DIR` provides them).
- `python -m hartigan_testkit.oracle_report` (agreement with R) and a
  benchmark harness (`hartigan_testkit.bench`).
