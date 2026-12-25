# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0a1] - unreleased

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
