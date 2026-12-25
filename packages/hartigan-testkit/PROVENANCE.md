# Provenance of hartigan-testkit

MIT (see `LICENSE`); the tests ported from scikit-learn keep its BSD-3-Clause
notice (below).

## Authorship

Most of the code, tests and documentation in this repository were written by
AI coding assistants (Anthropic's Claude), working under the direction of the
Lederman group. Correctness is established by the test suites (bit-exact
comparison with R's kmeans, independent reference implementations,
exact-arithmetic fixed-point checks, differential and property-based tests),
not by the provenance of the code.

## Third-party material

* Tests ported from scikit-learn's `KMeans` test suite carry scikit-learn's
  BSD-3-Clause notice (`LICENSES/scikit-learn-BSD-3-Clause.txt`); the list
  and the adaptations are in `TESTS_PORTED.md`.
* The R oracle fixtures are recorded outputs of R's `stats::kmeans`, run as
  a black box; no R code is included.
* The flavour fixtures are recorded outputs of run-only builds of the
  published AS 136 program and of Burkardt's ASA136.  Neither those programs
  nor their build scripts are included.
* R's warning and error messages are reproduced verbatim in tests that
  compare implementations with R (observed by running R); no R code is
  included.
