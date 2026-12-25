# Provenance of hartigan-wong

MIT (see `LICENSE`).  No GPL-licensed code is included or derived.

## Authorship

Most of the code, tests and documentation in this repository were written by
AI coding assistants (Anthropic's Claude), working under the direction of the
Lederman group. Correctness is established by the test suites (bit-exact
comparison with R's kmeans, independent reference implementations,
exact-arithmetic fixed-point checks, differential and property-based tests),
not by the provenance of the code.

## Clean-room statement

`hartigan-wong` is a clean-room implementation of the Hartigan–Wong k-means
algorithm (Algorithm AS 136), see `specs/CLEAN_ROOM.md`.  Its implementer
worked only from:

* the behavioural specification `specs/HARTIGAN_WONG_SPEC.md` of this
  repository.  It states the algorithm as mathematics and prose, with no
  code and no pseudo-code following any original program;
* the fixture documentation (`fixtures/FLAVOURS.md`, `fixtures/README.md`)
  and the oracle fixtures: recorded outputs of R and of the published
  program;
* R's user documentation (`?kmeans`), and black-box runs of R
  (`stats::kmeans`) and of run-only builds of the published program;
* the shared test kit `hartigan-testkit`.

The implementer did **not** read R's `kmns.f` or any other R source, the
StatLib AS 136 Fortran, John Burkardt's ASA136, any copy or translation of
these, or any other k-means implementation's source.  During a later
revision the implementer also read an audit's prose summary of the original
program's structure; this and the other exposures, the process and the
audits are listed in `specs/CLEAN_ROOM.md`.

How each flavour relates to R and the published program (every deviation):
`packages/hartigan/docs/conventions.md`.

## What is ours

All code in this package:
* the engine (`_engine.pyx`, `_kernels.h`);
* its bookkeeping encoding: visit clocks, a revision-stamped removal-cost
  cache and interleaved centre blocks;
* the certified fast-distance scheme (interval bounds with exact fallback)
  and its SIMD kernels;
* the Python API;
* the tests, including the literal model `tests/spec_model.py`.

## What comes from elsewhere

* The algorithm: J. A. Hartigan and M. A. Wong (1979), Algorithm AS 136: A
  K-Means Clustering Algorithm, *Applied Statistics* 28(1), 100–108, as
  specified behaviourally in this repository's specification.
* R's user-visible behaviour: its messages, the `iter` convention, `k = 1`,
  the quick-transfer step cap of min(2³¹−1, 50·m) and `totss`.  It was
  observed by running R as a black box and from R's documentation; no R
  code is copied, translated or shipped.
