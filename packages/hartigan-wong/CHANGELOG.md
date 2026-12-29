# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Documentation
- README: installation without `--pre`; the platform table says which
  platforms continuous integration tests.

## [0.1.0a1] - 2026-12-25

First release (alpha).

### Added
- `kmeans_hw(X, centers, iter_max=10, *, flavour="r", random_state=None)`:
  Hartigan–Wong k-means (AS 136) returning R's `kmeans` fields (`cluster`
  0-based); a clean-room implementation of `specs/HARTIGAN_WONG_SPEC.md`
  (see `specs/CLEAN_ROOM.md`).
- Flavours `"r"` (R's `stats::kmeans` bit for bit from the same initial
  centres, verified on Linux x86-64), `"1979"` (the published algorithm,
  binary64), `"1979-f32"` (binary32 as published) and `"burkardt"`;
  `Flavour` objects for every combination of the switches (quick-transfer
  stage, live-set rule, step cap, precision, reporting, safety limit).
- R's warnings and error messages, as observed by running R.
- float32 input is read as `fl64(x)` inside the engine, without a float64
  copy: every output is bitwise that of the float64 copy.
- Compiled engine (Cython + C kernels, `nogil`, point-contiguous data;
  certified fast distances for d ≥ 64 with an exact fallback; runtime SIMD
  dispatch SSE2/NEON, AVX2, AVX-512 without changing any rounding).  Memory
  beyond the input: per-point arrays and a bounded scratch buffer.
- `hartigan_wong.engine.run` for sibling packages (`hartigan` 0.1 requires
  `hartigan-wong>=0.1.0a1,<0.2`).
- `hartigan_testkit` adapters `hartigan_wong.*` (named flavours and every
  switch combination of the flavour fixtures).
