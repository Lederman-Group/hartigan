# Provenance of `hartigan`

MIT (see `LICENSE`), copyright "Roy R. Lederman".  No
third-party code is included.

## Authorship

Most of the code, tests and documentation in this repository were written by
AI coding assistants (Anthropic's Claude), working under the direction of the
Lederman group. Correctness is established by the test suites (bit-exact
comparison with R's kmeans, independent reference implementations,
exact-arithmetic fixed-point checks, differential and property-based tests),
not by the provenance of the code.

## Hartigan–Wong

The Hartigan–Wong code is a clean-room implementation, see
`specs/CLEAN_ROOM.md`, written from the behavioural specification
`specs/HARTIGAN_WONG_SPEC.md` (repository root):
* the `hartigan-wong` package, for `"hartigan-wong-r"` and
  `"hartigan-wong-1979"`;
* `src/hartigan/_hwext.pyx` with `_hwcore.py`, for the robust
  `"hartigan-wong"` preset (extensions specified in `DESIGN.md` §3.1(e));
* the pure-Python reference model `hartigan.reference.hartigan_wong`
  (`src/hartigan/reference.py`), written by a separate implementer from the
  current specification; the tests compare both engines with it.

The process and its caveats are described in `specs/CLEAN_ROOM.md`.  No
code of R (`kmns.f`, GPL-2+), of the published AS 136 program or of
Burkardt's ASA136 is included or translated.  The `live_sets="burkardt"`
switch of the developer API is named after J. Burkardt's FORTRAN77 ASA136:
it reproduces the live-set test that program was observed to apply when
run as a black box (`fixtures/FLAVOURS.md`).  R's user-visible warning and
error texts are reproduced verbatim by `hartigan-wong-r` and the developer
API, for interoperability.  They were observed by running R, and they come
from `hartigan_wong._rules`.

## Third-party inputs (ideas, APIs and data; no code copied)

| file(s) | input |
|---|---|
| `src/hartigan/_kmeans.py`, `_backends.py`, `backends.py` | scikit-learn's estimator API (used). Some error messages reproduce scikit-learn's wording on purpose, so that the ported scikit-learn tests match them |
| `src/hartigan/_core*.pyx`/`.pxi`, `_hk_kernels.h`, `reference.py` | the algorithms of the papers cited in `README.md` and `DESIGN.md` (how each implementation differs from its paper: `docs/conventions.md`); the xoshiro256\*\* generator and splitmix64 (D. Blackman and S. Vigna, public domain), Lemire's multiply-shift reduction for bounded integers (D. Lemire, *Fast random integer generation in an interval*, ACM TOMACS 2019) |
| hogwild (`_core_hogwild.pxi`) | the Hogwild Hartigan algorithm of Pfeffer, Silva-Sánchez, Chen and Lederman (arXiv:2612.24756) and its parameters (batch-size cap, hold-outs, patience rule, certificate loop), learned from the paper and the authors' code release; no code of the authors' release (MIT-licensed) is used |
| `src/hartigan/_hk_team.h`, `_hk_sync.h`, `_hk_pool.h`, `_hk_threads.pyx`, `_threads.py` | OS documentation (futex(2), `os_sync_wait_on_address` / `__ulock_wait`, `WaitOnAddress`); the event-count idea (folklore, e.g. Dmitry Vyukov's writings); the documented APIs of threadpoolctl and joblib |
| `src/hartigan/_random.py` | NumPy's `SeedSequence` (API) |
| `src/hartigan/_relocate.py` | split/merge relocation: ours (split by 2-means along the top principal direction, exact acceptance test) |
| `src/hartigan/_exact.py` | exact rational arithmetic (textbook); error bounds after Higham, *Accuracy and Stability of Numerical Algorithms* |
| `tests/` | scikit-learn's `parametrize_with_checks` and Hypothesis (used as libraries). The ported scikit-learn `KMeans` tests live in `hartigan-testkit`, with scikit-learn's BSD-3 notice |
| `tools/concurrency/` | ours (harnesses for GenMC and ThreadSanitizer, which are run as tools) |
| build files | the documented configuration of meson-python, cibuildwheel, ruff and pre-commit |
