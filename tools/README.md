# Development tools

Not part of any package.

* `gate.sh` -- the repository gate: every package's tests (including the
  slow ones and scikit-learn's `check_estimator`), the shared conformance
  suite per package and, on request, the concurrency checks.  It keeps the
  full logs and JUnit XML per step:

  ```bash
  tools/gate.sh "$TMPDIR/gate"                # default steps
  tools/gate.sh "$TMPDIR/gate" python concurrency testkit_hartigan_gpu
  ```

The concurrency checks of the native thread team (stress, TSan, GenMC,
cross-compilation smoke tests) live in `packages/hartigan/tools/concurrency/`;
`run_checks.sh` there documents each check.
