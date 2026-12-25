# Contributing

Bug reports, test cases and pull requests are welcome.

## Reporting a problem

Please include the package versions (`pip show hartigan hartigan-wong`), the
platform, and if possible a small script with data that reproduces it.  For
results that differ from R's `kmeans`, the R call and its output help most.

## Changes

* Set up the development install described in the [README](README.md).
* Keep changes small and focused; add a test that fails without the change.
* Run the affected package's tests and the shared suite for it, e.g.

  ```bash
  pytest packages/hartigan/tests
  pytest --pyargs hartigan_testkit.tests --hk-impl 'hartigan.*'
  ruff check . && ruff format --check .
  ```

  `tools/gate.sh "$TMPDIR/gate"` runs everything (it takes a while: plan on
  tens of minutes on a multi-core machine).
* Some tests need programs that are not distributed: live R (`Rscript` with
  `jsonlite`, or `$HK_RSCRIPT`) and the run-only build of the published
  AS 136 program (`$HK_ORACLE_DIR`).  Without them those tests are skipped;
  `pytest -rs` lists the skips.
* Results are part of the interface: a change that alters labels, centres,
  inertia or iteration counts for a fixed `random_state` needs an entry
  under "Changes that affect results" in the package's `CHANGELOG.md` (one
  such subsection per release) and, in `hartigan`, regenerated golden
  results (`python tests/data/make_golden_results.py --update`; without
  `--update` it lists the cases that changed).  The R presets must keep
  reproducing R's `kmeans` bit for bit; the R fixtures in `fixtures/`
  check this.

## Hartigan–Wong code: clean-room rule

`hartigan-wong` and the Hartigan–Wong presets of `hartigan` were written from
the behavioural specification `specs/HARTIGAN_WONG_SPEC.md` without access to
the source code of other implementations (see `specs/CLEAN_ROOM.md`).  If you
change these engines, please do not consult the source code of R's `kmns.f`,
the published AS 136 program or other translations of it; work from the
specification and from black-box runs of R.  Say in the pull request that you
did so.  Specification fixes are welcome as separate pull requests.

## License

By contributing you agree that your contribution is licensed under the
MIT license of the package it touches.
