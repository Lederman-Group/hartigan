# Developer guide

The Hartigan–Wong engine's developer API and tests, and the release
checklist ([Releasing](#releasing)).

!!! warning "For testing and research only"
    `hartigan._dev` is a private API: **unsupported, may change or disappear
    in any release**. Users should pick one of the public algorithms
    `"hartigan-wong"` (recommended), `"hartigan-wong-r"` or
    `"hartigan-wong-1979"` of `HartiganKMeans`.

## Two engines, frozen presets

The three public Hartigan-Wong algorithms run on two clean-room engines of
the same specification (`hartigan_wong.engine` for the published presets,
`hartigan._hwext` for the robust preset and the developer switches), each
with a frozen, versioned preset of switches
(`hartigan._hw.PRESETS`; the preset id, e.g. `"hartigan-wong-r/v1"`, is
reported in `fit_info_["hartigan_wong"]["preset"]`). A preset is never
changed in place: a behavioural change gets a new version, and the golden
tests (`tests/test_hartigan_wong_golden.py`) pin `hartigan-wong-r` and
`hartigan-wong-1979` bit for bit to the oracle fixtures (R 4.6.2 and the
published 1979 program, run as black boxes): labels, iteration counts, fault
codes, R's warnings and errors.

## `hartigan._dev.hartigan_wong`

```python
from hartigan._dev import hartigan_wong, PRESETS

res = hartigan_wong(
    X,
    k,
    centers,  # or labels=initial_partition
    max_iter=10,
    quick_transfer=True,  # run the quick-transfer stage
    live_sets="exact",  # "exact" | "burkardt" | "off"
    qtran_cap="r",  # None | "r" (= min(2**31 - 1, 50 n)) | int
    tie_tol=0.0,  # 0 = published strict tests | "rigorous" | float
    cycle_detection=False,  # stop (ifault 6) when the partition recurs
    finish="certify",  # "certify" | "polish" (exact finish)
    center=False,  # centre X first (changes rounding only)
    errors="repair",  # "repair" | "r" | "1979"
    order="index",  # "index" | "permutation" | "reshuffle"
    fast_distances=True,  # certified vectorised distances (same decisions)
)
res["labels"], res["iter"], res["ifault"], res["converged"], res["hartigan_stable"]

# a public preset through the developer API
import dataclasses

hartigan_wong(X, k, centers, **dataclasses.asdict(PRESETS["hartigan-wong-r"].config))
```

| switch | values | effect |
|---|---|---|
| `quick_transfer` | `True` / `False` | quick-transfer stage after each optimal-transfer pass; `False`: optimal-transfer passes only, no `k = 2` shortcut (2.5–3× more passes, a different fixed point) |
| `live_sets` | `"exact"` | 1979 rule: a point is tested against every cluster if its own cluster is live, else against the live clusters |
| | `"burkardt"` | Burkardt's ASA136: liveness of the *running best* cluster instead of the candidate; can skip the best target |
| | `"off"` | test every cluster (slower with many clusters) |
| `qtran_cap` | `None` / `"r"` / `C` | step cap of one quick-transfer stage; when hit: stop, `ifault = 4`, R's warning |
| `tie_tol` | `0` / `"rigorous"` / τ | `0`: the published strict tests; `"rigorous"`: transfer only if the exact SSE certainly decreases (computed gain beyond a rigorous bound on its rounding error, centre errors tracked through the incremental updates; DESIGN.md §3.1); τ ∈ (0, 1): threshold `(1 − τ) r` instead of the removal cost `r` (experiments only: does not prevent rounding-level cycles) |
| `cycle_detection` | bool | Zobrist hash of the partition at the end of each pass / quick-transfer sweep; a recurrence stops the run (`ifault = 6`) |
| `finish` | `"certify"` / `"polish"` | `"polish"`: if the result is not a verified Hartigan fixed point (and `max_iter` was not hit), finish with exact sequential passes within the remaining `max_iter` budget |
| `errors` | `"repair"` / `"r"` / `"1979"` | empty initial cluster: re-seed / R's errors (also `k = n`, duplicate centres; `k = 1` gives R's MacQueen result) / the published faults 1 and 3 as errors |

Fault codes (`res["ifault"]`): 0 converged, 2 `max_iter` reached (R reports
`iter = max_iter + 1`), 3 `k` ∉ (1, n) (trivial partition), 4 step cap,
5 safety stop of a quick-transfer stage after `S = min(2³¹−1, 1000 n)` steps
(not part of any published flavour; it applies to every stage whatever the
cap, and a cap `C ≤ S` wins, so it is reached only without a cap or with an
integer cap `C > S`; spec [HW-17]), 6 cycle detected. With `errors="repair"` an
empty initial cluster (fault 1) restarts from the repaired partition
(`res["restarted"]`).

## Which settings can cycle or stop at a non-fixed point

([`fixtures/FLAVOURS.md`](https://github.com/lederman-group/hartigan/blob/main/fixtures/FLAVOURS.md) has a minimal input for each.)

| setting | what can happen | why | guard |
|---|---|---|---|
| `tie_tol=0`, `quick_transfer=True`, `qtran_cap=None` (= `"hartigan-wong-1979"`) | the quick-transfer stage cycles forever (D1) | near-duplicate points: transfer "gains" are rounding noise, a point and its reverse transfer both look improving | `UserWarning` at start; safety stop after `min(2³¹−1, 1000 n)` steps (`ifault 5`) + `ConvergenceWarning` |
| `tie_tol=0`, `qtran_cap="r"` (= `"hartigan-wong-r"`) | stops at the cap (`ifault 4`) at a partition that need not be a Hartigan fixed point | as above; R's own behaviour | R's warning *"Quick-TRANSfer stage steps exceeded maximum"* |
| `tie_tol=0`, `quick_transfer=False` | optimal-transfer passes move points back and forth until `max_iter` (D1) | as above | `UserWarning` at start; `ConvergenceWarning` (`ifault 2`) |
| `tie_tol=0`, `live_sets="off"` | a rounding-level tie is re-examined and repeated until `max_iter` (D4) | exact duplicate rows: an exact tie computes as a gain of −4e-16 | `UserWarning` at start; `ConvergenceWarning` (`ifault 2`) |
| `live_sets="burkardt"` with `finish="certify"` | converges (`ifault 0`) at a partition that is **not** a Hartigan fixed point (D3) | the test on the running best cluster skips a live cluster that would have been the best target | `UserWarning` at start; `hartigan_stable` reports it; `finish="polish"` repairs it |
| `tie_tol=τ > 0` without `cycle_detection` | as for `tie_tol=0` | a relative margin does not bound the rounding error of near-zero removal costs | `UserWarning` at start |
| `tie_tol="rigorous"` or `cycle_detection=True` | — | every accepted transfer lowers the exact SSE / recurrences are detected | — |
| `"hartigan-wong"` (robust) | — | rigorous test + cap + cycle detection + exact finish | ends at an exactly verified fixed point unless `max_iter` |

The start-up `UserWarning` also reports the number of exact duplicate rows
of `X` (64-bit row hashes, O(n d)), which make these cases likely.

## Testing

* `tests/hw_switch_matrix.py` / `tests/test_hw_switch_matrix.py`: all 36
  combinations `quick_transfer` × `live_sets` × `qtran_cap` ∈ {None, "r", 50} ×
  `tie_tol` ∈ {0, rigorous} on every fixture input. With `tie_tol=0`:
  bit-equality with the run-only oracle build of the published program (if
  available: `HK_ORACLE_DIR`). With the robust settings:
  termination, iterations ≤ `max_iter`, exactly verified fixed point whenever
  converged, SSE not above the initial partition's, warnings as documented.
  `python tests/hw_switch_matrix.py --out matrix.md` prints the matrix.
* `tests/test_hartigan_wong.py`: engine = pure-Python reference
  (`hartigan.reference.hartigan_wong`, written from the specification) on
  random problems for many switch settings; certified fast distances never
  change a decision; thread / ISA / float32 invariance; warnings and errors.
* The testkit (`pytest --pyargs hartigan_testkit.tests --hk-impl
  'hartigan.*'`) runs the public algorithms and every binary64 switch
  combination (`hartigan.hw[...]` adapters, through this developer API)
  against the R and flavour fixtures.

## Releasing

Every package is versioned and released on its own, from a tag of the form
`<package>-v<version>`: `hartigan-wong-vX`, `hartigan-vX`, `hartigan-gpu-vX`,
`hartigan-testkit-vX` (e.g. `hartigan-v0.1.0a1`).  Release in dependency
order (`hartigan-wong`, `hartigan`, `hartigan-gpu`; `hartigan-testkit` when
it changed) so that every pin can be satisfied.

### Workflows

| workflow (`.github/workflows/`) | runs on | does |
|---|---|---|
| `ci.yml` | pull requests, pushes to `main` | ruff and `CITATION.cff`; every package's tests and the conformance suite on Linux (Python 3.10–3.14), Linux arm64, macOS arm64 and x86_64, Windows; minimum and pre-release dependencies; slow tests; concurrency checks; live R; `hartigan-gpu` on CPU PyTorch; docs; sdists installed and tested |
| `wheels.yml` | manual (one or all packages), release tags (through `release.yml`) | cibuildwheel wheels (manylinux x86_64/aarch64, musllinux, macOS x86_64/arm64, Windows AMD64; each tested), sdists, pure wheels; uploaded as artifacts |
| `release.yml` | a tag `<package>-v<version>`; manual = TestPyPI rehearsal | checks the tag against the package's version, builds and tests that package only, uploads to TestPyPI, installs from there, uploads to PyPI after approval |

Publishing uses PyPI trusted publishing (no API tokens).  In the branch
protection of `main`, make the CI jobs required checks except the
pre-release-dependencies job (experimental) and the live R job (it depends
on CRAN).

### Setup (once per repository)

1. **Environments.** Settings → Environments → New environment:
   * `testpypi`: no reviewers.  Deployment branches and tags: *Selected*,
     add the branch `main` (rehearsals) and the tag pattern `hartigan*-v*`.
   * `pypi`: Required reviewers: the maintainers who approve uploads (allow
     self-review if you approve your own releases).  Deployment branches
     and tags: *Selected*, only the tag pattern `hartigan*-v*`.
2. **Trusted publishers.** On [TestPyPI](https://test.pypi.org) and on
   [PyPI](https://pypi.org) (separate accounts): Account → Publishing →
   *Add a new pending publisher* → GitHub, for each package and site:

   | field | value |
   |---|---|
   | PyPI Project Name | `hartigan-wong`, `hartigan`, `hartigan-gpu`, `hartigan-testkit` |
   | Owner | `lederman-group` |
   | Repository name | `hartigan` |
   | Workflow name | `release.yml` |
   | Environment name | `testpypi` on TestPyPI, `pypi` on PyPI |

   A site keeps only one pending publisher for the same repository,
   workflow and environment, so set up one package at a time, in the
   release order: add its pending publisher, release it (the first upload
   creates the project and turns the pending publisher into the project's
   publisher), then add the next package's.  Add the publisher before
   approving the upload: an upload without one fails with
   `invalid-publisher` (add it, then re-run the failed job).  A pending
   publisher does not reserve the name.  Once a project exists, add
   further publishers under the project's *Publishing* settings instead.
3. Optional: Settings → Rules → a tag ruleset for `hartigan*-v*` so that
   only maintainers can create or delete release tags.

### Checklist per release

1. Versions: `pyproject.toml`, `meson.build` and the `__version__` source of
   the package agree; the pins of the dependent packages accept the new
   version (prereleases need an explicit floor such as `>=0.1.0a1`).
   `release.yml` refuses a tag whose version differs from `pyproject.toml`
   or `meson.build`.
2. `CHANGELOG.md`: the entry of the new version, with its date.
3. The full test gate (`tools/gate.sh`) is green, including the slow tests
   and the shared conformance suite, and so is CI on the release commit.
4. Rehearse on TestPyPI: Actions → Release → *Run workflow* on `main`,
   choose the package.  It builds and tests every distribution of the
   package, uploads them to TestPyPI and installs from there; nothing goes
   to PyPI.  Then check by hand in a fresh environment:

   ```bash
   python -m venv hk-test && . hk-test/bin/activate
   pip install --index-url https://test.pypi.org/simple/ \
       --extra-index-url https://pypi.org/simple/ "hartigan==<version>" hartigan-testkit
   python -c "import hartigan; print(hartigan.__version__)"
   pytest --pyargs hartigan_testkit.tests --hk-impl 'hartigan.*'
   ```

5. Tag the release commit and push the tag:

   ```bash
   git tag hartigan-v0.1.0a1
   git push origin hartigan-v0.1.0a1
   ```

   (A lightweight tag; an annotated tag, `git tag -a`, also records the
   tagger's name and email.)

   `release.yml` checks the version, builds and tests, uploads to TestPyPI
   (files a rehearsal of the same version already uploaded are kept) and
   installs from there.
6. Promote: the PyPI upload waits for a reviewer of the `pypi` environment
   (the run's page → *Review deployments* → approve).  Afterwards check
   `pip install hartigan` in a fresh environment.

A version cannot be uploaded twice: if a release fails after its upload,
fix it and release the next version (e.g. `0.1.0a2`) from a new tag.
