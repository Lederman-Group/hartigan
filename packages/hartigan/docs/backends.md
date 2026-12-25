# Writing a backend

A *backend* runs one Hartigan-type local search from a given initial
partition.  Everything else -- input validation, centring, initialisation,
`n_init` restarts, zero-weight samples, the exact verification of the
result, the returned moments and the scikit-learn API -- is done by
`hartigan` and is the same for every backend.  The built-in backend is
`"cpu"`, the default of `HartiganKMeans(backend=...)`; `hartigan-gpu` adds
`"cuda"`.  A plugin backend runs when named, or under the opt-in
`backend="auto"`: the highest-`priority` backend that supports the problem
and does not decline it (`prefers`), else `"cpu"`; `fit_info_["backend_choice"]`
records what was requested, what ran and why.  A template is in
[`backend_template/`](https://github.com/lederman-group/hartigan/tree/main/packages/hartigan/docs/backend_template).

## The interface (version 1)

`hartigan.backends.BACKEND_INTERFACE` is the version of the interface this
`hartigan` implements: the backend object below, the conventions of `run`,
its `params` and result, and the core functions listed under "Core
functions".  A backend declares the version it was written for as the
*literal* `interface_version = 1` (not `= BACKEND_INTERFACE`: the point is
to detect a `hartigan` that changed underneath).  A backend of another
version (or without the attribute) is never run: `backend="<name>"` raises a
`ValueError` naming both versions, `backend="auto"` skips it with a
`RuntimeWarning` (and falls back to the next backend, at least `"cpu"`).  A
change of anything on this page increments the version; plugins depend on a
compatible range of `hartigan` releases.  Exception: new *optional* members
(marked so below; `hartigan` looks them up with `getattr` and works without
them) are added without a version change.

A backend is an object with

| member | meaning |
|--------|---------|
| `name: str` | the name for `HartiganKMeans(backend=name)` |
| `priority: int` | `backend="auto"` tries backends by decreasing priority (`"cpu"`: 0) |
| `interface_version: int` | the interface version implemented (`1`) |
| `supports(*, algorithm, dtype, n_samples, n_features, n_clusters, weighted) -> bool` | can it run this problem? |
| `prefers(**same) -> bool` (optional) | `backend="auto"` only: decline problems it can run but should not (too small for a device, no device present) |
| `explain_preference(**same) -> str` (optional) | `backend="auto"` only: a short reason for the answers of `supports` and `prefers`, e.g. `"n*k*d = 1.2e9 < min_work 8.6e9"`; becomes the `note` of the backend in `fit_info_["backend_choice"]["considered"]` (an exception is reported there, never raised) |
| `run(X, sample_weight, labels, n_clusters, params, *, init_centers=None, callback=None, mu=None) -> BackendResult` | the local search |
| `device: str` (optional) | a short label of where the backend computes, e.g. `"cuda"`; names the device of its work in `fit_info_["phases"]` (default: the backend's name; the built-in backend is `"cpu"`) |
| `assign_nearest(X, C, *, mu, n_threads) -> (labels, mindist) or None` (optional) | the core's nearest-centre assignment, bit for bit (lowest index on ties); `None` declines; used for the initial labels and the final assignment of fits on this backend |
| `hartigan_classify(X, sample_weight, labels, n_clusters, *, shifted, mu, n_threads) -> codes or None` (optional) | the core's rigorous classification of a partition (`X` and `mu` as in `run`; `shifted`: the rows are centred), bit for bit: `uint8` codes of shape `(n,)`, 0 no improving transfer, 1 a certainly improving one, 2 undecided; `None` declines; a partition with an empty cluster raises `ValueError` (`hartigan` never passes one).  If the method raises or returns anything else, `hartigan` warns (a `RuntimeWarning` and a WARNING record of the `"hartigan"` logger, naming the backend and the error) and classifies with the CPU core for the rest of the fit, without calling the method again (`fit_info_["backend_classify_error"]` keeps the warning).  Used for the exact check of `labels_` after the final assignment changed them (`fit_info_["final_check"]["by"]` is then the backend's `device`) and to classify a result whose `info` lacks the classification |
| `describe() -> dict` (optional) | what `hartigan.show_config()` reports about the backend (plain Python values), e.g. its options, library versions and devices; it may import the backend's libraries (only `show_config()` calls it); an exception is reported, never raised |

Register it at import time with `hartigan.backends.register_backend(obj)`,
or (preferred) through an entry point of the group `hartigan.backends` whose
object is a zero-argument callable returning the backend:

```toml
[project.entry-points."hartigan.backends"]
mybackend = "mypkg:make_backend"
```

### `run`

* `X`: C-contiguous.  float32: the caller's data, never copied; the engine
  coordinates of row `i` are `float64(X[i]) - mu`, formed in float64 (`mu`:
  (d,) float64, zeros without centring).  float64: the engine coordinates
  themselves (the centred copy `fl(x - mean)`, or the data as given without
  centring) and `mu=None`.  Never modify `X`.
* `sample_weight`: `None` or float64, strictly positive (zero-weight
  samples were removed by `hartigan`).
* `labels`: int32 (n,), every cluster non-empty.  For
  `algorithm="hartigan-wong"`, `init_centers` ((k, d) float64, engine
  coordinates) is the start and `labels` only a placeholder.
* `params`: `algorithm` (`"sequential"`, `"hartigan-wong"`, `"hogwild"`,
  `"smartigan"`, `"smartigan*"`), `engine`, `hogwild_engine` (`"direct"`
  or `"gemm"`, resolved; a CPU-core option other backends may ignore),
  `order`, `max_iter`, `tol`,
  `tie_tol`, `n_threads`, `batch_fraction`, `patience`, `stall_fraction`,
  `finish`, `smartigan_sweeps`, `shifted` (true when the rows are centred), the
  64-bit stream keys `order_key`, `hogwild_key`, `smartigan_key`,
  `refill_key` (`hartigan._random`) and the Hartigan-Wong switches
  (`quick_transfer`, `live_sets`, `qtran_cap`, `hw_tie_tol`, `hw_rigorous`,
  `hw_cycle_detection`, `hw_empty_error`, `hw_fast_distances`).  Ignore
  keys you do not use; decline (`supports`) what you cannot run.
  `hartigan` may call `run` again with `algorithm="sequential"` from a
  partition (exact resumption after a verification found an improving
  transfer); delegating that to `CPUBackend` is fine.
* `callback(phase, iteration, moves, sse)`: call it after every pass or
  epoch if given; let its exceptions propagate (they abort the fit).

### `BackendResult`

`centers` ((k, d) float64, engine coordinates), `labels` (int32 (n,)),
`inertia` (the SSE in engine coordinates; used to pick the best restart),
`n_iter` (**must not exceed** `params["max_iter"]`), `converged` (the
algorithm's own stopping rule was met), `hartigan_stable` (the backend's
certificate; `hartigan` re-verifies it exactly) and `info` (a dict that
becomes `fit_info_`).  `info` keys read by `hartigan`: `stop_reason` (one
of the reasons in the stop-rule table of `HartiganKMeans`), and optionally
the classification `n_violations`, `n_undecided`, `undecided` (indices of
the points whose best gain is within the rounding bound); without them
`hartigan` classifies the result itself, with the backend's optional
`hartigan_classify` if it has one, else with the CPU core.  Optionally,
`phases`: a list of dicts `{"time_s": float, "device": str, "phase": str}`
(`device` and `phase` optional) that splits the run by where its parts ran,
e.g. a CPU polish inside a GPU run; `hartigan` removes the key and records
the parts in `fit_info_["phases"]` (under the name of the run, such as
`"search"` or `"exact resumption"`, unless `phase` is given).  Without it
the whole run is one part on the backend's `device`.

The returned `cluster_centers_`, `inertia_` and `labels_` are computed by
`hartigan` from the original `X` and the partition: a backend's own
centres and SSE are never returned as they are.

### Core functions

A backend that reproduces the CPU decisions (like `hartigan-gpu`) needs the
core's random draws and schedules.  These functions of
`hartigan._dispatch.builtin_core` are part of the interface:
`hogwild_schedule(n, k, batch_fraction, patience=0, stall_fraction=0.0)`,
`hogwild_draw`, `hogwild_ranks`, `hogwild_mask`, `rng_permutations`,
`derive_seed`, `assign_nearest` (signatures and docstrings in
`hartigan/_core.pyi` and `_core.pyx`).

## Conformance

Test a backend with `hartigan-testkit`: register testkit adapters that run
`HartiganKMeans` with `backend="<name>"` (entry point group
`hartigan_testkit.adapters`; the template derives them from `hartigan`'s own
adapters) and run

```bash
pytest --pyargs hartigan_testkit.tests --hk-impl 'mypkg.*'
```

The skip list of the run is the feature matrix of the backend.  A backend
that claims the CPU decisions should also compare labels, centres and
`n_iter_` with `backend="cpu"` on random problems (as `hartigan-gpu`'s tests
do).
