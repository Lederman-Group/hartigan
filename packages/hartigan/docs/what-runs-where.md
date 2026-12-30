# What runs where, and how to check

A fit makes some choices by itself: the backend under `backend="auto"`, the
GPU kernels and precision, the CPU engine, the instruction-set variant, the
number of threads, and the `"auto"` values of several parameters.  This page
lists every such choice, what decides it, whether it can change a result,
and where a fitted model reports it.

## The principle

**Machine-dependent choices never change results.**  The backend (`"cpu"`
or `"cuda"`), the GPU's kernels, screen precision, placement, row storage
and tiles, the CPU engine (`engine`, `hogwild_engine`), the instruction-set
variant of the compiled core and the number of threads only change speed
and memory.  The results (`labels_`, `cluster_centers_`, `inertia_`,
`n_iter_`, `converged_`, `hartigan_stable_` and the decisions behind them)
are bit-identical by design, and the tests compare them bit for bit.  What
differs is the diagnostics: timings, `fit_info_["gpu"]`,
`fit_info_["phases"]`, `fit_info_["summary"]` and the work counters of the
engines (such as `n_skip_live`).

**Parameter `"auto"` rules are fixed functions of the parameters and the
shape of the problem**, never of the machine or of timings: `n_init`,
`center`, `order`, `finish`, `tie_tol`, `patience`, `engine` and
`hogwild_engine`.  The rules that select an algorithm's behaviour can
change results (that is what they are for); the same parameters on the same
data give the same result everywhere.

## Every automatic choice

"Can it change results?" means: with everything else fixed, does this
choice change `labels_`, `cluster_centers_` or `inertia_`?

| setting | default | how it is decided | can it change results? | where reported |
|---|---|---|---|---|
| `backend` | `"cpu"` | `"cpu"`: the compiled core, always.  A name: that backend.  `"auto"` (opt-in): the highest-priority registered backend that supports the problem and does not decline it (`prefers`); with `hartigan-gpu` the GPU for `algorithm="hogwild"` on float32/float64 data when PyTorch and a CUDA device are present and n·k·d ≥ 2³³ (`min_work`), else the CPU, silently | no | `backend_`, `fit_info_["backend_choice"]`, `fit_info_["summary"]`; `verbose=1` prints it |
| GPU `kernels` | `"auto"` | Triton on CUDA devices of compute capability ≥ 8.0 when Triton is installed, else PyTorch | no | `fit_info_["gpu"]["kernels"]`, `["compute_capability"]`, `["versions"]` |
| GPU `precision` | `"auto"` | bf16 screen for d ≤ 256, TF32 for d ≤ 2048, else fp32 | no | `fit_info_["gpu"]["precision"]` |
| GPU `placement` | `"auto"` | `"streamed"` (rows in host memory, copied in chunks) if the rows take more than half of the free device memory, else `"resident"` | no | `fit_info_["gpu"]["placement"]` |
| GPU `storage` | `None` | the input's format (float32 or float64); an explicit narrower format is checked on every value | no | `fit_info_["gpu"]["storage"]` |
| GPU screen tiles | -- | for large problems, a few fixed candidates are timed once per problem shape; otherwise the first one the device can run | no | `fit_info_["gpu"]["screen_tiles"]` |
| GPU nearest-centre assignment | -- | on the device for n·k·d ≥ 2²⁷ with a device present, else on the CPU core (the initial labels, the final assignment) | no | `fit_info_["phases"]` (`"init"` / `"final assignment"` rows and their device) |
| `engine` | `"auto"` | `"batched"` with more than one thread, else `"pointwise"`; the batched engine falls back to pointwise for the rest of an epoch when its threads get less than half their share of the work (a busy machine) | no | `fit_info_["engine"]`, `fit_info_["n_engine_fallbacks"]` |
| `hogwild_engine` | `"direct"` | `"auto"`: `"gemm"` if `n_clusters >= 32`, else `"direct"`; BLAS runs on one thread per worker during a gemm fit | no | `fit_info_["hogwild_engine"]` |
| ISA variant of the core | best available | the best compiled variant the CPU supports (x86-64: baseline, x86-64-v3, x86-64-v4); `HARTIGAN_ARCH` overrides it | no | `fit_info_["variant"]`, `show_config()` |
| `n_threads` | `None` | a threadpoolctl limit, else `HARTIGAN_NUM_THREADS`, else `OMP_NUM_THREADS`, else the usable CPUs (`joblib.cpu_count()`) | no | `fit_info_["n_threads"]`, `show_config()["default_threads"]` |
| thread wait policy | spin briefly, then sleep | `HARTIGAN_WAIT_POLICY`, else `OMP_WAIT_POLICY` (`passive` / `active`); `HARTIGAN_SPIN_ROUNDS` | no | `show_config()["wait_spin_rounds"]` |
| `n_init` | `"auto"` | 1 for `init="k-means++"` or explicit centres, else 10 | yes | `fit_info_["n_init"]`, `fit_info_["restarts"]` |
| `max_iter` | `"auto"` | 10 for `"hartigan-wong-r"` (R's default `iter.max`), else 300 | yes (where the search stops) | `fit_info_["max_iter"]` |
| `center` | `"auto"` | centring, except `"hartigan-wong-r"` and `"hartigan-wong-1979"` (raw coordinates, as R and the published program) | yes (rounding-level decisions; the R presets reproduce R only uncentred) | `fit_info_["center"]` |
| `order` | `None` | `"index"` for the `"hartigan-wong*"` algorithms, else `"reshuffle"` | yes | `fit_info_["order"]` |
| `finish` | `"auto"` | `"polish"` for `"hartigan-wong"`, `"certify"` otherwise; `"smartigan*"` always polishes | yes | `fit_info_["finish"]` |
| `tie_tol` | `"auto"` | 0 (no margin beyond the rigorous rounding bound); ignored by `"hartigan-wong-r"` / `"hartigan-wong-1979"` | yes | `fit_info_["tie_tol"]` |
| `patience` | `None` | hogwild: the paper's rule `ceil(1/p²)` for `batch_fraction` p > 0.33, else 10 | with `finish="polish"`, `tol > 0` or `stall_fraction > 0`; otherwise run time only | `fit_info_["patience"]` (`None` for other algorithms) |
| hogwild batch size | from `batch_fraction=0.75` | `B = min(ceil(p·n), n − k)`, n = samples with positive weight | yes | `fit_info_["batch_size"]` (`None` for other algorithms) |
| k-means++ local trials | -- | `2 + int(log k)` | yes | -- (a fixed function of k) |
| `random_state` | `None` | `None`: 128 bits drawn from NumPy's global `RandomState` | yes | `fit_info_["random_state"]` (see "Reproducing an unseeded fit") |
| Hartigan-Wong switches | preset | fixed per preset (step cap, tie margin, cycle detection, ...) | yes | `fit_info_["hartigan_wong"]` |
| empty-cluster refill | -- | an initial cluster left empty receives a point (deterministic rule, seeded tie-breaks) | yes | `fit_info_["n_refilled"]` |
| exact resumption | -- | an exact check that finds an improving transfer (rounding-level gains, algorithms that promise a fixed point) applies it and resumes the exact search | yes (that is the guarantee) | `fit_info_["n_exact_checked"]`; after a resumption `fit_info_["n_exact_rounds"]`, `["n_exact_moves"]`; `fit_info_["phases"]` |
| final assignment step | -- | after a stop away from a verified fixed point, as in scikit-learn | yes | `fit_info_["n_relabelled"]` |
| exact check of relabelled `labels_` | -- | in fixed chunks of 2¹⁶ samples, the relabelled samples first, then the rest in index order; it stops after the first chunk with a violation (`hartigan_stable_` is then `False`).  The classification runs on the backend if it offers `hartigan_classify` (GPU: n·k·d ≥ 2²⁷ with a device), else on the CPU core; the chunks and counts are the same.  If the backend's classification fails, a `RuntimeWarning` says so and the CPU core classifies for the rest of the fit (`fit_info_["backend_classify_error"]`: the warning, else `None`) | no (only how much of the check runs: `"n_violations"` is a lower bound when `"complete"` is `False`; `hartigan_violations(X, labels_)` gives every violation) | `fit_info_["final_check"]` (`"by"`: `"cpu"` or the backend's device, `"n_undecided"`, `"n_violations"`, `"complete"`) |

## What runs on the GPU and what on the CPU

With `backend="cuda"` (`hartigan-gpu`), the GPU runs the hogwild search
and, for large problems, the nearest-centre assignments.  The rest runs on
the CPU:

| part of the fit | where |
|---|---|
| input validation, centring (column means) | CPU |
| backend selection (`"auto"`: may import PyTorch and initialise CUDA) | CPU |
| initialisation: k-means++ / random rows / a callable `init`, empty-cluster refill | CPU (compiled core) |
| the nearest-centre assignment of the initial centres | GPU for n·k·d ≥ 2²⁷, else CPU |
| hogwild passes and certificate checks | GPU (each pass's random draws come from the CPU core, on CPU threads, ahead of time) |
| exact polish (`finish="polish"`, `stall_fraction`) | GPU; **CPU** for `placement="streamed"` |
| `k == 1` or `k == n` | CPU |
| final exact check (`hartigan_stable_`) when the GPU did not certify the result (e.g. a `max_iter` stop) and the final assignment changed labels: a rigorous classification, walked in chunks of 2¹⁶ samples (the relabelled ones first) up to the first chunk with a violation, the few samples it cannot decide settled in exact rational arithmetic | the classification on the GPU for n·k·d ≥ 2²⁷ (every sample at once, the CPU core's codes bit for bit), else on the CPU (chunk by chunk); the exact settling on the **CPU** (`fit_info_["final_check"]["by"]`; `fit_info_["phases"]`, `"exact check"`) |
| exact resumption after an improving transfer is found there | **CPU** (the exact sequential search) |
| relocation rounds (`relocate=True`) | CPU; the resumed hogwild search on the GPU |
| returned moments (`cluster_centers_`, `inertia_`) | CPU (compensated sums over the original `X`) |
| final assignment step (stop away from a fixed point), labels of zero-weight samples | the assignment on the GPU (large problems), the tie checks on the CPU |
| `predict`, `transform`, `score` | **always the CPU** (compiled core), whatever the backend of the fit |

`fit_info_["phases"]` reports, for the selected restart, the wall time of
each part and where it ran, so a GPU fit shows how long its CPU parts took.

## Environment variables

| variable | effect | read |
|---|---|---|
| `HARTIGAN_ARCH` | `baseline`, `x86_64_v3` or `x86_64_v4`: the instruction-set variant of the compiled core (falls back to the best available) | at import |
| `HARTIGAN_NUM_THREADS` | default thread count (a positive integer) | at every fit |
| `OMP_NUM_THREADS` | default thread count if `HARTIGAN_NUM_THREADS` is not set (first entry, capped by the usable CPUs) | at every fit |
| `HARTIGAN_WAIT_POLICY` | `passive` (waiting threads sleep at once) or `active` (spin longer) | at import |
| `OMP_WAIT_POLICY` | the same, if `HARTIGAN_WAIT_POLICY` is not set | at import |
| `HARTIGAN_SPIN_ROUNDS` | spin rounds before a waiting thread sleeps (0 to 65536; tuning and benchmarks) | at import |

None of them changes a result.  `hartigan.show_config()` prints (and
returns) the selected variant, the available variants, the CPU features,
the threading layer, the default thread count, the wait policy and these
variables as seen by the process, and the registered backends in the
order `backend="auto"` asks them (`show_config()["backends"]`; entry
points that failed to load: `show_config()["backend_load_errors"]`).  With
`hartigan-gpu` installed, its line names the `hartigan-gpu`, PyTorch,
Triton and CUDA versions, the CUDA devices with their compute capability,
and what `backend="auto"` would decide for a large reference problem:

```text
            backends: cuda (priority 10, interface 1): hartigan-gpu 0.1.0a1, torch 2.11.0+cpu, triton None, cuda None; devices: none; backend='auto' for algorithm='hogwild', float32, n=1e6, d=128, k=1024: n*k*d = 1.3e11 >= min_work 8.6e9, but no CUDA device is available (torch.cuda.is_available() is False)
                      cpu (priority 0, interface 1)
```

`show_config()` imports PyTorch only when `hartigan-gpu` is installed (to
ask it for its versions and devices); it runs no fit.

## How to check after a fit

```python
from sklearn.datasets import make_blobs

from hartigan import HartiganKMeans

X, _ = make_blobs(10_000, n_features=16, centers=20, random_state=0)
km = HartiganKMeans(20, algorithm="hogwild", backend="auto", random_state=0).fit(X)

print(km.fit_info_["summary"])  # one line for people (format may change)
km.backend_  # the backend that ran
km.fit_info_["backend_choice"]  # requested, ran, reason, considered
km.fit_info_["phases"]  # wall time by part and device
km.fit_info_["versions"]  # hartigan, numpy, scipy, scikit-learn, ...
km.fit_info_.get("gpu")  # GPU fits: device, kernels, precision, versions
```

With `hartigan-gpu` installed, this problem is below the GPU backend's
`min_work`, and the summary says so:

```text
hogwild on cpu (x86_64_v4, direct engine, 8 threads; backend='auto' passed over cuda: n*k*d = 3.2e6 < min_work 8.6e9); 2 passes, certified, verified fixed point
```

`fit_info_["backend_choice"]` holds the same as data:

```python
{
    "requested": "auto",
    "ran": "cpu",
    "reason": "auto: the highest-priority backend that accepts the problem "
    "(passed over: cuda: n*k*d = 3.2e6 < min_work 8.6e9)",
    "considered": [
        {"name": "cuda", "priority": 10, "supports": True, "prefers": False,
         "note": "n*k*d = 3.2e6 < min_work 8.6e9"},
        {"name": "cpu", "priority": 0, "supports": True, "prefers": None,
         "note": "accepts this problem"},
    ],
}  # fmt: skip
```

Other notes of the GPU backend: `"n*k*d = 1.3e13 >= min_work 8.6e9, but
PyTorch is not installed"`, `"..., but no CUDA device is available"`,
`"runs algorithm='hogwild' only, not 'sequential'"`.  Without
`hartigan-gpu` the CPU is the only backend and the summary just says
`backend='auto'`.  A GPU fit reads like

```text
hogwild on cuda (NVIDIA A100-SXM4-80GB; triton kernels, bf16 screen, resident float32 rows); 143 passes, certified, verified fixed point; CPU phases: exact check 91.2 s, init 2.1 s, moments 0.41 s (+3 more, 0.2 s)
```

`fit_info_["phases"]` is a list of dicts `{"phase", "device", "time_s",
"calls"}`: one per part and device, in the order the parts first ran, with
the number of calls.  `device` `"cpu"` is the compiled CPU core; a GPU fit
names its device (`"cuda"`).  The list covers the fit's `"centring"` and
`"backend selection"` and every part of the selected restart: `"init"`,
`"search"`, `"exact check"`, `"exact resumption"`, `"relocation"`,
`"relocation search"`, `"polish"` (the CPU polish of streamed GPU fits),
`"moments"` and `"final assignment"`.  The other restarts of `n_init` are
not included.  For the example above:

```python
[
    {"phase": "centring", "device": "cpu", "time_s": 0.0077, "calls": 1},
    {"phase": "backend selection", "device": "cpu", "time_s": 0.0043, "calls": 1},
    {"phase": "init", "device": "cpu", "time_s": 0.0086, "calls": 1},
    {"phase": "search", "device": "cpu", "time_s": 0.0048, "calls": 1},
    {"phase": "exact check", "device": "cpu", "time_s": 0.0021, "calls": 1},
    {"phase": "moments", "device": "cpu", "time_s": 0.00087, "calls": 1},
]
```

`verbose=1` prints the backend choice at the start of `fit`.  Every fit
also logs to `logging.getLogger("hartigan")`: an INFO record of the
backend choice and a DEBUG record of the resolved options (`n_init`,
`n_threads`, `order`, `engine`, `hogwild_engine`, `finish`, `variant`,
`center`, `tie_tol`, `patience`, `batch_size`) and the root seed.  They are
silent unless the application configures logging:

```python
import logging

logging.basicConfig(level=logging.INFO)  # DEBUG: also the resolved options
```

```text
INFO:hartigan:HartiganKMeans(algorithm='hogwild'): backend 'cpu' (auto: the highest-priority backend that accepts the problem (passed over: cuda: n*k*d = 3.2e6 < min_work 8.6e9))
```

The records carry the data too: `record.backend_choice` (as in
`fit_info_["backend_choice"]`) and `record.resolved_options`.

**For a pipeline that must use the GPU, name `backend="cuda"`**: it fails
loudly (an error without `hartigan-gpu`, PyTorch or a CUDA device).
`backend="auto"` is a convenience that may silently use the CPU; with it,
check `km.backend_` or `fit_info_["backend_choice"]` after the fit.

## Reproducing an unseeded fit

With `random_state=None` the fit draws its seed from NumPy's global
`RandomState` and records it in `fit_info_["random_state"]` (the root
`numpy.random.SeedSequence`: `entropy`, `spawn_key` and `pool_size`).  The
same data and parameters with that seed give the same result (also for a
`SeedSequence` or `Generator` passed as `random_state`):

```python
km = HartiganKMeans(20, n_init=5, init="random").fit(X)
seed = np.random.SeedSequence(**km.fit_info_["random_state"])
again = HartiganKMeans(20, n_init=5, init="random", random_state=seed).fit(X)
assert (again.labels_ == km.labels_).all()
```

## Reproducibility checklist

* **Set `random_state`** (an integer), or record `fit_info_["random_state"]`
  of an unseeded fit (above).
* **Within one version of `hartigan`** the same data and parameters give
  the same `labels_`, `cluster_centers_`, `inertia_` and `n_iter_`, bit for
  bit, whatever the machine, the number of threads, the instruction-set
  variant and the backend (tested on Linux; other systems are expected to
  agree: [Design](design.md), section 4).
* **Pin the versions** for results that must not move:
  `fit_info_["versions"]` lists those of the fit.  Across versions of
  `hartigan`, the changelog lists every change that alters a result under
  "Changes that affect results" (`tests/test_golden_results.py` holds the
  results of fixed problems, so none changes unnoticed).
* **Keep the record**: store `fit_info_["summary"]` (or the whole
  `fit_info_`) with the results.
* **Name the backend** a pipeline relies on (`backend="cpu"`, the default,
  or `backend="cuda"`) rather than `"auto"`.

## Saving and loading models

* **pickle and joblib** work (`pickle.dump(km, f)`, `joblib.dump(km,
  path)`): the loaded model predicts identically, and refitting it (with
  an integer `random_state`) gives the same result.
* **A model fitted on the GPU loads and predicts on a machine without
  PyTorch or a GPU**: `fit_info_` (including `fit_info_["gpu"]`) holds only
  plain Python and NumPy values, and `predict`, `transform` and `score` run
  on the CPU.
* **Refitting needs the backend.**  A loaded model keeps its parameters,
  including `backend="cuda"`: `fit` then raises "unknown backend" without
  `hartigan-gpu`, an `ImportError` (saying what to install) without PyTorch
  and a `RuntimeError` without a CUDA device.  `km.set_params(backend="cpu")`
  refits on the CPU with the identical result.
* **Versions.**  A pickled `HartiganKMeans` records the `hartigan` version
  that saved it.  Loading it with another version emits a
  `hartigan.HartiganVersionWarning` naming both versions: the fitted
  attributes may not match the new code.  Refitting with the installed
  version is the safe route.  (scikit-learn's own version warning covers
  only scikit-learn's estimators.)  The tests keep a model pickled by each
  release and check that later releases load it, warn, and predict from
  its saved centres.
* **A callable `init`** is stored by reference: it must be importable when
  the model is loaded (a module-level function, not a lambda or a local
  function, which cannot be pickled at all).
* **Only load pickles you trust**: unpickling can run arbitrary code (this
  holds for every pickled Python object, and for joblib files).
* **Size.**  A fitted model holds `labels_` (4 bytes per training sample,
  int32) and the `fit_info_` histories (a few values per iteration).
  `predict`, `transform` and `score` need only `cluster_centers_`; if the
  training labels are not needed, `del km.labels_` before saving keeps the
  file small.

**A portable route without pickle.**  The centres are the whole model for
prediction; save them with the parameters and the versions as plain data:

```python
import json

import numpy as np

np.save("centres.npy", km.cluster_centers_)
with open("model.json", "w") as f:
    record = {"params": km.get_params(), "versions": km.fit_info_["versions"]}
    json.dump(record, f, default=repr)  # repr: an init array or a Generator
```

Prediction from the saved centres in plain NumPy is the nearest centre,
the lowest index on ties, with the distances computed in float64 from the
differences `x - c` (in chunks of rows, to bound the memory):

```python
C = np.load("centres.npy").astype(np.float64)
step = max(1, 2**22 // C.size)  # rows per chunk: about 32 MB of differences
labels = np.concatenate(
    [
        ((np.asarray(X[i : i + step], dtype=np.float64)[:, None, :] - C) ** 2)
        .sum(axis=2)
        .argmin(axis=1)
        for i in range(0, len(X), step)
    ]
)
```

This matches `km.predict(X)` except where two centres are equally near to
the last bit (`predict` sums the squares in its own fixed order).  The
shortcut `|x|² - 2 x·c + |c|²` (one matrix product) is faster but less
accurate: it can pick another centre for points almost equally near two
centres, more often for data far from the origin.
