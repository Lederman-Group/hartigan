# hartigan

**Exact Hartigan-type k-means with a scikit-learn compatible API.**

`hartigan` implements Hartigan's single-point-transfer k-means and its
variants in a multithreaded compiled core written in Cython and C (BLAS
only in an optional screen of `hogwild`):

| `algorithm=` | what it is | ends at a verified Hartigan fixed point (with `tol=0`, the default)? | threads |
|---|---|:---:|:---:|
| `"sequential"` (default) | Hartigan's method: one point at a time, each transfer that lowers the SSE (best target), until no single transfer lowers it | yes | yes (batched engine with ≥ 2 threads) |
| `"hartigan-wong"` | Hartigan & Wong (1979): optimal-transfer + quick-transfer stages with live sets, made safe against rounding (rigorous transfer test, step cap, cycle detection, exact finish) | yes | no |
| `"hartigan-wong-r"` | Hartigan & Wong exactly as R's `kmeans(algorithm="Hartigan-Wong")`: from the same initial centres and `iter.max` (`max_iter` defaults to R's 10 for this preset), R's labels, centres, `iter`, `ifault`, warnings and errors bit for bit – for interoperability | not guaranteed (`hartigan_stable_` reports it exactly) | no |
| `"hartigan-wong-1979"` | the published 1979 algorithm (binary64) – for reference/research; can cycle on near-duplicate points (a safety limit stops it) | not guaranteed (`hartigan_stable_` reports it exactly) | no |
| `"hogwild"` | Hogwild Hartigan (Pfeffer et al. 2026): a random fraction of the points is evaluated in parallel against frozen centroids and moved simultaneously, one hold-out per cluster; the paper's certificate loop at the end | yes (`finish="certify"` or `"polish"`) | yes |
| `"smartigan"` | Smartigan (Clément & Steinerberger 2026): relaxed acceptance `f(t) = 3/2 − t/(2N)` with random sweeps | **not guaranteed** | no |
| `"smartigan*"` | Smartigan followed by an exact sequential polish | yes | partly |

Every algorithm follows a published reference; how the package differs from
each (centring, float64 decisions with rigorous rounding bounds, the
returned moments, exact certification and polish, stop rules) is listed in
one table: [References, deviations and numerical conventions](https://github.com/lederman-group/hartigan/blob/main/packages/hartigan/docs/conventions.md).

Hartigan's fixed points are a subset of Lloyd's (Telgarsky & Vattani 2010):
every Hartigan fixed point is a Lloyd fixed point, but not vice versa.  From
the same start Hartigan often ends at a lower SSE than Lloyd, but not
always: both are local searches and can end in different local optima.  In
the high-dimensional, high-noise regime Hartigan recovers clusters where
Lloyd provably fails (Lederman et al. 2026).

New to Hartigan's method?  [Hartigan's method in 30 lines](https://github.com/lederman-group/hartigan/blob/main/packages/hartigan/docs/plain-hartigan.md)
shows it in plain NumPy, where that simple version goes wrong, and what
this package adds.

## Installation

```bash
pip install hartigan                  # includes hartigan-wong
pip install "hartigan[cuda]"          # plus the CUDA backend hartigan-gpu (Linux only)
```

Wheels are built for Linux, macOS and Windows; continuous integration tests
Linux (x86-64, arm64), macOS (arm64, x86-64) and Windows (x86-64).  From a checkout (needs a C compiler):
`pip install ./packages/hartigan-wong ./packages/hartigan`.

Runtime dependencies: `numpy`, `scipy`, `scikit-learn`, `joblib`,
`threadpoolctl` and `hartigan-wong` (the clean-room Hartigan–Wong engine, a
sibling package).  Python ≥ 3.10.
The declared versions are floors only: no decision depends on the version of
a library.  Tested: Python 3.10–3.14, NumPy 1.23–2.5, scikit-learn 1.4–1.10.
Build requirements (handled by pip): meson-python, Cython ≥ 3.0.8, NumPy ≥ 2.0.

| command | what it installs | where `HartiganKMeans` can run |
|---|---|---|
| `pip install hartigan` | `hartigan`, `hartigan-wong`, NumPy, SciPy, scikit-learn, joblib, threadpoolctl | CPU |
| `pip install hartigan-gpu` | the above plus the `hartigan-gpu` plug-in (small, pure Python). **Not** PyTorch or Triton | GPU if PyTorch ≥ 2.6 is already installed (Triton ≥ 3.2 for the fast kernels; PyTorch's Linux wheels bring it, without it slower PyTorch kernels run); without PyTorch, CPU only: `backend="cuda"` raises an error saying what to install |
| `pip install "hartigan-gpu[cuda]"` | the above plus PyTorch ≥ 2.6 and Triton ≥ 3.2 from PyPI, if they are missing or older (PyPI's Linux build of PyTorch with its CUDA libraries, several GB) | GPU |
| `pip install "hartigan[cuda]"` | exactly the same as `"hartigan-gpu[cuda]"` | GPU |

PyTorch is not a plain dependency of `hartigan-gpu` because PyTorch is built
per CUDA version: pip would otherwise replace a PyTorch installed for your
CUDA setup with PyPI's default build.  Recommended: install PyTorch for your
CUDA version from [pytorch.org](https://pytorch.org), then
`pip install hartigan-gpu`.  The `[cuda]` extra is a shortcut for a
machine without PyTorch.  The GPU backend is Linux only for now, and it runs
only when selected: `backend="cuda"`, or the opt-in `backend="auto"` (the
GPU for large problems only); the default `backend="cpu"` never uses it.

See the
[`hartigan-gpu` README](https://github.com/lederman-group/hartigan/blob/main/packages/hartigan-gpu/README.md).

## Quick start

```python
import numpy as np
from hartigan import HartiganKMeans

X = np.random.default_rng(0).normal(size=(10_000, 32))
km = HartiganKMeans(n_clusters=20, random_state=0).fit(X)

km.labels_, km.cluster_centers_, km.inertia_, km.n_iter_
km.converged_  # stopping rule met (not the max_iter budget)
km.hartigan_stable_  # verified exactly: no single-point transfer lowers the SSE
km.predict(X[:5])
km.transform(X[:5])
km.score(X)
```

It is a regular scikit-learn estimator (`clone`, `get_params`, pipelines,
grid search, pickling, `check_estimator`), supports `sample_weight`,
float32/float64 input, and a functional API:

```python
from hartigan import hartigan_kmeans, kmeans_plusplus, is_hartigan_stable

centers, labels, inertia = hartigan_kmeans(X, 20, algorithm="hartigan-wong", random_state=0)
seeds, idx = kmeans_plusplus(X, 20, random_state=0)  # greedy k-means++
assert is_hartigan_stable(X, labels)  # exact check
assert is_hartigan_stable(X, labels, exact=True)  # independent pure-Python exact check
```

## Which algorithm when

| situation | use |
|---|---|
| general use | `"sequential"` (default) from k-means++ |
| reproduce R's `kmeans(algorithm="Hartigan-Wong")` | `"hartigan-wong-r"` with R's initial centres ([Matching R's `kmeans`](#matching-rs-kmeans)) |
| classic Hartigan–Wong on one core, ending at a verified fixed point | `"hartigan-wong"` |
| the published 1979 algorithm (reference/research) | `"hartigan-wong-1979"` |
| large n·k on a multicore CPU or a GPU | `"hogwild"` (`batch_fraction` 0.75–0.9); for large k·d also `hogwild_engine="gemm"` |
| high-dimensional, weakly separated clusters (where Lloyd fails) | any exact variant; `init="random_partition"` or k-means++, `n_init > 1` |
| seeding errors (two centres in one cluster) | add `relocate=True` |
| a relaxed acceptance rule that can leave poor local optima early on | `"smartigan*"` |
| a certificate for a given partition | `hartigan.hartigan_violations(X, labels)` |

The algorithms make different decisions and generally end in different
local optima; none is best on every data set.

## Matching R's `kmeans`

`algorithm="hartigan-wong-r"` returns what R's `kmeans(x, centers,
iter.max, algorithm = "Hartigan-Wong")` returns (the labels, centres,
`withinss`, `iter`, `ifault`, warnings and errors, bit for bit) when both
start from the same centres and stop at the same iteration limit.  The
algorithm itself has no random part; randomness enters only through the
starting centres.

* **Starting centres.**  `kmeans(x, 3)` lets R pick 3 random rows with R's
  random generator (`set.seed`).  This package has its own generator, so
  `HartiganKMeans(3, algorithm="hartigan-wong-r")` starts from other rows
  and usually ends elsewhere.  Pass the centres explicitly.
* **Iteration limit.**  `max_iter="auto"`, the default, is 10 for
  `"hartigan-wong-r"`: R's default `iter.max`, so a run that stops at R's
  limit (`ifault` 2, "did not converge in 10 iterations") stops at the same
  point.  If the R call sets `iter.max`, pass the same `max_iter`.  The
  other algorithms default to 300 (`fit_info_["max_iter"]` records the
  value used).
* **Data.**  The same float64 values on both sides; float32 input is
  converted to float64 exactly, as R's `as.double` does.

To reproduce a seeded R run, draw the rows that `kmeans(x, 3)` would draw,
and give them to both:

```r
set.seed(1)
C0 <- x[sample.int(nrow(x), 3), , drop = FALSE]  # the rows kmeans(x, 3) starts from
fit <- kmeans(x, C0, algorithm = "Hartigan-Wong")  # iter.max = 10
```

```python
km = HartiganKMeans(3, algorithm="hartigan-wong-r", init=C0, n_init=1).fit(X)  # max_iter: 10
# km.labels_ == fit$cluster - 1, km.cluster_centers_ == fit$centers (bit for bit),
# km.fit_info_["iter"] == fit$iter, km.fit_info_["ifault"] == fit$ifault
```

The recipe is for one start (`nstart = 1`, R's default).
`tests/test_docs.py` runs it against R when `Rscript` is installed
(`$HK_RSCRIPT`), including a run that stops at R's limit.

With several starts (`n_init > 1`), the Hartigan–Wong algorithms keep the
start with the smallest `tot.withinss`, as R does with `nstart > 1`, and
sum it as R's `sum()` does: in the C `long double` of the build.  That
type differs between platforms ([hartigan-wong README, "Platforms"](https://github.com/lederman-group/hartigan/blob/main/packages/hartigan-wong/README.md#platforms)):
where it differs from R's (our Windows wheels, built with MSVC, against
R's 80-bit MinGW builds), the last bit of `tot.withinss`, and with it the
choice between starts of (nearly) equal SSE, can differ from R's.

## Visiting order, randomness, precision

**Order.** `order="reshuffle"` (default) visits the points in a fresh random
permutation every epoch; `"permutation"` reuses one random permutation;
`"index"` uses the data order (the papers' pseudocode; the default for the
`hartigan-wong*` algorithms only, and their published choice).  For `hogwild` the
mini-batches are always uniformly random; `order` only affects
`finish="polish"`.

**Randomness.** `random_state` is the only source of randomness.  It seeds a
`numpy.random.SeedSequence` whose independent child streams serve each
restart and purpose, so changing one option never changes another's draws,
and results never depend on `n_threads`.

**Precision.** Every distance, sum, decision and the inertia is float64; a
transfer is made only if it lowers the *exact* SSE for certain (rigorous
bound on the rounding error of the computed gain), so rounding noise cannot
cause cycles.  The search runs on centred coordinates by default, but
`cluster_centers_`, `inertia_` and `hartigan_stable_` are computed from the
original data and the final labels (except for the R / 1979 presets, which
return the program's own values).  float32 input is used as stored and
gives a bit-identical partition to the same values in float64.  Details:
[numerical conventions](https://github.com/lederman-group/hartigan/blob/main/packages/hartigan/docs/conventions.md#numerical-conventions).

## Guarantees

* **Exact fixed points.** With `tol=0` (default), `"sequential"`,
  `"hartigan-wong"`, `"hogwild"` and `"smartigan*"` end at a Hartigan fixed
  point *verified in exact rational arithmetic* (`hartigan_stable_`), unless
  `max_iter` runs out: the engines classify every point with a rigorous
  rounding-error bound, the rare points it cannot decide (exact ties,
  rounding-level gains) are decided exactly, and an exactly improving
  transfer found there is applied and the search resumed (DESIGN.md §3.2).
  For every algorithm, `hartigan_stable_` is the exact answer for the
  returned `labels_` (for `"hartigan-wong-r"`: whether R's result is a fixed
  point; the search's own certificate is `fit_info_["search_stable"]`).
  With `tol > 0` the run may stop earlier (`hartigan_stable_` then says
  whether it happens to be a fixed point).  Limit: with differences
  between coordinates, or weights times coordinates, smaller than about
  1e-150 but not zero, the check can in rare cases misjudge a transfer
  (miss an improving one, or report one that does not improve); rescale
  such data by a power of two.
* **Identical decisions across engines.** The two engines of
  `"sequential"` (`engine="batched"` / `"pointwise"`) and all accelerations
  (live sets, Hamerly-type bounds, batched certificates, early abandoning)
  only skip work whose outcome is provably the same, so decisions are
  bit-identical to full evaluation.  The tests cross-check every algorithm
  against slow pure-Python reference implementations (`hartigan.reference`).
* **Termination.** Every accepted transfer lowers the exact SSE, so no
  partition repeats; `max_iter` is one budget for all phases, including the
  finishing sweeps (`n_iter_ ≤ max_iter`).  Hitting it sets
  `converged_=False` and emits a `ConvergenceWarning` (unless the partition
  reached at that moment is a verified fixed point).  Stop rules:
  [table](https://github.com/lederman-group/hartigan/blob/main/packages/hartigan/docs/conventions.md#stop-rules).  (`"hartigan-wong-r"` and
  `"hartigan-wong-1979"` keep the published strict tests on purpose; see the
  [developer guide](https://github.com/lederman-group/hartigan/blob/main/packages/hartigan/docs/developer.md).)
* **Determinism.** Given `random_state`, results are bit-identical for any
  `n_threads` and across the compiled ISA variants (baseline, AVX2,
  AVX-512); the core is checked with ThreadSanitizer.
* **No empty clusters.** Empty clusters at initialisation (e.g. duplicate
  rows chosen as seeds, duplicate explicit centres) are refilled
  deterministically; afterwards clusters cannot become empty.
* **scikit-learn conventions.** `labels_ == predict(X)`: after a stop at a
  point that is not a verified fixed point, a final assignment step is
  applied as in scikit-learn (`fit_info_["n_relabelled"]`).  Exceptions are
  documented in the docstring (rounding-level ties; the R-reproducing preset).

## Performance

`benchmarks/run_benchmarks.py` compares the algorithms with scikit-learn's
`KMeans` from the same k-means++ centres (quality and time); results and
protocol: [`benchmarks/RESULTS.md`](https://github.com/lederman-group/hartigan/blob/main/packages/hartigan/benchmarks/RESULTS.md).

### Hogwild engines

`hogwild_engine` chooses how `algorithm="hogwild"` evaluates the points of
its passes on the CPU; both engines make identical decisions (same labels,
iterations and returned values), only speed differs.

* `"direct"` (default) computes the distances it needs directly, skipping
  points with live sets and distance bounds.
* `"gemm"` screens the points those skips cannot settle in blocks with one
  BLAS matrix product (SciPy's BLAS, float32, then float64 where needed) and
  computes directly only the distances that a rigorous bound on the
  product's rounding error cannot exclude.
* `"auto"` takes `"gemm"` iff `n_clusters >= 32`, a fixed rule on the
  shape of the problem (not on timings).

Time of a hogwild fit (8 threads, one 8-CPU node, from the same random
partition; `batch_fraction=0.75`, `max_iter=300`; identical results in
every run):

| data | n | d | k | `"direct"` | `"gemm"` | speed-up |
|---|---:|---:|---:|---:|---:|---:|
| mixture (Lederman et al.), median of 3 | 200 | 4604 | 10 | 0.033 s | 0.076 s | 0.43 |
| mixture, median of 3 | 1000 | 4000 | 20 | 0.082 s | 0.087 s | 0.94 |
| letter | 20000 | 16 | 16 | 0.032 s | 0.028 s | 1.15 |
| covtype | 581012 | 54 | 64 | 7.4 s | 4.5 s | 1.6 |
| mixture, median of 5 | 5000 | 4000 | 100 | 2.5 s | 0.76 s | 3.3 |
| mixture, σ² = 150 | 10000 | 20000 | 100 | 173 s | 34 s | 5.1 |
| MNIST | 60000 | 780 | 100 | 18.8 s | 2.6 s | 7.3 |
| SIFT, 10⁵ rows | 100000 | 128 | 1000 | 79 s | 7.4 s | 10.6 |
| NYTimes, 10⁵ rows | 100000 | 256 | 1000 | 252 s | 22 s | 11.6 |
| mixture, σ² = 300 | 100000 | 50000 | 100 | 2458 s | 417 s | 5.9 |
| SIFT (300 passes) | 1000000 | 128 | 16384 | 11495 s | 1814 s | 6.3 |

With 32 or more clusters `"gemm"` was faster in every measured case but
one (d = 2: 0.96); with 16 or fewer clusters it was up to 1.2× slower, and
up to 2.5× on problems of a few milliseconds.

`fit_info_["hogwild_engine"]` reports the engine that ran.  BLAS runs on
one thread in each of the `n_threads` workers (threadpoolctl), so the
thread count means the same for both engines; while a gemm fit runs, BLAS
is single-threaded process-wide (as in scikit-learn's `KMeans`).
threadpoolctl cannot limit Apple's Accelerate (SciPy's BLAS on macOS),
which may add threads of its own there: a matter of speed only, since no
decision depends on the screen's values.  Design
and error bound:
[DESIGN.md §2.5, §3.3](https://github.com/lederman-group/hartigan/blob/main/packages/hartigan/DESIGN.md#25-hogwild--hogwild-hartigan-pfeffer-et-al-2026).

### Threads

`hartigan` runs its parallel work on its own thread pool (pthreads / Win32
threads; **no OpenMP runtime** is linked or loaded). Set the number of
threads with `n_threads=`; `n_threads=-1` means all usable CPUs. The default
(`n_threads=None`) is the first of:

1. a limit set with threadpoolctl, e.g. `threadpool_limits(1)` or
   `threadpool_limits(1, user_api="openmp")`. hartigan registers a
   threadpoolctl controller (`user_api="openmp"`, `internal_api="hartigan"`)
   when the installed threadpoolctl has `threadpoolctl.register` (3.2 or
   later). With an older threadpoolctl, `threadpool_limits` does not affect
   hartigan;
2. `HARTIGAN_NUM_THREADS`;
3. `OMP_NUM_THREADS`, its first entry;
4. the CPUs the process may use: `joblib.cpu_count()` (the affinity mask, a
   Linux cgroup CPU quota and `LOKY_MAX_CPU_COUNT`).

Values from 1 and 3 are capped by the usable CPUs, as in scikit-learn's
`_openmp_effective_n_threads`. Results never depend on the thread count.

The threadpoolctl limit belongs to the Python thread that sets it, as
OpenMP's thread limit does: `threadpool_limits` in one thread does not
affect fits in other threads, and a new thread starts without a limit. A
fit fixes its thread count when it starts, so a limit set during a fit
applies from the next fit. A fit started from inside another fit (in its
progress callback) runs on one thread.

The worker threads are created on first use and then kept for later fits,
up to the number of usable CPUs: workers beyond that (left by a fit with
more threads than CPUs, or by concurrent fits in several Python threads,
which each get their own workers) are stopped when their fit's parallel
phase ends. `hartigan._hk_threads.trim()` stops all idle workers (for
example before `os.fork()`). Idle workers sleep in the operating system
(futex, `os_sync_wait_on_address` / `__ulock_wait`, or `WaitOnAddress`) and
use no CPU.

A waiting thread first spins briefly (16 rounds of 32 `pause`
instructions, a few microseconds), then yields, then sleeps. The default
suits dedicated and shared machines alike. `HARTIGAN_WAIT_POLICY` (else
`OMP_WAIT_POLICY`) set to `passive` makes it sleep at once (no spinning;
for many processes on few CPUs), `active` makes it spin 16 times longer
(more CPU time, rarely faster); `HARTIGAN_SPIN_ROUNDS=<n>` (0-65536) sets
the spin rounds directly. They are read at import.

Fork is safe. A child process forked after a multi-threaded fit, also after
scikit-learn's OpenMP `KMeans` in the parent, starts with an empty pool and
creates its own workers when it needs them. Python 3.12 and later warn
(`DeprecationWarning`) when forking a process that has threads, and that
includes the idle workers. Use the `forkserver` or `spawn` start method, or
call `hartigan._hk_threads.trim()` before forking.

`hartigan.show_config()` prints the selected ISA variant (override with
`HARTIGAN_ARCH=baseline|x86_64_v3|x86_64_v4`), the threading layer, the
default thread count and the registered backends (with `hartigan-gpu`: the
PyTorch, Triton and CUDA versions and the CUDA devices).

## Extending: backends

The compute engine is pluggable (`hartigan.backends`). The default
`backend="cpu"` always runs on the compiled CPU core, whatever else is
installed. A separate distribution such as `hartigan-gpu`
(`algorithm="hogwild"` on CUDA GPUs) registers a backend through the
`hartigan.backends` entry-point group; it runs when named,
`HartiganKMeans(backend="cuda")`.

`backend="auto"` is an opt-in: it runs on the CPU unless a registered
backend supports the problem and does not decline it (the highest priority
wins). With `hartigan-gpu` installed, `algorithm="hogwild"` on
float32/float64 data then runs on the GPU when a CUDA device is available
and n · k · d ≥ 2³³ (n: samples with positive weight). The results are
identical on every backend, bit for bit; only speed, memory and the
`fit_info_["gpu"]` diagnostics differ. `backend_` reports the backend that
ran, `fit_info_["backend_choice"]` why. See
[DESIGN.md](https://github.com/lederman-group/hartigan/blob/main/packages/hartigan/DESIGN.md#5-extension-point-backends).

## What runs where

Machine-dependent choices (the backend, the GPU's kernels and precision,
the CPU engine, the instruction-set variant, the number of threads) never
change a result, only speed.  A fitted model records what ran:
`fit_info_["summary"]` in one line, `fit_info_["backend_choice"]` (which
backend ran and why: `backend="auto"` falls back to the CPU without a
warning), `fit_info_["phases"]` (where each part ran and how long it took:
parts of a GPU fit, such as the initialisation, run on the CPU) and
`fit_info_["versions"]`.  `predict`, `transform` and `score` always run on
the CPU.  A pickled model records its `hartigan` version and warns when
another version loads it.  Every automatic choice, how to check a fit and
how to save models: [What runs where, and how to check](https://github.com/lederman-group/hartigan/blob/main/packages/hartigan/docs/what-runs-where.md).

## References

* J. A. Hartigan, *Clustering Algorithms*, Wiley, 1975.
* J. A. Hartigan and M. A. Wong, Algorithm AS 136: A K-Means Clustering
  Algorithm, *Journal of the Royal Statistical Society, Series C (Applied
  Statistics)* 28(1):100–108, 1979.
* M. Telgarsky and A. Vattani, Hartigan's method: k-means clustering
  without Voronoi, *AISTATS* 2010.
* A. Pfeffer, D. Silva-Sánchez, Z. Chen and R. R. Lederman, Hogwild
  Hartigan k-means Clustering, [arXiv:2612.24756](https://arxiv.org/abs/2612.24756), 2026; code:
  https://github.com/AdarPfeffer/hogwild-hartigan-k-means-clustering.
* F. Clément and S. Steinerberger, An effective variant of the Hartigan
  k-means algorithm, [arXiv:2604.21798](https://arxiv.org/abs/2604.21798), 2026 (Smartigan).
* E. Raff and M. Slawinski, A Batched Hartigan's k-Means Clustering,
  *NeurIPS* 2026, [arXiv:2611.01207](https://arxiv.org/abs/2611.01207) (the idea behind the
  `batched` engine).
* R. R. Lederman, D. Silva-Sánchez, Z. Chen, G. Mordant, A. Balanov and
  T. Bendory, The Catastrophic Failure of the k-Means Algorithm in High
  Dimensions, and How Hartigan's Algorithm Avoids It, *ICML* 2026,
  [arXiv:2602.09936](https://arxiv.org/abs/2602.09936); code:
  https://github.com/lederman-group/Catastrophic_Failure_KMeans.
* G. Hamerly, Making k-means even faster, *SDM* 2010 (bounds).
* N. Slonim, E. Aharoni and K. Crammer, Hartigan's K-Means Versus Lloyd's
  K-Means – Is It Time for a Change?, *IJCAI* 2013.

## Citing

If you use this software, please cite it (the repository's
[`CITATION.cff`](https://github.com/lederman-group/hartigan/blob/main/CITATION.cff);
GitHub's "Cite this repository"), and also the paper of each algorithm you
use:

| Algorithm | Cite |
|---|---|
| any | the software: R. R. Lederman, *hartigan: a reference collection of Hartigan k-means algorithms for Python*, 2026, https://github.com/lederman-group/hartigan |
| high-dimensional motivation | R. R. Lederman, D. Silva-Sánchez, Z. Chen, G. Mordant, A. Balanov and T. Bendory, *The Catastrophic Failure of the k-Means Algorithm in High Dimensions, and How Hartigan's Algorithm Avoids It*, ICML 2026, arXiv:2602.09936 ([arXiv](https://arxiv.org/abs/2602.09936)) |
| `hogwild` (CPU and `hartigan-gpu`) | A. Pfeffer, D. Silva-Sánchez, Z. Chen and R. R. Lederman, *Hogwild Hartigan k-means Clustering*, 2026, arXiv:2612.24756 ([arXiv](https://arxiv.org/abs/2612.24756)) |
| `hartigan-wong*` | J. A. Hartigan and M. A. Wong, *Algorithm AS 136: A K-Means Clustering Algorithm*, Journal of the Royal Statistical Society, Series C (Applied Statistics) 28(1):100–108, 1979; for `hartigan-wong-r` also R Core Team, *R: A Language and Environment for Statistical Computing*, R Foundation for Statistical Computing, Vienna, Austria |
| `smartigan`, `smartigan*` | F. Clément and S. Steinerberger, *An effective variant of the Hartigan k-means algorithm*, 2026, arXiv:2604.21798 ([arXiv](https://arxiv.org/abs/2604.21798)) |
| batched engine (`engine="batched"`) | E. Raff and M. Slawinski, *A Batched Hartigan's k-Means Clustering*, NeurIPS 2026, arXiv:2611.01207 ([arXiv](https://arxiv.org/abs/2611.01207)) |
| Hartigan's method (`sequential`) | J. A. Hartigan, *Clustering Algorithms*, Wiley, 1975; M. Telgarsky and A. Vattani, *Hartigan's method: k-means clustering without Voronoi*, AISTATS 2010 |

BibTeX for the software and the two papers of the group:

```bibtex
@software{hartigan,
  author = {Lederman, Roy R.},
  title  = {hartigan: a reference collection of Hartigan k-means algorithms for Python},
  year   = {2026},
  url    = {https://github.com/lederman-group/hartigan}
}
@inproceedings{lederman2026catastrophic,
  author    = {Lederman, Roy R. and Silva-S{\'a}nchez, David and Chen, Ziling and Mordant, Gilles and Balanov, Amnon and Bendory, Tamir},
  title     = {The Catastrophic Failure of the k-Means Algorithm in High Dimensions, and How {H}artigan's Algorithm Avoids It},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  year      = {2026},
  url       = {https://arxiv.org/abs/2602.09936}
}
@article{pfeffer2026hogwild,
  author  = {Pfeffer, Adar and Silva-S{\'a}nchez, David and Chen, Ziling and Lederman, Roy R.},
  title   = {Hogwild {H}artigan k-means Clustering},
  journal = {arXiv preprint arXiv:2612.24756},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.24756}
}
```

## Related software

* [Hogwild Hartigan code](https://github.com/AdarPfeffer/hogwild-hartigan-k-means-clustering) (A. Pfeffer): the
  implementations of the Hogwild Hartigan paper (arXiv:2612.24756),
  including a JAX version for GPUs.  `algorithm="hogwild"` (and
  `hartigan-gpu`) implement the paper's algorithm; the differences are
  listed in [References and deviations](https://github.com/lederman-group/hartigan/blob/main/packages/hartigan/docs/conventions.md).
* [`hartigan-kmeans`](https://pypi.org/project/hartigan-kmeans/) (IBM, PyPI):
  Hartigan's method in the formulation of Slonim, Aharoni and Crammer
  (IJCAI 2013), with sparse input.  For the squared Euclidean distance their
  method is Hartigan (1975) with a random visiting order, i.e. this
  package's `algorithm="sequential"` (`order="reshuffle"`); their other
  Bregman divergences and sparse input are not supported here.
* R's [`stats::kmeans`](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/kmeans.html)
  (Hartigan–Wong, Lloyd/Forgy, MacQueen); `"hartigan-wong-r"` reproduces its
  Hartigan–Wong results from the same starting centres
  ([Matching R's `kmeans`](#matching-rs-kmeans)).
* scikit-learn's
  [`KMeans`](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html)
  (Lloyd, Elkan); `HartiganKMeans` follows its estimator API.
* [faiss](https://github.com/facebookresearch/faiss) (`faiss.Kmeans`):
  Lloyd's algorithm on CPUs and GPUs for very large data.

## Provenance

Most of the code, tests and documentation in this repository were written by
AI coding assistants (Anthropic's Claude), working under the direction of the
Lederman group. Correctness is established by the test suites (bit-exact
comparison with R's kmeans, independent reference implementations,
exact-arithmetic fixed-point checks, differential and property-based tests),
not by the provenance of the code.

The Hartigan–Wong presets are a clean-room implementation, see
[`specs/CLEAN_ROOM.md`](https://github.com/lederman-group/hartigan/blob/main/specs/CLEAN_ROOM.md).  Provenance of every file:
[PROVENANCE.md](https://github.com/lederman-group/hartigan/blob/main/packages/hartigan/PROVENANCE.md).

## License

MIT. See [LICENSE](https://github.com/lederman-group/hartigan/blob/main/packages/hartigan/LICENSE).
