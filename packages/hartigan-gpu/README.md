# hartigan-gpu

A CUDA backend for [`hartigan`](https://github.com/lederman-group/hartigan/blob/main/packages/hartigan/README.md):
`HartiganKMeans(algorithm="hogwild")` (Hogwild Hartigan, Pfeffer et al.
2026, arXiv:2612.24756, [code](https://github.com/AdarPfeffer/hogwild-hartigan-k-means-clustering)) on a GPU, with **the CPU backend's decisions**: for
the same `random_state` the same mini-batches, the same transfers in every
pass and the same final partition, centroids and inertia, bit for bit
(tested against the CPU backend on hundreds of seeded random problems).
Linux only for now.

```python
from hartigan import HartiganKMeans

km = HartiganKMeans(1024, algorithm="hogwild", backend="cuda", random_state=0).fit(X)
km.fit_info_["gpu"]  # device, compute capability, kernels, precision, storage, versions, ...
km.fit_info_["phases"]  # which parts ran on the GPU and which on the CPU, and how long
```

Installed, the package registers the backend `"cuda"` (entry point
`hartigan.backends`); it runs only when selected.  Pass `backend="cuda"`, or
the opt-in `backend="auto"` for a size rule: the GPU for
`algorithm="hogwild"` when a CUDA device is present and `n_samples *
n_clusters * n_features >= 2**33` (`min_work`), else the CPU, without a
warning: `fit_info_["backend_choice"]` says why.  `hartigan`'s default,
`backend="cpu"`, never uses the GPU.  What runs on the GPU and what on the
CPU (the initialisation, `predict`, ...), and saving GPU-fitted models: [What runs where, and how to check](https://github.com/lederman-group/hartigan/blob/main/packages/hartigan/docs/what-runs-where.md).

## Install

Linux only for now (Triton is Linux-only, and the pure-PyTorch kernels have
not been tested on other systems).

| command | what it installs | where `HartiganKMeans` can run |
|---|---|---|
| `pip install --pre hartigan` | `hartigan`, `hartigan-wong`, NumPy, SciPy, scikit-learn, joblib, threadpoolctl | CPU |
| `pip install --pre hartigan-gpu` | the above plus the `hartigan-gpu` plug-in (small, pure Python). **Not** PyTorch or Triton | GPU if PyTorch ≥ 2.6 is already installed (Triton ≥ 3.2 for the fast kernels; PyTorch's Linux wheels bring it, without it slower PyTorch kernels run); without PyTorch, CPU only: `backend="cuda"` raises an error saying what to install |
| `pip install --pre "hartigan-gpu[cuda]"` | the above plus PyTorch ≥ 2.6 and Triton ≥ 3.2 from PyPI, if they are missing or older (PyPI's Linux build of PyTorch with its CUDA libraries, several GB) | GPU |
| `pip install --pre "hartigan[cuda]"` | exactly the same as `"hartigan-gpu[cuda]"` | GPU |

PyTorch is not a plain dependency of `hartigan-gpu` because PyTorch is built
per CUDA version: pip would otherwise replace a PyTorch installed for your
CUDA setup with PyPI's default build.  Recommended: install PyTorch for your
CUDA version from [pytorch.org](https://pytorch.org), then
`pip install --pre hartigan-gpu`.  The `[cuda]` extra is a shortcut for a
machine without PyTorch.  The GPU backend is Linux only for now, and it runs
only when selected: `backend="cuda"`, or the opt-in `backend="auto"` (the
GPU for large problems only); the default `backend="cpu"` never uses it.

Requirements: PyTorch ≥
2.6 and Triton ≥ 3.2 (floors only: no decision depends on their versions;
tested with PyTorch 2.11 and Triton 3.6), `hartigan` 0.1 (backend interface 1).

Without PyTorch the package still installs and is discovered; `backend="auto"`
then runs on the CPU and `backend="cuda"` explains what is missing.  Importing
`hartigan` or `hartigan_gpu` never imports PyTorch.

## How

* **Exact mixed precision.** A pass decides a mini-batch against the frozen
  pass-start centroids.  A low-precision screen (bfloat16 / TF32 / float32
  tensor-core GEMM, fused with the threshold test in a Triton kernel) keeps,
  for every point, every cluster that could change its decision -- with a
  rigorous bound on the screen's rounding error -- and the CPU core's exact
  float64 transfer test is evaluated on those candidates.  The precision
  only changes how many candidates are checked, never a decision.
* **Same arithmetic as the CPU core.** Distances, double-double cluster
  sums, error radii and cost bounds are the core's float64 operations in the
  core's order (Triton kernels compiled without FMA contraction); the pass
  draws come from the core itself.
* **Memory.** Rows are stored in the input's format (float32 or float64), or
  in an explicit narrower one checked on every value (`storage="uint8"` for
  SIFT-like float32 descriptors: 1 byte per coordinate), resident on the
  device or streamed from host memory in chunks when they do not fit.  The
  storage never changes results, only memory and speed; the format used is
  reported in `fit_info_["gpu"]`.  10⁸ points with d = 128 take 12.8 GB as
  uint8 (`storage="uint8"`).
* **Polish.** The exact sequential polish (`finish="polish"`, the
  stagnation exit) runs on the device (on the CPU backend for streamed
  data); the exact resumption and `k == 1` / `k == n` run on the CPU backend
  from the same partition.

## Options

`hartigan_gpu.CUDABackend(name="cuda", device="cuda", storage=None,
precision="auto", placement="auto", kernels="auto", min_work=2**33)`; register a configured
instance under its own name:

```python
from hartigan.backends import register_backend
from hartigan_gpu import CUDABackend

register_backend(CUDABackend(name="cuda-streamed", placement="streamed"))
HartiganKMeans(4096, algorithm="hogwild", backend="cuda-streamed").fit(X)
```

| option | values |
|---|---|
| `storage` | `None` (the input's format), `"uint8"`, `"float16"`, `"bfloat16"`, `"float32"`, `"float64"` (every value checked; an error if one would change) |
| `precision` | `"auto"` (bf16 for d ≤ 256, tf32 for d ≤ 2048, else fp32), `"bf16"`, `"tf32"`, `"fp32"` -- identical decisions, different speed |
| `placement` | `"auto"` (streamed if the rows take more than half the free device memory), `"resident"`, `"streamed"` |
| `kernels` | `"auto"` (Triton on CUDA devices of compute capability ≥ 8.0 when installed, else PyTorch), `"triton"`, `"torch"` (pure PyTorch, slower) |
| `device` | a torch device; `"cpu"` runs the same code on PyTorch's CPU backend (testing) |

For large problems the Triton screen's tile configuration is chosen by
timing a few fixed candidates once per problem shape, otherwise it is the
first candidate the device can run (GPUs with less shared memory than an
A100, such as the L40S or RTX cards, cannot run every candidate); this changes
speed only, never a result, and is reported in `fit_info_["gpu"]["screen_tiles"]`.

Sample weights are supported.  Precision of the result: float32 input gives
float32 centres, as on the CPU.

## Tests

```bash
pytest packages/hartigan-gpu/tests                 # CPU (PyTorch CPU; GPU tests skipped)
pytest -m gpu packages/hartigan-gpu/tests          # on a CUDA machine
pytest --pyargs hartigan_testkit.tests --hk-impl 'hartigan_gpu.*'   # conformance suite
```

See [`DESIGN.md`](https://github.com/lederman-group/hartigan/blob/main/packages/hartigan-gpu/DESIGN.md) for the error bound
and the memory layout, and [`PROVENANCE.md`](https://github.com/lederman-group/hartigan/blob/main/packages/hartigan-gpu/PROVENANCE.md)
for origins.  How `hogwild` differs from the paper:
[References and deviations](https://github.com/lederman-group/hartigan/blob/main/packages/hartigan/docs/conventions.md).
Citing: see the repository's [Citing](https://github.com/lederman-group/hartigan/blob/main/README.md#citing) section.

Most of the code, tests and documentation in this repository were written by
AI coding assistants (Anthropic's Claude), working under the direction of the
Lederman group. Correctness is established by the test suites (bit-exact
comparison with R's kmeans, independent reference implementations,
exact-arithmetic fixed-point checks, differential and property-based tests),
not by the provenance of the code.

MIT.
