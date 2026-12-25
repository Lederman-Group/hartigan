# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0a1] - unreleased

First release (alpha).  Linux only.

### Added
- Backend `"cuda"` for `hartigan`'s `algorithm="hogwild"` (Hogwild Hartigan,
  Pfeffer et al. 2026), with the same decisions, and so the same results,
  as the CPU backend, also for tiny or subnormal values and weights, for
  weights near the float64 maximum, and for values whose squared distances
  overflow.
- It runs only when selected: `backend="cuda"`, or `hartigan`'s opt-in
  `backend="auto"` when a CUDA device is present and n · k · d ≥
  `min_work` = 2³³.  `hartigan`'s default `backend="cpu"` never uses it.
- Rows stored in the input's format, or in an explicit `uint8` / `float16` /
  `bfloat16` / `float32` / `float64` storage checked on every value;
  resident or streamed placement.
- bf16 / TF32 / fp32 screens with a rigorous error bound; Triton kernels
  (compute capability ≥ 8.0) with a pure-PyTorch fallback.
- `hartigan_classify`: the CPU core's classification of a partition, bit
  for bit, on the device (problems of n · k · d ≥ 2²⁷); `hartigan` uses it
  for the exact check of `labels_` when the final assignment changed them.
  The few undecided samples are settled on the CPU.
- A record of what ran: `fit_info_["gpu"]` (device, `compute_capability`,
  and the `versions` of hartigan-gpu, PyTorch, Triton and CUDA) as plain
  Python values, so a GPU-fitted model loads and predicts without PyTorch;
  `fit_info_["phases"]` shows which parts ran on the GPU and which on the
  CPU; `explain_preference` says why `backend="auto"` takes the backend or
  not; `describe()` reports the versions and devices to
  `hartigan.show_config()`.
- `hartigan-testkit` adapters `hartigan_gpu.hogwild` and
  `hartigan_gpu.hogwild_polish`.
- Implements `hartigan`'s backend interface 1 (`interface_version = 1`;
  requires `hartigan>=0.1.0a1,<0.2`), including hogwild's `tol` rule and the
  opt-in `stall_fraction`.  The `cuda` extra requires `torch>=2.6`, the
  oldest PyTorch whose wheels pin a Triton ≥ 3.2.
