# hartigan-gpu: design

The backend runs `algorithm="hogwild"` of `hartigan` (DESIGN.md §2.5 there;
Hogwild Hartigan, Pfeffer et al., arXiv:2612.24756)
on a CUDA device and makes **the CPU core's decisions**: same draws, same
transfers, same states, bit for bit.  It runs when selected:
`HartiganKMeans(backend="cuda")`, or the opt-in `backend="auto"` (`prefers`:
a CUDA device and n · k · d ≥ `min_work` = 2³³); `hartigan`'s default
`backend="cpu"` never uses it.  This file explains why the decisions are the
same and how memory scales.

## 1. Modules

| module | role |
|---|---|
| `_backend.py` | `CUDABackend` (the `hartigan.backends` object): `supports` / `prefers` / `run`; no PyTorch import before a run |
| `_hogwild.py` | the pass loop of the core's `hogwild`; certificate; CPU phases; result |
| `_state.py` | the core's `St` on the device: double-double sums, weights, counts, centroids, error model, cost bounds |
| `_decide.py` | bulk transfer decisions: exact quantities, low-precision screen with its error bound, exact test on the candidates; `classify`; `classify_rows` (the backend's `hartigan_classify`) |
| `_data.py` | rows in the input's or an explicit, fully checked storage format; resident or streamed chunks |
| `_ops.py` | exact kernels in PyTorch (reference and fallback) and the dense screen |
| `_triton.py` | the same kernels in Triton, the fused screen and the fused decisions |
| `_assign.py` | nearest centres (initial labels, final assignment), bit-identical to the core's `assign_nearest` |
| `_testkit_adapters.py` | `hartigan_gpu.hogwild`, `hartigan_gpu.hogwild_polish` |

## 2. Same decisions as the CPU core

A hogwild pass of the core (`_hogwild_body`) is: draw the held-out members
and the batch; decide every batch point against the frozen pass-start state
(`decide_exact` semantics); apply the transfers in index order
(`st_move_sums`, then `st_refresh` of the touched clusters); recompute the
state when the moves since the last recomputation reach `n/64`; count quiet
and stagnating passes; certify with `classify`.  The backend reproduces each
step exactly:

* **Draws.** The core exports `hogwild_ranks(key, pas, cnt)` (held-out
  ranks and the number of outputs of the pass stream they used),
  `hogwild_mask(key, pas, used, left, B)` (the batch bit mask after them)
  and `hogwild_schedule`.  The ranks use one output per non-empty cluster
  unless a bounded draw is rejected (probability ~ cnt / 2^64), so the masks
  of the coming passes are drawn ahead on CPU threads with that assumption
  and checked against `used` when the counts are known (drawn again
  otherwise).  Ranks and mask are mapped to indices on the device (stable
  sort of the labels; `idx = p + #{held h_j : h_j - j <= p}`).
* **Arithmetic.** Every float64 value that enters a decision is computed by
  the core's operations in the core's order: squared distances
  (`HKC_SQDIST_BODY`: 16 lanes per chunk of 128 coordinates, fixed fold),
  cluster sums (TwoSum per cluster in event order), centroids, the error
  model (`st_init_scales`, `st_set_bounds`), factors and cost bounds.  PyTorch
  eager operations are single IEEE operations; the Triton kernels are
  compiled with `enable_fp_fusion=False` (no FMA contraction) and are tested
  bit-identical to the PyTorch versions; the PyTorch versions are tested
  against the core (`pairwise_sqdist`, `hartigan_classify`).
* **Decisions.** The core's `transfer_test` loops over the clusters with
  early abandoning; it returns the *allowed* cluster (`cost_hi < thr`) of
  smallest computed cost `fac_j D_j`, lowest index on ties, and otherwise
  stays (undecided iff some evaluated cluster has `cost_lo < SH`).  Only
  finite comparisons decide (hartigan DESIGN.md 3.1(d)): no transfer is
  allowed against an infinite `thr`, and a cluster is excluded only by `D`
  reaching a finite abandoning bound or by `cost_lo >= SH` with `D` and
  `SH` finite; an overflowed or NaN value leaves the point undecided.  Abandoned
  clusters can neither win nor make the point undecided (the abandoning
  bounds are sound and an abandoned partial sum is below the full sum), so
  the vectorised rule -- argmin over allowed candidates, `D < abandon bound`
  applied as in the core -- is the same function.  It is evaluated on a
  candidate set that contains every cluster that can be allowed (passes) or
  can matter at all (classification), found by the screen of §3.
* **State updates.** Transfers of a pass are applied per cluster in index
  order (a segmented TwoSum scan; data chunks in index order), counts and
  weights updated, every non-empty cluster refreshed (untouched ones get
  their own values again); recomputation from the labels is the same scan
  over all points.
* **One synchronisation per pass.** With the Triton kernels a block of
  points is decided by one kernel (`k <= 32`: every cluster evaluated
  exactly, the own distance in the same sweep, no screen) or by three
  (prologue: own distance, factors, thresholds and screen operands; the
  screen; the exact test of the candidates, every cluster for rows whose
  screen overflowed).  The transfer events are sorted on the device and
  cut into per-cluster segments by `searchsorted`, the batch indices come
  from a prefix sum of the mask, the screen's maxima stay device scalars:
  the host waits once per pass, for the counts (next draws) and the number
  of moves.  The kernels use IEEE float64 `/` and `sqrt` and no FMA
  contraction (tested).
* **Polish.** `finish="polish"` and the stagnation exit run the core's
  exact epochs (`exact_epochs`) on the device: the coming visits of the
  epoch are decided as a block against the current state, the first
  transfer is applied (`st_move` + the two centroids) and the visits after
  it are decided again (blocks of 256 visits after a transfer, doubling).
  The SSE is the core's running value; the recomputation, `tol` and
  fixed-point (bitwise unchanged recomputation) rules are the core's.
  Streamed data polishes on the CPU backend.
* **CPU phases.** `k == 1` / `k == n` and the exact resumption of
  `hartigan._kmeans` (`algorithm="sequential"`) run on the CPU backend from
  the same labels.

## 3. The screen and its error bound

For a point `x` (float64 coordinates as in the core) and cluster `j` let
`psi_j = W_j / (W_j + w_ref)` (`w_ref = 1`, or the largest weight) and
`c_j = psi_j ||x - C_j||^2`.  A cluster can only be allowed if
`psi_j D_j < T = thr / w`, and only make a point undecided if
`psi_j D_j < T_und = ((sqrt((SH + 4 lam) / (w (1 - rf_max))) + rho_max sqrt(psi_max) + 2^-535) / g_lo)^2 + psi_max tiny`
with `lam = 2^-1074` (relative slacks of 2^-40 / 2^-30 cover the rounding
of these formulas; `4 lam` and `2^-535` the absolute terms of the core's
cost bounds, hartigan's DESIGN.md 3.1, and the square root of a quotient
that underflowed, `sqrt(Q + eta) >= sqrt(Q) - sqrt(|eta|)` with
`|eta| <= 2^-1075`).  With weights, a factor near its absolute error
`(2 + w) lam` is not within the relative bounds this derivation uses: when
undecided points matter, rows with `min(w, 1) psi_min < 2^-1000` (`psi_min`
the smallest `psi_j` of a cluster with finite bounds) are evaluated against
every cluster.
With the core's own error model of `D` (`sqrt(D_real) <= sqrt(D + tiny) g_hi`),
every relevant cluster has `c_j <= T' = (T + tiny) g_hi^2`.

The screen evaluates `c^_j = x^ . W^_j + q psi_j + t_j` with
`W~_j = -2 psi_j C_j` rounded to the screen format (`W^_j`), the row rounded
likewise (`x^`), `q = ||x||^2`, `t_j = psi_j ||C_j||^2`, float32
accumulation of the product and float32 norm terms.  With `e = x^ - x` and
`F_j = W^_j - W~_j` (both measured),

    c^_j - c_j = e . W^_j + x . F_j + (accumulation) + (norm terms)

so `|c^_j - c_j| <= E`,

    E = (1 + 2^-20) [ |e| RW + |x| RF + gamma |x^| RW + 2^-20 (|x^| RW + q + T_max) ] + A,

`RW = max |W^_j|`, `RF = max |F_j|` (+ the float64 rounding of `W~`),
`T_max = max t_j`, `gamma = d u / (1 - d u)` with `u = 2^-22` for tensor
cores (bf16, TF32: products exact in float32, accumulation truncating
within blocks; Fasi et al. 2021) and `2^-24` for IEEE float32.  Every
cluster with `c^_j <= T' + E` is a candidate: a superset of the relevant
ones whatever the precision.  The dense fallback (float64 product of the
same rounded operands) is within the same bound.  The relative terms do not
cover underflow: a float32 product, partial sum or norm term below `2^-126`
is rounded to a subnormal (absolute error up to `2^-150`) or flushed to
zero (tensor cores may flush: up to `2^-126`).  The `d` products, their
partial sums and the norm terms of a screen value, the float32 operands `q`
and `t_j` and the float32 threshold are at most `8 (d + 4)` such
operations, so `A = (d + 4) 2^-123` bounds the absolute error they add,
and it keeps the float32 threshold in the normal range.  Without `A` the
relative terms cover underflow only while `|x^| RW + q + T_max` is above
about `2^-106 (d + 4)` (centred data of magnitude above about `1e-16`);
without `A`, needed clusters would be dropped for data below about `2e-22`
(`2^-72`).
A tensor core that flushes a subnormal *input* (an element of `x^` or
`W^_j` below `2^-126`) errs by `|x^_q| |W^_jq|` for that product, which is
not bounded by `2^-126` when the other factor is large.  The terms above
still cover it: summed over `q` the error is at most
`2^-126 sqrt(d) (RW + |x^|)`, and `RW <= 2 sqrt(T_max)` (`psi_j <= 1`), so
it is at most `2^-21 (T_max + q) + d 2^-230`, within the `2^-20` term and
`A`.
Clusters whose error
bounds are void (`rfi = inf`, weighted problems only) are never allowed
and make every point undecided (`SH >= 2^-1074` by the absolute term of the
core's upper cost bound, or NaN); they are handled by rule, and so is
`SH = inf` (also the removal factor inf of a point whose cluster's
`W_a - w` cancels).
A row with `thr = inf` (its removal factor or lower cost bound overflowed,
for instance with weights near the float64 maximum) allows nothing (the
core's `thr < inf`), so its `T` is 0 and only `T_und` counts.
Rows whose magnitudes could overflow float32 are evaluated against every
cluster, and so are rows whose float32 threshold is not finite (`T` or
`T_und` beyond the float32 range, NaN).  The column operands are padded to
a multiple of 128 columns (`W^ = 0`, `psi = 0`, `t = inf`); a padding
column passes the screen only at an infinite threshold, and only columns
`j < k` are ever candidates (the fused kernels mask the others).
`precision="auto"` (bf16 for d ≤ 256, TF32 for d ≤ 2048, else fp32) only
trades how many candidates the screen keeps against GEMM throughput; the
decisions do not depend on it.

The thresholds are those of the core's rigorous test, so the candidates
contain every cluster that the exact test could allow.

## 4. Memory

Per point: the row in its storage format (`d` bytes for uint8 data), the
label (4 B), the weight (8 B, weighted problems).  Per pass: the sort of the
labels (~20 B per point, transient), the batch indices (8 B per batch point),
and per decision block (≤ 1 GiB by default) the block's float64 rows and
screen operands.  Per cluster: `S`, `Slo`, `C` (3 × 8 d B) and the screen
operands.  10⁸ × 128 rows take 12.8 GB as uint8 (`storage="uint8"`) and
51 GB as float32; `benchmarks/bench.py` reports the measured peak of a run.
`placement="streamed"` keeps
the rows in pinned host memory (a copy in the storage format) and copies
chunks of ≤ 1 GiB, the next one while the current one is processed, every
pass reading all chunks once in index order: device memory is then
independent of `n` apart from the per-point label and sort.

## 5. Limitations

* The pass draws run on the CPU (`hogwild_mask`: Algorithm S over the
  non-held points, ~5 ns per point, drawn ahead on up to 8 threads); they
  are part of the identity with the CPU backend.
* The polish applies one transfer per round trip (a few hundred
  microseconds): an epoch with many transfers is latency-bound; streamed
  data polishes at CPU speed.
* `device="cpu"` runs the PyTorch code on the CPU for testing only.
* `kernels="auto"` uses Triton on devices of compute capability ≥ 8.0
  (bf16 / TF32 tensor cores); older devices (V100, T4) run the PyTorch
  kernels: same decisions, slower.
* The Triton screen's tile configuration (block sizes, warps, stages) is
  chosen by timing five fixed candidates on the first launch of a problem
  shape with m · k · d ≥ 2³¹ (padded sizes) and kept for that shape for the
  rest of the process; smaller launches use the first candidate the device
  can compile and run (on devices with less shared memory per block than an
  A100, such as the L40S and RTX cards, the first candidates do not fit; a
  candidate that does not fit fails before the kernel runs and is skipped,
  in the timing as well).  The choice depends on the device and its load but
  only changes speed: every candidate finds the same hits.  It is reported in
  `fit_info_["gpu"]["screen_tiles"]`.
