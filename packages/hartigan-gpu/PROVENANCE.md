# Provenance of `hartigan-gpu`

MIT (see `LICENSE`).  No third-party code is copied.

## Authorship

Most of the code, tests and documentation in this repository were written by
AI coding assistants (Anthropic's Claude), working under the direction of the
Lederman group. Correctness is established by the test suites (bit-exact
comparison with R's kmeans, independent reference implementations,
exact-arithmetic fixed-point checks, differential and property-based tests),
not by the provenance of the code.

| file(s) | origin |
|---|---|
| `src/hartigan_gpu/_decide.py` (screen + exact test) | ours: the exact test transcribes the CPU core's `transfer_test` / `decide_exact` (`hartigan`, same project); the screen and its error bound are ours |
| `src/hartigan_gpu/_triton.py` | ours: the exact kernels and the fused screen (tiling, register hit compaction) |
| `src/hartigan_gpu/_state.py`, `_ops.py` | ours: transcriptions of the core's `St` (sums, error model, cost bounds), `HKC_SQDIST_BODY`, `hkc_csum_*`, `compute_sse` |
| `src/hartigan_gpu/_hogwild.py` | ours: the pass loop of the core's `hogwild` |
| `src/hartigan_gpu/_data.py`, `_backend.py`, `__init__.py`, `_testkit_adapters.py`, tests | ours |

## Algorithm

`hogwild` is the Hogwild Hartigan algorithm of A. Pfeffer, D. Silva-Sánchez,
Z. Chen and R. R. Lederman (*Hogwild Hartigan k-means Clustering*,
arXiv:2612.24756, 2026): per pass one random member of every cluster is
held out, a random fraction of the other points is evaluated against
frozen centroids and moved simultaneously, and a full exact check certifies
the final partition.  We follow the algorithm as described in the
`hartigan` documentation (`DESIGN.md` §2.5 there; every deviation from the
paper: `docs/conventions.md` there); **no code of the authors' release
(MIT-licensed) is used** in this package.

Other sources of ideas (no code): Hartigan & Wong (1979) and Telgarsky &
Vattani (2010) for Hartigan's transfer test; Fasi, Higham, Mikaitis &
Pranesh, *Numerical behavior of NVIDIA tensor cores*, PeerJ Comput. Sci. 7,
e330 (2021), for the accumulation model of tensor cores used in the error
bound; Knuth's Algorithm S (selection sampling) as implemented in the CPU
core.
