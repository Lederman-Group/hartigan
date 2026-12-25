# hartigan

A reference collection of Hartigan-type k-means algorithms for Python:
Hartigan's method (sequential), Hartigan–Wong (including presets that
reproduce R's `kmeans` bit for bit from the same starting centres and
iteration limit), Hogwild Hartigan on CPUs and GPUs, and Smartigan, with a
scikit-learn compatible API and the test suite that checks them against each
other.  Every algorithm follows a published reference; the differences are
listed in one table:
[References, deviations and numerical conventions](packages/hartigan/docs/conventions.md).

## Packages

| package | what it is |
|---|---|
| [`hartigan`](packages/hartigan/README.md) | scikit-learn compatible `HartiganKMeans` and a functional API: sequential Hartigan, Hartigan–Wong presets, hogwild, Smartigan; a multithreaded Cython/C core (no OpenMP, no BLAS) |
| [`hartigan-wong`](packages/hartigan-wong/README.md) | a small NumPy-only Hartigan–Wong (AS 136) engine that reproduces R's `kmeans(algorithm = "Hartigan-Wong")` bit for bit from given initial centres; a dependency of `hartigan` |
| [`hartigan-gpu`](packages/hartigan-gpu/README.md) | optional CUDA backend (PyTorch/Triton, Linux only) for `algorithm="hogwild"`, making the CPU engine's decisions on a GPU |
| [`hartigan-testkit`](packages/hartigan-testkit/README.md) | implementation-agnostic conformance tests (R fixtures, ported scikit-learn tests, properties, pathologies) as a pytest plugin |

## Install

The packages are alpha releases; `pip` needs `--pre`:

```bash
pip install --pre hartigan               # includes hartigan-wong
pip install --pre hartigan-wong          # only the Hartigan–Wong engine
```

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

Declared versions are floors only: no decision
depends on the version of a library.  Tested: Python 3.10–3.14, NumPy
1.23–2.5, scikit-learn 1.4–1.10; PyTorch ≥ 2.6 (tested with 2.11 and
Triton 3.6).

```python
from hartigan import HartiganKMeans

labels = HartiganKMeans(n_clusters=8, random_state=0).fit_predict(X)
```

Documentation: [`hartigan` user guide](packages/hartigan/docs/index.md), the
package READMEs above, and the [Hartigan–Wong
specification](specs/HARTIGAN_WONG_SPEC.md).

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
how to save models: [What runs where, and how to check](packages/hartigan/docs/what-runs-where.md).

## Citing

If you use this software, please cite it (the repository's
[`CITATION.cff`](https://github.com/lederman-group/hartigan/blob/main/CITATION.cff);
GitHub's "Cite this repository"), and also the paper of each algorithm you
use:

| Algorithm | Cite |
|---|---|
| any | the software: R. R. Lederman, *hartigan: a reference collection of Hartigan k-means algorithms for Python*, 2026, https://github.com/lederman-group/hartigan |
| `hogwild` (CPU and `hartigan-gpu`) | A. Pfeffer, D. Silva-Sánchez, Z. Chen and R. R. Lederman, *Hogwild Hartigan k-means Clustering*, 2026, arXiv:2612.24756 ([arXiv](https://arxiv.org/abs/2612.24756)) |
| `hartigan-wong*` | J. A. Hartigan and M. A. Wong, *Algorithm AS 136: A K-Means Clustering Algorithm*, Journal of the Royal Statistical Society, Series C (Applied Statistics) 28(1):100–108, 1979; for `hartigan-wong-r` also R Core Team, *R: A Language and Environment for Statistical Computing*, R Foundation for Statistical Computing, Vienna, Austria |
| `smartigan`, `smartigan*` | F. Clément and S. Steinerberger, *An effective variant of the Hartigan k-means algorithm*, 2026, arXiv:2604.21798 ([arXiv](https://arxiv.org/abs/2604.21798)) |
| batched engine (`engine="batched"`) | E. Raff and M. Slawinski, *A Batched Hartigan's k-Means Clustering*, NeurIPS 2026, arXiv:2611.01207 ([arXiv](https://arxiv.org/abs/2611.01207)) |
| Hartigan's method (`sequential`) | J. A. Hartigan, *Clustering Algorithms*, Wiley, 1975; M. Telgarsky and A. Vattani, *Hartigan's method: k-means clustering without Voronoi*, AISTATS 2010 |
| high-dimensional motivation | R. R. Lederman, D. Silva-Sánchez, Z. Chen, G. Mordant, A. Balanov and T. Bendory, *The Catastrophic Failure of the k-Means Algorithm in High Dimensions, and How Hartigan's Algorithm Avoids It*, ICML 2026, arXiv:2602.09936 ([arXiv](https://arxiv.org/abs/2602.09936)) |

BibTeX for the software and the two papers of the group:

```bibtex
@software{hartigan,
  author = {Lederman, Roy R.},
  title  = {hartigan: a reference collection of Hartigan k-means algorithms for Python},
  year   = {2026},
  url    = {https://github.com/lederman-group/hartigan}
}
@article{pfeffer2026hogwild,
  author  = {Pfeffer, Adar and Silva-S{\'a}nchez, David and Chen, Ziling and Lederman, Roy R.},
  title   = {Hogwild {H}artigan k-means Clustering},
  journal = {arXiv preprint arXiv:2612.24756},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.24756}
}
@inproceedings{lederman2026catastrophic,
  author    = {Lederman, Roy R. and Silva-S{\'a}nchez, David and Chen, Ziling and Mordant, Gilles and Balanov, Amnon and Bendory, Tamir},
  title     = {The Catastrophic Failure of the k-Means Algorithm in High Dimensions, and How {H}artigan's Algorithm Avoids It},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  year      = {2026},
  url       = {https://arxiv.org/abs/2602.09936}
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
  Hartigan–Wong results from the same starting centres (see "Matching R's
  `kmeans`" in the `hartigan` README).
* scikit-learn's
  [`KMeans`](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html)
  (Lloyd, Elkan); `HartiganKMeans` follows its estimator API.
* [faiss](https://github.com/facebookresearch/faiss) (`faiss.Kmeans`):
  Lloyd's algorithm on CPUs and GPUs for very large data.

## Development

Building needs a C compiler; `hartigan` and `hartigan-wong` use
meson-python and Cython.

```bash
python -m venv .venv && . .venv/bin/activate
pip install meson-python meson ninja Cython numpy
pip install --no-build-isolation -e packages/hartigan-wong -e packages/hartigan
pip install -e packages/hartigan-testkit pytest hypothesis scipy threadpoolctl ruff
pip install -e "packages/hartigan-gpu[test]"        # optional; add [cuda] on a GPU machine
```

Editable meson-python installs rebuild on import.  Builds and some tests
write large temporary files: point `TMPDIR` at a disk with a few GB free if
`/tmp` is small.

Testing:

```bash
pytest packages/hartigan/tests                                  # one package's tests
pytest --pyargs hartigan_testkit.tests --hk-impl 'hartigan.*'   # shared conformance suite
tools/gate.sh "$TMPDIR/gate"                                    # every suite, with logs
ruff check . && ruff format --check .                           # one shared ruff.toml
```

The live comparisons with R need `Rscript` with `jsonlite` (on `PATH` or in
`$HK_RSCRIPT`) and are skipped otherwise.  The GPU tests (`pytest -m gpu`)
need a CUDA device.  Tests that compare with run-only builds of the
published AS 136 program (`$HK_ORACLE_DIR`) are skipped without them; those
builds are not distributed.

See [CONTRIBUTING.md](CONTRIBUTING.md) and [ROADMAP.md](ROADMAP.md).

## Repository layout

| path | content |
|---|---|
| `packages/` | the four packages |
| `specs/` | the Hartigan–Wong specification and the [clean-room statement](specs/CLEAN_ROOM.md) |
| `fixtures/` | outputs of R's `kmeans` and of the published AS 136 program used by the tests, and the scripts that produced them |
| `tools/` | the test gate |

## Provenance

Most of the code, tests and documentation in this repository were written by
AI coding assistants (Anthropic's Claude), working under the direction of the
Lederman group. Correctness is established by the test suites (bit-exact
comparison with R's kmeans, independent reference implementations,
exact-arithmetic fixed-point checks, differential and property-based tests),
not by the provenance of the code.  See the packages' `PROVENANCE.md`.

The Hartigan–Wong engines are a clean-room implementation, see
[`specs/CLEAN_ROOM.md`](specs/CLEAN_ROOM.md).

## License

All packages are MIT ([LICENSE](LICENSE)); `hartigan-testkit` also contains
tests ported from scikit-learn under its BSD-3-Clause notice.
