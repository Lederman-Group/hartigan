# Contributing

```bash
pip install --no-build-isolation -Cbuild-dir=build/dev -e ".[dev]"   # editable dev install
pytest -q                     # full suite (add -m "not slow" to skip the 1e6-point tests)
HYPOTHESIS_PROFILE=thorough pytest tests/test_properties.py
ruff check . && ruff format --check . && mypy
python benchmarks/run_benchmarks.py --suite small
mkdocs serve
```

Every change to an algorithm must keep `tests/test_reference_crosscheck.py`
green: the compiled engines must reproduce `hartigan.reference` decision for
decision. Determinism across thread counts and ISA variants is part of the
contract (`tests/test_invariance.py`).  A change that alters a result
(`labels_`, `cluster_centers_`, `inertia_`, `n_iter_` for a fixed
`random_state`) fails `tests/test_golden_results.py`; if it is deliberate,
regenerate the file (`python tests/data/make_golden_results.py --update`)
and add an entry under "Changes that affect results" in `CHANGELOG.md`.
