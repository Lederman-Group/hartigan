# Ported scikit-learn KMeans tests

Source: `sklearn/cluster/tests/test_k_means.py` of **scikit-learn 1.9.1**.  Ported code: `src/hartigan_testkit/tests/test_sklearn_ported.py`,
which carries scikit-learn's BSD-3 copyright notice; the license text is in
`LICENSES/scikit-learn-BSD-3-Clause.txt`.

All ported tests run against `adapter.make_estimator(**KMeans_params)` (a
scikit-learn compatible estimator).  Optional features are gated by
capabilities (`sparse`, `sample_weight`, `estimator_features`, ...), so an
adapter without e.g. sparse support *skips* (visible in the summary) instead
of failing.  `global_random_seed` follows scikit-learn's convention
(`$SKLEARN_TESTS_GLOBAL_RANDOM_SEED`: int, `a-b` or `all`; default 42).

Status legend: **ported** = same assertions; **adapted** = changed because
the expectation is Lloyd-specific or relies on private API (reason given;
marked `ADAPTED:` in the code); **n/a** = not applicable (reason given).

| # | original test | status | notes |
|---|---|---|---|
| 1 | `test_kmeans_results` | adapted | Same toy data/weights/expected labels, inertia, centres (the toy partition is also a Hartigan fixed point). Lloyd's `n_iter_ == 2` replaced by `1 <= n_iter_ <= 2` for sequential algorithms. Needs `sample_weight`. |
| 2 | `test_kmeans_relocated_clusters` | adapted | Empty initial cluster: expected result unchanged for `empty_init_cluster="repair"`; adapters that refuse (R-like) must raise `ValueError`. `n_iter_ == 3` (Lloyd-specific) dropped. |
| 3 | `test_relocate_empty_clusters` | n/a | Tests private helper `_relocate_empty_clusters_dense/sparse`. Behaviour covered by #2, #39 and `test_pathologies::test_empty_initial_cluster`. |
| 4 | `test_kmeans_elkan_results` | adapted (moved) | "Two engines of one algorithm give identical results" is `test_cross_impl.py::test_same_order_same_labels` (pairs of adapters in one `sequential_class`, e.g. `hartigan.sequential` / `hartigan.sequential_pointwise` / `reference.sequential`). |
| 5 | `test_kmeans_convergence` | ported | |
| 6 | `test_minibatch_update_consistency` | n/a | MiniBatchKMeans private `_mini_batch_step`. |
| 7 | `test_all_init` | ported | KMeans part; inits random / k-means++ / ndarray / callable gated by `estimator_features`; sparse variant gated by `sparse`. |
| 8 | `test_minibatch_kmeans_partial_fit_init` | n/a | MiniBatchKMeans `partial_fit`. |
| 9 | `test_kmeans_init_auto_with_initial_centroids` | n/a | Asserts the private attribute `_n_init`. (`n_init="auto"` follows scikit-learn: one run for k-means++ or explicit centres, else 10.) |
| 10 | `test_fortran_aligned_data` | ported | |
| 11 | `test_minibatch_kmeans_verbose` | n/a | MiniBatchKMeans. |
| 12 | `test_kmeans_verbose` | adapted | Message wording is implementation specific; asserts that per-iteration progress ("iteration") is printed. |
| 13 | `test_minibatch_kmeans_warning_init_size` | n/a | MiniBatchKMeans. |
| 14 | `test_warning_n_init_precomputed_centers` | ported | Same `RuntimeWarning` text required. |
| 15 | `test_minibatch_sensible_reassign` | n/a | MiniBatchKMeans. |
| 16 | `test_minibatch_reassign` | n/a | MiniBatchKMeans private `_mini_batch_step`. |
| 17 | `test_minibatch_with_many_reassignments` | n/a | MiniBatchKMeans. |
| 18 | `test_minibatch_kmeans_init_size` | n/a | MiniBatchKMeans. |
| 19 | `test_minibatch_declared_convergence` | n/a | MiniBatchKMeans. |
| 20 | `test_minibatch_iter_steps` | n/a | MiniBatchKMeans. |
| 21 | `test_kmeans_copyx` | ported | Feature `copy_x`. |
| 22 | `test_score_max_iter` | adapted | `s2 > s1` relaxed to `s2 >= s1`: an exact Hartigan run may already be at a fixed point after one iteration, and multi-phase engines (mini-batch passes + exact polish) finish regardless of `max_iter`. |
| 23 | `test_kmeans_predict` | adapted | scikit-learn ends every fit with an assignment step, so `labels_ == predict(X)` even when `max_iter` is hit.  Adapters declaring the capability `final_assignment` must satisfy it unconditionally; for the others (R's Hartigan-Wong returns the algorithm's partition) the assertion is restricted to converged fits (`converged_`), since a Hartigan partition is Lloyd-stable only at a fixed point. `global_dtype` fixture replaced by a float32/float64 parametrisation. |
| 24 | `test_dense_sparse` | ported | Gated by `sparse` + `sample_weight`. |
| 25 | `test_predict_dense_sparse` | ported | Gated by `sparse`. |
| 26 | `test_integer_input` | ported | KMeans part; feature `int_input_float64`. |
| 27 | `test_transform` | ported | |
| 28 | `test_fit_transform` | ported | |
| 29 | `test_n_init` | ported (strengthened) | The original never updates `previous_inertia` (so it only checks `inertia_ <= inf`); the port updates it, checking that more restarts never hurt with a fixed `random_state` (relative slack 1e-9 for summation-order rounding). |
| 30 | `test_k_means_function` | adapted | Functional APIs are implementation specific; the same assertions are applied to `estimator.fit` (which `k_means` wraps). |
| 31 | `test_float_precision` | ported | The ATLAS-detection `skipif` was dropped (no BLAS in the tested paths). Needs `float32_preserved`. `transform` comparison only if the estimator has `transform`. |
| 32 | `test_centers_not_mutated` | ported | |
| 33 | `test_kmeans_init_fitted_centers` | adapted | only for adapters with `restart_is_fixed_point` (Smartigan's relaxed schedule may leave a converged solution) |
| 34 | `test_kmeans_warns_less_centers_than_unique_points` | adapted | Lloyd can end with an empty cluster and warns "Number of distinct clusters (3) found smaller than n_clusters (4)". Hartigan methods never empty a cluster: with k = n = 4 the duplicated point occupies two clusters; exact adapters must return 4 non-empty clusters and inertia 0. |
| 35 | `test_weighted_vs_repeated` | n/a | Not a property of Hartigan's method: a sample of weight w moves as one unit, w repeated samples can be split between clusters, so the local search (and its fixed points) differ. (scikit-learn's own `check_sample_weight_equivalence` is xfailed for `HartiganKMeans` for the same reason.) |
| 36 | `test_unit_weights_vs_no_weights` | ported | Dense part (sparse part needs `sparse`). Also as property test `test_unit_weights_equal_no_weights`. |
| 37 | `test_scaled_weights` | ported | Dense part; gated by `sample_weight`. |
| 38 | `test_kmeans_elkan_iter_attribute` | adapted | Renamed `test_kmeans_iter_attribute`; applies to any algorithm whose `n_iter` never exceeds `max_iter` (capability `n_iter_le_max_iter`). |
| 39 | `test_kmeans_empty_cluster_relocated` | ported | Gated by `sample_weight` and `empty_init_cluster="repair"`. |
| 40 | `test_result_equal_in_diff_n_threads` | adapted | Threads set through the estimator's `n_threads` (feature) instead of threadpoolctl OpenMP limits (implementations need not use OpenMP). |
| 41 | `test_warning_elkan_1_cluster` | n/a | Elkan-specific warning. (`k = 1` is covered by `test_pathologies::test_k1`.) |
| 42 | `test_k_means_1_iteration` | adapted | The pure-Python comparison implementation is the testkit's reference sequential Hartigan (one sweep in index order) instead of one Lloyd E-M-E step; for adapters of the `"sequential"` class. |
| 43 | `test_euclidean_distance` | n/a | Private Cython helpers. |
| 44 | `test_inertia` | n/a | Private helpers `_inertia_dense/sparse`; "inertia equals the weighted SSE" is checked for every fit by `test_properties.py::test_result_consistency_and_no_empty_cluster`. |
| 45 | `test_n_init_auto` | n/a | Private attribute `_n_init`. |
| 46 | `test_sample_weight_unchanged` | ported | Gated by `sample_weight`. |
| 47 | `test_wrong_params` | ported | KMeans part, with scikit-learn's messages (full text required, e.g. "... does not match the number of features of the data"). |
| 48 | `test_kmeans_plusplus_wrong_params` | n/a | `x_squared_norms` is a scikit-learn-specific argument. |
| 49 | `test_kmeans_plusplus_output` | ported | Through `adapter.kmeans_plusplus` (feature `kmeans_plusplus`). |
| 50 | `test_kmeans_plusplus_norms` | n/a | `x_squared_norms`. |
| 51 | `test_kmeans_plusplus_dataorder` | ported | Through `adapter.kmeans_plusplus`. |
| 52 | `test_is_same_clustering` | ported (moved) | Tests a helper; ported against the testkit's `checks.same_partition` in `tests/test_checks.py::test_same_partition`. |
| 53 | `test_kmeans_with_array_like_or_np_scalar_init` | ported | |
| 54 | `test_feature_names_out` | adapted | KMeans part; the expected prefix is the estimator's lower-cased class name (`hartigankmeans0`, ...). |
| 55 | `test_predict_does_not_change_cluster_centers` | ported | Dense; sparse variant gated by `sparse`. |
| 56 | `test_sample_weight_init` | adapted | Uses the public `kmeans_plusplus(sample_weight=...)` instead of the private `_init_centroids`; the `"random"` init branch has no public analogue and is dropped. |
| 57 | `test_sample_weight_zero` | adapted | As #56. |
| 58 | `test_relocating_with_duplicates` | adapted | Duplicated initial centres leave one cluster empty.  scikit-learn warns and stops after one iteration; Hartigan implementations either refuse (capabilities `duplicate_init_centers` / `empty_init_cluster` / `k_equals_n` = `"error"` -> `ValueError`) or repair; with k = n every sample is then its own cluster: inertia 0, `n_iter_ <= 2`. |

**Totals:** 58 original tests: **23 ported** (1 strengthened, 1 moved to
the testkit's unit tests), **16 adapted** (1 moved to the cross-implementation
module), **19 not applicable** (10 MiniBatchKMeans-only, 5 private helpers or
attributes, 2 scikit-learn-specific arguments, 1 Elkan-specific warning,
1 not a property of Hartigan's method).  The ported/adapted tests are 37 test
functions in `test_sklearn_ported.py` (parametrised per adapter, data
container, dtype, ...).

Sanity check of the port: the module also runs against the built-in
`sklearn.lloyd` adapter (scikit-learn's own `KMeans`): all applicable tests
pass.
