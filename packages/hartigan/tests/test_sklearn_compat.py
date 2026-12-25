# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""scikit-learn API conformance (sklearn.utils.estimator_checks)."""

import sklearn
from sklearn.utils.estimator_checks import parametrize_with_checks

from hartigan import HartiganKMeans

# Documented, justified exceptions (scikit-learn marks the same check as an
# expected failure of its own KMeans):
# Hartigan transfers are per *sample*; a sample with integer weight m is not
# equivalent to m duplicated samples (the duplicates can be split between
# clusters), so the weight/repetition equivalence check cannot hold.
EXPECTED_FAILED = {
    "check_sample_weight_equivalence_on_dense_data": (
        "sample_weight is not equivalent to repeating samples (per-sample transfers)."
    ),
}

# AS 136 is defined for unit weights only and rejects non-uniform weights.
AS136_EXPECTED_FAILED = {
    "check_sample_weights_list": "hartigan-wong supports unit sample weights only.",
    "check_sample_weights_not_overwritten": "hartigan-wong supports unit sample weights only.",
    "check_sample_weight_equivalence_on_dense_data": (
        "hartigan-wong supports unit sample weights only."
    ),
}

ESTIMATORS = [
    HartiganKMeans(random_state=0),
    HartiganKMeans(algorithm="sequential", engine="pointwise", random_state=0, n_threads=1),
    HartiganKMeans(algorithm="hogwild", random_state=0),
    HartiganKMeans(algorithm="hogwild", hogwild_engine="gemm", random_state=0),
    HartiganKMeans(algorithm="hogwild", finish="polish", relocate=True, random_state=0),
    HartiganKMeans(algorithm="smartigan*", random_state=0),
    HartiganKMeans(algorithm="hartigan-wong", random_state=0),
]

_kw = {}
if tuple(int(v) for v in sklearn.__version__.split(".")[:2]) >= (1, 6):
    _kw["expected_failed_checks"] = lambda est: (
        AS136_EXPECTED_FAILED if est.algorithm == "hartigan-wong" else EXPECTED_FAILED
    )


@parametrize_with_checks(ESTIMATORS, **_kw)
def test_sklearn_compatible(estimator, check):
    check(estimator)
