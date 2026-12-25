# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""hartigan-wong: Hartigan-Wong k-means (Algorithm AS 136), clean-room, NumPy-first.

>>> import numpy as np
>>> from hartigan_wong import kmeans_hw
>>> X = np.array([[0.0], [1.0], [3.0], [10.0], [11.0], [13.0]])
>>> res = kmeans_hw(X, X[[0, 3]])
>>> res.cluster.tolist(), res.iter, res.ifault
([0, 0, 0, 1, 1, 1], 1, 0)

``kmeans_hw`` reproduces R's ``stats::kmeans(algorithm = "Hartigan-Wong")``
bit for bit by default (``flavour="r"``); see the README for the other
flavours and :mod:`hartigan_wong.engine` for the raw switches.
"""

from ._api import ConvergenceWarning, HartiganWongError, KMeansHWResult, kmeans_hw
from ._flavours import FLAVOURS, Flavour

__version__ = "0.1.0a1"

__all__ = [
    "FLAVOURS",
    "ConvergenceWarning",
    "Flavour",
    "HartiganWongError",
    "KMeansHWResult",
    "__version__",
    "kmeans_hw",
]
