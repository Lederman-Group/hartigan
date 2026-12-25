# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Hartigan's method (Hartigan 1975) in plain NumPy, for reading.

Explained in docs/plain-hartigan.md.  Not part of the installed package.
On ordinary data ``hartigan``'s ``algorithm="sequential"`` with
``order="index"`` makes the same moves from the same initial centres and
returns the same labels (tests/test_docs.py checks it).
"""

import numpy as np


def plain_hartigan(X, centers, max_epochs=300):
    """Sequential Hartigan from initial ``centers`` (shape (k, d)), visiting
    the points in index order.  Every initial centre must get at least one
    point.  Returns (labels, means, epochs)."""
    X = np.asarray(X, dtype=np.float64)
    k = len(centers)
    # start: every point in the cluster of its nearest centre
    labels = ((X[:, None, :] - centers) ** 2).sum(axis=2).argmin(axis=1)
    sizes = np.bincount(labels, minlength=k)
    means = np.array([X[labels == j].mean(axis=0) for j in range(k)])
    epochs = 0
    while epochs < max_epochs:
        epochs += 1
        moved = 0
        for i, x in enumerate(X):
            a = labels[i]
            if sizes[a] == 1:
                continue  # its cluster would become empty
            d2 = ((means - x) ** 2).sum(axis=1)
            # taking x out of cluster a lowers the SSE by `gain`; putting it
            # into cluster j raises it by cost[j] (both means move)
            gain = sizes[a] / (sizes[a] - 1) * d2[a]
            cost = sizes / (sizes + 1) * d2
            cost[a] = np.inf
            j = int(np.argmin(cost))  # the lowest index on ties
            if cost[j] < gain:  # the move lowers the SSE
                means[a] += (means[a] - x) / (sizes[a] - 1)
                means[j] += (x - means[j]) / (sizes[j] + 1)
                sizes[a] -= 1
                sizes[j] += 1
                labels[i] = j
                moved += 1
        if moved == 0:  # no single move lowers the SSE: a fixed point
            break
    return labels, means, epochs
