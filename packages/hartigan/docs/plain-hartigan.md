# Hartigan's method in 30 lines

k-means looks for k groups of points that minimise the sum of squared
distances from each point to the mean of its group (the SSE).  Lloyd's
algorithm (scikit-learn's `KMeans`) alternates two steps: give every point
to its nearest mean, then recompute the means.  Hartigan's method
(Hartigan 1975) moves one point at a time, and only if the move lowers the
SSE, counting that both means move.  Taking a point `x` out of cluster `a`
(`n_a` points, mean `m_a`) lowers the SSE by `n_a / (n_a - 1) * |x - m_a|^2`;
putting it into cluster `j` raises it by `n_j / (n_j + 1) * |x - m_j|^2`.
When no single move lowers the SSE, the partition is a *Hartigan fixed
point*.  Every Hartigan fixed point is also a fixed point of Lloyd's
algorithm, but not the other way round (Telgarsky & Vattani 2010).

The whole method in plain NumPy, `examples/plain_hartigan.py` (not part of
the installed package):

<!-- fmt: off -->
```python
--8<-- "examples/plain_hartigan.py"
```
<!-- fmt: on -->

## The same moves as `hartigan`

From the same initial centres, and visiting the points in the same order
(`order="index"`, the textbook order), `hartigan`'s `"sequential"`
algorithm makes the same moves on ordinary data:

```pycon
>>> import numpy as np
>>> from hartigan import HartiganKMeans
>>> from plain_hartigan import plain_hartigan
>>> rng = np.random.default_rng(0)
>>> X = rng.normal(size=(500, 2)) + 4 * rng.integers(0, 3, size=(500, 2))
>>> C0 = X[:6]
>>> labels, means, epochs = plain_hartigan(X, C0)
>>> km = HartiganKMeans(6, algorithm="sequential", init=C0, n_init=1, order="index").fit(X)
>>> bool((km.labels_ == labels).all()), km.n_iter_ == epochs
(True, True)
```

The examples on this page run as tests (`tests/test_docs.py`), which also
compare the two on random problems, with float32 input and with data far
from the origin.

## Where the 30 lines go wrong

Five points with small integer coordinates, two clusters:

```pycon
>>> X = np.array([[2, 1], [3, 3], [3, 1], [3, 3], [0, 1]], dtype=float)
>>> C0 = np.array([[2, 1], [3, 1]], dtype=float)
>>> for max_epochs in (99, 100):
...     print(plain_hartigan(X, C0, max_epochs)[0])
[0 1 0 1 0]
[0 1 1 1 0]
```

The point `(3, 1)` moves in every epoch, back and forth, and the loop only
stops at `max_epochs`.  With the point in either cluster the exact SSE is
14/3, so the move changes nothing; but its gain and its cost are rounded
differently, and in floating point the move looks like an improvement in
both directions.  `hartigan` stops after one epoch, at a verified fixed
point:

```pycon
>>> km = HartiganKMeans(2, algorithm="sequential", init=C0, n_init=1, order="index").fit(X)
>>> km.labels_.tolist(), km.hartigan_stable_, km.n_iter_
([0, 1, 1, 1, 0], True, 1)
```

## What `hartigan` adds, and why

The C-numbers are the numerical conventions of
[References, deviations and numerical conventions](conventions.md).

| the 30 lines | `hartigan` (`algorithm="sequential"`) | why |
|---|---|---|
| a move if `cost[j] < gain` in floating point | a move only if the computed gain exceeds a rigorous bound on its rounding error (C2); at the end, the points within the bound are decided in exact rational arithmetic and the search resumes (C4) | no cycles, and a result reported as a fixed point (`hartigan_stable_`) is one |
| the means updated after every move | the data centred first (C1); cluster sums in double-double arithmetic, recomputed from the data at intervals (C2) | small rounding errors, also for data far from the origin |
| all `k` distances for every point | the `batched` engine (after Raff & Slawinski 2026): bounds that skip points that cannot move, blocks of points on several threads | speed, with the same moves |
| index order, given centres | the order reshuffled every epoch by default (C6), k-means++ initialisation, restarts (C7, C9) | the usual k-means defaults, reproducible from `random_state` |
| no weights, no empty clusters | sample weights; empty clusters refilled (C7); stop rules (C5); the scikit-learn API | a complete estimator |

Other algorithms of the package build on the same move: `hogwild`
(Pfeffer et al. 2026) makes many moves per pass against fixed means (also
on the GPU), Smartigan (Clément & Steinerberger 2026) accepts some moves
that raise the SSE early on, and Hartigan–Wong (1979) adds live sets and a
quick-transfer stage ([Algorithm guide](algorithms.md)).

`hartigan.reference` is a different thing: a pure-Python copy of the
engine, decision for decision, that the tests compare against.  It is long
because it reproduces every rule in the middle column.

## References

* J. A. Hartigan, *Clustering Algorithms*, Wiley, 1975.
* M. Telgarsky and A. Vattani, Hartigan's method: k-means clustering
  without Voronoi, *AISTATS* 2010.
* The other papers: [References](conventions.md#references).
