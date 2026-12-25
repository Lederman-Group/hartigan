# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Random streams: one public ``random_state``, independent child streams.

``random_state`` (scikit-learn convention: None, an int, or a
``numpy.random.RandomState``; also a ``numpy.random.SeedSequence`` or
``numpy.random.Generator``) is turned into a root
:class:`numpy.random.SeedSequence`.  Every restart ``r`` (``n_init``) and
every *purpose* gets its own child sequence with the spawn key
``root.spawn_key + (r, PURPOSES[purpose], *extra)``:

======== ==================================================================
purpose  used for
======== ==================================================================
init     k-means++ / random rows / random partition / callable ``init``
order    visiting orders (sequential epochs, exact polish, Hartigan-Wong)
hogwild  hogwild hold-outs and mini-batches
smartigan Smartigan's sweep orders
relocate split/merge relocation (sampling of large clusters)
refill   tie-breaks of the empty-cluster refill
======== ==================================================================

Child sequences are derived by key, not drawn in sequence, so changing one
aspect of a run (e.g. ``order``, ``batch_fraction``, ``n_init``) never shifts
the draws of another (e.g. the initial centres of restart 0).  The compiled
core receives one 64-bit key per purpose and derives per-pass streams from
it with a counter (``hkc_derive_seed`` in ``_hk_kernels.h``), so the draws of
pass ``t`` depend only on ``(key, t)``.  No stream depends on the number of
threads.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.utils import check_random_state

__all__ = ["PURPOSES", "Streams", "root_sequence"]

PURPOSES: dict[str, int] = {
    "init": 0,
    "order": 1,
    "hogwild": 2,
    "smartigan": 3,
    "relocate": 4,
    "refill": 5,
}


def root_sequence(random_state: Any) -> np.random.SeedSequence:
    """Root :class:`~numpy.random.SeedSequence` of a ``random_state``.

    The entropy is 128 bits drawn from ``check_random_state(random_state)``
    (scikit-learn's convention), so an int ``s`` and ``RandomState(s)`` give
    the same streams, and ``None`` follows NumPy's global ``RandomState``
    (``np.random.seed``).  Drawing advances a passed ``RandomState``, as in
    scikit-learn.  Extensions: a ``SeedSequence`` is used as is; a
    ``Generator`` provides the 128 bits.
    """
    if isinstance(random_state, np.random.SeedSequence):
        return random_state
    if isinstance(random_state, np.random.Generator):
        ent = random_state.integers(0, 2**32, size=4, dtype=np.uint64)
    else:
        ent = check_random_state(random_state).randint(0, 2**32, size=4, dtype=np.uint64)
    return np.random.SeedSequence([int(v) for v in ent])


class Streams:
    """The child streams of one restart."""

    def __init__(self, root: np.random.SeedSequence, restart: int) -> None:
        self.root = root
        self.restart = int(restart)

    def seq(self, purpose: str, *extra: int) -> np.random.SeedSequence:
        key = (*tuple(self.root.spawn_key), self.restart, PURPOSES[purpose], *map(int, extra))
        return np.random.SeedSequence(
            self.root.entropy, spawn_key=key, pool_size=self.root.pool_size
        )

    def key(self, purpose: str, *extra: int) -> int:
        """64-bit stream key for the compiled core."""
        return int(self.seq(purpose, *extra).generate_state(1, dtype=np.uint64)[0])

    def generator(self, purpose: str, *extra: int) -> np.random.Generator:
        return np.random.Generator(np.random.PCG64(self.seq(purpose, *extra)))

    def random_state(self, purpose: str, *extra: int) -> np.random.RandomState:
        """Legacy ``RandomState`` (passed to a callable ``init``)."""
        return np.random.RandomState(np.random.MT19937(self.seq(purpose, *extra)))

    def core_keys(self, round_: int = 0) -> dict[str, int]:
        """Stream keys of one local-search run (relocation round ``round_``)."""
        return {
            "order_key": self.key("order", round_),
            "hogwild_key": self.key("hogwild", round_),
            "smartigan_key": self.key("smartigan", round_),
            "refill_key": self.key("refill", round_),
        }
