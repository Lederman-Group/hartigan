# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""The core RNG is platform independent and replicated bit-exactly in Python."""

import numpy as np

from hartigan._dispatch import core
from hartigan.reference import Rng


def test_raw_stream_matches_python_replica():
    for seed in [0, 1, 12345, 2**63 - 1]:
        r = Rng(seed)
        expected = [r.next() for _ in range(50)]
        assert core.rng_raw(seed, 50).tolist() == expected


def test_permutations_match_python_replica():
    for seed, n in [(0, 1), (3, 7), (99, 100), (2**40 + 3, 1000)]:
        perms = core.rng_permutations(seed, n, 3)
        r = Rng(seed)
        p = list(range(n))
        for row in perms:
            r.shuffle(p)
            assert row.tolist() == p
            assert sorted(row.tolist()) == list(range(n))


def test_bounded_is_unbiased_enough():
    r = Rng(7)
    counts = np.bincount([r.bounded(3) for _ in range(30000)], minlength=3)
    assert np.all(np.abs(counts / 30000 - 1 / 3) < 0.02)


def test_known_first_value():
    # Regression guard: changing the generator changes every seeded result.
    assert int(core.rng_raw(0, 1)[0]) == Rng(0).next()
    assert int(core.rng_raw(0, 1)[0]) == 11091344671253066420


def test_bounded_matches_python_replica_including_rejections():
    """Lemire's multiply-shift bounded integers; n near 2^63 / 2^64 makes the
    rejection branch frequent."""
    for seed, n in [(1, 1), (2, 3), (5, 1000), (9, 2**63 + 12345), (11, 2**64 - 3), (4, 2**33 + 1)]:
        r = Rng(seed)
        assert core.rng_bounded(seed, n, 200).tolist() == [r.bounded(n) for _ in range(200)]
        assert max(core.rng_bounded(seed, n, 200).tolist()) < n


def test_hogwild_draw_matches_python_replica():
    """The exported hogwild draws (used by other backends, e.g. hartigan-gpu)
    equal the pass's draws as written in hartigan.reference.hogwild."""
    from hartigan._dispatch import builtin_core
    from hartigan.reference import derive_seed

    rng = np.random.default_rng(0)
    for n, k, p in [(50, 3, 0.75), (200, 17, 0.3), (37, 36, 1.0), (500, 1, 0.5)]:
        cnt = np.bincount(rng.integers(0, k, n), minlength=k).astype(np.int64)
        B, _, _, _ = builtin_core.hogwild_schedule(n, k, p)
        for pas in (1, 2, 7):
            rank, mask = builtin_core.hogwild_draw(123, pas, cnt, n, B)
            r = Rng(derive_seed(123, pas - 1))
            ref = [int(r.bounded(int(c))) if c > 0 else -1 for c in cnt]
            assert rank.tolist() == ref
            left = n - int(np.count_nonzero(cnt))
            need, sel = min(B, left), []
            for pos in range(left):
                if need == 0:
                    break
                if r.bounded(left - pos) < need:
                    sel.append(pos)
                    need -= 1
            bits = np.unpackbits(mask, bitorder="little")[:left]
            assert np.flatnonzero(bits).tolist() == sel


def test_hogwild_schedule():
    from hartigan._dispatch import builtin_core

    assert builtin_core.hogwild_schedule(100, 4, 0.75) == (75, 2, -1, 3)
    assert builtin_core.hogwild_schedule(100, 4, 1.0) == (96, 2, -1, 3)
    # the paper's rules only, whatever n; the stagnation exit is opt-in
    assert builtin_core.hogwild_schedule(10**6, 4, 0.3, 5) == (300000, 5, -1, 5)
    assert builtin_core.hogwild_schedule(10**6, 4, 0.3, 5, 1e-5) == (300000, 5, 10, 5)


def test_hogwild_ranks_count_the_outputs_and_mask_continues():
    """hogwild_ranks reports the stream outputs its bounded draws used
    (rejections included); hogwild_mask continues the stream after them."""
    from hartigan._dispatch import builtin_core
    from hartigan.reference import derive_seed

    seen = set()
    for cnt in ([3, 5, 1], [2**62 + 1, 3 * 2**61 + 7, 7, 0, 2**62 + 3]):  # rejections: ~1/4
        cnt = np.array(cnt, dtype=np.int64)
        for pas in (1, 4, 5):
            rank, used = builtin_core.hogwild_ranks(99, pas, cnt)
            r = Rng(derive_seed(99, pas - 1))
            calls = [0]
            nxt = r.next

            def counted(nxt=nxt, calls=calls):
                calls[0] += 1
                return nxt()

            r.next = counted
            assert rank.tolist() == [int(r.bounded(int(c))) if c > 0 else -1 for c in cnt]
            assert used == calls[0]
            seen.add(used - int(np.count_nonzero(cnt)))
    assert len(seen) > 1  # rejections happened
    n, B = 300, 120
    cnt = np.array([100, 150, 50], dtype=np.int64)
    rank, used = builtin_core.hogwild_ranks(5, 3, cnt)
    mask = builtin_core.hogwild_mask(5, 3, used, n - 3, B)
    assert np.array_equal(mask, builtin_core.hogwild_draw(5, 3, cnt, n, B)[1])
