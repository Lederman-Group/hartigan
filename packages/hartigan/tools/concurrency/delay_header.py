# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
"""Write scratch copies of the thread-team headers (_hk_sync.h, _hk_team.h,
_hk_pool.h) with random delays injected at every protocol step (compile with
-DHKC_STRESS; without it the copies behave like the originals).  The
package's headers are never modified.

    python delay_header.py <src/hartigan dir> <out dir>

Sites (HKC_DELAY(n)):
  _hk_team.h  1 after the claim's word load, 2 before the CAS, 3 before
              done's fetch_add, 4/5 between the publish stores, 6 in the
              master's wait after it saw done == nchunks (before the word is
              closed), 7 in the idle worker between prepare and the re-check
  _hk_sync.h  10 after the event count's registration, 11 before its key
              load, 12 before notify's read of the waiter count, 13 between
              the key bump and the wake, 14 before the blocking call (widens
              every lost-wake-up window)
  _hk_pool.h  20 after a worker saw `go`, 21 before it stores `fin`, 22
              between the master's description writes and `go`, 23 before
              the master's join, 24 before the team goes back to the free list
"""

import re
import sys
from pathlib import Path

PRE = r"""
#ifdef HKC_STRESS
#include <sched.h>
#include <stdint.h>
#include <time.h>
/* xorshift per thread; 30 % no delay, 60 % 0..1023 pauses, 9 % sched_yield,
 * 1 % a 0..200 us sleep */
static __thread uint64_t hkc_stress_s;
static inline void hkc_stress_delay(int site) {
  uint64_t x = hkc_stress_s;
  unsigned r, i;
  if (!x) x = ((uint64_t)(uintptr_t)&hkc_stress_s * 0x9E3779B97F4A7C15ull) ^ (uint64_t)clock() ^ 1u;
  x ^= x << 13; x ^= x >> 7; x ^= x << 17;
  hkc_stress_s = x;
  r = (unsigned)((x >> 32) % 1000u);
  (void)site;
  if (r < 300) return;
  if (r < 900) {
    for (i = (unsigned)(x & 1023u); i; --i) {
#if defined(__x86_64__) || defined(__i386__)
      __builtin_ia32_pause();
#endif
    }
  } else if (r < 990) {
    sched_yield();
  } else {
    struct timespec ts = {0, (long)((x >> 8) % 200000u)};
    nanosleep(&ts, 0);
  }
}
#define HKC_DELAY(s) hkc_stress_delay(s)
#else
#define HKC_DELAY(s) ((void)0)
#endif
"""


def sub1(pat, rep, s):
    s2, n = re.subn(pat, rep, s, count=1)
    assert n == 1, pat
    return s2


def before(line_pat, site, s):
    """Insert HKC_DELAY(site) before the (unique) line matching line_pat."""
    return sub1(
        r"(\n)([ \t]*)(" + line_pat + ")",
        lambda m: m.group(1) + m.group(2) + f"HKC_DELAY({site});\n" + m.group(2) + m.group(3),
        s,
    )


def after(line_pat, site, s):
    """Insert HKC_DELAY(site) after the (unique) line matching line_pat."""
    return sub1(
        r"(\n)([ \t]*)(" + line_pat + r"[^\n]*\n)",
        lambda m: m.group(1) + m.group(2) + m.group(3) + m.group(2) + f"HKC_DELAY({site});\n",
        s,
    )


src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)

s = (src / "_hk_sync.h").read_text()
s = sub1(r"(#define HK_SYNC_H\n)", lambda m: m.group(1) + PRE, s)
s = after(r"hkc_aadd32\(&e->nwait, 1\);", 10, s)
s = before(r"return hkc_ald32\(&e->seq\);", 11, s)
s = before(r"if \(hkc_aadd32\(&e->nwait, 0\) != 0\) \{", 12, s)
s = before(r"hkc_os_wake\(&e->seq, all\);", 13, s)
s = before(r"hkc_os_wait\(&e->seq, key\);", 14, s)
(out / "_hk_sync.h").write_text(s)

s = (src / "_hk_team.h").read_text()
s = after(r"const uint64_t w = hkc_ald\(&t->word\);", 1, s)
s = before(r"if \(hkc_acas\(&t->word, w, w \+ 1\)\)", 2, s)
s = before(r"if \(hkc_aadd_fetch\(&t->done, 1\) == hkc_ald\(&t->nchunks\)\)", 3, s)
s = sub1(
    r"(t->gen = \(t->gen \+ 1\) & 0x7FFFFFFFu;\n  hkc_ast\(&t->done, 0\);\n)",
    lambda m: m.group(1) + "  HKC_DELAY(4);\n",
    s,
)
s = after(r"hkc_ast\(&t->nchunks, \(uint64_t\)nchunks\);", 5, s)
s = before(r"hkc_ast\(&t->word, \(\(uint64_t\)t->gen << 32\) \| HKC_TEAM_CLOSED\);", 6, s)
s = before(r"if \(hkc_team_has_work\(t\)\)", 7, s)
(out / "_hk_team.h").write_text(s)

s = (src / "_hk_pool.h").read_text()
s = after(r"seen = hkc_wait_change\(&w->go, seen, &w->ev_go\);", 20, s)
s = before(r"hkc_ast32\(&w->fin, seen\);", 21, s)
s = sub1(
    r"(\n)([ \t]*)(hkc_ast32\(&w->go, w->expect\);\n[ \t]*hkc_evc_notify\(&w->ev_go, 0\);\n  \}\n  HKC_DEPTH_SET\(1\);)",
    lambda m: m.group(1) + m.group(2) + "HKC_DELAY(22);\n" + m.group(2) + m.group(3),
    s,
)
s = before(
    r"hkc_wait_change\(&w->fin, w->expect - 1u, &w->ev_fin\);\n  \}\n  if \(team != NULL\)", 23, s
)
s = sub1(
    r"(  if \(team != NULL\) \{\n)",
    lambda m: "  HKC_DELAY(24);\n" + m.group(1),
    s,
)
(out / "_hk_pool.h").write_text(s)
