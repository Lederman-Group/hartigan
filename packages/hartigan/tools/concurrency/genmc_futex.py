# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
# Used by run_checks.sh genmc.
"""Write copies of the three headers whose HKC_GENMC OS wait/wake is a
faithful futex model instead of the package's "spin until the word changes"
model (which cannot lose a wake-up).

    python genmc_futex.py <src/hartigan dir> <out dir> [variant]

Model (per event count; the futex word is hkc_evc.seq): a kernel queue
protected by a lock that stands for the futex hash-bucket lock.  wait(p, v):
lock; if *p != v: unlock, return (EAGAIN); else enqueue (ticket = nq++),
unlock, sleep until a wake hands this ticket a token.  wake(p, all): lock;
hand one token (all: every queued ticket a token); unlock; a wake with an
empty queue is lost (as in the kernel).  So, unlike the package's model, a
waiter only wakes through an os_wake issued after it was queued: a missing,
misplaced or too narrow (wake-one) wake is a waiter blocked forever, which
GenMC's --check-liveness reports.

Variants (weakened code the model must reject; the package's spin model
accepts all three):
  no_wake        hkc_evc_notify bumps seq but never calls hkc_os_wake
  wake_before    hkc_evc_notify wakes before it bumps seq
  stop_wake_one  hkc_team_stop wakes one waiter instead of all
"""

import sys
from pathlib import Path

MODEL_DECL = """HKC_INLINE void hkc_os_init(void) {}
HKC_INLINE void hkc_os_yield(void) {}
static void hkc_os_wait(volatile uint32_t* p, uint32_t v);
static void hkc_os_wake(volatile uint32_t* p, int all);
HKC_INLINE void hkc_os_after_fork(void) {}
"""

MODEL_DEF = """
/* ---- futex model (tools/concurrency/genmc_futex.py) */
#include <stddef.h>
#define HKC_FX_EVC(p) ((hkc_evc*)((char*)(p) - offsetof(hkc_evc, seq)))
static void hkc_os_wait(volatile uint32_t* p, uint32_t v) {
  hkc_evc* e = HKC_FX_EVC(p);
  uint32_t my;
  pthread_mutex_lock(&e->fxm);
  if (__atomic_load_n(p, __ATOMIC_RELAXED) != v) {
    pthread_mutex_unlock(&e->fxm);
    return;
  }
  my = e->fxnq++;
  pthread_mutex_unlock(&e->fxm);
  while (__atomic_load_n(&e->fxtok, __ATOMIC_ACQUIRE) <= my) {
  }
}
static void hkc_os_wake(volatile uint32_t* p, int all) {
  hkc_evc* e = HKC_FX_EVC(p);
  pthread_mutex_lock(&e->fxm);
  if (e->fxtok < e->fxnq)
    __atomic_store_n(&e->fxtok, all ? e->fxnq : e->fxtok + 1u, __ATOMIC_RELEASE);
  pthread_mutex_unlock(&e->fxm);
}
"""


def sub(s, old, new):
    if s.count(old) != 1:
        raise SystemExit(f"pattern count {s.count(old)}: {old[:60]!r}")
    return s.replace(old, new)


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    variant = sys.argv[3] if len(sys.argv) > 3 else ""
    out.mkdir(parents=True, exist_ok=True)
    s = (src / "_hk_sync.h").read_text()
    s = sub(
        s,
        """HKC_INLINE void hkc_os_init(void) {}
HKC_INLINE void hkc_os_yield(void) {}
HKC_INLINE void hkc_os_wait(volatile uint32_t* p, uint32_t v) {
  while (__atomic_load_n(p, __ATOMIC_ACQUIRE) == v) {
  }
}
HKC_INLINE void hkc_os_wake(volatile uint32_t* p, int all) {
  (void)p;
  (void)all;
}
HKC_INLINE void hkc_os_after_fork(void) {}
""",
        "#include <pthread.h>\n" + MODEL_DECL,
    )
    s = sub(
        s,
        """#if defined(HKC_GENMC)
  volatile uint32_t wakes; /* model checking only, see hkc_evc_wait */
#endif
} hkc_evc;""",
        """#if defined(HKC_GENMC)
  volatile uint32_t wakes; /* model checking only, see hkc_evc_wait */
  pthread_mutex_t fxm;     /* futex model: bucket lock, queue, tokens */
  uint32_t fxnq;
  volatile uint32_t fxtok;
#endif
} hkc_evc;""",
    )
    s = sub(
        s,
        """#if defined(HKC_GENMC)
  e->wakes = 0;
#endif
}""",
        """#if defined(HKC_GENMC)
  e->wakes = 0;
  pthread_mutex_init(&e->fxm, NULL);
  e->fxnq = 0;
  e->fxtok = 0;
#endif
}""",
    )
    # definitions after the event count (they need its layout)
    s = sub(
        s,
        "/* register as a waiter; returns the key for hkc_evc_wait */",
        MODEL_DEF + "\n/* register as a waiter; returns the key for hkc_evc_wait */",
    )
    if variant == "no_wake":
        s = sub(
            s,
            "    hkc_aadd32(&e->seq, 1);\n    hkc_os_wake(&e->seq, all);",
            "    hkc_aadd32(&e->seq, 1);\n    (void)all;",
        )
    elif variant == "wake_before":
        s = sub(
            s,
            "    hkc_aadd32(&e->seq, 1);\n    hkc_os_wake(&e->seq, all);",
            "    hkc_os_wake(&e->seq, all);\n    hkc_aadd32(&e->seq, 1);",
        )
    (out / "_hk_sync.h").write_text(s)
    t = (src / "_hk_team.h").read_text()
    if variant == "stop_wake_one":
        t = sub(
            t,
            """  hkc_ast(&t->word, (uint64_t)HKC_TEAM_STOP << 32);
  hkc_evc_notify(&t->ev_work, 1);""",
            """  hkc_ast(&t->word, (uint64_t)HKC_TEAM_STOP << 32);
  hkc_evc_notify(&t->ev_work, 0);""",
        )
    (out / "_hk_team.h").write_text(t)
    (out / "_hk_pool.h").write_text((src / "_hk_pool.h").read_text())


if __name__ == "__main__":
    main()
