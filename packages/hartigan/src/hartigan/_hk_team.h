/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026, Roy R. Lederman
 *
 * Work distribution inside one long-lived parallel region of the native
 * thread pool (_hk_pool.h).  The calling thread ("master",
 * thread 0 of the region) runs the sequential part of an epoch and, whenever
 * it has parallel work, publishes a job of `nchunks` chunks; every thread of
 * the region (the master included) claims chunks until none is left, and
 * the master waits until all claimed chunks are done.  Waiting threads spin
 * briefly, yield a few times, then block in the operating system
 * (_hk_sync.h: futex / os_sync_wait_on_address / __ulock_wait /
 * WaitOnAddress / condition variable): an idle worker on `ev_work` until the
 * next publish or the stop, the master on `ev_done` until the last chunk is
 * done.  They never keep a CPU busy that a descheduled team member or
 * another process needs, so an oversubscribed machine does not collapse.  A
 * thread that is late (or blocked) simply finds no chunk left: the master
 * never waits for a thread to *start*.
 *
 * Protocol: `word` = gen << 32 | next chunk index.  Between jobs the word is
 * *closed* (next = HKC_TEAM_CLOSED, never claimable).  The master writes the
 * job description, resets `done` and `nchunks`, then stores a new `word`
 * (g, 0) with release semantics.  A thread claims chunk c of generation g by
 * a compare-and-swap of `word` from (g, c) to (g, c + 1) (acquire), which
 * also guarantees that the job description of g stays unchanged until it
 * reports the chunk done: the master closes the word once done == nchunks
 * and only then writes the next job.  (Without the closed state a thread
 * that read (g, nchunks_g) and then the *next* job's larger `nchunks` could
 * claim a chunk of g that does not exist -- running it on the next job's
 * description, writing one past per-chunk output buffers, and counting it
 * done for g + 1.)  Verified under the C11 release/acquire
 * model (RC11) and the hardware model IMM with GenMC, by an exhaustive
 * release/acquire explorer and by delay-injected TSan stress
 * (tools/concurrency/).  The
 * blocking waits use the event count of _hk_sync.h (no lost wake-up:
 * GenMC --check-liveness, tools/concurrency/run_checks.sh genmc).
 *
 * USAGE RULES (the proof relies on them; the code of _core.pyx is shaped to
 * keep them, and HKC_TEAM_DEBUG builds check the checkable ones):
 *  1. One master per team: hkc_team_init, _publish, _wait and _stop are
 *     called by one thread only (the thread that ran hkc_team_init, which
 *     must be thread 0 of the region the workers run in).          [checked]
 *  2. Every publish is followed by exactly one wait before the next publish
 *     or the stop: no `return`, `goto`, exception path or `with gil` block
 *     that can leave between hkc_team_publish and hkc_team_wait.  [checked]
 *  3. 0 <= nchunks < HKC_TEAM_CLOSED (2^32 - 1).                   [checked]
 *  4. Between publish and the end of wait the master changes neither the
 *     job description nor any input a chunk reads; it may only claim and
 *     run chunks itself.
 *  5. Chunk outputs are disjoint per chunk, and the master reads them only
 *     after hkc_team_wait returned.
 *  6. Workers only claim, run their chunk and call hkc_team_done; they never
 *     publish (no nested use of the same team from a chunk).
 *  7. After hkc_team_stop the workers leave; the team may be re-initialised
 *     only after the enclosing parallel region has ended.
 */
#ifndef HK_CY_TEAM_H
#define HK_CY_TEAM_H

#include <stdint.h>

#include "_hk_sync.h"

/* ------------------------------------------------------------- debugging */
#ifdef HKC_TEAM_DEBUG
#include <stdio.h>
#include <stdlib.h>
static HKC_TLS char hkc_team_tls_tag;
#define HKC_TEAM_CHECK(cond, msg)                                               \
  do {                                                                          \
    if (!(cond)) {                                                              \
      fprintf(stderr, "hkc_team: usage rule violated: %s (%s:%d)\n", msg,       \
              __FILE__, __LINE__);                                              \
      fflush(stderr);                                                           \
      abort();                                                                  \
    }                                                                           \
  } while (0)
#define HKC_TEAM_IS_MASTER(t) ((t)->master_tag == (const void*)&hkc_team_tls_tag)
#else
#define HKC_TEAM_CHECK(cond, msg) ((void)0)
#endif

#define HKC_TEAM_STOP 0xFFFFFFFFu
#define HKC_TEAM_CLOSED 0xFFFFFFFFu

/* the shared atomics each get their own cache line(s), and the job
 * description that follows the team in a job struct starts on another one */
typedef struct {
  volatile uint64_t word; /* gen << 32 | next chunk */
  hkc_evc ev_work;        /* idle workers: the word changed (publish/stop) */
  char pad0[HKC_LINE - sizeof(uint64_t) - sizeof(hkc_evc)];
  volatile uint64_t nchunks; /* chunks of the current generation */
  char pad1[HKC_LINE - sizeof(uint64_t)];
  volatile uint64_t done; /* chunks of the current generation completed */
  hkc_evc ev_done;        /* the master: the last chunk is done */
  char pad2[HKC_LINE - sizeof(uint64_t) - sizeof(hkc_evc)];
  uint32_t gen; /* master only */
  int pending;  /* master only: a published job not yet waited for */
  const void* master_tag; /* HKC_TEAM_DEBUG: the master thread */
  char pad3[HKC_LINE];
} hkc_team;

HKC_INLINE void hkc_team_init(hkc_team* t) {
  hkc_os_init();
  t->gen = 0;
  t->pending = 0;
#ifdef HKC_TEAM_DEBUG
  t->master_tag = (const void*)&hkc_team_tls_tag;
#else
  t->master_tag = 0;
#endif
  hkc_evc_init(&t->ev_work);
  hkc_evc_init(&t->ev_done);
  hkc_ast(&t->nchunks, 0);
  hkc_ast(&t->done, 0);
  hkc_ast(&t->word, (uint64_t)HKC_TEAM_CLOSED);
}

/* Spin / yield stage of a wait without a word to block on (callers that
 * poll something else); `*n` counts the rounds since the last progress. */
HKC_INLINE void hkc_team_backoff(unsigned* n) {
  if (hkc_backoff(n)) hkc_os_yield();
}

/* master: publish a job of `nchunks` chunks (the job description must be
 * written before this call) */
HKC_INLINE void hkc_team_publish(hkc_team* t, int64_t nchunks) {
  HKC_TEAM_CHECK(HKC_TEAM_IS_MASTER(t), "publish by a thread other than the master (rule 1)");
  HKC_TEAM_CHECK(!t->pending, "publish while the previous job was not waited for (rule 2)");
  HKC_TEAM_CHECK(nchunks >= 0 && (uint64_t)nchunks < HKC_TEAM_CLOSED,
                 "nchunks out of range (rule 3)");
  t->pending = 1;
  t->gen = (t->gen + 1) & 0x7FFFFFFFu;
  hkc_ast(&t->done, 0);
  hkc_ast(&t->nchunks, (uint64_t)nchunks);
  hkc_ast(&t->word, (uint64_t)t->gen << 32);
  hkc_evc_notify(&t->ev_work, 1);
}

/* any thread: claim a chunk.  1: claimed (*chunk), 0: none left in the
 * current generation, -1: the team is stopped. */
HKC_INLINE int hkc_team_claim(hkc_team* t, int64_t* chunk) {
  HKC_TEAM_CHECK(!HKC_TEAM_IS_MASTER(t) || t->pending,
                 "the master claims outside publish..wait (rule 2)");
  for (;;) {
    const uint64_t w = hkc_ald(&t->word);
    const uint32_t g = (uint32_t)(w >> 32);
    const uint64_t c = w & 0xFFFFFFFFu;
    if (g == HKC_TEAM_STOP) return -1;
    if (c == HKC_TEAM_CLOSED || c >= hkc_ald(&t->nchunks)) {
      /* nchunks may already belong to a newer generation: re-check */
      if (hkc_ald(&t->word) == w) return 0;
      continue;
    }
    if (hkc_acas(&t->word, w, w + 1)) {
      *chunk = (int64_t)c;
      return 1;
    }
  }
}

/* any thread: the claimed chunk is finished (its outputs are written).  Only
 * the last chunk wakes a blocked master; nchunks is stable while this chunk
 * is outstanding (the master cannot publish before it is done), and if the
 * master already saw done == nchunks and moved on it does not need a wake. */
HKC_INLINE void hkc_team_done(hkc_team* t) {
  if (hkc_aadd_fetch(&t->done, 1) == hkc_ald(&t->nchunks)) hkc_evc_notify(&t->ev_done, 0);
}

/* something to claim, or the stop (conservative: may say yes spuriously) */
HKC_INLINE int hkc_team_has_work(hkc_team* t) {
  const uint64_t w = hkc_ald(&t->word);
  const uint64_t c = w & 0xFFFFFFFFu;
  if ((uint32_t)(w >> 32) == HKC_TEAM_STOP) return 1;
  return c != HKC_TEAM_CLOSED && c < hkc_ald(&t->nchunks);
}

/* worker: nothing to claim -- wait for the next publish (or the stop); the
 * caller claims again after every return (spurious returns allowed).  `*n`
 * is reset by the caller when it ran a chunk. */
HKC_INLINE void hkc_team_idle(hkc_team* t, unsigned* n) {
  uint32_t key;
  if (!hkc_backoff(n)) return;
  key = hkc_evc_prepare(&t->ev_work);
  if (hkc_team_has_work(t))
    hkc_evc_cancel(&t->ev_work);
  else
    hkc_evc_wait(&t->ev_work, key);
}

/* master: wait until every chunk of the current generation is done, then
 * close the word (the next job description may be written after this) */
HKC_INLINE void hkc_team_wait(hkc_team* t) {
  unsigned n = 0;
  uint32_t key;
  const uint64_t total = hkc_ald(&t->nchunks);
  HKC_TEAM_CHECK(HKC_TEAM_IS_MASTER(t), "wait by a thread other than the master (rule 1)");
  HKC_TEAM_CHECK(t->pending, "wait without a published job (rule 2)");
  while (hkc_ald(&t->done) < total) {
    if (!hkc_backoff(&n)) continue;
    key = hkc_evc_prepare(&t->ev_done);
    if (hkc_ald(&t->done) >= total) {
      hkc_evc_cancel(&t->ev_done);
      break;
    }
    hkc_evc_wait(&t->ev_done, key);
  }
  hkc_ast(&t->word, ((uint64_t)t->gen << 32) | HKC_TEAM_CLOSED);
  t->pending = 0;
}

/* master: release the workers (they return from the region's function) */
HKC_INLINE void hkc_team_stop(hkc_team* t) {
  HKC_TEAM_CHECK(HKC_TEAM_IS_MASTER(t), "stop by a thread other than the master (rule 1)");
  HKC_TEAM_CHECK(!t->pending, "stop with a published job not waited for (rule 2)");
  hkc_ast(&t->word, (uint64_t)HKC_TEAM_STOP << 32);
  hkc_evc_notify(&t->ev_work, 1);
}

#endif /* HK_CY_TEAM_H */
