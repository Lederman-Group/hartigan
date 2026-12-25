/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026, Roy R. Lederman
 * GenMC harness for hartigan's team protocol.
 * Includes the *unmodified* package headers (path given with -I), compiled
 * with -DHKC_GENMC -DHKC_SPIN_ROUNDS=0 -DHKC_YIELD_ROUNDS=0: every wait goes
 * straight to the event count of _hk_sync.h, whose blocking call becomes a
 * side-effect-free spin on the futex word for the model checker (a lost
 * wake-up = a waiter that spins forever, reported by --check-liveness).
 * Workers wait with hkc_team_idle, the master with hkc_team_wait, as in the
 * package.  The master publishes NJOBS jobs whose
 * chunk counts are JOBS; NW workers serve them.  The job description `desc`,
 * the reused output slots `out[]` and the ghost counters `ran[][]` are plain
 * (non-atomic) variables: GenMC reports any race on them, and the asserts
 * check that a claimed chunk exists in the job it reads, runs once, and that
 * the master leaves hkc_team_wait only after every chunk of the job ran. */
#include <pthread.h>
#include <assert.h>
#include <stdint.h>
#include "_hk_team.h"

#ifndef NW
#define NW 2
#endif
#ifndef JOBS
#define JOBS 1, 2
#endif
static const int64_t jobs[] = {JOBS};
#define NJOBS ((int)(sizeof(jobs) / sizeof(jobs[0])))
#define MAXN 4

static hkc_team T;
static int desc;                 /* job description (plain) */
static int out[MAXN];            /* per-chunk outputs, reused by every job (plain) */
static int ran[NJOBS][MAXN];     /* ghost: executions per (job, chunk) (plain) */

static void chunk(int64_t c) {
  int d = desc;
  assert(d >= 0 && d < NJOBS);
  assert(c < jobs[d]);           /* the chunk exists in the job it runs on */
  assert(ran[d][c] == 0);        /* and runs once */
  ran[d][c] = 1;
  out[c] = d;
}

static void* worker(void* arg) {
  int64_t ch;
  unsigned bo = 0;
  int r;
  (void)arg;
  for (;;) {
    r = hkc_team_claim(&T, &ch);
    if (r < 0) return NULL;
    if (r == 0) { hkc_team_idle(&T, &bo); continue; }
    chunk(ch);
    hkc_team_done(&T);
  }
}

int main(void) {
  pthread_t th[NW];
  int64_t ch;
  int i, j, c;
  hkc_team_init(&T);
  desc = -1;
  for (i = 0; i < NW; ++i) pthread_create(&th[i], NULL, worker, NULL);
  for (j = 0; j < NJOBS; ++j) {
    desc = j;
    hkc_team_publish(&T, jobs[j]);
    while (hkc_team_claim(&T, &ch) == 1) {
      chunk(ch);
      hkc_team_done(&T);
    }
    hkc_team_wait(&T);
    for (c = 0; c < jobs[j]; ++c) {
      assert(ran[j][c] == 1);    /* every chunk ran before wait returned */
      assert(out[c] == j);       /* and its output is visible */
    }
  }
  hkc_team_stop(&T);
  for (i = 0; i < NW; ++i) pthread_join(th[i], NULL);
  return 0;
}
