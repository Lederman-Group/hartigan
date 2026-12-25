/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026, Roy R. Lederman
 * Native weak-memory/TSan stress of the team protocol.
 * Build (see run_checks.sh stress/tsan): a delay-injected scratch copy of _hk_team.h
 * (delay_header.py, -DHKC_STRESS) and -fsanitize=thread.  Plain pthreads (no
 * OpenMP: ThreadSanitizer sees every synchronisation without a libgomp shim).
 * Each round: a team of NT threads (2..16, often more threads than chunks)
 * serves NJ jobs with random chunk counts (0..40); the job description and the
 * reused output slots are plain memory, so TSan reports any missing
 * happens-before edge; the asserts check the protocol's guarantees. */
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "_hk_team.h"

#define MAXC 40
typedef struct {
  hkc_team team;
  int job;                  /* job description (plain) */
  int64_t nch;              /* chunk count of the job (plain, part of the description) */
  int out[MAXC + 1];        /* per-chunk outputs, reused by every job (plain) */
  int ran[MAXC + 1];        /* per-chunk execution counts for the current job (plain) */
} Job;

static long bad;

static void chunk(Job* J, int64_t c) {
  if (c >= J->nch) { __atomic_add_fetch(&bad, 1, __ATOMIC_RELAXED); return; }
  J->ran[c] += 1;
  J->out[c] = J->job * 1000 + (int)c;
}

static void* worker(void* p) {
  Job* J = (Job*)p;
  int64_t ch;
  unsigned bo = 0;
  int r;
  for (;;) {
    r = hkc_team_claim(&J->team, &ch);
    if (r < 0) return NULL;
    if (r == 0) { hkc_team_idle(&J->team, &bo); continue; }
    bo = 0;
    chunk(J, ch);
    hkc_team_done(&J->team);
  }
}

int main(int argc, char** argv) {
  int rounds = argc > 1 ? atoi(argv[1]) : 200;
  unsigned seed = argc > 2 ? (unsigned)atoi(argv[2]) : 1;
  long jobs = 0, chunks = 0;
  srand(seed);
  for (int rd = 0; rd < rounds; ++rd) {
    int nt = 2 + rand() % 15;
    int nj = 1 + rand() % 200;
    Job* J = (Job*)calloc(1, sizeof(Job));
    pthread_t th[16];
    hkc_team_init(&J->team);
    for (int i = 1; i < nt; ++i) pthread_create(&th[i], NULL, worker, J);
    for (int j = 0; j < nj; ++j) {
      int64_t n = rand() % 4 == 0 ? rand() % (MAXC + 1) : rand() % 4;
      int64_t ch;
      J->job = j;
      J->nch = n;
      memset(J->ran, 0, sizeof(J->ran));
      hkc_team_publish(&J->team, n);
      while (hkc_team_claim(&J->team, &ch) == 1) {
        chunk(J, ch);
        hkc_team_done(&J->team);
      }
      hkc_team_wait(&J->team);
      for (int64_t c = 0; c < n; ++c) {
        if (J->ran[c] != 1 || J->out[c] != j * 1000 + (int)c) {
          ++bad;
          fprintf(stderr, "round %d job %d chunk %lld: ran %d out %d\n", rd, j, (long long)c,
                  J->ran[c], J->out[c]);
        }
      }
      ++jobs;
      chunks += n;
    }
    hkc_team_stop(&J->team);
    for (int i = 1; i < nt; ++i) pthread_join(th[i], NULL);
    free(J);
  }
  printf("rounds %d jobs %ld chunks %ld violations %ld\n", rounds, jobs, chunks, bad);
  return bad != 0;
}
