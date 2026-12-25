/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026, Roy R. Lederman
 * Native and ThreadSanitizer stress of the thread pool (_hk_pool.h) and of
 * the team protocol run inside its regions, as _core.pyx uses them.  Build
 * with the delay-injected headers (delay_header.py, -DHKC_STRESS), optionally
 * -DHKC_SYNC_CONDVAR (the portable fallback waits) and -fsanitize=thread.
 *
 *   pool_stress <rounds> <seed> [masters]
 *
 * `masters` threads (default 3) open regions concurrently; each round is one
 * of: a plain region (per-thread outputs checked), a dynamic loop over 0..5000
 * items in chunks of 1..64 (each item written once, checked), a team region
 * (the master publishes 1..60 jobs of 0..40 chunks to the region's team;
 * workers idle with hkc_team_idle), or a trim of the idle workers.  Every
 * output is plain memory, so TSan reports a missing happens-before edge; the
 * counts check that every item / chunk ran exactly once. */
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define HKC_POOL_IMPLEMENTATION 1
#include "_hk_pool.h"
#include "_hk_team.h"

#define MAXT 12
#define MAXN 5000
#define MAXC 40

static long bad;
static void fail(const char* what, int a, int b) {
  __atomic_add_fetch(&bad, 1, __ATOMIC_RELAXED);
  fprintf(stderr, "violation: %s (%d, %d)\n", what, a, b);
}

/* ---- plain region */
typedef struct {
  int salt;
  int out[MAXT];
  int seen_nt[MAXT];
} Plain;
static void plain_fn(void* a, int tid, int nt) {
  Plain* p = (Plain*)a;
  p->out[tid] = p->salt + tid;
  p->seen_nt[tid] = nt;
}

/* ---- dynamic loop */
typedef struct {
  int salt;
  int n;
  int out[MAXN];
  unsigned char cnt[MAXN];
} Loop;
static void loop_fn(void* a, int64_t lo, int64_t hi, int tid) {
  Loop* p = (Loop*)a;
  int64_t i;
  (void)tid;
  for (i = lo; i < hi; ++i) {
    p->out[i] = p->salt ^ (int)i;
    p->cnt[i] += 1;
  }
}

/* ---- team region */
typedef struct {
  hkc_team team;
  int job;
  int64_t nch;
  int out[MAXC + 1];
  int ran[MAXC + 1];
  int njobs;
  unsigned seed;
} Team;
static void team_chunk(Team* J, int64_t c) {
  if (c >= J->nch) {
    fail("chunk beyond the job", (int)c, (int)J->nch);
    return;
  }
  J->ran[c] += 1;
  J->out[c] = J->job * 1000 + (int)c;
}
static void team_fn(void* a, int tid, int nt) {
  Team* J = (Team*)a;
  int64_t ch;
  (void)nt;
  if (tid == 0) {
    int j;
    for (j = 0; j < J->njobs; ++j) {
      int64_t n = rand_r(&J->seed) % 4 == 0 ? rand_r(&J->seed) % (MAXC + 1) : rand_r(&J->seed) % 4;
      J->job = j;
      J->nch = n;
      memset(J->ran, 0, sizeof(J->ran));
      hkc_team_publish(&J->team, n);
      while (hkc_team_claim(&J->team, &ch) == 1) {
        team_chunk(J, ch);
        hkc_team_done(&J->team);
      }
      hkc_team_wait(&J->team);
      for (int64_t c = 0; c < n; ++c)
        if (J->ran[c] != 1 || J->out[c] != j * 1000 + (int)c) fail("team chunk", j, (int)c);
    }
    hkc_team_stop(&J->team);
  } else {
    unsigned bo = 0;
    int r;
    for (;;) {
      r = hkc_team_claim(&J->team, &ch);
      if (r < 0) return;
      if (r == 0) {
        hkc_team_idle(&J->team, &bo);
        continue;
      }
      bo = 0;
      team_chunk(J, ch);
      hkc_team_done(&J->team);
    }
  }
}

typedef struct {
  int rounds;
  unsigned seed;
  long regions, items, chunks, trims;
} Master;

static void* master(void* arg) {
  Master* m = (Master*)arg;
  int rd;
  Loop* L = (Loop*)calloc(1, sizeof(Loop));
  for (rd = 0; rd < m->rounds; ++rd) {
    int kind = rand_r(&m->seed) % 20;
    int want = 1 + rand_r(&m->seed) % MAXT;
    int nt, t;
    if (kind < 6) {
      Plain p;
      memset(&p, 0, sizeof(p));
      p.salt = rand_r(&m->seed);
      nt = hkc_pool_parallel(want, plain_fn, &p);
      if (nt < 1 || nt > want) fail("region size", nt, want);
      for (t = 0; t < nt; ++t)
        if (p.out[t] != p.salt + t || p.seen_nt[t] != nt) fail("plain region", t, nt);
    } else if (kind < 13) {
      int n = rand_r(&m->seed) % (MAXN + 1);
      int chunk = 1 + rand_r(&m->seed) % 64;
      L->salt = rand_r(&m->seed);
      L->n = n;
      memset(L->cnt, 0, (size_t)n);
      hkc_pool_parallel_for(want, n, chunk, loop_fn, L);
      for (t = 0; t < n; ++t)
        if (L->cnt[t] != 1 || L->out[t] != (L->salt ^ t)) fail("loop item", t, L->cnt[t]);
      m->items += n;
    } else if (kind < 19) {
      Team* J = (Team*)calloc(1, sizeof(Team));
      hkc_team_init(&J->team);
      J->njobs = 1 + rand_r(&m->seed) % 60;
      J->seed = (unsigned)rand_r(&m->seed);
      hkc_pool_parallel(want, team_fn, J);
      m->chunks += J->njobs;
      free(J);
    } else {
      hkc_pool_trim();
      ++m->trims;
    }
    ++m->regions;
  }
  free(L);
  return NULL;
}

int main(int argc, char** argv) {
  int rounds = argc > 1 ? atoi(argv[1]) : 200;
  unsigned seed = argc > 2 ? (unsigned)atoi(argv[2]) : 1;
  int nm = argc > 3 ? atoi(argv[3]) : 3;
  pthread_t th[16];
  Master ms[16];
  long regions = 0, items = 0, jobs = 0, trims = 0;
  int i;
  if (nm < 1) nm = 1;
  if (nm > 16) nm = 16;
  hkc_pool_setup();
  for (i = 0; i < nm; ++i) {
    memset(&ms[i], 0, sizeof(Master));
    ms[i].rounds = rounds;
    ms[i].seed = seed * 7919u + (unsigned)i;
    pthread_create(&th[i], NULL, master, &ms[i]);
  }
  for (i = 0; i < nm; ++i) {
    pthread_join(th[i], NULL);
    regions += ms[i].regions;
    items += ms[i].items;
    jobs += ms[i].chunks;
    trims += ms[i].trims;
  }
  hkc_pool_trim();
  printf("backend %s masters %d regions %ld items %ld team-jobs %ld trims %ld retired %llu pool %d violations %ld\n",
         HKC_SYNC_BACKEND, nm, regions, items, jobs, trims, (unsigned long long)hkc_pool.retired,
         hkc_pool.size, bad);
  return bad != 0;
}
