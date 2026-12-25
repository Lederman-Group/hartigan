/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026, Roy R. Lederman
 * Fork with the condition-variable fallback waits.  The
 * buckets of _hk_sync.h are static, one set per translation unit, like the
 * core modules (_core_*, _hwext) and the pool module (_hk_threads) of the
 * package.  This file is the "core module"; fork_condvar_pool.c is the
 * "pool module" (it holds the pool and its pthread_atfork handlers).
 *
 * A helper thread enters the critical section of the bucket of a word in
 * this translation unit and stays there; the main thread forks.  The child
 * must be able to wait / wake on that word (and run a pool region whose
 * team waits use this unit's buckets); without the pthread_atfork handlers
 * the child would inherit the locked mutex and hang.  alarm() turns a hang into a failure.
 *
 *   fork_condvar <rounds>     exit 0: every child finished */
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>
#include "_hk_pool.h"
#include "_hk_team.h"

static volatile uint32_t word;
static volatile int holding, release;

/* stays inside the critical section of word's bucket until released */
static void* holder(void* a) {
  unsigned b = hkc_cv_bucket(&word);
  (void)a;
  hkc_cv_init();
  HKC_CV_LOCK(b);
  __atomic_store_n(&holding, 1, __ATOMIC_SEQ_CST);
  while (!__atomic_load_n(&release, __ATOMIC_SEQ_CST)) usleep(100);
  HKC_CV_UNLOCK(b);
  return NULL;
}

typedef struct {
  hkc_team team;
  int64_t sum;
} Reg;
static void region(void* a, int tid, int nt) {
  Reg* r = (Reg*)a;
  int64_t ch;
  unsigned bo = 0;
  int k;
  (void)nt;
  if (tid == 0) {
    for (k = 0; k < 20; ++k) {
      hkc_team_publish(&r->team, 8);
      while (hkc_team_claim(&r->team, &ch) == 1) {
        __atomic_add_fetch(&r->sum, ch, __ATOMIC_RELAXED);
        hkc_team_done(&r->team);
      }
      hkc_team_wait(&r->team);
    }
    hkc_team_stop(&r->team);
    return;
  }
  for (;;) {
    int c = hkc_team_claim(&r->team, &ch);
    if (c < 0) return;
    if (c == 0) {
      hkc_team_idle(&r->team, &bo);
      continue;
    }
    bo = 0;
    __atomic_add_fetch(&r->sum, ch, __ATOMIC_RELAXED);
    hkc_team_done(&r->team);
  }
}

const void* fork_condvar_pool_api(void);

int main(int argc, char** argv) {
  int rounds = argc > 1 ? atoi(argv[1]) : 20, i, bad = 0;
  if (hkc_pool_bind(fork_condvar_pool_api()) != 0) return 2;
  for (i = 0; i < rounds; ++i) {
    pthread_t th;
    pid_t pid;
    int st;
    holding = 0;
    release = 0;
    pthread_create(&th, NULL, holder, NULL);
    while (!__atomic_load_n(&holding, __ATOMIC_SEQ_CST)) usleep(50);
    pid = fork();
    if (pid == 0) {
      Reg r;
      alarm(10);
      hkc_cv_wake(&word);                 /* this unit's bucket of `word` */
      hkc_team_init(&r.team);
      r.sum = 0;
      hkc_parallel(4, region, &r);        /* team waits in this unit */
      _exit(r.sum == 20 * 28 ? 0 : 3);
    }
    __atomic_store_n(&release, 1, __ATOMIC_SEQ_CST);
    pthread_join(th, NULL);
    if (waitpid(pid, &st, 0) != pid || !WIFEXITED(st) || WEXITSTATUS(st) != 0) {
      fprintf(stderr, "child %d: %s %d\n", i, WIFSIGNALED(st) ? "signal" : "exit",
              WIFSIGNALED(st) ? WTERMSIG(st) : WEXITSTATUS(st));
      ++bad;
    }
  }
  printf("fork_condvar: %d rounds, %d failed\n", rounds, bad);
  return bad != 0;
}
