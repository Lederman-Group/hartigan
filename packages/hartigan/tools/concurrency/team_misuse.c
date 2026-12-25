/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026, Roy R. Lederman
 * The HKC_TEAM_DEBUG checks of _hk_team.h's usage rules (build with
 * -DHKC_TEAM_DEBUG).  `team_misuse ok` runs a correct publish/claim/wait
 * sequence and exits 0; every other mode breaks one rule and must abort with
 * "usage rule violated". */
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include "_hk_team.h"

static hkc_team T;

static void run_job(int64_t n) {
  int64_t ch;
  hkc_team_publish(&T, n);
  while (hkc_team_claim(&T, &ch) == 1) hkc_team_done(&T);
  hkc_team_wait(&T);
}

static void* foreign_publish(void* arg) {
  (void)arg;
  hkc_team_publish(&T, 1); /* rule 1: not the master */
  return NULL;
}

int main(int argc, char** argv) {
  const char* mode = argc > 1 ? argv[1] : "ok";
  pthread_t th;
  hkc_team_init(&T);
  if (!strcmp(mode, "ok")) {
    run_job(3);
    run_job(0);
    run_job(5);
  } else if (!strcmp(mode, "double_publish")) {
    hkc_team_publish(&T, 2);
    hkc_team_publish(&T, 2);
  } else if (!strcmp(mode, "stop_pending")) {
    hkc_team_publish(&T, 2);
    hkc_team_stop(&T);
    return 0;
  } else if (!strcmp(mode, "wait_unpublished")) {
    hkc_team_wait(&T);
  } else if (!strcmp(mode, "nchunks_range")) {
    hkc_team_publish(&T, -1);
  } else if (!strcmp(mode, "claim_outside")) {
    int64_t ch;
    run_job(1);
    hkc_team_claim(&T, &ch); /* master claims after the wait */
  } else if (!strcmp(mode, "foreign_publish")) {
    pthread_create(&th, NULL, foreign_publish, NULL);
    pthread_join(th, NULL);
  } else {
    fprintf(stderr, "unknown mode %s\n", mode);
    return 2;
  }
  hkc_team_stop(&T);
  printf("ok\n");
  return 0;
}
