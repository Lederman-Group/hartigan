#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
# Concurrency checks of the native thread team (src/hartigan/_hk_sync.h:
# atomics, OS waits, event count; _hk_team.h: the team protocol; _hk_pool.h:
# the persistent thread pool), Linux.  Called by tests/test_team_protocol.py
# and meant for a Linux continuous-integration job:
#
#   tools/concurrency/run_checks.sh [all|misuse|stress|fork|tsan|genmc|cross|
#                                    package_debug|package_condvar] [outdir]
#
#   misuse  : HKC_TEAM_DEBUG build; every usage-rule violation aborts, a
#             correct sequence passes
#   stress  : delay-injected headers (delay_header.py), -O2, HKC_TEAM_DEBUG:
#             team_stress (team sizes 2..16 x up to 200 jobs of 0..40 chunks
#             per round) and pool_stress (3 masters opening plain regions,
#             dynamic loops, team regions and trims concurrently), the latter
#             with the futex waits, with the condition-variable fallback and
#             with at most 2 idle workers kept (most region ends retire
#             workers, the shrink policy)
#   fork    : fork_condvar.c + fork_condvar_pool.c, condition-variable waits:
#             a thread of the parent sits in the critical section of a
#             bucket of the "core module" translation unit while another
#             thread forks; the child must wait / wake and run a team region
#             on the pool of the "pool module" unit (a hang is
#             turned into a failure by alarm())
#   tsan    : the same under ThreadSanitizer (skipped if the compiler lacks it)
#   genmc   : model checking with GenMC (RC11 and IMM, --check-liveness: a
#             lost wake-up is a waiter blocked forever) of the unmodified
#             headers (team_genmc.c, pool_genmc.c), plus weakened variants
#             that must fail (skipped if no `genmc` on PATH and $GENMC unset).
#             Two models of the OS wait: the headers' own (spin until the
#             word changes; checks the user-space protocol) and a faithful
#             futex model (genmc_futex.py: kernel queue under a bucket lock,
#             a wake with nobody queued is lost), which also rejects a
#             missing, misplaced or wake-one notify.  Each run
#             is limited to $GENMC_TIMEOUT s (default 1800): a correct
#             configuration that does not finish prints "TIMEOUT" (no error
#             found so far; not a failure), a weakened variant that is not
#             detected in time is a failure.  Configurations: GENMC_*_CONFIGS.
#   cross   : compile check of the Windows / macOS / Linux-ARM64 branches
#             with zig (check_cross.sh; skipped if `zig` is unavailable);
#             `windows` is an alias
#   package_debug : build the package with -Dteam_debug=true (baseline
#             variant only) into $out/site and run the thread-count
#             reproducibility and fork tests against it (minutes; not in `all`)
#   package_condvar : the same with -Dsync_condvar=true (the portable
#             condition-variable waits instead of futex; not in `all`)
#
# Exit status: 0 = all selected checks passed or were skipped (a line
# "SKIP <check>: <reason>" is printed), 1 = a check failed.
set -u
here=$(cd "$(dirname "$0")" && pwd)
src=$here/../../src/hartigan
what=${1:-all}
out=${2:-$(mktemp -d "${TMPDIR:-/tmp}/hkc_team.XXXXXX")}
CC=${CC:-cc}
ROUNDS=${HKC_STRESS_ROUNDS:-300}
SEEDS=${HKC_STRESS_SEEDS:-3}
mkdir -p "$out"
fail=0
tmo=0
say() { echo "$@"; }
HDRS="_hk_sync.h _hk_team.h _hk_pool.h"

prep() {  # plain and delay-injected copies of the headers
  mkdir -p "$out/delay" "$out/plain"
  for h in $HDRS; do cp "$src/$h" "$out/plain/$h"; done
  python3 "$here/delay_header.py" "$src" "$out/delay"
}

check_misuse() {
  $CC -O1 -g -DHKC_TEAM_DEBUG -I"$out/plain" "$here/team_misuse.c" -o "$out/misuse" -lpthread || { say "FAIL misuse: build"; fail=1; return; }
  if ! "$out/misuse" ok > /dev/null; then say "FAIL misuse: correct sequence rejected"; fail=1; fi
  for m in double_publish stop_pending wait_unpublished nchunks_range claim_outside foreign_publish; do
    if ( ulimit -c 0; exec "$out/misuse" $m ) > /dev/null 2> "$out/misuse_$m.err"; then
      say "FAIL misuse: $m not detected"; fail=1
    elif ! grep -q "usage rule violated" "$out/misuse_$m.err"; then
      say "FAIL misuse: $m crashed without the check's message"; fail=1
    fi
  done 2> /dev/null
  [ $fail = 0 ] && say "PASS misuse (6 violations detected, correct sequence accepted)"
}

stress_one() {  # label binary args...
  local label=$1 bin=$2; shift 2
  local r
  r=$("$bin" "$@" 2>&1 | tail -1)
  case "$r" in
    *"violations 0") say "PASS $label: $r" ;;
    *) say "FAIL $label: $r"; fail=1 ;;
  esac
}

check_stress() {
  $CC -O2 -DHKC_STRESS -DHKC_TEAM_DEBUG -I"$out/delay" "$here/team_stress.c" -o "$out/stress" -lpthread || { say "FAIL stress: build"; fail=1; return; }
  $CC -O2 -DHKC_STRESS -DHKC_TEAM_DEBUG -I"$out/delay" "$here/pool_stress.c" -o "$out/pool_stress" -lpthread || { say "FAIL stress: pool build"; fail=1; return; }
  $CC -O2 -DHKC_STRESS -DHKC_TEAM_DEBUG -DHKC_SYNC_CONDVAR -I"$out/delay" "$here/pool_stress.c" -o "$out/pool_stress_cv" -lpthread || { say "FAIL stress: pool condvar build"; fail=1; return; }
  # keep at most 2 idle workers: most region ends retire workers
  $CC -O2 -DHKC_STRESS -DHKC_TEAM_DEBUG -DHKC_POOL_KEEP_IDLE=2 -I"$out/delay" "$here/pool_stress.c" -o "$out/pool_stress_keep2" -lpthread || { say "FAIL stress: pool keep2 build"; fail=1; return; }
  local s
  for s in $(seq 1 "$SEEDS"); do
    stress_one "stress team seed $s" "$out/stress" "$ROUNDS" "$s"
    stress_one "stress pool seed $s" "$out/pool_stress" $((ROUNDS * 4)) "$s" 3
    stress_one "stress pool condvar seed $s" "$out/pool_stress_cv" $((ROUNDS * 4)) "$s" 3
    stress_one "stress pool keep2 seed $s" "$out/pool_stress_keep2" $((ROUNDS * 4)) "$s" 3
  done
}

check_tsan() {
  if ! echo 'int main(void){return 0;}' | $CC -fsanitize=thread -x c - -o "$out/tsan_probe" 2>/dev/null; then
    say "SKIP tsan: $CC has no -fsanitize=thread"; return
  fi
  local T="-O1 -g -fsanitize=thread -DHKC_STRESS -DHKC_TEAM_DEBUG -I$out/delay"
  $CC $T "$here/team_stress.c" -o "$out/stress_tsan" -lpthread || { say "FAIL tsan: build"; fail=1; return; }
  $CC $T "$here/pool_stress.c" -o "$out/pool_tsan" -lpthread || { say "FAIL tsan: pool build"; fail=1; return; }
  $CC $T -DHKC_SYNC_CONDVAR "$here/pool_stress.c" -o "$out/pool_tsan_cv" -lpthread || { say "FAIL tsan: pool condvar build"; fail=1; return; }
  $CC $T -DHKC_POOL_KEEP_IDLE=2 "$here/pool_stress.c" -o "$out/pool_tsan_keep2" -lpthread || { say "FAIL tsan: pool keep2 build"; fail=1; return; }
  local s log b args
  for s in $(seq 1 "$SEEDS"); do
    for b in stress_tsan pool_tsan pool_tsan_cv pool_tsan_keep2; do
      log="$out/${b}_$s.txt"
      if [ $b = stress_tsan ]; then args="$((ROUNDS / 3 + 1)) $s"; else args="$((ROUNDS / 2 + 1)) $s 3"; fi
      TSAN_OPTIONS="halt_on_error=0 report_signal_unsafe=0 exitcode=66" "$out/$b" $args > "$log" 2>&1
      if grep -q "WARNING: ThreadSanitizer" "$log" || ! grep -q "violations 0" "$log"; then
        say "FAIL tsan $b seed $s (see $log)"; fail=1
      else
        say "PASS tsan $b seed $s: $(tail -1 "$log")"
      fi
    done
  done
}

genmc_variant() {  # name python-transform: writes $v/name/ with the 3 headers
  local name=$1 code=$2
  mkdir -p "$v/$name"
  python3 - "$src" "$v/$name" "$code" <<'PY' || { say "FAIL genmc variant $name: the transform did not apply"; fail=1; return 1; }
import sys
from pathlib import Path
src, dst, code = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
files = {h: (src / h).read_text() for h in ("_hk_sync.h", "_hk_team.h", "_hk_pool.h")}
def sub(h, a, b, count=1):
    s = files[h]
    assert s.count(a) >= 1, (h, a)
    files[h] = s.replace(a, b) if count == 0 else s.replace(a, b, count)
exec(code)
for h, s in files.items():
    (dst / h).write_text(s)
PY
}

genmc_run() {  # label expect(ok|fail) incdir defs... -- file
  local label=$1 expect=$2 inc=$3; shift 3
  local mm r rc t0 dt lim=${GENMC_TIMEOUT:-1800}
  for mm in rc11 imm; do
    t0=$(date +%s)
    r=$(timeout "$lim" "$G" --disable-estimation --check-liveness --$mm -- -I"$inc" $GF "$@" 2>&1)
    rc=$?
    dt=$(( $(date +%s) - t0 ))
    if [ "$expect" = ok ]; then
      if echo "$r" | grep -q "No errors were detected"; then
        say "PASS genmc $mm $label: $(echo "$r" | grep -o 'complete executions explored: [0-9]*') (${dt} s)"
      elif [ $rc = 124 ] && ! echo "$r" | grep -q "^Error"; then
        say "TIMEOUT genmc $mm $label: no error found in ${lim} s (not a failure)"; tmo=$((tmo + 1))
      else
        say "FAIL genmc $mm $label: $(echo "$r" | grep -E 'Error|error' | head -2 | tr '\n' ' ')"; fail=1
      fi
    else
      if echo "$r" | grep -q "^Error"; then
        say "PASS genmc $mm $label detected: $(echo "$r" | grep -m1 '^Error') (${dt} s)"
      elif [ $rc = 124 ]; then
        say "FAIL genmc $mm: weakened variant $label not detected within ${lim} s"; fail=1
      else
        say "FAIL genmc $mm: weakened variant $label not detected"; fail=1
      fi
    fi
  done
}

check_genmc() {
  G=${GENMC:-$(command -v genmc || true)}
  if [ -z "$G" ] || [ ! -x "$G" ]; then say "SKIP genmc: no genmc binary (set GENMC or put genmc on PATH)"; return; fi
  v="$out/genmc"; mkdir -p "$v"
  # every wait goes straight to the event count; the modelled OS wait is a
  # side-effect-free spin (_hk_sync.h, HKC_GENMC)
  GF="-DHKC_GENMC -DHKC_SPIN_ROUNDS=0 -DHKC_YIELD_ROUNDS=0"
  local cfg
  # 1. the team protocol alone (spin-only configurations; waits are pure spins)
  for cfg in ${GENMC_PROTO_CONFIGS:-"1:1,2" "1:2,1,3" "2:1,2" "2:2,1" "3:1,1"}; do
    genmc_run "team protocol NW=${cfg%%:*} JOBS=${cfg#*:}" ok "$out/plain" -DHKC_GENMC_NOBLOCK -DNW=${cfg%%:*} -DJOBS=${cfg#*:} "$here/team_genmc.c"
  done
  # 2. the team with its blocking waits (event counts; the state space grows
  #    fast, hence one worker)
  for cfg in ${GENMC_TEAM_CONFIGS:-"1:1" "1:1,2"}; do
    genmc_run "team blocking NW=${cfg%%:*} JOBS=${cfg#*:}" ok "$out/plain" -DNW=${cfg%%:*} -DJOBS=${cfg#*:} "$here/team_genmc.c"
  done
  # 3. the pool's region start / join / trim with blocking waits
  for cfg in ${GENMC_POOL_CONFIGS:-"2:1" "2:2" "3:1"}; do
    genmc_run "pool NT=${cfg%%:*} NREG=${cfg#*:}" ok "$out/plain" -DNT=${cfg%%:*} -DNREG=${cfg#*:} "$here/pool_genmc.c"
  done
  # the shrink policy: no idle worker kept, every region end retires its
  # workers (stop, join, free) while the next region may create new ones
  genmc_run "pool NT=2 NREG=1 keep=0" ok "$out/plain" -DHKC_POOL_KEEP_IDLE=0 -DNT=2 -DNREG=1 "$here/pool_genmc.c"
  # weakened variants the checker must catch
  genmc_variant done_add_relaxed 'sub("_hk_sync.h", "__atomic_add_fetch(p, v, __ATOMIC_RELEASE)", "__atomic_add_fetch(p, v, __ATOMIC_RELAXED)")' &&
    genmc_run done_add_relaxed fail "$v/done_add_relaxed" -DHKC_GENMC_NOBLOCK -DNW=1 -DJOBS=1,2 "$here/team_genmc.c"
  genmc_variant publish_relaxed 'sub("_hk_sync.h", "__atomic_store_n(p, v, __ATOMIC_RELEASE)", "__atomic_store_n(p, v, __ATOMIC_RELAXED)", 0)' &&
    genmc_run publish_relaxed fail "$v/publish_relaxed" -DHKC_GENMC_NOBLOCK -DNW=1 -DJOBS=1,2 "$here/team_genmc.c"
  # notify reads the waiter count with a plain load: store buffering loses
  # wake-ups (a fence-less Dekker)
  genmc_variant notify_load 'sub("_hk_sync.h", "if (hkc_aadd32(&e->nwait, 0) != 0) {", "if (hkc_ald32_relaxed(&e->nwait) != 0) {")' &&
    genmc_run notify_load fail "$v/notify_load" -DNT=2 -DNREG=1 "$here/pool_genmc.c"
  # a registration flag that the notifier clears (instead of a count the
  # waiter decrements): an older notify can consume a registration
  genmc_variant evc_flag '
sub("_hk_sync.h", """HKC_INLINE uint32_t hkc_evc_prepare(hkc_evc* e) {
  hkc_aadd32(&e->nwait, 1);""", """HKC_INLINE uint32_t hkc_evc_prepare(hkc_evc* e) {
  hkc_aadd32(&e->nwait, 1 - (int32_t)hkc_ald32(&e->nwait));""")
sub("_hk_sync.h", "HKC_INLINE void hkc_evc_cancel(hkc_evc* e) { hkc_aadd32(&e->nwait, -1); }", "HKC_INLINE void hkc_evc_cancel(hkc_evc* e) { (void)e; }")
sub("_hk_sync.h", """#endif
  hkc_aadd32(&e->nwait, -1);
}""", """#endif
}""")
sub("_hk_sync.h", "if (hkc_aadd32(&e->nwait, 0) != 0) {", "if (__atomic_exchange_n(&e->nwait, 0, __ATOMIC_SEQ_CST) != 0) {")
' && genmc_run evc_flag fail "$v/evc_flag" -DNT=2 -DNREG=1 "$here/pool_genmc.c"
  # 4. the futex model of the OS wait (genmc_futex.py): the unmodified
  #    protocol must pass; a missing wake, a wake before the bump and a
  #    wake-one stop must be rejected (the spin model above accepts them)
  local fx
  for fx in model no_wake wake_before stop_wake_one; do
    python3 "$here/genmc_futex.py" "$src" "$v/fx_$fx" $([ $fx = model ] || echo $fx) \
      || { say "FAIL genmc futex model $fx: the transform did not apply"; fail=1; return; }
  done
  for cfg in ${GENMC_FX_TEAM_CONFIGS:-"1:1" "1:1,2"}; do
    genmc_run "futex team NW=${cfg%%:*} JOBS=${cfg#*:}" ok "$v/fx_model" -DNW=${cfg%%:*} -DJOBS=${cfg#*:} "$here/team_genmc.c"
  done
  for cfg in ${GENMC_FX_POOL_CONFIGS:-"2:1" "2:2"}; do
    genmc_run "futex pool NT=${cfg%%:*} NREG=${cfg#*:}" ok "$v/fx_model" -DNT=${cfg%%:*} -DNREG=${cfg#*:} "$here/pool_genmc.c"
  done
  genmc_run "futex pool NT=2 NREG=1 keep=0" ok "$v/fx_model" -DHKC_POOL_KEEP_IDLE=0 -DNT=2 -DNREG=1 "$here/pool_genmc.c"
  genmc_run "futex no_wake" fail "$v/fx_no_wake" -DNT=2 -DNREG=1 "$here/pool_genmc.c"
  genmc_run "futex wake_before" fail "$v/fx_wake_before" -DNT=2 -DNREG=1 "$here/pool_genmc.c"
  genmc_run "futex stop_wake_one" fail "$v/fx_stop_wake_one" -DNW=2 -DJOBS=1 "$here/team_genmc.c"
}

check_package_debug() {  # [condvar]
  local pkg=$here/../.. py=${PYTHON:-python3} mode=${1:-debug}
  local args="-Csetup-args=-Dteam_debug=true -Csetup-args=-Disa_variants=false"
  [ "$mode" = condvar ] && args="$args -Csetup-args=-Dsync_condvar=true"
  local name=package_$mode
  # the build tools (meson, ninja, cython) of $py's environment, as when that environment is active
  local bindir; bindir=$(dirname "$(command -v "$py")")
  if ! PATH="$bindir:$PATH" "$py" -m pip install --no-deps --no-build-isolation --target "$out/site_$mode" \
       $args -Cbuild-dir="$out/build_$mode" "$pkg" > "$out/${name}_build.log" 2>&1; then
    say "FAIL $name: build (see $out/${name}_build.log)"; fail=1; return
  fi
  # import that build, not an editable/installed one
  if HKC_DEBUG_SITE="$out/site_$mode" HKC_MODE="$mode" "$py" - "$pkg/tests" > "$out/$name.log" 2>&1 <<'PY'
import os, sys
site = os.environ["HKC_DEBUG_SITE"]
sys.meta_path[:] = [f for f in sys.meta_path if type(f).__module__ != "_hartigan_editable_loader"]
sys.path.insert(0, site)
import hartigan
from hartigan import _hk_threads
assert hartigan.__file__.startswith(site), hartigan.__file__
if os.environ["HKC_MODE"] == "condvar":
    assert _hk_threads.SYNC_BACKEND == "condvar", _hk_threads.SYNC_BACKEND
print("backend", _hk_threads.SYNC_BACKEND)
import pytest
sys.exit(pytest.main([sys.argv[1] + "/test_threads.py", sys.argv[1] + "/test_invariance.py",
                      "-q", "-p", "no:cacheprovider",
                      "-k", "thread or deterministic or regions or fork or pool or concurrent",
                      "-m", "slow or not slow"]))
PY
  then
    say "PASS $name: $(grep -m1 '^backend' "$out/$name.log"); $(tail -1 "$out/$name.log")"
  else
    say "FAIL $name (see $out/$name.log): $(tail -1 "$out/$name.log")"; fail=1
  fi
}

check_fork() {
  $CC -O2 -DHKC_SYNC_CONDVAR -I"$out/plain" "$here/fork_condvar.c" "$here/fork_condvar_pool.c" \
      -o "$out/fork_condvar" -lpthread || { say "FAIL fork: build"; fail=1; return; }
  local r
  if r=$(timeout 600 "$out/fork_condvar" 20 2>&1); then
    say "PASS fork condvar: $r"
  else
    say "FAIL fork condvar: $r"; fail=1
  fi
}

check_cross() {
  if ! "$here/check_cross.sh" "$out/cross"; then fail=1; fi
}

prep
case "$what" in
  all) check_misuse; check_stress; check_fork; check_tsan; check_genmc; check_cross ;;
  misuse) check_misuse ;;
  stress) check_stress ;;
  fork) check_fork ;;
  tsan) check_tsan ;;
  genmc) check_genmc ;;
  cross|windows) check_cross ;;
  package_debug) check_package_debug ;;
  package_condvar) check_package_debug condvar ;;
  *) echo "unknown check $what"; exit 2 ;;
esac
[ $tmo = 0 ] || echo "$tmo model-checking run(s) hit the time limit without an error (TIMEOUT)"
[ $fail = 0 ] && echo "ALL PASSED (or skipped)" || echo "SOME CHECKS FAILED"
exit $fail
