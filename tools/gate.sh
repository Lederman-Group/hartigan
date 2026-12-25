#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
# The repository gate, keeping the evidence: every step's full output in
# <outdir>/<step>.log, pytest steps with -rfE (tracebacks of failures and
# errors in the log) and JUnit XML (<outdir>/<step>.xml); the hypothesis
# profiles print @reproduce_failure blobs.  A one-line summary per step goes
# to <outdir>/summary.txt.
#
#   tools/gate.sh <outdir> [python] [steps...]
#
# Steps (default: all but `concurrency`, which takes ~10 min, and
# `testkit_hartigan_gpu`, which needs a CUDA device):
#   testkit_hartigan testkit_hartigan_wong testkit_hartigan_gpu  (shared suite)
#   hartigan_all hartigan_wong_all hartigan_gpu_all testkit_own  (package
#       suites; hartigan_all includes the slow tests and check_estimator;
#       hartigan_gpu_all runs its GPU tests only on a CUDA device)
#   concurrency  (packages/hartigan/tools/concurrency/run_checks.sh all)
#
# More steps: $HK_GATE_EXTRA names a bash file sourced here that may define
# `run_extra <step>` (non-zero status for a step it does not know) and the
# array EXTRA_DEFAULT_STEPS (run before the default steps).
#
# Exit status: 0 if every step passed, 1 otherwise (failed steps listed).
set -u
out=${1:?outdir}; PY=${2:-python}; shift; [ $# -gt 0 ] && shift
mkdir -p "$out"; out=$(cd "$out" && pwd)
export TMPDIR=${TMPDIR:-/tmp}
REPO=$(cd "$(dirname "$0")/.." && pwd)
sum=$out/summary.txt; : > "$sum"
failed=()
step() {  # name, command...
  local name=$1; shift
  local t0=$(date +%s)
  ( "$@" ) > "$out/$name.log" 2>&1
  local rc=$?
  [ $rc -ne 0 ] && failed+=("$name")
  echo "$name (rc=$rc, $(( $(date +%s) - t0 )) s): $(grep -v '^\s*$' "$out/$name.log" | tail -1)" | tee -a "$sum"
}
pt() {  # name, cwd, pytest args...
  local name=$1 dir=$2; shift 2
  step "$name" bash -c "cd '$dir' && '$PY' -m pytest -q -p no:cacheprovider -rfE --junitxml='$out/$name.xml' $(printf '%q ' "$@")"
}
EXTRA_DEFAULT_STEPS=()
run_extra() { return 1; }
# shellcheck source=/dev/null
[ -n "${HK_GATE_EXTRA:-}" ] && source "$HK_GATE_EXTRA"
run() {  # name
  case $1 in
    testkit_hartigan)      pt $1 "$TMPDIR" --pyargs hartigan_testkit.tests --hk-impl 'hartigan.*' ;;
    testkit_hartigan_wong) pt $1 "$TMPDIR" --pyargs hartigan_testkit.tests --hk-impl 'hartigan_wong.*' ;;
    testkit_hartigan_gpu)  pt $1 "$TMPDIR" --pyargs hartigan_testkit.tests --hk-impl 'hartigan_gpu.*' ;;
    hartigan_all)      pt $1 "$REPO/packages/hartigan" tests ;;
    hartigan_wong_all) pt $1 "$REPO/packages/hartigan-wong" tests ;;
    hartigan_gpu_all)  pt $1 "$REPO/packages/hartigan-gpu" tests ;;
    testkit_own)       pt $1 "$REPO/packages/hartigan-testkit" tests ;;
    concurrency) step $1 bash "$REPO/packages/hartigan/tools/concurrency/run_checks.sh" all "$out/concurrency" ;;
    *) run_extra "$1" || { echo "unknown step $1" >&2; exit 2; } ;;
  esac
}
cd "$REPO"
steps=("$@")
[ ${#steps[@]} -eq 0 ] && steps=("${EXTRA_DEFAULT_STEPS[@]}" testkit_hartigan testkit_hartigan_wong
  hartigan_all hartigan_wong_all hartigan_gpu_all testkit_own)
for s in "${steps[@]}"; do run "$s"; done
if [ ${#failed[@]} -gt 0 ]; then
  echo "FAILED: ${failed[*]}" | tee -a "$sum"
  exit 1
fi
echo DONE | tee -a "$sum"
