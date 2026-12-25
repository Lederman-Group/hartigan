#!/bin/bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Roy R. Lederman
# Compile-only check of the Windows and macOS branches of the thread-team
# headers (_hk_sync.h, _hk_team.h, _hk_pool.h) with zig's clang and its
# bundled MinGW-w64 / macOS libc headers (no Windows SDK, MSVC or Xcode here):
#   * MinGW x86-64 / ARM64 (GNU atomics, Win32 threads, WaitOnAddress), also
#     HKC_TEAM_DEBUG and the condition-variable fallback (SRWLOCK)
#   * clang-cl-like: _MSC_VER defined with a clang front end (GNU atomics,
#     __declspec(thread), Windows waits)
#   * the MSVC branch (Interlocked / ReadAcquire64 / WriteRelease64 / ...),
#     forced with HKC_TEAM_FORCE_INTERLOCKED, the SDK functions MinGW lacks
#     declared with their SDK signatures
#   * macOS x86-64 / ARM64 (pthreads, pthread_atfork, __ulock_wait, and
#     os_sync_wait_on_address when the SDK headers have it), and the
#     condition-variable fallback
# This is NOT a substitute for building and testing the Windows and macOS
# wheels natively.  Skips (exit 0) when zig is unavailable.
#   check_cross.sh [outdir]      ($ZIG overrides the zig binary)
here=$(cd "$(dirname "$0")" && pwd)
inc=$here/../../src/hartigan
out=${1:-$(mktemp -d "${TMPDIR:-/tmp}/hkc_cross.XXXXXX")}
Z=${ZIG:-$(command -v zig || true)}
if [ -z "$Z" ]; then echo "SKIP cross: zig not found (set ZIG)"; exit 0; fi
mkdir -p "$out"
export ZIG_GLOBAL_CACHE_DIR=${ZIG_GLOBAL_CACHE_DIR:-$out/zig-cache} ZIG_LOCAL_CACHE_DIR=${ZIG_LOCAL_CACHE_DIR:-$out/zig-cache}
W="-std=c11 -Wall -Wextra -Werror -Wno-unused-function -O2 -c"
rc=0
run() {  # name target flags...
  local name=$1 tgt=$2; shift 2
  if "$Z" cc -target "$tgt" $W "$@" -I"$inc" "$here/cross_smoke.c" -o "$out/$name.o" > "$out/$name.log" 2>&1; then
    echo "PASS cross $name ($tgt)"
  else
    echo "FAIL cross $name ($tgt):"; head -20 "$out/$name.log"; rc=1
  fi
}
run mingw_x64 x86_64-windows-gnu
run mingw_x64_debug x86_64-windows-gnu -DHKC_TEAM_DEBUG
run mingw_x64_condvar x86_64-windows-gnu -DHKC_SYNC_CONDVAR
run mingw_arm64 aarch64-windows-gnu
run clangcl_like_x64 x86_64-windows-gnu -fms-extensions -D_MSC_VER=1930
run interlocked_x64 x86_64-windows-gnu -DHKC_TEAM_FORCE_INTERLOCKED -DHKC_CHECK_ACQREL_SHIM
run interlocked_arm64 aarch64-windows-gnu -DHKC_TEAM_FORCE_INTERLOCKED -DHKC_CHECK_ACQREL_SHIM
run macos_x64 x86_64-macos
run macos_arm64 aarch64-macos
run macos_arm64_condvar aarch64-macos -DHKC_SYNC_CONDVAR
run linux_arm64 aarch64-linux-gnu
run linux_arm64_condvar aarch64-linux-gnu -DHKC_SYNC_CONDVAR
exit $rc
