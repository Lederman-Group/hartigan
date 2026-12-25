# SPDX-License-Identifier: MIT
project(
  'hartigan',
  'c', 'cython',
  version: '0.1.0a1',
  license: 'MIT',
  meson_version: '>= 1.1.0',
  default_options: [
    'buildtype=release',
    'b_ndebug=if-release',
    'c_std=c11',
  ],
)

cc = meson.get_compiler('c')
py = import('python').find_installation(pure: false)
fs = import('fs')

# Bit-exact IEEE-754 arithmetic is part of the contract: identical decisions
# across ISA variants and with the reference implementations.  No fused
# multiply-add contraction, no fast-math, no x87 excess precision.
exact_fp_args = cc.get_supported_arguments(
  '-ffp-contract=off',
  '-fno-fast-math',
  '-fexcess-precision=standard',
  # value-safe (no reassociation, no changed rounding): sqrt inlined without
  # the errno branch, if-conversion / vectorised conditionals allowed
  '-fno-math-errno',
  '-fno-trapping-math',
)
if cc.get_id() == 'msvc'
  exact_fp_args += ['/fp:precise']
endif

# Threads: the native thread pool (_hk_pool.h; pthreads or Win32 threads,
# blocking waits on futex / os_sync_wait_on_address / __ulock_wait /
# WaitOnAddress).  No OpenMP: no OpenMP runtime in any wheel.
threads = dependency('threads')
sync_args = get_option('sync_condvar') ? ['-DHKC_SYNC_CONDVAR'] : []

subdir('src/hartigan')
