# SPDX-License-Identifier: MIT
project(
  'hartigan-wong',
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

# Bit-exact IEEE-754 arithmetic is part of the contract (spec section 2):
# no fused multiply-add contraction, no fast-math, no x87 excess precision.
exact_fp_args = cc.get_supported_arguments(
  '-ffp-contract=off',
  '-fno-fast-math',
  '-fexcess-precision=standard',
)
if cc.get_id() == 'msvc'
  exact_fp_args += ['/fp:precise']
endif

subdir('src/hartigan_wong')
