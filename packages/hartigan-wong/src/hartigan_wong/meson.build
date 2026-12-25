# SPDX-License-Identifier: MIT
py.extension_module(
  '_engine',
  '_engine.pyx',
  c_args: exact_fp_args,
  cython_args: ['-X', 'language_level=3'],
  install: true,
  subdir: 'hartigan_wong',
)

py.install_sources(
  [
    '__init__.py',
    '_api.py',
    '_flavours.py',
    '_rules.py',
    '_testkit_adapters.py',
    'engine.py',
    '_engine.pyi',
    'py.typed',
  ],
  subdir: 'hartigan_wong',
)
