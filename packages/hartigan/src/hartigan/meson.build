# SPDX-License-Identifier: MIT
variants = [['baseline', []]]
team_args = (get_option('team_debug') ? ['-DHKC_TEAM_DEBUG'] : []) + sync_args
if get_option('isa_variants') and host_machine.cpu_family() == 'x86_64' and cc.get_id() != 'msvc'
  foreach v : [['x86_64_v3', '-march=x86-64-v3'], ['x86_64_v4', '-march=x86-64-v4']]
    if cc.has_argument(v[1])
      variants += [[v[0], [v[1]]]]
    endif
  endforeach
endif

# the core is one Cython module made of _core.pyx and the parts it includes
# (_core_*.pxi, found through -I in the source directory)
cython_inc = ['-X', 'language_level=3', '-I', meson.current_source_dir()]
foreach v : variants
  # one copy of the Cython source per variant (the module name follows the
  # file name)
  src = fs.copyfile('_core.pyx', '_core_' + v[0] + '.pyx')
  py.extension_module(
    '_core_' + v[0],
    src,
    c_args: exact_fp_args + v[1] + team_args + ['-DHKC_VARIANT="' + v[0] + '"'],
    dependencies: [threads],
    include_directories: include_directories('.'),
    cython_args: cython_inc,
    install: true,
    subdir: 'hartigan',
  )
endforeach

# the thread pool (one per process, shared by the core variants through a
# capsule; exports the threadpoolctl hooks)
py.extension_module(
  '_hk_threads',
  '_hk_threads.pyx',
  c_args: sync_args,
  dependencies: [threads],
  include_directories: include_directories('.'),
  cython_args: ['-X', 'language_level=3'],
  install: true,
  subdir: 'hartigan',
)

# Hartigan-Wong with the extensions of the robust preset, one module per ISA
# variant like the core (_hwext = baseline): the decisions use the exact
# left-to-right sums, but the certified screen, the centre updates and the
# maxima vectorise
foreach v : variants
  if v[0] == 'baseline'
    hsrc = '_hwext.pyx'
    hname = '_hwext'
  else
    hname = '_hwext_' + v[0]
    hsrc = fs.copyfile('_hwext.pyx', hname + '.pyx')
  endif
  py.extension_module(
    hname,
    hsrc,
    c_args: exact_fp_args + v[1],
    include_directories: include_directories('.'),
    cython_args: ['-X', 'language_level=3'],
    install: true,
    subdir: 'hartigan',
  )
endforeach

py.install_sources(
  [
    '__init__.py',
    '_version.py',
    '_dispatch.py',
    '_hwcore.py',
    '_threads.py',
    '_kmeans.py',
    '_random.py',
    '_relocate.py',
    '_exact.py',
    '_hw.py',
    '_dev.py',
    '_backends.py',
    'backends.py',
    '_testkit_adapters.py',
    'reference.py',
    '_core.pyi',
    'py.typed',
  ],
  subdir: 'hartigan',
)
