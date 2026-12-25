# Roadmap

Plans, not promises; the order may change.

* **Beyond the alphas**: releases of `hartigan`, `hartigan-wong`,
  `hartigan-gpu` and `hartigan-testkit` with wheels tested on Linux, macOS
  and Windows (the alphas have been tested on Linux x86-64 only).
* **Continuous integration**: GPU tests on a schedule (needs a GPU runner).
* **Documentation**: a hosted user guide, with examples of choosing between
  the algorithms.
* **Performance**: benchmarks at large `n` and `k` (CPU and GPU) published
  with the release.
* **Scope**: further backends through the `hartigan.backends` plug-in entry
  point; no plans to change the default results of existing algorithms.
