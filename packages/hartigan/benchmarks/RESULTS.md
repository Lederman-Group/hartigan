# Benchmark results

Produced with `benchmarks/run_benchmarks.py` (a pre-release build of
hartigan 0.1.0a1): every method starts from the same greedy k-means++
centres (seeds 0, 1, 2; three repetitions), timings exclude the seeding,
inertia is the exact SSE of the returned labels.  scikit-learn runs with
`n_init=1, tol=0`.  Reproduce with

```bash
python benchmarks/run_benchmarks.py --suite all --reps 3 --threads 4 --out results/all.json
python benchmarks/run_benchmarks.py --report results/all.json
```

The raw data are in `results/all.json`.  The machine was a shared server,
so the times are indicative only (best and median of three).

## Summary of these runs

* **Quality.** From the same starts, the exact sequential engines (identical
  partitions, as designed) ended at an inertia at or below scikit-learn's
  Lloyd/Elkan on all six problems (−0.001 % to −0.8 %); `hogwild` within
  0.01 % of them, except on the 1e6 × 50 problem (equal to Lloyd's).
  `hartigan-wong` and `smartigan*` follow other trajectories: lower than
  Lloyd's on five problems and on all six respectively, `hartigan-wong`
  +0.3 % on the 20k blobs.  `relocate=True` gave the lowest inertia on
  four problems (up to −5 %) and tied on the other two.  These are single problems and three seeds,
  not a general ranking; Hartigan's fixed points are a subset of Lloyd's, so
  from the same start it often, but not always, ends lower.
* **Speed (4 threads).** On the small problems every method takes
  milliseconds.  On 2e5 × 128 hogwild was fastest (best 1.2 s; Lloyd 1.5 s,
  sequential 1.9 s); on 1e6 × 50 (float32) Lloyd was fastest (5.7 s;
  hogwild 6.0 s, hartigan-wong 7.1 s, sequential 10.2 s).
* The naive NumPy Hartigan (the textbook per-point loop) is about 60× slower
  than the compiled sequential engine on digits.

## Tables

Machine: x86-64 server (shared) (4 threads), Python 3.11.18, hartigan 0.1.0a1 (pre-release build) [_core_x86_64_v4], scikit-learn 1.9.1, NumPy 2.4.6.


**iris** (n=150, d=4, k=3; toy; k-means++ seeding 0.001s)

| method | best time [s] | median time [s] | mean inertia | rel. to sklearn-lloyd | median iters |
|---|---:|---:|---:|---:|---:|
| sklearn-lloyd | 0.001 | 0.002 | 7.885285e+01 | 1.00000 | 4 |
| sklearn-elkan | 0.001 | 0.002 | 7.885285e+01 | 1.00000 | 4 |
| hartigan-sequential | 0.001 | 0.001 | 7.885144e+01 | 0.99998 | 3 |
| hartigan-sequential-pointwise | 0.001 | 0.001 | 7.885144e+01 | 0.99998 | 3 |
| hartigan-sequential-relocate | 0.003 | 0.003 | 7.885144e+01 | 0.99998 | 3 |
| hartigan-hartigan-wong | 0.001 | 0.001 | 7.885144e+01 | 0.99998 | 2 |
| hartigan-hogwild | 0.001 | 0.001 | 7.885144e+01 | 0.99998 | 7 |
| hartigan-smartigan* | 0.001 | 0.001 | 7.885144e+01 | 0.99998 | 21 |
| naive-numpy-hartigan | 0.008 | 0.009 | 7.885144e+01 | 0.99998 | 3 |

**digits** (n=1797, d=64, k=10; toy; k-means++ seeding 0.002s)

| method | best time [s] | median time [s] | mean inertia | rel. to sklearn-lloyd | median iters |
|---|---:|---:|---:|---:|---:|
| sklearn-lloyd | 0.003 | 0.003 | 1.193790e+06 | 1.00000 | 11 |
| sklearn-elkan | 0.004 | 0.004 | 1.193790e+06 | 1.00000 | 11 |
| hartigan-sequential | 0.004 | 0.005 | 1.183731e+06 | 0.99157 | 8 |
| hartigan-sequential-pointwise | 0.005 | 0.005 | 1.183731e+06 | 0.99157 | 8 |
| hartigan-sequential-relocate | 0.015 | 0.017 | 1.173563e+06 | 0.98306 | 12 |
| hartigan-hartigan-wong | 0.005 | 0.007 | 1.183726e+06 | 0.99157 | 4 |
| hartigan-hogwild | 0.004 | 0.005 | 1.183728e+06 | 0.99157 | 19 |
| hartigan-smartigan* | 0.014 | 0.014 | 1.174209e+06 | 0.98360 | 24 |
| naive-numpy-hartigan | 0.257 | 0.292 | 1.183731e+06 | 0.99157 | 8 |

**blobs-20k-16d-k20** (n=20000, d=16, k=20; synthetic, overlapping; k-means++ seeding 0.006s)

| method | best time [s] | median time [s] | mean inertia | rel. to sklearn-lloyd | median iters |
|---|---:|---:|---:|---:|---:|
| sklearn-lloyd | 0.011 | 0.011 | 3.289093e+05 | 1.00000 | 24 |
| sklearn-elkan | 0.025 | 0.026 | 3.289093e+05 | 1.00000 | 24 |
| hartigan-sequential | 0.042 | 0.050 | 3.269918e+05 | 0.99417 | 14 |
| hartigan-sequential-pointwise | 0.062 | 0.079 | 3.269918e+05 | 0.99417 | 14 |
| hartigan-sequential-relocate | 0.125 | 0.128 | 3.189945e+05 | 0.96986 | 22 |
| hartigan-hartigan-wong | 0.042 | 0.055 | 3.299264e+05 | 1.00309 | 5 |
| hartigan-hogwild | 0.029 | 0.032 | 3.269867e+05 | 0.99415 | 34 |
| hartigan-smartigan* | 0.175 | 0.175 | 3.276966e+05 | 0.99631 | 41 |

**highdim-2k-1000d-k8** (n=2000, d=1000, k=8; weak separation; k-means++ seeding 0.021s)

| method | best time [s] | median time [s] | mean inertia | rel. to sklearn-lloyd | median iters |
|---|---:|---:|---:|---:|---:|
| sklearn-lloyd | 0.019 | 0.019 | 2.001506e+06 | 1.00000 | 11 |
| sklearn-elkan | 0.029 | 0.033 | 2.001506e+06 | 1.00000 | 11 |
| hartigan-sequential | 0.046 | 0.052 | 1.990188e+06 | 0.99435 | 5 |
| hartigan-sequential-pointwise | 0.043 | 0.052 | 1.990188e+06 | 0.99435 | 5 |
| hartigan-sequential-relocate | 0.129 | 0.135 | 1.990188e+06 | 0.99435 | 5 |
| hartigan-hartigan-wong | 0.070 | 0.071 | 1.992553e+06 | 0.99553 | 3 |
| hartigan-hogwild | 0.038 | 0.038 | 1.990188e+06 | 0.99435 | 14 |
| hartigan-smartigan* | 0.233 | 0.234 | 1.992781e+06 | 0.99564 | 24 |

**synth-1M-50d-k64-f32** (n=1000000, d=50, k=64; float32; k-means++ seeding 1.940s)

| method | best time [s] | median time [s] | mean inertia | rel. to sklearn-lloyd | median iters |
|---|---:|---:|---:|---:|---:|
| sklearn-lloyd | 5.653 | 6.969 | 5.204219e+07 | 1.00000 | 161 |
| sklearn-elkan | 9.510 | 10.898 | 5.204221e+07 | 1.00000 | 189 |
| hartigan-sequential | 10.192 | 13.009 | 5.197320e+07 | 0.99867 | 140 |
| hartigan-sequential-pointwise | 18.749 | 18.929 | 5.197320e+07 | 0.99867 | 140 |
| hartigan-sequential-relocate | 18.052 | 20.705 | 4.999079e+07 | 0.96058 | 146 |
| hartigan-hartigan-wong | 7.120 | 9.141 | 5.183303e+07 | 0.99598 | 85 |
| hartigan-hogwild | 6.039 | 10.196 | 5.204201e+07 | 1.00000 | 550 |
| hartigan-smartigan* | 39.465 | 43.541 | 5.188013e+07 | 0.99689 | 155 |

**synth-200k-128d-k64** (n=200000, d=128, k=64; float64; k-means++ seeding 0.659s)

| method | best time [s] | median time [s] | mean inertia | rel. to sklearn-lloyd | median iters |
|---|---:|---:|---:|---:|---:|
| sklearn-lloyd | 1.498 | 1.988 | 2.693957e+07 | 1.00000 | 71 |
| sklearn-elkan | 1.568 | 1.916 | 2.693957e+07 | 1.00000 | 71 |
| hartigan-sequential | 1.924 | 2.336 | 2.693927e+07 | 0.99999 | 75 |
| hartigan-sequential-pointwise | 4.000 | 4.227 | 2.693927e+07 | 0.99999 | 75 |
| hartigan-sequential-relocate | 4.041 | 5.027 | 2.559843e+07 | 0.95022 | 98 |
| hartigan-hartigan-wong | 1.866 | 1.973 | 2.693927e+07 | 0.99999 | 3 |
| hartigan-hogwild | 1.246 | 1.756 | 2.693930e+07 | 0.99999 | 188 |
| hartigan-smartigan* | 10.818 | 10.834 | 2.683320e+07 | 0.99605 | 72 |
