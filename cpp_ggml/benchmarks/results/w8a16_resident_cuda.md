# W8A16 resident evidence (cuda)

- geometry: S=2, 336x512, fixed 11 passes, fast profile
- gguf: `models/gguf/loopmap-f16.gguf`

| arm | weight buffer GB | W8A16 INT8 GB | device used GB | best ms |
|---|---:|---:|---:|---:|
| resident | 1.857 | 0.965 | 4.988 | 198.7 |
| oldstage | 2.915 | 0.000 | 6.008 | 191.5 |
| noq | 2.915 | 0.000 | 6.000 | 187.9 |
| mmq | 1.857 | 0.965 | 4.966 | 293.7 |

Controlled single-pass memory run (back-to-back, same process state): device free +**1.059 GB** (weight buffer +1.058 GB).

Main arms (11 passes) vs `--no-quantize-weights`: **1.058 GB** weight-buffer saving; the device-used column also sees other GPU processes and is not used as the memory claim.

| metric | resident vs old staging max_rel | mean_rel | rms_rel | max_abs_rel | bit_exact |
|---|---:|---:|---:|---:|---|
| signal | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | yes |
| pose_enc | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | yes |
| c2w | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | yes |
| intrinsics | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | yes |
| depth | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | yes |
| points | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | yes |

Resident-vs-old-staging gate: **PASS** (required bit-exact (max_rel == 0, all six metrics + K_stop); numeric_bit_exact=True, k_stop_equal=True).

| metric | MMQ vs exact max_rel | mean_rel |
|---|---:|---:|
| signal | 4.224e-02 | 1.062e-02 |
| pose_enc | 1.110e-02 | 2.143e-03 |
| c2w | 2.241e-01 | 2.363e-02 |
| intrinsics | 3.116e-04 | 3.996e-05 |
| depth | 2.775e-03 | 6.483e-04 |
| points | 1.807e-01 | 3.298e-03 |
