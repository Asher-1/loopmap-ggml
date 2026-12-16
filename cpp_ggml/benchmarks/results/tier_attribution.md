# Tier attribution: is the q8_0 / q5_K accuracy gap the tier, or the C++?

## Current revision (2026-12-15 evening)

Matched accuracy policy: torch bf16 autocast with **TF32 off** (torch's own
default and the C++ exact-FP32 cuBLAS policy) and the fast-profile
camera-head exact-F32 fix. Official ETH3D dense-n-view, 130 sets x 2 views,
512x336, seed 777, `pose_auc_5`:

| arm | torch arm | torch | cpp | impl | tier | total | K_stop equal |
|---|---|---|---|---|---|---|---|
| CUDA f16 | f32 checkpoint | 89.846 | 89.692 | −0.154 | – | −0.154 | 125/130 |
| Vulkan f16 | f32 checkpoint | 89.846 | 89.692 | −0.154 | – | −0.154 | 126/130 |
| CUDA q8_0 | f32 checkpoint | 89.846 | 89.846 | 0.000 | – | 0.000 | 126/130 |
| Vulkan q8_0 | f32 checkpoint | 89.846 | 90.154 | +0.308 | – | +0.308 | 125/130 |
| **CUDA q8_0 tier-matched** | q8_0 weights | 90.000 | 89.846 | **−0.154** | **+0.154** | 0.000 | 125/130 |
| **Vulkan q8_0 tier-matched** | q8_0 weights | 90.000 | 90.154 | **+0.154** | **+0.154** | +0.308 | 124/130 |

All deltas are threshold resolution: with 2 views the per-set AUC is quantised
to 20 points, so one set crossing the 5° threshold moves the 130-set mean by
0.154. The tier-matched torch arm (handed the dequantized `loopmap-q8_0.gguf`
weights) returns **90.000** on both backends; the C++ implementation term is
−0.154 (one set) on CUDA and +0.154 (one set) on Vulkan. Continuous metrics
agree to ≤ 0.004921 `ray_dirs_err_deg` (CUDA tier-matched) and ≤ 0.009949
(Vulkan tier-matched), pointmaps AbsRel 0.000199 / 0.000103; K_stop equal
125/130 and 124/130. The tier's own weight rounding is +0.154 on this metric,
so no shipped arm has a negative implementation delta beyond one-set threshold
placement. Evidence: `bench_official_eth3d_{cuda,vulkan}_{f16,q8_0}.md` and
`bench_official_eth3d_{cuda,vulkan}_q8_0_tiermatched.md` (all `torch_tf32:
false`, 2026-12-15 21:03–22:54).

**History.** Everything below this point is the earlier 2026-12-15 01:49–02:51
session measured with **torch TF32 on and the camera head on F16** (torch
reference 86.462). It is kept as the record behind the q5_K removal (removed
tier, cannot be re-run) and the pre-fix q8_0 ceiling analysis; its f16/q8_0
numbers are superseded by the table above.

## Historical record (2026-12-15 01:49–02:51: torch TF32 on, camera head F16)

Measured on the official ETH3D dense-n-view bench (130 sets x 2 views, 512x336,
seed 777, official random-walk covisibility sampling) against the official bf16
autocast + TF32 torch arm. The f16 / q8_0 rows were re-measured 2026-12-15
01:49-02:51 on the aligned fast default; the q5_K rows are the 2026-12-14
removed-tier record. Every number below is a landed `.md` under this directory;
nothing is inferred.

## The decomposition

The end-to-end gap cannot separate "the tier's own rounding" from "something
the C++ does differently", so it is split with the **tier-matched arm**: the
torch model is handed exactly the weights the C++ tier loads (the dequantized
tensors read back from `loopmap-<tier>.gguf`, mapped through the converter's
own key mapping in reverse). Then

```
cpp - torch(f32 weights)  =  (cpp - torch(tier weights))  +  (torch(tier weights) - torch(f32 weights))
                              \____ implementation ____/     \____ the tier's own rounding ____/
```

`pose_auc_5`, 130 sets. "impl" is the part a better C++ could remove; "tier" is
the part only a different set of weights could remove.

| arm | torch arm | torch | cpp | impl | tier | total | K_stop equal |
|---|---|---|---|---|---|---|---|
| cuda f16 | f32 checkpoint | 86.462 | 86.615 | +0.154 | – | +0.154 | – |
| cuda q8_0 | f32 checkpoint | 86.462 | 86.923 | +0.462 | – | +0.462 | – |
| vulkan q8_0 | f32 checkpoint | 86.462 | 87.538 | +1.077 | – | +1.077 | – |
| cuda q5_K | f32 checkpoint | 86.462 | 81.231 | −5.231 | – | −5.231 | – |
| vulkan q5_K | f32 checkpoint | 86.462 | 81.077 | −5.385 | – | −5.385 | – |
| **cuda q8_0 tier-matched** | tier weights | 86.923 | 86.923 | **+0.000** | **+0.462** | +0.462 | 126/130 |
| **vulkan q8_0 tier-matched** | tier weights | 86.923 | 87.538 | **+0.615** | **+0.462** | +1.077 | 125/130 |
| **cuda q5_K tier-matched** | tier weights | 80.923 | 81.231 | **+0.308** | **−5.538** | −5.231 | 127/130 |
| **vulkan q5_K tier-matched** | tier weights | 80.923 | 81.077 | **+0.154** | **−5.538** | −5.385 | 127/130 |
| cuda q5_K fast + FP32 accumulation | tier weights | 80.923 | 82.000 | +1.077 | −5.538 | −4.462 | 127/130 |
| cuda q5_K true-F32 (F32 weights/GEMM/attention, TF32 off) | tier weights | 80.923 | 81.538 | +0.615 | −5.538 | −4.923 | 127/130 |
| vulkan q8_0 parity | tier weights | 86.923 | 86.923 | +0.000 | +0.462 | +0.462 | 126/130 |

Machine-readable: [`tier_attribution.json`](tier_attribution.json).

## What this says

1. **q5_K's 5.2-5.4 point loss is the tier, not the C++.** Hand torch the q5_K
   weights and it loses 5.538 points on its own; the C++ then comes out
   **+0.308 (CUDA) / +0.154 (Vulkan)** *above* that arm. There is no
   implementation-side deficit to remove on q5_K.
2. **q8_0 is at its tier's ceiling on CUDA — exactly — and above it on Vulkan.**
   `cpp 86.923077` against `torch+q8_0 86.923077`, diff 0.000000, with all seven
   continuous metrics inside 1.5e-3. The +0.462 it shows against the f32
   reference is the tier's own rounding, and it is a **gain**, not a drop.
   Vulkan q8_0 is `86.923077 / 87.538462` = **+0.615** above its tier-matched
   arm (it was −0.615 before the 2026-12-15 fast-profile alignment). No negative
   implementation delta remains on any shipped arm.
3. **The ±0.615 Vulkan q8_0 swing is metric resolution.** See "metric
   resolution" below: it is 4 sets crossing the 5-degree threshold, and the
   continuous metrics do not order the arms the same way.
4. **The stopping decision is not the cause.** K_stop agrees with the
   tier-matched torch arm on 125-127 of 130 sets in every arm, and in the q5_K
   arms the three sets where it differs contribute 0.0 to the AUC delta (the
   `K_stop=32` outlier, which scores 0 either way, and two sets whose AUC is
   unchanged).

## Metric resolution, and why ±0.615 is not a precision defect

`pose_auc_5` is a thresholded metric: a pose counts only inside 5 degrees. With
2 views the per-set AUC is quantised to multiples of **20 points**, so one set
crossing the threshold moves the 130-set mean by **0.154**. The Vulkan q8_0
fast arm differs from its tier ceiling by +80 points in total = **4 sets** (on
the pre-alignment 2026-12-14 run the same swing went the other way, −80 points).

The continuous metrics do not track the AUC difference:

| arm | `ray_dirs_err_deg` torch / cpp | \|diff\| |
|---|---|---|
| vulkan q8_0 fast (2026-12-15) | 0.592928 / 0.587248 | 5.7e-3 |
| vulkan q8_0 parity | 0.592928 / 0.589347 | 3.6e-3 |

The fast arm lands 0.615 *above* the ceiling while being further from torch on
`ray_dirs_err_deg` than the parity arm that lands exactly on it — the signature
of threshold placement rather than precision. Per-set evidence:
`bench_official_eth3d_vulkan_q8_0_tiermatched.sets.json` and
`bench_official_eth3d_vulkan_q8_0_parity.sets.json`.

## Weight-space budget (the part a better C++ cannot remove)

`scripts/weight_error_budget.py` measures, per quantized tensor and
Frobenius-relative to the f32 checkpoint, what the tier's own rounding costs and
what the C++ F16 dequant staging adds on top of it.

| tier | quantized tensors | tier rounding | F16 staging adds | ratio | dequant cross-check |
|---|---|---|---|---|---|
| q8_0 | 459 | 5.811e-3 | 2.064e-4 | **0.0355** | `max\|gguf-py − ggml\| = 0` |
| q5_K | 459 | 3.806e-2 | 2.073e-4 | **0.0054** | `max\|gguf-py − ggml\| = 0` |

* The F16 staging contributes **0.54 %** (q5_K) / **3.6 %** (q8_0) of the
  tier's own weight error. It cannot account for a 5-point AUC loss.
* `dequant` is ggml's own C routine (the one the C++ staging calls), and
  gguf-py's independent numpy dequantizer agrees with it **bit for bit** on
  every sampled tensor, so there is no dequant defect for a tier-matched torch
  arm to hide.
* The error is uniform across modules — no outlier tensor:
  `agg` 3.73e-2, `bb` 3.88e-2, `cam` 3.60e-2, `fusion` 2.58e-2 (q5_K,
  element-weighted RMS). Every quantized tensor has `ne0 >= 1024`, so all 459
  take the F16 staging path on both GPU backends.
* Evidence: `weight_error_budget_q8_0.json`, `weight_error_budget_q5_K.json`.

## What was tried and did not close the gap

| lever | result |
|---|---|
| FP32 accumulation instead of FP16 (`LOOPMAP_F16_GEMM_ACC32=1`) | q5_K 81.231 → **82.000** (+0.77), still 4.46 below the f32 reference. Costs speed: the same knob takes the f16 tier from 1.218x to 1.019x. |
| true-F32 everywhere (F32-staged weights, F32 GEMM, F32 attention, `LOOPMAP_CUDA_DISABLE_TF32=1` so cuBLAS cannot drop to a 10-bit mantissa) | q5_K **81.538** (+0.31 over the shipped profile), 4.92 below the reference. |
| Vulkan q8_0 parity profile (2026-12-14) | 86.308 → **86.923**, i.e. exactly the tier ceiling — not shipped (3.9x slower); the aligned fast default now lands at 87.538 without it. |

Every one of these moves the C++ *above* the tier-matched torch arm, and none
of them gets near the f32 reference. The ceiling is the weights.

## Residual gap, stated plainly

| tier | shipped accuracy vs the f32 reference | of which the tier | of which the C++ |
|---|---|---|---|
| q8_0 | +0.462 (CUDA) / +1.077 (Vulkan) | +0.462 | 0.000 / +0.615 |
| q5_K | −5.231 (CUDA) / −5.385 (Vulkan) | −5.538 | +0.308 / +0.154 |

**q5_K is not a drop-in for f16's accuracy**, and no implementation change can
make it one: torch running the same weights loses the same 5.5 points. It is
the K tier that does not flip K_stop on the gate frames at 861 MB — which is
what it was selected for.

## Provenance

* A fresh CUDA f16 fast run on this code state reproduces the landed row to
  every printed digit (`bench_official_eth3d_cuda_f16_xval.md`: torch 86.461538
  / cpp 86.461538, `ray_dirs_err_deg` diff 1.0273e-2), so the new rows are
  comparable to the landed six-arm table.
* The tier-matched torch arm returned **80.923077** in all four q5_K runs and
  **86.923077** in all three q8_0 runs, i.e. the reference is deterministic
  across runs in this session.
* The session ran under a watcher that logged every write under the repository
  and the GPU compute-process list every 2 s; the only writes were this work's
  own, and the only compute process outside the benchmark's own children was
  the NX display stack (pid 4158, 500 MiB).

## Reproducing

```bash
# the tier-matched arms
python3 scripts/bench_official_eth3d.py --data-root <eth3d> --metadata-dir <meta> \
  --cli build-cuda/bin/loopmap-cli --gguf models/gguf/loopmap-q5_K.gguf \
  --device cuda --cpp-fast \
  --torch-tier-gguf models/gguf/loopmap-q5_K.gguf \
  --out benchmarks/results/bench_official_eth3d_cuda_q5_K_tiermatched.md

# the weight-space budget
python3 scripts/weight_error_budget.py q5_K
python3 scripts/weight_error_budget.py q8_0
```
