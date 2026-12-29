# LoopMap GGUF model cards

Every number in this file is a landed artifact under
[`../benchmarks/results/`](../benchmarks/results/); nothing is
inferred, extrapolated or averaged across sessions. Charts are in
[`../benchmarks/charts/`](../benchmarks/charts/) and are linked
inline. The measurement box is 32 cores / 94 GB RAM / one RTX 4090 (no second
GPU), ggml v1.2.0, commit `4b32604`; the 2026-12-16 00:11 build
produced the re-run gate matrices and the loop-continuation state API/CLI
was rebuilt on top of it at 00:39-00:43 (CPU / CUDA / Vulkan; model graph
numerics unchanged since 00:11), after the camera-head exact-F32 fix and the
upstream `load_images` preprocessing alignment; the 2026-12-15 fast-profile
alignment and camera-head defaults are compiled in. The 2026-12-17 build adds
the upstream 08f4522 unified schedule presets, INT8-resident W8A16
(ggml Q8_0), two-stage stopping mean, automatic retained outputs and the host
sparse global-attention engine; the shipped GGUF weights and tiers are
unchanged. The Python reference tree is synced through upstream main
`7b8a2a7` (`08f4522` + six commits: the Triton-only SM100 k-means
`BLOCK_CLUSTERS` fix `1e0c48f`, four behavior-preserving validation
refactors `a0824cc`/`75a4c76`/`b5892f3`/`6db89ea`, and `7b8a2a7`
multi-hardware accelerated inference for CUDA/ROCm/XPU/MPS/MLX/CPU). The
`7b8a2a7` C++-relevant schedule semantics (CPU explicit accelerate, Metal
unified-memory no-offload auto policy, `accelerate_backend` selector, native
`CUDA -> Metal -> Vulkan -> CPU` auto order) are implemented in
`src/schedule.cpp`/`src/backend.cpp`/`src/cli.cpp`/`src/capi.cpp`; the new
Python MLX/portable-PyTorch hardware backends are Python-only and do not
change the shipped GGUF weights, gates or measured C++ numbers. The Python
tree is also synced through fork main `9fc415c` (2026-12-29: the merge of
`facebookresearch:main` at `551a64e`, eight behavior-preserving helper
extractions with no C++ semantic change). The 2026-12-17 evening build adds the
exact F32 W8A16 row scale
(resident == old staging bit-exact), tightened W8A16 + normalized schedule
gates, the CUDA kernel-fusion/raw-F16/softmax work and the vectorized Vulkan
exact dequant shader; `gate/gate_matrix.md`,
`gate_fast/gate_matrix.md` and `gate_schedule/schedule_gate_matrix.md` record
the final per-backend hashes. The 2026-12-21 rebuild adds the official
multimodal geometric-input encoders to the MapAnything and Pi3X GGUFs and
the C++ / C-API optional prior branches (`RuntimeOptions::geom_priors`,
images-only graph unchanged); rebuilt GGUFs are
`mapanything-{f16,q8_0,q5_K}` (2.638 / 1.575 / 1.150 GB) and
`pi3x-{f16,q8_0,q6_K}` (2.776 / 1.527 / 1.204 GB).

How to read the three columns of evidence:

| layer | question it answers | where |
|---|---|---|
| gate matrix | does C++ equal torch on the same weights, per backend × mode × tier | `gate/`, `gate_fast/` |
| tier-matched gate | is a gap the *tier* or the *implementation* (gate cells) | `gate_quant_tier_matched.json`, `tier_matched_signals.png` |
| multi-view bench | does it hold up on real data end to end | `bench_tdx_*.md`, `fleet/multiview/*.json`, `fleet/fleet_latency_unified.json` |

---

## Multi-view evaluation headline (2026-12-17; default all-prior arms 2026-12-21)

All model-quality accuracy claims in this file use **TDX-style ETH3D
multi-view**. The retired 130-set 2-view tables and their derived
artifacts were deleted; no ranking or headline number uses that protocol.
LoopMap is evaluated on the 50-set 2/4/8/16-view fleet protocol below and on
the 924-set 2–32-view table (`bench_tdx_eth3d_merged.md`). For
C++↔PyTorch parity, the authoritative evidence is the aligned 4/8/16-view
curves plus the 924-set merged multi-view table; 2-view is reference only
(12/13 sets match and `DSC_0634` differs by one 20-point AUC@5 bin while
its continuous metrics agree closely).

### Cross-model multi-view comparison (C++ f16 / shipped K tier)

Protocol: official MapAnything ETH3DWAI random-walk covisibility sampling
(seed 777, covisibility 0.025), views **2 / 4 / 8 / 16**, 1 set per
(scene, count) pair = **50 sets** (13/13/13/11 per view count), equal weight
per view count; 512×336 for patch-16 models (vggt-omega / pi4 / LoopMap)
and 518×336 for patch-14 models (pi3x / mapanything / pi3 / vggt-1b).
MapAnything and Pi3X are multimodal models, so their default comparison
rows feed all available ETH3D GT priors through the rebuilt C++ GGUFs/CLI:
MapAnything rays + depth_along_ray + camera pose quats/trans + metric scale
(official checkpoint-default config), Pi3X pixel intrinsics + z-depth +
camera poses. Their images-only and GT-intrinsics arms are ablations, and
the remaining models have no prior input path and run images-only. Raw
per-set JSONs: `benchmarks/results/fleet/multiview/*.json`
(`scripts/bench_multiview_fleet.py`). The common fleet panel stops at 16
views because the reference CLI has no chunked schedule and 32 views OOMs
on the 24 GB card (measured graph allocations 15–30 GiB plus 4–4.8 GB
weights; LoopMap's plain schedule needs 17.4/30.6 GiB at 24/32 and uses its
chunked schedule there); LoopMap's full
2–32-view 924-set table is in `bench_tdx_eth3d_merged.md` and summarised
below. Dust3r is pair-wise (S=2 only), so it has no multi-view accuracy
point.

| Model | pointmaps f16/K | z_depth f16/K | ATE f16/K | AUC@5 f16/K | rot° f16/K | metric_scale f16/K |
|---|---|---|---|---|---|---|
| vggt-omega | 0.0252 / 0.0267 | 0.0165 / 0.0166 | 0.0075 / 0.0088 | 82.7 / 78.1 | 0.618 / 0.832 | 0.7694 / 0.7686 |
| pi4 | 0.0302 / 0.0301 | 0.0230 / 0.0228 | 0.0102 / 0.0101 | 76.6 / 76.6 | 0.782 / 0.783 | 0.2024 / 0.2032 |
| pi3x | 0.0117 / 0.0128 | 0.0062 / 0.0064 | 0.0043 / 0.0050 | 88.5 / 86.6 | 0.407 / 0.481 | 0.2165 / 0.2187 |
| mapanything | 0.0489 / 0.0489 | 0.0433 / 0.0435 | 0.0092 / 0.0088 | 98.3 / 97.7 | 0.236 / 0.290 | 0.0357 / 0.0356 |
| pi3 | 0.0558 / 0.0558 | 0.0448 / 0.0411 | 0.0290 / 0.0266 | 61.8 / 58.7 | 1.020 / 1.004 | 0.7348 / 0.7365 |
| vggt-1b | 0.0436 / 0.0440 | 0.0365 / 0.0370 | 0.0196 / 0.0200 | 61.0 / 60.4 | 1.288 / 1.309 | 0.7856 / 0.7858 |
| dust3r | — (pairwise only) | — | — | — | — | — |
| loopmap | 0.0162 / 0.0166 | 0.0128 / 0.0130 | 0.0040 / 0.0039 | 91.8 / 91.8 | 0.277 / 0.294 | N/A |

Tier names: vggt-omega=q6_K, pi4=q8_0, pi3x=q6_K, mapanything=q5_K,
pi3=q5_K, vggt-1b=q8_0, loopmap=q8_0. LoopMap leads the ATE and ray error
metrics among default rows and is the strongest images-only multi-view
model: f16 AUC@5 91.8 vs VGGT-Ω 82.7, pi4 76.6, pi3x images-only 71.3, pi3
61.8, vggt-1b 61.0; depth AbsRel 0.0128 vs VGGT-Ω 0.0165; pointmaps AbsRel
0.0162 vs 0.0252; ATE 0.0040 vs 0.0075; rot 0.277° vs 0.618°. MapAnything's
default all-prior arm leads pose AUC / rot / center / metric-scale across
the fleet, Pi3X's all-prior arm leads dense z-depth / pointmaps, and
LoopMap images-only stays ahead on ATE and ray error. `loopmap-q8_0`
tracks f16 within noise (AUC@5 91.8, depth 0.0130, pointmaps 0.0166, ATE
0.0039, rot 0.294°). LoopMap is scale-free by design, so
`metric_scale_abs_rel` is N/A; reference non-metric rows carry arbitrary
avg-dis proxies (only pi4 / pi3x / mapanything have a real metric-scale head).

**MapAnything and Pi3X default multimodal arms — why the images-only
ablations look weak.** Both are unified multi-modal models whose official
forward accepts geometric conditions; the table's mapanything and pi3x rows
are therefore their C++ default all-prior arms. MapAnything feeds GT rays +
depth_along_ray + camera pose quats/trans + metric scale (official
checkpoint-default config), reaching AUC@5 98.3, ATE 0.0092, z-depth
0.0433, pointmaps 0.0489, rot 0.236° and metric_scale 0.036 (q5_K: 97.7 /
0.0088 / 0.0435 / 0.0489 / 0.290° / 0.0356); Pi3X feeds GT intrinsics + z-
depth (`depthmap`) + camera poses, reaching pointmaps 0.0117, z-depth
0.0062, ATE 0.0043, AUC@5 88.5, rot 0.407° and metric_scale 0.2165 (q6_K:
0.0128 / 0.0064 / 0.0050 / 86.6 / 0.481° / 0.2187). On the **images-only
ablations** the low scores are model behaviour, not a CLI/format bug:
official PyTorch images-only reproduces the C++ rows (MapAnything AUC@5
55.39 vs 55.4, Pi3X 71.74 vs 71.3). With only GT camera intrinsics
(`calibrated_sfm`) MapAnything reaches AUC@5 67.5, ATE 0.0156, z-depth
0.0325, pointmaps 0.0418; Pi3X reaches AUC@5 87.0, ATE 0.0065, z-depth
0.0158, pointmaps 0.0218. All arms are in
`benchmarks/results/fleet/prior_assisted/*.json`
(`scripts/bench_prior_assisted_torch.py`, official PyTorch forward); C++
all-prior parity is in
`multiview/{mapanything,pi3x}_all_priors_*.json`. Only MapAnything and Pi3X
accept official geometric priors; the other fleet models have no prior
input path and stay images-only (oracle-prior arms are explicitly labelled).

### Official upstream multi-view context

Published LoopMap paper ETH3D Tab. 34 (924 sets, 2–32 views; COLMAP/GLOMAP
are sparse SfM and report pose metrics only):

| method | AUC@1 | AUC@5 | AUC@30 | ATE | ray° | depth | pointmaps |
|---|---|---|---|---|---|---|---|
| COLMAP | 17.3 | 47.5 | 80.0 | 0.0274 | 5.23 | — | — |
| COLMAP (full res.) | 21.4 | 53.4 | 82.8 | 0.0264 | 4.97 | — | — |
| GLOMAP | 22.1 | 57.1 | 86.3 | 0.0135 | 2.71 | — | — |
| VGGT-Ω | 24.7 | 82.0 | 97.0 | 0.0035 | 0.49 | 0.013 | 0.017 |
| **LoopMap adaptive** | **63.5** | **91.5** | **98.5** | **0.0015** | **0.17** | **0.010** | **0.012** |

LoopMap also leads depth inlier 94.4% vs 94.0% and point-map inlier 93.9%
vs 91.6%. Local PyTorch 66-set TDX-style reproduction (2–32 views, exact-FP32
metric path) shows the same ordering on every metric: LoopMap vs VGGT-Ω
AUC@5 93.17 vs 80.02, ATE 0.00351 vs 0.00819, ray 0.182° vs 0.680°,
depth 0.0118 vs 0.0168, pointmaps 0.0144 vs 0.0253. Official 23-dataset TDX
aggregate:
LoopMap adaptive vs VGGT-Ω AUC@5 78.3 vs 57.3, AUC@1 43.1 vs 22.8,
ATE×100 1.76 vs 5.49, ray 0.50° vs 1.70°, depth inlier 66.8% vs 43.9%,
point-map inlier 64.9% vs 37.5%.

### Charts — what to read (图文说明)

**Fleet multi-view accuracy vs latency.** Filled dots are each model's f16
C++ tier on the TDX-style ETH3D multi-view protocol (2/4/8/16 views, 50
sets); rings are the shipped K tier. MapAnything and Pi3X default points use
all available GT priors (official geometric modalities) and their 2026-12-21
prior-mode CUDA latencies, while the other models are images-only. LoopMap
has the lowest ATE and ray error and is the strongest images-only model;
Pi3X all-prior leads z-depth/pointmaps; MapAnything all-prior leads pose AUC
/ rot / metric-scale (the metric-scale panel marks LoopMap N/A for its
scale-free output; latency is its shipped adaptive loop).
Latency is the established steady-state S=2 square convention
(512×512 patch-16 / 518×518 patch-14), not an accuracy metric; dust3r has no
multi-view accuracy point.

![fleet accuracy vs latency](../benchmarks/charts/fleet/accuracy_vs_latency.png)

**Fleet quantization Pareto (size vs multi-view accuracy).** Multi-view
depth, ATE and metric-scale accuracy against GGUF file size. LoopMap is
scale-free (no metric-scale head), so the third panel is intentionally N/A;
Pi3X all-prior leads the depth panel and LoopMap leads the ATE panel.

![fleet size vs accuracy](../benchmarks/charts/fleet/size_vs_accuracy.png)

**View-count curves.** f16 multi-view metrics for all fleet models at
2/4/8/16 views: MapAnything and Pi3X default curves use all available GT
priors (MapAnything tracks toward 100 AUC@5 at low views before easing at
16; Pi3X leads dense depth/pointmaps). LoopMap images-only keeps the best
ATE and ray error across view counts and a growing lead over the other
images-only baselines.

![fleet multi-view views vs metrics](../benchmarks/charts/fleet/multiview_views_vs_metrics.png)

**Multimodal prior-assisted protocol.** MapAnything / Pi3X with GT priors
(images-only and GT-intrinsics ablations; all available GT priors = default
for both) on the same 50-set multi-view sampler; faint curves are LoopMap /
VGGT-Ω C++ f16 images-only reference. Only MapAnything and Pi3X accept
geometric priors; the other fleet models have no prior input path. C++
MapAnything/Pi3X (`vggt-cli` + rebuilt GGUFs) consume the same optional
prior files and emit the official multi-output contract; full tables and
parity evidence in `benchmarks/charts/fleet/fleet_summary.md` and
`benchmarks/results/fleet/README.md`.

![multimodal prior-assisted](../benchmarks/charts/fleet/prior_assisted_multimodal.png)

**LoopMap torch vs C++ multi-view reproducibility.** LoopMap torch (66-set
PyTorch TDX reproduction, exact-FP32 metric path) against C++ CUDA f16 and
q8_0 fast profile across 2/4/8/16 views. Authoritative C++↔PyTorch parity =
the aligned 4/8/16-view curves and the 924-set 2–32-view merged multi-view
table (`bench_tdx_eth3d_merged.md`); 2-view is reference only. At 2 views
12/13 sets match exactly and the single differing set `DSC_0634` is one
20-point discrete AUC@5 bin (C++ f16/q8_0 80 vs torch 60), while its
continuous metrics agree closely (ATE 0.00193 vs 0.00204, ray 0.363° vs
0.375°, depth 0.0111 vs 0.0112, pointmaps 0.0142 vs 0.0144). The 2-view
mean is C++ 83.08 (83.1) vs torch 81.54 (81.5); 2-view AUC@5 is not claimed
to be identical.

![LoopMap multi-view torch vs cpp](../benchmarks/charts/multiview_eth3d.png)

**TDX-style ETH3D 2–32-view LoopMap parity.** The full 924-set official
sampler table (adaptive stopping, chunked schedule at 24/32 views) shows C++
f16 matching torch at rounding level; it and the aligned 4/8/16-view curves
are the authoritative C++↔PyTorch parity basis (2-view is reference only,
see above). Per-view rows are in `bench_tdx_eth3d_merged.md`.

![TDX multiview](../benchmarks/charts/tdx_multiview.png)

**Fleet speed vs torch baseline.** All 8 models were re-measured in one
unified same-session pass (`scripts/bench_fleet_latency_unified.py`,
`benchmarks/results/fleet/fleet_latency_unified.json`) on the same frame
pair (512x512, with 518x518 derived from the same pair) and the **same torch
fp32 CUDA baseline** (no autocast, TF32 off, model-internal autocast islands
disabled): LoopMap's CUDA f16 is 2.51x
(355.5 ms vs 891.5 ms), CUDA q8_0 2.28x, Vulkan f16 1.85x, Vulkan q8_0
1.67x. LoopMap's official bf16 autocast + TF32 recipe measured 440.5 ms in
the same session and is recorded in the JSON separately (the older
2026-11-27/28 latency rows and the pre-unification LoopMap-only JSON were
deleted).

![fleet speedup vs torch](../benchmarks/charts/fleet/speedup_vs_torch.png)

---

## Shipped set

| file | size | tensors | role | status |
|---|---|---|---|---|
| `loopmap-f16.gguf` | 2.295 GB | 1638 (1148 F32 + 490 F16) | default tier | **shipped** |
| `loopmap-q8_0.gguf` | 1.319 GB | 1638 (1179 F32 + 459 Q8_0) | 8-bit tier | **shipped** |
| `loopmap-tiny-f32.gguf` | 0.118 GB | 758 (all F32) | graph / loop regression only | **shipped, not an accuracy model** |

### Where to get them

All three shipped files are published on Hugging Face, in the same multi-model
GGUF repo that holds the other reconstruction models this project is benchmarked
against:

> <https://huggingface.co/Asher-1/multi_view_recon/tree/main>

| file on Hugging Face | size | matches local |
|---|---|---|
| `loopmap-f16.gguf` | 2.295 GB | byte-identical to `models/gguf/loopmap-f16.gguf` |
| `loopmap-q8_0.gguf` | 1.319 GB | byte-identical to `models/gguf/loopmap-q8_0.gguf` |
| `loopmap-tiny-f32.gguf` | 0.118 GB | published copy built under an older torch `trunc_normal_` stream; local fixture rebuilt 2026-12-17 (sha256 `ed66b741…`) — see the tiny section |

```bash
# huggingface_hub >= 0.30 (the older binary is `huggingface-cli download`)
hf download Asher-1/multi_view_recon \
    loopmap-f16.gguf loopmap-q8_0.gguf loopmap-tiny-f32.gguf \
    --local-dir models/gguf
```

or, from Python:

```python
from huggingface_hub import hf_hub_download

hf_hub_download(
    "Asher-1/multi_view_recon", "loopmap-f16.gguf", local_dir="models/gguf"
)
```

`loopmap-tiny-f32.gguf` is a **regression fixture, not an accuracy model**: random
weights with a different head geometry that only exercise the graph and the loop.
It is published so the tiny gate can run without a torch env; rebuild it in
seconds instead if you prefer:

```bash
python scripts/convert_loopmap_to_gguf.py --tiny \
    models/gguf/loopmap-tiny-f32.gguf --outtype f32
```

That repo also carries `dust3r-*`, `mapanything-*`, `moge2-*`, `moge3-*`,
`pi3-*`, `pi3x-*`, `pi4-*` and `vggt-*` GGUFs. They belong to other models —
download them by name if you want them, but do not drop them into
`models/gguf/`, where every script resolves `loopmap-<tier>.gguf` by convention.

## Removed

| file | size | why |
|---|---|---|
| `loopmap-q5_K.gguf` | 0.902 GB | accuracy/latency trade-off vs `q8_0` — [see below](#removed-tiers--q5_k--q6_k) |
| `loopmap-q6_K.gguf` | 1.05 GB | flips `K_stop` in `firing` on all three backends — [see below](#removed-tiers--q5_k--q6_k) |
| `loopmap-f32.gguf` | 4.27 GB | zero consumers, bit-equivalent to the checkpoint, re-exportable |
| `loopmap-tiny-q5_K.gguf` | 0.110 GB | zero consumers |

`loopmap-f32.gguf` is still re-exportable with
`scripts/convert_loopmap_to_gguf.py`. The K-quant tiers are not: their support
was deleted from the exporter, `cmp_gate_loopmap.py` and every benchmark arm,
not just their GGUF files.

---

## `loopmap-f16.gguf` — shipped, default tier

The reference tier. Its tolerances in `scripts/cmp_gate_loopmap.py` are the
tightest in the set, calibrated on the parity profile where it is bit-exact.

**Gate matrix** — 9/9 PASS on both profiles (parity and fast).

The fast profile used to fail all six f16 GPU cells
(`cuda-f16-{fixed,adaptive,firing}`, `vulkan-f16-{fixed,adaptive,firing}`):
the flash-attention kernels round Q/K/V to F16 (18× the parity error on the
encoder attention), and on CUDA the F16-accumulation GEMMs compound that
across the recurrent passes. The shipped fast default fixes the source, not
the thresholds (`STATUS.md`, "Fast-profile alignment" / "Camera-head exact-F32
fix"): on CUDA the 24 encoder blocks run exact (mul_mat/softmax) attention with
FP32 GEMMs, the once-per-inference linears keep FP32 accumulation (patch
0005), the recurrent `agg.` linears stay on FP16 accumulation and the camera
head (`cam.`) runs exact F32 (`cuda_f32_gemm_hit`); on Vulkan the encoder and
camera-head linears (coopmat, `bb.`/`cam.`) and flash attention accumulate in
FP32. **No threshold was changed.** The cost is +4 to +17 ms (see the latency
table); the rejected alternatives are priced in `STATUS.md` (full F32
accumulation everywhere: 286 ms CUDA / 353 ms Vulkan; full exact attention on
CUDA: 647 ms).

![gate matrix](../benchmarks/charts/gate_matrix_heatmap.png)

![gate profiles](../benchmarks/charts/gate_profile_compare.png)

**TDX-style ETH3D multi-view** (924 sets, 2–32 views, 512×336, seed 777,
official MapAnything random-walk sampler, adaptive stopping; landed:
`bench_tdx_eth3d_merged.md`, C++ fast profile):

| metric | torch | cpp CUDA f16 | \|diff\| |
|---|---|---|---|
| pose_auc_1 | 82.3888 | 82.2168 | 0.1720 |
| pose_auc_5 | 94.1194 | 94.1409 | 0.0215 |
| pose_auc_30 | 98.7903 | 98.7915 | 0.0012 |
| pose_ate_rmse | 0.0042 | 0.0043 | 0.0001 |
| ray_dirs_err_deg | 0.2379 | 0.2377 | 0.0002 |
| depth_abs_rel | 0.0123 | 0.0123 | 0.0000 |
| depth_inlier_thres_103 | 0.9298 | 0.9300 | 0.0002 |
| pointmaps_abs_rel | 0.0159 | 0.0158 | 0.0001 |
| pointmaps_inlier_thres_103 | 0.9385 | 0.9390 | 0.0005 |

C++ f16 matches torch at rounding level on the multi-view protocol (all
nine paper metrics; per-view rows are in `bench_tdx_eth3d_merged.md`).
The 50-set 2–16-view fleet run is in
`benchmarks/results/fleet/multiview/loopmap_f16.json`.

**Latency** (fleet unified 512×512, S=2, 2026-12-17 session, fast profile;
patch-16 LoopMap uses 512×512; common torch fp32 baseline; LoopMap's
official bf16 autocast + TF32 recipe is 440.5 ms in the same session; the
C++ arms ran 10 adaptive passes — `executed_steps`/`stop_step` = 10 in the
unified JSON, the torch baseline's pass count was not recorded):

| arm | cpp ms | torch fp32 ms | C++ passes | ratio vs torch fp32 |
|---|---|---|---|---|
| CUDA f16 | 355.5 | 891.5 | 10 | 2.51× |
| Vulkan f16 | 483.0 | 891.5 | 10 | 1.85× |
| CPU f16 | 61323.9 | — | 10 | — |

---

## `loopmap-q8_0.gguf` — shipped, 8-bit tier

The best trade in the set: 57.5 % of the f16 size, no measurable accuracy
cost, no speed cost.

**Gate matrix** — 9/9 PASS on both profiles.

**TDX-style ETH3D multi-view** (50 sets, 2/4/8/16 views, 512×336, seed 777,
official random-walk sampler, adaptive stopping; landed:
`benchmarks/results/fleet/multiview/loopmap_q8_0.json`, C++ fast profile):

| metric | cpp f16 CUDA | cpp q8_0 CUDA | \|diff\| |
|---|---|---|---|
| pose_auc_1 | 84.607 | 84.647 | 0.040 |
| pose_auc_5 | 91.755 | 91.846 | 0.090 |
| pose_auc_30 | 98.136 | 98.081 | 0.055 |
| pose_ate_rmse | 0.00396 | 0.00395 | 0.00001 |
| ray_dirs_err_deg | 0.2016 | 0.2023 | 0.0007 |
| depth_abs_rel | 0.01283 | 0.01297 | 0.00014 |
| depth_inlier_thres_103 | 0.8982 | 0.8967 | 0.0016 |
| pointmaps_abs_rel | 0.01624 | 0.01662 | 0.00038 |
| pointmaps_inlier_thres_103 | 0.9234 | 0.9226 | 0.0008 |

q8_0 tracks f16 on the multi-view protocol within noise (the two tiers are
not separable at this sample size; per-view rows are in the JSON). The 9/9
gate matrix and the weight-space error budget below remain the tier's
numerical contract.

**Weight-space error budget** (`weight_error_budget_q8_0.json`): tier error
5.81e-3 global relative; F16 staging adds only 2.07e-4 (3.6 % of the tier's
own); `gguf-py` and the ggml dequantizer agree **bit-for-bit** on every sampled
tensor.

**Latency** (same fleet unified 512×512 session and common torch fp32
baseline; C++ passes are the verified `executed_steps`):

| arm | cpp ms | torch fp32 ms | C++ passes | ratio vs torch fp32 |
|---|---|---|---|---|
| CUDA q8_0 | 390.2 | 891.5 | 10 | 2.28× |
| Vulkan q8_0 | 534.6 | 891.5 | 10 | 1.67× |
| CPU q8_0 | 57030.4 | — | 10 | — |

![tier pareto](../benchmarks/charts/tier_pareto.png)

---

## `loopmap-tiny-f32.gguf` — shipped, not an accuracy model

Random weights and a **different head geometry** from the release checkpoint
(`patch 16 / embed 64 / depth 4 / heads 4` vs the release
`patch 16 / embed 1024 / depth 24 / heads 16`). It exists to verify the graph
and the refinement loop, not to say anything about accuracy.

- Gate matrix: 3/3 PASS, CPU only, 64×64, S=2, all three modes.
- Referenced by `scripts/e2e_gate_matrix.sh` (tiny row) and
  `scripts/stage_alignment.sh` (default GGUF), and by the C++ tests.
- Rebuildable in seconds: `scripts/convert_loopmap_to_gguf.py --tiny`.
- **Torch-version note (2026-12-17):** the fixture's `trunc_normal_` weights
  depend on torch's initializer stream (170 of 758 tensors differ between the
  older build and current torch; all other tensors match). The local fixture
  was rebuilt from the current `tests/conftest.py` and matches a fresh
  `dump_torch_loopmap.py --tiny` reference to 2e-6. A copy downloaded from the
  older publication can mismatch the current tiny reference; rebuild it with
  the converter before running the tiny gate row.

## Upstream default schedule (08f4522) + multi-hardware alignment (7b8a2a7)

The CLI/C API default on GPU is now upstream `LoopMapper(accelerate="auto",
memory_efficient="auto")`: balanced dense acceleration, chunked ME schedule
(65,536 tokens, host offload above 1,000,000 patches), W8A16 trunk quantization,
and `retained_outputs=auto`. CPU single-process auto resolves `off/off`
(plain); CPU sequence-parallel auto resolves memory `on`. Visible in the logs:
`schedule: accelerate=balanced (on, backend=native) memory=balanced-auto ...
quantize=w8a16 retained=auto` and `w8a16 quantization: 432 trunk linear
weights -> INT8 Q8_0 resident`.

**Upstream 7b8a2a7 multi-hardware alignment (C++ native mapping, 2026-12-18):**

- **CPU explicit accelerate now mirrors upstream's portable path.**
  `--accelerate balanced|sparse|low_vram` (and the C API
  `loopmap_options_set_accelerate`) is accepted on `--device cpu` and runs the
  native host accelerated path; `auto` remains `off` on CPU. With
  `memory_efficient=auto` it uses the single-tile sentinel
  (`chunk_tokens=0` -> `max(8192, local tokens)`) and no W8A16 (CPU is not an
  accelerator). Verified on the tiny 64x64 CPU fixture: explicit `balanced`
  matches plain bit-exactly (`pose_enc/depth/points` max abs diff 0.0).
- **Metal (Apple Silicon) unified-memory policy.** Metal is an accelerator
  with unified memory (upstream MPS counterpart): `memory_efficient=auto`
  keeps chunk 65,536 (low_vram pairing 16,384) and W8A16, but disables host
  offload (`host_offload_above_patches=-1`) for both auto pairings; explicit
  memory presets (`on`/`offload`/`low_vram`) keep their preset values. CUDA
  keeps the discrete-GPU offload thresholds (1,000,000 / 250,000).
- **Backend selector.** `--accelerate-backend` / C API
  `loopmap_options_set_accelerate_backend` mirrors upstream
  `AcceleratedInference.backend` (`auto|triton|pytorch`). The native ggml
  runtime has one accelerated implementation, so `auto`/`pytorch` resolve to
  `native` on every backend; `triton` is accepted only on CUDA/Vulkan (the
  upstream CUDA/ROCm/XPU Triton-capable class) and rejected on CPU and Metal
  (upstream rejects Triton on CPU/MPS); inactive acceleration resolves `off`.
- **Native backend profiles and auto order.** `backend_profile()` classifies
  CPU/CUDA/Vulkan/Metal (`accelerator`, `unified_memory`, `triton_capable`),
  and `backend_auto_order()` drives `init_backend("auto")` with priority
  `CUDA -> Metal -> Vulkan -> CPU` (mapping upstream `default_device()`:
  cuda -> CUDA, xpu/ROCm-class non-NVIDIA GPU -> Vulkan, mps -> Metal, cpu ->
  CPU; MLX is Python-only). These rules are pure and covered by
  `test_schedule_options` without hardware.
- **Scope note.** Upstream 7b8a2a7's new AMD ROCm (HIP Triton), Intel XPU
  (Triton), Apple MPS/MLX Python backends, portable PyTorch ops, compute-dtype
  matrix and W8A16 FP16 bias cache are Python/PyTorch/MLX implementations; the
  C++ runtime keeps its native ggml CUDA/Vulkan/Metal/CPU backends and its
  existing host sparse attention (deterministic xoshiro RNG, BF16 rounding),
  which is the native counterpart of upstream's accelerated paths rather than
  the new Python portable kernels. No C++ accuracy/latency number on this
  page changed from 7b8a2a7; the 2026-12-17 gates remain the evidence of
  record (their recorded CLI hashes belong to the gate-run binaries; the
  7b8a2a7 changes affect schedule/CLI selection, not numerical kernels).

- **Gate:** `scripts/e2e_schedule_gate.sh` compares torch CUDA upstream
defaults and forced sparse (`budget=0.5`, `min_sampled_keys=64`,
`dense_token_threshold=0`) against C++ default auto / sparse on CUDA and
Vulkan, parity and fast, three modes: **24/24 PASS**
(`benchmarks/results/gate_schedule/schedule_gate_matrix.md`), K_stop equal in
every cell (4/4, 8/8, 4/4 dense; 5/5 sparse). `cmp_gate_loopmap.py` tiers
`w8a16` / `sparse` are calibrated at ~2× the fresh measured floors (w8a16:
pose 0.11, c2w 0.65, intrinsics 1.2e-3, depth 7.0e-3, points 0.88,
signal 6.3e-2) and `w8a16` additionally checks scale-normalized `rms_rel` and
`max_abs_rel` bounds (`TOL_NORM`). See `benchmarks/results/w8a16_tolerance.md`
for the survey, floors, root-cause decomposition and threshold rationale.
- **W8A16 memory:** fast CUDA/Vulkan keep the 432 trunk linears resident as
Q8_0 blocks with the exact W8A16 int8 payload (`d = 1`) plus a **separate F32
per-row scale tensor** consumed by the CUDA dequant kernel / Vulkan
`dequant_q8_0_scale` shader (16 elements/thread, two 16-byte vector stores).
Resident and old-staging are **bit-exact** on
CUDA/Vulkan (all six metrics + K_stop; `bench_w8a16.py` fails otherwise).
On `loopmap-f16.gguf` the trunk weights drop 1.812 -> **0.963 GB**, the staged
buffer 2.915 -> **1.854 GB**, and the controlled single-pass
`ggml_backend_dev_memory` delta is **~1.06 GB**
(`w8a16_resident_*.json/.md`). Clean fixed-11 S=2 fast timing: CUDA resident
198.7 ms vs oldstage 191.5 / noq 187.9 / MMQ 293.7 ms; Vulkan resident 321.6 ms
vs oldstage 305.2 / noq 305.3 ms (vectorized shader: 451.9 -> 321.6 ms,
bit-exact). Parity keeps F32 staging as the reference; CUDA fast uses cuBLAS
dequantization by default (`LOOPMAP_CUDA_FORCE_CUBLAS`), while
`LOOPMAP_W8A16_MMQ=1` selects the native q8_1-activation MMQ comparison arm
(still inside the w8a16 gate tier, slower on the fused exact path).
- **Sparse caveat:** `src/sparse_attn.cpp` mirrors upstream k-means +
water-filling + PPS + Horvitz-Thompson sampling but uses a deterministic
xoshiro RNG instead of torch Philox, so masks are not bit-identical; warm-start
centroids persist in state v2 for single/in-process-SP resume and are now
exchanged per rank on multi-process `--num-gpus` resume (bit-exact, `test_sp_dist`).
Upstream `1e0c48f` caps Triton `BLOCK_CLUSTERS` at 64 on SM100+ to avoid a
Triton 3.5 `tl.atomic_add` miscompile; that is a Triton kernel workaround, not
an algorithm change (the C++ host k-means is unaffected).
- **Latency (336×512 upstream-schedule kernel A/B — not the fleet 512×512 latency):** `bench_latency.py
--upstream-schedule --no-f32-accuracy` interleaved CUDA (python3.12 / torch
2.13.0+cu130, S=2 336×512, both arms 10 adaptive passes): C++ upstream-auto
**182.4 ms** vs torch bf16/Triton default **188.6 ms** (**1.034×**;
`bench_latency_cuda_f16_upstream.json`, clean GPU-free rerun: C++ rounds
182.4/182.5/182.5 ms, torch 190.3/188.6/189.7 ms), improved from 315.7 ms /
0.699× at the start of the kernel work. Fixed 11-pass fast CLI: **198.7 ms**
best-of-5 (was 317.4 ms in the old W8A16 evidence); every
fusion/raw-F16/softmax change is bit-exact against the previous fast/parity
outputs; Vulkan exact dequant vectorization is bit-exact and drops resident
451.9 -> 321.6 ms. Same-workload 11-pass
accuracy vs torch upstream default is in
`accuracy_cuda_f16_upstream_11pass.json` (all six metrics inside the tightened
w8a16 + normalized gates, K_stop 11/11). The native MMQ comparison arm remains
`LOOPMAP_W8A16_MMQ=1` (293.7 vs 198.7 ms on fixed-11 S=2 fast); the historical
>1.0× table above is for the explicit
raw/tier arms.

Do not read any accuracy number off this file.

---

## Removed tiers — q5_K / q6_K

The `loopmap-q5_K.gguf` and `loopmap-q6_K.gguf` tiers were removed in
2026-12-14/15. Their GGUF files, exporter mappings, gate tolerance rows and
benchmark artifacts (including the retired 130-set tables) were deleted.
`q5_K` was dropped for accuracy/latency trade-offs against `q8_0`; `q6_K`
was dropped because its rounding flipped `K_stop` in `firing` mode on all
three backends. Reproducing either would require re-adding the outtype and
its tolerance row first; do not re-add or re-test them casually.

---

## Cross-cutting evidence

![tier error vs tolerance](../benchmarks/charts/tier_error_vs_tol.png)

![gate metrics grid](../benchmarks/charts/gate_metrics_grid.png)

![tier matched signals](../benchmarks/charts/tier_matched_signals.png)

![LoopMap multi-view torch vs cpp](../benchmarks/charts/multiview_eth3d.png)

![evidence coverage](../benchmarks/charts/evidence_coverage.png)

![memory scaling](../benchmarks/charts/memory_scaling.png)

![stage alignment](../benchmarks/charts/stage_alignment.png)

![TDX multiview](../benchmarks/charts/tdx_multiview.png)

![patch levers A/B](../benchmarks/charts/patch_levers_ab.png)

![fleet accuracy vs latency](../benchmarks/charts/fleet/accuracy_vs_latency.png)

![fleet speedup vs torch](../benchmarks/charts/fleet/speedup_vs_torch.png)

![fleet size vs accuracy](../benchmarks/charts/fleet/size_vs_accuracy.png)

![fleet multi-view views vs metrics](../benchmarks/charts/fleet/multiview_views_vs_metrics.png)

![multimodal prior-assisted](../benchmarks/charts/fleet/prior_assisted_multimodal.png)

### Reading caveats that apply to every table above

- **`K_stop` is input-dependent.** A tier can agree with the reference on one
  frame set and disagree on another. Never generalise "this tier does not
  flip" from a single frame set — quote the pass counts with every speed
  number.
- **Threshold metrics have a resolution floor.** `pose_auc_5` is quantized to
  multiples of 20 per set (13 sets at 2/4/8 views and 11 at 16 views in the
  multi-view panel, averaged per view count and then equally over view counts).
  Convert any sub-point difference into "how many sets flipped" and check that
  the continuous metrics order the arms the same way before calling it
  precision.
- **Per-tier tolerances are regression gates, not equivalence claims.** Each is
  set at roughly 3× that tier's own measured nine-cell noise floor; a tier can
  pass 9/9 on the gate cells and still diverge on real data.
- **Absolute milliseconds are not comparable across sessions.** Only the
  same-session interleaved arms are; the fleet chart rows share one unified
  2026-12-17 session except the MapAnything / Pi3X CUDA/Vulkan C++ rows,
  which use the 2026-12-21 prior-mode measurements on the same frames, while
  the per-model model-card latency tables below use
  that same unified 512x512 fleet session for LoopMap (patch-16) and the
  fleet table uses 512/518 for all models. Do not mix in 336x512 kernel A/B
  timings when quoting fleet latency.

### Where the numbers come from

| claim | file |
|---|---|
| gate verdicts | `gate/*.json`, `gate_fast/*.json` |
| official multi-view ETH3D | `bench_tdx_eth3d_merged.md` (2–32 views, 924 sets), `bench_tdx_tav2_wb_matched.md/.json`, `bench_tdx_scannetpp_matched.md/.json`, `fleet/multiview/*.json` |
| paper TDX large-scene check (aligned) | adaptive 2–32: `bench_tdx_tav2_wb_matched.md/.json`, `bench_tdx_scannetpp_matched.md/.json`; fixed K=4: `bench_tdx_{tav2_wb,scannetpp}_fixed4.md/.json`; full paper counts 2–128 fixed K=1: `bench_tdx_{tav2_wb,scannetpp,eth3d}_views2_128_k1.md/.json` (pre-alignment `*_f32ref` / old files are marked SUPERSEDED) |
| latency | `fleet/fleet_latency_unified.json` (same-session unified CPU/GPU/torch at 512/518; LoopMap model-card tables use its 512x512 rows) + `fleet/latency_{mapanything,pi3x}_518x518x2_all_priors_*.json` |
| cross-model fleet charts (multi-view ETH3D 2/4/8/16, square 512/518 speed, 7 reference models + LoopMap) | `../benchmarks/charts/fleet/fleet_summary.md` (inputs under `benchmarks/results/fleet/`: `multiview/*.json` incl. `{mapanything,pi3x}_all_priors_*.json`, `prior_assisted/*.json`, `fleet_latency_unified.json`, `latency_{mapanything,pi3x}_*.json`, `fleet_reference_gguf.json`; scripts `scripts/bench_multiview_fleet.py`, `scripts/bench_prior_assisted_torch.py`, `scripts/bench_fleet_latency_unified.py`, `scripts/plot_fleet_comparison.py`) |
| PyTorch/upstream check (scale-free N/A, paper ETH3D/TDX multi-view, local 66-set PyTorch, ggml vs torch parity) | `../benchmarks/results/fleet/pytorch_official_check.md` + `../benchmarks/results/fleet/pytorch_check/` |
| weight error | `weight_error_budget_q8_0.json` |
| memory schedule | `bench_memory.md` / `.json`; three-mode runtime evidence in `memory_modes_cuda.md` |
| upstream default schedule gate | `gate_schedule/schedule_gate_matrix.md` / `.json` |
| upstream default schedule latency | `bench_latency_cuda_f16_upstream.json` / `_mmq.json` |
| single-tile vs chunked route A/B | `bench_single_tile_cuda.json` |
| W8A16 resident memory + numeric A/B | `w8a16_resident_cuda.{json,md}`, `w8a16_resident_vulkan.{json,md}` |
| W8A16 tolerance survey, root cause, before/after, speed stack | `w8a16_tolerance.md`, `accuracy_cuda_f16_upstream_11pass.json`, `bench_latency_cuda_f16_upstream.json` |
| multi-process sparse resume | `sparse_resume_dist.md` / `.log` |
| roll-up | `REPORT.md`, `STATUS.md` |
