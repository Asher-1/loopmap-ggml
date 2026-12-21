# Fleet comparison — TDX-style ETH3D multi-view accuracy vs speed

Accuracy = **TDX-style ETH3D multi-view** (official MapAnything ETH3DWAI random-walk sampler, seed 777, covisibility 0.025): views 2 / 4 / 8 / 16, one set per (scene, count) pair = **50 sets** (13/13/13/11 sets per view count), 512x336 for patch-16 models (vggt-omega / pi4 / LoopMap) and 518x336 for patch-14 models (pi3x / mapanything / pi3 / vggt-1b), equal weight per view count. Landed inputs: `benchmarks/results/fleet/multiview/*.json` from `scripts/bench_multiview_fleet.py` (C++ f16 and shipped K tier, same vendored metric code); the default all-prior arms of MapAnything and Pi3X are `multiview/{mapanything,pi3x}_all_priors_*.json` from the same script with `--prior-mode all_priors` (rebuilt C++ multimodal GGUF and `vggt-cli`), while `{mapanything,pi3x}_{f16,K}.json` are their images-only ablations. Prior-assisted inputs (MapAnything / Pi3X; official PyTorch forward): `benchmarks/results/fleet/prior_assisted/*.json` from `scripts/bench_prior_assisted_torch.py` (same sampler/metrics). Latency / torch-baseline inputs: the unified same-session `benchmarks/results/fleet/fleet_latency_unified.json` (all 8 models, shared 512/518 frames derived from the same pair, common torch fp32 baseline for every model; LoopMap's official bf16 recipe also recorded); MapAnything/Pi3X C++ CUDA/Vulkan rows use the 2026-12-21 prior-mode measurements (`latency_{mapanything,pi3x}_*all_priors*`). GGUF sizes / resolutions: `benchmarks/results/fleet/fleet_reference_gguf.json`, read from the shipped GGUF files (MultiViewRecon and local `models/gguf`); the file contains no accuracy or latency fields. Nothing here is hand-typed.

## Fairness rules (what makes the LoopMap point comparable)

- **Accuracy protocol & why 2–16 views**: multi-view accuracy is the only maintained accuracy protocol; the retired 130-set 2-view tables were removed. Every model here runs the same 2/4/8/16-view sampler, resolutions, metric code and C++ tiers. The common panel stops at 16 views because the reference CLI has no chunked schedule and 32 views OOMs on the 24 GB card (measured graph allocations 15–30 GiB plus 4–4.8 GB weights; LoopMap's plain schedule needs 17.4/30.6 GiB at 24/32 and uses its chunked schedule there). LoopMap's full 2–32-view ETH3D table (`bench_tdx_eth3d_merged.md`) and the official paper 2–32-view/TDX comparisons are reported in `benchmarks/results/fleet/pytorch_official_check.md`. `rot_err_deg` / `center_err` / `rot_auc_30` use the exact fleet `se3_to_relative_pose_error` definitions; `metric_scale_abs_rel` is a real metric only for pi4 / pi3x / mapanything, arbitrary avg-dis proxies for the other reference rows, and N/A for scale-free LoopMap (not plotted on that panel).
- **MapAnything & Pi3X default = multimodal all-priors; other models images-only**: both are multimodal unified architectures whose official forward accepts geometric conditions, so their default C++ comparison rows feed every available ETH3D GT prior (MapAnything rays + depth_along_ray + camera pose quats/trans + metric scale; Pi3X intrinsics + z-depth + camera poses) via the rebuilt multimodal GGUFs/CLI. Their images-only and GT-intrinsics-only arms remain as ablations in the multimodal section below. Only MapAnything and Pi3X accept official geometric priors; the other fleet models have no prior input path and run images-only. The C++ runtime emits the official multi-output contract for every prior modality (see the multimodal section).
- **Dust3r**: pair-wise model (CLI rejects S>2), so it has no multi-view accuracy point; its latency / size remain in the speed table.
- **Latency**: all rows are re-measured in one unified 2026-12-17 session on the same RTX 4090 (sequential arms with SM clock boost) at S=2 square inputs: 512x512 for patch-16 models and 518x518 for patch-14 models, where the 518 input is the same two frames as `/tmp/frames512.bin` bilinearly resized (the old `/tmp/frames518.bin` had two identical views and is not used). MapAnything/Pi3X CUDA and Vulkan C++ rows instead use the 2026-12-21 prior-mode measurements (same frames, `bench_latency.py --tag all_priors`), because their default accuracy arms include the prior branches; their CPU rows and all torch fp32 baselines remain the unified 2026-12-17 session. P50 for GPU is the lower median of 10 timed iterations after 3 warmups; CPU uses warmup 1 + repeats 3; load and graph build are excluded. Shared desktop load still varies, so the raw samples and GPU clocks are recorded in `fleet_latency_unified.json` / `latency_*_all_priors_*.json`. This is the steady-state latency convention, not an accuracy metric.
- **Latency statistic & loop**: the reference vggt-cli reports the lower median of 10 in-process timed iterations after warmups, and `loopmap-cli` now emits the same statistic (`inference_total_p50` = lower median of 10 timed iterations after 3 warmups on GPU, 3 iterations after 1 warmup on CPU; load/graph-build excluded). LoopMap runs its adaptive refinement loop (K_stop = 10 passes on this frame pair — the 336x512 latency frames need 11, so quote the pass count with the number), while the other models are single-pass.
- **Torch baseline**: speedup uses the same torch fp32 CUDA baseline (no autocast, TF32 off, model-internal autocast islands disabled) for every model, measured in the same unified session on the same frames. LoopMap's official bf16 autocast + TF32 baseline is measured too and reported in the speed notes; its fp32 baseline is 891.5 ms.
- **Size**: GGUF file size in decimal GB. LoopMap ships f16 and q8_0 only (no K tier), so its K-tier column / ring carries q8_0 exactly like pi4 and vggt-1b. `loopmap-tiny-f32.gguf` is a graph regression fixture with random weights and is not plotted.
- **Legacy protocol removed**: the 130-set 2-view result tables and their derived tier-attribution artifacts were deleted; no ranking or headline number uses that protocol.
- **C++↔PyTorch parity basis**: the authoritative evidence is the aligned 4/8/16-view multi-view curves and the 924-set 2–32-view merged multi-view table (`bench_tdx_eth3d_merged.md`); 2-view is reference only (detailed note under the local PyTorch table).

## Accuracy — TDX-style ETH3D multi-view (C++ f16 / shipped K tier)

Each cell is `f16 / K tier` (the shipped tier names are in the footnote); `— (pairwise only)` marks dust3r (S=2 only).

| Model | pointmaps | z_depth | ATE | AUC@5 | rot° | metric_scale |
|---|---|---|---|---|---|---|
| vggt-omega | 0.0252 / 0.0267 | 0.0165 / 0.0166 | 0.0075 / 0.0088 | 82.7 / 78.1 | 0.618 / 0.832 | 0.7694 / 0.7686 |
| pi4 | 0.0302 / 0.0301 | 0.0230 / 0.0228 | 0.0102 / 0.0101 | 76.6 / 76.6 | 0.782 / 0.783 | 0.2024 / 0.2032 |
| pi3x | 0.0117 / 0.0128 | 0.0062 / 0.0064 | 0.0043 / 0.0050 | 88.5 / 86.6 | 0.407 / 0.481 | 0.2165 / 0.2187 |
| mapanything | 0.0489 / 0.0489 | 0.0433 / 0.0435 | 0.0092 / 0.0088 | 98.3 / 97.7 | 0.236 / 0.290 | 0.0357 / 0.0356 |
| pi3 | 0.0558 / 0.0558 | 0.0448 / 0.0411 | 0.0290 / 0.0266 | 61.8 / 58.7 | 1.020 / 1.004 | 0.7348 / 0.7365 |
| vggt-1b | 0.0436 / 0.0440 | 0.0365 / 0.0370 | 0.0196 / 0.0200 | 61.0 / 60.4 | 1.288 / 1.309 | 0.7856 / 0.7858 |
| dust3r | — (pairwise only) | — (pairwise only) | — (pairwise only) | — (pairwise only) | — (pairwise only) | — (pairwise only) |
| loopmap | 0.0162 / 0.0166 | 0.0128 / 0.0130 | 0.0040 / 0.0039 | 91.8 / 91.8 | 0.277 / 0.294 | — |

Tier names: vggt-omega=q6_K, pi4=q8_0, pi3x=q6_K, mapanything=q5_K, pi3=q5_K, vggt-1b=q8_0, dust3r=q6_K, loopmap=q8_0. LoopMap has no metric-scale head, so its scale cell is N/A. `rot_err_deg` and `metric_scale_abs_rel` are also stored in the per-model JSONs under `benchmarks/results/fleet/multiview/`. MapAnything and Pi3X default rows above are the **multimodal all-priors** arms (MapAnything: GT rays + depth_along_ray + camera poses + metric scale; Pi3X: GT intrinsics + z-depth + camera poses; matching the rebuilt C++ multimodal GGUFs/CLI): MapAnything reaches AUC@5 98.3, ATE 0.0092, z_depth 0.0433, pointmaps 0.0489, rot 0.236°, metric_scale 0.0357; Pi3X reaches pointmaps 0.0117, z_depth 0.0062, ATE 0.0043, AUC@5 88.5, rot 0.407°, metric_scale 0.2165. Their images-only ablations (MapAnything AUC@5 55.4 vs C++ f16 55.4; Pi3X 71.7 vs 71.3) match official PyTorch images-only, so the low images-only scores are model behaviour on that ablation, not a harness bug — but they are not the models' multi-modal ceilings. The GT-intrinsics-only arms reach AUC@5 67.5 (MapAnything) / 87.0 (Pi3X); full per-view multimodal tables and the fairness boundary are in the multimodal section below. All six fleet-chart metrics for LoopMap's two shipped tiers:

| LoopMap arm | pointmaps_abs_rel | z_depth_abs_rel | pose_ate_rmse | pose_auc_5 | rot_err_deg | metric_scale_abs_rel |
|---|---|---|---|---|---|---|
| cpp f16 (multi-view 2–16) | 0.0162 | 0.0128 | 0.0040 | 91.8 | 0.2768 | N/A |
| cpp q8_0 (multi-view 2–16) | 0.0166 | 0.0130 | 0.0039 | 91.8 | 0.2939 | N/A |

### Multimodal prior-assisted protocol (MapAnything / Pi3X)

Inputs: `benchmarks/results/fleet/prior_assisted/*.json` from `scripts/bench_prior_assisted_torch.py` — same TDX-style 50-set sampler/metric code, official PyTorch forward — plus the C++ all-prior rows from `multiview/mapanything_all_priors_{f16,q5_K}.json` and `multiview/pi3x_all_priors_{f16,q6_K}.json` (rebuilt C++ multimodal GGUF/CLI). Both MapAnything and Pi3X are multimodal unified architectures, so their **default comparison arms are `all_priors`**: MapAnything feeds the official checkpoint-default config (`overall_prob=1`, `dropout_prob=0`, `ray_dirs_prob=1`, `depth_prob=1`, `cam_prob=1`, `sparse_depth_prob=0`) with `ray_directions_cam`, `depth_along_ray`, `camera_pose_quats/trans` and `is_metric_scale=True`; Pi3X feeds its official multimodal conditions `intrinsics=K`, `depths=depthmap` (z-depth) and `poses=camera_pose` 4x4. `images_only` and `intrinsics_prior` remain as ablations. Only MapAnything and Pi3X accept official geometric priors; the other fleet models have no prior input path and stay images-only. The rebuilt C++ all-prior arms agree at f16 rounding: MapAnything f16 AUC@5 98.3 / ATE 0.0092 (q5_K 97.7 / 0.0088), Pi3X f16 AUC@5 88.5 / ATE 0.0043 (q6_K 86.6 / 0.0050).

| Model | arm | AUC@1 | AUC@5 | AUC@30 | ATE | ray° | z_depth | pointmaps | rot° | metric_scale |
|---|---|---|---|---|---|---|---|---|---|---|
| mapanything | images-only (torch) | 14.4 | 55.4 | 84.6 | 0.0236 | 0.93 | 0.0459 | 0.0561 | 1.271 | 0.1635 |
| mapanything | + GT intrinsics (calibrated_sfm, torch) | 23.7 | 67.5 | 90.8 | 0.0156 | 0.27 | 0.0325 | 0.0418 | 0.996 | 0.1553 |
| mapanything | ALL GT priors (default; all official modalities, torch) | 95.0 | 98.3 | 99.6 | 0.0093 | 0.24 | 0.0433 | 0.0489 | 0.236 | 0.0366 |
| pi3x | images-only (torch) | 48.6 | 71.7 | 90.2 | 0.0151 | 0.65 | 0.0291 | 0.0356 | 0.716 | 0.2569 |
| pi3x | + GT intrinsics (calibrated_sfm, torch) | 70.0 | 87.0 | 96.8 | 0.0065 | 0.23 | 0.0158 | 0.0218 | 0.542 | 0.2504 |
| pi3x | ALL GT priors (default; all official modalities, torch) | 73.4 | 88.6 | 97.8 | 0.0043 | 0.24 | 0.0062 | 0.0115 | 0.409 | 0.2158 |
| mapanything | ALL GT priors (default; C++ f16, rebuilt GGUF) | 95.1 | 98.3 | 99.6 | 0.0092 | 0.24 | 0.0433 | 0.0489 | 0.236 | 0.0357 |
| mapanything | ALL GT priors (default; C++ q5_K, rebuilt GGUF) | 92.5 | 97.7 | 99.5 | 0.0088 | 0.24 | 0.0435 | 0.0489 | 0.290 | 0.0356 |
| pi3x | ALL GT priors (default; C++ f16, rebuilt GGUF) | 73.1 | 88.5 | 97.8 | 0.0043 | 0.24 | 0.0062 | 0.0117 | 0.407 | 0.2165 |
| pi3x | ALL GT priors (default; C++ q6_K, rebuilt GGUF) | 63.6 | 86.6 | 97.5 | 0.0050 | 0.25 | 0.0064 | 0.0128 | 0.481 | 0.2187 |

Per-view means (the final column above is the equal-weight mean of the 2/4/8/16-view means):

| Model | arm | AUC@5 2v | 4v | 8v | 16v | ATE 2v | 4v | 8v | 16v |
|---|---|---|---|---|---|---|---|---|---|
| mapanything | images-only (torch) | 56.9 | 61.5 | 56.5 | 46.5 | 0.0068 | 0.0199 | 0.0289 | 0.0390 |
| mapanything | + GT intrinsics (calibrated_sfm, torch) | 70.8 | 73.1 | 66.4 | 59.8 | 0.0091 | 0.0124 | 0.0182 | 0.0228 |
| mapanything | ALL GT priors (default; all official modalities, torch) | 100.0 | 99.7 | 97.7 | 95.5 | 0.0078 | 0.0097 | 0.0108 | 0.0090 |
| pi3x | images-only (torch) | 69.2 | 77.4 | 69.9 | 70.3 | 0.0116 | 0.0150 | 0.0154 | 0.0185 |
| pi3x | + GT intrinsics (calibrated_sfm, torch) | 90.8 | 88.7 | 84.8 | 83.7 | 0.0046 | 0.0066 | 0.0067 | 0.0079 |
| pi3x | ALL GT priors (default; all official modalities, torch) | 87.7 | 89.5 | 87.6 | 89.4 | 0.0023 | 0.0037 | 0.0054 | 0.0057 |
| mapanything | ALL GT priors (default; C++ f16, rebuilt GGUF) | 100.0 | 99.7 | 97.7 | 95.6 | 0.0077 | 0.0096 | 0.0107 | 0.0088 |
| mapanything | ALL GT priors (default; C++ q5_K, rebuilt GGUF) | 98.5 | 99.7 | 97.5 | 95.1 | 0.0072 | 0.0092 | 0.0104 | 0.0084 |
| pi3x | ALL GT priors (default; C++ f16, rebuilt GGUF) | 87.7 | 89.2 | 87.9 | 89.3 | 0.0024 | 0.0038 | 0.0053 | 0.0059 |
| pi3x | ALL GT priors (default; C++ q6_K, rebuilt GGUF) | 87.7 | 88.5 | 85.5 | 84.6 | 0.0025 | 0.0043 | 0.0060 | 0.0071 |

Supplying GT priors changes the scores:

- **mapanything (+ GT intrinsics)**: AUC@5 55.4 → 67.5 (+12.1 pt), ATE 0.0236 → 0.0156 (-33.8%), z_depth 0.0459 → 0.0325 (-29.2%), pointmaps 0.0561 → 0.0418 (-25.6%), ray 0.93° → 0.27°
- **mapanything (default all GT priors)**: AUC@5 55.4 → 98.3 (+42.9 pt), ATE 0.0236 → 0.0093, z_depth 0.0459 → 0.0433, pointmaps 0.0561 → 0.0489, ray 0.93° → 0.24°, rot 1.271° → 0.236°, metric_scale 0.1635 → 0.0366
- **pi3x (+ GT intrinsics)**: AUC@5 71.7 → 87.0 (+15.3 pt), ATE 0.0151 → 0.0065 (-57.3%), z_depth 0.0291 → 0.0158 (-45.7%), pointmaps 0.0356 → 0.0218 (-38.7%), ray 0.65° → 0.23°
- **pi3x (default all GT priors)**: AUC@5 71.7 → 88.6 (+16.8 pt), ATE 0.0151 → 0.0043, z_depth 0.0291 → 0.0062, pointmaps 0.0356 → 0.0115, ray 0.65° → 0.24°, rot 0.716° → 0.409°, metric_scale 0.2569 → 0.2158

Benchmark context: LoopMap's C++ f16 images-only row scores AUC@5 91.8, ATE 0.0040, z_depth 0.0128, pointmaps 0.0162, rot 0.277°. Against **mapanything all-prior C++ f16** (AUC@5 98.3, ATE 0.0092, z_depth 0.0433, pointmaps 0.0489, rot 0.236°, metric_scale 0.0357): LoopMap leads ATE, ray, z_depth, pointmaps; mapanything leads AUC@1, AUC@5, AUC@30, rot, metric_scale (N/A for scale-free LoopMap); against **pi3x all-prior C++ f16** (AUC@5 88.5, ATE 0.0043, z_depth 0.0062, pointmaps 0.0117, rot 0.407°, metric_scale 0.2165): LoopMap leads AUC@1, AUC@5, AUC@30, ATE, ray, rot; pi3x leads z_depth, pointmaps, metric_scale (N/A for scale-free LoopMap).

- MapAnything `images_only` sets `overall_prob=0.0`, `dropout_prob=1.0` and all geometric probs 0; `intrinsics_prior` = official `calibrated_sfm` config (`overall_prob=1.0`, `dropout_prob=0.0`, `ray_dirs_prob=1.0`, `depth_prob=0.0`, `cam_prob=0.0`) with GT ray_directions_cam; `all_priors` (default) = official checkpoint-default config (`overall_prob=1.0`, `dropout_prob=0.0`, ray/depth/cam probs 1, `sparse_depth_prob=0`) with GT ray_directions_cam, depth_along_ray, camera_pose_quats/trans and is_metric_scale=True.
- Pi3X `all_priors` (default) passes `intrinsics=K`, `depths=depthmap` (z-depth) and `poses=camera_pose` 4x4 to the official forward; `intrinsics_prior` passes only `intrinsics=K` (official `calibrated_sfm`). Its official forward and the C++ runtime also accept rays/depth/poses ablations. Only MapAnything and Pi3X have an official geometric-prior input path; the other fleet models stay images-only.
- `metric_scale_abs_rel` is a real metric-scale error for both models; MapAnything scores 0.163 (images-only) / 0.155 (GT intrinsics) / 0.037 (all GT priors), Pi3X 0.257 / 0.250 / 0.216; MapAnything's all-prior value is the best of the reference models. MapAnything's images-only score is not a harness bug (C++ f16 and official PyTorch images-only agree), but it understates the model's multi-modal capacity.
- Paired torch images-only sanity check (same wrapper as the prior arm): mapanything AUC@5 55.39 vs C++ 55.4, ATE 0.0236 vs 0.0235; pi3x AUC@5 71.74 vs C++ 71.3, ATE 0.0151 vs 0.0152 — matches the C++ f16 images-only rows within f16/implementation rounding, so the deltas above are within-arm comparisons.
- C++ multimodal integration: the sibling `MultiViewRecon` `vggt-cli` + rebuilt MapAnything/Pi3X GGUFs now consume the same optional prior files (`--rays`, `--intrinsics`, `--depth`, `--depth-z`, `--poses`, `--pose-quats/--pose-trans`, `--is-metric-scale 0|1`, or bin-list `rays= intrinsics= depth= depth_z= poses= pose_quats= pose_trans= metric=` tokens) and write the official output contract `.pose.bin`, `.pose_raw.bin`, `.local_points.bin` (pts3d_cam), `.points.bin`, `.ray_directions.bin`, `.depth.bin` (camera-frame z), `.depth_along_ray.bin`, `.depth_z.bin`, `.intrinsics.bin`, `.conf.bin`, `.mask.bin` (sigmoid), `.non_ambiguous_mask.bin`, `.non_ambiguous_mask_logits.bin`, `.scale.bin`; C++ all-prior parity evidence is in `benchmarks/results/fleet/multiview/{mapanything,pi3x}_all_priors_*.json`.
- Prior-mode latency (2026-12-21 `bench_latency.py`, same S=2 518x518 frames, raw `latency_*_all_priors_*.json`): C++ MapAnything CUDA f16 264.2 ms / q5_K 157.3 ms (images-only same-session 250.2 / 132.2), Vulkan f16 183.4 / q5_K 187.1 ms; C++ Pi3X CUDA f16 407.2 ms / q6_K 247.7 ms (images-only same-session 316.0 / 215.4), Vulkan f16 716.0 / q6_K 771.0 ms. The speed table uses these prior-mode CUDA/Vulkan C++ latencies for mapanything / pi3x (torch fp32 baseline and CPU rows remain the unified 2026-12-17 session).
- Reproduce with `python3 scripts/bench_prior_assisted_torch.py --arch mapanything|pi3x --mode images_only|intrinsics_prior|all_priors --out benchmarks/results/fleet/prior_assisted/<file>.json` (`--mvr-root` defaults to the sibling `MultiViewRecon` checkout).

### Official / upstream multi-view context (PyTorch reference)

Published LoopMap paper ETH3D rows (arXiv:2612.10865 Tab. 34, 924 sets, 2–32 views; COLMAP / COLMAP full-res / GLOMAP are sparse SfM and report pose metrics only):

| method | AUC@1 | AUC@5 | AUC@30 | ATE | ray° | depth | depth inlier | pointmaps | pointmaps inlier |
|---|---|---|---|---|---|---|---|---|---|
| COLMAP | 17.3 | 47.5 | 80.0 | 0.0274 | 5.23 | — | — | — | — |
| COLMAP (full res.) | 21.4 | 53.4 | 82.8 | 0.0264 | 4.97 | — | — | — | — |
| GLOMAP | 22.1 | 57.1 | 86.3 | 0.0135 | 2.71 | — | — | — | — |
| VGGT-Ω | 24.7 | 82.0 | 97.0 | 0.0035 | 0.49 | 0.013 | 0.940 | 0.017 | 0.916 |
| LoopMap adaptive | 63.5 | 91.5 | 98.5 | 0.0015 | 0.17 | 0.010 | 0.944 | 0.012 | 0.939 |

Local PyTorch TDX-style ETH3D multi-view reproduction (66 sets, 2–32 views, 1 set per scene×count, equal weight per view count; same sampler/metric code as every table in this repository):

| metric | LoopMap (PyTorch) | VGGT-Ω (PyTorch) |
|---|---|---|
| pose_auc_1 | 86.44 | 47.05 |
| pose_auc_5 | 93.17 | 80.02 |
| pose_auc_30 | 98.42 | 95.90 |
| pose_ate_rmse | 0.00351 | 0.00819 |
| ray_dirs_err_deg | 0.1822 | 0.6800 |
| depth_abs_rel | 0.0118 | 0.0168 |
| depth_inlier_thres_103 | 0.9230 | 0.8646 |
| pointmaps_abs_rel | 0.0144 | 0.0253 |
| pointmaps_inlier_thres_103 | 0.9388 | 0.8956 |

- LoopMap wins every metric on the local multi-view protocol.
- Official 23-dataset TDX aggregate (project page), LoopMap adaptive vs VGGT-Ω: AUC@5 78.3 vs 57.3, AUC@1 43.1 vs 22.8, ATE×100 1.76 vs 5.49, ray 0.50° vs 1.70°, depth inlier 66.8% vs 43.9%, point-map inlier 64.9% vs 37.5%.
- ggml C++ matches PyTorch LoopMap at rounding level on the 924-set 2–32-view table (AUC@5 94.1409 vs 94.1194, ATE 0.0043 vs 0.0042, ray 0.2377° vs 0.2379°; see `bench_tdx_eth3d_merged.md`).

**C++↔PyTorch parity basis.** The authoritative C++↔PyTorch parity evidence is the aligned 4/8/16-view multi-view curves (multiview_eth3d.png) and the 924-set 2–32-view merged multi-view table (bench_tdx_eth3d_merged.md); 2-view is reference only.

At 2 views the C++ 50-set f16 file and the local PyTorch 66-set 2-view subset (13 sets each) differ on exactly one set, `DSC_0634`: C++ `pose_auc_5` 80 vs PyTorch 60 (one 20-point discrete AUC@5 bin), while its continuous metrics agree closely (ATE 0.00193 vs 0.00204, ray 0.363° vs 0.375°, depth 0.0111 vs 0.0112, pointmaps 0.0142 vs 0.0144); the other 12 sets match exactly. The 2-view mean is C++ 83.08 vs PyTorch 81.54; 2-view AUC@5 is not claimed to be identical.

## Speed (ms, P50; speedup = unified torch fp32 CUDA / cpp)

| Model | shape | torch fp32 CUDA (unified) | CUDA f16 | CUDA K tier | Vulkan f16 | Vulkan K tier | CPU f16 | CPU q8_0 | CUDA f16 speedup | CUDA K speedup | Vulkan f16 speedup | CUDA/Vulkan latency | CPU latency |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vggt-omega | 512x512 | 184.6 | 158.7 | 82.6 | 104.6 | 100.1 | 5349.8 | 6785.0 | 1.16x | 2.24x | 1.77x | 2026-12-17 | 2026-12-17 |
| pi4 | 512x512 | 329.8 | 161.5 | 161.1 | 263.4 | 281.8 | 12255.1 | 16228.9 | 2.04x | 2.05x | 1.25x | 2026-12-17 | 2026-12-17 |
| pi3x | 518x518 | 338.6 | 407.2 | 247.7 | 716.0 | 771.0 | 20801.2 | 18419.2 | 0.83x | 1.37x | 0.47x | 2026-12-21 | 2026-12-17 |
| mapanything | 518x518 | 277.6 | 264.2 | 157.3 | 183.4 | 187.1 | 11563.9 | 13802.5 | 1.05x | 1.76x | 1.51x | 2026-12-21 | 2026-12-17 |
| pi3 | 518x518 | 289.7 | 237.8 | 133.1 | 128.8 | 118.0 | 8513.6 | 12530.8 | 1.22x | 2.18x | 2.25x | 2026-12-17 | 2026-12-17 |
| vggt-1b | 518x518 | 339.2 | 290.8 | 186.3 | 191.3 | 174.2 | 15407.6 | 12623.8 | 1.17x | 1.82x | 1.77x | 2026-12-17 | 2026-12-17 |
| dust3r | 512x512 | 123.9 | 115.7 | 82.0 | 80.2 | 77.6 | 3880.2 | 4834.2 | 1.07x | 1.51x | 1.55x | 2026-12-17 | 2026-12-17 |
| loopmap | 512x512 | 891.5 | 355.5 | 390.2 | 483.0 | 534.6 | 61323.9 | 57030.4 | 2.51x | 2.28x | 1.85x | 2026-12-17 | 2026-12-17 |

Notes: each reference model ships f16 + q8_0 plus at most ONE measured K tier (q6_K for omega/pi3x/dust3r, q5_K for pi3/mapanything; pi4 and vggt-1b ship no K tier, so their K-tier column carries q8_0 — the same convention LoopMap follows for its q8_0 ring). Reference retired/never-shipped tiers are documented in the reference `fleet_summary.md` (MultiViewRecon/benchmarks/charts/fleet) and are not plotted here either. MapAnything/Pi3X CUDA/Vulkan C++ latency rows are the 2026-12-21 prior-mode measurements (`latency_*_all_priors_*.json`, same 518x518 S=2 frames), because their default accuracy arms include the prior branches; their CPU rows and every torch fp32 baseline remain the unified 2026-12-17 session.

LoopMap speed notes:
- Unified same-session torch baselines at 512x512 S=2 (warmup 3 + repeats 10, median): common fp32 no-autocast / TF32-off baseline **891.5 ms** for every model; LoopMap's official bf16 autocast + TF32 recipe is also recorded as **440.5 ms** (reported for reference only; the chart's speedup uses the common fp32 baseline).
  - vs torch fp32: CUDA f16 2.51x (355.5 ms cpp)
  - vs torch fp32: CUDA q8_0 2.28x (390.2 ms cpp)
  - vs torch fp32: Vulkan f16 1.85x (483.0 ms cpp)
  - vs torch fp32: Vulkan q8_0 1.67x (534.6 ms cpp)
- Adaptive stopping ran **10 passes** on this 512x512 frame pair in the verified CLI check for every arm (`executed_steps`/`stop_step` in the JSON; K_stop is input-dependent: 11 passes on the 336x512 schedule-A/B frames).
- Every table row except the MapAnything/Pi3X prior-mode CUDA/Vulkan cells was measured in one sequential session on 2026-12-17 (shared desktop RTX 4090, SM clock boost + before/after clock logged per arm in `benchmarks/results/fleet/fleet_latency_unified.json`); the two prior-mode rows were measured 2026-12-21 on the same frames (`latency_{mapanything,pi3x}_*all_priors*.json`). Patch-16 models use `/tmp/frames512.bin`; patch-14 models use the same frame pair bilinearly resized to 518x518 (`/tmp/frames518_from512.bin`, sha256 in that JSON). Shared desktop load is still present; the raw per-iteration samples are recorded there.

Session caveat: absolute latency varies with shared-desktop load even within one session; the P50 lower median and per-arm samples are reported, and all rows share the same session, frames and torch fp32 baseline policy here.

![accuracy vs latency](accuracy_vs_latency.png)

![speedup vs torch](speedup_vs_torch.png)

![size vs accuracy](size_vs_accuracy.png)

![multi-view views vs metrics](multiview_views_vs_metrics.png)

![multimodal prior-assisted](prior_assisted_multimodal.png)
