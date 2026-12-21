# PyTorch / upstream check — LoopMap vs VGGT-Omega

Generated 2026-12-17 from the landed 66-set per-set JSONs under
`benchmarks/results/fleet/pytorch_check/` (PyTorch 2.7.1+cu126,
RTX 4090, official MapAnything ETH3D WAI data, the same vendored metric
code as every other table in this repository) and the published paper
Tab. 34 rows. The retired 130-set 2-view result files and analysis were
deleted; all model-quality accuracy here is TDX-style ETH3D multi-view.

## 1. Metric scale: LoopMap is scale-free by design

LoopMap's official inference contract (`loopmap/inference.py`,
`README.md`) states that poses are relative to the first view **up to an
unknown global scale**, and depth shares that scale. The checkpoint has
no metric-scale head: the camera head emits a 9-D pose encoding
(translation + quaternion + FoV) and the dense head emits z-depth only.
The LoopMap paper therefore never reports `metric_scale_abs_rel`; its
dense metrics are scale-aligned (`avg_dis` normalization) AbsRel, inliers
and ray error plus Sim(3)-aligned ATE.

The reference models `metric_scale_abs_rel` column is only a real metric
for `pi4`, `pi3x` and `mapanything`, which have metric-scale heads. For a
non-metric model a wrapper can fall back to the ratio of average-distance
norm factors; that is arbitrary and **not a model output**, so LoopMap is
left as N/A in the fleet tables and is not plotted on that panel.

## 2. Local PyTorch 66-set TDX-style ETH3D multi-view reproduction

Protocol: official MapAnything ETH3DWAI random-walk covisibility sampling
(seed 777, covisibility 0.025), 1 set per (scene, count) pair = 66 sets
across views 2–32, 512x336, equal-weight aggregation over view counts.
Model forwards keep their official precision (bf16 autocast / TF32), while
all metrics are computed with TF32 off in exact FP32.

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

Per-view-count `pose_auc_5` (66-set reproduction):

| views | LoopMap | VGGT-Ω |
|---|---|---|
| 2 | 81.54 | 81.54 |
| 4 | 91.79 | 88.72 |
| 8 | 94.84 | 80.55 |
| 16 | 97.08 | 79.11 |
| 24 | 96.20 | 74.07 |
| 32 | 97.55 | 76.16 |

LoopMap wins every metric in the 66-set multi-view aggregate. At 2 views
the two models are tied on this sampler; the margin grows from 4+ views,
which is why the headline fleet charts use 2/4/8/16 views.

**C++↔PyTorch parity basis (2-view is reference only).** The
authoritative parity evidence is the aligned 4/8/16-view curves and the
924-set 2–32-view merged multi-view table (`bench_tdx_eth3d_merged.md`).
At 2 views the C++ 50-set f16 file and this PyTorch 66-set 2-view subset
(13 sets each) differ on exactly one set, `DSC_0634`: C++ `pose_auc_5` 80
vs PyTorch 60 (one 20-point discrete bin), while its continuous metrics
agree closely (ATE 0.00193 vs 0.00204, ray 0.363° vs 0.375°, depth 0.0111
vs 0.0112, pointmaps 0.0142 vs 0.0144); the other 12 sets match exactly.
The 2-view mean is C++ 83.08 vs PyTorch 81.54, so 2-view AUC@5 is not
claimed to be identical.

## 3. Upstream official ETH3D and TDX context

Published LoopMap paper ETH3D rows (arXiv:2612.10865 Tab. 34, 924 sets,
2–32 views; paper prints ATE ×100 and AbsRel/inliers in percent, converted
to raw units here; COLMAP/GLOMAP are sparse SfM and the paper leaves their
dense depth/pointmap cells blank):

| method | AUC@1 | AUC@5 | AUC@30 | ATE | ray° | depth | depth inlier | pointmaps | pointmaps inlier |
|---|---|---|---|---|---|---|---|---|---|
| COLMAP | 17.3 | 47.5 | 80.0 | 0.0274 | 5.23 | — | — | — | — |
| COLMAP (full res.) | 21.4 | 53.4 | 82.8 | 0.0264 | 4.97 | — | — | — | — |
| GLOMAP | 22.1 | 57.1 | 86.3 | 0.0135 | 2.71 | — | — | — | — |
| VGGT-Ω | 24.7 | 82.0 | 97.0 | 0.0035 | 0.49 | 0.013 | 0.940 | 0.017 | 0.916 |
| LoopMap adaptive | 63.5 | 91.5 | 98.5 | 0.0015 | 0.17 | 0.010 | 0.944 | 0.012 | 0.939 |

The official 23-dataset TDX aggregate on the project page tells the same
story: LoopMap adaptive vs VGGT-Ω — pose AUC@5 78.3 vs 57.3, AUC@1 43.1
vs 22.8, ATE×100 1.76 vs 5.49, ray 0.50° vs 1.70°, depth inlier 66.8% vs
43.9%, point-map inlier 64.9% vs 37.5%.

## 4. ggml end-to-end confirmation

TDX-style ETH3D 924-set table (`bench_tdx_eth3d_merged.md`, views
2/4/8/16/24/32, chunked schedule at 24/32): torch vs cpp — AUC@5 94.1194
vs 94.1409, ATE 0.0042 vs 0.0043, ray 0.2379 vs 0.2377, depth_abs_rel
0.0123 vs 0.0123, pointmaps_abs_rel 0.0159 vs 0.0158, depth/pointmap
inliers 0.9298/0.9385 vs 0.9300/0.9390. The 50-set 2–16-view fleet files
(`fleet/multiview/loopmap_{f16,q8_0}.json`) and the 66-set PyTorch file
above provide the matching multi-view checks. The authoritative
C++↔PyTorch parity basis is the aligned 4/8/16-view curves and this
924-set merged multi-view table; 2-view is reference only (`DSC_0634`
differs by one 20-point AUC@5 bin while its continuous metrics agree
closely).

The full trace and evidence are in
`benchmarks/results/fleet/pytorch_check/` (the two regenerated 66-set
JSONs) and `benchmarks/results/fleet/fleet_latency_unified.json`.

## 5. Evaluator bugs found and fixed

- `mat_to_quat` in `scripts/bench_official_eth3d.py` used a trace-only
  square root that loses the quaternion axis sign near 180° rotations; it
  was replaced with the branch-selecting PyTorch3D/MapAnything conversion
  (`mapanything_min.metrics.mat_to_quat`).
- The 66-set PyTorch JSONs had been generated under a TF32-on metric path:
  the relative-pose bmm in the metric computation is sensitive to TF32's
  10-bit mantissa at 2 views (it flipped AUC 20-point bins). Both
  `bench_multiview_fleet.metric_row()` and `bench_tdx_eth3d.dense_metrics()`
  now force TF32 off during metric computation, and
  `scripts/bench_pytorch_multiview.py` regenerated the LoopMap and VGGT-Ω
  66-set JSONs. LoopMap's 2-view AUC@5 moved from the stale 75.38 to
  81.54 (C++ 83.08); dense metrics were unchanged.
- Per-set residual after the fix (2-view is reference only; the
  authoritative parity basis is the 4/8/16-view curves and the 924-set
  merged table in §4): the 2-view LoopMap files have 13 sets each; 12 of 13
  match exactly between torch (81.54 average) and C++ f16 (83.08). The only
  differing set is set 1 (`DSC_0634`): C++ `pose_auc_5` 80 vs torch 60 (one
  20-point bin), while its continuous metrics agree closely (ATE 0.00193 vs
  0.00204, ray 0.363° vs 0.375°, depth 0.0111 vs 0.0112, pointmaps 0.0142
  vs 0.0144). The old TF32-on path flipped several sets; e.g. set 7
  (`DSC_0439`) measured AUC@1/5/30 100/100/100 with rot 0.50° under TF32 off
  vs 0/80/96.7 with rot 1.74° under TF32 on.

## 6. Multimodal prior-assisted protocol (MapAnything / Pi3X)

MapAnything and Pi3X are unified multi-modal models whose official forwards
accept geometric conditions; their default comparison arms in this
repository therefore feed every available ETH3D GT prior:
- MapAnything (`ray_directions_cam`, `depth_along_ray`,
  `camera_pose_quats/trans`, `is_metric_scale=True`; official
  checkpoint-default config);
- Pi3X (`intrinsics=K`, `depths=depthmap` z-depth, `poses=camera_pose` 4x4).
Their images-only and GT-intrinsics-only arms are reported as ablations.
Only MapAnything and Pi3X accept geometric priors; the other fleet models
have no prior input path and stay images-only. Evaluated on the identical
50-set TDX-style sampler (`scripts/bench_prior_assisted_torch.py`,
`fleet/prior_assisted/*.json`, official PyTorch arms, metrics TF32-off; C++
all-prior parity in `fleet/multiview/{mapanything,pi3x}_all_priors_*.json`:
MapAnything f16 AUC@5 98.25 / ATE 0.00923, q5_K 97.72 / 0.00878; Pi3X f16
AUC@5 88.51 / ATE 0.00433, q6_K 86.58 / 0.00497):

- MapAnything: images-only AUC@5 55.39 → GT intrinsics 67.53 → all GT
  priors (default) **98.25**; ATE 0.0236 → 0.0156 → **0.0093**; z_depth
  0.0459 → 0.0325 → **0.0433**; pointmaps 0.0561 → 0.0418 → **0.0489**;
  metric_scale 0.1635 → 0.1553 → **0.0366**.
- Pi3X: images-only AUC@5 71.74 → GT intrinsics 87.01 → all GT priors
  (default) **88.56**; ATE 0.0151 → 0.0065 → **0.0043**; z_depth 0.0291 →
  0.0158 → **0.0062**; pointmaps 0.0356 → 0.0218 → **0.0115**; metric_scale
  0.2569 → 0.2504 → **0.2158**.

The C++ integration is not images-only any more: `MultiViewRecon` now keeps
the geometric-input encoders in the rebuilt MapAnything/Pi3X GGUFs,
implements the official ray/intrinsics/depth/pose fusion graph and accepts
the same prior files in `vggt-cli` (`--rays`, `--intrinsics`, `--depth`,
`--depth-z`, `--poses`, `--pose-quats/--pose-trans`, `--is-metric-scale`,
or bin-list tokens), emitting the official output contract
(`.pose.bin`, `.pose_raw.bin`, `.local_points.bin` = pts3d_cam,
`.points.bin`, `.ray_directions.bin`, `.depth.bin` = camera-frame z,
`.depth_along_ray.bin`, `.depth_z.bin`, `.intrinsics.bin`, `.conf.bin`,
`.mask.bin` = sigmoid, `.non_ambiguous_mask.bin`,
`.non_ambiguous_mask_logits.bin`, `.scale.bin`). Full tables, fairness
boundary and the per-view chart: `benchmarks/charts/fleet/fleet_summary.md`
(`prior_assisted_multimodal.png`).

## Bottom line

- LoopMap has no metric-scale output because it is genuinely scale-free;
  N/A is correct.
- Local PyTorch multi-view (66 sets, 2–32 views) puts LoopMap ahead of
  VGGT-Ω on every metric; upstream official ETH3D (Tab. 34) puts LoopMap
  ahead of VGGT-Ω, COLMAP, COLMAP full-res and GLOMAP on every reported
  metric.
- ggml C++ matches PyTorch LoopMap at rounding / one-set level on the
  authoritative 924-set merged multi-view table (and the aligned 4/8/16-view
  curves); the retired 130-set 2-view tables are gone.
