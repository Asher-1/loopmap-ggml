# LoopMap — TDX-style ETH3D multi-view benchmark (merged)

view counts [2, 4, 8, 16, 24, 32], 14 sets per (scene, count) pair, 512x336, seed 777, official MapAnything random-walk covisibility sampling.

Aggregation follows the paper: sets are averaged inside a view count, then the view counts are averaged with equal weight.

## Provenance

* 2 / 4 / 8 / 16 / 24 views, both arms, and 32 views torch: `bench_tdx_eth3d.md` — zero failures on every one of those rows.
* 32 views cpp: `bench_tdx_eth3d_32views_cpp.md` — re-run with the cpp arm only on the fixed harness. In the first run one 32-view cpp set died with a `cudaMalloc` OOM during the graph reserve and the old harness scored that resource failure as the worst possible accuracy (visible as `ray_dirs_err_deg` 2.2743 and `depth_abs_rel` inf).
* Both runs use the same data and seed, and the old and new `build-cuda` binaries are byte-identical on every output tensor (verified), so the merged table is one consistent measurement.

| metric | cpp | torch |
|---|---|---|
| pose_auc_1 | 82.2168 | 82.3888 |
| pose_auc_5 | 94.1409 | 94.1194 |
| pose_auc_30 | 98.7915 | 98.7903 |
| pose_ate_rmse | 0.0043 | 0.0042 |
| ray_dirs_err_deg | 0.2377 | 0.2379 |
| depth_abs_rel | 0.0123 | 0.0123 |
| depth_inlier_thres_103 | 0.9300 | 0.9298 |
| pointmaps_abs_rel | 0.0158 | 0.0159 |
| pointmaps_inlier_thres_103 | 0.9390 | 0.9385 |

## Published ETH3D rows (arXiv:2612.10865, Tab. 34) — NOT the same protocol

The paper's ETH3D rows use 924 image sets of 2-32 views; the composition is reproduced here (66 scene x count pairs x 14 sets = 924) but the paper's view-selection algorithm is not published, so the individual image sets may differ. Read these as context, not as a reproduction target.

| method | pose_auc_1 | pose_auc_5 | pose_auc_30 | pose_ate_rmse | ray_dirs_err_deg | depth_abs_rel | depth_inlier_thres_103 | pointmaps_abs_rel | pointmaps_inlier_thres_103 |
|---|---|---|---|---|---|---|---|---|---|
| COLMAP | 17.3 | 47.5 | 80.0 | 2.74 | 5.23 | – | – | – | – |
| COLMAP (full res.) | 21.4 | 53.4 | 82.8 | 2.64 | 4.97 | – | – | – | – |
| GLOMAP | 22.1 | 57.1 | 86.3 | 1.35 | 2.71 | – | – | – | – |
| VGGT-Omega | 24.7 | 82.0 | 97.0 | 0.35 | 0.49 | 1.3 | 94.0 | 1.7 | 91.6 |
| LoopMap (adaptive) | 63.5 | 91.5 | 98.5 | 0.15 | 0.17 | 1.0 | 94.4 | 1.2 | 93.9 |

## Per view count

View counts [24, 32] run the chunked memory-efficient schedule on BOTH arms (marked `arm*`): the plain cpp schedule needs 17.4 GB at 24 views and 30.6 GB at 32 views, which does not fit a 24 GB card, so those counts have no plain cpp arm. torch runs the same schedule there, otherwise the comparison would be between schedules rather than between implementations. The cpp memory-efficient path does not use the fused qkv GEMM (it computes only the q or the k/v it needs per phase), so it is not bit-identical to the plain path; the difference is f32 summation-order scale under the parity profile and larger under the fp16-accumulating fast profile.

| views | arm | scored | pose_auc_1 | pose_auc_5 | pose_auc_30 | pose_ate_rmse | ray_dirs_err_deg | depth_abs_rel | depth_inlier_thres_103 | pointmaps_abs_rel | pointmaps_inlier_thres_103 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | cpp | 182 | 54.9451 | 86.7033 | 97.0879 | 0.0100 | 0.5892 | 0.0241 | 0.7975 | 0.0318 | 0.8327 |
| 2 | torch | 182 | 56.5934 | 86.7033 | 97.0879 | 0.0100 | 0.5903 | 0.0242 | 0.7952 | 0.0320 | 0.8304 |
| 4 | cpp | 182 | 80.2198 | 92.3993 | 98.4127 | 0.0046 | 0.2374 | 0.0136 | 0.9087 | 0.0177 | 0.9217 |
| 4 | torch | 182 | 79.5788 | 92.2894 | 98.4035 | 0.0045 | 0.2398 | 0.0136 | 0.9092 | 0.0177 | 0.9214 |
| 8 | cpp | 182 | 88.5793 | 95.9027 | 99.1817 | 0.0033 | 0.1707 | 0.0101 | 0.9511 | 0.0136 | 0.9544 |
| 8 | torch | 182 | 88.3046 | 95.8242 | 99.1732 | 0.0034 | 0.1706 | 0.0101 | 0.9516 | 0.0138 | 0.9540 |
| 16 | cpp | 154 | 89.0043 | 96.1742 | 99.2619 | 0.0027 | 0.1474 | 0.0084 | 0.9733 | 0.0110 | 0.9721 |
| 16 | torch | 154 | 89.2262 | 96.2251 | 99.2751 | 0.0027 | 0.1473 | 0.0085 | 0.9734 | 0.0110 | 0.9721 |
| 24 | cpp* | 140 | 88.2376 | 95.9881 | 99.2435 | 0.0026 | 0.1476 | 0.0080 | 0.9767 | 0.0101 | 0.9779 |
| 24 | torch* | 140 | 88.1781 | 95.9798 | 99.2396 | 0.0026 | 0.1470 | 0.0080 | 0.9767 | 0.0100 | 0.9779 |
| 32 | cpp* | 84 | 92.3147 | 97.6776 | 99.5613 | 0.0023 | 0.1336 | 0.0095 | 0.9727 | 0.0106 | 0.9753 |
| 32 | torch* | 84 | 92.4515 | 97.6949 | 99.5628 | 0.0023 | 0.1323 | 0.0096 | 0.9725 | 0.0107 | 0.9751 |
