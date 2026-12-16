# LoopMap — TDX-style ETH3D multi-view benchmark

view counts [32], 14 sets per (scene, count) pair, 512x336, seed 777, official MapAnything random-walk covisibility sampling.

Aggregation follows the paper: sets are averaged inside a view count, then the view counts are averaged with equal weight.

| metric | cpp |
|---|---|
| pose_auc_1 | 92.3147 |
| pose_auc_5 | 97.6776 |
| pose_auc_30 | 99.5613 |
| pose_ate_rmse | 0.0023 |
| ray_dirs_err_deg | 0.1336 |
| depth_abs_rel | 0.0095 |
| depth_inlier_thres_103 | 0.9727 |
| pointmaps_abs_rel | 0.0106 |
| pointmaps_inlier_thres_103 | 0.9753 |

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

View counts [32] run the chunked memory-efficient schedule on BOTH arms (marked `arm*`): the plain cpp schedule needs 17.4 GB at 24 views and 30.6 GB at 32 views, which does not fit a 24 GB card, so those counts have no plain cpp arm. torch runs the same schedule there, otherwise the comparison would be between schedules rather than between implementations. The cpp memory-efficient path does not use the fused qkv GEMM (it computes only the q or the k/v it needs per phase), so it is not bit-identical to the plain path; the difference is f32 summation-order scale under the parity profile and larger under the fp16-accumulating fast profile.

| views | scenes | sets | arm | scored | pose_auc_1 | pose_auc_5 | pose_auc_30 | pose_ate_rmse | ray_dirs_err_deg | depth_abs_rel | depth_inlier_thres_103 | pointmaps_abs_rel | pointmaps_inlier_thres_103 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 6 | 84 | cpp* | 84 | 92.3147 | 97.6776 | 99.5613 | 0.0023 | 0.1336 | 0.0095 | 0.9727 | 0.0106 | 0.9753 |
