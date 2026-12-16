# LoopMap — official ETH3D dense-n-view benchmark

130 sets x 2 views, 512x336, seed 777 (official random-walk covisibility sampling).

| metric | torch | cpp | |diff| |
|---|---|---|---|
| metric_scale_abs_rel | N/A | N/A | N/A |
| pointmaps_abs_rel | 0.032975 | 0.032961 | 0.000014 |
| pointmaps_inlier_thres_103 | 0.833397 | 0.833713 | 0.000316 |
| z_depth_abs_rel | 0.024315 | 0.024259 | 0.000056 |
| z_depth_inlier_thres_103 | 0.798664 | 0.799132 | 0.000468 |
| ray_dirs_err_deg | 0.592440 | 0.592101 | 0.000339 |
| pose_ate_rmse | 0.010940 | 0.010963 | 0.000023 |
| pose_auc_5 | 86.615385 | 86.769231 | 0.153846 |
