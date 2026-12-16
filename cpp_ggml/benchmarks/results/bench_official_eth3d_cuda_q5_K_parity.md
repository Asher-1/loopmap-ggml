# LoopMap — official ETH3D dense-n-view benchmark

130 sets x 2 views, 512x336, seed 777 (official random-walk covisibility sampling).

| metric | torch | cpp | |diff| |
|---|---|---|---|
| metric_scale_abs_rel | N/A | N/A | N/A |
| pointmaps_abs_rel | 0.033194 | 0.035847 | 0.002652 |
| pointmaps_inlier_thres_103 | 0.831309 | 0.819318 | 0.011991 |
| z_depth_abs_rel | 0.024453 | 0.024773 | 0.000320 |
| z_depth_inlier_thres_103 | 0.796496 | 0.782348 | 0.014148 |
| ray_dirs_err_deg | 0.594545 | 0.654619 | 0.060075 |
| pose_ate_rmse | 0.011028 | 0.011389 | 0.000361 |
| pose_auc_5 | 86.461538 | 74.000000 | 12.461538 |
