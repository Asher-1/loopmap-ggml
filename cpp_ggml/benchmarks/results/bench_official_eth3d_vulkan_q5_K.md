# LoopMap — official ETH3D dense-n-view benchmark

130 sets x 2 views, 512x336, seed 777 (official random-walk covisibility sampling).

| metric | torch | cpp | |diff| |
|---|---|---|---|
| metric_scale_abs_rel | N/A | N/A | N/A |
| pointmaps_abs_rel | 0.033194 | 0.035084 | 0.001890 |
| pointmaps_inlier_thres_103 | 0.831309 | 0.821862 | 0.009447 |
| z_depth_abs_rel | 0.024453 | 0.024339 | 0.000114 |
| z_depth_inlier_thres_103 | 0.796496 | 0.788542 | 0.007954 |
| ray_dirs_err_deg | 0.594545 | 0.635895 | 0.041350 |
| pose_ate_rmse | 0.011028 | 0.010916 | 0.000112 |
| pose_auc_5 | 86.461538 | 81.076923 | 5.384615 |
