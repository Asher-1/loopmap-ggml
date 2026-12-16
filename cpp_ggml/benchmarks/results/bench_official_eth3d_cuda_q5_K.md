# LoopMap — official ETH3D dense-n-view benchmark

130 sets x 2 views, 512x336, seed 777 (official random-walk covisibility sampling).

| metric | torch | cpp | |diff| |
|---|---|---|---|
| metric_scale_abs_rel | N/A | N/A | N/A |
| pointmaps_abs_rel | 0.033194 | 0.035196 | 0.002001 |
| pointmaps_inlier_thres_103 | 0.831309 | 0.822362 | 0.008948 |
| z_depth_abs_rel | 0.024453 | 0.024812 | 0.000358 |
| z_depth_inlier_thres_103 | 0.796496 | 0.789134 | 0.007361 |
| ray_dirs_err_deg | 0.594545 | 0.640402 | 0.045857 |
| pose_ate_rmse | 0.011028 | 0.010793 | 0.000235 |
| pose_auc_5 | 86.461538 | 81.230769 | 5.230769 |
