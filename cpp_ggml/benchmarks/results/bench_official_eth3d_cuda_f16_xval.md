# LoopMap — official ETH3D dense-n-view benchmark

130 sets x 2 views, 512x336, seed 777 (official random-walk covisibility sampling).

| metric | torch | cpp | |diff| |
|---|---|---|---|
| metric_scale_abs_rel | N/A | N/A | N/A |
| pointmaps_abs_rel | 0.033194 | 0.033255 | 0.000061 |
| pointmaps_inlier_thres_103 | 0.831309 | 0.831603 | 0.000294 |
| z_depth_abs_rel | 0.024453 | 0.024866 | 0.000412 |
| z_depth_inlier_thres_103 | 0.796496 | 0.797325 | 0.000830 |
| ray_dirs_err_deg | 0.594545 | 0.604817 | 0.010273 |
| pose_ate_rmse | 0.011028 | 0.010823 | 0.000205 |
| pose_auc_5 | 86.461538 | 86.461538 | 0.000000 |

K_stop per set: torch mean 4.685 (4-32), cpp mean 4.754 (3-32); equal on 124/130 sets.

Provenance: torch weights = f32 checkpoint; cpp = /home/asher/develop/code/dl/loopmap-ggml/cpp_ggml/models/gguf/loopmap-f16.gguf on cuda, profile = fast (--no-f32-accuracy).
