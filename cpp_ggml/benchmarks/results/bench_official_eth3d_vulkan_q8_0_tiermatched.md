# LoopMap — official ETH3D dense-n-view benchmark

130 sets x 2 views, 512x336, seed 777 (official random-walk covisibility sampling).

| metric | torch | cpp | |diff| |
|---|---|---|---|
| metric_scale_abs_rel | N/A | N/A | N/A |
| pointmaps_abs_rel | 0.033309 | 0.033205 | 0.000103 |
| pointmaps_inlier_thres_103 | 0.831776 | 0.831993 | 0.000217 |
| z_depth_abs_rel | 0.024501 | 0.024650 | 0.000149 |
| z_depth_inlier_thres_103 | 0.798136 | 0.799089 | 0.000954 |
| ray_dirs_err_deg | 0.596307 | 0.586358 | 0.009949 |
| pose_ate_rmse | 0.010980 | 0.010965 | 0.000014 |
| pose_auc_5 | 90.000000 | 90.153846 | 0.153846 |

K_stop per set: torch mean 4.654 (3-32), cpp mean 4.738 (3-32); equal on 124/130 sets.

Provenance: torch weights = models/gguf/loopmap-q8_0.gguf; torch precision = bf16 autocast, TF32 off; cpp = models/gguf/loopmap-q8_0.gguf on vulkan, profile = fast (--no-f32-accuracy).
