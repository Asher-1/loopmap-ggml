# LoopMap — official ETH3D dense-n-view benchmark

130 sets x 2 views, 512x336, seed 777 (official random-walk covisibility sampling).

| metric | torch | cpp | |diff| |
|---|---|---|---|
| metric_scale_abs_rel | N/A | N/A | N/A |
| pointmaps_abs_rel | 0.033177 | 0.033205 | 0.000028 |
| pointmaps_inlier_thres_103 | 0.830806 | 0.831993 | 0.001187 |
| z_depth_abs_rel | 0.024499 | 0.024650 | 0.000151 |
| z_depth_inlier_thres_103 | 0.795710 | 0.799089 | 0.003379 |
| ray_dirs_err_deg | 0.595533 | 0.586358 | 0.009175 |
| pose_ate_rmse | 0.011059 | 0.010965 | 0.000094 |
| pose_auc_5 | 89.846154 | 90.153846 | 0.307692 |

K_stop per set: torch mean 4.662 (4-32), cpp mean 4.738 (3-32); equal on 125/130 sets.

Provenance: torch weights = f32 checkpoint; torch precision = bf16 autocast, TF32 off; cpp = models/gguf/loopmap-q8_0.gguf on vulkan, profile = fast (--no-f32-accuracy).
