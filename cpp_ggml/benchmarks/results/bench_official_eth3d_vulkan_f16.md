# LoopMap — official ETH3D dense-n-view benchmark

130 sets x 2 views, 512x336, seed 777 (official random-walk covisibility sampling).

| metric | torch | cpp | |diff| |
|---|---|---|---|
| metric_scale_abs_rel | N/A | N/A | N/A |
| pointmaps_abs_rel | 0.033177 | 0.033002 | 0.000175 |
| pointmaps_inlier_thres_103 | 0.830806 | 0.833124 | 0.002318 |
| z_depth_abs_rel | 0.024499 | 0.024328 | 0.000171 |
| z_depth_inlier_thres_103 | 0.795710 | 0.798949 | 0.003238 |
| ray_dirs_err_deg | 0.595533 | 0.591823 | 0.003710 |
| pose_ate_rmse | 0.011059 | 0.010996 | 0.000064 |
| pose_auc_5 | 89.846154 | 89.692308 | 0.153846 |

K_stop per set: torch mean 4.662 (4-32), cpp mean 4.646 (3-32); equal on 126/130 sets.

Provenance: torch weights = f32 checkpoint; torch precision = bf16 autocast, TF32 off; cpp = models/gguf/loopmap-f16.gguf on vulkan, profile = fast (--no-f32-accuracy).
