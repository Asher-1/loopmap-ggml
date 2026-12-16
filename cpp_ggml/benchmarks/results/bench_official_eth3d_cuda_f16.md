# LoopMap — official ETH3D dense-n-view benchmark

130 sets x 2 views, 512x336, seed 777 (official random-walk covisibility sampling).

| metric | torch | cpp | |diff| |
|---|---|---|---|
| metric_scale_abs_rel | N/A | N/A | N/A |
| pointmaps_abs_rel | 0.033177 | 0.032971 | 0.000206 |
| pointmaps_inlier_thres_103 | 0.830806 | 0.833894 | 0.003089 |
| z_depth_abs_rel | 0.024499 | 0.024523 | 0.000024 |
| z_depth_inlier_thres_103 | 0.795710 | 0.798748 | 0.003037 |
| ray_dirs_err_deg | 0.595533 | 0.594052 | 0.001481 |
| pose_ate_rmse | 0.011059 | 0.010885 | 0.000175 |
| pose_auc_5 | 89.846154 | 89.692308 | 0.153846 |

K_stop per set: torch mean 4.662 (4-32), cpp mean 4.654 (3-32); equal on 125/130 sets.

Provenance: torch weights = f32 checkpoint; torch precision = bf16 autocast, TF32 off; cpp = models/gguf/loopmap-f16.gguf on cuda, profile = fast (--no-f32-accuracy).
