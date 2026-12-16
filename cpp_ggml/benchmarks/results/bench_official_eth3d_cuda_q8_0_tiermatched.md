# LoopMap — official ETH3D dense-n-view benchmark

130 sets x 2 views, 512x336, seed 777 (official random-walk covisibility sampling).

| metric | torch | cpp | |diff| |
|---|---|---|---|
| metric_scale_abs_rel | N/A | N/A | N/A |
| pointmaps_abs_rel | 0.033309 | 0.033110 | 0.000199 |
| pointmaps_inlier_thres_103 | 0.831776 | 0.831986 | 0.000210 |
| z_depth_abs_rel | 0.024501 | 0.024637 | 0.000136 |
| z_depth_inlier_thres_103 | 0.798136 | 0.798852 | 0.000717 |
| ray_dirs_err_deg | 0.596307 | 0.591386 | 0.004921 |
| pose_ate_rmse | 0.010980 | 0.010904 | 0.000076 |
| pose_auc_5 | 90.000000 | 89.846154 | 0.153846 |

K_stop per set: torch mean 4.654 (3-32), cpp mean 4.746 (3-32); equal on 125/130 sets.

Provenance: torch weights = models/gguf/loopmap-q8_0.gguf; torch precision = bf16 autocast, TF32 off; cpp = models/gguf/loopmap-q8_0.gguf on cuda, profile = fast (--no-f32-accuracy).
