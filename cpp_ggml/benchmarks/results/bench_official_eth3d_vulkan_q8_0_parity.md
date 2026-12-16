# LoopMap — official ETH3D dense-n-view benchmark

130 sets x 2 views, 512x336, seed 777 (official random-walk covisibility sampling).

| metric | torch | cpp | |diff| |
|---|---|---|---|
| metric_scale_abs_rel | N/A | N/A | N/A |
| pointmaps_abs_rel | 0.033067 | 0.033121 | 0.000055 |
| pointmaps_inlier_thres_103 | 0.832720 | 0.831781 | 0.000939 |
| z_depth_abs_rel | 0.024290 | 0.024320 | 0.000031 |
| z_depth_inlier_thres_103 | 0.797896 | 0.799332 | 0.001436 |
| ray_dirs_err_deg | 0.592928 | 0.589347 | 0.003580 |
| pose_ate_rmse | 0.011012 | 0.011022 | 0.000010 |
| pose_auc_5 | 86.923077 | 86.923077 | 0.000000 |

K_stop per set: torch mean 4.715 (3-32), cpp mean 4.631 (3-32); equal on 126/130 sets.

Provenance: torch weights = /home/asher/develop/code/dl/loopmap-ggml/cpp_ggml/models/gguf/loopmap-q8_0.gguf; cpp = /home/asher/develop/code/dl/loopmap-ggml/cpp_ggml/models/gguf/loopmap-q8_0.gguf on vulkan, profile = parity.
