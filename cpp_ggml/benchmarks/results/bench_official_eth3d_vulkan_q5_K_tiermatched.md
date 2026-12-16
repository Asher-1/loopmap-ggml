# LoopMap — official ETH3D dense-n-view benchmark

130 sets x 2 views, 512x336, seed 777 (official random-walk covisibility sampling).

| metric | torch | cpp | |diff| |
|---|---|---|---|
| metric_scale_abs_rel | N/A | N/A | N/A |
| pointmaps_abs_rel | 0.034957 | 0.035084 | 0.000127 |
| pointmaps_inlier_thres_103 | 0.823142 | 0.821862 | 0.001280 |
| z_depth_abs_rel | 0.024659 | 0.024339 | 0.000320 |
| z_depth_inlier_thres_103 | 0.789621 | 0.788542 | 0.001079 |
| ray_dirs_err_deg | 0.637398 | 0.635895 | 0.001503 |
| pose_ate_rmse | 0.010796 | 0.010916 | 0.000120 |
| pose_auc_5 | 80.923077 | 81.076923 | 0.153846 |

K_stop per set: torch mean 4.785 (3-32), cpp mean 4.723 (3-32); equal on 127/130 sets.

Provenance: torch weights = /home/asher/develop/code/dl/loopmap-ggml/cpp_ggml/models/gguf/loopmap-q5_K.gguf; cpp = /home/asher/develop/code/dl/loopmap-ggml/cpp_ggml/models/gguf/loopmap-q5_K.gguf on vulkan, profile = fast (--no-f32-accuracy).
