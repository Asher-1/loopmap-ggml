# LoopMap — official ETH3D dense-n-view benchmark

130 sets x 2 views, 512x336, seed 777 (official random-walk covisibility sampling).

| metric | torch | cpp | |diff| |
|---|---|---|---|
| metric_scale_abs_rel | N/A | N/A | N/A |
| pointmaps_abs_rel | 0.034957 | 0.034997 | 0.000040 |
| pointmaps_inlier_thres_103 | 0.823142 | 0.823279 | 0.000137 |
| z_depth_abs_rel | 0.024659 | 0.024272 | 0.000387 |
| z_depth_inlier_thres_103 | 0.789621 | 0.789468 | 0.000153 |
| ray_dirs_err_deg | 0.637398 | 0.639407 | 0.002009 |
| pose_ate_rmse | 0.010796 | 0.010964 | 0.000168 |
| pose_auc_5 | 80.923077 | 82.000000 | 1.076923 |

K_stop per set: torch mean 4.785 (3-32), cpp mean 4.662 (3-32); equal on 127/130 sets.

Provenance: torch weights = /home/asher/develop/code/dl/loopmap-ggml/cpp_ggml/models/gguf/loopmap-q5_K.gguf; cpp = /home/asher/develop/code/dl/loopmap-ggml/cpp_ggml/models/gguf/loopmap-q5_K.gguf on cuda, profile = fast (--no-f32-accuracy).
