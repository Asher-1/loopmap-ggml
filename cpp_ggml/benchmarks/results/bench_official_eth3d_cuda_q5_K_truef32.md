# LoopMap — official ETH3D dense-n-view benchmark

130 sets x 2 views, 512x336, seed 777 (official random-walk covisibility sampling).

| metric | torch | cpp | |diff| |
|---|---|---|---|
| metric_scale_abs_rel | N/A | N/A | N/A |
| pointmaps_abs_rel | 0.034957 | 0.034969 | 0.000012 |
| pointmaps_inlier_thres_103 | 0.823142 | 0.823722 | 0.000580 |
| z_depth_abs_rel | 0.024659 | 0.024100 | 0.000559 |
| z_depth_inlier_thres_103 | 0.789621 | 0.791378 | 0.001757 |
| ray_dirs_err_deg | 0.637398 | 0.637674 | 0.000276 |
| pose_ate_rmse | 0.010796 | 0.011006 | 0.000209 |
| pose_auc_5 | 80.923077 | 81.538462 | 0.615385 |

K_stop per set: torch mean 4.785 (3-32), cpp mean 4.662 (3-32); equal on 127/130 sets.

Provenance: torch weights = /home/asher/develop/code/dl/loopmap-ggml/cpp_ggml/models/gguf/loopmap-q5_K.gguf; cpp = /home/asher/develop/code/dl/loopmap-ggml/cpp_ggml/models/gguf/loopmap-q5_K.gguf on cuda, profile = parity.

> Provenance correction: the header says `parity`, but the C++ arm matches
> fast + `LOOPMAP_F16_GEMM_ACC32=1` on 130/130 sets (the origin of the 81.538
> vs 74.000 parity discrepancy); read this as a mislabelled fast arm, see
> `models/MODEL_CARDS.md` "loopmap-q5_K.gguf — not supported".
