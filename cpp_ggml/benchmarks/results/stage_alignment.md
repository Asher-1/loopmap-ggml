# Per-stage alignment, C++ (ggml) vs torch

The C++ stage dumps (`loopmap-cli --dump-dir`, a `LOOPMAP_ENABLE_DUMP=ON`
build) compared element by element against `scripts/spy_torch_loopmap.py`,
which recomputes the same tensors with the official torch modules and
writes them in the same ggml memory layout.

Result: **125/125 PASS** (max relative error <= 0.001).

| family | tensors | pass | fail | worst max_rel |
|---|---|---|---|---|
| token | 2 | 2 | 0 | 8.219e-05 |
| rope | 23 | 23 | 0 | 1.033e-04 |
| cached | 36 | 36 | 0 | 1.096e-04 |
| camera | 16 | 16 | 0 | 8.836e-05 |
| depth | 48 | 48 | 0 | 3.421e-04 |

| file | n | max_abs | rel_to_max | max_rel (1% denom) | verdict |
|---|---|---|---|---|---|
| cpp_rope_cos_bb.bin | 2688 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| cpp_rope_sin_bb.bin | 2688 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| decode1/cpp_cam_norm.bin | 4352 | 2.384e-06 | 8.836e-07 | 8.836e-05 | PASS |
| decode1/cpp_cam_raw.bin | 18 | 1.192e-07 | 1.168e-07 | 1.168e-05 | PASS |
| decode1/cpp_cam_tok.bin | 256 | 1.252e-06 | 4.737e-07 | 4.737e-05 | PASS |
| decode1/cpp_cam_trunk0.bin | 4352 | 2.384e-06 | 8.836e-07 | 8.836e-05 | PASS |
| decode1/cpp_cam_trunk1.bin | 4352 | 2.384e-06 | 8.833e-07 | 8.833e-05 | PASS |
| decode1/cpp_cam_trunk2.bin | 4352 | 2.384e-06 | 8.831e-07 | 8.831e-05 | PASS |
| decode1/cpp_cam_trunk3.bin | 4352 | 2.384e-06 | 8.794e-07 | 8.794e-05 | PASS |
| decode1/cpp_cam_trunknorm.bin | 4352 | 2.384e-06 | 8.782e-07 | 8.782e-05 | PASS |
| decode1/cpp_dpt0_ln.bin | 4096 | 3.219e-06 | 1.098e-06 | 1.098e-04 | PASS |
| decode1/cpp_dpt0_proj.bin | 8192 | 1.535e-06 | 7.546e-07 | 7.546e-05 | PASS |
| decode1/cpp_dpt0_resize.bin | 131072 | 4.172e-07 | 9.842e-07 | 9.842e-05 | PASS |
| decode1/cpp_dpt0_rn.bin | 131072 | 4.321e-07 | 1.762e-06 | 1.762e-04 | PASS |
| decode1/cpp_dpt0_uv.bin | 8192 | 1.535e-06 | 7.372e-07 | 7.372e-05 | PASS |
| decode1/cpp_dpt1_ln.bin | 4096 | 3.338e-06 | 1.142e-06 | 1.142e-04 | PASS |
| decode1/cpp_dpt1_proj.bin | 16384 | 1.788e-06 | 8.044e-07 | 8.044e-05 | PASS |
| decode1/cpp_dpt1_resize.bin | 65536 | 6.557e-07 | 8.683e-07 | 8.683e-05 | PASS |
| decode1/cpp_dpt1_rn.bin | 32768 | 9.239e-07 | 2.423e-06 | 2.423e-04 | PASS |
| decode1/cpp_dpt1_uv.bin | 16384 | 1.788e-06 | 7.698e-07 | 7.698e-05 | PASS |
| decode1/cpp_dpt2_ln.bin | 4096 | 3.099e-06 | 1.048e-06 | 1.048e-04 | PASS |
| decode1/cpp_dpt2_proj.bin | 32768 | 1.669e-06 | 6.734e-07 | 6.734e-05 | PASS |
| decode1/cpp_dpt2_resize.bin | 32768 | 1.669e-06 | 6.591e-07 | 6.591e-05 | PASS |
| decode1/cpp_dpt2_rn.bin | 8192 | 3.040e-06 | 2.583e-06 | 2.583e-04 | PASS |
| decode1/cpp_dpt2_uv.bin | 32768 | 1.669e-06 | 6.591e-07 | 6.591e-05 | PASS |
| decode1/cpp_dpt3_ln.bin | 4096 | 3.338e-06 | 1.119e-06 | 1.119e-04 | PASS |
| decode1/cpp_dpt3_proj.bin | 32768 | 1.609e-06 | 6.586e-07 | 6.586e-05 | PASS |
| decode1/cpp_dpt3_resize.bin | 8192 | 3.934e-06 | 3.421e-06 | 3.421e-04 | PASS |
| decode1/cpp_dpt3_rn.bin | 2048 | 9.835e-07 | 2.678e-06 | 2.678e-04 | PASS |
| decode1/cpp_dpt3_uv.bin | 32768 | 1.609e-06 | 6.847e-07 | 6.847e-05 | PASS |
| decode1/cpp_dpt_fused_uv.bin | 131072 | 4.470e-07 | 1.205e-06 | 1.205e-04 | PASS |
| decode1/cpp_dpt_logits.bin | 8192 | 2.012e-07 | 1.091e-06 | 1.091e-04 | PASS |
| decode1/vg_dp_ref4_rcu_c1.bin | 2048 | 2.310e-07 | 2.007e-06 | 2.007e-04 | PASS |
| decode1/vg_dp_ref4_rcu_c2.bin | 2048 | 7.404e-08 | 1.708e-06 | 1.708e-04 | PASS |
| decode2/cpp_cam_norm.bin | 4352 | 2.146e-06 | 8.293e-07 | 8.293e-05 | PASS |
| decode2/cpp_cam_raw.bin | 18 | 2.142e-08 | 2.091e-08 | 2.091e-06 | PASS |
| decode2/cpp_cam_tok.bin | 256 | 1.729e-06 | 7.296e-07 | 7.296e-05 | PASS |
| decode2/cpp_cam_trunk0.bin | 4352 | 2.086e-06 | 8.044e-07 | 8.044e-05 | PASS |
| decode2/cpp_cam_trunk1.bin | 4352 | 2.101e-06 | 8.117e-07 | 8.117e-05 | PASS |
| decode2/cpp_cam_trunk2.bin | 4352 | 2.101e-06 | 8.116e-07 | 8.116e-05 | PASS |
| decode2/cpp_cam_trunk3.bin | 4352 | 2.101e-06 | 8.125e-07 | 8.125e-05 | PASS |
| decode2/cpp_cam_trunknorm.bin | 4352 | 2.146e-06 | 8.289e-07 | 8.289e-05 | PASS |
| decode2/cpp_dpt0_ln.bin | 4096 | 3.099e-06 | 8.918e-07 | 8.918e-05 | PASS |
| decode2/cpp_dpt0_proj.bin | 8192 | 1.818e-06 | 8.560e-07 | 8.560e-05 | PASS |
| decode2/cpp_dpt0_resize.bin | 131072 | 3.576e-07 | 8.260e-07 | 8.260e-05 | PASS |
| decode2/cpp_dpt0_rn.bin | 131072 | 4.768e-07 | 2.178e-06 | 2.178e-04 | PASS |
| decode2/cpp_dpt0_uv.bin | 8192 | 1.818e-06 | 8.183e-07 | 8.183e-05 | PASS |
| decode2/cpp_dpt1_ln.bin | 4096 | 2.980e-06 | 8.680e-07 | 8.680e-05 | PASS |
| decode2/cpp_dpt1_proj.bin | 16384 | 1.669e-06 | 7.208e-07 | 7.208e-05 | PASS |
| decode2/cpp_dpt1_resize.bin | 65536 | 6.557e-07 | 8.516e-07 | 8.516e-05 | PASS |
| decode2/cpp_dpt1_rn.bin | 32768 | 1.043e-06 | 2.713e-06 | 2.713e-04 | PASS |
| decode2/cpp_dpt1_uv.bin | 16384 | 1.669e-06 | 7.023e-07 | 7.023e-05 | PASS |
| decode2/cpp_dpt2_ln.bin | 4096 | 3.040e-06 | 8.802e-07 | 8.802e-05 | PASS |
| decode2/cpp_dpt2_proj.bin | 32768 | 1.818e-06 | 7.421e-07 | 7.421e-05 | PASS |
| decode2/cpp_dpt2_resize.bin | 32768 | 1.818e-06 | 7.488e-07 | 7.488e-05 | PASS |
| decode2/cpp_dpt2_rn.bin | 8192 | 3.517e-06 | 3.112e-06 | 3.112e-04 | PASS |
| decode2/cpp_dpt2_uv.bin | 32768 | 1.818e-06 | 7.488e-07 | 7.488e-05 | PASS |
| decode2/cpp_dpt3_ln.bin | 4096 | 3.070e-06 | 8.835e-07 | 8.835e-05 | PASS |
| decode2/cpp_dpt3_proj.bin | 32768 | 1.550e-06 | 6.827e-07 | 6.827e-05 | PASS |
| decode2/cpp_dpt3_resize.bin | 8192 | 3.338e-06 | 2.691e-06 | 2.691e-04 | PASS |
| decode2/cpp_dpt3_rn.bin | 2048 | 9.388e-07 | 2.591e-06 | 2.591e-04 | PASS |
| decode2/cpp_dpt3_uv.bin | 32768 | 1.550e-06 | 6.539e-07 | 6.539e-05 | PASS |
| decode2/cpp_dpt_fused_uv.bin | 131072 | 4.172e-07 | 1.099e-06 | 1.099e-04 | PASS |
| decode2/cpp_dpt_logits.bin | 8192 | 2.235e-07 | 1.298e-06 | 1.298e-04 | PASS |
| decode2/vg_dp_ref4_rcu_c1.bin | 2048 | 2.198e-07 | 2.002e-06 | 2.002e-04 | PASS |
| decode2/vg_dp_ref4_rcu_c2.bin | 2048 | 6.519e-08 | 1.379e-06 | 1.379e-04 | PASS |
| encode/cpp_a2d.bin | 1344 | 3.427e-07 | 5.588e-07 | 5.588e-05 | PASS |
| encode/cpp_b0_f1.bin | 10752 | 3.874e-07 | 6.880e-07 | 6.880e-05 | PASS |
| encode/cpp_b0_fattn.bin | 2688 | 4.470e-08 | 3.974e-07 | 3.974e-05 | PASS |
| encode/cpp_b0_ge.bin | 10752 | 2.533e-07 | 6.645e-07 | 6.645e-05 | PASS |
| encode/cpp_b0_kperm.bin | 2688 | 3.632e-07 | 7.170e-07 | 7.170e-05 | PASS |
| encode/cpp_b0_mid.bin | 2688 | 2.027e-06 | 8.216e-07 | 8.216e-05 | PASS |
| encode/cpp_b0_n2.bin | 2688 | 3.099e-06 | 1.003e-06 | 1.003e-04 | PASS |
| encode/cpp_b0_norm1.bin | 2688 | 2.980e-06 | 9.673e-07 | 9.673e-05 | PASS |
| encode/cpp_b0_proj.bin | 2688 | 1.118e-08 | 6.490e-07 | 6.490e-05 | PASS |
| encode/cpp_b0_qperm.bin | 2688 | 3.427e-07 | 5.588e-07 | 5.588e-05 | PASS |
| encode/cpp_b0_qraw.bin | 2688 | 3.427e-07 | 5.588e-07 | 5.588e-05 | PASS |
| encode/cpp_b0_vperm.bin | 2688 | 3.129e-07 | 5.537e-07 | 5.537e-05 | PASS |
| encode/cpp_b0_vraw.bin | 2688 | 3.129e-07 | 5.537e-07 | 5.537e-05 | PASS |
| encode/cpp_b2d.bin | 1344 | 3.278e-07 | 6.541e-07 | 6.541e-05 | PASS |
| encode/cpp_blk0.bin | 2688 | 2.027e-06 | 8.206e-07 | 8.206e-05 | PASS |
| encode/cpp_blk1.bin | 2688 | 2.027e-06 | 8.201e-07 | 8.201e-05 | PASS |
| encode/cpp_blk11.bin | 2688 | 2.265e-06 | 9.124e-07 | 9.124e-05 | PASS |
| encode/cpp_blk15.bin | 2688 | 2.265e-06 | 9.112e-07 | 9.112e-05 | PASS |
| encode/cpp_blk19.bin | 2688 | 2.265e-06 | 9.099e-07 | 9.099e-05 | PASS |
| encode/cpp_blk23.bin | 2688 | 2.265e-06 | 9.085e-07 | 9.085e-05 | PASS |
| encode/cpp_blk3.bin | 2688 | 2.027e-06 | 8.179e-07 | 8.179e-05 | PASS |
| encode/cpp_blk7.bin | 2688 | 2.146e-06 | 8.633e-07 | 8.633e-05 | PASS |
| encode/cpp_c1c.bin | 1344 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| encode/cpp_conv4.bin | 2048 | 2.027e-06 | 8.219e-07 | 8.219e-05 | PASS |
| encode/cpp_rope_x.bin | 2688 | 3.427e-07 | 5.588e-07 | 5.588e-05 | PASS |
| encode/cpp_s1c.bin | 1344 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| encode/cpp_tokens0.bin | 2688 | 2.027e-06 | 8.219e-07 | 8.219e-05 | PASS |
| encode/cpp_x1c.bin | 1344 | 3.278e-07 | 6.541e-07 | 6.541e-05 | PASS |
| encode/cpp_x2c.bin | 1344 | 3.427e-07 | 5.588e-07 | 5.588e-05 | PASS |
| refine1/cpp_agg_a2d.bin | 2112 | 2.772e-06 | 9.189e-07 | 9.189e-05 | PASS |
| refine1/cpp_agg_b2d.bin | 2112 | 2.444e-06 | 8.173e-07 | 8.173e-05 | PASS |
| refine1/cpp_agg_c1c.bin | 2112 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| refine1/cpp_agg_in.bin | 4224 | 3.219e-06 | 1.096e-06 | 1.096e-04 | PASS |
| refine1/cpp_agg_rope_x.bin | 4224 | 2.630e-06 | 8.796e-07 | 8.796e-05 | PASS |
| refine1/cpp_agg_s1c.bin | 2112 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| refine1/cpp_agg_x1c.bin | 2112 | 2.630e-06 | 8.839e-07 | 8.839e-05 | PASS |
| refine1/cpp_agg_x2c.bin | 2112 | 2.295e-06 | 7.675e-07 | 7.675e-05 | PASS |
| refine1/cpp_fused.bin | 4224 | 3.099e-06 | 9.051e-07 | 9.051e-05 | PASS |
| refine1/cpp_signal.bin | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| refine1/cpp_tap0.bin | 8448 | 3.219e-06 | 1.095e-06 | 1.095e-04 | PASS |
| refine1/cpp_tap1.bin | 8448 | 3.099e-06 | 1.056e-06 | 1.056e-04 | PASS |
| refine1/cpp_tap2.bin | 8448 | 3.099e-06 | 1.044e-06 | 1.044e-04 | PASS |
| refine1/cpp_tap3.bin | 8448 | 3.099e-06 | 1.029e-06 | 1.029e-04 | PASS |
| refine1/cpp_znew.bin | 4224 | 3.099e-06 | 1.029e-06 | 1.029e-04 | PASS |
| refine2/cpp_agg_a2d.bin | 2112 | 2.742e-06 | 8.109e-07 | 8.109e-05 | PASS |
| refine2/cpp_agg_b2d.bin | 2112 | 2.742e-06 | 1.033e-06 | 1.033e-04 | PASS |
| refine2/cpp_agg_c1c.bin | 2112 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| refine2/cpp_agg_in.bin | 4224 | 3.278e-06 | 8.499e-07 | 8.499e-05 | PASS |
| refine2/cpp_agg_rope_x.bin | 4224 | 2.921e-06 | 9.426e-07 | 9.426e-05 | PASS |
| refine2/cpp_agg_s1c.bin | 2112 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| refine2/cpp_agg_x1c.bin | 2112 | 2.742e-06 | 9.048e-07 | 9.048e-05 | PASS |
| refine2/cpp_agg_x2c.bin | 2112 | 2.921e-06 | 9.426e-07 | 9.426e-05 | PASS |
| refine2/cpp_fused.bin | 4224 | 3.278e-06 | 8.499e-07 | 8.499e-05 | PASS |
| refine2/cpp_signal.bin | 1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | PASS |
| refine2/cpp_tap0.bin | 8448 | 3.278e-06 | 8.490e-07 | 8.490e-05 | PASS |
| refine2/cpp_tap1.bin | 8448 | 3.219e-06 | 8.380e-07 | 8.380e-05 | PASS |
| refine2/cpp_tap2.bin | 8448 | 3.278e-06 | 8.420e-07 | 8.420e-05 | PASS |
| refine2/cpp_tap3.bin | 8448 | 3.278e-06 | 8.413e-07 | 8.413e-05 | PASS |
| refine2/cpp_znew.bin | 4224 | 3.278e-06 | 8.472e-07 | 8.472e-05 | PASS |

## Only on the C++ side

- `run.c2w.bin`
- `run.depth.bin`
- `run.intrinsics.bin`
- `run.pass1.c2w.bin`
- `run.pass1.depth.bin`
- `run.pass1.intrinsics.bin`
- `run.pass1.points.bin`
- `run.pass1.pose_enc.bin`
- `run.pass2.c2w.bin`
- `run.pass2.depth.bin`
- `run.pass2.intrinsics.bin`
- `run.pass2.points.bin`
- `run.pass2.pose_enc.bin`
- `run.points.bin`
- `run.pose_enc.bin`
