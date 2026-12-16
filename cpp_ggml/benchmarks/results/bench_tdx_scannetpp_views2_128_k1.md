# LoopMap — TDX-style scannetppv2 multi-view benchmark

Dataset: `scannetppv2` (95b9971d01), dense GT, resolution 512x336, official MapAnything random-walk covisibility sampling (seed 777, covisibility_thres 0.25, transform imgnorm); dataset pipeline `scannetppv2` (upstream ScanNetPPWAI semantics (rendered_depth, nan_to_num)).

View counts 2,4,8,16,24,32,48,64,96,128, 1 set(s) per (scene, count) pair; paper view-count rule: >= 0.333333 of scenes must have enough frames. Aggregation follows the paper: sets are averaged inside a view count, then the view counts are averaged with equal weight.

Arms: torch = `LoopMap.forward` (bf16 autocast, matmul TF32 off, fixed steps); C++ = `loopmap-cli` on the identical frames, profile = fast (--no-f32-accuracy)
tier = `loopmap-f16.gguf`, stopping = fixed 1 passes (--no-adaptive), memory-efficient = view counts [16, 24, 32, 48, 64, 96, 128] (chunk_tokens 8192, host_offload_above_patches 65536; both arms switch schedule together).

## Aggregate (paper-style, equal weight per view count)

| metric | torch | cpp-cuda | cpp-vulkan | \|cpp-cuda − torch\| | \|cpp-vulkan − torch\| |
|---|---|---|---|---|---|
| pose_auc_1 | 77.1349 | 77.3053 | 77.0180 | 0.1704 | 0.1169 |
| pose_auc_5 | 92.9072 | 92.8747 | 92.8900 | 0.0324 | 0.0172 |
| pose_auc_30 | 98.7222 | 98.7044 | 98.6498 | 0.0178 | 0.0724 |
| pose_ate_rmse | 0.0033 | 0.0034 | 0.0033 | 0.0001 | 0.0000 |
| ray_dirs_err_deg | 0.1204 | 0.1222 | 0.1237 | 0.0018 | 0.0033 |
| depth_abs_rel | 0.0101 | 0.0102 | 0.0103 | 0.0001 | 0.0001 |
| depth_inlier_thres_103 | 0.9402 | 0.9383 | 0.9375 | 0.0020 | 0.0028 |
| pointmaps_abs_rel | 0.0139 | 0.0141 | 0.0141 | 0.0002 | 0.0002 |
| pointmaps_inlier_thres_103 | 0.9462 | 0.9457 | 0.9447 | 0.0005 | 0.0015 |

`metric_scale_abs_rel` is N/A on both sides: LoopMap has no metric-scale head. All seven continuous metrics and the three pose-AUC thresholds above are the paper's dense-geometry / pose metric set.

## K_stop (iteration count, pooled over all scored sets)

| arm | n | mean | median | min–max | equal to torch | diff histogram |
|---|---|---|---|---|---|---|
| torch | 10 | 1.000 | 1.0 | 1–1 | – | – |
| cpp-cuda | 10 | 1.000 | 1.0 | 1–1 | 10/10 | {"0":10} |
| cpp-vulkan | 10 | 1.000 | 1.0 | 1–1 | 10/10 | {"0":10} |

## Per view count

| views | arm | scored | failures | pose_auc_1 | pose_auc_5 | pose_auc_30 | pose_ate_rmse | ray_dirs_err_deg | depth_abs_rel | depth_inlier_thres_103 | pointmaps_abs_rel | pointmaps_inlier_thres_103 | K_stop mean | K_stop equal to torch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | torch | 1 | 0 | 0.0000 | 80.0000 | 96.6667 | 0.0064 | 0.2996 | 0.0192 | 0.8440 | 0.0185 | 0.9269 | 1.00 | – |
| 2 | cpp-cuda | 1 | 0 | 0.0000 | 80.0000 | 96.6667 | 0.0062 | 0.3009 | 0.0191 | 0.8417 | 0.0188 | 0.9298 | 1.00 | 1/1 |
| 2 | cpp-vulkan | 1 | 0 | 0.0000 | 80.0000 | 96.6667 | 0.0063 | 0.3077 | 0.0191 | 0.8414 | 0.0189 | 0.9290 | 1.00 | 1/1 |
| 4 | torch | 1 | 0 | 83.3333 | 83.3333 | 96.6667 | 0.0026 | 0.0952 | 0.0106 | 0.9293 | 0.0169 | 0.9268 | 1.00 | – |
| 4 | cpp-cuda | 1 | 0 | 83.3333 | 83.3333 | 96.6667 | 0.0027 | 0.0955 | 0.0108 | 0.9299 | 0.0175 | 0.9281 | 1.00 | 1/1 |
| 4 | cpp-vulkan | 1 | 0 | 83.3333 | 83.3333 | 96.1111 | 0.0026 | 0.0957 | 0.0107 | 0.9311 | 0.0173 | 0.9285 | 1.00 | 1/1 |
| 8 | torch | 1 | 0 | 78.5714 | 92.1429 | 98.4524 | 0.0043 | 0.0991 | 0.0103 | 0.9310 | 0.0154 | 0.9311 | 1.00 | – |
| 8 | cpp-cuda | 1 | 0 | 78.5714 | 91.4286 | 98.2143 | 0.0044 | 0.1101 | 0.0106 | 0.9228 | 0.0157 | 0.9266 | 1.00 | 1/1 |
| 8 | cpp-vulkan | 1 | 0 | 75.0000 | 91.4286 | 98.2143 | 0.0043 | 0.1099 | 0.0106 | 0.9223 | 0.0157 | 0.9215 | 1.00 | 1/1 |
| 16 | torch | 1 | 0 | 86.6667 | 96.0000 | 99.3333 | 0.0027 | 0.1134 | 0.0097 | 0.9377 | 0.0138 | 0.9472 | 1.00 | – |
| 16 | cpp-cuda | 1 | 0 | 87.5000 | 96.5000 | 99.4167 | 0.0028 | 0.1183 | 0.0099 | 0.9362 | 0.0140 | 0.9460 | 1.00 | 1/1 |
| 16 | cpp-vulkan | 1 | 0 | 88.3333 | 96.6667 | 99.4444 | 0.0027 | 0.1201 | 0.0101 | 0.9353 | 0.0141 | 0.9453 | 1.00 | 1/1 |
| 24 | torch | 1 | 0 | 86.9565 | 96.7391 | 99.4565 | 0.0024 | 0.0982 | 0.0090 | 0.9551 | 0.0127 | 0.9482 | 1.00 | – |
| 24 | cpp-cuda | 1 | 0 | 86.2319 | 96.4493 | 99.4082 | 0.0026 | 0.1036 | 0.0090 | 0.9529 | 0.0126 | 0.9476 | 1.00 | 1/1 |
| 24 | cpp-vulkan | 1 | 0 | 86.2319 | 96.3043 | 99.3841 | 0.0025 | 0.1046 | 0.0091 | 0.9507 | 0.0128 | 0.9465 | 1.00 | 1/1 |
| 32 | torch | 1 | 0 | 86.4919 | 96.1290 | 99.3414 | 0.0027 | 0.1011 | 0.0085 | 0.9571 | 0.0125 | 0.9513 | 1.00 | – |
| 32 | cpp-cuda | 1 | 0 | 87.9032 | 96.3710 | 99.3683 | 0.0029 | 0.1013 | 0.0086 | 0.9550 | 0.0124 | 0.9499 | 1.00 | 1/1 |
| 32 | cpp-vulkan | 1 | 0 | 87.2984 | 96.2903 | 99.3481 | 0.0028 | 0.1040 | 0.0087 | 0.9539 | 0.0126 | 0.9493 | 1.00 | 1/1 |
| 48 | torch | 1 | 0 | 87.6773 | 96.4007 | 99.3853 | 0.0028 | 0.0946 | 0.0083 | 0.9617 | 0.0120 | 0.9558 | 1.00 | – |
| 48 | cpp-cuda | 1 | 0 | 87.7660 | 96.2411 | 99.3587 | 0.0030 | 0.0950 | 0.0083 | 0.9597 | 0.0124 | 0.9555 | 1.00 | 1/1 |
| 48 | cpp-vulkan | 1 | 0 | 88.0319 | 96.3475 | 99.3765 | 0.0029 | 0.0957 | 0.0084 | 0.9586 | 0.0124 | 0.9550 | 1.00 | 1/1 |
| 64 | torch | 1 | 0 | 87.7480 | 96.0317 | 99.2956 | 0.0030 | 0.0990 | 0.0083 | 0.9635 | 0.0122 | 0.9558 | 1.00 | – |
| 64 | cpp-cuda | 1 | 0 | 87.1528 | 95.9425 | 99.2857 | 0.0031 | 0.0984 | 0.0083 | 0.9626 | 0.0123 | 0.9559 | 1.00 | 1/1 |
| 64 | cpp-vulkan | 1 | 0 | 87.3016 | 95.9821 | 99.2841 | 0.0031 | 0.0976 | 0.0084 | 0.9611 | 0.0122 | 0.9555 | 1.00 | 1/1 |
| 96 | torch | 1 | 0 | 86.9079 | 96.0965 | 99.3012 | 0.0029 | 0.1003 | 0.0086 | 0.9605 | 0.0123 | 0.9582 | 1.00 | – |
| 96 | cpp-cuda | 1 | 0 | 87.1930 | 96.1798 | 99.3165 | 0.0031 | 0.0989 | 0.0086 | 0.9601 | 0.0125 | 0.9575 | 1.00 | 1/1 |
| 96 | cpp-vulkan | 1 | 0 | 87.1491 | 96.2281 | 99.3253 | 0.0030 | 0.0993 | 0.0086 | 0.9593 | 0.0124 | 0.9571 | 1.00 | 1/1 |
| 128 | torch | 1 | 0 | 86.9956 | 96.1983 | 99.3229 | 0.0028 | 0.1034 | 0.0087 | 0.9623 | 0.0125 | 0.9605 | 1.00 | – |
| 128 | cpp-cuda | 1 | 0 | 87.4016 | 96.3017 | 99.3426 | 0.0030 | 0.0997 | 0.0086 | 0.9619 | 0.0127 | 0.9603 | 1.00 | 1/1 |
| 128 | cpp-vulkan | 1 | 0 | 87.5000 | 96.3189 | 99.3434 | 0.0029 | 0.1028 | 0.0087 | 0.9611 | 0.0128 | 0.9592 | 1.00 | 1/1 |

Provenance: per-set metrics and K_stop live in the companion JSON (`.json`). The source data is the official MapAnything benchmarking HuggingFace dataset (`facebook/map-anything-benchmarking`), WAI format, processed with the upstream dataset pipeline for this dataset; the paper's exact view-selection algorithm and the WAI benchmark releases for the other 20 TDX datasets are not published, so individual image sets and the 23-dataset aggregate cannot be reproduced from this repo alone. Every arm receives the exact same paired frames for each set.

Run provenance: 2026-12-16T11:21:22+00:00; git HEAD `b64d4a073432` (dirty=True repo, ggml=True); C++ cpp-cuda=`loopmap-cli` sha256 `d29bef95d7c7`, cpp-vulkan=`loopmap-cli` sha256 `16cf32fc0177`; GGUF `loopmap-f16.gguf` sha256 `952a30a1f5ad`; env overrides: none; control arms: cuda_me_fa_f32acc=True, vk_me_fa_acc32=True.
