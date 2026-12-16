# LoopMap — TDX-style tav2_wb multi-view benchmark

Dataset: `tav2_wb` (DesertGasStation, OldScandinavia, PolarSciFi), dense GT, resolution 512x512, official MapAnything random-walk covisibility sampling (seed 777, covisibility_thres 0.25, transform imgnorm); dataset pipeline `tav2_wb` (upstream TartanAirV2WBWAI semantics (depth + pred_mask/moge2, nan_to_num + 95th-percentile outlier zeroing, non-ambiguous mask applied to GT depth and carried through crop/resize)).

View counts 2,4,8,16,24,32, 1 set(s) per (scene, count) pair; paper view-count rule: >= 0.333333 of scenes must have enough frames. Aggregation follows the paper: sets are averaged inside a view count, then the view counts are averaged with equal weight.

Arms: torch = `LoopMap.forward` (bf16 autocast, matmul TF32 off, default adaptive stopping); C++ = `loopmap-cli` on the identical frames, profile = fast (--no-f32-accuracy)
tier = `loopmap-f16.gguf`, stopping = default (cutoff 0.2, patience 1, max 32 passes), memory-efficient = view counts [16, 24, 32, 48, 64, 96, 128] (chunk_tokens 8192, host_offload_above_patches 65536; both arms switch schedule together).

## Aggregate (paper-style, equal weight per view count)

| metric | torch | cpp-cuda | cpp-vulkan | \|cpp-cuda − torch\| | \|cpp-vulkan − torch\| |
|---|---|---|---|---|---|
| pose_auc_1 | 73.4949 | 73.2779 | 73.8266 | 0.2170 | 0.3318 |
| pose_auc_5 | 86.2384 | 84.8072 | 84.7023 | 1.4312 | 1.5361 |
| pose_auc_30 | 90.8729 | 89.5721 | 89.5265 | 1.3008 | 1.3464 |
| pose_ate_rmse | 0.0408 | 0.0524 | 0.0504 | 0.0116 | 0.0096 |
| ray_dirs_err_deg | 0.2344 | 0.2266 | 0.2263 | 0.0078 | 0.0081 |
| depth_abs_rel | 0.0546 | 0.0804 | 0.0752 | 0.0258 | 0.0206 |
| depth_inlier_thres_103 | 0.6013 | 0.5894 | 0.5955 | 0.0119 | 0.0058 |
| pointmaps_abs_rel | 0.0975 | 0.1555 | 0.1547 | 0.0581 | 0.0573 |
| pointmaps_inlier_thres_103 | 0.6537 | 0.6328 | 0.6391 | 0.0209 | 0.0146 |

`metric_scale_abs_rel` is N/A on both sides: LoopMap has no metric-scale head. All seven continuous metrics and the three pose-AUC thresholds above are the paper's dense-geometry / pose metric set.

## K_stop (iteration count, pooled over all scored sets)

| arm | n | mean | median | min–max | equal to torch | diff histogram |
|---|---|---|---|---|---|---|
| torch | 18 | 22.000 | 29.5 | 5–32 | – | – |
| cpp-cuda | 18 | 22.222 | 32.0 | 5–32 | 14/18 | {"-1":3,"0":14,"7":1} |
| cpp-vulkan | 18 | 21.889 | 29.5 | 5–32 | 14/18 | {"-7":1,"-1":2,"0":14,"7":1} |

## Per view count

| views | arm | scored | failures | pose_auc_1 | pose_auc_5 | pose_auc_30 | pose_ate_rmse | ray_dirs_err_deg | depth_abs_rel | depth_inlier_thres_103 | pointmaps_abs_rel | pointmaps_inlier_thres_103 | K_stop mean | K_stop equal to torch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | torch | 3 | 0 | 66.6667 | 93.3333 | 98.8889 | 0.0089 | 0.1934 | 0.0479 | 0.5877 | 0.0457 | 0.6502 | 12.33 | – |
| 2 | cpp-cuda | 3 | 0 | 66.6667 | 93.3333 | 98.8889 | 0.0087 | 0.1842 | 0.0471 | 0.5912 | 0.0453 | 0.6501 | 12.33 | 3/3 |
| 2 | cpp-vulkan | 3 | 0 | 66.6667 | 93.3333 | 98.8889 | 0.0088 | 0.1848 | 0.0471 | 0.5919 | 0.0452 | 0.6509 | 12.33 | 3/3 |
| 4 | torch | 3 | 0 | 55.5556 | 72.2222 | 76.8519 | 0.1208 | 0.2479 | 0.0831 | 0.4721 | 0.1819 | 0.4477 | 14.67 | – |
| 4 | cpp-cuda | 3 | 0 | 55.5556 | 72.2222 | 76.8519 | 0.1065 | 0.2564 | 0.0760 | 0.4817 | 0.1749 | 0.4590 | 14.33 | 2/3 |
| 4 | cpp-vulkan | 3 | 0 | 55.5556 | 72.2222 | 76.8519 | 0.1432 | 0.2391 | 0.0974 | 0.4800 | 0.1960 | 0.4562 | 12.00 | 1/3 |
| 8 | torch | 3 | 0 | 65.4762 | 71.4286 | 75.1587 | 0.0871 | 0.4191 | 0.0727 | 0.5800 | 0.2590 | 0.6406 | 17.67 | – |
| 8 | cpp-cuda | 3 | 0 | 64.2857 | 70.4762 | 75.1587 | 0.1179 | 0.3619 | 0.2046 | 0.5491 | 0.3241 | 0.6269 | 17.33 | 2/3 |
| 8 | cpp-vulkan | 3 | 0 | 65.4762 | 71.4286 | 75.0397 | 0.0872 | 0.3673 | 0.0790 | 0.5927 | 0.2545 | 0.6504 | 17.67 | 3/3 |
| 16 | torch | 3 | 0 | 80.8333 | 92.7222 | 98.0926 | 0.0106 | 0.1719 | 0.0451 | 0.6547 | 0.0332 | 0.7504 | 32.00 | – |
| 16 | cpp-cuda | 3 | 0 | 80.2778 | 88.4444 | 97.3796 | 0.0107 | 0.1795 | 0.0438 | 0.6463 | 0.0405 | 0.7079 | 32.00 | 3/3 |
| 16 | cpp-vulkan | 3 | 0 | 80.5556 | 86.4444 | 97.0278 | 0.0106 | 0.1810 | 0.0446 | 0.6414 | 0.0455 | 0.7135 | 32.00 | 3/3 |
| 24 | torch | 3 | 0 | 80.4348 | 91.2319 | 97.7174 | 0.0083 | 0.1929 | 0.0442 | 0.6381 | 0.0345 | 0.7367 | 23.33 | – |
| 24 | cpp-cuda | 3 | 0 | 80.0725 | 87.6329 | 90.6119 | 0.0611 | 0.2015 | 0.0759 | 0.5955 | 0.3179 | 0.6575 | 25.33 | 1/3 |
| 24 | cpp-vulkan | 3 | 0 | 82.3671 | 88.2126 | 90.8293 | 0.0433 | 0.2037 | 0.1487 | 0.5943 | 0.3565 | 0.6708 | 25.33 | 1/3 |
| 32 | torch | 3 | 0 | 92.0027 | 96.4919 | 98.5282 | 0.0093 | 0.1814 | 0.0346 | 0.6750 | 0.0304 | 0.6964 | 32.00 | – |
| 32 | cpp-cuda | 3 | 0 | 92.8091 | 96.7339 | 98.5417 | 0.0094 | 0.1763 | 0.0347 | 0.6723 | 0.0306 | 0.6952 | 32.00 | 3/3 |
| 32 | cpp-vulkan | 3 | 0 | 92.3387 | 96.5726 | 98.5215 | 0.0095 | 0.1820 | 0.0347 | 0.6726 | 0.0307 | 0.6925 | 32.00 | 3/3 |

Provenance: per-set metrics and K_stop live in the companion JSON (`.json`). The source data is the official MapAnything benchmarking HuggingFace dataset (`facebook/map-anything-benchmarking`), WAI format, processed with the upstream dataset pipeline for this dataset; the paper's exact view-selection algorithm and the WAI benchmark releases for the other 20 TDX datasets are not published, so individual image sets and the 23-dataset aggregate cannot be reproduced from this repo alone. Every arm receives the exact same paired frames for each set.

Run provenance: 2026-12-16T10:52:20+00:00; git HEAD `b64d4a073432` (dirty=True repo, ggml=True); C++ cpp-cuda=`loopmap-cli` sha256 `d29bef95d7c7`, cpp-vulkan=`loopmap-cli` sha256 `16cf32fc0177`; GGUF `loopmap-f16.gguf` sha256 `952a30a1f5ad`; env overrides: none; control arms: cuda_me_fa_f32acc=True, vk_me_fa_acc32=True.
