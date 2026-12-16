# LoopMap — TDX-style tav2_wb multi-view benchmark

Dataset: `tav2_wb` (DesertGasStation, OldScandinavia, PolarSciFi), dense GT, resolution 512x512, official MapAnything random-walk covisibility sampling (seed 777, covisibility_thres 0.25, transform imgnorm); dataset pipeline `tav2_wb` (upstream TartanAirV2WBWAI semantics (depth + pred_mask/moge2, nan_to_num + 95th-percentile outlier zeroing, non-ambiguous mask applied to GT depth and carried through crop/resize)).

View counts 2,4,8,16,24,32,48,64,96,128, 1 set(s) per (scene, count) pair; paper view-count rule: >= 0.333333 of scenes must have enough frames. Aggregation follows the paper: sets are averaged inside a view count, then the view counts are averaged with equal weight.

Arms: torch = `LoopMap.forward` (bf16 autocast, matmul TF32 off, fixed steps); C++ = `loopmap-cli` on the identical frames, profile = fast (--no-f32-accuracy)
tier = `loopmap-f16.gguf`, stopping = fixed 1 passes (--no-adaptive), memory-efficient = view counts [16, 24, 32, 48, 64, 96, 128] (chunk_tokens 8192, host_offload_above_patches 65536; both arms switch schedule together).

## Aggregate (paper-style, equal weight per view count)

| metric | torch | cpp-cuda | cpp-vulkan | \|cpp-cuda − torch\| | \|cpp-vulkan − torch\| |
|---|---|---|---|---|---|
| pose_auc_1 | 45.6417 | 45.9467 | 46.7764 | 0.3050 | 1.1347 |
| pose_auc_5 | 69.0793 | 69.0825 | 69.3480 | 0.0032 | 0.2687 |
| pose_auc_30 | 85.6666 | 85.6343 | 85.7158 | 0.0323 | 0.0491 |
| pose_ate_rmse | 0.0696 | 0.0700 | 0.0701 | 0.0004 | 0.0004 |
| ray_dirs_err_deg | 0.4675 | 0.4645 | 0.4642 | 0.0030 | 0.0033 |
| depth_abs_rel | 0.0893 | 0.0879 | 0.0878 | 0.0014 | 0.0016 |
| depth_inlier_thres_103 | 0.5295 | 0.5309 | 0.5327 | 0.0014 | 0.0033 |
| pointmaps_abs_rel | 0.1861 | 0.1914 | 0.1917 | 0.0053 | 0.0056 |
| pointmaps_inlier_thres_103 | 0.6430 | 0.6453 | 0.6475 | 0.0023 | 0.0046 |

`metric_scale_abs_rel` is N/A on both sides: LoopMap has no metric-scale head. All seven continuous metrics and the three pose-AUC thresholds above are the paper's dense-geometry / pose metric set.

## K_stop (iteration count, pooled over all scored sets)

| arm | n | mean | median | min–max | equal to torch | diff histogram |
|---|---|---|---|---|---|---|
| torch | 30 | 1.000 | 1.0 | 1–1 | – | – |
| cpp-cuda | 30 | 1.000 | 1.0 | 1–1 | 30/30 | {"0":30} |
| cpp-vulkan | 30 | 1.000 | 1.0 | 1–1 | 30/30 | {"0":30} |

## Per view count

| views | arm | scored | failures | pose_auc_1 | pose_auc_5 | pose_auc_30 | pose_ate_rmse | ray_dirs_err_deg | depth_abs_rel | depth_inlier_thres_103 | pointmaps_abs_rel | pointmaps_inlier_thres_103 | K_stop mean | K_stop equal to torch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | torch | 3 | 0 | 66.6667 | 93.3333 | 98.8889 | 0.0112 | 0.3325 | 0.0504 | 0.5792 | 0.0510 | 0.6200 | 1.00 | – |
| 2 | cpp-cuda | 3 | 0 | 66.6667 | 93.3333 | 98.8889 | 0.0110 | 0.3437 | 0.0501 | 0.5808 | 0.0511 | 0.6210 | 1.00 | 3/3 |
| 2 | cpp-vulkan | 3 | 0 | 66.6667 | 93.3333 | 98.8889 | 0.0111 | 0.3412 | 0.0501 | 0.5809 | 0.0511 | 0.6221 | 1.00 | 3/3 |
| 4 | torch | 3 | 0 | 38.8889 | 70.0000 | 76.4815 | 0.1243 | 0.3335 | 0.0637 | 0.4311 | 0.1350 | 0.3974 | 1.00 | – |
| 4 | cpp-cuda | 3 | 0 | 38.8889 | 70.0000 | 76.4815 | 0.1270 | 0.3214 | 0.0636 | 0.4288 | 0.1337 | 0.3948 | 1.00 | 3/3 |
| 4 | cpp-vulkan | 3 | 0 | 44.4444 | 71.1111 | 76.6667 | 0.1245 | 0.3250 | 0.0626 | 0.4351 | 0.1331 | 0.4006 | 1.00 | 3/3 |
| 8 | torch | 3 | 0 | 28.5714 | 56.9048 | 71.4683 | 0.1329 | 0.6473 | 0.0940 | 0.3857 | 0.3540 | 0.5386 | 1.00 | – |
| 8 | cpp-cuda | 3 | 0 | 29.7619 | 57.1429 | 71.5079 | 0.1303 | 0.6247 | 0.0815 | 0.3990 | 0.3475 | 0.5507 | 1.00 | 3/3 |
| 8 | cpp-vulkan | 3 | 0 | 32.1429 | 57.8571 | 71.7063 | 0.1325 | 0.6228 | 0.0807 | 0.4057 | 0.3491 | 0.5540 | 1.00 | 3/3 |
| 16 | torch | 3 | 0 | 37.5000 | 60.4444 | 80.5741 | 0.1376 | 0.4706 | 0.0871 | 0.5144 | 0.4655 | 0.6233 | 1.00 | – |
| 16 | cpp-cuda | 3 | 0 | 37.7778 | 60.3333 | 80.5185 | 0.1386 | 0.4605 | 0.0940 | 0.5160 | 0.4850 | 0.6207 | 1.00 | 3/3 |
| 16 | cpp-vulkan | 3 | 0 | 38.0556 | 60.5556 | 80.5370 | 0.1390 | 0.4619 | 0.0946 | 0.5164 | 0.4827 | 0.6208 | 1.00 | 3/3 |
| 24 | torch | 3 | 0 | 42.7536 | 69.3720 | 86.0709 | 0.0873 | 0.4325 | 0.2689 | 0.5082 | 0.4303 | 0.6281 | 1.00 | – |
| 24 | cpp-cuda | 3 | 0 | 44.8068 | 69.7101 | 86.0225 | 0.0923 | 0.4334 | 0.2662 | 0.5057 | 0.4783 | 0.6284 | 1.00 | 3/3 |
| 24 | cpp-vulkan | 3 | 0 | 44.3237 | 69.7101 | 86.0266 | 0.0926 | 0.4339 | 0.2667 | 0.5066 | 0.4819 | 0.6298 | 1.00 | 3/3 |
| 32 | torch | 3 | 0 | 38.9113 | 62.2446 | 88.6918 | 0.0303 | 0.5021 | 0.0924 | 0.5085 | 0.0946 | 0.7033 | 1.00 | – |
| 32 | cpp-cuda | 3 | 0 | 37.3656 | 61.5323 | 88.7030 | 0.0299 | 0.5061 | 0.0908 | 0.5044 | 0.0931 | 0.6975 | 1.00 | 3/3 |
| 32 | cpp-vulkan | 3 | 0 | 37.7016 | 61.5995 | 88.7500 | 0.0300 | 0.5050 | 0.0911 | 0.5037 | 0.0939 | 0.6986 | 1.00 | 3/3 |
| 48 | torch | 3 | 0 | 48.8771 | 68.3511 | 90.5428 | 0.0268 | 0.4511 | 0.0770 | 0.5493 | 0.0827 | 0.7211 | 1.00 | – |
| 48 | cpp-cuda | 3 | 0 | 49.3203 | 68.6939 | 90.4856 | 0.0264 | 0.4506 | 0.0749 | 0.5527 | 0.0787 | 0.7180 | 1.00 | 3/3 |
| 48 | cpp-vulkan | 3 | 0 | 49.2908 | 68.6052 | 90.4630 | 0.0266 | 0.4509 | 0.0752 | 0.5518 | 0.0793 | 0.7184 | 1.00 | 3/3 |
| 64 | torch | 3 | 0 | 50.3968 | 66.6601 | 85.5236 | 0.0716 | 0.5174 | 0.0600 | 0.5974 | 0.0951 | 0.7007 | 1.00 | – |
| 64 | cpp-cuda | 3 | 0 | 50.7606 | 66.9114 | 85.5319 | 0.0702 | 0.5146 | 0.0600 | 0.5962 | 0.0938 | 0.6977 | 1.00 | 3/3 |
| 64 | cpp-vulkan | 3 | 0 | 50.6944 | 66.8254 | 85.5572 | 0.0708 | 0.5131 | 0.0590 | 0.5974 | 0.0941 | 0.6982 | 1.00 | 3/3 |
| 96 | torch | 3 | 0 | 52.9532 | 70.5365 | 88.9510 | 0.0315 | 0.4971 | 0.0488 | 0.6337 | 0.0650 | 0.7311 | 1.00 | – |
| 96 | cpp-cuda | 3 | 0 | 52.9167 | 70.0088 | 88.6974 | 0.0317 | 0.4973 | 0.0474 | 0.6403 | 0.0654 | 0.7585 | 1.00 | 3/3 |
| 96 | cpp-vulkan | 3 | 0 | 53.5088 | 70.7558 | 89.0290 | 0.0309 | 0.4957 | 0.0469 | 0.6418 | 0.0643 | 0.7632 | 1.00 | 3/3 |
| 128 | torch | 3 | 0 | 50.8981 | 72.9462 | 89.4734 | 0.0429 | 0.4911 | 0.0512 | 0.5871 | 0.0882 | 0.7659 | 1.00 | – |
| 128 | cpp-cuda | 3 | 0 | 51.2016 | 73.1586 | 89.5056 | 0.0429 | 0.4931 | 0.0510 | 0.5851 | 0.0876 | 0.7657 | 1.00 | 3/3 |
| 128 | cpp-vulkan | 3 | 0 | 50.9350 | 73.1266 | 89.5329 | 0.0426 | 0.4923 | 0.0507 | 0.5877 | 0.0880 | 0.7694 | 1.00 | 3/3 |

Provenance: per-set metrics and K_stop live in the companion JSON (`.json`). The source data is the official MapAnything benchmarking HuggingFace dataset (`facebook/map-anything-benchmarking`), WAI format, processed with the upstream dataset pipeline for this dataset; the paper's exact view-selection algorithm and the WAI benchmark releases for the other 20 TDX datasets are not published, so individual image sets and the 23-dataset aggregate cannot be reproduced from this repo alone. Every arm receives the exact same paired frames for each set.

Run provenance: 2026-12-16T11:37:58+00:00; git HEAD `b64d4a073432` (dirty=True repo, ggml=True); C++ cpp-cuda=`loopmap-cli` sha256 `d29bef95d7c7`, cpp-vulkan=`loopmap-cli` sha256 `16cf32fc0177`; GGUF `loopmap-f16.gguf` sha256 `952a30a1f5ad`; env overrides: none; control arms: cuda_me_fa_f32acc=True, vk_me_fa_acc32=True.
