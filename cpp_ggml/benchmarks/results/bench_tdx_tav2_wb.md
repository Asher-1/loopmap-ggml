# LoopMap — TDX-style tav2_wb multi-view benchmark

> **SUPERSEDED (pre-alignment record).** This run used 512x336 /
> covisibility_thres 0.025 and did not apply the upstream TartanAirV2WB depth
> outlier/percentile + `pred_mask/moge2` non-ambiguous mask pipeline, and torch
> TF32 was on. The current upstream-aligned results are in
> `bench_tdx_tav2_wb_matched.md` (adaptive 2–32),
> `bench_tdx_tav2_wb_fixed4.md` (fixed K=4) and
> `bench_tdx_tav2_wb_views2_128_k1.md` (full 2–128 sweep).

Dataset: `tav2_wb` (DesertGasStation, OldScandinavia, PolarSciFi), dense GT, resolution 512x336, official MapAnything random-walk covisibility sampling (seed 777, covisibility_thres 0.025, transform imgnorm).

View counts 2,4,8,16,24,32, 1 set(s) per (scene, count) pair. Aggregation follows the paper: sets are averaged inside a view count, then the view counts are averaged with equal weight.

Arms: torch = official `LoopMap.forward` (bf16 autocast + TF32, default adaptive stopping); C++ = `loopmap-cli` on the identical frames, profile = fast (--no-f32-accuracy)
tier = `loopmap-f16.gguf`, stopping = default (cutoff 0.2, patience 1, max 32 passes), memory-efficient = view counts [16, 24, 32, 48, 64, 96, 128] (chunk_tokens 8192, host_offload_above_patches -1; both arms switch schedule together).

## Aggregate (paper-style, equal weight per view count)

| metric | torch | cpp-cuda | cpp-vulkan | \|cpp-cuda − torch\| | \|cpp-vulkan − torch\| |
|---|---|---|---|---|---|
| pose_auc_1 | 26.1394 | 26.5418 | 26.4039 | 0.4024 | 0.2645 |
| pose_auc_5 | 45.4760 | 45.9551 | 46.5819 | 0.4792 | 1.1059 |
| pose_auc_30 | 64.8482 | 65.7487 | 65.3199 | 0.9005 | 0.4717 |
| pose_ate_rmse | 0.1774 | 0.1549 | 0.1490 | 0.0224 | 0.0283 |
| ray_dirs_err_deg | 0.5297 | 0.5390 | 0.5339 | 0.0093 | 0.0042 |
| depth_abs_rel | 0.3354 | 0.2969 | 0.3003 | 0.0385 | 0.0350 |
| depth_inlier_thres_103 | 0.1772 | 0.1913 | 0.1833 | 0.0141 | 0.0061 |
| pointmaps_abs_rel | 0.5598 | 0.4741 | 0.4858 | 0.0856 | 0.0740 |
| pointmaps_inlier_thres_103 | 0.2618 | 0.2768 | 0.2821 | 0.0151 | 0.0204 |

`metric_scale_abs_rel` is N/A on both sides: LoopMap has no metric-scale head. All seven continuous metrics and the three pose-AUC thresholds above are the paper's dense-geometry / pose metric set.

## K_stop (iteration count, pooled over all scored sets)

| arm | n | mean | median | min–max | equal to torch | diff histogram |
|---|---|---|---|---|---|---|
| torch | 18 | 18.667 | 13.5 | 4–32 | – | – |
| cpp-cuda | 18 | 19.722 | 23.5 | 4–32 | 15/18 | {"-2":1,"-1":1,"0":15,"22":1} |
| cpp-vulkan | 18 | 19.833 | 24.5 | 4–32 | 16/18 | {"-1":1,"0":16,"22":1} |

## Per view count

| views | arm | scored | failures | pose_auc_1 | pose_auc_5 | pose_auc_30 | pose_ate_rmse | ray_dirs_err_deg | depth_abs_rel | depth_inlier_thres_103 | pointmaps_abs_rel | pointmaps_inlier_thres_103 | K_stop mean | K_stop equal to torch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | torch | 3 | 0 | 0.0000 | 0.0000 | 27.7778 | 0.1810 | 0.5689 | 0.5756 | 0.1367 | 0.7379 | 0.1884 | 6.33 | – |
| 2 | cpp-cuda | 3 | 0 | 0.0000 | 0.0000 | 27.7778 | 0.1148 | 0.7307 | 0.5275 | 0.1410 | 0.7067 | 0.1933 | 13.67 | 2/3 |
| 2 | cpp-vulkan | 3 | 0 | 0.0000 | 0.0000 | 27.7778 | 0.1012 | 0.7070 | 0.5047 | 0.1408 | 0.6936 | 0.1942 | 13.67 | 2/3 |
| 4 | torch | 3 | 0 | 5.5556 | 38.8889 | 61.6667 | 0.2069 | 0.5371 | 0.5626 | 0.0881 | 0.4973 | 0.3145 | 11.00 | – |
| 4 | cpp-cuda | 3 | 0 | 5.5556 | 40.0000 | 61.6667 | 0.2073 | 0.4926 | 0.5567 | 0.1130 | 0.4939 | 0.3063 | 10.00 | 1/3 |
| 4 | cpp-vulkan | 3 | 0 | 5.5556 | 41.1111 | 61.8519 | 0.2084 | 0.4935 | 0.5582 | 0.1129 | 0.4987 | 0.3097 | 10.67 | 2/3 |
| 8 | torch | 3 | 0 | 23.8095 | 40.9524 | 60.9524 | 0.2622 | 0.6226 | 0.1982 | 0.1757 | 0.6307 | 0.1510 | 23.67 | – |
| 8 | cpp-cuda | 3 | 0 | 25.0000 | 45.0000 | 63.3730 | 0.2667 | 0.5519 | 0.1908 | 0.1979 | 0.6296 | 0.2519 | 23.67 | 3/3 |
| 8 | cpp-vulkan | 3 | 0 | 26.1905 | 45.2381 | 63.2540 | 0.2418 | 0.5397 | 0.1961 | 0.2024 | 0.6970 | 0.2682 | 23.67 | 3/3 |
| 16 | torch | 3 | 0 | 35.2778 | 58.6667 | 79.5926 | 0.0979 | 0.5165 | 0.1291 | 0.2134 | 0.2427 | 0.1830 | 23.33 | – |
| 16 | cpp-cuda | 3 | 0 | 34.4444 | 55.2778 | 82.1852 | 0.1054 | 0.5703 | 0.1377 | 0.1880 | 0.1632 | 0.1693 | 23.33 | 3/3 |
| 16 | cpp-vulkan | 3 | 0 | 35.2778 | 58.2222 | 80.2778 | 0.0963 | 0.5440 | 0.1426 | 0.1861 | 0.2427 | 0.1754 | 23.33 | 3/3 |
| 24 | torch | 3 | 0 | 39.9758 | 64.3478 | 77.3390 | 0.1753 | 0.5148 | 0.2829 | 0.2557 | 0.6850 | 0.3761 | 24.00 | – |
| 24 | cpp-cuda | 3 | 0 | 39.6135 | 64.2029 | 79.0660 | 0.0919 | 0.5029 | 0.1016 | 0.2903 | 0.3187 | 0.3675 | 24.00 | 3/3 |
| 24 | cpp-vulkan | 3 | 0 | 40.4589 | 64.7585 | 79.0781 | 0.0995 | 0.4928 | 0.1552 | 0.2500 | 0.1901 | 0.3745 | 24.00 | 3/3 |
| 32 | torch | 3 | 0 | 52.2177 | 70.0000 | 81.7608 | 0.1410 | 0.4184 | 0.2639 | 0.1936 | 0.5650 | 0.3576 | 23.67 | – |
| 32 | cpp-cuda | 3 | 0 | 54.6371 | 71.2500 | 80.4234 | 0.1436 | 0.3855 | 0.2673 | 0.2177 | 0.5327 | 0.3727 | 23.67 | 3/3 |
| 32 | cpp-vulkan | 3 | 0 | 50.9409 | 70.1613 | 79.6797 | 0.1470 | 0.4266 | 0.2452 | 0.2074 | 0.5927 | 0.3709 | 23.67 | 3/3 |

Provenance: per-set metrics and K_stop live in the companion JSON (`.json`). The source data is the official MapAnything benchmarking HuggingFace dataset (`facebook/map-anything-benchmarking`), WAI format; the paper's exact view-selection algorithm is not published, so individual image sets may differ. Both arms receive the exact same frames in the same process.
