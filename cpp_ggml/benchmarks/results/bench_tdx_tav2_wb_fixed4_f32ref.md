# LoopMap — TDX-style tav2_wb multi-view benchmark

> **SUPERSEDED (pre-alignment record).** This run used 512x336 /
> covisibility_thres 0.025 and did not apply the upstream TartanAirV2WB depth
> outlier/percentile + `pred_mask/moge2` non-ambiguous mask pipeline. The
> current upstream-aligned fixed-K results are in
> `bench_tdx_tav2_wb_fixed4.md` and `bench_tdx_tav2_wb_views2_128_k1.md`.

Dataset: `tav2_wb` (DesertGasStation, OldScandinavia, PolarSciFi), dense GT, resolution 512x336, official MapAnything random-walk covisibility sampling (seed 777, covisibility_thres 0.025, transform imgnorm).

View counts 2,4,8,16,24,32, 1 set(s) per (scene, count) pair. Aggregation follows the paper: sets are averaged inside a view count, then the view counts are averaged with equal weight.

Arms: torch = `LoopMap.forward` (f32, autocast disabled, matmul TF32 off, fixed steps); C++ = `loopmap-cli` on the identical frames, profile = parity (exact f32)
tier = `loopmap-f16.gguf`, stopping = fixed 4 passes (--no-adaptive), memory-efficient = view counts [16, 24, 32, 48, 64, 96, 128] (chunk_tokens 8192, host_offload_above_patches -1; both arms switch schedule together).

## Aggregate (paper-style, equal weight per view count)

| metric | torch | cpp-cuda | cpp-vulkan | \|cpp-cuda − torch\| | \|cpp-vulkan − torch\| |
|---|---|---|---|---|---|
| pose_auc_1 | 23.6191 | 23.5675 | 23.5840 | 0.0516 | 0.0351 |
| pose_auc_5 | 40.6047 | 40.8138 | 40.6452 | 0.2091 | 0.0405 |
| pose_auc_30 | 61.7750 | 61.8085 | 61.8722 | 0.0336 | 0.0972 |
| pose_ate_rmse | 0.2304 | 0.2288 | 0.2273 | 0.0016 | 0.0032 |
| ray_dirs_err_deg | 0.5222 | 0.5275 | 0.5223 | 0.0054 | 0.0001 |
| depth_abs_rel | 0.5765 | 0.5690 | 0.5713 | 0.0075 | 0.0052 |
| depth_inlier_thres_103 | 0.1861 | 0.1869 | 0.1860 | 0.0008 | 0.0001 |
| pointmaps_abs_rel | 0.6933 | 0.6757 | 0.6904 | 0.0176 | 0.0030 |
| pointmaps_inlier_thres_103 | 0.2896 | 0.2923 | 0.2899 | 0.0027 | 0.0003 |

`metric_scale_abs_rel` is N/A on both sides: LoopMap has no metric-scale head. All seven continuous metrics and the three pose-AUC thresholds above are the paper's dense-geometry / pose metric set.

## K_stop (iteration count, pooled over all scored sets)

| arm | n | mean | median | min–max | equal to torch | diff histogram |
|---|---|---|---|---|---|---|
| torch | 18 | 4.000 | 4.0 | 4–4 | – | – |
| cpp-cuda | 18 | 4.000 | 4.0 | 4–4 | 18/18 | {"0":18} |
| cpp-vulkan | 18 | 4.000 | 4.0 | 4–4 | 18/18 | {"0":18} |

## Per view count

| views | arm | scored | failures | pose_auc_1 | pose_auc_5 | pose_auc_30 | pose_ate_rmse | ray_dirs_err_deg | depth_abs_rel | depth_inlier_thres_103 | pointmaps_abs_rel | pointmaps_inlier_thres_103 | K_stop mean | K_stop equal to torch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | torch | 3 | 0 | 0.0000 | 0.0000 | 27.7778 | 0.1239 | 0.6114 | 0.5472 | 0.1527 | 0.7151 | 0.1836 | 4.00 | – |
| 2 | cpp-cuda | 3 | 0 | 0.0000 | 0.0000 | 27.7778 | 0.1229 | 0.6133 | 0.5480 | 0.1519 | 0.7151 | 0.1873 | 4.00 | 3/3 |
| 2 | cpp-vulkan | 3 | 0 | 0.0000 | 0.0000 | 27.7778 | 0.1229 | 0.6133 | 0.5478 | 0.1529 | 0.7151 | 0.1836 | 4.00 | 3/3 |
| 4 | torch | 3 | 0 | 5.5556 | 34.4444 | 59.6296 | 0.2535 | 0.5484 | 0.6508 | 0.1438 | 0.5866 | 0.3228 | 4.00 | – |
| 4 | cpp-cuda | 3 | 0 | 5.5556 | 34.4444 | 59.6296 | 0.2533 | 0.5507 | 0.6510 | 0.1420 | 0.5865 | 0.3213 | 4.00 | 3/3 |
| 4 | cpp-vulkan | 3 | 0 | 5.5556 | 34.4444 | 59.6296 | 0.2533 | 0.5487 | 0.6505 | 0.1438 | 0.5863 | 0.3226 | 4.00 | 3/3 |
| 8 | torch | 3 | 0 | 27.3810 | 38.0952 | 60.3571 | 0.2696 | 0.4741 | 0.4214 | 0.1569 | 0.7680 | 0.2294 | 4.00 | – |
| 8 | cpp-cuda | 3 | 0 | 27.3810 | 38.0952 | 60.3968 | 0.2696 | 0.4769 | 0.4166 | 0.1575 | 0.7685 | 0.2323 | 4.00 | 3/3 |
| 8 | cpp-vulkan | 3 | 0 | 27.3810 | 38.0952 | 60.3571 | 0.2696 | 0.4750 | 0.4161 | 0.1569 | 0.7684 | 0.2307 | 4.00 | 3/3 |
| 16 | torch | 3 | 0 | 32.7778 | 54.2222 | 69.9722 | 0.2175 | 0.5446 | 0.5651 | 0.1384 | 0.4335 | 0.3153 | 4.00 | – |
| 16 | cpp-cuda | 3 | 0 | 32.7778 | 54.3333 | 70.0833 | 0.2071 | 0.5412 | 0.5362 | 0.1355 | 0.4360 | 0.3203 | 4.00 | 3/3 |
| 16 | cpp-vulkan | 3 | 0 | 32.5000 | 54.3333 | 70.4907 | 0.1994 | 0.5425 | 0.5383 | 0.1381 | 0.4204 | 0.3180 | 4.00 | 3/3 |
| 24 | torch | 3 | 0 | 29.8309 | 52.7536 | 73.9614 | 0.2674 | 0.5018 | 0.6821 | 0.2739 | 0.8282 | 0.2678 | 4.00 | – |
| 24 | cpp-cuda | 3 | 0 | 30.1932 | 53.9372 | 74.0097 | 0.2615 | 0.5159 | 0.6538 | 0.2833 | 0.7689 | 0.2728 | 4.00 | 3/3 |
| 24 | cpp-vulkan | 3 | 0 | 29.8309 | 52.7778 | 74.0217 | 0.2672 | 0.5014 | 0.6829 | 0.2733 | 0.8259 | 0.2660 | 4.00 | 3/3 |
| 32 | torch | 3 | 0 | 46.1694 | 64.1129 | 78.9516 | 0.2509 | 0.4527 | 0.5924 | 0.2511 | 0.8287 | 0.4187 | 4.00 | – |
| 32 | cpp-cuda | 3 | 0 | 45.4973 | 64.0726 | 78.9539 | 0.2585 | 0.4672 | 0.6082 | 0.2515 | 0.7793 | 0.4197 | 4.00 | 3/3 |
| 32 | cpp-vulkan | 3 | 0 | 46.2366 | 64.2204 | 78.9561 | 0.2512 | 0.4528 | 0.5919 | 0.2512 | 0.8262 | 0.4185 | 4.00 | 3/3 |

Provenance: per-set metrics and K_stop live in the companion JSON (`.json`). The source data is the official MapAnything benchmarking HuggingFace dataset (`facebook/map-anything-benchmarking`), WAI format; the paper's exact view-selection algorithm is not published, so individual image sets may differ. Both arms receive the exact same frames in the same process.
