# LoopMap — TDX-style tav2_wb multi-view benchmark

> **SUPERSEDED (pre-alignment record).** This run used 512x336 /
> covisibility_thres 0.025 and did not apply the upstream TartanAirV2WB depth
> outlier/percentile + `pred_mask/moge2` non-ambiguous mask pipeline. The
> current upstream-aligned results are in
> `bench_tdx_tav2_wb_matched.md`, `bench_tdx_tav2_wb_fixed4.md` and
> `bench_tdx_tav2_wb_views2_128_k1.md`.

Dataset: `tav2_wb` (DesertGasStation, OldScandinavia, PolarSciFi), dense GT, resolution 512x336, official MapAnything random-walk covisibility sampling (seed 777, covisibility_thres 0.025, transform imgnorm).

View counts 2,4,8,16,24,32, 1 set(s) per (scene, count) pair. Aggregation follows the paper: sets are averaged inside a view count, then the view counts are averaged with equal weight.

Arms: torch = `LoopMap.forward` (f32, autocast disabled, default adaptive stopping); C++ = `loopmap-cli` on the identical frames, profile = parity (exact f32)
tier = `loopmap-f16.gguf`, stopping = default (cutoff 0.2, patience 1, max 32 passes), memory-efficient = view counts [16, 24, 32, 48, 64, 96, 128] (chunk_tokens 8192, host_offload_above_patches -1; both arms switch schedule together).

## Aggregate (paper-style, equal weight per view count)

| metric | torch | cpp-cuda | cpp-vulkan | \|cpp-cuda − torch\| | \|cpp-vulkan − torch\| |
|---|---|---|---|---|---|
| pose_auc_1 | 26.2284 | 27.2355 | 26.0924 | 1.0071 | 0.1360 |
| pose_auc_5 | 45.9091 | 46.5872 | 46.0465 | 0.6781 | 0.1374 |
| pose_auc_30 | 65.8768 | 65.5737 | 65.1470 | 0.3031 | 0.7298 |
| pose_ate_rmse | 0.1479 | 0.1628 | 0.1484 | 0.0149 | 0.0005 |
| ray_dirs_err_deg | 0.5237 | 0.5136 | 0.5165 | 0.0101 | 0.0072 |
| depth_abs_rel | 0.2944 | 0.3307 | 0.2997 | 0.0363 | 0.0053 |
| depth_inlier_thres_103 | 0.1990 | 0.1880 | 0.1911 | 0.0110 | 0.0079 |
| pointmaps_abs_rel | 0.4751 | 0.5203 | 0.4886 | 0.0451 | 0.0135 |
| pointmaps_inlier_thres_103 | 0.2865 | 0.2824 | 0.2876 | 0.0040 | 0.0011 |

`metric_scale_abs_rel` is N/A on both sides: LoopMap has no metric-scale head. All seven continuous metrics and the three pose-AUC thresholds above are the paper's dense-geometry / pose metric set.

## K_stop (iteration count, pooled over all scored sets)

| arm | n | mean | median | min–max | equal to torch | diff histogram |
|---|---|---|---|---|---|---|
| torch | 18 | 19.556 | 23.5 | 4–32 | – | – |
| cpp-cuda | 18 | 19.611 | 23.5 | 4–32 | 17/18 | {"0":17,"1":1} |
| cpp-vulkan | 18 | 19.556 | 23.5 | 4–32 | 18/18 | {"0":18} |

## Per view count

| views | arm | scored | failures | pose_auc_1 | pose_auc_5 | pose_auc_30 | pose_ate_rmse | ray_dirs_err_deg | depth_abs_rel | depth_inlier_thres_103 | pointmaps_abs_rel | pointmaps_inlier_thres_103 | K_stop mean | K_stop equal to torch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | torch | 3 | 0 | 0.0000 | 0.0000 | 27.7778 | 0.0839 | 0.6757 | 0.4013 | 0.1427 | 0.6495 | 0.1951 | 13.67 | – |
| 2 | cpp-cuda | 3 | 0 | 0.0000 | 0.0000 | 27.7778 | 0.0813 | 0.7090 | 0.3948 | 0.1433 | 0.6458 | 0.1956 | 13.67 | 3/3 |
| 2 | cpp-vulkan | 3 | 0 | 0.0000 | 0.0000 | 27.7778 | 0.0858 | 0.6919 | 0.4369 | 0.1432 | 0.6663 | 0.1934 | 13.67 | 3/3 |
| 4 | torch | 3 | 0 | 5.5556 | 38.8889 | 61.4815 | 0.2119 | 0.4964 | 0.5714 | 0.1151 | 0.5070 | 0.3095 | 10.00 | – |
| 4 | cpp-cuda | 3 | 0 | 5.5556 | 38.8889 | 61.6667 | 0.2068 | 0.5066 | 0.5635 | 0.1049 | 0.5000 | 0.3099 | 10.00 | 3/3 |
| 4 | cpp-vulkan | 3 | 0 | 5.5556 | 38.8889 | 61.6667 | 0.2068 | 0.5045 | 0.5629 | 0.1080 | 0.5001 | 0.3104 | 10.00 | 3/3 |
| 8 | torch | 3 | 0 | 25.0000 | 44.2857 | 62.4603 | 0.2537 | 0.5447 | 0.1960 | 0.2189 | 0.6321 | 0.2318 | 23.33 | – |
| 8 | cpp-cuda | 3 | 0 | 27.3810 | 45.2381 | 62.4603 | 0.2499 | 0.5261 | 0.2095 | 0.1958 | 0.6337 | 0.2418 | 23.33 | 3/3 |
| 8 | cpp-vulkan | 3 | 0 | 27.3810 | 45.4762 | 62.4603 | 0.2418 | 0.5385 | 0.2055 | 0.2011 | 0.6439 | 0.2526 | 23.33 | 3/3 |
| 16 | torch | 3 | 0 | 35.2778 | 56.9444 | 83.4537 | 0.0914 | 0.4899 | 0.1723 | 0.1902 | 0.1554 | 0.1994 | 23.33 | – |
| 16 | cpp-cuda | 3 | 0 | 35.5556 | 58.9444 | 83.3426 | 0.0961 | 0.4624 | 0.1737 | 0.1797 | 0.1545 | 0.1887 | 23.33 | 3/3 |
| 16 | cpp-vulkan | 3 | 0 | 34.4444 | 58.0556 | 82.6481 | 0.0932 | 0.4392 | 0.1523 | 0.1860 | 0.1545 | 0.2045 | 23.33 | 3/3 |
| 24 | torch | 3 | 0 | 38.6473 | 63.5749 | 76.9605 | 0.1711 | 0.4897 | 0.2895 | 0.2693 | 0.6731 | 0.3903 | 23.67 | – |
| 24 | cpp-cuda | 3 | 0 | 40.8213 | 64.7585 | 77.3752 | 0.1752 | 0.4868 | 0.2787 | 0.2627 | 0.6852 | 0.3770 | 24.00 | 2/3 |
| 24 | cpp-vulkan | 3 | 0 | 37.5604 | 62.8502 | 76.9565 | 0.1773 | 0.4914 | 0.2850 | 0.2675 | 0.6765 | 0.3785 | 23.67 | 3/3 |
| 32 | torch | 3 | 0 | 52.8898 | 71.7608 | 83.1272 | 0.0757 | 0.4458 | 0.1362 | 0.2578 | 0.2336 | 0.3927 | 23.33 | – |
| 32 | cpp-cuda | 3 | 0 | 54.0995 | 71.6935 | 80.8199 | 0.1676 | 0.3907 | 0.3641 | 0.2414 | 0.5025 | 0.3817 | 23.33 | 3/3 |
| 32 | cpp-vulkan | 3 | 0 | 51.6129 | 71.0081 | 79.3728 | 0.0858 | 0.4338 | 0.1559 | 0.2409 | 0.2904 | 0.3860 | 23.33 | 3/3 |

Provenance: per-set metrics and K_stop live in the companion JSON (`.json`). The source data is the official MapAnything benchmarking HuggingFace dataset (`facebook/map-anything-benchmarking`), WAI format; the paper's exact view-selection algorithm is not published, so individual image sets may differ. Both arms receive the exact same frames in the same process.
