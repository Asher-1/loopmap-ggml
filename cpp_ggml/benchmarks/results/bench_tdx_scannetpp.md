# LoopMap — TDX-style scannetppv2 multi-view benchmark

> **SUPERSEDED (pre-alignment record).** This run used covisibility_thres
> 0.025 and lacked the upstream ScanNet++ depth nan_to_num pipeline. The
> current upstream-aligned results are in
> `bench_tdx_scannetpp_matched.md` (adaptive 2–32),
> `bench_tdx_scannetpp_fixed4.md` (fixed K=4) and
> `bench_tdx_scannetpp_views2_128_k1.md` (full 2–128 sweep).

Dataset: `scannetppv2` (95b9971d01), dense GT, resolution 512x336, official MapAnything random-walk covisibility sampling (seed 777, covisibility_thres 0.025, transform imgnorm).

View counts 2,4,8,16,24,32, 1 set(s) per (scene, count) pair. Aggregation follows the paper: sets are averaged inside a view count, then the view counts are averaged with equal weight.

Arms: torch = `LoopMap.forward` (official bf16 autocast + TF32, default adaptive stopping); C++ = `loopmap-cli` on the identical frames, profile = fast (--no-f32-accuracy)
tier = `loopmap-f16.gguf`, stopping = default (cutoff 0.2, patience 1, max 32 passes), memory-efficient = view counts [16, 24, 32, 48, 64, 96, 128] (chunk_tokens 8192, host_offload_above_patches -1; both arms switch schedule together).

## Aggregate (paper-style, equal weight per view count)

| metric | torch | cpp-cuda | cpp-vulkan | \|cpp-cuda − torch\| | \|cpp-vulkan − torch\| |
|---|---|---|---|---|---|
| pose_auc_1 | 75.3547 | 89.4361 | 87.1549 | 14.0814 | 11.8001 |
| pose_auc_5 | 94.4115 | 96.8535 | 96.5383 | 2.4420 | 2.1268 |
| pose_auc_30 | 99.0585 | 99.4733 | 99.4175 | 0.4148 | 0.3590 |
| pose_ate_rmse | 0.0025 | 0.0025 | 0.0027 | 0.0001 | 0.0002 |
| ray_dirs_err_deg | 0.1026 | 0.1071 | 0.1174 | 0.0045 | 0.0148 |
| depth_abs_rel | 0.0113 | 0.0113 | 0.0114 | 0.0000 | 0.0001 |
| depth_inlier_thres_103 | 0.9377 | 0.9365 | 0.9356 | 0.0012 | 0.0021 |
| pointmaps_abs_rel | 0.0157 | 0.0160 | 0.0164 | 0.0004 | 0.0007 |
| pointmaps_inlier_thres_103 | 0.9450 | 0.9419 | 0.9433 | 0.0031 | 0.0016 |

`metric_scale_abs_rel` is N/A on both sides: LoopMap has no metric-scale head. All seven continuous metrics and the three pose-AUC thresholds above are the paper's dense-geometry / pose metric set.

## K_stop (iteration count, pooled over all scored sets)

| arm | n | mean | median | min–max | equal to torch | diff histogram |
|---|---|---|---|---|---|---|
| torch | 6 | 10.500 | 5.0 | 4–32 | – | – |
| cpp-cuda | 6 | 10.500 | 5.0 | 4–32 | 6/6 | {"0":6} |
| cpp-vulkan | 6 | 10.500 | 5.0 | 4–32 | 6/6 | {"0":6} |

## Per view count

| views | arm | scored | failures | pose_auc_1 | pose_auc_5 | pose_auc_30 | pose_ate_rmse | ray_dirs_err_deg | depth_abs_rel | depth_inlier_thres_103 | pointmaps_abs_rel | pointmaps_inlier_thres_103 | K_stop mean | K_stop equal to torch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | torch | 1 | 0 | 0.0000 | 80.0000 | 96.6667 | 0.0002 | 0.1562 | 0.0215 | 0.8655 | 0.0237 | 0.9152 | 4.00 | – |
| 2 | cpp-cuda | 1 | 0 | 100.0000 | 100.0000 | 100.0000 | 0.0002 | 0.1614 | 0.0217 | 0.8708 | 0.0243 | 0.9100 | 4.00 | 1/1 |
| 2 | cpp-vulkan | 1 | 0 | 100.0000 | 100.0000 | 100.0000 | 0.0002 | 0.1547 | 0.0221 | 0.8706 | 0.0244 | 0.9094 | 4.00 | 1/1 |
| 4 | torch | 1 | 0 | 100.0000 | 100.0000 | 100.0000 | 0.0019 | 0.0899 | 0.0107 | 0.9493 | 0.0155 | 0.9546 | 4.00 | – |
| 4 | cpp-cuda | 1 | 0 | 83.3333 | 96.6667 | 99.4444 | 0.0019 | 0.0901 | 0.0107 | 0.9436 | 0.0157 | 0.9497 | 4.00 | 1/1 |
| 4 | cpp-vulkan | 1 | 0 | 83.3333 | 96.6667 | 99.4444 | 0.0021 | 0.0990 | 0.0107 | 0.9420 | 0.0157 | 0.9535 | 4.00 | 1/1 |
| 8 | torch | 1 | 0 | 85.7143 | 95.7143 | 99.2857 | 0.0039 | 0.0897 | 0.0103 | 0.9276 | 0.0151 | 0.9379 | 4.00 | – |
| 8 | cpp-cuda | 1 | 0 | 89.2857 | 95.0000 | 99.1667 | 0.0041 | 0.0904 | 0.0102 | 0.9279 | 0.0152 | 0.9337 | 4.00 | 1/1 |
| 8 | cpp-vulkan | 1 | 0 | 85.7143 | 95.7143 | 99.2857 | 0.0042 | 0.0905 | 0.0103 | 0.9263 | 0.0155 | 0.9312 | 4.00 | 1/1 |
| 16 | torch | 1 | 0 | 85.8333 | 96.0000 | 99.3333 | 0.0031 | 0.0900 | 0.0082 | 0.9589 | 0.0137 | 0.9573 | 6.00 | – |
| 16 | cpp-cuda | 1 | 0 | 85.8333 | 95.6667 | 99.2778 | 0.0030 | 0.1016 | 0.0083 | 0.9538 | 0.0146 | 0.9540 | 6.00 | 1/1 |
| 16 | cpp-vulkan | 1 | 0 | 80.8333 | 94.8333 | 99.1389 | 0.0032 | 0.1150 | 0.0082 | 0.9556 | 0.0143 | 0.9544 | 6.00 | 1/1 |
| 24 | torch | 1 | 0 | 89.8551 | 97.1739 | 99.5290 | 0.0030 | 0.0930 | 0.0087 | 0.9645 | 0.0122 | 0.9541 | 13.00 | – |
| 24 | cpp-cuda | 1 | 0 | 88.0435 | 96.8116 | 99.4686 | 0.0031 | 0.0983 | 0.0087 | 0.9621 | 0.0125 | 0.9568 | 13.00 | 1/1 |
| 24 | cpp-vulkan | 1 | 0 | 85.1449 | 95.3623 | 99.2271 | 0.0032 | 0.1214 | 0.0087 | 0.9626 | 0.0136 | 0.9647 | 13.00 | 1/1 |
| 32 | torch | 1 | 0 | 90.7258 | 97.5806 | 99.5363 | 0.0029 | 0.0969 | 0.0084 | 0.9605 | 0.0138 | 0.9508 | 32.00 | – |
| 32 | cpp-cuda | 1 | 0 | 90.1210 | 96.9758 | 99.4825 | 0.0031 | 0.1009 | 0.0084 | 0.9608 | 0.0139 | 0.9471 | 32.00 | 1/1 |
| 32 | cpp-vulkan | 1 | 0 | 87.9032 | 96.6532 | 99.4086 | 0.0031 | 0.1237 | 0.0084 | 0.9564 | 0.0150 | 0.9468 | 32.00 | 1/1 |

Provenance: per-set metrics and K_stop live in the companion JSON (`.json`). The source data is the official MapAnything benchmarking HuggingFace dataset (`facebook/map-anything-benchmarking`), WAI format; the paper's exact view-selection algorithm is not published, so individual image sets may differ. Both arms receive the exact same frames in the same process.
