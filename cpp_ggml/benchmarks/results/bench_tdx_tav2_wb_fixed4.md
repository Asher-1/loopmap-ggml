# LoopMap — TDX-style tav2_wb multi-view benchmark

Dataset: `tav2_wb` (DesertGasStation, OldScandinavia, PolarSciFi), dense GT, resolution 512x512, official MapAnything random-walk covisibility sampling (seed 777, covisibility_thres 0.25, transform imgnorm); dataset pipeline `tav2_wb` (upstream TartanAirV2WBWAI semantics (depth + pred_mask/moge2, nan_to_num + 95th-percentile outlier zeroing, non-ambiguous mask applied to GT depth and carried through crop/resize)).

View counts 2,4,8,16,24,32, 1 set(s) per (scene, count) pair; paper view-count rule: >= 0.333333 of scenes must have enough frames. Aggregation follows the paper: sets are averaged inside a view count, then the view counts are averaged with equal weight.

Arms: torch = `LoopMap.forward` (bf16 autocast, matmul TF32 off, fixed steps); C++ = `loopmap-cli` on the identical frames, profile = fast (--no-f32-accuracy)
tier = `loopmap-f16.gguf`, stopping = fixed 4 passes (--no-adaptive), memory-efficient = view counts [16, 24, 32, 48, 64, 96, 128] (chunk_tokens 8192, host_offload_above_patches 65536; both arms switch schedule together).

## Aggregate (paper-style, equal weight per view count)

| metric | torch | cpp-cuda | cpp-vulkan | \|cpp-cuda − torch\| | \|cpp-vulkan − torch\| |
|---|---|---|---|---|---|
| pose_auc_1 | 73.6950 | 73.0844 | 73.2664 | 0.6106 | 0.4286 |
| pose_auc_5 | 83.6862 | 83.6640 | 83.6782 | 0.0222 | 0.0081 |
| pose_auc_30 | 87.7817 | 87.8250 | 87.7917 | 0.0433 | 0.0100 |
| pose_ate_rmse | 0.0661 | 0.0652 | 0.0658 | 0.0009 | 0.0003 |
| ray_dirs_err_deg | 0.2596 | 0.2599 | 0.2626 | 0.0003 | 0.0030 |
| depth_abs_rel | 0.1313 | 0.1190 | 0.1191 | 0.0124 | 0.0123 |
| depth_inlier_thres_103 | 0.5775 | 0.5826 | 0.5831 | 0.0050 | 0.0056 |
| pointmaps_abs_rel | 0.2298 | 0.2280 | 0.2309 | 0.0017 | 0.0011 |
| pointmaps_inlier_thres_103 | 0.6178 | 0.6181 | 0.6197 | 0.0004 | 0.0019 |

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
| 2 | torch | 3 | 0 | 66.6667 | 93.3333 | 98.8889 | 0.0100 | 0.2212 | 0.0490 | 0.5884 | 0.0471 | 0.6450 | 4.00 | – |
| 2 | cpp-cuda | 3 | 0 | 66.6667 | 93.3333 | 98.8889 | 0.0101 | 0.2182 | 0.0480 | 0.5942 | 0.0468 | 0.6458 | 4.00 | 3/3 |
| 2 | cpp-vulkan | 3 | 0 | 66.6667 | 93.3333 | 98.8889 | 0.0101 | 0.2225 | 0.0482 | 0.5932 | 0.0469 | 0.6455 | 4.00 | 3/3 |
| 4 | torch | 3 | 0 | 66.6667 | 73.3333 | 77.0370 | 0.0948 | 0.2111 | 0.1016 | 0.4460 | 0.2137 | 0.4203 | 4.00 | – |
| 4 | cpp-cuda | 3 | 0 | 66.6667 | 73.3333 | 77.0370 | 0.0880 | 0.2149 | 0.0996 | 0.4534 | 0.2175 | 0.4265 | 4.00 | 3/3 |
| 4 | cpp-vulkan | 3 | 0 | 66.6667 | 73.3333 | 77.0370 | 0.0875 | 0.2160 | 0.0989 | 0.4547 | 0.2176 | 0.4265 | 4.00 | 3/3 |
| 8 | torch | 3 | 0 | 65.4762 | 70.7143 | 74.8016 | 0.1234 | 0.4184 | 0.1638 | 0.5313 | 0.3346 | 0.6150 | 4.00 | – |
| 8 | cpp-cuda | 3 | 0 | 64.2857 | 70.4762 | 74.9206 | 0.1219 | 0.3970 | 0.1629 | 0.5443 | 0.3311 | 0.6152 | 4.00 | 3/3 |
| 8 | cpp-vulkan | 3 | 0 | 65.4762 | 70.7143 | 74.9603 | 0.1258 | 0.4153 | 0.1793 | 0.5450 | 0.3371 | 0.6158 | 4.00 | 3/3 |
| 16 | torch | 3 | 0 | 76.3889 | 82.8889 | 87.1667 | 0.1081 | 0.2586 | 0.2438 | 0.6062 | 0.4415 | 0.6504 | 4.00 | – |
| 16 | cpp-cuda | 3 | 0 | 73.0556 | 83.1111 | 86.9537 | 0.1110 | 0.2654 | 0.1729 | 0.6046 | 0.4788 | 0.6504 | 4.00 | 3/3 |
| 16 | cpp-vulkan | 3 | 0 | 73.3333 | 83.1111 | 86.9537 | 0.1162 | 0.2580 | 0.1736 | 0.6046 | 0.4901 | 0.6513 | 4.00 | 3/3 |
| 24 | torch | 3 | 0 | 77.6570 | 86.1353 | 90.4630 | 0.0518 | 0.2520 | 0.1956 | 0.5946 | 0.3122 | 0.6645 | 4.00 | – |
| 24 | cpp-cuda | 3 | 0 | 77.7778 | 85.6280 | 90.7649 | 0.0515 | 0.2754 | 0.1966 | 0.5942 | 0.2645 | 0.6597 | 4.00 | 3/3 |
| 24 | cpp-vulkan | 3 | 0 | 77.5362 | 85.5556 | 90.5435 | 0.0468 | 0.2737 | 0.1806 | 0.5941 | 0.2642 | 0.6649 | 4.00 | 3/3 |
| 32 | torch | 3 | 0 | 89.3145 | 95.7124 | 98.3333 | 0.0085 | 0.1963 | 0.0342 | 0.6987 | 0.0294 | 0.7114 | 4.00 | – |
| 32 | cpp-cuda | 3 | 0 | 90.0538 | 96.1022 | 98.3849 | 0.0085 | 0.1883 | 0.0338 | 0.7047 | 0.0295 | 0.7113 | 4.00 | 3/3 |
| 32 | cpp-vulkan | 3 | 0 | 89.9194 | 96.0215 | 98.3669 | 0.0085 | 0.1897 | 0.0337 | 0.7069 | 0.0294 | 0.7141 | 4.00 | 3/3 |

Provenance: per-set metrics and K_stop live in the companion JSON (`.json`). The source data is the official MapAnything benchmarking HuggingFace dataset (`facebook/map-anything-benchmarking`), WAI format, processed with the upstream dataset pipeline for this dataset; the paper's exact view-selection algorithm and the WAI benchmark releases for the other 20 TDX datasets are not published, so individual image sets and the 23-dataset aggregate cannot be reproduced from this repo alone. Every arm receives the exact same paired frames for each set.

Run provenance: 2026-12-16T11:02:53+00:00; git HEAD `b64d4a073432` (dirty=True repo, ggml=True); C++ cpp-cuda=`loopmap-cli` sha256 `d29bef95d7c7`, cpp-vulkan=`loopmap-cli` sha256 `16cf32fc0177`; GGUF `loopmap-f16.gguf` sha256 `952a30a1f5ad`; env overrides: none; control arms: cuda_me_fa_f32acc=True, vk_me_fa_acc32=True.
