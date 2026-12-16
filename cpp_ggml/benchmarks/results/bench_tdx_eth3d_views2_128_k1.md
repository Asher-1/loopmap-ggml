# LoopMap — TDX-style eth3d multi-view benchmark

Dataset: `eth3d` (courtyard, delivery_area, electro, facade, kicker, meadow, office, pipes, playground, relief, relief_2, terrace, terrains), dense GT, resolution 512x336, official MapAnything random-walk covisibility sampling (seed 777, covisibility_thres 0.025, transform imgnorm); dataset pipeline `eth3d` (upstream ETH3DWAI semantics (depth modality, no nan_to_num)).

View counts 2,4,8,16,24,32,48,64,96,128, 1 set(s) per (scene, count) pair; paper view-count rule: >= 0.333333 of scenes must have enough frames. Aggregation follows the paper: sets are averaged inside a view count, then the view counts are averaged with equal weight.

Arms: torch = `LoopMap.forward` (bf16 autocast, matmul TF32 off, fixed steps); C++ = `loopmap-cli` on the identical frames, profile = fast (--no-f32-accuracy)
tier = `loopmap-f16.gguf`, stopping = fixed 1 passes (--no-adaptive), memory-efficient = view counts [16, 24, 32, 48, 64, 96, 128] (chunk_tokens 8192, host_offload_above_patches 65536; both arms switch schedule together).

## Aggregate (paper-style, equal weight per view count)

| metric | torch | cpp-cuda | cpp-vulkan | \|cpp-cuda − torch\| | \|cpp-vulkan − torch\| |
|---|---|---|---|---|---|
| pose_auc_1 | 71.1205 | 71.1518 | 70.9147 | 0.0313 | 0.2057 |
| pose_auc_5 | 87.1169 | 86.9331 | 87.1487 | 0.1837 | 0.0318 |
| pose_auc_30 | 96.3497 | 96.3773 | 96.4585 | 0.0276 | 0.1088 |
| pose_ate_rmse | 0.0071 | 0.0070 | 0.0069 | 0.0001 | 0.0002 |
| ray_dirs_err_deg | 0.2774 | 0.2733 | 0.2726 | 0.0040 | 0.0048 |
| depth_abs_rel | 0.0178 | 0.0177 | 0.0177 | 0.0002 | 0.0002 |
| depth_inlier_thres_103 | 0.8523 | 0.8549 | 0.8552 | 0.0026 | 0.0029 |
| pointmaps_abs_rel | 0.0214 | 0.0212 | 0.0212 | 0.0001 | 0.0001 |
| pointmaps_inlier_thres_103 | 0.8911 | 0.8914 | 0.8913 | 0.0003 | 0.0002 |

`metric_scale_abs_rel` is N/A on both sides: LoopMap has no metric-scale head. All seven continuous metrics and the three pose-AUC thresholds above are the paper's dense-geometry / pose metric set.

## K_stop (iteration count, pooled over all scored sets)

| arm | n | mean | median | min–max | equal to torch | diff histogram |
|---|---|---|---|---|---|---|
| torch | 66 | 1.000 | 1.0 | 1–1 | – | – |
| cpp-cuda | 66 | 1.000 | 1.0 | 1–1 | 66/66 | {"0":66} |
| cpp-vulkan | 66 | 1.000 | 1.0 | 1–1 | 66/66 | {"0":66} |

## Per view count

| views | arm | scored | failures | pose_auc_1 | pose_auc_5 | pose_auc_30 | pose_ate_rmse | ray_dirs_err_deg | depth_abs_rel | depth_inlier_thres_103 | pointmaps_abs_rel | pointmaps_inlier_thres_103 | K_stop mean | K_stop equal to torch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | torch | 13 | 0 | 61.5385 | 78.4615 | 90.7692 | 0.0126 | 0.5644 | 0.0305 | 0.6642 | 0.0373 | 0.7738 | 1.00 | – |
| 2 | cpp-cuda | 13 | 0 | 61.5385 | 76.9231 | 90.7692 | 0.0128 | 0.5598 | 0.0302 | 0.6653 | 0.0374 | 0.7725 | 1.00 | 13/13 |
| 2 | cpp-vulkan | 13 | 0 | 61.5385 | 78.4615 | 91.2821 | 0.0128 | 0.5539 | 0.0302 | 0.6661 | 0.0374 | 0.7713 | 1.00 | 13/13 |
| 4 | torch | 13 | 0 | 73.0769 | 86.4103 | 96.4530 | 0.0073 | 0.2915 | 0.0164 | 0.8368 | 0.0217 | 0.8880 | 1.00 | – |
| 4 | cpp-cuda | 13 | 0 | 74.3590 | 86.9231 | 96.7094 | 0.0064 | 0.2843 | 0.0159 | 0.8439 | 0.0209 | 0.8949 | 1.00 | 13/13 |
| 4 | cpp-vulkan | 13 | 0 | 73.0769 | 86.6667 | 96.6667 | 0.0061 | 0.2851 | 0.0158 | 0.8465 | 0.0207 | 0.8950 | 1.00 | 13/13 |
| 8 | torch | 13 | 0 | 69.5055 | 86.7033 | 96.7399 | 0.0057 | 0.2433 | 0.0153 | 0.8804 | 0.0187 | 0.8922 | 1.00 | – |
| 8 | cpp-cuda | 13 | 0 | 69.7802 | 87.3077 | 96.8223 | 0.0055 | 0.2358 | 0.0150 | 0.8876 | 0.0185 | 0.8906 | 1.00 | 13/13 |
| 8 | cpp-vulkan | 13 | 0 | 70.0549 | 87.2527 | 96.8132 | 0.0055 | 0.2357 | 0.0150 | 0.8864 | 0.0185 | 0.8914 | 1.00 | 13/13 |
| 16 | torch | 11 | 0 | 74.0909 | 89.8636 | 97.8182 | 0.0061 | 0.2255 | 0.0154 | 0.8735 | 0.0182 | 0.9112 | 1.00 | – |
| 16 | cpp-cuda | 11 | 0 | 73.2576 | 89.5152 | 97.7197 | 0.0062 | 0.2237 | 0.0154 | 0.8745 | 0.0181 | 0.9101 | 1.00 | 11/11 |
| 16 | cpp-vulkan | 11 | 0 | 72.8788 | 89.4848 | 97.7348 | 0.0062 | 0.2244 | 0.0155 | 0.8742 | 0.0181 | 0.9101 | 1.00 | 11/11 |
| 24 | torch | 10 | 0 | 70.6884 | 88.8768 | 97.7415 | 0.0061 | 0.1687 | 0.0136 | 0.9408 | 0.0149 | 0.9524 | 1.00 | – |
| 24 | cpp-cuda | 10 | 0 | 70.2536 | 88.6449 | 97.6848 | 0.0061 | 0.1684 | 0.0136 | 0.9400 | 0.0151 | 0.9511 | 1.00 | 10/10 |
| 24 | cpp-vulkan | 10 | 0 | 70.2174 | 88.6812 | 97.6848 | 0.0061 | 0.1686 | 0.0137 | 0.9400 | 0.0151 | 0.9508 | 1.00 | 10/10 |
| 32 | torch | 6 | 0 | 77.8226 | 92.3858 | 98.5764 | 0.0047 | 0.1708 | 0.0158 | 0.9181 | 0.0174 | 0.9288 | 1.00 | – |
| 32 | cpp-cuda | 6 | 0 | 77.7218 | 92.2849 | 98.5585 | 0.0047 | 0.1680 | 0.0158 | 0.9180 | 0.0174 | 0.9289 | 1.00 | 6/6 |
| 32 | cpp-vulkan | 6 | 0 | 77.7218 | 92.3454 | 98.5697 | 0.0047 | 0.1680 | 0.0158 | 0.9181 | 0.0175 | 0.9291 | 1.00 | 6/6 |

Provenance: per-set metrics and K_stop live in the companion JSON (`.json`). The source data is the official MapAnything benchmarking HuggingFace dataset (`facebook/map-anything-benchmarking`), WAI format, processed with the upstream dataset pipeline for this dataset; the paper's exact view-selection algorithm and the WAI benchmark releases for the other 20 TDX datasets are not published, so individual image sets and the 23-dataset aggregate cannot be reproduced from this repo alone. Every arm receives the exact same paired frames for each set.

Run provenance: 2026-12-16T11:17:04+00:00; git HEAD `b64d4a073432` (dirty=True repo, ggml=True); C++ cpp-cuda=`loopmap-cli` sha256 `d29bef95d7c7`, cpp-vulkan=`loopmap-cli` sha256 `16cf32fc0177`; GGUF `loopmap-f16.gguf` sha256 `952a30a1f5ad`; env overrides: none; control arms: cuda_me_fa_f32acc=True, vk_me_fa_acc32=True.

Skipped view counts (paper rule): 128 (no scene has enough frames), 48 (fewer than min-scene-fraction of scenes), 64 (fewer than min-scene-fraction of scenes), 96 (no scene has enough frames)
