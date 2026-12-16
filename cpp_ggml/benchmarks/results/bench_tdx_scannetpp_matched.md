# LoopMap — TDX-style scannetppv2 multi-view benchmark

Dataset: `scannetppv2` (95b9971d01), dense GT, resolution 512x336, official MapAnything random-walk covisibility sampling (seed 777, covisibility_thres 0.25, transform imgnorm); dataset pipeline `scannetppv2` (upstream ScanNetPPWAI semantics (rendered_depth, nan_to_num)).

View counts 2,4,8,16,24,32, 1 set(s) per (scene, count) pair; paper view-count rule: >= 0.333333 of scenes must have enough frames. Aggregation follows the paper: sets are averaged inside a view count, then the view counts are averaged with equal weight.

Arms: torch = `LoopMap.forward` (bf16 autocast, matmul TF32 off, default adaptive stopping); C++ = `loopmap-cli` on the identical frames, profile = fast (--no-f32-accuracy)
tier = `loopmap-f16.gguf`, stopping = default (cutoff 0.2, patience 1, max 32 passes), memory-efficient = view counts [16, 24, 32, 48, 64, 96, 128] (chunk_tokens 8192, host_offload_above_patches 65536; both arms switch schedule together).

## Aggregate (paper-style, equal weight per view count)

| metric | torch | cpp-cuda | cpp-vulkan | \|cpp-cuda − torch\| | \|cpp-vulkan − torch\| |
|---|---|---|---|---|---|
| pose_auc_1 | 90.4461 | 90.0633 | 90.0211 | 0.3828 | 0.4250 |
| pose_auc_5 | 95.1522 | 95.0286 | 95.1661 | 0.1236 | 0.0139 |
| pose_auc_30 | 99.0008 | 99.0717 | 99.0946 | 0.0709 | 0.0938 |
| pose_ate_rmse | 0.0027 | 0.0027 | 0.0027 | 0.0000 | 0.0000 |
| ray_dirs_err_deg | 0.1115 | 0.1107 | 0.1140 | 0.0009 | 0.0025 |
| depth_abs_rel | 0.0110 | 0.0110 | 0.0110 | 0.0001 | 0.0000 |
| depth_inlier_thres_103 | 0.9360 | 0.9349 | 0.9337 | 0.0011 | 0.0023 |
| pointmaps_abs_rel | 0.0150 | 0.0150 | 0.0151 | 0.0001 | 0.0001 |
| pointmaps_inlier_thres_103 | 0.9377 | 0.9369 | 0.9362 | 0.0009 | 0.0015 |

`metric_scale_abs_rel` is N/A on both sides: LoopMap has no metric-scale head. All seven continuous metrics and the three pose-AUC thresholds above are the paper's dense-geometry / pose metric set.

## K_stop (iteration count, pooled over all scored sets)

| arm | n | mean | median | min–max | equal to torch | diff histogram |
|---|---|---|---|---|---|---|
| torch | 6 | 11.500 | 5.0 | 4–32 | – | – |
| cpp-cuda | 6 | 11.333 | 5.0 | 4–32 | 5/6 | {"-1":1,"0":5} |
| cpp-vulkan | 6 | 11.333 | 5.0 | 4–32 | 5/6 | {"-1":1,"0":5} |

## Per view count

| views | arm | scored | failures | pose_auc_1 | pose_auc_5 | pose_auc_30 | pose_ate_rmse | ray_dirs_err_deg | depth_abs_rel | depth_inlier_thres_103 | pointmaps_abs_rel | pointmaps_inlier_thres_103 | K_stop mean | K_stop equal to torch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | torch | 1 | 0 | 100.0000 | 100.0000 | 100.0000 | 0.0044 | 0.2094 | 0.0198 | 0.8725 | 0.0197 | 0.9026 | 4.00 | – |
| 2 | cpp-cuda | 1 | 0 | 100.0000 | 100.0000 | 100.0000 | 0.0042 | 0.2041 | 0.0194 | 0.8729 | 0.0199 | 0.9050 | 4.00 | 1/1 |
| 2 | cpp-vulkan | 1 | 0 | 100.0000 | 100.0000 | 100.0000 | 0.0044 | 0.2224 | 0.0196 | 0.8695 | 0.0198 | 0.9051 | 4.00 | 1/1 |
| 4 | torch | 1 | 0 | 83.3333 | 83.3333 | 96.1111 | 0.0023 | 0.0895 | 0.0113 | 0.9286 | 0.0167 | 0.9344 | 4.00 | – |
| 4 | cpp-cuda | 1 | 0 | 83.3333 | 83.3333 | 96.6667 | 0.0023 | 0.0893 | 0.0115 | 0.9288 | 0.0170 | 0.9346 | 4.00 | 1/1 |
| 4 | cpp-vulkan | 1 | 0 | 83.3333 | 83.3333 | 96.6667 | 0.0023 | 0.0896 | 0.0114 | 0.9288 | 0.0169 | 0.9351 | 4.00 | 1/1 |
| 8 | torch | 1 | 0 | 85.7143 | 95.0000 | 99.1667 | 0.0029 | 0.0917 | 0.0104 | 0.9261 | 0.0153 | 0.9229 | 4.00 | – |
| 8 | cpp-cuda | 1 | 0 | 85.7143 | 95.0000 | 99.1667 | 0.0028 | 0.0949 | 0.0103 | 0.9218 | 0.0155 | 0.9179 | 4.00 | 1/1 |
| 8 | cpp-vulkan | 1 | 0 | 85.7143 | 95.7143 | 99.2857 | 0.0028 | 0.0925 | 0.0104 | 0.9221 | 0.0156 | 0.9167 | 4.00 | 1/1 |
| 16 | torch | 1 | 0 | 90.8333 | 97.8333 | 99.6389 | 0.0020 | 0.0936 | 0.0082 | 0.9540 | 0.0131 | 0.9493 | 6.00 | – |
| 16 | cpp-cuda | 1 | 0 | 90.8333 | 97.8333 | 99.6389 | 0.0020 | 0.0943 | 0.0083 | 0.9520 | 0.0129 | 0.9482 | 6.00 | 1/1 |
| 16 | cpp-vulkan | 1 | 0 | 91.6667 | 98.0000 | 99.6667 | 0.0020 | 0.0973 | 0.0084 | 0.9503 | 0.0129 | 0.9483 | 6.00 | 1/1 |
| 24 | torch | 1 | 0 | 91.6667 | 97.2464 | 99.5048 | 0.0024 | 0.0945 | 0.0085 | 0.9660 | 0.0121 | 0.9626 | 19.00 | – |
| 24 | cpp-cuda | 1 | 0 | 90.5797 | 97.0290 | 99.4686 | 0.0025 | 0.0916 | 0.0085 | 0.9654 | 0.0122 | 0.9610 | 18.00 | 0/1 |
| 24 | cpp-vulkan | 1 | 0 | 89.4928 | 96.8116 | 99.4324 | 0.0024 | 0.0913 | 0.0085 | 0.9650 | 0.0122 | 0.9610 | 18.00 | 0/1 |
| 32 | torch | 1 | 0 | 91.1290 | 97.5000 | 99.5833 | 0.0024 | 0.0904 | 0.0080 | 0.9689 | 0.0129 | 0.9545 | 32.00 | – |
| 32 | cpp-cuda | 1 | 0 | 89.9194 | 96.9758 | 99.4892 | 0.0027 | 0.0898 | 0.0080 | 0.9686 | 0.0127 | 0.9544 | 32.00 | 1/1 |
| 32 | cpp-vulkan | 1 | 0 | 89.9194 | 97.1371 | 99.5161 | 0.0025 | 0.0910 | 0.0080 | 0.9664 | 0.0129 | 0.9510 | 32.00 | 1/1 |

Provenance: per-set metrics and K_stop live in the companion JSON (`.json`). The source data is the official MapAnything benchmarking HuggingFace dataset (`facebook/map-anything-benchmarking`), WAI format, processed with the upstream dataset pipeline for this dataset; the paper's exact view-selection algorithm and the WAI benchmark releases for the other 20 TDX datasets are not published, so individual image sets and the 23-dataset aggregate cannot be reproduced from this repo alone. Every arm receives the exact same paired frames for each set.

Run provenance: 2026-12-16T10:27:19+00:00; git HEAD `b64d4a073432` (dirty=True repo, ggml=True); C++ cpp-cuda=`loopmap-cli` sha256 `d29bef95d7c7`, cpp-vulkan=`loopmap-cli` sha256 `16cf32fc0177`; GGUF `loopmap-f16.gguf` sha256 `952a30a1f5ad`; env overrides: none; control arms: cuda_me_fa_f32acc=True, vk_me_fa_acc32=True.
