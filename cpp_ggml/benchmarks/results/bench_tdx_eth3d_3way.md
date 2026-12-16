> **INVALID — DO NOT QUOTE THE cpp ARM AT 16 / 24 / 32 VIEWS.**
>
> Every cpp set at those view counts was scored `WORST` because the harness,
> not the C++ implementation, failed. Two separate causes, both found on
> 2026-12-14:
>
> 1. **Harness OOM (16 views).** The torch arm ran first in the same process
>    and its activations plus the caching allocator's reserved blocks pushed
>    the cpp CLI's decode-graph `cudaMalloc` over the card. The CLI exited
>    non-zero, the harness caught it and recorded the worst-case score, so a
>    resource failure read as 0.0 accuracy. Fixed in `bench_tdx_eth3d.py`
>    (`del preds` + `torch.cuda.empty_cache()` before the cpp arm); 16 views
>    now runs with 0 failures.
> 2. **The plain cpp schedule does not fit a 24 GB card (24 / 32 views).**
>    Measured plain-schedule requirement: 17.4 GB at 24 views and **30.6 GB**
>    at 32 views, against 24 GB of VRAM. There is no plain cpp arm at those
>    counts at all. `bench_tdx_eth3d.py` now runs the chunked memory-efficient
>    schedule on **both** arms at those view counts (`--me-views`, default
>    `24,32`).
>
> Control: running the cpp arm alone at 16 views gives **0 failures** and
> `pose_auc_1` 93.75. The cpp numbers below at 2 / 4 / 8 views are unaffected
> and remain valid. A re-run is required before any 16+ view number is used.

# LoopMap — TDX-style ETH3D multi-view benchmark

view counts [2, 4, 8, 16, 24, 32], 2 sets per (scene, count) pair, 512x336, seed 777, official MapAnything random-walk covisibility sampling.

Aggregation follows the paper: sets are averaged inside a view count, then the view counts are averaged with equal weight.

| metric | torch | cpp | colmap |
|---|---|---|---|
| pose_auc_1 | 82.3219 | 34.7451 | 25.0879 |
| pose_auc_5 | 92.8542 | 44.4643 | 27.8573 |
| pose_auc_30 | 98.5275 | 48.8594 | 29.3457 |
| pose_ate_rmse | 0.0033 | 0.0041 | 0.0851 |
| ray_dirs_err_deg | 0.1867 | 90.1137 | 180.0000 |
| depth_abs_rel | 0.0111 | 0.0137 | – |
| depth_inlier_thres_103 | 0.9343 | 0.4476 | 0.0000 |
| pointmaps_abs_rel | 0.0133 | 0.0165 | – |
| pointmaps_inlier_thres_103 | 0.9476 | 0.4610 | 0.0000 |

## Published ETH3D rows (arXiv:2612.10865, Tab. 34) — NOT the same protocol

The paper's ETH3D rows use 924 image sets of 2-32 views; the composition is reproduced here (66 scene x count pairs x 14 sets = 924) but the paper's view-selection algorithm is not published, so the individual image sets may differ. Read these as context, not as a reproduction target.

| method | pose_auc_1 | pose_auc_5 | pose_auc_30 | pose_ate_rmse | ray_dirs_err_deg | depth_abs_rel | depth_inlier_thres_103 | pointmaps_abs_rel | pointmaps_inlier_thres_103 |
|---|---|---|---|---|---|---|---|---|---|
| COLMAP | 17.3 | 47.5 | 80.0 | 2.74 | 5.23 | – | – | – | – |
| COLMAP (full res.) | 21.4 | 53.4 | 82.8 | 2.64 | 4.97 | – | – | – | – |
| GLOMAP | 22.1 | 57.1 | 86.3 | 1.35 | 2.71 | – | – | – | – |
| VGGT-Omega | 24.7 | 82.0 | 97.0 | 0.35 | 0.49 | 1.3 | 94.0 | 1.7 | 91.6 |
| LoopMap (adaptive) | 63.5 | 91.5 | 98.5 | 0.15 | 0.17 | 1.0 | 94.4 | 1.2 | 93.9 |

## Per view count

| views | scenes | sets | arm | pose_auc_1 | pose_auc_5 | pose_auc_30 | pose_ate_rmse | ray_dirs_err_deg | depth_abs_rel | depth_inlier_thres_103 | pointmaps_abs_rel | pointmaps_inlier_thres_103 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 13 | 26 | torch | 50.0000 | 77.6923 | 95.1282 | 0.0055 | 0.3356 | 0.0214 | 0.7979 | 0.0244 | 0.8549 |
| 2 | 13 | 26 | cpp | 34.6154 | 76.9231 | 95.1282 | 0.0053 | 0.3290 | 0.0210 | 0.8050 | 0.0240 | 0.8599 |
| 2 | 13 | 26 | colmap | 0.0000 | 0.0000 | 0.0000 | – | 180.0000 | inf | 0.0000 | inf | 0.0000 |
| 4 | 13 | 26 | torch | 83.9744 | 93.3333 | 98.7607 | 0.0042 | 0.1914 | 0.0116 | 0.9206 | 0.0152 | 0.9366 |
| 4 | 13 | 26 | cpp | 83.3333 | 93.4615 | 98.7607 | 0.0042 | 0.1903 | 0.0116 | 0.9193 | 0.0150 | 0.9392 |
| 4 | 13 | 26 | colmap | 25.6410 | 29.4872 | 32.3291 | 0.1017 | 180.0000 | inf | 0.0000 | inf | 0.0000 |
| 8 | 13 | 26 | torch | 90.3846 | 96.2363 | 99.2216 | 0.0027 | 0.1638 | 0.0084 | 0.9624 | 0.0107 | 0.9665 |
| 8 | 13 | 26 | cpp | 90.5220 | 96.4011 | 99.2674 | 0.0027 | 0.1626 | 0.0084 | 0.9616 | 0.0106 | 0.9667 |
| 8 | 13 | 26 | colmap | 35.7143 | 38.3242 | 39.6245 | 0.0724 | 180.0000 | inf | 0.0000 | inf | 0.0000 |
| 16 | 11 | 22 | torch | 89.2803 | 96.4621 | 99.3144 | 0.0026 | 0.1481 | 0.0077 | 0.9743 | 0.0097 | 0.9739 |
| 16 | 11 | 22 | cpp | 0.0000 | 0.0000 | 0.0000 | – | 180.0000 | inf | 0.0000 | inf | 0.0000 |
| 16 | 11 | 22 | colmap | 29.3182 | 33.3333 | 35.3460 | 0.0712 | 180.0000 | inf | 0.0000 | inf | 0.0000 |
| 24 | 10 | 20 | torch | 88.1884 | 95.7500 | 99.1751 | 0.0029 | 0.1502 | 0.0083 | 0.9748 | 0.0097 | 0.9761 |
| 24 | 10 | 20 | cpp | 0.0000 | 0.0000 | 0.0000 | – | 180.0000 | inf | 0.0000 | inf | 0.0000 |
| 24 | 10 | 20 | colmap | 32.0652 | 36.5399 | 38.8466 | 0.0701 | 180.0000 | inf | 0.0000 | inf | 0.0000 |
| 32 | 6 | 12 | torch | 92.1035 | 97.6512 | 99.5649 | 0.0022 | 0.1312 | 0.0091 | 0.9761 | 0.0102 | 0.9774 |
| 32 | 6 | 12 | cpp | 0.0000 | 0.0000 | 0.0000 | – | 180.0000 | inf | 0.0000 | inf | 0.0000 |
| 32 | 6 | 12 | colmap | 27.7890 | 29.4590 | 29.9278 | 0.1099 | – | – | – | – | – |
