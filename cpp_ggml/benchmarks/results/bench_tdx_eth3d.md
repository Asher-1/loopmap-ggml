# LoopMap — TDX-style ETH3D multi-view benchmark

> **The 32-view `cpp` row below is INVALID — do not quote it.**
>
> One of the 84 sets at 32 views died with a `cudaMalloc` OOM during the
> memory-efficient graph reserve (the torch arm had just run in the same
> process). The harness then scored that resource failure as the worst
> possible accuracy, which is what produces `ray_dirs_err_deg` 2.2743 and
> `depth_abs_rel` / `pointmaps_abs_rel` `inf` in that row, and it drags the
> aggregate `cpp` column down with it (`ray_dirs_err_deg` 0.5945 against
> torch 0.2379 — the whole gap is this one sample: (83 x 0.1323 + 180) / 84 =
> 2.274).
>
> Every other row in this file has zero failures and is valid as measured.
> The 32-view cpp row was re-run on the fixed harness (cpp arm first, failures
> counted instead of scored) and the merged table is
> `bench_tdx_eth3d_merged.md`.

view counts [2, 4, 8, 16, 24, 32], 14 sets per (scene, count) pair, 512x336, seed 777, official MapAnything random-walk covisibility sampling.

Aggregation follows the paper: sets are averaged inside a view count, then the view counts are averaged with equal weight.

| metric | torch | cpp |
|---|---|---|
| pose_auc_1 | 82.3887 | 82.0392 |
| pose_auc_5 | 94.1194 | 93.9489 |
| pose_auc_30 | 98.7904 | 98.5944 |
| pose_ate_rmse | 0.0042 | 0.0042 |
| ray_dirs_err_deg | 0.2379 | 0.5945 |
| depth_abs_rel | 0.0123 | 0.0123 |
| depth_inlier_thres_103 | 0.9298 | 0.9281 |
| pointmaps_abs_rel | 0.0159 | 0.0158 |
| pointmaps_inlier_thres_103 | 0.9385 | 0.9371 |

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

View counts [24, 32] run the chunked memory-efficient schedule on BOTH arms (marked `arm*`): the plain cpp schedule needs 17.4 GB at 24 views and 30.6 GB at 32 views, which does not fit a 24 GB card, so those counts have no plain cpp arm. torch runs the same schedule there, otherwise the comparison would be between schedules rather than between implementations. The cpp memory-efficient path does not use the fused qkv GEMM (it computes only the q or the k/v it needs per phase), so it is not bit-identical to the plain path; the difference is f32 summation-order scale under the parity profile and larger under the fp16-accumulating fast profile.

| views | scenes | sets | arm | pose_auc_1 | pose_auc_5 | pose_auc_30 | pose_ate_rmse | ray_dirs_err_deg | depth_abs_rel | depth_inlier_thres_103 | pointmaps_abs_rel | pointmaps_inlier_thres_103 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 13 | 182 | torch | 56.5934 | 86.7033 | 97.0879 | 0.0100 | 0.5903 | 0.0242 | 0.7952 | 0.0320 | 0.8304 |
| 2 | 13 | 182 | cpp | 54.9451 | 86.7033 | 97.0879 | 0.0100 | 0.5892 | 0.0241 | 0.7975 | 0.0318 | 0.8327 |
| 4 | 13 | 182 | torch | 79.5788 | 92.2894 | 98.4035 | 0.0045 | 0.2398 | 0.0136 | 0.9092 | 0.0177 | 0.9214 |
| 4 | 13 | 182 | cpp | 80.2198 | 92.3993 | 98.4127 | 0.0046 | 0.2374 | 0.0136 | 0.9087 | 0.0177 | 0.9217 |
| 8 | 13 | 182 | torch | 88.3046 | 95.8242 | 99.1732 | 0.0034 | 0.1706 | 0.0101 | 0.9516 | 0.0138 | 0.9540 |
| 8 | 13 | 182 | cpp | 88.5793 | 95.9027 | 99.1817 | 0.0033 | 0.1707 | 0.0101 | 0.9511 | 0.0136 | 0.9544 |
| 16 | 11 | 154 | torch | 89.2262 | 96.2251 | 99.2751 | 0.0027 | 0.1473 | 0.0085 | 0.9734 | 0.0110 | 0.9721 |
| 16 | 11 | 154 | cpp | 89.0043 | 96.1742 | 99.2619 | 0.0027 | 0.1474 | 0.0084 | 0.9733 | 0.0110 | 0.9721 |
| 24 | 10 | 140 | torch* | 88.1781 | 95.9798 | 99.2396 | 0.0026 | 0.1470 | 0.0080 | 0.9767 | 0.0100 | 0.9779 |
| 24 | 10 | 140 | cpp* | 88.2376 | 95.9881 | 99.2435 | 0.0026 | 0.1476 | 0.0080 | 0.9767 | 0.0101 | 0.9779 |
| 32 | 6 | 84 | torch* | 92.4515 | 97.6949 | 99.5628 | 0.0023 | 0.1323 | 0.0096 | 0.9725 | 0.0107 | 0.9751 |
| 32 | 6 | 84 | cpp* | 91.2490 | 96.5260 | 98.3789 | 0.0023 | 2.2743 | inf | 0.9611 | inf | 0.9636 |
