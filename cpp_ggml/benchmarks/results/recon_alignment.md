# Reconstruction alignment: official pytorch-cuda vs the C++ CLI

ETH3D WAI, 13 scene(s), 6 views per scene at 512x336, top-covisibility windows. C++ arms on the fast profile; torch on `LoopMap.forward`'s own bf16 autocast. Depth and cloud metrics are scale-aligned with the repo's avg_dis protocol and scored against the scene's ground truth; the `*_vs_torch` rows are the direct arm-vs-arm agreement.

| metric | torch | cpp-f16-cuda | cpp-q8_0-cuda | cpp-f16-vulkan | cpp-q8_0-vulkan |
|--------|--------|--------|--------|--------|--------|
| AbsRel | 0.008359 | 0.008385 | 0.008312 | 0.008432 | 0.008391 |
| SqRel | 0.008075 | 0.008233 | 0.008043 | 0.008304 | 0.008135 |
| RMSE | 0.040484 | 0.040959 | 0.040504 | 0.041076 | 0.040627 |
| RMSE-log | 0.021836 | 0.021861 | 0.021894 | 0.021901 | 0.021924 |
| d1 | 0.998184 | 0.998184 | 0.998187 | 0.998194 | 0.998182 |
| d2 | 0.999086 | 0.999096 | 0.999083 | 0.999095 | 0.999078 |
| d3 | 0.999563 | 0.999569 | 0.999563 | 0.999564 | 0.999563 |
| accuracy | 0.005481 | 0.005497 | 0.005462 | 0.005478 | 0.005461 |
| completeness | 0.150480 | 0.151687 | 0.151187 | 0.151802 | 0.151389 |
| chamfer | 0.077981 | 0.078592 | 0.078324 | 0.078640 | 0.078425 |
| fscore | 0.919082 | 0.918800 | 0.918862 | 0.919330 | 0.919177 |
| depth_absrel_vs_torch | - | 0.000766 | 0.000847 | 0.000821 | 0.000806 |
| depth_rmse_vs_torch | - | 0.004231 | 0.003733 | 0.004167 | 0.003597 |
| cloud_accuracy_vs_torch | - | 0.002740 | 0.002781 | 0.002785 | 0.002767 |
| cloud_completeness_vs_torch | - | 0.115679 | 0.115468 | 0.115763 | 0.115464 |
| cloud_chamfer_vs_torch | - | 0.059209 | 0.059125 | 0.059274 | 0.059115 |
| rot_deg | - | 0.026589 | 0.082431 | 0.023210 | 0.081726 |
| trans_m | - | 0.001057 | 0.002101 | 0.001027 | 0.002097 |

| arm | K_stop equal (scenes) | of |
|---|---|---|
| cpp-f16-cuda | 12 | 13 |
| cpp-q8_0-cuda | 10 | 13 |
| cpp-f16-vulkan | 12 | 13 |
| cpp-q8_0-vulkan | 11 | 13 |

Worst arm-vs-torch agreement over the 13 scene(s): depth AbsRel 8.47e-04, cloud chamfer 5.93e-02, rotation 0.0824 deg, translation 2.10e-03 m (in the scene's own scale).

Per-scene numbers: `recon_alignment.json`. Viewer site: `benchmarks/recon_site`.

