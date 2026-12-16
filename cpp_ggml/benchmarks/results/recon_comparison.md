# loopmap reconstruction comparison — scene `courtyard`, window [5, 0], 512x336

depth = z-depth, scale-aligned to the GT avg_dis factor (repo protocol); pose diff = cpp vs torch (mean over views, view-0 frame).

| metric | torch | cpp |
|--------|--------|--------|
| AbsRel | 0.007278 | 0.007247 |
| SqRel | 0.000310 | 0.000310 |
| RMSE | 0.015231 | 0.015244 |
| RMSE-log | 0.017184 | 0.017217 |
| d1 | 0.999241 | 0.999256 |
| accuracy | 0.004932 | 0.004905 |
| completeness | 0.011548 | 0.011443 |
| chamfer | 0.008240 | 0.008174 |
| fscore | 0.983082 | 0.982983 |
| rot_deg | nan | 0.023621 |
| trans_m | nan | 0.000333 |
