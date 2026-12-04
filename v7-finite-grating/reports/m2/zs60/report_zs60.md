# M2 — learned spectral correction (fast RCWA → MEEP)

- dataset: 512 samples, 8 geometries (6 train / 2 val, split by geometry)
- features (19): period, amplitude, base, mean_scale, std_scale, min_scale, n_missing, missing_index, wl, inv_wl, wl_over_period, amp_over_period, base_over_period, rcwa_R, rcwa_T, rcwa_A, sin_theta, cos_theta, pol_p
- model: MLP hidden=128, depth=4, residual on (R, T)
- trained 800 epochs, lr=0.001, wd=0.001

## Validation metrics (mean ± std over held-out geometries)

| channel | raw RCWA | corrected | improvement |
|---|---:|---:|---:|
| RMSE R | 0.0312 ± 0.0022 | 0.0137 ± 0.0070 | +56.3% |
| RMSE T | 0.0361 ± 0.0132 | 0.0122 ± 0.0070 | +66.1% |
| RMSE A | 0.0568 ± 0.0191 | 0.0068 ± 0.0031 | +87.9% |

## Pooled validation RMSE

| channel | raw RCWA | corrected |
|---|---:|---:|
| R | 0.0313 | 0.0153 |
| T | 0.0385 | 0.0141 |
| A | 0.0599 | 0.0075 |

## Per-geometry RMSE(A)

| spec | raw | corrected |
|---:|---:|---:|
| 003 | 0.0376 | 0.0038 |
| 022 | 0.0759 | 0.0099 |
