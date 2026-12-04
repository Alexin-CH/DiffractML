# M2 — learned spectral correction (fast RCWA → MEEP)

- dataset: 768 samples, 8 geometries (6 train / 2 val, split by geometry)
- features (19): period, amplitude, base, mean_scale, std_scale, min_scale, n_missing, missing_index, wl, inv_wl, wl_over_period, amp_over_period, base_over_period, rcwa_R, rcwa_T, rcwa_A, sin_theta, cos_theta, pol_p
- model: MLP hidden=128, depth=4, residual on (R, T)
- trained 800 epochs, lr=0.001, wd=0.001

## Validation metrics (mean ± std over held-out geometries)

| channel | raw RCWA | corrected | improvement |
|---|---:|---:|---:|
| RMSE R | 0.0394 ± 0.0012 | 0.0129 ± 0.0061 | +67.2% |
| RMSE T | 0.0430 ± 0.0021 | 0.0149 ± 0.0082 | +65.4% |
| RMSE A | 0.0524 ± 0.0155 | 0.0089 ± 0.0049 | +83.1% |

## Pooled validation RMSE

| channel | raw RCWA | corrected |
|---|---:|---:|
| R | 0.0394 | 0.0143 |
| T | 0.0430 | 0.0170 |
| A | 0.0546 | 0.0101 |

## Per-geometry RMSE(A)

| spec | raw | corrected |
|---:|---:|---:|
| 003 | 0.0369 | 0.0040 |
| 022 | 0.0679 | 0.0138 |
