# M2 — learned spectral correction (fast RCWA → MEEP)

- dataset: 1248 samples, 13 geometries (11 train / 2 val, split by geometry)
- features (19): period, amplitude, base, mean_scale, std_scale, min_scale, n_missing, missing_index, wl, inv_wl, wl_over_period, amp_over_period, base_over_period, rcwa_R, rcwa_T, rcwa_A, sin_theta, cos_theta, pol_p
- model: MLP hidden=128, depth=4, residual on (R, T)
- trained 800 epochs, lr=0.001, wd=0.001

## Validation metrics (mean ± std over held-out geometries)

| channel | raw RCWA | corrected | improvement |
|---|---:|---:|---:|
| RMSE R | 0.0367 ± 0.0065 | 0.0111 ± 0.0013 | +69.8% |
| RMSE T | 0.0401 ± 0.0066 | 0.0137 ± 0.0010 | +65.9% |
| RMSE A | 0.0366 ± 0.0006 | 0.0091 ± 0.0015 | +75.2% |

## Pooled validation RMSE

| channel | raw RCWA | corrected |
|---|---:|---:|
| R | 0.0372 | 0.0111 |
| T | 0.0406 | 0.0137 |
| A | 0.0367 | 0.0092 |

## Per-geometry RMSE(A)

| spec | raw | corrected |
|---:|---:|---:|
| 002 | 0.0361 | 0.0076 |
| 015 | 0.0372 | 0.0106 |
