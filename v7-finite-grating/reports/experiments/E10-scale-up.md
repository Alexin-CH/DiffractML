# E10 — scale-up to 13 geometries: the data lever is exhausted

The E9 learning curve was still falling 2× between N = 4 and N = 6, so five more
geometries were generated. They bought ~12 % and the curve is flat from N ≈ 6–8.
That reverses the E9 recommendation, and the reason is worth recording.

## Campaign

Specs 2, 7, 11, 17, 20 at 0°/30°/60° × s/p — 30 references, res 140, plus two
bare controls in a wider 60° cell (`sx = 15.21`, needed for spec 17's 8.21 µm
aperture). 30/30 completed, no failures, union archive 78 references.

The new data is the same quality as the old: raw RCWA-vs-MEEP RMSE(A) 0.045 on
the five new geometries against 0.049 on the eight old ones, and the wider cell
does not degrade the 60° subset (0.036 s / 0.047 p).

The gate needed re-thinking on the way (see E7): the lossless `R+T` identity in
the wide cell sits at 0.9 % raw / 1.8 % corrected for s and 6.3 % raw / 1.3 %
corrected for p. The bare-control correction trades R against T rather than
scaling both, so 1 % was below the measurable floor; the tolerance is now 2 %.

## Dataset and single-split result

`dataset_v3.npz`: 1248 samples, 13 geometries, 0°/30°/60° × s/p.

Trained on 11 geometries, validated on 2 (specs 2 and 15 — one of them from the
new campaign):

| channel | raw | corrected | per-geometry corrected |
|---|---:|---:|---|
| RMSE R | 0.0367 ± 0.0065 | 0.0111 ± 0.0013 | |
| RMSE T | 0.0401 ± 0.0066 | 0.0137 ± 0.0010 | |
| RMSE A | 0.0366 ± 0.0006 | **0.0091 ± 0.0015** | spec 2: 0.0076, spec 15: 0.0106 |

The correction generalises to a geometry that did not exist when the method was
written, at 0.0076 — but a two-geometry split is a lucky or unlucky draw, so the
number below is the one to quote.

## Certified, leave-one-geometry-out on 13 folds

| model | A (mean ± std) | R | T |
|---|---:|---:|---:|
| `cnn_top` (cnn, tanh 128/3/5) | **0.0115 ± 0.0047** | 0.0108 | 0.0158 |
| `film_tanh` | 0.0121 ± 0.0045 | 0.0129 | 0.0169 |
| `mlp_relu` | 0.0138 ± 0.0065 | 0.0137 | 0.0199 |
| `cnn_best` (cnn, silu 96/4/3) | 0.0146 ± 0.0072 | 0.0146 | 0.0214 |

Adding five geometries did not improve the per-fold error (8-geometry LOO was
0.0113–0.0131): the extra folds are simply different, and the mean over a more
diverse set is not comparable to the mean over a narrow one. The curve below is
the comparable measurement.

## The learning curve flattens

Fixed test geometries (3 and 22), 5 draws × 3 seeds:

| train geometries | MLP (ReLU) | CNN (`cnn_top`) |
|---:|---:|---:|
| 1 | 0.316 ± 0.255 | 0.050 ± 0.012 |
| 2 | 0.115 ± 0.108 | 0.038 ± 0.007 |
| 3 | 0.161 ± 0.217 | 0.028 ± 0.008 |
| 4 | 0.030 ± 0.012 | 0.024 ± 0.008 |
| 6 | 0.0132 ± 0.0043 | 0.0133 ± 0.0036 |
| 8 | 0.0132 ± 0.0034 | 0.0131 ± 0.0036 |
| 10 | 0.0117 ± 0.0041 | 0.0108 ± 0.0017 |

Flat from 6 to 8 and ~12 % better at 10. The E9 curve looked steep because the
pool held only six candidates, so the N = 4 and N = 6 points were specific
draws; with eleven candidates the same measurement flattens. The non-monotone
N = 2 → 3 step is draw noise at tiny N (the std exceeds the mean).

**Conclusion: more geometries are not the lever.** At ~7 days of compute for
five structures, the return is a ~12 % reduction in an error that is now
dominated by the reference itself: a ±2 % instrument bias at 60° and a 1–2 %
energy non-conservation in the RCWA layer solve.

## What did survive the scale-up

The angle-interpolation advantage does, and it strengthens. Trained on 0° + 60°,
tested on 30° (geometry-disjoint, 5 seeds):

| model | all angles | 0+60 → 30 |
|---|---:|---:|
| `cnn_top` | 0.0099 | 0.0167 |
| **`cnn_best`** | 0.0104 | **0.0139** |
| `mlp_relu` | 0.0108 | 0.0245 |
| `film_tanh` | 0.0110 | 0.0265 |

The E9 result (0.0150 vs 0.0230) reproduces at 0.0139 vs 0.0245 with five more
structures: a convolutional spectral prior is worth ~40 % when the illumination
angle is unseen, and costs nothing when it is seen (`cnn_top` is also the
best-in-distribution model here at 0.0099).

## Recommendation

- Ship `cnn_top` if angles are always in training; ship `cnn_best` if the model
  must be applied at unseen angles.
- Stop generating geometries. If the ~1 % absorption floor needs to come down,
  the levers are the reference, not the dataset: a 2×2 instrument model for
  oblique cells instead of a per-channel ratio, and a solver that conserves
  energy for lossless high-contrast structures.
- If angular coverage matters, 15°/45° references (~8 days) are a better spend
  than more geometries, because the interpolation result is the one that still
  has headroom.

## Reproduce

```bash
bash reports/m2/start_scale.sh                       # campaign (remote, meep-v7)
python scripts/run_sweep.py --task loo --data reports/m2/dataset_v3.npz \
    --configs mlp_relu,cnn_best,cnn_top,film_tanh --seeds 3
python scripts/run_sweep.py --task curve --data reports/m2/dataset_v3.npz \
    --configs mlp_relu,cnn_top --draws 5 --seeds 3
python scripts/run_sweep.py --task interp --mode angle \
    --data reports/m2/dataset_v3.npz --configs mlp_relu,cnn_best,cnn_top,film_tanh \
    --seeds 5
```

Artifacts: `reports/m2/{data140_scale,data140_v3,dataset_v3.npz,v3}`,
`reports/m2/sweep/{loo_v3,curve_v3,interp_angle_v3}.json`.
