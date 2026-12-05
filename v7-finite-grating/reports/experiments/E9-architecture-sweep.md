# E9 — architecture sweep, interpolation, and the data ceiling

Question: is the learned correction limited by its architecture (activations,
layer types, attention) or by the data? Answer: the data, decisively.

## Protocol

Everything is compared under one protocol, so the architecture is the only
variable:

- splits are **by geometry** — no structure is in both train and test;
- the held-out geometry is **never** used for early stopping; an inner training
  geometry is reserved for that and rotates per fold;
- certification is **leave-one-geometry-out × 3–5 seeds**, reported as the
  pooled RMSE(A) across folds with its fold-to-fold std;
- one interface for all models: `(B, T, F)` set tensor (set × wavelength ×
  feature) plus a `(B, 3)` illumination vector, one loss, one metric.

The last point matters: point MLPs, FiLM MLPs, 1-D convolutions along λ and a
transformer all consume the same tensor, so no model gets a bespoke advantage
from the harness.

## The screen is not a ranking

Eighteen hand-written configs on the fixed 6/2 split (one seed, ~10 s each):

| config | screen A | certified LOO A |
|---|---:|---:|
| `attn_d48_l3` | **0.0101** (best) | 0.0157 (13th) |
| `mlp_gelu` | 0.0103 | 0.0124 (2nd) |
| `mlp_relu` | 0.0109 | **0.0119** (best) |
| `mlp_tanh` | 0.0124 | 0.0145 |
| `cnn_silu` | 0.0210 (worst) | 0.0147 |

The screens's winner is mid-pack once certified, and its loser is average. With
two held-out geometries a single split is not a measurement. Every number in
this report is LOO.

## Architecture does not matter at this data size

Certified LOO × 3 across the hand-written set spans 0.0119 (`mlp_relu`) to
0.0178 (`mlp_tanh_w256`), with a fold-to-fold std of ≈ 0.005 *inside* each
config.

A random search over 367 (local) and 638 (remote) distinct architectures —
family × width/depth × activation × kernel/layers, evaluated independently on
the two machines — gives the same result:

| | A |
|---|---:|
| best of 367 (local) | 0.0107 |
| best of 638 (remote) | 0.0113 |
| 10th best | 0.0121 |
| median | 0.0148 |
| mean fold-to-fold std within a config | **0.0059** |

The best-to-median spread (0.0041) is **smaller than the noise of one config**
(0.0059). The two searches independently selected the *same* winner
(`cnn`, tanh, hidden 128, 3 conv layers, kernel 5), and certifying the top ten
of each with 5 seeds collapses them to 0.0113 ± 0.0045 … 0.0130 ± 0.0059.

Family medians: film 0.0144, cnn 0.0147, mlp 0.0150, attn 0.0161. Activation
medians: mish 0.0142, tanh 0.0143, relu 0.0146, sin 0.0151, gelu 0.0151,
silu 0.0155. **Tanh is not better than the ReLU family**, and attention buys
nothing at 768 samples, contrary to what a smoothness argument would predict.

## Wavelength interpolation is free, angle interpolation works

Trained on odd wavelengths, tested on even (2 % in λ):

| model | all λ | λ hold-out |
|---|---:|---:|
| cnn tanh 128/3/5 | 0.0106 | 0.0121 |
| cnn silu 96/4/3 | 0.0141 | **0.0124** |
| film relu 256/6 | 0.0111 | **0.0108** |

Several models are *better* on held-out wavelengths: training on eight λ acts
as augmentation. The residual is smooth in λ, so nothing about the architecture
was blocking spectral interpolation.

Angle interpolation — trained on 0° and 60°, tested on 30°:

| model | all angles | 0+60 → 30 |
|---|---:|---:|
| cnn tanh 128/3/5 | 0.0107 | 0.0211 |
| **cnn silu 96/4/3** | 0.0141 | **0.0150** |
| film tanh 192/6 | 0.0122 | 0.0184 |
| film relu 256/6 | 0.0111 | 0.0160 |

Interpolation across 30° costs between 6 % and 97 % depending on the model, and
the *nominally second-best* model is the one that interpolates
(`cnn silu 96/4/3`): 0.0150 at an unseen angle against 0.0141 with the angle in
training. The best-in-distribution model (`cnn tanh 128/3/5`) degrades 2× there.

So the architecture choice does have one consequence — not average accuracy,
which is saturated, but **how gracefully the correction handles an unseen
illumination**. That is the only argument in this dataset for preferring a
convolution over an MLP.

## The learning curve is still falling

Fixed test geometries (3 and 22), 5 draws × 3 seeds per point:

| train geometries | MLP (ReLU) | 1-D CNN |
|---:|---:|---:|
| 1 | 0.271 ± 0.214 | **0.054 ± 0.008** |
| 2 | 0.161 ± 0.180 | 0.037 ± 0.010 |
| 3 | 0.092 ± 0.138 | 0.031 ± 0.014 |
| 4 | 0.022 ± 0.019 | 0.021 ± 0.010 |
| 6 | 0.0099 ± 0.0010 | 0.0123 ± 0.0017 |

A factor 2 between N = 4 and N = 6. The CNN is 5× better at N = 1 and the two
converge by N = 6: the spectral bias is a **data-efficiency** device, not an
accuracy one. Since the curve has not flattened, more geometries are the lever,
and the next step is four more (≈ 2 days each on the remote).

## Conclusion

- Architecture is saturated at 8 geometries: 367 + 638 sampled configs, a
  best-to-median gap below the noise floor, and no activation or layer type
  that survives certification.
- The two things that do move the needle are the amount of data and, for unseen
  incidence angles, a convolutional spectral prior.
- Use `mlp_relu` or `cnn silu 96/4/3` as the production model; the latter if
  the model must be applied at angles it was not trained on.

## Reproduce

```bash
python scripts/run_sweep.py --task loo --configs all --seeds 3
python scripts/run_sweep.py --task screen --configs all
python scripts/run_sweep.py --task search --random 1500 --budget-min 540 \
    --seeds 3 --out reports/m2/sweep/search_remote.json
python scripts/run_sweep.py --task top --from-json reports/m2/sweep/search_local.json \
    --top 10 --seeds 5
python scripts/run_sweep.py --task interp --mode angle \
    --from-json reports/m2/sweep/top_local.json --top 5 --seeds 5
python scripts/run_sweep.py --task curve --configs mlp_relu,cnn_tanh_wide
```

Artifacts: `reports/m2/sweep/{screen,loo,curve,interp_*,search_*,top_*}.json`.

## Caveats

- Selecting the best of ~1000 draws on 8 folds is itself a selection problem.
  The top ten of both searches collapse to the same range, which is the
  reassuring outcome, but no config is significantly better than the baseline.
- The angle-interpolation test has a single held-out angle and 64 test samples;
  its ±0.003–0.006 is real. A 15°/45° grid would settle it.
