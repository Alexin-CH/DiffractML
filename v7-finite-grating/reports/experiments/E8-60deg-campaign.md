# E8 — 60° campaign and the p-pol discrepancy

The v2 queue (E7) ran 25 Nov → 3 Dec: repair, p-pol study, lossless gate, bare
controls, 16 references at 60°, rebuild and retrain. Zero failures.

## What was regenerated

- **30° repaired** (16 references): the per-plane flux fix of E6, T scaled by
  `inc_refl/inc_tran` recomputed from stored metadata. The recomputed incident
  flux reproduces the archived value to 0.00 % on every calibration point, so
  the repair is exact rather than approximate.
- **60° regenerated** (16 references): one common cell `sx = 14.78 µm`
  (per-spec pad 3.0–4.4), `res = 140`, 16 λ, plus two bare-substrate controls at
  six wavelengths. The lossless gate passed.
- **p-pol study**: MEEP resolution sweep at 0° (140/200/280) and a constant-ε
  contrast ablation (ε = 4, 9, lossless) against RCWA.

## A bug in the queue's last stage

Stage D built both datasets from `data140_fix/`, which holds only the *repaired
30°* files — the 0° references were still in `data140/`. The datasets it wrote
therefore contained 30°+60° and 30° only, and the first training run looked like
a disaster (A 0.27 raw). Rebuilt from a proper union (`data140_v2`: 0° + 30° +
60° = 48 sets, 768 samples).

## Comparing at oblique: corrected MEEP vs raw RCWA

The 60° references were instrument-corrected (E7) and then de-embedded. That
produced unphysical spectra — `T < 0` down to −0.4, `R > 1`:

| spec 3, s, 60° | R | T | A |
|---|---:|---:|---:|
| de-embedded | 1.00–1.13 | −0.21 to −0.24 | 0.12–0.21 |

The area-weighted de-embedding assumes the aperture is a small perturbation of
the padding. At 60° a 5.7 µm patch inside a 14.8 µm cell is not: its reflected
field is not confined to its geometric footprint, so the mixture cannot be
inverted. (This is the same failure E5 documented for the raw data.)

The comparison that holds is corrected-MEEP against **raw** RCWA, with the RCWA
supercell padding matched to the MEEP cell so both sides are the same mixture.
That is now the dataset builder's policy at oblique; 0° keeps the de-embedding,
which is valid there.

`ratio_correct` also moved to the additive form
(`R = R0 + R_struct − R_bare`). At 60° p-pol the Fresnel reflectivity is
0.0018 while the measured bare cell returns 0.0123, so the multiplicative form
scales the structure's reflectivity by `R0/R_bare = 0.15` — it turned a 0.13
into a 0.02. The artefact there is an additive floor, not a gain.

## Result: correction works at 60° when 60° is in training

768 samples, 8 geometries, 6 train / 2 held-out (spec 3, 22):

| subset | R raw → corr | T raw → corr | A raw → corr |
|---|---|---|---|
| 0° s | 0.0120 → 0.0036 | 0.0132 → 0.0070 | 0.0180 → **0.0045** |
| 0° p | 0.0459 → 0.0304 | 0.0629 → 0.0224 | 0.0995 → 0.0121 |
| 30° s | 0.0209 → 0.0078 | 0.0274 → 0.0132 | 0.0087 → 0.0066 |
| 30° p | 0.0350 → 0.0103 | 0.0323 → 0.0168 | 0.0638 → 0.0078 |
| 60° s | 0.0180 → 0.0016 | 0.0483 → 0.0057 | 0.0306 → 0.0064 |
| 60° p | 0.0712 → 0.0108 | 0.0534 → 0.0263 | 0.0513 → 0.0175 |

Pooled over the held-out geometries: A 0.0546 → 0.0101, R 0.0394 → 0.0143,
T 0.0430 → 0.0170. Per held-out geometry: spec 3 A 0.0369 → 0.0040, spec 22
0.0679 → 0.0138.

## Zero-shot transfer to 60° fails

Trained on 0°/30° only and evaluated on the 60° rows of the same held-out
geometries, the correction does not transfer — it makes T slightly worse:

| subset | A raw → corr (zero-shot) | A raw → corr (60° in training) |
|---|---|---|
| 60° s | 0.0306 → **0.0370** | 0.0306 → 0.0064 |
| 60° p | 0.0513 → 0.0355 | 0.0513 → 0.0175 |

R and T at 60° also degrade (R 0.018 → 0.029, T 0.048 → 0.064). So the E5 claim
that "the correction transfers across angle" needs tightening: it transfers
across *seen* angles and unseen geometries, but not to an unseen angle. The
residual carries angle-specific structure, which is worth knowing before
anyone relies on extrapolating illumination conditions.

## p-pol at normal incidence: RCWA is not energy-conserving

Three things were checked before blaming either side.

**The reference is reproducible and converged.**
Re-running spec 3 at 0° p with the archive's settings returns A mean = 0.1266,
identical to the stored reference, and identically at `decay_by` 1e-7 and 1e-6,
so the ring-down criterion is not a factor. Over resolution the MEEP absorption
is stable (0.1594 / 0.1601 / 0.1608 at res 140/200/280 for a `pad = 0.6` cell,
0.9 % drift).

The p-pol study's absolute value (0.159) differs from the archive (0.127)
because `run_grating` defaults to `pad = 0.6` while the references use 1.5.
That is the expected cell effect, not a discrepancy: the aperture fraction goes
from 0.72 to 0.59, and 0.159/0.72 ≈ 0.127/0.59 ≈ 0.22 de-embedded. It is a
useful independent check that the 0° de-embedding is consistent.

**RCWA invents absorption where there is none.** A lossless structure must
satisfy `R + T = 1`, and its "absorption" is a pure solver artefact:

| ridges | MEEP A | RCWA A (nh = 96) |
|---|---:|---:|
| ε = 4, s | −0.0025 | **+0.0091** |
| ε = 4, p | −0.0002 | +0.0017 |
| ε = 9, s | −0.0023 | **+0.0163** |
| ε = 9, p | +0.0004 | +0.0082 |

It grows with permittivity contrast and is converged in `nh` (0.0091 at both
nh 32 and 96), so it is not an order-truncation issue.

**With TiN the gap is larger than that artefact.** De-embedded means at 0°:
MEEP 0.208 against RCWA 0.270, a +0.062 bias, versus the 0.9–1.9 % the
lossless ablation can explain. So there is a TM-specific component for the
lossy, high-contrast case on top of the general energy deficit.

Consequence: **raising `nh` is not the fix.** The residual correction is, and it
reduces the 0° p error nine-fold (0.0995 → 0.0121). The energy deficit is a
property of the periodic layer solve, and it sets a floor on how well RCWA can
match a lossy FDTD reference without a learned correction — which is the point
of the hybrid model, but worth stating explicitly.

## Reproduce

```bash
# rebuild the union archive and dataset (rcwa-v7)
python scripts/build_m2_dataset.py --angles 0 30 60 --pols s p \
    --specs 0 3 5 9 13 15 19 22 --data-dir reports/m2/data140_v2 \
    --bare-dir reports/m2/bare --out reports/m2/dataset_v2.npz
python scripts/train_m2.py --data reports/m2/dataset_v2.npz --epochs 800 \
    --hidden 128 --depth 4 --weight-decay 1e-3 --patience 150 --tag v2 \
    --out-dir reports/m2/v2
# zero-shot control
python scripts/train_m2.py --data reports/m2/dataset_no60.npz --epochs 800 \
    --hidden 128 --depth 4 --weight-decay 1e-3 --patience 150 --tag zs60 \
    --out-dir reports/m2/zs60
# p-pol study
python scripts/pol_convergence_rcwa.py --nh 32 64 96
```

## Open items

- 60° p-pol remains the hardest subset (A 0.0175 corrected vs 0.006–0.008
  elsewhere); the R channel there sits near Brewster and carries the largest
  instrument uncertainty.
- The RCWA energy non-conservation (up to 1.9 % at ε = 9) is a property of the
  torcwa layer solve, not of this pipeline. It sets a floor on how well a
  periodic solver can match a lossy FDTD reference without a learned
  correction — which is the point of the hybrid model, but worth stating.
- Dataset scale is still 8 geometries. The generalisation-vs-N question is
  untouched.
