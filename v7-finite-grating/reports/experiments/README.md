# v7 experiment reports

One consolidated, self-contained report per experiment. Each states the
objective, setup, results, interpretation, reproduce commands, and artifacts.

| report | question | headline |
|---|---|---|
| [M0 — validated FDTD ground truth](M0-ground-truth.md) | Is the reference trustworthy? | Fresnel/energy gates pass; TiN medium matches to 5e-16 |
| [M1 — padded-supercell benchmark](M1-supercell-benchmark.md) | How well does padded RCWA match FDTD? | best raw RMSE(A) = 1.2% |
| [M2 — learned correction](M2-learned-correction.md) | Can a network learn the RCWA→MEEP residual? | absorption error −85% on held-out geometries |
| [E1 — ideal cell vs supercell](E1-ideal-vs-supercell.md) | Is the padded supercell needed? | ideal `nh=8` matches it at ~2.9× lower cost |
| [E2 — differentiable encoder](E2-differentiable-encoder.md) | Does RCWA-in-the-loop help? | loop works; the encoder does not help yet |
| [E3 — fair encoder comparison](E3-fair-encoder.md) | Was E2's negative result an unfair-comparison artefact? | no: at matched budget fixed, global and ridge encoders give the same absorption accuracy; stop the forward-prediction encoder |
| [E4a — oracle periodic config](E4a-oracle-config.md) | Does an equivalent periodic config exist? | jitter-only yes; missing ridge only partially — one of four geometries can be matched |
| [E4b/E4c — effective lattice](E4b-E4c-effective-lattice.md) | Does an effective ε or low-order supercell help? | ε knob matches 2/4 missing-ridge geometries; nh=8 is too coarse for a reliable full response |
| [E5 — generalisation](E5-generalisation.md) | Does the correction transfer to oblique incidence and p-pol? | yes: held-out A 0.065 → 0.006 on unseen geometries; 0° and 30° usable, 60° discarded (PML clipping) |
| [E7 — oblique ratio](E7-oblique-ratio.md) | Can the 60° cell be trusted without a wider cell? | yes: divide by a bare control in the same cell (lossless R+T 1.02–1.05 → <0.01); campaign queued on one common cell |
| [E8 — 60° campaign](E8-60deg-campaign.md) | Does the correction hold at 60° and does it transfer there zero-shot? | holds when 60° is trained (A 0.031/0.051 → 0.006/0.018), does **not** transfer zero-shot; p-pol floor is RCWA energy non-conservation, not `nh` |
| [E9 — architecture sweep](E9-architecture-sweep.md) | Is the correction limited by architecture or by data? | data: 367+638 sampled configs span less than the fold noise; λ interp free, angle interp 6–97 % depending on model; learning curve still falling at N=6 |
| [E10 — scale-up](E10-scale-up.md) | Does the still-falling curve keep falling with 13 geometries? | no: flat from N≈6–8 (+12 % at N=10); the angle-interpolation advantage of the CNN does survive (0.0139 vs 0.0245) |
| [E6 — oblique flux](E6-oblique-flux.md) | Why was the 60° set unphysical, and is the p-pol error an `nh` problem? | T was normalised at the wrong monitor plane (4 % at 30°, up to 92 % at 60°); fixed, 30° repaired in place, 60° regenerated at pad≈3–4; p-pol converges to a +0.057 offset from MEEP, so not `nh` |

Supporting artifacts stay next to the code (`reports/`, `reports/m2/`); the
experiment reports link to them rather than duplicating raw files.
