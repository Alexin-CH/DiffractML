"""Build the paired MEEP/RCWA dataset for one or more (pol, angle) settings.

For each reference produced by ``generate_m2_references.py`` this runs the fast
RCWA supercell, de-embeds both spectra, and appends feature/target arrays.
Geometry ids are shared across polarisations and angles, so a split by geometry
still means "unseen structure" for every illumination.

Example
-------
    python scripts/build_m2_dataset.py --angles 0 30 60 --pols s p \
        --specs 0 3 5 9 13 15 19 22 --data-dir reports/m2/data140 \
        --out reports/m2/dataset_generalisation.npz
"""

from __future__ import annotations

import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "src")))

import numpy as np  # noqa: E402

from benchmark import (  # noqa: E402
    deembed_reference, deembed_rcwa, load_bare_control, load_reference,
    reference_pad, reference_sx,
)
from m2_data import (  # noqa: E402
    FEATURE_NAMES, RCWA_CFG, build_example, reference_base,
)
from rcwa_supercell import RCWAConfig, spectrum_supercell  # noqa: E402


def parse(argv=None):
    p = argparse.ArgumentParser(description="Build the paired dataset")
    p.add_argument("--data-dir", type=str,
                   default=os.path.join(_HERE, "..", "reports", "m2", "data140"))
    p.add_argument("--specs", type=int, nargs="*", default=None,
                   help="spec ids (default: 0..n-specs-1)")
    p.add_argument("--n-specs", type=int, default=24)
    p.add_argument("--angles", type=float, nargs="+", default=[0.0])
    p.add_argument("--pols", nargs="+", default=["s"], choices=["s", "p"])
    p.add_argument("--tin-dataset", choices=["labo", "beliaev"], default="beliaev")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--bare-dir", type=str, default=None,
                   help="directory of bare-substrate controls; when a match "
                        "exists the oblique reference is ratio-corrected and "
                        "de-embedded like the normal-incidence one")
    p.add_argument("--out", type=str,
                   default=os.path.join(_HERE, "..", "reports", "m2",
                                        "dataset_generalisation.npz"))
    return p.parse_args(argv)


def _prepare_pair(ref, res, angle, pol, n_sub, bare=None):
    """Prepare the (MEEP, RCWA) spectra for comparison.

    * normal incidence: de-embed both — the area-weighted extrapolation is
      valid there and has been the baseline since M1;
    * oblique with a bare control: remove the cell's instrument response from
      MEEP and compare against the *raw* RCWA cell.  Both are then the same
      quantity — the aperture/padding mixture of a padded cell — which is the
      only comparison that holds at oblique: the de-embedding extrapolation
      assumes the aperture is a small perturbation of the padding, and for a
      5-6 µm patch at 60 deg it is not (it produces T < 0);
    * oblique without a control: raw against raw (the E5 policy).
    """
    if abs(angle) < 1e-9:
        return deembed_reference(ref), deembed_rcwa(res, angle, pol, n_sub)
    if bare is not None:
        from benchmark import ratio_correct

        ref_c = ratio_correct(ref, bare, angle_deg=angle, pol=pol, n_sub=n_sub)
        raw = dict(res)
        raw["A"] = 1.0 - res["R"] - res["T"]
        return ref_c, raw
    ref_d = dict(ref)
    ref_d["A"] = 1.0 - ref["R"] - ref["T"]
    raw = dict(res)
    raw["A"] = 1.0 - res["R"] - res["T"]
    return ref_d, raw


def main(argv=None):
    a = parse(argv)
    cfg = RCWAConfig(device=a.device, **RCWA_CFG)
    ids = a.specs if a.specs else list(range(a.n_specs))

    Xs, Yrs, Yas, Raws = [], [], [], []
    groups, wls, angles, pols = [], [], [], []
    used = []
    for pol in a.pols:
        for angle in a.angles:
            for idx in ids:
                base = os.path.join(a.data_dir,
                                    reference_base(idx, pol, angle))
                if not os.path.exists(base + ".json"):
                    print(f"  [{idx:03d} {pol} {angle:g}deg] missing, skip")
                    continue

                ref = load_reference(base)
                spec = ref["spec"]
                wl = ref["wl_um"]

                bare = load_bare_control(a.bare_dir, angle, pol,
                                         reference_sx(ref))
                # Match the RCWA supercell padding to the MEEP cell, so the two
                # sides are the same aperture/padding mixture.
                pad = reference_pad(ref)
                cfg_ref = RCWAConfig(
                    device=a.device,
                    **{**RCWA_CFG,
                       "padding_um": pad if np.isfinite(pad) else RCWA_CFG["padding_um"]})
                res = spectrum_supercell(
                    spec, wl, cfg_ref, pol=pol, angle_deg=angle,
                    tin_dataset=a.tin_dataset,
                )
                ref_d, rcwa_d = _prepare_pair(
                    ref, res, angle, pol, spec.substrate_index, bare=bare)
                if bare is not None and abs(angle) > 1e-9:
                    print(f"  [{idx:03d} {pol} {angle:g}deg] instrument-"
                          f"corrected (pad {pad:.2f})", flush=True)

                X, Yr, Ya, Raw = build_example(spec, wl, rcwa_d, ref_d)
                # condition the spectrum on the illumination
                th = np.deg2rad(float(angle))
                extra = np.tile([np.sin(th), np.cos(th),
                                 0.0 if pol == "s" else 1.0], (len(wl), 1))
                X = np.column_stack([X, extra]).astype(np.float32)
                Xs.append(X)
                Yrs.append(Yr)
                Yas.append(Ya)
                Raws.append(Raw)
                groups.append(np.full(len(wl), idx, dtype=np.int32))
                wls.append(wl.astype(np.float32))
                angles.append(np.full(len(wl), float(angle), dtype=np.float32))
                pols.append(np.full(len(wl), 0 if pol == "s" else 1,
                                    dtype=np.int8))
                used.append((idx, pol, float(angle)))
                print(f"  [{idx:03d} {pol} {angle:g}deg] wl={len(wl)}  "
                      f"raw RMSE(A)="
                      f"{np.sqrt(np.mean((Raw[:, 2] - Ya[:, 2]) ** 2)):.4f}",
                      flush=True)

    if not Xs:
        raise SystemExit("no references found")

    X = np.concatenate(Xs)
    Y_res = np.concatenate(Yrs)
    Y_abs = np.concatenate(Yas)
    RCWA_abs = np.concatenate(Raws)
    group = np.concatenate(groups)
    wl = np.concatenate(wls)
    angle_deg = np.concatenate(angles)
    pol_id = np.concatenate(pols)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(
        a.out,
        X=X, Y_res=Y_res, Y_abs=Y_abs, RCWA_abs=RCWA_abs,
        group=group, wl=wl, angle_deg=angle_deg, pol_id=pol_id,
        feature_names=np.asarray(FEATURE_NAMES + ["sin_theta", "cos_theta",
                                                  "pol_p"]),
        spec_ids=np.asarray(sorted({u[0] for u in used}), dtype=np.int32),
        rcwa_cfg=np.asarray(json.dumps(RCWA_CFG)),
    )
    print(f"\nwrote {os.path.normpath(a.out)}: {X.shape[0]} samples, "
          f"{X.shape[1]} features, {len({u[0] for u in used})} geometries, "
          f"{len(used)} (geometry, pol, angle) sets")


if __name__ == "__main__":
    main()
