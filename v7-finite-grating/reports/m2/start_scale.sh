#!/usr/bin/env bash
# Scale-up campaign: five more geometries (specs 2, 7, 11, 17, 20) at 0/30/60
# degrees, s and p, to extend the learning curve of E9.
#
# Spec 17 has the widest aperture (8.21 um), so the common 60 deg cell becomes
# sx = 8.21 + 2*(pad 3 + dpml 0.5) = 15.21 um and needs its own bare controls;
# every reference carries its own sx, and the dataset builder matches the
# control - and the RCWA padding - to it.
#
#   stage 0  lossless R+T gate at sx=15.21   (~30 min, must pass)
#   stage 1  bare controls at 60 deg, s and p (~4 h)
#   stage 2  30 MEEP references (~6-7 days on 2 workers)
#   stage 3  union archive, dataset, retrain (rcwa-v7)
set -uo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate meep-v7
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd ~/DiffractML/v7-finite-grating || exit 1

LOG=reports/m2/run_scale.log
JOBS=${JOBS:-2}
NEW_SPECS="${NEW_SPECS:-2 7 11 17 20}"
ALL_SPECS="0 3 5 9 13 15 19 22 ${NEW_SPECS}"
SX_C=${SX_C:-15.21}
PAD_C=${PAD_C:-3.0}
DEST=reports/m2/data140_scale
PY=python
mkdir -p "$DEST" reports/m2/bare
log() { echo "[$(date -Is)] $*" | tee -a "$LOG"; }

log "=== start_scale: specs=[$NEW_SPECS] sx_c=$SX_C JOBS=$JOBS host=$(hostname) ==="

# ---------------------------------------------------------------- 0. gate --- #
GATE=reports/m2/ratio_gate_1521.json
if ! grep -q '"pass": true' "$GATE" 2>/dev/null; then
    log "stage 0: lossless R+T gate at sx=$SX_C (spec 17, pad $PAD_C)"
    $PY scripts/validate_ratio_scheme.py --spec 17 --angle 60 --sx "$SX_C" \
        --pad "$PAD_C" --resolution 100 --wl 0.75 0.90 1.05 --tol 0.02 \
        --out "$GATE" >>"$LOG" 2>&1
    log "stage 0 rc=$?"
fi
if ! grep -q '"pass": true' "$GATE" 2>/dev/null; then
    log "stage 0: GATE FAILED at sx=$SX_C - not starting the 7-day campaign"
    exit 1
fi
log "stage 0: gate passed"

# ------------------------------------------------------------- 1. controls -- #
for pol in s p; do
    CTRL="reports/m2/bare/bare_a60_${pol}_sx${SX_C}.json"
    if [ ! -f "$CTRL" ]; then
        log "stage 1: bare control pol=$pol sx=$SX_C"
        $PY scripts/make_bare_control.py --angle 60 --pol "$pol" --sx "$SX_C" \
            --pad "$PAD_C" --n-freq 6 --resolution 140 >>"$LOG" 2>&1
        log "stage 1: $pol rc=$?"
    fi
done

# ----------------------------------------------------------- 2. references -- #
: > reports/m2/jobs_scale.txt
for i in $NEW_SPECS; do
    for pol in s p; do
        echo "$PY scripts/generate_m2_references.py --spec-set m2 --specs $i \
--pol $pol --angle 0 --n-freq 16 --resolution 140.0 \
--out-dir $DEST" >> reports/m2/jobs_scale.txt
        echo "$PY scripts/generate_m2_references.py --spec-set m2 --specs $i \
--pol $pol --angle 30 --n-freq 16 --resolution 140.0 \
--out-dir $DEST" >> reports/m2/jobs_scale.txt
        echo "$PY scripts/generate_m2_references.py --spec-set m2 --specs $i \
--pol $pol --angle 60 --n-freq 16 --resolution 140.0 --common-sx $SX_C \
--pad $PAD_C --energy-tol 0.15 --out-dir $DEST" >> reports/m2/jobs_scale.txt
    done
done
N=$(ls "$DEST"/*.json 2>/dev/null | wc -l)
log "stage 2: $N/30 present, launching $(wc -l < reports/m2/jobs_scale.txt) jobs"
xargs -a reports/m2/jobs_scale.txt -d '\n' -P "$JOBS" -I CMD \
    bash -c 'echo "[start] $(date +%H:%M:%S) CMD" >>reports/m2/run_scale.log; \
             CMD >>reports/m2/run_scale.log 2>&1; \
             echo "[done ] $(date +%H:%M:%S) CMD rc=$?" >>reports/m2/run_scale.log'
log "stage 2 done: $(ls "$DEST"/*.json 2>/dev/null | wc -l)/30 references"

# --------------------------------------------------------------- 3. dataset -- #
conda activate rcwa-v7 || { log "stage 3: rcwa-v7 missing"; exit 1; }
UNION=reports/m2/data140_v3
mkdir -p "$UNION"
cp -n reports/m2/data140_v2/* "$UNION"/ 2>/dev/null
cp -n "$DEST"/* "$UNION"/ 2>/dev/null
log "stage 3: union archive $(ls "$UNION"/*.json | wc -l)/78 references"
$PY scripts/build_m2_dataset.py --angles 0 30 60 --pols s p --specs $ALL_SPECS \
    --data-dir "$UNION" --bare-dir reports/m2/bare \
    --out reports/m2/dataset_v3.npz >>"$LOG" 2>&1
log "stage 3: dataset rc=$?"
$PY scripts/train_m2.py --data reports/m2/dataset_v3.npz --epochs 800 \
    --hidden 128 --depth 4 --weight-decay 1e-3 --patience 150 --device cuda \
    --val-frac 0.15 --tag v3 --out-dir reports/m2/v3 >>"$LOG" 2>&1
log "stage 3: training rc=$?"
log "=== start_scale finished ==="
