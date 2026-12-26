#!/bin/bash
# Exports val/test logits of the ten registered RADIal networks from their last-epoch weights (addendum B9), after a control that
# exports the stored best weights of two networks and compares them with the stored logits.
# Usage: run_last_epoch_export.sh OUT_ROOT       (OUT_ROOT must not exist; new folders only, nothing is overwritten)
# Environment: PROJECT (folder with the radial runs, data_radial_valeo, data_radial_fft16, data_radial_ra_reversed),
#   PREP (path of prepare_last_epoch_runs.py), PY (python with PyTorch), RADIAL_ROOT (extracted RADIal archive).
# FFT-RadNet is exported with $PROJECT/code (the code that trained it), the U-Nets with $PROJECT/code_b (main.py train); both
# find model.pt with all epochs done, skip the training loop and export model.pt.best, which the preparation step has set.
set -uo pipefail
: "${PROJECT:?}" "${PREP:?}" "${RADIAL_ROOT:?}"; PY=${PY:-python3}
OUT=$1; mkdir "$OUT" || { echo "output folder exists"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
FFT=$PROJECT/radial_runs_balanced_fp32; UNET=$PROJECT/radial_runs_balanced_unet_reversed
export_fft() {   # folder-with-seed-dirs  seeds...
  (cd "$PROJECT/code" && PYTHONPATH=$PROJECT/code "$PY" -u -m missctl.model.train_fftradnet --data "$PROJECT/data_radial_valeo" \
     --cache "$PROJECT/data_radial_fft16" --root "$RADIAL_ROOT" --out "$1" --split balanced --seeds "${@:2}" --epochs 20 --batch 4 \
     --lr 1e-4 --workers 8) 2>&1 | grep -E "seed|exported|Error|Traceback" | tail -12
}
export_unet() {
  (cd "$PROJECT/code_b" && PYTHONPATH=$PROJECT/code_b "$PY" -u main.py train --data "$PROJECT/data_radial_ra_reversed" --out "$1" \
     --seeds "${@:2}" --epochs 20 --batch 4 --base 24 --lr 5e-4 --pos_weight 1.0 --dice 0.6) 2>&1 | grep -E "seed|exported|Error|Traceback" | tail -12
}
echo "[$(date +%T)] control: best weights of seed 2027 (both families)"
"$PY" "$PREP" --src_runs "$FFT" "$UNET" --out_root "$OUT/control" --seeds 2027 --weights best || exit 1
export_fft "$OUT/control/$(basename "$FFT")" 2027
export_unet "$OUT/control/$(basename "$UNET")" 2027
echo "[$(date +%T)] compare control logits with the stored ones"
"$PY" - "$PROJECT" "$OUT" <<'PYEOF' || { echo "control failed: stop"; exit 1; }
import sys, numpy as np
proj, out = sys.argv[1:3]
bad = 0
for fam in ("radial_runs_balanced_fp32", "radial_runs_balanced_unet_reversed"):
    for part in ("val", "test"):
        a = np.load(f"{proj}/{fam}/seed2027/{part}_logits.npy", mmap_mode="r")
        b = np.load(f"{out}/control/{fam}/seed2027/{part}_logits.npy", mmap_mode="r")
        d = float(np.max(np.abs(np.asarray(a, np.float32) - np.asarray(b, np.float32))))
        print(fam, part, "max abs difference", d)
        bad += d > 1e-3
sys.exit(1 if bad else 0)
PYEOF
echo "[$(date +%T)] last-epoch weights, all seeds"
"$PY" "$PREP" --src_runs "$FFT" "$UNET" --out_root "$OUT/last" --weights last || exit 1
export_unet "$OUT/last/$(basename "$UNET")" 2026 2027 2028 2029 2030
export_fft "$OUT/last/$(basename "$FFT")" 2026 2027 2028 2029 2030
echo "[$(date +%T)] LAST_EPOCH_EXPORT_DONE $OUT"
