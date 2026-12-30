#!/bin/bash
# Gate 1 on the H200: Mode 1, Mode 2 (one GPU job at a time under /tmp/gpu_tee.lock), numbers, sheet. Run from the repo folder.
set -euo pipefail
ROOT=/home/higgs/garment-tee-bench
cd "$ROOT/repo"
set -a; . "$ROOT/.env"; set +a
P1=scripts/overfit_tee/remote/phase1; G=outputs/overfit_tee/gate1; T=assets/samples/tee_lettering; PY="$ROOT/envs/prep/bin/python"
rm -rf "$G/runs"; mkdir -p "$G/runs" "$G/cutouts"
job() {  # mode, extra arguments
  local m=$1; shift
  bash scripts/overfit_tee/gpu_lock_h200.sh python3 scripts/overfit_tee/remote/vram_monitor_tee.py --out-json "$G/runs/vram_$m.json" --timeout-sec 300 -- \
    "$PY" $P1/tee_prep.py --mode "$m" --front ${T}_front.jpg --out "$G/runs/$m" "$@" 2>&1 | grep -E '^\[vram\]|Error|error' || true
  test -s "$G/runs/$m/${m}_run.json"
}
job mode1
job mode2 --back ${T}_back.jpg
A=(--runs "$G/runs" --out "$G" --front ${T}_front.jpg --back ${T}_back.jpg)
"$PY" $P1/tee_gate1_metrics.py "${A[@]}" > "$G/runs/metrics.log"
"$PY" $P1/tee_sheet.py "${A[@]}"
cp "$G"/runs/mode2/{front,back}_{cutout_rgba,delit_2k,mask_2k}.png "$G/runs/mode2/front_ink_mask_2k.png" "$G"/runs/mode1/mode1_inferred_back{,_mask}_2k.png "$G/cutouts/"
