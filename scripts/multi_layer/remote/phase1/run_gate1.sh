#!/usr/bin/env bash
# Gate 1 on the H200 (about one minute): SAM 2.1 + image work under the GPU lock, then numbers, presets, strips, sheet on the CPU.
set -euo pipefail
ROOT=/home/higgs/multi-layer-bench
cd "$ROOT/repo"
set -a; . "$ROOT/.env"; set +a
P1=scripts/multi_layer/remote/phase1; G=outputs/multi_layer/gate1; PY="$ROOT/envs/prep/bin/python"
rm -rf "$G/runs"; mkdir -p "$G/runs" "$G/cutouts"
bash scripts/multi_layer/gpu_lock_h200.sh python3 scripts/multi_layer/remote/vram_monitor_ml.py --out-json "$G/runs/vram.json" --label gate1 --timeout-sec 300 -- \
  "$PY" $P1/ml_prep.py --samples assets/samples --out "$G/runs/prep" > "$G/runs/prep.log" 2>&1 || { tail -20 "$G/runs/prep.log"; exit 1; }
"$PY" $P1/ml_gate1_metrics.py --samples assets/samples --runs "$G/runs" --out "$G" > "$G/runs/metrics.log"
"$PY" $P1/fabric_presets.py --gate1 "$G" --contract specs/multi_layer/contract.json > "$G/runs/presets.log"
mv "$G"/runs/prep/[a-z]*.png "$G/cutouts/"
"$ROOT/envs/warp/bin/python" $P1/preset_cantilever.py --presets "$G/fabric_presets.json" --out "$G/preset_cantilever.json" > "$G/runs/cantilever.log" 2>&1 &
CANT=$!
[[ ! -f $P1/ml_sheet.py ]] || "$PY" $P1/ml_sheet.py --samples assets/samples --gate1 "$G"
wait $CANT || { tail -20 "$G/runs/cantilever.log"; exit 1; }
