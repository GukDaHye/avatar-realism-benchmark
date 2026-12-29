#!/usr/bin/env bash
# Locked, monitored SwiftTailor job:  run_infer.sh <out dir below outputs/track_b> <jobs.json> [extra args]
set -euo pipefail
GB=/home/higgs/garment-bench WT=/home/higgs/garment-bench/worktrees/garment-track-b
set -a; . "$GB/.env"; set +a
E="$GB/envs/track_b" O="$WT/outputs/track_b/$1" J="$(realpath "$2")"; shift 2
mkdir -p "$O"
export LD_LIBRARY_PATH="$E/lib" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$WT/vendor/garment-gen/src:$WT/vendor/GarmentCode"
cd "$WT"
scripts/garment/gpu_lock_h200.sh "$E/bin/python" scripts/garment/remote/vram_monitor_h200.py --out-json "$O/vram.json" --label swifttailor --timeout-sec 1800 -- \
  "$E/bin/python" scripts/garment/remote/track_b/infer_swifttailor.py --jobs "$J" --out "$O" "$@" > "$O/log.txt" 2>&1 || { tail -30 "$O/log.txt"; exit 1; }
tail -1 "$O/log.txt"
