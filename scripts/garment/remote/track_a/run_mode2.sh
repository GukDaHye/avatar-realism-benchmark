#!/usr/bin/env bash
# H200: Mode 2 (back photo onto the Mode 1 meshes), each garment measured on its own. bash run_mode2.sh [ONLY=blazer]
# Base resolution: outputs/track_a/mode2/base_resolution.txt (1024 or 1536). fit_all.sh mode2 and verify_all.sh mode2 follow.
set -euo pipefail
GB=/home/higgs/garment-bench; W=$GB/worktrees/garment-track-a; S=$W/scripts/garment; O=$W/outputs/track_a
set -a; . "$GB/.env"; set +a; cd "$W"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
R=$(cat "$O/mode2/base_resolution.txt")
for g in ${ONLY:-blazer skirt shirt}; do
  mkdir -p "$O/mode2/$g"
  "$S/gpu_lock_h200.sh" python3 "$S/remote/vram_monitor_h200.py" --out-json "$O/telemetry/mode2_$g.json" --label "mode2_$g" --timeout-sec 600 -- \
    "$GB/envs/track_a/bin/python" "$S/remote/track_a/mode2_back.py" --raw "$O/raw_$R/$g/raw.glb" --fit-report "$O/mode1_$R/$g/${g}_fit_report.json" \
    --garment $g --shared "$GB/shared_inputs/gate1_garment" --out "$O/mode2/$g/raw_mode2.glb" --report "$O/mode2/$g/mode2.json" > "logs/mode2_$g.log" 2>&1 || { tail -n 30 "logs/mode2_$g.log"; exit 1; }
  tail -n 1 "logs/mode2_$g.log" | cut -c1-900
done
