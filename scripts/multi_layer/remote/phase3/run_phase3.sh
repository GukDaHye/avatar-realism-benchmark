#!/usr/bin/env bash
# Phase 3 on the H200, start to end, with timings and VRAM. From the repo folder with .env loaded:  bash scripts/multi_layer/remote/phase3/run_phase3.sh [all|build|web|render]
set -euo pipefail
[[ "${HOME:-}" == "$GB"/* ]] || { echo "load $GB/.env first" >&2; exit 3; }
P=scripts/multi_layer/remote/phase3; PY="$GB/envs/warp/bin/python -B"; W="$GB/outputs/phase3/work"; LOCK="bash scripts/multi_layer/gpu_lock_h200.sh"; what=${1:-all}
mkdir -p "$W" "$GB/outputs/phase3/glb" "$GB/outputs/phase3/cache"
step() { local s=$SECONDS n=$1; shift; "$@" > "$W/$n.log" 2>&1 || { tail -15 "$W/$n.log" >&2; exit 1; }; echo "[$n $((SECONDS - s)) s]"; }
if [[ $what == all || $what == build ]]; then
  step motion $PY $P/motion.py --out "$W"
  step rig python3 -B scripts/multi_layer/remote/vram_monitor_ml.py --out-json "$W/vram_a.json" --label arch_a_build --timeout-sec 600 -- $PY $P/rig.py
  step warp $LOCK python3 -B scripts/multi_layer/remote/vram_monitor_ml.py --out-json "$W/vram_b.json" --label arch_b_sim --timeout-sec 1200 -- $PY $P/warp_multi.py
fi
if [[ $what == all || $what == build || $what == web ]]; then
  step strain $LOCK $PY $P/strain.py
  step export $PY $P/export_web.py
  step draco bash $P/draco_all.sh
  step poses $PY $P/pose_files.py
  step masks render-python -B $P/measure.py masks
  step measure render-python -B $P/measure.py run
fi
if [[ $what == all || $what == render ]]; then
  step render $LOCK render-python -B $P/render_dynamic.py --out "$GB/outputs/phase3/cycles" --arch a,b
  step sheet $PY $P/sheets.py cycles
fi
