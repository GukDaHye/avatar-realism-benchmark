#!/usr/bin/env bash
# On the H200: SAM 3D Objects, one monitored process per garment (cold start = a new process), all inside one turn of the GPU lock.
#   run_infer.sh [blazer skirt shirt]
set -euo pipefail
GB=/home/higgs/garment-bench; WT="$GB/worktrees/garment-track-d"
cd "$WT"
if [[ -z "${GPU_GARMENT_LOCK_HELD:-}" ]]; then
  exec scripts/garment/gpu_lock_h200.sh bash "$WT/scripts/garment/remote/track_d/run_infer.sh" "$@"
fi
# Set after the lock wrapper: it sources .env, which resets PATH.
export CONDA_PREFIX="$GB/envs/track_d" LD_LIBRARY_PATH="$GB/envs/track_d/lib" PYTHONNOUSERSITE=1 LIDRA_SKIP_INIT=true
O=outputs/track_d/raw; mkdir -p "$O" logs
[[ $# -gt 0 ]] || set -- blazer skirt shirt
for g in "$@"; do
  env -u LD_LIBRARY_PATH /usr/bin/python3 scripts/garment/remote/vram_monitor_h200.py --out-json "$O/${g}_vram.json" --label "track_d_$g" --timeout-sec 900 -- \
    env LD_LIBRARY_PATH="$LD_LIBRARY_PATH" "$CONDA_PREFIX/bin/python" scripts/garment/remote/track_d/infer_sam3d_objects.py --garment "$g" \
    --inputs "$GB/shared_inputs/gate1_garment" --photos "$WT/assets/samples" --out "$O" > "logs/infer_$g.log" 2>&1 || { tail -n 30 "logs/infer_$g.log"; exit 1; }
  echo "$g done"
done
