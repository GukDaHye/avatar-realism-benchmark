#!/usr/bin/env bash
# Any Track A GPU step in the trellis2 env under the tee lock: g.sh <script.py> [args]
GB=/home/higgs/garment-tee-bench; H=$GB/worktrees/track_a/repo/scripts/overfit_tee
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
s=$1; shift
exec "$H/gpu_lock_h200.sh" "$GB/envs/trellis2/bin/python" "$H/remote/track_a/$s" "$@"
