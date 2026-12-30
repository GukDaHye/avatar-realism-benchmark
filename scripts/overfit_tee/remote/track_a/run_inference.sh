#!/usr/bin/env bash
# H200: TRELLIS.2 runs under /tmp/gpu_tee.lock with telemetry. bash run_inference.sh <tag> [run_trellis2_tee.py options]
# Run once with tag "autotune" first: FlexGEMM tunes its kernels then, so that run is never an inference time.
set -euo pipefail
GB=/home/higgs/garment-tee-bench; W=$GB/worktrees/track_a; S=$W/repo/scripts/overfit_tee; O=$GB/outputs/track_a
TAG=$1; shift
mkdir -p "$O/telemetry" "$W/logs"; cd "$W"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
"$S/gpu_lock_h200.sh" bash -c '
  # Cold start includes reading the weights: drop them from the page cache first (no root needed for own files).
  python3 -I -c "import os,glob
for p in glob.glob(\"/home/higgs/garment-tee-bench/cache/hf/hub/models--microsoft--*/blobs/*\")+glob.glob(\"/home/higgs/garment-tee-bench/cache/hf/hub/models--facebook--dinov3*/blobs/*\"):
    f=os.open(p,os.O_RDONLY); os.fsync(f); os.posix_fadvise(f,0,0,os.POSIX_FADV_DONTNEED); os.close(f)"
  exec "$@"' _ python3 "$S/remote/vram_monitor_tee.py" --out-json "$O/telemetry/$TAG.json" --label "trellis2_$TAG" --timeout-sec 1800 -- \
  "$GB/envs/trellis2/bin/python" "$S/remote/track_a/run_trellis2_tee.py" --front "$GB/repo/outputs/overfit_tee/gate1/cutouts/front_cutout_rgba.png" \
  --out "$O/raw" "$@" > "logs/infer_$TAG.log" 2>&1 || { tail -n 40 "logs/infer_$TAG.log"; exit 1; }
grep -E '^([0-9]+ \{|\[vram\])' "logs/infer_$TAG.log"
