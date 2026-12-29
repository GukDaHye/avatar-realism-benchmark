#!/usr/bin/env bash
# H200: measured TRELLIS.2 runs. bash run_inference.sh 1024|1536 [extra run_trellis2.py options, e.g. --low-vram --timing-only]
set -euo pipefail
GB=/home/higgs/garment-bench; W=$GB/worktrees/garment-track-a; S=$W/scripts/garment; O=$W/outputs/track_a
R=$1; shift; TAG="$R$(printf %s "$*" | tr -cd 'a-z0-9' | sed 's/^/_/; s/^_$//')"
set -a; . "$GB/.env"; set +a
mkdir -p "$O/telemetry"; cd "$W"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
"$S/gpu_lock_h200.sh" bash -c '
  # Cold start includes reading the weights: drop them from the page cache first (no root needed for own files).
  python3 -I -c "import os,glob
for p in glob.glob(\"/home/higgs/garment-bench/cache/hf/hub/models--*[Tt][Rr][Ee][Ll]*/blobs/*\")+glob.glob(\"/home/higgs/garment-bench/cache/hf/hub/models--facebook--dinov3*/blobs/*\"):
    f=os.open(p,os.O_RDONLY); os.fsync(f); os.posix_fadvise(f,0,0,os.POSIX_FADV_DONTNEED); os.close(f)"
  exec "$@"' _ python3 "$S/remote/vram_monitor_h200.py" --out-json "$O/telemetry/$TAG.json" --label "trellis2_$TAG" --timeout-sec 3600 -- \
  "$GB/envs/track_a/bin/python" "$S/remote/track_a/run_trellis2.py" --pipeline "${R}_cascade" \
  --cutouts "$GB/shared_inputs/gate1_garment/cutouts" --out "$O/raw_$R" "$@" > "logs/infer_$TAG.log" 2>&1 || { tail -n 40 "logs/infer_$TAG.log"; exit 1; }
grep -E '^(blazer|skirt|shirt) ' "logs/infer_$TAG.log"
