#!/usr/bin/env bash
# Sample many patterns:  explore.sh <out below outputs/track_b> <jobs.json>.  Holds the GPU lock only for the two GPU stages.
set -euo pipefail
GB=/home/higgs/garment-bench WT=/home/higgs/garment-bench/worktrees/garment-track-b
set -a; . "$GB/.env"; set +a
cd "$WT"
export LD_LIBRARY_PATH="$GB/envs/track_b/lib" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$WT/vendor/garment-gen/src:$WT/vendor/GarmentCode"
T=scripts/garment/remote/track_b P="$GB/envs/track_b/bin/python" O="outputs/track_b/$1"
$T/run_infer.sh "$1" "$2" --stage patterns | cut -c1-300
cp "$O/vram.json" "$O/vram_patterns.json"
"$P" $T/mesh_cpu.py boxmesh "$O"
$T/run_infer.sh "$1" "$2" --stage gim | cut -c1-300
"$P" $T/mesh_cpu.py sew "$O"
