#!/usr/bin/env bash
# H200: merge, Draco-encode and measure outfit_3layer_combined.glb. Output: $GB/outputs/packaging/. Load .env first.
set -euo pipefail
GB=/home/higgs/multi-layer-bench
[[ "${HOME:-}" == "$GB"/* ]] || { echo "load $GB/.env first: HOME is outside $GB" >&2; exit 3; }
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; O="$GB/outputs/packaging"; T="$GB/tmp/draco_pack"; mkdir -p "$O" "$T"
trap 'rm -rf "$T"' EXIT
bash "$H/../gpu_lock_h200.sh" "$GB/envs/warp/bin/python" -B "$H/combine.py" --out "$O"
cp "$H/../remote/phase2/draco_hq.mjs" "$T/"; ln -s "$GB/tools/draco/node_modules" "$T/node_modules"
"$GB/tools/build/bin/node" "$T/draco_hq.mjs" "$O/plain_combined.glb" "$O/outfit_3layer_combined.glb"
CUDA_VISIBLE_DEVICES="" "$GB/envs/warp/bin/python" -B "$H/measure_package.py" --glb "$GB/outputs/phase3/glb" --combined "$O/outfit_3layer_combined.glb" --out "$O"
rm "$O/plain_combined.glb"
