#!/usr/bin/env bash
# Settled blazer -> finished files of one case. Usage: export_case3.sh 3a|3b <gate 3 states dir> <case dir>     (sourced .env, GPU lock held by the caller)
set -euo pipefail
GB=/home/higgs/multi-layer-bench; cd "$GB/repo"
P3=scripts/multi_layer/remote/phase25; G1=outputs/multi_layer/gate1; G2=$GB/outputs/gate2/states; C=$1; S=$2; O=$3
STYLE=$([[ $C == 3a ]] && echo untucked || echo tucked_in)
mkdir -p "$O"
"$GB/envs/warp/bin/python" -B $P3/export3.py --case "$C" --gate1 $G1 --gate2 "$G2" --states "$S" --out "$O" > "$O/export.log" 2>&1 || { tail -20 "$O/export.log"; exit 1; }
N="$GB/tmp/draco_ml_$C"; mkdir -p "$N"; cp scripts/multi_layer/remote/phase2/draco_hq.mjs "$N/"; [[ -e "$N/node_modules" ]] || ln -s "$GB/tools/draco/node_modules" "$N/node_modules"
render-python $P3/author3.py blend --dir "$O/jacket" --blend "$O/case${C}_jacket.blend" --preset $G1/fabric_presets.json > "$O/jacket/author.log" 2>&1 & p=$!
"$GB/tools/build/bin/node" "$N/draco_hq.mjs" "$O/jacket/plain.glb" "$O/case${C}_jacket.glb"
rm -rf "$N"
wait $p || { tail -20 "$O/jacket/author.log"; exit 1; }
render-python $P3/author3.py masks --style "$STYLE" --case "$O" --name "case$C" --gate2 "$G2" | grep '^{' | tee "$O/masks.log"
tail -1 "$O/export.log"; ls -la "$O"/*.glb | awk '{print $5, $NF}'
