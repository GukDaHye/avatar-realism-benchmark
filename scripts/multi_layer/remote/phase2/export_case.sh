#!/usr/bin/env bash
# States -> finished files of one case. Usage: export_case.sh untucked|tucked_in <states dir> <case dir>     (sourced .env, GPU lock held by the caller)
set -euo pipefail
GB=/home/higgs/multi-layer-bench; cd "$GB/repo"
P2=scripts/multi_layer/remote/phase2; G1=outputs/multi_layer/gate1; STYLE=$1; S=$2; O=$3
NAME=$([[ $STYLE == untucked ]] && echo case2a || echo case2b)
mkdir -p "$O"
"$GB/envs/warp/bin/python" -B $P2/export_layers.py --style "$STYLE" --gate1 $G1 --states "$S" --out "$O" > "$O/export.log" 2>&1 || { tail -20 "$O/export.log"; exit 1; }
N="$GB/tmp/draco_ml"; mkdir -p "$N"; cp $P2/draco_hq.mjs "$N/"; [[ -e "$N/node_modules" ]] || ln -s "$GB/tools/draco/node_modules" "$N/node_modules"
pids=()
for k in top bottom; do
  "$GB/tools/build/bin/node" "$N/draco_hq.mjs" "$O/$k/plain.glb" "$O/${NAME}_$k.glb" & pids+=($!)
  render-python $P2/author_blend.py blend --layer $k --dir "$O/$k" --blend "$O/${NAME}_$k.blend" --preset $G1/fabric_presets.json > "$O/$k/author.log" 2>&1 & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || { tail -20 "$O"/*/author.log; exit 1; }; done
render-python $P2/author_blend.py masks --style "$STYLE" --case "$O" --name "$NAME" | grep '^{' | tee "$O/masks.log"
ls -la "$O"/*.glb | awk '{print $5, $NF}'
