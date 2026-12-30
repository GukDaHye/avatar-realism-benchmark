#!/usr/bin/env bash
# draco.sh <in.glb> <out.glb>   Draco (gltf-transform, draco3dgltf) with the settings of Track C
set -euo pipefail
D="$GB/worktrees/phase25/draco"; mkdir -p "$D"
cp "$(dirname "${BASH_SOURCE[0]}")/../track_c/draco_hq.mjs" "$D/"; [[ -e "$D/node_modules" ]] || ln -s "$GB/tools/draco/node_modules" "$D/node_modules"
node "$D/draco_hq.mjs" "$1" "$2"; ls -l "$2" | awk '{print $5, $9}'
