#!/usr/bin/env bash
# Draco for every plain_*.glb of Phase 3 (gltf-transform MIT, draco3dgltf Apache-2.0), same settings as Gate 2 / 3. Then plain copies of the result for the measurements.
set -euo pipefail
G=$GB/outputs/phase3/glb; N="$GB/tmp/draco_phase3"; mkdir -p "$N" "$GB/outputs/phase3/work/decoded"
cp scripts/multi_layer/remote/phase2/draco_hq.mjs "$N/"; [[ -e "$N/node_modules" ]] || ln -s "$GB/tools/draco/node_modules" "$N/node_modules"
one() { local n=$1 o; case $n in a_*) o="arch_a_${n#a_}";; b_*) o="arch_b_${n#b_}";; *) o=$n;; esac
  "$GB/tools/build/bin/node" "$N/draco_hq.mjs" "$G/plain_$n.glb" "$G/$o.glb"; "$GB/tools/bin/draco-glb" decode "$G/$o.glb" "$GB/outputs/phase3/work/decoded/$o.glb" >/dev/null; stat -c '%s %n' "$G/$o.glb"; }
pids=(); for f in "$G"/plain_*.glb; do n=$(basename "$f" .glb); one "${n#plain_}" & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done
rm -rf "$N"
