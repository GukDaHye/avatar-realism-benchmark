#!/usr/bin/env bash
# staged.sh <command with @S@ for the staging folder>   copies the winner into tmp/inputs/phase25_<pid> and always deletes it again
set -euo pipefail
GB=/home/higgs/garment-tee-bench; S="$GB/tmp/inputs/phase25_$$"; W="$GB/outputs/track_c/mode2"
trap 'rm -rf "$S"' EXIT; trap 'exit 143' TERM HUP INT
mkdir -p "$S"
echo "65ed35c607fd1f68970e26b73965f9ac  $W/settled.npz" | md5sum -c --quiet -
cp "$W/settled.npz" "$S/winner_settled.npz"; cp "$W/track_c_mode2.glb" "$S/winner.glb"; cp "$GB/outputs/gate1/tee_meta.json" "$S/meta.json"
"${@//@S@/$S}"
