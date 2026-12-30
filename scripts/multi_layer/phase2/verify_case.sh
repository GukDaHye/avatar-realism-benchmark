#!/usr/bin/env bash
# Fetch the files of one case and run /verify on them. Usage: verify_case.sh untucked|tucked_in <remote case dir> <local dir> [verify_ml options]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT"
STYLE=$1; R=$2; L=$3; shift 3
if [[ $STYLE == untucked ]]; then N=case2a; T="Case 2A"; else N=case2b; T="Case 2B"; fi
mkdir -p "$L"
rsync -a -e "ssh -o BatchMode=yes" --exclude='author.npz' --exclude='plain.glb' --exclude=textures "higgs@172.30.1.212:$R/" "$L/"
X=(); [[ -f "$L/extra.json" ]] && X=(--extra-metrics "$L/extra.json")
python3 scripts/multi_layer/verify_ml.py --style "$STYLE" --top "$L/${N}_top.blend" "$L/${N}_top.glb" --bottom "$L/${N}_bottom.blend" "$L/${N}_bottom.glb" \
  --occlusion-json "$L/occlusion_masks_${N#case}.json" --name "$N" --track "$T" --out "$L" "${X[@]+"${X[@]}"}" "$@"
