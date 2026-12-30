#!/usr/bin/env bash
# Fetch the files of one Gate 3 case and run /verify on all three layers. Usage: verify_case3.sh 3a|3b <remote case dir> <local dir> [verify_ml options]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT"
C=$1; R=$2; L=$3; shift 3
if [[ $C == 3a ]]; then STYLE=untucked; NAME=gate3_3layer_untucked; else STYLE=tucked_in; NAME=gate3_3layer_tucked_in; fi
mkdir -p "$L"
rsync -a -e "ssh -o BatchMode=yes" --exclude='author.npz' --exclude='plain.glb' --exclude=textures "higgs@172.30.1.212:$R/" "$L/"
X=(); [[ -f "$L/extra.json" ]] && X=(--extra-metrics "$L/extra.json")
F=(); for k in top bottom jacket; do F+=(--$k "$L/case${C}_$k.blend" "$L/case${C}_$k.glb"); done
python3 scripts/multi_layer/verify_ml.py --style $STYLE "${F[@]}" --occlusion-json "$L/occlusion_masks_$C.json" --name $NAME --track "Case $C" --out "$L" "${X[@]+"${X[@]}"}" "$@"
