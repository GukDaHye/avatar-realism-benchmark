#!/usr/bin/env bash
# Mac: put the polish scripts, the unchanged Part 4 pipeline (only its root path is rewritten in the copy) and the inputs on the H200.
#   sync.sh code | inputs
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
H=higgs@172.30.1.212; R=/home/higgs/trackc-polish-bench; E='ssh -o BatchMode=yes'
case "$1" in
code)
  T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
  mkdir -p "$T/ml"; cp -R scripts/multi_layer/remote/{phase2,phase25,phase3,ml_guard.py,ml_common.py,ml_hygiene.py,verify_ml_metrics.py} "$T/ml/"; find "$T" -name '__pycache__' -prune -exec rm -rf {} +
  grep -rl multi-layer-bench "$T/ml" | while read -r f; do sed -i '' 's#/home/higgs/multi-layer-bench#/home/higgs/trackc-polish-bench#g' "$f"; done
  cp -R scripts/track_c_compare/polish "$T/polish"
  rsync -a --delete -e "$E" "$T/ml" "$T/polish" $H:$R/work/
  rsync -a -e "$E" --rsync-path="mkdir -p $R/garment && rsync" --include='*.py' --exclude='*' scripts/garment/remote/ $H:$R/garment/remote/
  rsync -a -e "$E" --rsync-path="mkdir -p $R/remote && rsync" scripts/remote/{verify_mesh_metrics,verify_common}.py $H:$R/remote/;;
inputs)                                                             # photos and crops go to tmp/inputs and are deleted after the last conversion
  rsync -a -e "$E" outputs/mannequin/mannequin_landmarks.json outputs/mannequin/mannequin_presets.npz $H:$R/outputs/mannequin/
  rsync -a -e "$E" outputs/multi_layer/gate2/states/{top_tucked,top_untucked,bottom_on_body,bottom_over_tucked_top}{,_finished}.npz $H:$R/outputs/states_p4/
  rsync -a -e "$E" outputs/multi_layer/gate1/{fabric_presets.json,garment_meta.json,cutouts,normals} $H:$R/tmp/inputs/gate1/;;
esac
