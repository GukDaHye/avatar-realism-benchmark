#!/usr/bin/env bash
# Mac: build everything on the H200 and assemble deliverables/multi_layer_web_share/. The five slot GLBs are byte copies of the Phase 3 Arch A files.
set -euo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$R"
H=higgs@172.30.1.212; GB=/home/higgs/multi-layer-bench; D=deliverables/multi_layer_web_share; S=outputs/multi_layer/phase3/glb; L=outputs/multi_layer/packaging
bash scripts/multi_layer/sync_h200.sh push-path scripts/multi_layer/packaging
ssh -o BatchMode=yes $H "set -ea; . $GB/.env; set +a; cd $GB/repo; bash scripts/multi_layer/packaging/build_combined.sh; bash scripts/multi_layer/packaging/web/build_vendor.sh"
mkdir -p "$D" "$L"; rsync -a --delete -e 'ssh -o BatchMode=yes' $H:$GB/outputs/packaging/ "$L/build/"
for n in top top_untucked bottom jacket; do cp "$S/arch_a_$n.glb" "$D/$n.glb"; cmp "$S/arch_a_$n.glb" "$D/$n.glb"; done
cp "$S/body.glb" "$D/body.glb"
cp "$L/build/outfit_3layer_combined.glb" "$L/build/occlusion_masks.json" scripts/multi_layer/packaging/web/index.html "$D/"
rsync -a --delete "$L/build/vendor/" "$D/vendor/"; cp deliverables/overfit_tee_web_share/vendor/draco/LICENSE.draco.txt "$D/vendor/draco/"
ls -laR "$D"
