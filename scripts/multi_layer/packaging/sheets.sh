#!/usr/bin/env bash
# Mac: stage pictures on the H200, compose both sheets there with Pillow, fetch them, remove the stage (it holds the original photos).
set -euo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$R"
H=higgs@172.30.1.212; GB=/home/higgs/multi-layer-bench; O=outputs/multi_layer; T="$GB/tmp/sheet_stage"; L="$(mktemp -d)"
trap 'rm -rf "$L"; ssh -o BatchMode=yes $H "rm -rf $T"' EXIT
mkdir -p "$L/photos" "$L/cutouts" "$L/sheets"
cp assets/samples/tee_lettering_{front,back}.jpg assets/samples/{bottom,jacket}_{front,back}.png "$L/photos/"
cp $O/gate1/cutouts/*_cutout_rgba.png $O/gate1/cutouts/jacket_front_opening_mask.png "$L/cutouts/"
for c in gate2/case2a_untucked gate2/case2b_tucked_in gate3/gate3_3layer_untucked gate3/gate3_3layer_tucked_in; do cp -r "$O/$c/renders" "$L/$(basename $c)"; done
cp $O/phase3/sheets/arch_a_vs_arch_b_{cycles,r3f}_strip.png "$L/sheets/"
cp -r $O/packaging/shots "$L/shots"; cp deliverables/multi_layer_web_share/package_metrics.json "$L/"
bash scripts/multi_layer/sync_h200.sh push-path scripts/multi_layer/packaging
rsync -a -e 'ssh -o BatchMode=yes' "$L/" "$H:$T/"
ssh -o BatchMode=yes $H "set -ea; . $GB/.env; set +a; cd $GB/repo; $GB/envs/render/bin/python -B scripts/multi_layer/packaging/sheets.py $T"
scp -q -o BatchMode=yes "$H:$T/multi_layer_web_preview_sheet.png" deliverables/multi_layer_web_share/
scp -q -o BatchMode=yes "$H:$T/unified_multi_layer_sheet.png" reports/multi_layer/
cp $O/gate2/case2a_vs_case2b_sheet.png $O/gate3/gate3_3layer_sheet.png $O/phase3/sheets/arch_a_vs_arch_b_{cycles,r3f}_strip.png reports/multi_layer/
