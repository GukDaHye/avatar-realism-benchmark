#!/usr/bin/env bash
# Mac: stage finished pictures in the project folder on the H200, compose both sheets with Pillow (CPU), fetch them.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
P=scripts/track_c_compare; D=deliverables/track_c_web_share; H=higgs@172.30.1.212; W=/home/higgs/trackc-compare-bench/work; T=reports/track_a_vs_track_c; L="$(mktemp -d)"
trap 'rm -rf "$L"' EXIT
mkdir -p "$L/strips" "$T"
for t in a c; do for m in 1 2; do
  S=outputs/overfit_tee/track_$t/mode$m; mkdir -p "$L/track_$t/mode$m/web_renders"; cp -r $S/renders $S/metrics.json "$L/track_$t/mode$m/"; cp $S/web_renders/r3f_front.png "$L/track_$t/mode$m/web_renders/"
done; done
for k in cycles r3f; do cp outputs/overfit_tee/phase25/sheets/physics1_vs_physics2_${k}_strip.png "$L/strips/tee_$k.png"; cp outputs/multi_layer/phase3/sheets/arch_a_vs_arch_b_${k}_strip.png "$L/strips/ml_$k.png"; done
cp outputs/multi_layer/gate3/gate3_3layer_sheet.png "$L/strips/ml_gate3.png"
cp -r outputs/track_c_compare/shots "$L/shots"; cp $D/package_metrics.json "$L/"
rsync -a -e 'ssh -o BatchMode=yes' $P/ $H:$W/scripts/; rsync -a --delete -e 'ssh -o BatchMode=yes' "$L/" $H:$W/stage/
ssh -o BatchMode=yes $H "set -e; . $W/scripts/env.sh; \$PY scripts/sheets.py stage"
rsync -a -e 'ssh -o BatchMode=yes' $H:$W/stage/standalone_compare_sheet.png $D/; rsync -a -e 'ssh -o BatchMode=yes' $H:$W/stage/comparison_sheet.png $T/
python3 $P/check_baseline.py
