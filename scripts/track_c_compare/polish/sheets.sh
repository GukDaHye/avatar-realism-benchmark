#!/usr/bin/env bash
# Mac: stage the pictures, compose the sheets on the H200 (Pillow, CPU), fetch them.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
H=higgs@172.30.1.212; R=/home/higgs/trackc-polish-bench; O=outputs/track_c_polish; L=$(mktemp -d); trap 'rm -rf "$L"' EXIT
mkdir -p $L/before $L/after; cp $O/before/shots_clean/*.png $L/before/; cp $O/after/shots/*.png $L/after/; cp deliverables/track_c_web_share/package_metrics.json $L/; cp $O/before/comparison_sheet.png $L/comparison_old.png
rsync -a --delete -e 'ssh -o BatchMode=yes' "$L/" $H:$R/work/stage/; rsync -a -e 'ssh -o BatchMode=yes' scripts/track_c_compare/polish/sheets.py $H:$R/work/polish/
ssh -o BatchMode=yes $H ". $R/work/polish/env.sh; \$WPY polish/sheets.py stage"
F="scp -q -o BatchMode=yes $H:$R/work/stage"
$F/standalone_compare_sheet.png deliverables/track_c_web_share/; $F/before_vs_after_texture_wrinkle.png reports/track_a_vs_track_c/; $F/comparison_sheet.png reports/track_a_vs_track_c/
