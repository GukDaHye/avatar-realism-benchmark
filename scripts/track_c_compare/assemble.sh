#!/usr/bin/env bash
# Mac: build deliverables/track_c_web_share/. Two files are byte copies; the Track A baseline is only moved to the origin (on the H200, CPU).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
P=scripts/track_c_compare; D=deliverables/track_c_web_share; O=outputs/track_c_compare; H=higgs@172.30.1.212; W=/home/higgs/trackc-compare-bench/work
python3 $P/check_baseline.py
mkdir -p $D $O
cp deliverables/overfit_tee_web_share/overfit_tee_standalone.glb $D/track_c_tee_standalone.glb
cp deliverables/multi_layer_web_share/outfit_3layer_combined.glb $D/track_c_3layer_standalone.glb
cmp deliverables/overfit_tee_web_share/overfit_tee_standalone.glb $D/track_c_tee_standalone.glb; cmp deliverables/multi_layer_web_share/outfit_3layer_combined.glb $D/track_c_3layer_standalone.glb
rsync -a --delete deliverables/overfit_tee_web_share/vendor/ $D/vendor/; cp $P/index.html $D/
rsync -a -e 'ssh -o BatchMode=yes' $P/ $H:$W/scripts/
rsync -a -e 'ssh -o BatchMode=yes' outputs/overfit_tee/track_a/final_glbs/track_a_mode2.glb $D/track_c_tee_standalone.glb $D/track_c_3layer_standalone.glb $H:$W/
ssh -o BatchMode=yes $H "set -e; . $W/scripts/env.sh; ln -sfn \$TOOLS/tools/draco/node_modules node_modules; cp scripts/glb_tools.mjs .
  \$NODE glb_tools.mjs center track_a_mode2.glb track_a_tee_standalone_baseline.glb > center.json
  \$NODE glb_tools.mjs facts track_c_tee_standalone.glb track_a_tee_standalone_baseline.glb track_c_3layer_standalone.glb track_a_mode2.glb > facts.json"
rsync -a -e 'ssh -o BatchMode=yes' $H:$W/track_a_tee_standalone_baseline.glb $D/
rsync -a -e 'ssh -o BatchMode=yes' $H:$W/center.json $H:$W/facts.json $O/
python3 $P/check_baseline.py
