#!/usr/bin/env bash
# Mac: measure the finished GLBs, put them into the share folder, take the BEFORE / AFTER pictures and run the page check.  final.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
H=higgs@172.30.1.212; R=/home/higgs/trackc-polish-bench; D=scripts/track_c_compare/polish; A=outputs/track_c_polish/after; B=outputs/track_c_polish/before; S=deliverables/track_c_web_share
bash $D/sync.sh code
scp -q -o BatchMode=yes scripts/track_c_compare/glb_tools.mjs $H:$R/work/node/glb_facts.mjs
scp -q -o BatchMode=yes $A/package/track_a_tee_standalone_baseline.glb $H:$R/outputs/build/
ssh -o BatchMode=yes $H "set -e; . $R/work/polish/env.sh; cp polish/*.mjs node/; B=\$R/outputs/build; mkdir -p \$B/ship; cp \$B/tee.glb \$B/ship/track_c_tee_standalone.glb; cp \$B/outfit.glb \$B/ship/track_c_3layer_standalone.glb; cp \$B/track_a_tee_standalone_baseline.glb \$B/ship/
  (cd node; \$NODE decode.mjs \$B/tee.glb \$B/tee_decoded.glb \$B/outfit.glb \$B/outfit_decoded.glb); \$RPY polish/measure.py tee > /dev/null 2>\$R/tmp/m1.txt & p=\$!; \$RPY polish/measure.py outfit > /dev/null 2>\$R/tmp/m2.txt & q=\$!
  \$WPY polish/facts.py \$B/ship/*.glb > \$B/facts.json; (cd node; \$NODE glb_facts.mjs facts \$B/ship/*.glb > \$B/geometry.json); wait \$p; wait \$q"
mkdir -p $A/build
rsync -a -e 'ssh -o BatchMode=yes' --include='*.json' --include='weave/' --include='weave/*' --exclude='*' $H:$R/outputs/build/ $A/build/
cp $A/build/weave/weave.json $A/build/; mv $A/build/{facts,geometry}.json $A/
cmp $A/package/track_a_tee_standalone_baseline.glb $S/track_a_tee_standalone_baseline.glb
cp $A/package/{track_c_tee_standalone.glb,track_c_3layer_standalone.glb,studio_raking.hdr,index.html} $S/
rm -rf $A/shots $B/shots_clean
python3 $D/shots.py $S $A/shots & p=$!; python3 $D/shots.py $B/package $B/shots_clean & q=$!; wait $p; wait $q
python3 $D/page_check.py
