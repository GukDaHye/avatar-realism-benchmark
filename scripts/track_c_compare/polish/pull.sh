#!/usr/bin/env bash
# Mac: Draco-encode tee and / or outfit on the H200 and refresh the local working package.   pull.sh tee outfit
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
H=higgs@172.30.1.212; R=/home/higgs/trackc-polish-bench; A=outputs/track_c_polish/after; P=$A/package
mkdir -p $P; [ -d $P/vendor ] || cp -R outputs/track_c_polish/before/package/vendor $P/
cp outputs/track_c_polish/before/package/track_a_tee_standalone_baseline.glb $P/; cp scripts/track_c_compare/polish/index.html $P/
for m in track_c_tee_standalone track_c_3layer_standalone; do [ -e $P/$m.glb ] || cp outputs/track_c_polish/before/package/$m.glb $P/; done
ssh -o BatchMode=yes $H ". $R/work/polish/env.sh; mkdir -p $R/work/node; ln -sfn $R/tools/draco/node_modules $R/work/node/node_modules; cp polish/*.mjs node/; cd node; for m in $*; do \$NODE draco.mjs $R/outputs/build/\${m}_plain.glb $R/outputs/build/\${m}.glb & done; wait"
for m in "$@"; do n=$([ $m = tee ] && echo track_c_tee_standalone || echo track_c_3layer_standalone); scp -q -o BatchMode=yes $H:$R/outputs/build/$m.glb $P/$n.glb; done
scp -q -o BatchMode=yes $H:$R/outputs/build/studio_raking.hdr $P/
ls -la $P/*.glb $P/*.hdr | awk '{print $5,$9}'
