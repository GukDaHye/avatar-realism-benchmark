#!/usr/bin/env bash
# Both standalone GLBs on the H200 (CPU only, no GPU lock needed) and back into the deliverable folder. Never deletes anything remote.
#   build_remote.sh <deliverable dir> <facts dir>
set -euo pipefail
OUT="$1"; FACTS="$2"; H="${H200_HOST:-higgs@172.30.1.212}"; R=/home/higgs/garment-tee-bench; W=$R/outputs/standalone
"$(dirname "${BASH_SOURCE[0]}")/../track_c/sync_track_c.sh"
ssh -o BatchMode=yes "$H" "set -e; set -a; . $R/.env; set +a; export CUDA_VISIBLE_DEVICES=; cd $R/worktrees/track_c/repo/scripts/overfit_tee/packaging; mkdir -p $W $R/worktrees/track_c/draco
cp draco_scene.mjs $R/worktrees/track_c/draco/; N='$R/tools/build/bin/node $R/worktrees/track_c/draco/draco_scene.mjs'; P=$R/envs/warp/bin/python
one() { mkdir -p $W/\$1; \$P build_standalone.py --case $R/outputs/track_c/\$1 --out $W/\$1/plain.glb && \$N encode $W/\$1/plain.glb $W/\$1/final.glb && \$N decode $W/\$1/final.glb $W/\$1/decoded.glb && \$P check_glb.py --glb $W/\$1/final.glb --decoded $W/\$1/decoded.glb --out $W/\$1/facts.json; }
one mode1 & a=\$!; one mode2 & b=\$!; wait \$a; wait \$b"
mkdir -p "$OUT" "$FACTS"
for m in mode1 mode2; do rsync -a -e "ssh -o BatchMode=yes" "$H:$W/$m/plain.json" "$FACTS/$m.build.json"; rsync -a -e "ssh -o BatchMode=yes" "$H:$W/$m/facts.json" "$FACTS/$m.facts.json"; done
rsync -a -e "ssh -o BatchMode=yes" "$H:$W/mode2/final.glb" "$OUT/overfit_tee_standalone.glb"
rsync -a -e "ssh -o BatchMode=yes" "$H:$W/mode1/final.glb" "$OUT/overfit_tee_standalone_mode1_ref.glb"
