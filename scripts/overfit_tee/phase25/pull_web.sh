#!/usr/bin/env bash
# pull_web.sh   bundle, web assets -> this machine
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."; R="higgs@172.30.1.212:/home/higgs/garment-tee-bench"; L=outputs/overfit_tee/phase25; mkdir -p $L/work
RS=(rsync -az -e "ssh -o BatchMode=yes")
"${RS[@]}" "$R/worktrees/phase25/repo/scripts/overfit_tee/web_dynamic/dist" scripts/overfit_tee/web_dynamic/ & 
"${RS[@]}" "$R/outputs/phase25/rwt_glbs" "$R/outputs/phase25/warp_cache" $L/ &
"${RS[@]}" "$R/outputs/phase25/work/body_skinned.glb" $L/work/ & wait
