#!/usr/bin/env bash
# look.sh <cache name> <az> <tag> <garments...>  quick strips; run from the worktree root
set -e; C=$1; AZ=$2; TAG=$3; shift 3
for g in "$@"; do t=${g:0:1}; n=${g:2}; [ $t = c ] && b=../garment-track-c/outputs/track_c/mode2/$n/conversion/${n}_mode2.blend || b=../garment-track-b/outputs/track_b/mode2/$n/$n.blend
 scripts/garment/gpu_lock_h200.sh render-python scripts/garment/remote/phase25/strip.py --out outputs/phase25/dev --name ${g}_${TAG} --garment $b --cache outputs/phase25/work/$g/$C.npy --az $AZ --px ${PX:-520} --samples ${SPP:-24} --frames ${FR:-0,3,6,9,13,15,18,21} --cols ${COLS:-4} --span ${SPAN:-1.7} --target ${TGT:-0 0 0.86} 2>&1 | grep -v gpu_lock; done
