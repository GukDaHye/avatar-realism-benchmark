#!/usr/bin/env bash
# Quick pictures of development states. Usage: view.sh <state[,state]> <out name> [z0,z1,halfwidth] [views]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT"
bash scripts/multi_layer/sync_h200.sh push-path scripts/multi_layer/remote/phase2 >/dev/null
GB=/home/higgs/multi-layer-bench; S=$GB/tmp/dev/states; F=""; for s in ${1//,/ }; do F="$F $S/$s.npz"; done
ssh -o BatchMode=yes higgs@172.30.1.212 "set -a; . $GB/.env; set +a; cd $GB/repo; $GB/envs/warp/bin/python -B scripts/multi_layer/remote/phase2/quick_view.py --out $S/$2.png --zoom ${3:-0.0,1.55,0.42} --views ${4:-front,left45,side,back} $F 2>&1 | grep -i error -A3 || true"
mkdir -p outputs/multi_layer/gate2/dev; scp -q -o BatchMode=yes "higgs@172.30.1.212:$S/$2.png" outputs/multi_layer/gate2/dev/
