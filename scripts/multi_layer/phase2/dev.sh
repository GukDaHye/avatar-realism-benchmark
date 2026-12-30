#!/usr/bin/env bash
# Development loop on the H200: drape once into tmp/dev/states. Usage: dev.sh bottom | dev.sh 2a 2b (these start from the saved trousers, side by side)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT"
bash scripts/multi_layer/sync_h200.sh push-path scripts/multi_layer/remote/phase2 >/dev/null
GB=/home/higgs/multi-layer-bench; R="$GB/envs/warp/bin/python -B scripts/multi_layer/remote/phase2/drape.py --gate1 outputs/multi_layer/gate1 --out $GB/tmp/dev/states --once"; J=""
for c in "$@"; do if [[ $c == bottom ]]; then J="$J $R --only none > $GB/tmp/dev/$c.log 2>&1 &"; else J="$J $R --resume --only $c > $GB/tmp/dev/$c.log 2>&1 &"; fi; done
ssh -o BatchMode=yes higgs@172.30.1.212 "set -a; . $GB/.env; set +a; mkdir -p $GB/tmp/dev; cd $GB/repo; bash scripts/multi_layer/gpu_lock_h200.sh bash -c '$J wait'
 for c in $*; do echo \"== \$c\"; grep -A200 '^{' $GB/tmp/dev/\$c.log | tr -d ' \n' | cut -c1-2600; echo; grep -i 'error\|diverged' -B3 $GB/tmp/dev/\$c.log | tail -12; done; true"
