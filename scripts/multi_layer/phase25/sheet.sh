#!/usr/bin/env bash
# Side-by-side sheet from the /verify pictures of both cases (drawn on the H200 with Pillow, because this machine has none).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT"
H=higgs@172.30.1.212; GB=/home/higgs/multi-layer-bench; O=outputs/multi_layer/gate3; T=$GB/tmp/gate3_sheet
bash scripts/multi_layer/sync_h200.sh push-path scripts/multi_layer/remote/phase25 >/dev/null
ssh -o BatchMode=yes $H "rm -rf $T; mkdir -p $T"
rsync -a -e "ssh -o BatchMode=yes" --include='gate3_3layer_*/' --include='renders/' --include='web_renders/' --include='*.png' --include='metrics.json' --exclude='*' $O/ $H:$T/
ssh -o BatchMode=yes $H "set -a; . $GB/.env; set +a; $GB/envs/warp/bin/python -B $GB/repo/scripts/multi_layer/remote/phase25/gate3_sheet.py $T; "
scp -q -o BatchMode=yes $H:$T/gate3_3layer_sheet.png $O/
ssh -o BatchMode=yes $H "rm -rf $T"
