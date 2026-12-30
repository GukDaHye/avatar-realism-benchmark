#!/usr/bin/env bash
# Side-by-side sheet from the /verify pictures of both cases (drawn on the H200 with Pillow, because this machine has none).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT"
H=higgs@172.30.1.212; GB=/home/higgs/multi-layer-bench; O=outputs/multi_layer/gate2; T=$GB/tmp/gate2_sheet
bash scripts/multi_layer/sync_h200.sh push-path scripts/multi_layer/remote/phase2 >/dev/null
ssh -o BatchMode=yes $H "rm -rf $T; mkdir -p $T"
rsync -a -e "ssh -o BatchMode=yes" --include='case2*/' --include='renders/' --include='web_renders/' --include='*.png' --include='metrics.json' --exclude='*' $O/ $H:$T/
ssh -o BatchMode=yes $H "set -a; . $GB/.env; set +a; $GB/envs/warp/bin/python -B $GB/repo/scripts/multi_layer/remote/phase2/gate2_sheet.py $T; "
scp -q -o BatchMode=yes $H:$T/case2a_vs_case2b_sheet.png $O/
ssh -o BatchMode=yes $H "rm -rf $T"
