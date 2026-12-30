#!/usr/bin/env bash
# Development loop: form | 3a 3b, then a grey picture per case. Usage: dev3.sh form|3a|3b ... ; ZOOM=z0,z1,halfwidth VIEWS=front,...
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT"
GB=/home/higgs/multi-layer-bench; G2=$GB/outputs/gate2/states; O=$GB/tmp/dev3; Q="$GB/envs/warp/bin/python -B scripts/multi_layer/remote"
for p in phase2 phase25; do bash scripts/multi_layer/sync_h200.sh push-path scripts/multi_layer/remote/$p >/dev/null; done
J=""; V=""; FR=${FRAMES:-}
for c in "$@"; do
  case $c in
    form) J="$J $Q/phase25/drape3.py --gate1 outputs/multi_layer/gate1 --gate2 $G2 --out $O --form > $O/$c.log 2>&1 &"; S="$O/jacket_form.npz";;
    3a) J="$J $Q/phase25/drape3.py --gate1 outputs/multi_layer/gate1 --gate2 $G2 --out $O --once --only $c ${FR:+--frames $FR} > $O/$c.log 2>&1 &"; S="$O/jacket_over_untucked.npz $G2/top_untucked_finished.npz $G2/bottom_on_body_finished.npz";;
    3b) J="$J $Q/phase25/drape3.py --gate1 outputs/multi_layer/gate1 --gate2 $G2 --out $O --once --only $c ${FR:+--frames $FR} > $O/$c.log 2>&1 &"; S="$O/jacket_over_tucked.npz $G2/top_tucked_finished.npz $G2/bottom_over_tucked_top_finished.npz";;
  esac
  V="$V $Q/phase2/quick_view.py --out $O/$c.png --zoom ${ZOOM:-0.62,1.55,0.50} --views ${VIEWS:-front,left45,side,back} $S >> $O/$c.log 2>&1;"
done
ssh -o BatchMode=yes higgs@172.30.1.212 "set -a; . $GB/.env; set +a; mkdir -p $O; cd $GB/repo; bash scripts/multi_layer/gpu_lock_h200.sh bash -c '$J wait; $V'
 for c in $*; do echo \"== \$c\"; grep -v 'Warp\|CUDA\|Devices\|cpu\|cuda\|Kernel\|cache' $O/\$c.log | tr -d '\n' | tr -s ' ' | cut -c1-3000; echo; done"
mkdir -p outputs/multi_layer/gate3/dev
for c in "$@"; do scp -q -o BatchMode=yes "higgs@172.30.1.212:$O/$c.png" outputs/multi_layer/gate3/dev/ || true; done
