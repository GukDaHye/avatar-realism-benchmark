#!/usr/bin/env bash
# Development: export the development states and render a few quick Cycles views. Usage: VIEWS=front,back SPP=32 devx3.sh 3a|3b
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT"
GB=/home/higgs/multi-layer-bench; O=$GB/tmp/dev3; C=$1; L=outputs/multi_layer/gate3/dev/$C
for p in phase2 phase25; do bash scripts/multi_layer/sync_h200.sh push-path scripts/multi_layer/remote/$p >/dev/null; done
STYLE=$([[ $C == 3a ]] && echo untucked || echo tucked_in)
ssh -o BatchMode=yes higgs@172.30.1.212 "set -a; . $GB/.env; set +a; cd $GB/repo; R=scripts/multi_layer/remote
bash scripts/multi_layer/gpu_lock_h200.sh bash -c '${NOEXPORT:+:} bash \$0/phase25/export_case3.sh $C $O $O/c$C && render-python \$0/render_ml_verify.py --layer top=$O/c$C/case${C}_top.blend --layer bottom=$O/c$C/case${C}_bottom.blend --layer jacket=$O/c$C/case${C}_jacket.blend --occlusion-json $O/c$C/occlusion_masks_$C.json --hdri \$(ls $GB/cache/studio_*.exr | head -1) --out-dir $O/c$C/r --samples ${SPP:-32} --only ${VIEWS:-front}' \$R 2>&1 | grep -v 'Warp\|Fra:\|Saved\|^\$' | tail -25"
mkdir -p "$L"; scp -q -o BatchMode=yes "higgs@172.30.1.212:$O/c$C/r/*.png" "higgs@172.30.1.212:$O/c$C/r/renders/*.png" "$L/" 2>/dev/null || true; ls "$L"
