#!/usr/bin/env bash
# Gate 2 on the H200: settle (cold + warm, about ten minutes), export both cases, collect numbers. Output: $ROOT/outputs/gate2.
set -euo pipefail
ROOT=/home/higgs/multi-layer-bench
cd "$ROOT/repo"
set -a; . "$ROOT/.env"; set +a
P2=scripts/multi_layer/remote/phase2; G="$ROOT/outputs/gate2"; L=scripts/multi_layer/gpu_lock_h200.sh; M="python3 scripts/multi_layer/remote/vram_monitor_ml.py"
if [[ "${1:-}" != export ]]; then
  rm -rf "$G"; mkdir -p "$G/states"
  bash $L $M --out-json "$G/vram_drape.json" --label gate2_drape --timeout-sec 1700 -- "$ROOT/envs/warp/bin/python" -B $P2/drape.py --gate1 outputs/multi_layer/gate1 --out "$G/states" > "$G/drape.log" 2>&1 || { tail -20 "$G/drape.log"; exit 1; }
fi
bash $L $M --out-json "$G/vram_export.json" --label gate2_export --timeout-sec 300 -- bash -c "bash $P2/export_case.sh untucked $G/states $G/case2a_untucked & a=\$!; bash $P2/export_case.sh tucked_in $G/states $G/case2b_tucked_in & b=\$!; wait \$a && wait \$b" > "$G/export.log" 2>&1 || { tail -30 "$G/export.log"; exit 1; }
cp -p "$G"/case2a_untucked/case2a_{top,bottom}.{blend,glb} "$G"/case2b_tucked_in/case2b_{top,bottom}.{blend,glb} "$G"/case2a_untucked/occlusion_masks_2a.json "$G"/case2b_tucked_in/occlusion_masks_2b.json "$G/states/"
python3 $P2/gate2_extra.py "$G"
