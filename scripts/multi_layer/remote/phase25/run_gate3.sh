#!/usr/bin/env bash
# Gate 3 on the H200: settle the blazer over both frozen outfits (cold + warm), export both cases, collect numbers. Output: $ROOT/outputs/gate3.
#   run_gate3.sh [export]     "export" keeps the settled states
set -euo pipefail
ROOT=/home/higgs/multi-layer-bench
cd "$ROOT/repo"
set -a; . "$ROOT/.env"; set +a
P3=scripts/multi_layer/remote/phase25; G="$ROOT/outputs/gate3"; G2="$ROOT/outputs/gate2/states"; L=scripts/multi_layer/gpu_lock_h200.sh; M="python3 scripts/multi_layer/remote/vram_monitor_ml.py"
sums() { (cd "$G2" && sha256sum ./* ); }
if [[ "${1:-}" != export ]]; then
  rm -rf "$G"; mkdir -p "$G/states"
  sums > "$G/gate2_before.sha256"
  bash $L $M --out-json "$G/vram_drape.json" --label gate3_drape --timeout-sec 1500 -- "$ROOT/envs/warp/bin/python" -B $P3/drape3.py --gate1 outputs/multi_layer/gate1 --gate2 "$G2" --out "$G/states" > "$G/drape.log" 2>&1 || { tail -20 "$G/drape.log"; exit 1; }
fi
A="$G/gate3_3layer_untucked"; B="$G/gate3_3layer_tucked_in"
bash $L $M --out-json "$G/vram_export.json" --label gate3_export --timeout-sec 300 -- bash -c "bash $P3/export_case3.sh 3a $G/states $A & a=\$!; bash $P3/export_case3.sh 3b $G/states $B & b=\$!; wait \$a && wait \$b" > "$G/export.log" 2>&1 || { tail -30 "$G/export.log"; exit 1; }
cp -p "$A"/case3a_{top,bottom,jacket}.{blend,glb} "$A/occlusion_masks_3a.json" "$B"/case3b_{top,bottom,jacket}.{blend,glb} "$B/occlusion_masks_3b.json" "$G/states/"
sums > "$G/gate2_after.sha256"
if cmp -s "$G/gate2_before.sha256" "$G/gate2_after.sha256"; then echo true; else echo false; fi > "$G/gate2_unchanged.json"
python3 $P3/gate3_extra.py "$G"
