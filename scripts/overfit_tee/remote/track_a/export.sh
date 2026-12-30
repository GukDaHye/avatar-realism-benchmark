#!/usr/bin/env bash
# H200: shell -> textured .blend + Draco GLB of one mode. bash export.sh mode1|mode2
# Mode 1 gets no path to any back photo and no tee_meta.json. Mode 2 photos are staged in tmp/inputs/track_a_* and removed on every exit.
set -euo pipefail
M=$1; GB=/home/higgs/garment-tee-bench; W=$GB/worktrees/track_a; S=$W/repo/scripts/overfit_tee; T=$S/remote/track_a; O=$GB/outputs/track_a
G=$GB/repo/outputs/overfit_tee/gate1; E=$GB/envs/trellis2/bin/python
set -a; . "$GB/.env"; set +a  # HOME and Blender folders inside our root: saving a .blend writes thumbnails and settings to HOME
case "$HOME" in "$GB"/*) ;; *) echo "HOME is $HOME, not inside $GB"; exit 1;; esac
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
D=$O/finish/$M; mkdir -p "$D" "$O/final_glbs" "$O/telemetry"; X=()
if [ "$M" = mode2 ]; then
  I=$GB/tmp/inputs/track_a_mode2_$$; mkdir -p "$I"; trap 'rm -rf "$I"' EXIT
  cp "$G"/cutouts/{front_delit_2k,front_mask_2k,back_delit_2k,back_mask_2k}.png "$G/tee_meta.json" "$I/"
  X=(--meta "$I/tee_meta.json" --front "$I/front_delit_2k.png" --front-mask "$I/front_mask_2k.png" --back "$I/back_delit_2k.png" --back-mask "$I/back_mask_2k.png")
fi
"$S/gpu_lock_h200.sh" python3 "$S/remote/vram_monitor_tee.py" --out-json "$O/telemetry/finish_$M.json" --label "finish_$M" --timeout-sec 600 -- \
  "$E" "$T/finish.py" --mode "$M" --shell "$O/shell" --out "$D" "${X[@]}"
N=track_a_$M
"$GB/tools/bin/draco-glb" encode "$D/plain.glb" "$O/final_glbs/$N.glb"
"$GB/tools/bin/render-python" "$T/build_blend.py" --dir "$D" --name "$N" --out "$O/final_glbs/$N.blend"
ls -l "$O/final_glbs"
