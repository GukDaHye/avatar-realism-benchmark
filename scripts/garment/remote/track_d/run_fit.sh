#!/usr/bin/env bash
# On the H200, CPU only: atlas -> fit (mode 1) -> back projection -> fit (mode 2), the three garments side by side.
#   run_fit.sh [mode1|mode2|all]
set -euo pipefail
GB=/home/higgs/garment-bench; WT="$GB/worktrees/garment-track-d"
cd "$WT"
set -a; . "$GB/.env"; set +a
IN="$GB/shared_inputs/gate1_garment" O=outputs/track_d S=scripts/garment/remote
export OMP_NUM_THREADS=6
PY="$GB/envs/track_d/bin/python"
WHAT="${1:-all}"
mkdir -p logs "$O/tex"

one() { # garment slot fabric
  local g=$1 slot=$2 fabric=$3 m
  bake() { env LD_LIBRARY_PATH="$GB/envs/track_d/lib" "$PY" $S/track_d/bake_track_d.py "$1" --garment "$g" --out "$O/tex" "${@:2}"; }
  fit() {
    mkdir -p "$O/$1/$g"
    render-python $S/phase1/fit_garment.py --raw-mesh "$O/tex/${g}_$1.glb" --slot "$slot" --fabric "$fabric" --meta "$IN/garment_meta.json" \
      --out-blend "$O/$1/$g/$g.blend" --out-glb "$O/$1/$g/$g.glb" --keep-existing-materials --licenses $S/track_d/licenses_runtime.json
    "$PY" $S/track_d/merge_extra.py --garment "$g" --mode "$1" --root "$O"
  }
  if [[ $WHAT != mode2 ]]; then
    [[ -f "$O/tex/${g}_skin.npz" && -z "${REDO_SKIN:-}" ]] || bake skin --raw "$O/raw/${g}_raw.npz" --inputs "$IN"
    render-python $S/track_d/split_flat.py --skin "$O/tex/${g}_skin.npz" --meta "$IN/garment_meta.json" --garment "$g" --out "$O/tex/${g}_split.npz"
    bake atlas --skin "$O/tex/${g}_skin.npz" --split "$O/tex/${g}_split.npz"
    fit mode1
  fi
  if [[ $WHAT != mode1 ]]; then
    bake back --atlas "$O/tex/${g}_atlas.npz" \
      --axes "$O/mode1/$g/${g}_fit_report.json" --inputs "$IN"
    fit mode2
  fi
}
pids=()
one blazer outer wool_blazer > logs/fit_blazer.log 2>&1 & pids+=($!)
one skirt skirt tweed_skirt > logs/fit_skirt.log 2>&1 & pids+=($!)
one shirt top cotton_shirt > logs/fit_shirt.log 2>&1 & pids+=($!)
bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done
[[ $bad == 0 ]] || { tail -n 12 logs/fit_*.log; exit 1; }
echo "fit done"
