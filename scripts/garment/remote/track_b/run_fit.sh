#!/usr/bin/env bash
# Bake, fit and finish one or more results in parallel (CPU).  run_fit.sh <mode1|mode2> <garment>=<stem below outputs/track_b> ...
# Needs outputs/track_b/<mode>/<garment>/job.json (telemetry and licenses, written by collect_job.py).
set -euo pipefail
GB=/home/higgs/garment-bench WT=/home/higgs/garment-bench/worktrees/garment-track-b
set -a; . "$GB/.env"; set +a
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
cd "$WT"
MODE="$1"; shift
R=scripts/garment/remote
one() {
  local g="$1" stem="outputs/track_b/$2" d="outputs/track_b/$MODE/$1" slot fab m
  case $g in blazer) slot=outer fab=wool_blazer;; skirt) slot=skirt fab=tweed_skirt;; shirt) slot=top fab=cotton_shirt;; esac
  [[ $MODE == mode1 ]] && m=front_only || m=front_back
  mkdir -p "$d/textures"
  local t0=$(date +%s.%N)
  render-python $R/track_b/denoise_obj.py "$stem.obj" "$d/${g}_raw.obj"
  local grade=()
  if [[ $g != skirt ]]; then
    render-python $R/track_b/prepare_top.py --stem "$stem" --obj "$d/${g}_raw.obj" --garment "$g" --out "$d/${g}_raw.obj" --report "$d/${g}_grade.json"
    grade=(--grade "$d/${g}_grade.json")
  fi
  local tp=$(date +%s.%N)
  render-python $R/track_b/bake_panels.py --stem "$stem" --garment "$g" --mode $m --out "$d/textures" "${grade[@]}"
  local t1=$(date +%s.%N)
  render-python $R/track_b/fit_clean_rims.py --raw-mesh "$d/${g}_raw.obj" --slot $slot --fabric $fab --meta "$GB/shared_inputs/gate1_garment/garment_meta.json" \
    --out-blend "$d/$g.blend" --out-glb "$d/$g.glb" --textures-dir "$d/textures"
  render-python $R/track_b/finish_materials.py --blend "$d/$g.blend" --fabric $fab --extra "$d/${g}_extra.json" --job "$d/job.json"
  local t2=$(date +%s.%N)
  echo "{\"prepare_sec\": $(echo "$tp-$t0" | bc), \"bake_sec\": $(echo "$t1-$tp" | bc), \"fit_sec\": $(echo "$t2-$t1" | bc)}" > "$d/cpu_times.json"
}
pids=(); names=()
for x in "$@"; do
  g="${x%%=*}"; mkdir -p "outputs/track_b/$MODE/$g"
  one "$g" "${x#*=}" > "outputs/track_b/$MODE/$g/fit.log" 2>&1 & pids+=($!); names+=("$g")
done
bad=0
for i in "${!pids[@]}"; do wait "${pids[$i]}" || { bad=1; echo "FAILED ${names[$i]}"; tail -12 "outputs/track_b/$MODE/${names[$i]}/fit.log"; }; done
exit $bad
