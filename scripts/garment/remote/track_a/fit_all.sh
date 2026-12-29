#!/usr/bin/env bash
# H200: fit garments side by side (CPU) and add the telemetry. bash fit_all.sh <set>...   set: mode1_1024 mode1_1536 mode2 [ONLY=blazer]
set -euo pipefail
GB=/home/higgs/garment-bench; W=$GB/worktrees/garment-track-a; O=$W/outputs/track_a; S=$W/scripts/garment/remote; M=$GB/shared_inputs/gate1_garment/garment_meta.json
set -a; . "$GB/.env"; set +a; cd "$W"
declare -A SLOT=([blazer]=outer [skirt]=skirt [shirt]=top) FAB=([blazer]=wool_blazer [skirt]=tweed_skirt [shirt]=cotton_shirt)
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
pids=()
for set in "$@"; do
  for g in ${ONLY:-blazer skirt shirt}; do
    ( D=$O/$set/$g; mkdir -p "$D"
      case $set in
        mode2) raw=$D/raw_mode2.glb; tel=$O/telemetry/$(cat "$O/mode2/base_resolution.txt").json; ex=(--mode2 "$D/mode2.json");;
        *) r=${set#mode1_}; raw=$O/raw_$r/$g/raw.glb; tel=$O/telemetry/$r.json; ex=();;
      esac
      render-python "$S/phase1/fit_garment.py" --raw-mesh "$raw" --slot ${SLOT[$g]} --fabric ${FAB[$g]} --meta "$M" --keep-existing-materials --rim-trim-mm 4,2 --rim-smooth-mm 10 \
        --out-blend "$D/$g.blend" --out-glb "$D/$g.glb" --licenses "$S/track_a/licenses.json" > "$W/logs/fit_${set}_$g.log" 2>&1 || { echo "FIT FAILED $set $g"; tail -n 12 "$W/logs/fit_${set}_$g.log"; exit 1; }
      python3 "$S/track_a/merge_extra.py" --extra "$D/${g}_extra.json" --telemetry "$tel" --garment $g "${ex[@]}" $(python3 -c "
import json;c=json.load(open('$S/track_a/closeups.json')).get('$g');print('--closeup=%s,%s'%tuple(c) if c else '')")
      echo "fitted $set $g $(python3 -c "import json;print(json.load(open('$D/${g}_fit_report.json'))['seconds'])") s" ) &
    pids+=($!)
  done
done
ok=0; for p in "${pids[@]}"; do wait "$p" || ok=1; done; exit $ok
