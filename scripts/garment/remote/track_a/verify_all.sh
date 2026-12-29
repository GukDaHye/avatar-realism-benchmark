#!/usr/bin/env bash
# H200: /verify (run_garment_verify.py, the server half of scripts/garment/verify_garment.py) without copying files back and forth.
# bash verify_all.sh <set>... [ONLY=blazer] [EXTRA="--only full_front --samples 32"]. Metrics run on the CPU side by side, renders queue on the GPU lock.
set -euo pipefail
GB=/home/higgs/garment-bench; W=$GB/worktrees/garment-track-a; O=$W/outputs/track_a
set -a; . "$GB/.env"; set +a; cd "$W"
declare -A SLOT=([blazer]=outer [skirt]=skirt [shirt]=top) FAB=([blazer]=wool_blazer [skirt]=tweed_skirt [shirt]=cotton_shirt)
pids=()
for set in "$@"; do for g in ${ONLY:-blazer skirt shirt}; do
  D=$O/$set/$g; mkdir -p "$D/verify"; rm -f "$D"/verify/renders/*.png
  render-python scripts/garment/remote/run_garment_verify.py --garment "$D/$g.blend" --web-glb "$D/$g.glb" --slot ${SLOT[$g]} --fabric ${FAB[$g]} --name "${g}_$set" --track A \
    --contract "$W/specs/garment_contract.json" --extra-metrics "$D/${g}_extra.json" --out "$D/verify" ${EXTRA:-} > "logs/verify_${set}_$g.log" 2>&1 &
  pids+=($!)
done; done
ok=0; for p in "${pids[@]}"; do wait "$p" || ok=1; done; [ $ok = 0 ] || tail -n 6 logs/verify_*.log; exit $ok
