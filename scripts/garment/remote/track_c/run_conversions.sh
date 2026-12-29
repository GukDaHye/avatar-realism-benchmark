#!/usr/bin/env bash
# All six Track C conversions, one after the other, for clean timing (H200). Call it through the GPU lock:
#   scripts/garment/gpu_lock_h200.sh scripts/garment/remote/track_c/run_conversions.sh [garment_mode ...]
# Each conversion runs twice in one process (cold, warm). VRAM comes from vram_monitor_h200.py and is copied into <name>_extra.json.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.."
R=scripts/garment/remote
for x in "${@:-blazer_1 blazer_2 skirt_1 skirt_2 shirt_1 shirt_2}"; do for j in $x; do
  g=${j%_*} m=${j#*_}
  o=outputs/track_c/mode$m/$g/conversion
  mkdir -p "$o"
  echo "[$j] load $(cut -d' ' -f1 /proc/loadavg)"
  python3 $R/vram_monitor_h200.py --out-json "$o/vram_conversion.json" --label "track_c_$j" -- \
    render-python $R/track_c/convert.py --garment "$g" --mode "$m" --runs 2 --out "$o" > "$o/convert.log" 2>&1 || { tail -5 "$o/convert.log"; exit 1; }
  render-python - "$o" "${g}_mode$m" <<'P'
import json, sys
o, n = sys.argv[1:]
v = json.load(open(f"{o}/vram_conversion.json"))
print({k: v[k] for k in ("exit_code", "own_process_peak_mib", "peak_vram_mib", "baseline_vram_mib", "gpu_lock_held")})
mine = v["own_process_peak_mib"]  # this job only; the whole-GPU figure also counts the driver baseline
e = json.load(open(f"{o}/{n}_extra.json"))
e["peak_vram_gb"] = None if mine is None else round(mine / 1024, 3)
json.dump(e, open(f"{o}/{n}_extra.json", "w"))
print(n, "cold", e["cold_start_sec"], "warm", e["warm_infer_sec"], "conversion VRAM GB", e["peak_vram_gb"])
P
done; done
