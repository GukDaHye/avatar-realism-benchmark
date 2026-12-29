#!/usr/bin/env bash
# H200: locked and monitored preprocessing of all photos, then the review sheet.  bash run_preprocess.sh [out_dir]
set -euo pipefail
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; G="$H/../.."; GB=/home/higgs/garment-bench
OUT="${1:-$GB/repo/outputs/gate1_garment}"; mkdir -p "$OUT"
export PYTHONDONTWRITEBYTECODE=1
"$G/gpu_lock_h200.sh" python3 "$G/remote/vram_monitor_h200.py" --out-json "$OUT/_vram.json" --label sam2_preprocess --timeout-sec 1800 -- \
  "$GB/envs/prep/bin/python" "$H/preprocess_garments.py" --out "$OUT"
python3 -I - "$OUT" <<'PY'
import json, os, sys
o = sys.argv[1]
m, v = json.load(open(f"{o}/preprocess_metrics.json")), json.load(open(f"{o}/_vram.json"))
v.pop("command", None); v.pop("child_stats", None)
m["vram"] = v
json.dump(m, open(f"{o}/preprocess_metrics.json", "w"), indent=1)
os.remove(f"{o}/_vram.json")
PY
"$GB/envs/prep/bin/python" "$H/build_preprocess_sheet.py" "$OUT" "$GB/repo/assets/samples"
