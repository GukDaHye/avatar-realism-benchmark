#!/usr/bin/env bash
# H200: export again from the saved O-Voxel results (no TRELLIS.2 run). bash reexport.sh <1024|1536> [run_trellis2.py options]
set -euo pipefail
GB=/home/higgs/garment-bench; W=$GB/worktrees/garment-track-a; R=$1; shift; cd "$W"
set -a; . "$GB/.env"; set +a; export PYTHONDONTWRITEBYTECODE=1
scripts/garment/gpu_lock_h200.sh "$GB/envs/track_a/bin/python" scripts/garment/remote/track_a/run_trellis2.py --pipeline ${R}_cascade --cutouts "$GB/shared_inputs/gate1_garment/cutouts" --out outputs/track_a/raw_$R --from-voxels "$@"
# Export time and facts in the telemetry follow the new export; inference numbers stay those of the measured run.
python3 - "$R" <<'E'
import json, sys
t = f"outputs/track_a/telemetry/{sys.argv[1]}.json"
d = json.load(open(t))
for n, g in d["child_stats"]["garments"].items():
    r = json.load(open(f"outputs/track_a/raw_{sys.argv[1]}/{n}/raw_info.json"))
    g.update({k: v for k, v in r.items() if k != "warm_infer_sec"})
json.dump(d, open(t, "w"), indent=2)
E
