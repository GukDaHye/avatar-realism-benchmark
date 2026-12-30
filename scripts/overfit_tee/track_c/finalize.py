#!/usr/bin/env python3
"""After /verify: three more isolated WebGL2 timings per mode and the final_glbs folder (local, stdlib only)."""
import json
import os
import shutil
import statistics
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "overfit_tee", "web_verify"))
import serve_and_capture as web  # noqa: E402

O = os.path.join(ROOT, "outputs", "overfit_tee", "track_c")
runs = {"mode1": [], "mode2": []}
for _ in range(3):
    for m in runs:  # alternating, so that a slow moment does not hit one mode only
        with tempfile.TemporaryDirectory() as d:
            r = web.capture(f"{O}/{m}/track_c_{m}.glb", d, os.path.join(ROOT, "outputs", "mannequin", "gnm_mannequin_base.glb"))
            runs[m].append({"slowest_view_ms": r["r3f_ms_per_frame"], "views_ms": {k: round(v["ms_per_frame_sustained"], 3) for k, v in r["views"].items()}, "renderer": r["renderer"]})
out = {m: {"runs": v, "median_ms_per_frame": round(statistics.median(x["slowest_view_ms"] for x in v), 3)} for m, v in runs.items()}
with open(f"{O}/r3f_timing_3x.json", "w") as f:
    json.dump(out, f, indent=1)
os.makedirs(f"{O}/final_glbs", exist_ok=True)
for m in runs:
    for s, t in ((f"track_c_{m}.glb",) * 2, (f"track_c_{m}.blend",) * 2, ("settled.npz", f"track_c_{m}_settled.npz")):
        shutil.copy2(f"{O}/{m}/{s}", f"{O}/final_glbs/{t}")
print(json.dumps({m: (v["median_ms_per_frame"], [x["slowest_view_ms"] for x in v["runs"]]) for m, v in out.items()}))
