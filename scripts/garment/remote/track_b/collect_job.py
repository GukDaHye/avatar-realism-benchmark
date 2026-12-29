#!/usr/bin/env python3
"""Telemetry and licenses for /verify --extra-metrics.  collect_job.py <mode> <garment> <chosen name> <telemetry dir> [<bake/seg delta json>]

Writes outputs/track_b/<mode>/<garment>/job.json. Mode 2 reuses the Mode 1 geometry: the model takes one image, so its GPU cost is the same.
"""
import json
import os
import sys

mode, g, name, tele = sys.argv[1:5]
O = "/home/higgs/garment-bench/worktrees/garment-track-b/outputs/track_b"
v, inf = json.load(open(f"{O}/{tele}/vram.json")), json.load(open(f"{O}/{tele}/inference.json"))
r = inf["jobs"][0]
w = inf["warm_repeats"]
med = lambda k: sorted(x[k] for x in w)[len(w) // 2]
keys = ("patternmaker_sec", "boxmesh_and_uv_sec", "garmentsewer_dpt_sec", "remesh_and_stitch_sec", "total_sec")
core = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "track_b", "licenses_core.json")))
job = {"peak_vram_gb": v["peak_vram_gb"], "residual_vram_mib": v["residual_vram_mib"], "cold_start_sec": v["cold_start_sec"], "warm_infer_sec": v["warm_infer_sec"],
       "warm_breakdown_median_sec": {k: med(k) for k in keys}, "torch_peak_gib": {"patternmaker": max(x["patternmaker_peak_gib"] for x in w), "garmentsewer_with_both_models_loaded": max(x["garmentsewer_peak_gib"] for x in w)},
       "load": inf["load"], "chosen": name, "input_setting": {k: r[k] for k in ("view", "text", "seed")},
       "native_multiview_supported": False, "licenses": [{"name": x["name"], "license": x["license"]} for x in core if x["on_path"]]}
if g == "blazer":
    job["closeup_xz"] = [0.07, 1.04]  # button, front edge and pocket; the default point lies in the open neckline
os.makedirs(f"{O}/{mode}/{g}", exist_ok=True)
json.dump(job, open(f"{O}/{mode}/{g}/job.json", "w"), indent=1)
print(json.dumps({k: job[k] for k in ("peak_vram_gb", "cold_start_sec", "warm_infer_sec", "warm_breakdown_median_sec")}))
