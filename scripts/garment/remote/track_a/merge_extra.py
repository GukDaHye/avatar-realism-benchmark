#!/usr/bin/env python3
"""Adds measured TRELLIS.2 telemetry to the <name>_extra.json written by fit_garment.py. Stdlib only.
  merge_extra.py --extra blazer_extra.json --telemetry telemetry/1024.json --garment blazer [--mode2 mode2.json] [--closeup x,z]"""
import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument("--extra", required=True)
ap.add_argument("--telemetry", required=True)
ap.add_argument("--garment", required=True)
ap.add_argument("--mode2")
ap.add_argument("--closeup")
a = ap.parse_args()
e, t = json.load(open(a.extra)), json.load(open(a.telemetry))
c = t["child_stats"]
g = c["garments"][a.garment]
e.update(peak_vram_gb=t["peak_vram_gb"], own_process_peak_vram_mib=t["own_process_peak_mib"], residual_vram_mib=t["residual_vram_mib"],
         cold_start_sec=t["cold_start_sec"], warm_infer_sec=g["warm_infer_sec"], export_sec=g["export_sec"], raw_poly_count=g["raw_poly_count"],
         pipeline=c["pipeline"], effective_resolution=g["effective_resolution"], nvdiffrast_used=bool(c["nvdiff_modules_loaded"]), mode="front_only")
if a.mode2:
    m = json.load(open(a.mode2))
    e.update(mode="front_back", mode2=m)
if a.closeup:
    e["closeup_xz"] = [float(x) for x in a.closeup.split(",")]
json.dump(e, open(a.extra, "w"))
