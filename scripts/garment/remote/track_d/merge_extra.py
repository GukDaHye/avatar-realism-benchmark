#!/usr/bin/env python3
"""Adds the inference measurements to <garment>_extra.json (input of /verify --extra-metrics)."""
import argparse
import json

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--garment", required=True), ap.add_argument("--mode", choices=["mode1", "mode2"], required=True), ap.add_argument("--root", required=True)
a = ap.parse_args()
load = lambda p: json.load(open(p))
g, path = a.garment, f"{a.root}/{a.mode}/{a.garment}/{a.garment}_extra.json"
x, vram, info = load(path), load(f"{a.root}/raw/{g}_vram.json"), load(f"{a.root}/raw/{g}_infer.json")
x["atlas_poly_count"], x["raw_poly_count"] = x["raw_poly_count"], info["raw_poly_count"]  # fit_garment.py sees the simplified atlas mesh
x.update(mode="front_only" if a.mode == "mode1" else "front_back", peak_vram_gb=vram["peak_vram_gb"], residual_vram_mib=vram["residual_vram_mib"],
         cold_start_sec=info["cold_start_sec"], warm_infer_sec=info["warm_infer_sec"], native_multi_view=False)
if a.mode == "mode2":
    b = load(f"{a.root}/tex/{g}_mode2_bake.json")
    x["mode2_bake"] = b
    x["cold_start_sec"], x["warm_infer_sec"] = (round(info[k] + b["delta_time_sec"], 2) for k in ("cold_start_sec", "warm_infer_sec"))
    x["delta_vs_mode1"] = {"time_sec": b["delta_time_sec"], "peak_vram_gb": 0.0, "note": "CPU texture bake after the same inference; SAM 2 back segmentation and de-lighting are Gate 1 costs"}
with open(path, "w") as f:
    json.dump(x, f)
