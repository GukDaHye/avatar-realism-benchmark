#!/usr/bin/env python3
"""Local, stdlib only: copies the six web GLBs to final_glbs/ and prints the Track C result tables from metrics.json. Never a verdict.

  python3 scripts/garment/track_c/collect_results.py > outputs/track_c/tables.md
"""
import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
O = os.path.join(ROOT, "outputs", "track_c")
G = ("blazer", "skirt", "shirt")
ROWS = ["cold_start_sec", "warm_infer_sec", "peak_vram_gb", "peak_vram_source", "raw_poly_count", "web_poly_count", "clipping_pct_base", "clipping_pct_max",
        "side_seam_delta_e", "roughness_median", "sheen_weight", "metallic_max", "pbr_channels", "temp_input_residuals", "isolation_clean", "license_flags", "missing_images"]


def show(v):
    return ", ".join(map(str, v)) or "none" if isinstance(v, (list, dict)) else str(v)


m = {}
os.makedirs(f"{O}/final_glbs", exist_ok=True)
for mode in (1, 2):
    for g in G:
        with open(f"{O}/mode{mode}/{g}/metrics.json") as f:
            m[g, mode] = json.load(f)
        shutil.copy(f"{O}/mode{mode}/{g}/conversion/{g}_mode{mode}.glb", f"{O}/final_glbs/")
keys = [(g, k) for g in G for k in (1, 2)]
print("| metric | " + " | ".join(f"{g} M{k}" for g, k in keys) + " |\n|---" * 1 + "|---" * len(keys) + "|")
for r in ROWS:
    print(f"| `{r}` | " + " | ".join(show(m[x].get(r)) for x in keys) + " |")
print(f"| verify render VRAM (GB, whole GPU) | " + " | ".join(show(m[x]["vram_render"]["peak_vram_gb"]) for x in keys) + " |")
print("\n| garment | cold M1 -> M2 (s) | warm M1 -> M2 (s) | VRAM M1 -> M2 (GB) | side seam dE M1 -> M2 |\n|---|---|---|---|---|")
for g in G:
    a, b = m[g, 1], m[g, 2]
    d = lambda k: f"{a[k]} -> {b[k]} ({b[k] - a[k]:+.2f})"
    print(f"| {g} | {d('cold_start_sec')} | {d('warm_infer_sec')} | {d('peak_vram_gb')} | {d('side_seam_delta_e')} |")
