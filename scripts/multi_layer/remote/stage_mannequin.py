#!/usr/bin/env python3
"""Put the canonical mannequin under outputs/mannequin and prove that the reused Part 2 files belong to it. CPU, render-python."""
import hashlib
import json
import os
import shutil

import ml_guard  # noqa: F401
import bpy
import numpy as np

GB = "/home/higgs/multi-layer-bench"
SRC, DST = f"{GB}/repo/assets/avatar", f"{GB}/outputs/mannequin"
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()

for n in ("gnm_mannequin.blend", "gnm_mannequin.glb", "gnm_mannequin_params.json", "gnm_mannequin_params.npz"):
    shutil.copyfile(f"{SRC}/{n}", f"{DST}/{n}")
lm = json.load(open(f"{DST}/mannequin_landmarks.json"))
base = np.load(f"{DST}/mannequin_presets.npz")["base"]
frozen = np.load(f"{DST}/gnm_mannequin_params.npz")["vertices"].astype(float)
frozen = np.stack([frozen[:, 0], -frozen[:, 2], frozen[:, 1]], -1)  # glTF axes -> Blender axes
bpy.ops.wm.open_mainfile(filepath=f"{DST}/gnm_mannequin.blend", load_ui=False, use_scripts=False)
obs = [o for o in bpy.data.objects if o.type == "MESH" and len(o.data.vertices) == len(base)]
v = np.empty(base.size, np.float32)
obs[0].data.vertices.foreach_get("co", v)
r = {"blend_sha256_matches_landmarks": sha(f"{DST}/gnm_mannequin.blend") == lm["source_blend_sha256"],
     "body_object": obs[0].name, "vertices": len(base),
     "presets_vs_frozen_params_max_mm": round(float(np.abs(base - frozen).max() * 1000), 5),
     "presets_vs_blend_max_mm": round(float(np.abs(base - v.reshape(-1, 3)).max() * 1000), 5),
     "sha256": {n: sha(f"{DST}/{n}") for n in sorted(os.listdir(DST)) if n != "stage_report.json"}}
json.dump(r, open(f"{DST}/stage_report.json", "w"), indent=1)
print(json.dumps(r, indent=1))
if not (r["blend_sha256_matches_landmarks"] and r["presets_vs_blend_max_mm"] < 0.01 and r["presets_vs_frozen_params_max_mm"] < 0.01):
    raise SystemExit("mannequin files do not belong together")
