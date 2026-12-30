#!/usr/bin/env python3
"""extra.json for /verify and gate3_run.json for the report, from the logs of run_gate3.sh. Standard library only: gate3_extra.py <gate3 dir>"""
import json
import os
import sys

G = sys.argv[1]
load = lambda p: json.load(open(os.path.join(G, p)))
CASES = {"3a": "gate3_3layer_untucked", "3b": "gate3_3layer_tucked_in"}
RUNTIME = [("warp-lang", "Apache-2.0"), ("numpy", "BSD-3-Clause"), ("scipy", "BSD-3-Clause"), ("pillow", "MIT-CMU"), ("CPython", "PSF"), ("CUDA runtime in the Warp wheel", "NVIDIA-CUDA-Runtime"),
           ("google/gnm-v4 body surface", "Apache-2.0"), ("gltf-transform", "MIT"), ("draco3dgltf", "Apache-2.0"), ("Node.js", "MIT"), ("facebook/sam2.1-hiera-large (Gate 1 inputs)", "Apache-2.0"),
           ("three.js, react, react-dom, @react-three/fiber (viewer)", "MIT")]
d, v, x = load("states/drape3.json"), load("vram_drape.json"), load("vram_export.json")
res = max(v["residual_vram_own_mib"], x["residual_vram_own_mib"])
E = {c: load(f"{p}/export.json") for c, p in CASES.items()}
for c, p in CASES.items():
    json.dump({"note": "cold and warm times and VRAM of the Warp run that settles the blazer over both frozen Gate 2 outfits, one after the other",
               **{k: v[k] for k in ("peak_vram_own_gb", "peak_vram_gpu_gb")}, "residual_vram_own_mib": res, "cold_start_sec": d["cold_start_sec"], "warm_infer_sec": d["warm_infer_sec"],
               "lettering_xyz": E[c]["lettering_xyz"], "loaded_modules": sorted({*d["loaded_modules"], *E[c]["loaded_modules"]}),
               "licenses": [{"name": n, "license": l} for n, l in RUNTIME] + [{"name": "Blender / bpy 5.2.6 (.blend authoring, masks and /verify)", "license": "GPL-3.0-or-later", "role": "verification_only"}]},
              open(os.path.join(G, p, "extra.json"), "w"), indent=1)
json.dump({"drape": {k: q for k, q in d.items() if k != "loaded_modules"}, "vram_drape": v, "vram_export": x, "export": {CASES[c]: {k: q for k, q in e.items() if k != "loaded_modules"} for c, e in E.items()},
           "gate2_sha256_unchanged": load("gate2_unchanged.json")}, open(os.path.join(G, "gate3_run.json"), "w"), indent=1)
print(json.dumps({"cold_sec": d["cold_start_sec"], "warm_sec": d["warm_infer_sec"], "cold_layers": d["cold_layers_sec"], "warm_layers": d["warm_layers_sec"], "vram_own_gb": v["peak_vram_own_gb"], "residual_mib": res}))
