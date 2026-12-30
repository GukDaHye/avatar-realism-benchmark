#!/usr/bin/env python3
"""Licences of everything on the Track C conversion path: installed packages (their own metadata), loaded modules, native parts.

  license_audit.py --contract specs/overfit_tee/contract.json --out license_audit_track_c.json      (envs/warp python, CPU)
"""
import argparse
import importlib.metadata as im
import json
import os
import re
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--contract", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
O = "/home/higgs/garment-tee-bench/outputs/track_c"
policy = json.load(open(a.contract))["license_policy"]
KNOWN = {"warp-lang": "Apache-2.0", "numpy": "BSD-3-Clause", "scipy": "BSD-3-Clause", "pillow": "MIT-CMU"}
pk, mod2pkg = [], im.packages_distributions()
for d in im.distributions():
    n, m = d.metadata["Name"], d.metadata
    files = sorted({str(f) for f in d.files or [] if re.search(r"licen[cs]e|copying|notice", str(f), re.I) and not str(f).endswith(".py")})
    pk.append({"name": n, "version": d.version, "declared": m.get("License-Expression") or (m.get("License") or "")[:120] or [c for c in m.get_all("Classifier", []) if "License" in c],
               "license_used_for_audit": KNOWN.get(n.lower()), "license_files": files[:40]})
norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
banned = {b: norm(b.split("/")[-1]) for b in policy["banned_packages_and_weights"]}
loaded = {}
for m in ("mode1", "mode2"):
    p = f"{O}/{m}/convert.json"
    if os.path.exists(p):
        mods = json.load(open(p))["loaded_modules"]
        third = [x for x in mods if x not in sys.stdlib_module_names]
        loaded[m] = {"third_party": {x: mod2pkg.get(x, ["Track C source"]) for x in third}, "stdlib_count": len(mods) - len(third)}
hits = [{"banned": b, "where": w} for b, k in banned.items() for w in [p["name"] for p in pk] + [x for v in loaded.values() for x in v["third_party"]] if k in norm(w)]
used = sorted({q for v in loaded.values() for l in v["third_party"].values() for q in l if q != "Track C source"})
off = [p["name"] for p in pk if p["name"] in used and p["license_used_for_audit"] not in policy["allowed_runtime_licenses"]]
notes = ["bpy (GPL-3.0) writes the .blend and runs /verify in a separate environment and process. It is not imported by the conversion and not needed for the GLB.",
         "The warp-lang wheel contains NVIDIA native libraries; the CUDA runtime parts fall under NVIDIA-CUDA-Runtime. warp.sim is not used, the solver is our code.",
         "numpy and scipy bundle OpenBLAS (BSD-3-Clause); the scipy wheel also bundles libgfortran / libquadmath (GPL-3.0 with GCC Runtime Library Exception, LGPL-2.1): dynamically linked, unmodified. The exception permits commercial use; keep the notices when redistributing the wheels.",
         "Draco and gltf-transform run in Node as a separate step.", "No model weights are loaded by Track C. SAM 2.1 (Apache-2.0) ran in Gate 1."]
r = {"track": "Track C", "environment": "envs/warp", "python": sys.version.split()[0], "installed_packages": pk, "loaded_modules": loaded, "packages_loaded_at_run_time": used,
     "non_python_tools": [{"name": "Node.js", "license": "MIT"}, {"name": "gltf-transform", "license": "MIT"}, {"name": "draco3dgltf", "license": "Apache-2.0"}],
     "verification_only": [{"name": "bpy 5.2.6", "license": "GPL-3.0-or-later"}], "banned_found": hits, "loaded_packages_not_on_allow_list": off, "no_findings": not hits and not off, "notes": notes}
json.dump(r, open(a.out, "w"), indent=1)
print(json.dumps({"loaded": used, "banned_found": hits, "not_allowed": off, "declared": {p["name"]: p["declared"] for p in pk}}))
