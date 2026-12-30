#!/usr/bin/env python3
"""Licences of everything on the Phase 2.5 path. envs/phase25 python.   license_phase25.py   writes license_audit_phase25.json"""
import importlib.metadata as im
import json
import os
import re
import subprocess
import sys

GB = "/home/higgs/garment-tee-bench"
O, V = f"{GB}/outputs/phase25", f"{GB}/worktrees/phase25/vendor/RobustSkinWeightsTransferCode"
policy = json.load(open("specs/overfit_tee/contract.json"))["license_policy"]
KNOWN = {"warp-lang": "Apache-2.0", "numpy": "BSD-3-Clause", "scipy": "BSD-3-Clause", "pillow": "MIT-CMU"}
OWN = {os.path.splitext(f)[0] for d in ("phase25", "track_c") for f in os.listdir(f"scripts/overfit_tee/remote/{d}")} | {"rwt_utils", "utils", "igl"}
import sitecustomize  # noqa: E402  (Ubuntu's own file; the path is recorded)
INTERPRETER = {"cython_runtime": "virtual module made by Cython code inside numpy / scipy, no file", "sitecustomize": os.path.realpath(sitecustomize.__file__)}
assert INTERPRETER["sitecustomize"].startswith(("/usr/lib/python3", "/etc/python3")), INTERPRETER
mod2pkg, stats = im.packages_distributions(), {"physics1": "rwt_stats.json", "physics2": "warp_stats.json"}
pk = [{"name": d.metadata["Name"], "version": d.version, "declared": d.metadata.get("License-Expression") or (d.metadata.get("License") or "")[:120] or [c for c in d.metadata.get_all("Classifier", []) if "License" in c], "license_used_for_audit": KNOWN.get(d.metadata["Name"].lower())} for d in im.distributions()]
loaded = {}
for m, f in stats.items():
    mods = [x for x in json.load(open(f"{O}/work/{f}"))["loaded_modules"] if x not in sys.stdlib_module_names]
    loaded[m] = {x: mod2pkg.get(x) or (["this repository"] if x in OWN else ["Python runtime"] if x in INTERPRETER else ["UNKNOWN"]) for x in mods}
norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
banned = {b: norm(b.split("/")[-1]) for b in policy["banned_packages_and_weights"]}
web = json.load(open(f"{GB}/tools/web-build/package.json"))
webpk = []
for n in {**web.get("dependencies", {}), **web.get("devDependencies", {})}:
    p = json.load(open(f"{GB}/tools/web-build/node_modules/{n}/package.json"))
    webpk.append({"name": n, "version": p["version"], "license": p.get("license")})
names = [p["name"] for p in pk] + [w["name"] for w in webpk] + [x for v in loaded.values() for x in v if x != "igl"]
hits = [{"banned": b, "where": n} for b, k in banned.items() for n in names if k in norm(n)]
gpl = [os.path.join(r, f) for top in (f"{GB}/envs/phase25", f"{GB}/worktrees/phase25") for r, ds, fs in os.walk(top) for f in ds + fs if re.search(r"cgal|copyleft|nvdiffrast|cubvh|robust-weight-transfer", f, re.I)]
allow = set(policy["allowed_runtime_licenses"])
used = {q for v in loaded.values() for l in v.values() for q in l} - {"this repository", "Python runtime"}
off = [p["name"] for p in pk if p["name"] in used and p["license_used_for_audit"] not in allow] + [w["name"] for w in webpk if w["license"] not in allow] + (["UNKNOWN"] if "UNKNOWN" in used else [])
lic = open(f"{V}/LICENSE").read()
head = subprocess.run(["git", "-C", V, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
mit = "MIT License" in lic
r = {"phase": "2.5", "license_audit_pass": not hits and not gpl and not off and mit, "banned_found": hits, "files_named_like_banned_code": gpl, "used_but_not_on_allow_list": off,
     "installed_packages": pk, "loaded_modules_not_stdlib": loaded, "python_runtime_modules": INTERPRETER, "web_build_packages": webpk,
     "vendored": [{"name": "rin-23/RobustSkinWeightsTransferCode", "license": "MIT" if mit else "CHECK", "commit": head, "copyright": next(x for x in lic.splitlines() if "Copyright" in x), "use": "utils.py, unmodified"}],
     "node_tools": [{"name": "gltf-transform", "license": "MIT"}, {"name": "draco3dgltf", "license": "Apache-2.0"}, {"name": "Node.js", "license": "MIT"}],
     "verification_only": [{"name": "bpy 5.2.6", "license": "GPL-3.0-or-later", "note": "renders and the clipping test, separate environment and process; not needed for the assets"}, {"name": "Google Chrome", "note": "plays the page; not distributed"}],
     "removed": [{"name": "libigl 2.6.3", "reason": "the wheel ships igl/copyleft/cgal (CGAL, GPL-3.0). Uninstalled; geom.py supplies the few functions, module name igl in loaded_modules is that stand-in"}],
     "not_used": ["sentfromspacevr/robust-weight-transfer (GPL-3.0)", "nvdiffrast", "cuBVH", "RMBG-2.0", "warp.sim"],
     "notes": ["scipy wheel bundles libgfortran / libquadmath (GPL-3.0 with GCC Runtime Library Exception, LGPL-2.1), dynamically linked, unmodified; keep notices when redistributing.", "warp-lang wheel contains NVIDIA CUDA runtime parts (NVIDIA-CUDA-Runtime terms).", "No model weights are loaded in Phase 2.5."]}
json.dump(r, open(f"{O}/license_audit_phase25.json", "w"), indent=1)
print({k: r[k] for k in ("license_audit_pass", "banned_found", "files_named_like_banned_code", "used_but_not_on_allow_list")}, sorted(used), webpk)
