#!/usr/bin/env python3
"""Licences on the Phase 3 path: installed packages and FILES of all env trees and vendored code, plus the modules every job really loaded. envs/warp python.
  license_phase3.py    -> outputs/phase3/license_audit_phase3.json"""
import importlib.metadata as im
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..")]
import ml_guard  # noqa: E402
import ml_hygiene as hy  # noqa: E402

GB = ml_guard.GB
O, V = f"{GB}/outputs/phase3", f"{GB}/vendor/RobustSkinWeightsTransferCode"
policy = json.load(open("specs/multi_layer/contract.json"))["license_policy"]
hit = hy.banned_matcher(policy)
KNOWN = {"warp-lang": "Apache-2.0", "numpy": "BSD-3-Clause", "scipy": "BSD-3-Clause", "pillow": "MIT-CMU"}
OWN = {os.path.splitext(f)[0] for d, _, fs in os.walk("scripts/multi_layer/remote") for f in fs if f.endswith(".py")} | {"rwt_utils", "utils", "igl"}
import sitecustomize  # noqa: E402  (Ubuntu's own file)
RUNTIME = {"cython_runtime": "virtual module of Cython code inside numpy / scipy, no file", "sitecustomize": os.path.realpath(sitecustomize.__file__)}
mod2pkg = im.packages_distributions()

# 1. what the conversion jobs loaded
jobs = {"motion": "body_motion_report.json", "arch_a_rig": "rig.json", "arch_b_warp": "b_stats.json"}
loaded = {}
for j, f in jobs.items():
    mods = json.load(open(f"{O}/work/{f}")).get("loaded_modules")
    if mods is None:
        loaded[j] = "not recorded"
        continue
    loaded[j] = {x: mod2pkg.get(x) or (["this repository"] if x in OWN else ["Python runtime"] if x in RUNTIME else ["UNKNOWN"]) for x in mods if x not in sys.stdlib_module_names}
used = {q for v in loaded.values() if isinstance(v, dict) for ps in v.values() for q in ps} - {"this repository", "Python runtime"}

# 2. trees: package names and file names, nothing skipped
pk = hy.python_licences(f"{GB}/envs")
bad_file = re.compile(r"cgal|copyleft|nvdiffrast|cubvh|robust-weight-transfer|^libigl|^igl$|plyfile|easydict|rmbg", re.I)
files, count = [], {}
for top in (f"{GB}/envs/warp", f"{GB}/envs/prep", f"{GB}/envs/render", f"{GB}/vendor", f"{GB}/tools/draco", f"{GB}/tools/web-build"):
    n = 0
    for r, ds, fs in os.walk(top):
        n += len(fs)
        files += [os.path.join(r, f) for f in ds + fs if bad_file.search(f)]
    count[os.path.relpath(top, GB)] = n
web = json.load(open(f"{GB}/tools/web-build/package.json"))
webpk = []
for n in {**web.get("dependencies", {}), **web.get("devDependencies", {})}:
    p = json.load(open(f"{GB}/tools/web-build/node_modules/{n}/package.json"))
    webpk.append({"name": n, "version": p["version"], "license": p.get("license")})
hits = [{"banned": b, "where": n} for n in [f"{p['env']}: {p['name']}" for p in pk] + [w["name"] for w in webpk] + [x for v in loaded.values() if isinstance(v, dict) for x in v if x != "igl"] for b in hit(n.split(": ")[-1])]
allow = set(policy["allowed_runtime_licenses"])
off = [p for p in used if KNOWN.get(p.lower()) not in allow] + [w["name"] for w in webpk if w["license"] not in allow]
lic = open(f"{V}/LICENSE").read()
git = lambda *a: subprocess.run(["git", "-C", V, *a], capture_output=True, text=True).stdout.strip()
r = {"phase": "3", "license_audit_pass": not hits and not files and not off and "MIT License" in lic and all(isinstance(v, dict) for v in loaded.values()), "banned_packages_found": hits, "banned_file_names_found": files, "files_scanned": count, "used_but_not_on_allow_list": off,
     "loaded_modules_not_stdlib": loaded, "igl_note": "`igl` in arch_a_rig is phase3/geom.py registered under that name (numpy / scipy / Warp CPU); no libigl file exists in any scanned tree",
     "packages_used": [{"name": p["name"], "version": p["version"], "declared": p["license"], "license_used_for_audit": KNOWN.get(p["name"].lower())} for p in pk if p["env"] == "warp" and p["name"] in used],
     "installed_packages_all_envs": pk, "python_runtime_modules": RUNTIME, "web_build_packages": webpk,
     "vendored": [{"name": "rin-23/RobustSkinWeightsTransferCode", "license": "MIT", "commit": git("rev-parse", "HEAD"), "copyright": next(x for x in lic.splitlines() if "Copyright" in x), "use": "utils.py", "utils_py_modified": bool(git("diff", "--stat", "--", "*utils.py")),
                   "removed_from_checkout": "cpp_src (C++ demo whose CMake script would download libigl; never built)"}],
     "node_tools": [{"name": "gltf-transform", "license": "MIT"}, {"name": "draco3dgltf", "license": "Apache-2.0"}, {"name": "Node.js", "license": "MIT"}],
     "verification_only": [{"name": "bpy 5.2.6", "license": "GPL-3.0-or-later", "note": "own env and process: Cycles pictures and the penetration tests. The web assets do not need it."}, {"name": "Google Chrome", "note": "plays the page, not distributed"}],
     "env_roles": {"warp": "conversion (Arch A and Arch B)", "prep": "Gate 1 only, not used in Phase 3", "render": "verification only"},
     "notes": ["The scipy wheel bundles libgfortran / libquadmath (GPL-3.0 with GCC Runtime Library Exception, LGPL-2.1), dynamically linked, unmodified: keep the notices when redistributing.", "The warp-lang wheel contains NVIDIA CUDA runtime parts (NVIDIA-CUDA-Runtime terms).", "No model weights are loaded in Phase 3.", "GNM body: Apache-2.0."]}
json.dump(r, open(f"{O}/license_audit_phase3.json", "w"), indent=1)
print({k: r[k] for k in ("license_audit_pass", "banned_packages_found", "banned_file_names_found", "files_scanned", "used_but_not_on_allow_list")}, sorted(used), webpk)
