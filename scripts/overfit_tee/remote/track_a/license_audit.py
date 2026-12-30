#!/usr/bin/env python3
"""Licences of everything on the Track A path, from package metadata and licence files, joined with what the measured runs really loaded.
  envs/trellis2/bin/python -I license_audit.py --telemetry a.json,b.json --contract contract.json --out license_audit_track_a.json"""
import argparse
import glob
import json
import os
from importlib.metadata import distributions

GB = "/home/higgs/garment-tee-bench"
E, V, HUB = f"{GB}/envs/trellis2", f"{GB}/worktrees/track_a/vendor", f"{GB}/cache/hf/hub"


def declared(d):
    m = d.metadata
    lic = m.get("License-Expression") or (m.get("License") or "").strip().split("\n")[0] or " ".join(x.split("::")[-1].strip() for x in m.get_all("Classifier") or [] if x.startswith("License"))
    u = lic.lower()
    if m["Name"].startswith("nvidia-"):  # the CUDA wheels that PyTorch depends on
        return "NVIDIA-CUDA-Runtime"
    if "gnu general" in u or "gpl" in u:
        return lic
    for k in ("MIT-CMU", "MPL-2.0", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "PSF"):
        if k.lower() in u:
            return k
    if m["Name"] == "o_voxel":
        return "MIT"  # vendor/TRELLIS.2/LICENSE
    return "Apache-2.0" if "apache" in u else "MIT" if "mit" in u else "BSD-3-Clause" if any(k in u for k in ("bsd", "enthought", "numpy", "scikit-image", "files: *")) else lic or None


ap = argparse.ArgumentParser()
ap.add_argument("--telemetry", required=True)
ap.add_argument("--contract", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
pol = json.load(open(a.contract))["license_policy"]
runs = {os.path.basename(p)[:-5]: json.load(open(p))["child_stats"] for p in a.telemetry.split(",")}
loaded = sorted({m for r in runs.values() for m in r["loaded_packages"]})
libs = sorted({x for r in runs.values() for x in r["mapped_libraries"]})
pk = []
for d in sorted(distributions(), key=lambda d: d.metadata["Name"].lower()):
    top = {str(f).split("/")[0].removesuffix(".py").split(".")[0] for f in d.files or [] if not str(f).startswith("..")}
    pk.append({"name": d.metadata["Name"], "version": d.version, "license": declared(d), "loaded_in_measured_runs": bool(top & set(loaded))})
rev = lambda n: os.path.basename(glob.glob(f"{HUB}/models--{n.replace('/', '--')}/snapshots/*")[0])
weights = [{"name": "microsoft/TRELLIS.2-4B", "license": "MIT", "source": "model card field 'license: mit'"}, {"name": "microsoft/TRELLIS-image-large", "license": "MIT", "source": "model card; only ss_dec_conv3d_16l8_fp16"},
           {"name": "facebook/dinov3-vitl16-pretrain-lvd1689m", "license": "DINOv3-Commercial", "source": "LICENSE.md of the gated repository: custom DINOv3 License, commercial use allowed, with trade-control and military-use limits"}]
for w in weights:
    w["revision"] = rev(w["name"])
code = [{"name": "microsoft/TRELLIS.2 (code)", "license": "MIT"}, {"name": "O-Voxel (built without postprocess.py)", "license": "MIT"}, {"name": "CuMesh core (built without its BVH extension; bundled xatlas MIT)", "license": "MIT"},
        {"name": "FlexGEMM", "license": "MIT"}, {"name": "Eigen (headers inside O-Voxel)", "license": "MPL-2.0"}, {"name": "gltf-transform", "license": "MIT"}, {"name": "draco3dgltf", "license": "Apache-2.0"},
        {"name": "google/gnm-v4 (body surface)", "license": "Apache-2.0"}, {"name": "facebook/sam2.1-hiera-large (Gate 1 cutout)", "license": "Apache-2.0"},
        {"name": "three.js, react, react-dom, @react-three/fiber", "license": "MIT"},
        {"name": "Blender / bpy 5.2.6 (writes the .blend and renders for /verify; no Blender code in the GLB path)", "license": "GPL-3.0-or-later", "role": "verification_only"}]
banned_files = [os.path.join(d, x) for d, ds, fs in os.walk(E) for x in ds + fs if any(k in x.lower() for k in ("cubvh", "nvdiffrast", "nvdiffrec", "rmbg", "cgal", "plyfile", "easydict"))]
proof = {
    "nvdiffrast": {"installed": any(p["name"] == "nvdiffrast" for p in pk), "loaded": any("nvdiffrast" in m for m in loaded + libs), "how": "not installed; rasterising is plain PyTorch (uv_bake.covered, panels.views)"},
    "cubvh": {"source_present": bool(glob.glob(f"{V}/CuMesh/third_party/cubvh/*")), "library_in_env": any("cubvh" in b.lower() for b in banned_files), "loaded": any("cubvh" in m.lower() for m in loaded + libs), "how": "submodule never fetched, extension removed from CuMesh setup.py, cumesh/bvh.py deleted"},
    "briaai/RMBG-2.0": {"in_weight_cache": bool(glob.glob(f"{HUB}/*RMBG*")), "loaded": any("BiRefNet" in str(r["banned_loaded"]) for r in runs.values()), "how": "trellis2.pipelines.rembg is a stub; the cutout comes from SAM 2.1 (Gate 1)"},
    "CGAL": {"loaded": any("cgal" in m.lower() for m in loaded + libs)}}
allowed = set(pol["allowed_runtime_licenses"])
rt = weights + code + pk
bad = [f"{x['name']}: {x['license']}" for x in rt if x["license"] not in allowed and x.get("role") != "verification_only"]
out = {"weights": weights, "code": code, "packages": pk, "loaded_top_level_modules": loaded, "banned_proof": proof, "banned_names_in_env": banned_files, "banned_loaded_per_run": {k: r["banned_loaded"] for k, r in runs.items()},
       "back_photo_opened_per_run": {k: r["back_photo_opened"] for k, r in runs.items()}, "not_on_allow_list": bad,
       "removed_during_this_task": [{"name": "plyfile", "license": "GPL-3.0-or-later", "why": "imported by o_voxel/io/ply.py; replaced by an empty stub, uninstalled"},
                                    {"name": "easydict", "license": "LGPL-3.0-only", "why": "imported by TRELLIS.2 and o_voxel; replaced by an own 20-line class, uninstalled"}],
       "notes": ["The opencv-python-headless wheel bundles FFmpeg (LGPL-2.1); still images only, never called (as noted in Gate 1).",
                 "The conda-forge cuda-toolkit and compilers are build tools and are not needed at run time.",
                 "DINOv3 is mapped to the contract's id DINOv3-Commercial; its custom licence must be passed on with the weights."],
       "all_runtime_licenses_allowed": not bad, "gate_verdict": None}
with open(a.out, "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps({"not_on_allow_list": bad, "banned_names_in_env": banned_files, "proof": proof}, indent=1))
