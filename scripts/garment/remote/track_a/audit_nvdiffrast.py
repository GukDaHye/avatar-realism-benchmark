#!/usr/bin/env python3
"""Evaluation-only audit: the same O-Voxel result exported by the official to_glb (nvdiffrast + cuBVH) and by uv_bake (neither).

  gpu_lock_h200.sh envs/track_a/bin/python audit_nvdiffrast.py --nvdiffrast-dir vendor/nvdiffrast_eval --cutouts <dir> --out nvdiffrast_audit_runs.json

Four experiments: import and inference without nvdiffrast, to_glb without nvdiffrast, uv_bake, to_glb with nvdiffrast.
nvdiffrast lives in its own directory and is on sys.path for the last experiment only (its licence allows research and evaluation use)."""
import argparse
import importlib
import json
import os
import sys
import time
import traceback

import run_trellis2 as rt  # sets the stubs
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--nvdiffrast-dir", required=True)
ap.add_argument("--cutouts", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--garment", default="skirt")
a = ap.parse_args()
r = {"garment": a.garment, "pipeline": "1024_cascade"}


def attempt(fn):
    t = time.time()
    try:
        return {"ok": True, **(fn() or {}), "sec": round(time.time() - t, 2)}
    except BaseException as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}", "where": traceback.format_exc().strip().splitlines()[-3:-1]}


def fresh_ovoxel():
    for m in [m for m in sys.modules if m.startswith(("o_voxel", "cumesh"))]:
        del sys.modules[m]


# 1. o_voxel as shipped, without nvdiffrast.
saved = {k: v for k, v in sys.modules.items() if k.startswith(("o_voxel", "cumesh"))}
fresh_ovoxel()
r["import_o_voxel_as_shipped_without_nvdiffrast"] = attempt(lambda: importlib.import_module("o_voxel") and None)
fresh_ovoxel()
sys.modules.update(saved)

# 2. Inference without it.
class A:  # noqa: E701
    pipeline, seed, max_num_tokens, faces, texture, cells, turn = "1024_cascade", 42, 49152, 118_000, 4096, 512, 0
with rt.hygiene.staged_job("track_a_audit") as job:
    rt.shutil.copy(f"{a.cutouts}/{a.garment}_front_delit_rgba.png", f"{job}/i.png")
    pipe = rt.load(False)
    mesh, res, sec = rt.infer(pipe, rt.square(f"{job}/i.png"), A)
r["inference_without_nvdiffrast"] = {"ok": True, "sec": round(sec, 2), "resolution": res, "faces": len(mesh.faces),
                                     "nvdiff_modules": [m for m in sys.modules if m.startswith("nvdiff")]}
del pipe
torch.cuda.empty_cache()
kw = dict(attr_volume=mesh.attrs, coords=mesh.coords, attr_layout=mesh.layout, voxel_size=mesh.voxel_size, aabb=[[-0.5] * 3, [0.5] * 3],
          decimation_target=A.faces, texture_size=A.texture, remesh=False)

# 3. The free exporter, keeping its geometry for a texel-level comparison.
d = os.path.join(os.path.dirname(os.path.abspath(a.out)), "audit_free")
os.makedirs(d, exist_ok=True)
r["uv_bake_without_nvdiffrast"] = attempt(lambda: rt.export(mesh, d, A, np.array(rt.Image.open(f"{a.cutouts}/{a.garment}_front_delit_rgba.png"))))

# Packages that were really imported on the inference and export path, with the licence their metadata declares.
from importlib import metadata  # noqa: E402
top = {m.split(".")[0] for m in sys.modules}
dist = metadata.packages_distributions()
r["packages_loaded"] = {}
for x in sorted({d for m in top for d in dist.get(m, [])}):
    md = metadata.metadata(x)
    lic = md.get("License-Expression") or "; ".join(c.split(" :: ")[-1] for c in md.get_all("Classifier") or [] if c.startswith("License")) or (md.get("License") or "").strip().split("\n")[0][:80]
    r["packages_loaded"][x] = {"version": md["Version"], "license": lic or "not declared in metadata"}
with open("/proc/self/maps") as fh:
    r["cubvh_library_loaded_before_official_run"] = "_cubvh" in fh.read()

# 4. nvdiffrast against rasterize_uv on the same charts, then the official to_glb.
sys.path.insert(0, a.nvdiffrast_dir)


def raster_compare():
    import nvdiffrast.torch as dr
    v, f, uv, _ = rt.uv_bake.unwrap(*rt.uv_bake.solid_sheet(mesh.vertices, np.zeros(len(mesh.vertices), int), float(np.ptp(mesh.vertices[:, 0].cpu().numpy())) / 2, A.faces)[:2])
    ours, bary = rt.uv_bake.rasterize_uv(uv, f, A.texture)
    ctx = dr.RasterizeCudaContext()
    pos = torch.cat([uv * 2 - 1, torch.zeros_like(uv[:, :1]), torch.ones_like(uv[:, :1])], -1)[None]
    rast, _ = dr.rasterize(ctx, pos, f.int(), resolution=[A.texture] * 2)
    theirs = rast[0, ..., 3].long() - 1
    both = (ours >= 0) & (theirs >= 0)
    pa = (v[f[ours[both].long()].long()] * bary[both].unsqueeze(-1)).sum(1)
    pb = dr.interpolate(v[None], rast, f.int())[0][0][both]
    e = (pa - pb).norm(dim=1) / mesh.voxel_size
    return {"texels_ours": int((ours >= 0).sum()), "texels_nvdiffrast": int((theirs >= 0).sum()), "coverage_iou": round(float(both.sum() / ((ours >= 0) | (theirs >= 0)).sum()), 5),
            "position_error_voxels_p50_p99": [round(float(torch.quantile(e[::7][:10_000_000], q)), 5) for q in (0.5, 0.99)]}


r["rasterizer_comparison"] = attempt(raster_compare)
fresh_ovoxel()


def official():
    import o_voxel
    g = o_voxel.postprocess.to_glb(mesh.vertices, mesh.faces, **kw)
    m = g.visual.material
    tex, uv = np.array(m.baseColorTexture)[..., :3].astype(float), g.visual.uv
    r["_official_area"] = float(g.area)
    return {"faces": len(g.faces), "surface_mean_base_color": surface_mean(g, tex)}


def surface_mean(g, tex):
    c = g.visual.uv[g.faces].mean(1)
    h, w = tex.shape[:2]
    px = tex[np.clip(((1 - c[:, 1]) * h).astype(int), 0, h - 1), np.clip((c[:, 0] * w).astype(int), 0, w - 1)]
    return np.average(px, axis=0, weights=g.area_faces).round(2).tolist()


r["official_to_glb_with_nvdiffrast"] = attempt(official)
g = rt.trimesh.load(f"{d}/raw.glb", force="mesh", process=False)
r["uv_bake_without_nvdiffrast"]["surface_mean_base_color"] = surface_mean(g, np.array(g.visual.material.baseColorTexture)[..., :3].astype(float))
r["area_ratio_free_to_official"] = round(float(g.area) / r.pop("_official_area", float("nan")), 4)
with open(a.out, "w") as f:
    json.dump(r, f, indent=1)
print(json.dumps(r, indent=1))
