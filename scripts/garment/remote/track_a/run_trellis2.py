#!/usr/bin/env python3
"""TRELLIS.2-4B, one photo -> 3D garment, official weights and precision (bf16 flow models, fp16 decoders), no RMBG-2.0, no nvdiffrast, no cuBVH.

  gpu_lock_h200.sh python3 vram_monitor_h200.py --out-json m.json -- envs/track_a/bin/python run_trellis2.py \\
      --pipeline 1024_cascade --cutouts <dir> --out outputs/track_a/raw_1024 [--low-vram]

One process per resolution: the first garment gives the cold start, then every garment runs again with the models resident in VRAM.
Per garment: raw.glb (UV + native PBR), raw_info.json. The photo copy lives in tmp/inputs during the run only.
"""
import time

T_IMPORT = time.time()
import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import types  # noqa: E402

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ["HF_HUB_OFFLINE"] = "1"  # nothing is downloaded during a measured run
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "phase1"), f"{ROOT}/vendor/TRELLIS.2"]
# o_voxel/__init__ imports postprocess, which imports nvdiffrast at module level although inference never calls it.
sys.modules["o_voxel.postprocess"] = types.ModuleType("o_voxel.postprocess")
# cumesh/__init__ imports cuBVH (NVIDIA non-commercial code). Inference and uv_bake do not use it, so it is never loaded.
sys.modules["cumesh.bvh"] = types.ModuleType("cumesh.bvh")
sys.modules["cumesh.bvh"].cuBVH = None

import numpy as np  # noqa: E402
import torch  # noqa: E402
import trimesh  # noqa: E402
from PIL import Image  # noqa: E402

import hygiene  # noqa: E402
import uv_bake  # noqa: E402

GARMENTS = ("blazer", "skirt", "shirt")
SLEEVED = ("blazer", "shirt")
META = "/home/higgs/garment-bench/shared_inputs/gate1_garment/garment_meta.json"
MODEL = "microsoft/TRELLIS.2-4B"


def process_start():
    with open("/proc/self/stat") as f:
        ticks = int(f.read().rsplit(")", 1)[1].split()[19])
    with open("/proc/uptime") as f:
        return time.time() - (float(f.read().split()[0]) - ticks / os.sysconf("SC_CLK_TCK"))


def square(path):
    """What Trellis2ImageTo3DPipeline.preprocess_image does for an image with alpha: scale, square crop, black background."""
    im = Image.open(path).convert("RGBA")
    s = min(1, 1024 / max(im.size))
    im = im.resize((int(im.width * s), int(im.height * s)), Image.Resampling.LANCZOS)
    ys, xs = np.where(np.array(im)[:, :, 3] > 0.8 * 255)
    cx, cy, h = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, int(max(np.ptp(xs), np.ptp(ys))) // 2
    a = np.array(im.crop((cx - h, cy - h, cx + h, cy + h))).astype(np.float32) / 255
    return Image.fromarray((a[:, :, :3] * a[:, :, 3:] * 255).astype(np.uint8))


def load(low_vram):
    from trellis2.pipelines import Trellis2ImageTo3DPipeline, rembg
    rembg.BiRefNet = lambda **_: None  # briaai/RMBG-2.0 is CC BY-NC: neither downloaded nor constructed
    p = Trellis2ImageTo3DPipeline.from_pretrained(MODEL)
    p.low_vram = low_vram
    p.cuda()
    assert p.rembg_model is None
    return p


def infer(pipe, image, a):
    torch.cuda.synchronize()
    t = time.time()
    mesh, (_, _, res) = pipe.run(image, seed=a.seed, preprocess_image=False, pipeline_type=a.pipeline, return_latent=True, max_num_tokens=a.max_num_tokens)
    torch.cuda.synchronize()
    return mesh[0], res, time.time() - t


def export(mesh, out, a, rgba):
    t = time.time()
    name, shift, sleeves = os.path.basename(out.rstrip("/")), None, None
    if name in SLEEVED:
        view = json.load(open(META))["garments"][name]["views"]["front"]
        half = view["torso_width_below_armpit"] / 2 * float(np.ptp(mesh.vertices[:, 2].cpu().numpy()))
        shift, side, sleeves = uv_bake.separate_sleeves(mesh.vertices, half)
        v, f, rep = uv_bake.solid_sheet(mesh.vertices + shift, side, half, a.faces, a.cells)
    else:
        half = float(np.ptp(mesh.vertices[:, 0].cpu().numpy())) / 2
        v, f, rep = uv_bake.solid_sheet(mesh.vertices, np.zeros(len(mesh.vertices), int), half, a.faces, a.cells)
    rep["sleeve_separation"] = sleeves
    side = uv_bake.facing_scores(mesh, v, f, rgba, shift)
    total = {k: x["colour"] + x["relief"] for k, x in side.items()}
    turn = a.turn if a.turn is not None else (180 if total["180"] > max(total["0"] + 0.15, 0.25) else 0)  # weak scores decide nothing; fit_garment.py also reads the neckline
    v, f, uv, rep["uv_charts"] = uv_bake.unwrap(v, f)
    img, mask = uv_bake.bake(mesh, mesh.vertices, mesh.faces, v, f, uv, a.texture, shift)
    lay = {k: img[:, :, s] for k, s in mesh.layout.items()}
    n = uv_bake.vertex_normals(v, f.long())
    fid = uv_bake.rasterize_uv(uv, f, a.texture)[0].long()
    front = ((n[f[:, 0].long()][:, 1] * (1 if turn == 0 else -1) < -0.5)[fid.clamp(min=0)] & (fid >= 0)).cpu().numpy()
    lay["base_color"], colour = uv_bake.match_colour(lay["base_color"], mask, front, rgba)
    mat = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(lay["base_color"]), metallicFactor=1.0, roughnessFactor=1.0, doubleSided=True,
        metallicRoughnessTexture=Image.fromarray(np.dstack([np.full_like(lay["roughness"], 255), lay["roughness"], lay["metallic"]])))
    # The pose of the photo (sleeves not swung out) is kept for mode2_back.py.
    pose = v if shift is None else v - shift[uv_bake.nearest(mesh.vertices + shift, v)]
    sg = -1 if turn else 1
    p, pose = (np.stack([q[:, 0] * sg, q[:, 2], -q[:, 1] * sg], 1) for q in (v.cpu().numpy(), pose.cpu().numpy()))  # Z up -> glTF Y up, as to_glb
    np.save(f"{out}/photo_pose.npy", pose.astype(np.float32))
    w = uv.cpu().numpy()
    trimesh.Trimesh(p, f.cpu().numpy(), process=False, visual=trimesh.visual.TextureVisuals(uv=np.stack([w[:, 0], 1 - w[:, 1]], 1), material=mat)).export(f"{out}/raw.glb")
    q = lambda x: np.quantile(x[mask] / 255, [0.05, 0.5, 0.95]).round(3).tolist()
    return {"export_sec": round(time.time() - t, 2), "sheet": rep, "export_faces": len(f), "texture_px": a.texture, "texels_filled_fraction": round(float(mask.mean()), 3),
            "native_pbr_p5_p50_p95": {k: q(lay[k]) for k in ("roughness", "metallic", "alpha")}, "colour_match": colour, "facing_scores": side, "turned_deg": turn}


def open_edges(faces):
    e = torch.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2).long(), 1)[0]
    c = torch.unique(e[:, 0] * (int(faces.max()) + 1) + e[:, 1], return_counts=True)[1]
    return {"boundary_edges": int((c == 1).sum()), "non_manifold_edges": int((c > 2).sum()), "edges": len(c)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pipeline", choices=["1024_cascade", "1536_cascade"], required=True)
    ap.add_argument("--cutouts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--garments", default=",".join(GARMENTS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--faces", type=int, default=118_000)
    ap.add_argument("--turn", type=int, choices=[0, 180], help="overrides the automatic front/back decision")
    ap.add_argument("--cells", type=int, default=512, help="grid of the distance shell")
    ap.add_argument("--from-voxels", action="store_true", help="skip TRELLIS.2, export again from <out>/<garment>/ovoxel.pt")
    ap.add_argument("--texture", type=int, default=4096)
    ap.add_argument("--max-num-tokens", type=int, default=49152)
    ap.add_argument("--low-vram", action="store_true", help="official offloading mode: models move to the GPU one after the other")
    ap.add_argument("--timing-only", action="store_true")
    a = ap.parse_args()
    t0 = process_start()
    if a.from_voxels:
        from trellis2.representations import MeshWithVoxel
        for n in a.garments.split(","):
            d = torch.load(f"{a.out}/{n}/ovoxel.pt", weights_only=True, map_location="cuda")
            m = MeshWithVoxel(d["v"], d["f"], [-0.5] * 3, d["voxel_size"], d["coords"].int(), d["attrs"].float() / 255, torch.Size(d["shape"]), {
                "base_color": slice(0, 3), "metallic": slice(3, 4), "roughness": slice(4, 5), "alpha": slice(5, 6)})
            r = json.load(open(f"{a.out}/{n}/raw_info.json")) | export(m, f"{a.out}/{n}", a, np.array(Image.open(f"{a.cutouts}/{n}_front_delit_rgba.png")))
            with open(f"{a.out}/{n}/raw_info.json", "w") as f:
                json.dump(r, f, indent=1)
            print(n, json.dumps(r), flush=True)
        return
    names = a.garments.split(",")
    stats = {"pipeline": a.pipeline, "seed": a.seed, "low_vram": a.low_vram, "max_num_tokens": a.max_num_tokens, "garments": {}}
    with hygiene.staged_job("track_a") as job:
        for n in names:
            shutil.copy(f"{a.cutouts}/{n}_front_delit_rgba.png", f"{job}/{n}.png")
        t1 = time.time()
        pipe = load(a.low_vram)
        torch.cuda.synchronize()
        stats["boot_and_import_sec"], stats["model_load_sec"] = round(t1 - t0, 2), round(time.time() - t1, 2)
        stats["models_resident_gib"] = round(torch.cuda.memory_allocated() / 2**30, 3)
        stats["dtypes"] = {k: sorted({str(p.dtype) for p in m.parameters()}) for k, m in pipe.models.items()}
        images = {n: square(f"{job}/{n}.png") for n in names}
        infer(pipe, images[names[0]], a)
        cold = time.time() - t0
        for n in names:
            torch.cuda.reset_peak_memory_stats()
            mesh, res, sec = infer(pipe, images[n], a)
            r = {"warm_infer_sec": round(sec, 2), "effective_resolution": res, "infer_peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                 "raw_poly_count": len(mesh.faces), "raw_vertices": len(mesh.vertices), "voxels": len(mesh.coords), "raw_topology": open_edges(mesh.faces)}
            if not a.timing_only:
                torch.cuda.reset_peak_memory_stats()
                os.makedirs(f"{a.out}/{n}", exist_ok=True)
                torch.save({"v": mesh.vertices, "f": mesh.faces, "voxel_size": mesh.voxel_size, "coords": mesh.coords.short(), "attrs": (mesh.attrs.clamp(0, 1) * 255).round().byte(),
                            "shape": list(mesh.voxel_shape)}, f"{a.out}/{n}/ovoxel.pt")
                r |= export(mesh, f"{a.out}/{n}", a, np.array(Image.open(f"{job}/{n}.png")))
                r["export_peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
                with open(f"{a.out}/{n}/raw_info.json", "w") as f:
                    json.dump(r, f, indent=1)
            stats["garments"][n] = r
            print(n, json.dumps(r), flush=True)
            del mesh
            torch.cuda.empty_cache()
    stats["temp_input_residuals"] = hygiene.residuals(job)
    stats["nvdiffrast_installed"] = importlib.util.find_spec("nvdiffrast") is not None
    stats["nvdiffrec_installed"] = importlib.util.find_spec("nvdiffrec_render") is not None
    stats["nvdiff_modules_loaded"] = [m for m in sys.modules if m.startswith("nvdiff")]
    with open("/proc/self/maps") as f:
        stats["cubvh_library_loaded"] = "_cubvh" in f.read()
    stats["cold_start_sec"] = round(cold, 2)
    stats["warm_infer_sec"] = round(float(np.mean([g["warm_infer_sec"] for g in stats["garments"].values()])), 2)
    if os.environ.get("GARMENT_STATS_JSON"):
        with open(os.environ["GARMENT_STATS_JSON"], "w") as f:
            json.dump(stats, f)


if __name__ == "__main__":
    main()
