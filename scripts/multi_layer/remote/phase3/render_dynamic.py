#!/usr/bin/env python3
"""Cycles frames of the posed body and the three garments with the /verify look (studio HDRI 5600K, ACES 2.0 +0.75 EV, FOV 40, CUDA, no denoise).

  render_dynamic.py --out <dir> [--arch a,b] [--only f04_front,...] [--samples n] [--scale 1.0]      run under gpu_lock_h200.sh

The garments are the Gate 3 .blend files (materials, solidify, sewn-on pieces); only vertex positions change. Nothing is masked: the complete
skin and all cloth are in the picture, so a poke through any layer would be visible.
"""
import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import render_ml_verify as rm  # noqa: E402
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from render_ml_verify import mc, rg, rv  # noqa: E402

GB = mc.GB
WORK, STATES = f"{GB}/outputs/phase3/work", f"{GB}/outputs/gate3/states"
FULL = dict(target=(0, -0.02, 0.86), span=1.86, size=(900, 1200))
WIDE = dict(target=(0, -0.02, 0.90), span=2.02, size=(900, 1200))
ARM = dict(target=(0.23, -0.02, 1.27), span=0.74, size=(900, 1200))
SHOTS = {"f00_front": (0, 0, 0, FULL), "f04_front": (4, 0, 0, WIDE), "f04_armpit": (4, 38, -22, ARM), "f10_front": (10, 28, 0, FULL), "f14_front": (14, -28, 0, FULL), "f18_front": (18, 0, 0, FULL), "f22_front": (22, 0, 0, FULL),
         "f04_back": (4, 180, 0, WIDE), "f10_back": (10, 180, 0, FULL), "f18_back": (18, 180, 0, FULL), **{f"look_{k:02d}": (k, 20 if k % 2 else -20, 0, WIDE) for k in range(24)}, **{f"side_{k:02d}": (k, 90, 0, FULL) for k in range(24)},
         "f04_armpit_r": (4, -38, -22, dict(ARM, target=(-0.23, -0.02, 1.27))), "f04_chest": (4, 0, 0, dict(target=(0, -0.05, 1.20), span=0.8, size=(1000, 1000))), "f18_chest": (18, 0, 0, dict(target=(0, -0.05, 1.20), span=0.8, size=(1000, 1000))),
         "f10_waist": (10, 20, 0, dict(target=(0, -0.05, 0.95), span=0.7, size=(1000, 1000))), "f14_waist": (14, -20, 0, dict(target=(0, -0.05, 0.95), span=0.7, size=(1000, 1000)))}
STRIP = list(SHOTS)[:10]


def set_positions(ob, v):
    if ob.data.shape_keys:
        ob.shape_key_clear()
    assert len(ob.data.vertices) == len(v), (ob.name, len(ob.data.vertices), len(v))
    ob.data.vertices.foreach_set("co", np.asarray(v, np.float32).ravel())
    ob.data.update()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default="a,b")
    ap.add_argument("--only")
    ap.add_argument("--samples", type=int, default=160)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--without", default="", help="layers to leave out")
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=mc.BODY_BLEND, load_ui=False, use_scripts=False)
    scene, info = rg.setup(a.samples)
    layer = {k: rg.append_garment(f"{STATES}/case3b_{k}.blend") for k in mc.LAYERS if k not in a.without.split(",")}
    mine = [o for obs in layer.values() for o in obs]
    motion = np.load(f"{WORK}/body_motion.npz")["verts"]
    body = max((o for o in scene.objects if o.type == "MESH" and o not in mine), key=lambda o: len(o.data.vertices))
    co = np.empty(3 * motion.shape[1], np.float32)
    body.data.vertices.foreach_get("co", co)
    assert np.abs(co.reshape(-1, 3) - motion[0]).max() < 1e-4, "body vertex order"
    others = [o.name for o in scene.objects if o.type == "MESH" and o not in mine and o is not body]
    rv.BG_SRGB = rm.BG_SRGB
    bg, _ = rv.background_level(scene, a.out)
    hdri = f"{GB}/cache/studio_ea24b1988fa4.exr"
    rv.make_world(scene, hdri, bg)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.sensor_fit, cam.data.angle, cam.data.clip_start = "AUTO", math.radians(rm.FOV), 0.005
    names = a.only.split(",") if a.only else STRIP
    for m in a.arch.split(","):
        X = {k: np.load(f"{WORK}/{m}_{k}_dense.npy", mmap_mode="r") for k in layer}
        for name in names:
            k, az, el, v = SHOTS[name]
            set_positions(body, motion[k])
            for n, obs in layer.items():
                o0 = 0
                for ob in sorted(obs, key=lambda o: "trim" in o.name):                       # shell first, then its sewn-on pieces
                    c = len(ob.data.vertices)
                    set_positions(ob, X[n][k][o0:o0 + c])
                    o0 += c
                assert o0 == X[n].shape[1], n
            cam.matrix_world = rm.camera_matrix(v["target"], az, el, v["span"] / 2 / math.tan(math.radians(rm.FOV) / 2))
            scene.render.resolution_x, scene.render.resolution_y = (int(q * a.scale) for q in v["size"])
            scene.render.filepath = f"{a.out}/{m}_{name}.png"
            bpy.ops.render.render(write_still=True)
    info.update(samples=a.samples, exposure_ev=rv.EXPOSURE_EV, fov_deg=rm.FOV, hdri=os.path.basename(hdri), denoise=False, masked=False, other_meshes=others, arch=a.arch, shots=names, total_sec=round(time.time() - t0, 1), loaded_modules=sorted({x.split(".")[0] for x in sys.modules if not x.startswith("_")}))
    info.pop("view_transforms_available", None)
    with open(f"{a.out}/render_info_{a.arch.replace(',', '')}.json", "w") as f:
        json.dump(info, f, indent=1)
    print("[rendered]", {k: v for k, v in info.items() if k != "loaded_modules"})


if __name__ == "__main__":
    main()
