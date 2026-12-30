#!/usr/bin/env python3
"""Cycles frames of posed body + tee with the /verify look (tee studio HDRI, ACES 2.0 +0.75 EV, FOV 40, CUDA, no denoise).

  render_dynamic.py --out <dir> --set strip|look [--methods rwt,warp] [--samples n] [--size w,h]     run under gpu_lock_h200.sh

The tee is the winner's .blend (materials, 1.4 mm solidify); only its vertex positions come from <work>/<method>_dense.npy.
The complete skin is rendered, no body mask: clipping would be visible.
"""
import argparse
import json
import math
import os
import sys
import time

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..")]
import render_tee_verify as rt  # noqa: E402
from render_tee_verify import rg, rv, tc  # noqa: E402

GB = "/home/higgs/garment-tee-bench"
OUT = f"{GB}/outputs/phase25"
HDRI = f"{GB}/cache/tee_studio_ea24b1988fa4.exr"  # the HDRI of the Gate 2 renders
UP = dict(target=(0, -0.01, 1.10), span=1.42)
WIDE = dict(target=(0, -0.01, 1.14), span=1.62)
STRIP = [("f00_front", 0, 0, UP), ("f04_front", 4, 0, WIDE), ("f04_oblique", 4, -40, WIDE), ("f10_front", 10, -30, UP), ("f14_front", 14, 30, UP), ("f18_front", 18, 0, UP), ("f22_front", 22, 0, UP),
         ("f04_back", 4, 180, WIDE), ("f10_back", 10, 180, UP), ("f18_back", 18, 180, UP)]
LOOK = [(f"look_{k:02d}_{n}", k, az, WIDE) for k in range(1, 24, 2) for n, az in (("front", 0), ("back", 160))]


def set_positions(ob, v):
    if ob.data.shape_keys:
        ob.shape_key_clear()
    ob.data.vertices.foreach_set("co", np.asarray(v, np.float32).ravel())
    ob.data.update()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", default="strip")
    ap.add_argument("--methods", default="rwt,warp")
    ap.add_argument("--samples", type=int, default=192)
    ap.add_argument("--size", default="900,1125")
    ap.add_argument("--only")
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=tc.BODY_BLEND, load_ui=False, use_scripts=False)
    scene, info = rg.setup(a.samples)
    tee, = rg.append_garment(f"{GB}/outputs/track_c/mode2/track_c_mode2.blend")
    body = max((o for o in scene.objects if o.type == "MESH" and o is not tee), key=lambda o: len(o.data.vertices))
    motion = np.load(f"{OUT}/work/body_motion.npz")["verts"]
    assert len(body.data.vertices) == motion.shape[1], (body.name, len(body.data.vertices))
    co = np.empty(3 * motion.shape[1], np.float32)
    body.data.vertices.foreach_get("co", co)
    assert np.abs(co.reshape(-1, 3) - motion[0]).max() < 1e-4, "body vertex order"
    others = [o.name for o in scene.objects if o.type == "MESH" and o not in (tee, body)]
    rv.BG_SRGB = rt.BG_SRGB
    bg, _ = rv.background_level(scene, a.out)
    rv.make_world(scene, HDRI, bg)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.sensor_fit, cam.data.angle, cam.data.clip_start = "AUTO", math.radians(rt.FOV), 0.005
    scene.render.resolution_x, scene.render.resolution_y = map(int, a.size.split(","))
    shots = {"strip": STRIP, "look": LOOK}[a.set]
    for m in a.methods.split(","):
        X = np.load(f"{OUT}/work/{m}_dense.npy", mmap_mode="r")
        for name, k, az, v in shots:
            if a.only and name not in a.only.split(","):
                continue
            set_positions(body, motion[k]), set_positions(tee, X[k])
            cam.matrix_world = rt.camera_matrix(v["target"], az, 0, v["span"] / 2 / math.tan(math.radians(rt.FOV) / 2))
            scene.render.filepath = f"{a.out}/{m}_{name}.png"
            bpy.ops.render.render(write_still=True)
    info.update(samples=a.samples, exposure_ev=rv.EXPOSURE_EV, fov_deg=rt.FOV, hdri=os.path.basename(HDRI), denoise=False, size=a.size, other_meshes=others, total_sec=round(time.time() - t0, 1))
    info.pop("view_transforms_available", None)
    with open(f"{a.out}/render_info_{a.set}.json", "w") as f:
        json.dump(info, f, indent=1)
    print("[rendered]", info)


if __name__ == "__main__":
    main()
