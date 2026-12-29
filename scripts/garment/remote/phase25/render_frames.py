#!/usr/bin/env python3
"""Render posed body and garment caches with the /verify look (Cycles CUDA, ACES 2.0 +0.75 EV, neutral HDRI, FOV 40, no denoise).

  render_frames.py --jobs jobs.json        run under gpu_lock_h200.sh

jobs.json: {"body": body_motion_24f.npz, "hdri": path, "samples": n, "shots": [{"garment": fitted.blend or null, "cache": npy
(frames, vertices, 3) in the vertex order of the .blend, "frame": k, "az": deg, "target": [x,y,z], "span": metres,
"size": [w, h], "out": png}]}. The complete skin is rendered: no body mask, so that any clipping stays visible.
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
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "..", "..", "remote")]
import render_garment_verify as rv  # noqa: E402
from render_verify_bpy import FOV, background_level, make_world  # noqa: E402

BODY = "/home/higgs/garment-bench/shared_inputs/mannequin/gnm_mannequin_base.blend"


def set_positions(ob, v):
    if ob.data.shape_keys:
        ob.shape_key_clear()
    ob.data.vertices.foreach_set("co", np.asarray(v, np.float32).ravel())
    ob.data.update()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    a = ap.parse_args()
    with open(a.jobs) as f:
        J = json.load(f)
    bpy.ops.wm.open_mainfile(filepath=BODY, load_ui=False, use_scripts=False)
    body = bpy.data.objects["gnm_mannequin"]
    scene, info = rv.setup(J["samples"])
    tmp = os.path.dirname(os.path.abspath(a.jobs))
    bg, _ = background_level(scene, tmp)
    make_world(scene, J["hdri"], bg)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.sensor_fit, cam.data.angle, cam.data.clip_start = "AUTO", math.radians(FOV), 0.005
    motion = np.load(J["body"])["verts"]
    loaded, caches = {}, {}
    for s in J["shots"]:
        set_positions(body, motion[s["frame"]])
        g = s.get("garment")
        if g and g not in loaded:
            obs = rv.append_garment(g)
            assert len(obs) == 1, obs
            loaded[g] = obs[0]
        for k, o in loaded.items():
            o.hide_render = k != g
        if g:
            if s["cache"] not in caches:
                caches[s["cache"]] = np.load(s["cache"], mmap_mode="r")
            set_positions(loaded[g], caches[s["cache"]][s["frame"]])
        d = s["span"] / 2 / math.tan(math.radians(FOV) / 2)
        cam.matrix_world = rv.camera_matrix(s["target"], s["az"], d)
        scene.render.resolution_x, scene.render.resolution_y = s["size"]
        scene.cycles.samples = s.get("samples", J["samples"])
        scene.render.filepath = s["out"]
        os.makedirs(os.path.dirname(s["out"]), exist_ok=True)
        t = time.time()
        bpy.ops.render.render(write_still=True)
        print(f"[shot] {os.path.basename(s['out'])} {time.time() - t:.1f}s", flush=True)
    with open(a.jobs.replace(".json", "_info.json"), "w") as f:
        json.dump({k: v for k, v in info.items() if k != "view_transforms_available"}, f, indent=1)


if __name__ == "__main__":
    main()
