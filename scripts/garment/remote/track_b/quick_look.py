#!/usr/bin/env python3
"""Fast CPU look at fitted garments while the GPU is busy. Not evidence: use /verify for that.  quick_look.py out.png a.blend [b.blend ...]"""
import math
import os
import sys

import bpy  # noqa: F401  first
import cv2
import numpy as np

SH = "/home/higgs/garment-bench/shared_inputs/mannequin/gnm_mannequin_base.glb"
rows = []
for path in sys.argv[2:]:
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(path))
    g = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    bpy.ops.import_scene.gltf(filepath=SH)
    z = np.concatenate([[(o.matrix_world @ v.co).z for v in o.data.vertices] for o in g])
    lo, hi = z.min(), z.max()
    s = bpy.context.scene
    s.render.engine, s.cycles.device, s.cycles.samples, s.cycles.use_denoising = "CYCLES", "CPU", 24, True
    s.render.threads_mode, s.render.threads = "FIXED", 16
    s.render.resolution_x, s.render.resolution_y = 460, 620
    s.view_settings.exposure = 0.75
    w = bpy.data.worlds.new("w")
    s.world = w
    w.color = (0.5, 0.5, 0.5)
    if w.node_tree:
        w.node_tree.nodes["Background"].inputs[0].default_value = (0.45, 0.45, 0.45, 1)
    for a, e in ((-50, 3.0), (60, 1.2), (180, 2.0)):
        l = bpy.data.objects.new("l", bpy.data.lights.new("l", "SUN"))
        l.data.energy, l.data.angle = e, 0.3
        l.rotation_euler = (math.radians(55), 0, math.radians(a))
        s.collection.objects.link(l)
    cam = bpy.data.objects.new("c", bpy.data.cameras.new("c"))
    cam.data.type, cam.data.ortho_scale = "ORTHO", (hi - lo) * 1.12 / float(os.environ.get("ZOOM", 1))
    s.collection.objects.link(cam)
    s.camera = cam
    row = []
    for az in map(int, os.environ.get("AZ", "0,45,90,180").split(",")):
        r = math.radians(az)
        cam.location = (3 * math.sin(r), -3 * math.cos(r), (lo + hi) / 2 + float(os.environ.get("UP", 0)))
        cam.rotation_euler = (math.pi / 2, 0, r)
        s.render.filepath = f"/home/higgs/garment-bench/tmp/tb_look_{os.getpid()}.png"
        bpy.ops.render.render(write_still=True)
        row.append(cv2.imread(s.render.filepath)[..., :3])
        os.remove(s.render.filepath)
    rows.append(np.hstack(row))
cv2.imwrite(sys.argv[1], np.vstack(rows))
