#!/usr/bin/env python3
"""Quick look at one or more meshes (raw .glb or fitted .blend), a row of views per file. Not gate evidence. GPU: run under gpu_lock_h200.sh.
  render-python preview.py --out sheet.png [--views 0,180,90,top] [--clay] [--zoom x,z,span] a.glb b.glb ..."""
import argparse
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..")]
import garment_common as gc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--out", required=True)
ap.add_argument("--views", default="0,180,90,top,bottom")
ap.add_argument("--clay", action="store_true")
ap.add_argument("--zoom")
ap.add_argument("--size", type=int, default=700)
ap.add_argument("--samples", type=int, default=32)
a = ap.parse_args()
rows = []
for path in a.files:
    obs = gc.open_garment(path)
    s = bpy.context.scene
    s.render.engine, s.cycles.device, s.cycles.samples = "CYCLES", os.environ.get("PREVIEW_DEVICE", "GPU"), a.samples
    p = bpy.context.preferences.addons["cycles"].preferences
    p.compute_device_type = "CUDA"
    p.get_devices()
    for d in p.devices:
        d.use = d.type == "CUDA"
    s.render.resolution_x = s.render.resolution_y = a.size
    s.view_settings.view_transform = "Standard"
    w = bpy.data.worlds.new("w")
    s.world = w
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.75, 0.75, 0.75, 1)
    sun = bpy.data.objects.new("k", bpy.data.lights.new("k", "SUN"))
    sun.data.energy = 1.6
    s.collection.objects.link(sun)
    if a.clay:
        m = bpy.data.materials.new("clay")
        nt = m.node_tree
        g, mix = nt.nodes.new("ShaderNodeNewGeometry"), nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.inputs[6].default_value, mix.inputs[7].default_value = (0.6, 0.6, 0.6, 1), (0.7, 0.12, 0.08, 1)  # red = back faces
        nt.links.new(g.outputs["Backfacing"], mix.inputs[0])
        nt.links.new(mix.outputs[2], next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"])
        for o in obs:
            o.data.materials.clear()
            o.data.materials.append(m)
    v = gc.garment_arrays(obs)[0]
    c, span = (v.max(0) + v.min(0)) / 2, np.ptp(v, 0).max() * 1.08
    if a.zoom:
        x, z, k = map(float, a.zoom.split(","))
        c, span = np.array([x, c[1], z]), k
    cam = bpy.data.objects.new("c", bpy.data.cameras.new("c"))
    s.collection.objects.link(cam)
    s.camera = cam
    cam.data.type, cam.data.ortho_scale = "ORTHO", span
    row = []
    for view in a.views.split(","):
        if view in ("top", "bottom"):
            d = Vector((0, -0.35, 1 if view == "top" else -1)).normalized()
        else:
            t = math.radians(float(view))
            d = Vector((math.sin(t), -math.cos(t), 0))
        cam.matrix_world = Matrix.Translation(Vector(c) + d * 5) @ d.to_track_quat("Z", "Y").to_matrix().to_4x4()
        sun.matrix_world = Matrix.Translation(Vector(c) + d * 5) @ (d + Vector((0.6, 0, 0.7))).to_track_quat("Z", "Y").to_matrix().to_4x4()
        s.render.filepath = a.out + ".tmp.png"
        bpy.ops.render.render(write_still=True)
        row.append(np.array(Image.open(s.render.filepath).convert("RGB")))
    rows.append(np.concatenate(row, 1))
os.remove(a.out + ".tmp.png")
Image.fromarray(np.concatenate(rows)).save(a.out)
