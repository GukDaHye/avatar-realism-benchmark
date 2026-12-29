#!/usr/bin/env python3
"""Orthographic front view of the bare mannequin on white, 1.9 m = 1024 px, feet 0.1 m above the lower edge.  render_mannequin_front.py out.png (CPU)"""
import math
import os
import sys

import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath="/home/higgs/garment-bench/shared_inputs/mannequin/gnm_mannequin_base.glb")
s = bpy.context.scene
s.render.engine, s.cycles.device, s.cycles.samples, s.cycles.use_denoising = "CYCLES", "CPU", 32, True
s.render.resolution_x = s.render.resolution_y = 1024
s.view_settings.view_transform = "Standard"
s.render.film_transparent = True
w = bpy.data.worlds.new("w")
s.world = w
w.color = (0.6, 0.6, 0.6)
l = bpy.data.objects.new("l", bpy.data.lights.new("l", "SUN"))
l.data.energy, l.rotation_euler = 2.5, (math.radians(50), 0, math.radians(-30))
c = bpy.data.objects.new("c", bpy.data.cameras.new("c"))
c.data.type, c.data.ortho_scale = "ORTHO", 1.9
c.location, c.rotation_euler = (0, -4, 0.85), (math.pi / 2, 0, 0)
s.collection.objects.link(l), s.collection.objects.link(c)
s.camera = c
s.render.filepath = os.path.abspath(sys.argv[1])
bpy.ops.render.render(write_still=True)
