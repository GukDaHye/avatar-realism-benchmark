#!/usr/bin/env python3
"""settled.npz + textures -> the .blend that /verify measures and renders. Authoring for verification only (bpy, render-python).

Inner surface = the simulated surface; 1.4 mm solid cloth outside it, Edge Split 50 degrees, plain cloth on the inside.
"""
import argparse

import bpy
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--blend", required=True)
a = ap.parse_args()
z = np.load(f"{a.dir}/settled.npz")
bpy.ops.wm.read_factory_settings(use_empty=True)


def image(name, file, srgb):
    im = bpy.data.images.load(f"{a.dir}/textures/{file}")
    im.name = name
    im.colorspace_settings.name = "sRGB" if srgb else "Non-Color"
    im.pack()
    return im


base, orm, sheen = image("tee_base_color", "tee_base_color_4k.png", True), image("tee_orm", "tee_orm.png", False), image("tee_sheen_weight", "tee_sheen_weight.png", False)
knit, rib = image("tee_jersey_normal", "tee_jersey_normal.png", False), image("tee_rib_normal", "tee_rib_normal.png", False)
inside = bpy.data.images.new("tee_inside", 64, 64)
inside.pixels.foreach_set(np.tile(np.array([0.820, 0.817, 0.812, 1], np.float32), 64 * 64))
inside.pack()


def material(name, colour, normal, strength, outer):
    m = bpy.data.materials.new(name)
    N, L = m.node_tree.nodes.new, m.node_tree.links.new
    b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    for k, v in {"Metallic": 0.0, "Specular IOR Level": 0.2, "Sheen Weight": 0.28, "Sheen Roughness": 0.65}.items():
        b.inputs[k].default_value = v

    def tex(im, uv):
        t, u = N("ShaderNodeTexImage"), N("ShaderNodeUVMap")
        t.image, u.uv_map = im, uv
        L(u.outputs[0], t.inputs["Vector"])
        return t
    L(tex(colour, "UVMap").outputs["Color"], b.inputs["Base Color"])
    s = N("ShaderNodeSeparateColor")
    L(tex(orm, "UVMap").outputs["Color"], s.inputs[0])
    L(s.outputs["Green"], b.inputs["Roughness"])
    if outer:
        L(tex(sheen, "UVMap").outputs["Color"], b.inputs["Sheen Weight"])
    n = N("ShaderNodeNormalMap")
    n.uv_map, n.inputs["Strength"].default_value = "UVKnit", strength
    L(tex(normal, "UVKnit").outputs["Color"], n.inputs["Color"])
    L(n.outputs[0], b.inputs["Normal"])
    return m


me = bpy.data.meshes.new("overfit_tee")
me.from_pydata(z["vertices"].tolist(), [], z["quads"].tolist())
ob = bpy.data.objects.new("overfit_tee", me)
bpy.context.scene.collection.objects.link(ob)
for n, k in (("UVMap", "corner_uv"), ("UVKnit", "corner_uv_knit")):
    me.uv_layers.new(name=n).uv.foreach_set("vector", z[k].astype(np.float32).ravel())
me.uv_layers.active_index = 0
me.uv_layers[0].active_render = True
for args in (("tee_jersey", base, knit, 0.9, True), ("tee_rib", base, rib, 0.9, True), ("tee_jersey_inside", inside, knit, 0.4, False), ("tee_rib_inside", inside, rib, 0.7, False)):
    me.materials.append(material(*args))
is_rib = z["piece"] == list(z["pieces"]).index("rib")
me.polygons.foreach_set("material_index", is_rib.astype(np.int32))
me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
for n, k in (("anchor_neck_shoulder", "anchor_mask"),):  # for Phase 2.5
    g = ob.vertex_groups.new(name=n)
    g.add(np.flatnonzero(z[k]).tolist(), 1.0, "REPLACE")
s = ob.modifiers.new("cloth_thickness", "SOLIDIFY")
s.thickness, s.offset, s.use_rim, s.use_even_offset, s.material_offset, s.material_offset_rim = 0.0014, 1.0, True, False, 2, 0
e = ob.modifiers.new("sharp_rim", "EDGE_SPLIT")
e.split_angle, e.use_edge_sharp = np.radians(50), False
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=a.blend, compress=True)
print("blend", len(me.vertices), "vertices", len(me.polygons), "quads")
