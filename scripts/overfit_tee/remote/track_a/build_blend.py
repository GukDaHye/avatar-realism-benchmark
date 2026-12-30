#!/usr/bin/env python3
"""finish.py output -> .blend for /verify: dense cloth, 1.4 mm Solidify with rim, Edge Split 50 degrees, packed textures. render-python, CPU.
  build_blend.py --dir <finish out> --name track_a_mode1 --out track_a_mode1.blend"""
import argparse
import os

import bpy
import numpy as np

ap = argparse.ArgumentParser()
for k in ("dir", "name", "out"):
    ap.add_argument(f"--{k}", required=True)
a = ap.parse_args()
z = np.load(f"{a.dir}/dense.npz")
bpy.ops.wm.read_factory_settings(use_empty=True)
me = bpy.data.meshes.new(a.name)
me.from_pydata(z["v"].tolist(), [], z["f"].tolist())
for n, k in (("UVMap", "uv0"), ("Knit", "uv1")):
    me.uv_layers.new(name=n).uv.foreach_set("vector", (z[k] * [1, -1] + [0, 1]).astype(np.float32).ravel())
me.uv_layers.active = me.uv_layers["UVMap"]
me.uv_layers["UVMap"].active_render = True
me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
ob = bpy.data.objects.new(a.name, me)
bpy.context.scene.collection.objects.link(ob)
m = bpy.data.materials.new(f"{a.name}_jersey")
nt = m.node_tree
N, L = nt.nodes.new, nt.links.new
b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
sheen, srough, spec = z["params"]
for k, v in {"Metallic": 0.0, "Specular IOR Level": spec, "Sheen Weight": sheen, "Sheen Roughness": srough}.items():
    b.inputs[k].default_value = v
tex = {}
for k, uvn in (("base_color", "UVMap"), ("orm", "UVMap"), ("normal", "Knit")):
    im = bpy.data.images.load(os.path.abspath(f"{a.dir}/{k}.png"))
    im.name = f"tee_{k}"
    im.colorspace_settings.name = "sRGB" if k == "base_color" else "Non-Color"
    im.pack()
    t, u = N("ShaderNodeTexImage"), N("ShaderNodeUVMap")
    t.image, u.uv_map = im, uvn
    L(u.outputs[0], t.inputs["Vector"])
    tex[k] = t
L(tex["base_color"].outputs["Color"], b.inputs["Base Color"])
sep, nm = N("ShaderNodeSeparateColor"), N("ShaderNodeNormalMap")
nm.uv_map = "Knit"
L(tex["orm"].outputs["Color"], sep.inputs[0])
L(sep.outputs["Green"], b.inputs["Roughness"])
L(sep.outputs["Blue"], b.inputs["Metallic"])
L(tex["normal"].outputs["Color"], nm.inputs["Color"])
L(nm.outputs[0], b.inputs["Normal"])
g = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
g.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
n = N("ShaderNodeGroup")
n.node_tree = g
L(sep.outputs["Red"], n.inputs["Occlusion"])
me.materials.append(m)
s = ob.modifiers.new("cloth_thickness", "SOLIDIFY")
s.thickness, s.offset, s.use_rim = 0.0014, 1.0, True
e = ob.modifiers.new("sharp_rim", "EDGE_SPLIT")
e.split_angle, e.use_edge_sharp = np.radians(50), False
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.out), compress=True)
print("saved", a.out, len(me.polygons))
