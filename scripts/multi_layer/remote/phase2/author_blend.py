#!/usr/bin/env python3
"""author.npz + textures -> the .blend that /verify measures and renders, then the occlusion masks. Verification only (bpy, render-python).

  author_blend.py blend --layer top|bottom --dir <case>/<layer> --blend out.blend --preset fabric_presets.json
  author_blend.py masks --style untucked|tucked_in --case <case dir> --name <file stem>      after Draco: masks are numbered on the decoded web file

Inner surface = simulated surface; solid cloth outside it, Edge Split 50 degrees, plain cloth on the inside.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import ml_common as mc  # noqa: E402  (first: guard, then bpy)
import bpy  # noqa: E402
import numpy as np  # noqa: E402


def save(path):
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(path), compress=True)


def blend(a):
    z = np.load(f"{a.dir}/author.npz")
    pbr = json.load(open(a.preset))["garments"][a.layer]["pbr"]
    bpy.ops.wm.read_factory_settings(use_empty=True)

    def image(name, file, srgb):
        im = bpy.data.images.load(os.path.abspath(f"{a.dir}/textures/{file}.png"))
        im.name = f"{a.layer}_{name}"
        im.colorspace_settings.name = "sRGB" if srgb else "Non-Color"
        im.pack()
        return im
    base, orm, normal = image("base_color", "base", True), image("orm", "orm", False), image("normal", "normal_cloth", False)
    sheen = image("sheen_weight", "sheen", False) if a.layer == "top" else None
    rib = image("rib_normal", "normal_rib", False) if a.layer == "top" else normal
    inside = bpy.data.images.new(f"{a.layer}_inside", 64, 64)
    inside.pixels.foreach_set(np.tile(np.r_[z["inside_rgb"], 1].astype(np.float32), 64 * 64))
    inside.pack()

    def material(name, colour, nmap, strength, outer):
        m = bpy.data.materials.new(name)
        N, L = m.node_tree.nodes.new, m.node_tree.links.new
        b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        for k, v in {"Metallic": 0.0, "Specular IOR Level": pbr["specular_ior_level"], "Sheen Weight": pbr["sheen_weight"], "Sheen Roughness": pbr["sheen_roughness"], "Sheen Tint": (*pbr["sheen_tint_srgb"], 1)}.items():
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
        if outer and sheen:
            L(tex(sheen, "UVMap").outputs["Color"], b.inputs["Sheen Weight"])
        n = N("ShaderNodeNormalMap")
        n.uv_map, n.inputs["Strength"].default_value = "UVWeave", strength
        L(tex(nmap, "UVWeave").outputs["Color"], n.inputs["Color"])
        L(n.outputs[0], b.inputs["Normal"])
        return m
    mats = [material(f"{a.layer}_cloth", base, normal, 0.9, True), material(f"{a.layer}_rib", base, rib, 0.9, True), material(f"{a.layer}_cloth_inside", inside, normal, 0.4, False), material(f"{a.layer}_rib_inside", inside, rib, 0.7, False)]
    if a.layer == "bottom":
        mats = [mats[0], mats[2]]

    def mesh(name, v, q, uvs):
        me = bpy.data.meshes.new(name)
        me.from_pydata(v.tolist(), [], q.tolist())
        ob = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(ob)
        for n, u in uvs.items():
            me.uv_layers.new(name=n).uv.foreach_set("vector", u.astype(np.float32).ravel())
        me.uv_layers.active_index = 0
        me.uv_layers[0].active_render = True
        for m in mats:
            me.materials.append(m)
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
        return ob
    ob = mesh(f"ml_{a.layer}", z["vertices"], z["quads"], {"UVMap": z["corner_uv"], "UVWeave": z["corner_uv1"]})
    if a.layer == "top":
        ob.data.polygons.foreach_set("material_index", (z["piece"] == list(z["pieces"]).index("rib")).astype(np.int32))
    s = ob.modifiers.new("cloth_thickness", "SOLIDIFY")
    s.thickness, s.offset, s.use_rim, s.use_even_offset, s.material_offset, s.material_offset_rim = pbr["solidify_mm"] / 1000, 1.0, True, False, len(mats) // 2, 0
    if "trim_vertices" in z:
        trims = mesh("ml_bottom_trims", z["trim_vertices"], z["trim_quads"], {"UVMap": z["trim_uv"], "UVWeave": z["trim_uv1"]})
        e = trims.modifiers.new("sharp_rim", "EDGE_SPLIT")
        e.split_angle, e.use_edge_sharp = np.radians(50), False
    e = ob.modifiers.new("sharp_rim", "EDGE_SPLIT")
    e.split_angle, e.use_edge_sharp = np.radians(50), False
    save(a.blend)


def masks(a):
    import ml_occlusion as occ
    from scipy.spatial import cKDTree
    inner, outer = ("bottom", "top") if a.style == "untucked" else ("top", "bottom")
    f = lambda k, e: f"{a.case}/{a.name}_{k}.{e}"
    b = mc.body()
    web = {k: mc.gc.garment_arrays(mc.open_layer(f(k, "glb")))[:2] for k in (inner, outer)}
    v, t = web[inner]
    m = occ.hidden_triangles(v, t, mc.bvh(*web[outer]), mc.bvh(b.v, b.quads))
    tree = cKDTree(v[t].mean(1))
    count = {}
    for ob in mc.open_layer(f(inner, "blend")):
        me = ob.data
        dv, df = np.array([p.co for p in me.vertices]), [tuple(p.vertices) for p in me.polygons]
        h = m[tree.query(np.array([dv[list(q)].mean(0) for q in df]))[1]]
        me.attributes.new(f"occluded_by_{outer}", "BOOLEAN", "FACE").data.foreach_set("value", h)
        count[ob.name] = [int(h.sum()), len(h)]
    save(f(inner, "blend"))
    tag = "2a" if a.style == "untucked" else "2b"
    json.dump({"version": 1, "style": a.style, "layers": {inner: occ.layer_entry(f(inner, "glb"), {outer: m})}}, open(f"{a.case}/occlusion_masks_{tag}.json", "w"))
    print(json.dumps({"inner": inner, "hidden_web_triangles": int(m.sum()), "web_triangles": len(m), "hidden_blend_faces": count}))


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("job", choices=["blend", "masks"])
for o in ("layer", "dir", "blend", "preset", "style", "case", "name"):
    ap.add_argument(f"--{o}")
a = ap.parse_args()
(blend if a.job == "blend" else masks)(a)
