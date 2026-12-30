#!/usr/bin/env python3
"""Blazer author.npz + textures -> .blend, then the occlusion masks of all three layers. Verification only (bpy, render-python).

  author3.py blend --dir <case>/jacket --blend out.blend --preset fabric_presets.json
  author3.py masks --case <case dir> --name case3a|case3b --style untucked|tucked_in --gate2 <states dir>     after Draco: masks are numbered on the decoded web files

Masks: the pair top / bottom is taken from Gate 2 unchanged; new are the parts of tee and trousers that the worn blazer hides. The Gate 2 files are copied, never altered.
"""
import argparse
import json
import os
import shutil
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
    g = json.load(open(a.preset))["garments"]["jacket"]
    pbr, lin = g["pbr"], g["lining"]
    bpy.ops.wm.read_factory_settings(use_empty=True)

    def image(name, file, srgb):
        im = bpy.data.images.load(os.path.abspath(f"{a.dir}/textures/{file}.png"))
        im.name = f"jacket_{name}"
        im.colorspace_settings.name = "sRGB" if srgb else "Non-Color"
        im.pack()
        return im
    base, orm, normal = image("base_color", "base", True), image("orm", "orm", False), image("normal", "normal_cloth", False)

    def plain(name, rgb, srgb):
        im = bpy.data.images.new(f"jacket_{name}", 64, 64)
        im.colorspace_settings.name = "sRGB" if srgb else "Non-Color"
        im.pixels.foreach_set(np.tile(np.r_[rgb, 1].astype(np.float32), 64 * 64))
        im.pack()
        return im
    satin, satin_orm = plain("lining", lin["base_color_srgb"], True), plain("lining_orm", [1, lin["roughness"], 0], False)

    def material(name, colour, rough, strength, look):
        m = bpy.data.materials.new(name)
        N, L = m.node_tree.nodes.new, m.node_tree.links.new
        b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        for k, v in {"Metallic": 0.0, "Specular IOR Level": look["specular_ior_level"], "Sheen Weight": look["sheen_weight"], "Sheen Roughness": pbr["sheen_roughness"], "Sheen Tint": (*pbr["sheen_tint_srgb"], 1)}.items():
            b.inputs[k].default_value = v

        def tex(im, uv):
            t, u = N("ShaderNodeTexImage"), N("ShaderNodeUVMap")
            t.image, u.uv_map = im, uv
            L(u.outputs[0], t.inputs["Vector"])
            return t
        L(tex(colour, "UVMap").outputs["Color"], b.inputs["Base Color"])
        s = N("ShaderNodeSeparateColor")
        L(tex(rough, "UVMap").outputs["Color"], s.inputs[0])
        L(s.outputs["Green"], b.inputs["Roughness"])
        n = N("ShaderNodeNormalMap")
        n.uv_map, n.inputs["Strength"].default_value = "UVWeave", strength
        L(tex(normal, "UVWeave").outputs["Color"], n.inputs["Color"])
        L(n.outputs[0], b.inputs["Normal"])
        return m
    cloth = material("jacket_cloth", base, orm, 0.9, pbr)
    lining = material("jacket_lining", satin, satin_orm, 0.12, {**lin, "sheen_weight": 0.0})
    horn = material("jacket_horn", base, orm, 0.0, {"specular_ior_level": 0.5, "sheen_weight": 0.0})

    def mesh(name, v, q, uvs, mats, index):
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
        me.polygons.foreach_set("material_index", index.astype(np.int32))
        return ob
    ob = mesh("ml_jacket", z["vertices"], z["quads"], {"UVMap": z["corner_uv"], "UVWeave": z["corner_uv1"]}, [cloth, cloth, lining, cloth], z["faced"])   # slot + 2 = its inside
    s = ob.modifiers.new("cloth_thickness", "SOLIDIFY")
    s.thickness, s.offset, s.use_rim, s.use_even_offset, s.material_offset, s.material_offset_rim = pbr["solidify_mm"] / 1000, 1.0, True, False, 2, 0
    t = mesh("ml_jacket_trims", z["trim_vertices"], z["trim_quads"], {"UVMap": z["trim_uv"], "UVWeave": z["trim_uv1"]}, [cloth, horn], z["trim_horn"])
    for o in (ob, t):
        e = o.modifiers.new("sharp_rim", "EDGE_SPLIT")
        e.split_angle, e.use_edge_sharp = np.radians(50), False
    save(a.blend)


def masks(a):
    import ml_occlusion as occ
    from scipy.spatial import cKDTree
    f = lambda k, e: f"{a.case}/{a.name}_{k}.{e}"
    old, tag = {"untucked": ("case2a", "2a"), "tucked_in": ("case2b", "2b")}[a.style]
    for k in ("top", "bottom"):
        for e in ("glb", "blend"):
            shutil.copyfile(f"{a.gate2}/{old}_{k}.{e}", f(k, e))
    J = json.load(open(f"{a.gate2}/occlusion_masks_{tag}.json"))
    b = mc.body()
    skin = mc.bvh(b.v, b.quads)
    jacket = mc.bvh(*mc.gc.garment_arrays(mc.open_layer(f("jacket", "glb")))[:2])
    log = {}
    for k in ("top", "bottom"):
        obs = mc.open_layer(f(k, "glb"))
        v, t = mc.gc.garment_arrays(obs)[:2]
        m = occ.hidden_triangles(v, t, jacket, skin)
        tree, count = cKDTree(v[t].mean(1)), {}
        for ob in mc.open_layer(f(k, "blend")):
            me = ob.data
            dv, df = np.array([p.co for p in me.vertices]), [tuple(p.vertices) for p in me.polygons]
            h = m[tree.query(np.array([dv[list(q)].mean(0) for q in df]))[1]]
            me.attributes.new("occluded_by_jacket", "BOOLEAN", "FACE").data.foreach_set("value", h)
            count[ob.name] = [int(h.sum()), len(h)]
        save(f(k, "blend"))
        new = occ.layer_entry(f(k, "glb"), {"jacket": m})
        if k in J["layers"]:
            assert J["layers"][k]["web_probes"] == new["web_probes"], "Gate 2 mask and file do not match"
            J["layers"][k]["hidden_by"].update(new["hidden_by"])
        else:
            J["layers"][k] = new
        log[k] = {"hidden_by_jacket": int(m.sum()), "web_triangles": len(m), "blend_faces": count}
    json.dump(J, open(f"{a.case}/occlusion_masks_{a.name[4:]}.json", "w"))
    print(json.dumps(log))


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("job", choices=["blend", "masks"])
for o in ("dir", "blend", "preset", "style", "case", "name", "gate2"):
    ap.add_argument(f"--{o}")
a = ap.parse_args()
(blend if a.job == "blend" else masks)(a)
