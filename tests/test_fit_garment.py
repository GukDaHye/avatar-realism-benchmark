#!/usr/bin/env python3
"""Raw-mesh variants that the three test garments do not cover. H200, CPU: render-python tests/test_fit_garment.py [--out-json f]

  A  skirt as a closed double wall (cloth with inner and outer surface), own atlas UVs and texture -> --keep-existing-materials
  B  skirt as open single layer, .obj, upside down, coarse (< 12,000 triangles)                    -> --textures-dir
  C  shirt test mesh as .ply (no UVs, no material)                                                 -> weave tile
Needs outputs/gate1_garment (run_gate1.py --steps preprocess,fit). Clipping is measured by the /verify metrics script.
"""
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P1 = os.path.join(ROOT, "scripts", "garment", "remote", "phase1")
OUT = os.path.join(ROOT, "outputs", "gate1_garment")
sys.path[:0] = [P1]
import fabric as fb  # noqa: E402
import mesh_ops as mo  # noqa: E402

results, failed = {}, []


def check(name, ok, value):
    results[name] = {"ok": bool(ok), "value": value}
    print(("ok   " if ok else "FAIL ") + name, value, flush=True)
    failed.extend([] if ok else [name])


def cylinder_uv(m, axis):
    c = m.v[m.f] - m.v.mean(0)
    x, y = [i for i in range(3) if i != axis]
    a = np.arctan2(c[..., x], c[..., y]) / (2 * np.pi) + 0.5
    a = np.where((np.ptp(a, axis=1) > 0.5)[:, None] & (a < 0.5), a + 1, a)
    return np.stack([a, (c[..., axis] - c[..., axis].min()) / np.ptp(c[..., axis])], -1).astype(np.float32)


def checker(path, size=256):
    """Known colours: red and blue halves by height, so a flipped or lost UV layer is visible in the numbers."""
    y, x = np.mgrid[0:size, 0:size]
    a = np.zeros((size, size, 3))
    a[y < size // 2], a[y >= size // 2] = (0.6, 0.1, 0.1), (0.1, 0.1, 0.6)
    im = fb.image("base_color", a, True)
    im.filepath_raw, im.file_format = path, "PNG"
    im.save()
    return path


def export(ob, path):
    for o in bpy.context.scene.objects:
        o.select_set(o == ob)
    bpy.context.view_layer.objects.active = ob
    if path.endswith(".glb"):
        bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True, export_apply=True)
    elif path.endswith(".obj"):
        bpy.ops.wm.obj_export(filepath=path, export_selected_objects=True, export_materials=False)
    else:
        bpy.ops.wm.ply_export(filepath=path, export_selected_objects=True)


def fit(tmp, name, raw, slot, fabric, *args):
    base = [sys.executable, os.path.join(P1, "fit_garment.py"), "--raw-mesh", raw, "--slot", slot, "--fabric", fabric, "--meta", f"{OUT}/garment_meta.json",
            "--out-blend", f"{tmp}/{name}.blend", "--out-glb", f"{tmp}/{name}_web.glb", *args]
    r = subprocess.run(base, capture_output=True, text=True)
    if r.returncode:
        return None, r.stderr[-600:]
    r = subprocess.run([sys.executable, os.path.join(P1, "..", "verify_garment_metrics.py"), "--garment", f"{tmp}/{name}.blend", "--web-glb", f"{tmp}/{name}_web.glb",
                        "--contract", f"{ROOT}/specs/garment_contract.json", "--slot", slot, "--fabric", fabric, "--extra-metrics", f"{tmp}/{name}_extra.json",
                        "--out-json", f"{tmp}/{name}_m.json"], capture_output=True, text=True)
    if r.returncode:
        return None, r.stderr[-600:]
    return json.load(open(f"{tmp}/{name}_fit_report.json")), json.load(open(f"{tmp}/{name}_m.json"))


def texture_colours(blend):
    """Mean base colour of the lower and the upper half of the fitted garment, read through the active UV layer."""
    bpy.ops.wm.open_mainfile(filepath=blend, load_ui=False)
    ob = next(o for o in bpy.context.scene.objects if o.type == "MESH")
    m, _ = mo.from_blender(ob.data, ob.data.uv_layers.active.name)
    b = next(n for n in ob.data.materials[0].node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    im = b.inputs["Base Color"].links[0].from_node.image
    px = np.empty(im.size[0] * im.size[1] * 4, np.float32)
    im.pixels.foreach_get(px)
    px = px.reshape(im.size[1], im.size[0], 4)
    uv, z = m.uv.mean(1), m.v[m.f][:, :, 2].mean(1)
    c = px[(uv[:, 1] % 1 * im.size[1]).astype(int) % im.size[1], (uv[:, 0] % 1 * im.size[0]).astype(int) % im.size[0], :3]
    mid = (z.max() + z.min()) / 2
    return ob.data.uv_layers.active.name, c[z < mid - 0.05].mean(0).round(2).tolist(), c[z > mid + 0.05].mean(0).round(2).tolist()


with tempfile.TemporaryDirectory() as tmp:
    # A and B start from the skirt test mesh with its caps cut off, height along Y (glTF importer turns it to Z).
    m, _, _ = mo.load(f"{OUT}/dummies/raw/dummy_skirt.glb")
    ax = int(np.argmax(np.ptp(m.v, 0)))
    h = (m.v[m.f][:, :, ax].mean(1) - m.v[:, ax].min()) / np.ptp(m.v[:, ax])
    m.pick((h > 0.05) & (h < 0.95))
    m.uv = cylinder_uv(m, ax)
    tex = checker(f"{tmp}/base_color.png")
    me = mo.to_blender(m, "thick")
    ob = bpy.data.objects.new("thick", me)
    bpy.context.scene.collection.objects.link(ob)
    mat = bpy.data.materials.new("raw")
    t = mat.node_tree.nodes.new("ShaderNodeTexImage")
    t.image = bpy.data.images.load(tex)
    mat.node_tree.links.new(t.outputs[0], next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"])
    me.materials.append(mat)
    s = ob.modifiers.new("s", "SOLIDIFY")
    s.thickness, s.offset, s.use_rim = 0.012 * np.ptp(m.v[:, ax]), 0, True
    export(ob, f"{tmp}/a.glb")
    coarse = mo.decimate(me, 5000)
    ob2 = bpy.data.objects.new("coarse", coarse)
    bpy.context.scene.collection.objects.link(ob2)
    coarse.transform(__import__("mathutils").Matrix.Rotation(np.pi, 4, "XYZ"[(ax + 1) % 3]))
    export(ob2, f"{tmp}/b.obj")
    m, _, _ = mo.load(f"{OUT}/dummies/raw/dummy_top.glb")
    ob3 = bpy.data.objects.new("c", mo.to_blender(m, "c"))
    bpy.context.scene.collection.objects.link(ob3)
    export(ob3, f"{tmp}/c.ply")

    jobs = {"A double wall": ("a.glb", "skirt", "tweed_skirt", "--keep-existing-materials"), "B coarse obj": ("b.obj", "skirt", "tweed_skirt", "--textures-dir", tmp),
            "C ply": ("c.ply", "top", "cotton_shirt")}
    with ThreadPoolExecutor(3) as ex:
        res = dict(zip(jobs, ex.map(lambda kv: fit(tmp, kv[0][0], f"{tmp}/{kv[1][0]}", *kv[1][1:]), jobs.items())))
    for k, (rep, q) in res.items():
        if rep is None:
            check(f"{k}: runs", False, q)
            continue
        n = len(rep["expected_open_boundaries"])
        check(f"{k}: skin clipping below 0.3 %, masked and unmasked, both bodies, blend and glb",
              all(r[p][c] < 0.3 for r in q["clipping_detail"].values() for p in r for c in ("clipping_pct", "clipping_pct_without_mask")),
              {f"{f}/{p}": [r[p]["clipping_pct"], r[p]["clipping_pct_without_mask"]] for f, r in q["clipping_detail"].items() for p in r})
        check(f"{k}: exactly the contract's open boundaries", len(rep["rims_after_fit"]) == n, [r["perimeter_m"] for r in rep["rims_after_fit"]])
        check(f"{k}: web mesh, morph target, 4 PBR channels, fabric range", q["web_under_25k"] and q["web_glb"]["morph_targets"] == ["max_weight_shoulder"]
              and all(q["pbr_channels"].values()) and all(q["web_glb"]["pbr_channels"].values()) and all(q["fabric_range_check"].values()), q["web_poly_count"])
    if res["A double wall"][0]:
        d = res["A double wall"][0]["double_wall"]
        check("A: inner wall found and removed", d["area_fraction_with_wall_behind"] > 0.8 and d["inner_faces_removed"] > 0, d)
    red_low = lambda c: c[1][0] > 0.45 and c[1][2] < 0.25 and c[2][2] > 0.45 and c[2][0] < 0.25
    flipped = lambda c: red_low((c[0], c[2], c[1]))
    for k, f in (("A double wall", "A"), ("B coarse obj", "B")):
        if res[k][0]:
            c = texture_colours(f"{tmp}/{f}.blend")
            check(f"{k}: the texture stays in place on the atlas UV layer", c[0] == "UVMap" and (red_low(c) or flipped(c)), c)

if "--out-json" in sys.argv:
    with open(sys.argv[sys.argv.index("--out-json") + 1], "w") as f:
        json.dump({"failed": failed, "checks": results}, f, indent=1)
print(f"{len(results) - len(failed)}/{len(results)} checks ok")
sys.exit(bool(failed))
