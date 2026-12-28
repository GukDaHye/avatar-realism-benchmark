#!/usr/bin/env python3
"""Stage 4: build track_a_avatar.blend/.glb. Headless bpy, CPU only.

Opens a copy of the frozen Gate 1 .blend so that its materials and packed textures are reused as they are, replaces the
mesh with the full GNM Body topology and adds one body_skin material (facial_skin nodes with the body maps).
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SWAP = {"composite_albedo": "body_albedo", "macro_normal": "body_normal", "roughness_map": "body_roughness",
        "sss_weight_map": "body_sss_weight", "specular_map": "body_specular", "micro_normal_weight": "body_micro_weight"}


def gnm_body():
    import glob
    hf = os.environ.get("HF_HOME", "/home/higgs-ai/ai-model/hf_cache")
    return np.load(sorted(glob.glob(f"{hf}/hub/models--google--gnm-v4/snapshots/*/v4_0/gnm_body.npz"))[-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gate1", required=True)
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    d = os.path.abspath(a.dir)
    src = f"{a.gate1}/gnm_head_gate1.blend"
    digest = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    before = digest(src)
    tmp = tempfile.mkdtemp()
    shutil.copy(src, f"{tmp}/g1.blend")
    bpy.ops.wm.open_mainfile(filepath=f"{tmp}/g1.blend", load_ui=False)
    old = bpy.data.objects["gnm_head"]
    p = np.load(f"{d}/track_a_params.npz")
    z = gnm_body()
    V, hmap, Q = p["vertices"], p["head_map"], z["quads"].astype(np.int64)
    # exactness check against the mesh that Gate 1 actually rendered
    g1 = np.empty(len(old.data.vertices) * 3, np.float32)
    old.data.vertices.foreach_get("co", g1)
    g1 = g1.reshape(-1, 3)
    W = np.stack([V[:, 0], -V[:, 2], V[:, 1]], 1)
    ex = p["exact_head"]
    off = W[hmap][ex] - g1[ex]
    exact_err = float(np.abs(off - np.median(off, 0)).max() * 1000)

    # Per-face data of the Gate 1 mesh, looked up by body vertex set.
    lut = {}
    uv_old = np.empty(len(old.data.loops) * 2, np.float32)
    old.data.uv_layers["UVMap"].uv.foreach_get("vector", uv_old)
    uv_old = uv_old.reshape(-1, 2)
    for poly in old.data.polygons:
        vs = [int(hmap[i]) for i in poly.vertices]
        lut[tuple(sorted(vs))] = (poly.material_index, {v: uv_old[l] for v, l in zip(vs, poly.loop_indices)})
    mats = [s.material for s in old.material_slots]
    face = bpy.data.materials["facial_skin"]
    with open(f"{d}/body_skin_report.json") as f:
        repeat = json.load(f)["body_micro_repeat"]
    skin = face.copy()
    skin.name = "body_skin"
    for n in skin.node_tree.nodes:
        if n.type == "TEX_IMAGE" and n.image and n.image.name.rsplit(".png")[0] in SWAP:
            new = SWAP[n.image.name.rsplit(".png")[0]]
            im = bpy.data.images.load(f"{d}/textures/{new}.png", check_existing=True)
            im.colorspace_settings.name = n.image.colorspace_settings.name
            n.image, n.name, n.label = im, new, new
        elif n.type == "MAPPING":
            n.inputs["Scale"].default_value = (repeat,) * 3
    swapped = sorted(n.image.name for n in skin.node_tree.nodes if n.type == "TEX_IMAGE")
    mats.append(skin)
    uv = z["quad_uvs"].astype(np.float32).copy()
    mat = np.full(len(Q), len(mats) - 1, np.int32)
    hits = 0
    for i, f in enumerate(Q):
        hit = lut.get(tuple(sorted(int(x) for x in f)))
        if hit:
            hits += 1
            mat[i] = hit[0]
            uv[i] = [hit[1][int(x)] for x in f]
    if hits != len(lut):
        raise SystemExit(f"only {hits}/{len(lut)} Gate 1 faces found in the body mesh")

    me = bpy.data.meshes.new("track_a_avatar")
    me.from_pydata(W.tolist(), [], Q.tolist())
    me.uv_layers.new(name="UVMap").uv.foreach_set("vector", uv.ravel())
    for m in mats:
        me.materials.append(m)
    me.polygons.foreach_set("material_index", mat)
    me.polygons.foreach_set("use_smooth", np.ones(len(Q), bool))
    ob = bpy.data.objects.new("track_a_avatar", me)
    bpy.context.scene.collection.objects.link(ob)
    bpy.data.objects.remove(old)
    for block in list(bpy.data.meshes):
        if not block.users:
            bpy.data.meshes.remove(block)
    bpy.context.view_layer.objects.active = ob
    sub = ob.modifiers.new("render_smooth", "SUBSURF")   # same render-only smoothing as Gate 1
    sub.levels, sub.render_levels = 0, 1
    for im in bpy.data.images:
        if im.source == "FILE" and not im.packed_file:
            im.pack()
    blend = f"{d}/track_a_avatar.blend"
    bpy.ops.wm.save_as_mainfile(filepath=blend, compress=False)
    rep = {"gate1_blend_unchanged": digest(src) == before, "gate1_blend_sha256": before,
           "exact_zone_max_deviation_mm": round(exact_err, 5), "faces_per_material": {m.name: int((mat == i).sum()) for i, m in enumerate(mats)},
           "body_skin_images": swapped, "body_micro_repeat": repeat}
    with open(f"{d}/assemble_report.json", "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep))
    ob.modifiers.clear()
    for m in mats:   # geometry-only GLB: glTF cannot carry the skin shading
        for n in [n for n in m.node_tree.nodes if n.type in ("TEX_IMAGE", "NORMAL_MAP")]:
            m.node_tree.nodes.remove(n)
    bpy.ops.export_scene.gltf(filepath=f"{d}/track_a_avatar.glb", export_format="GLB", export_yup=True)
    shutil.rmtree(tmp)
    print("saved", blend, os.path.getsize(blend) // 2**20, "MiB")


if __name__ == "__main__":
    main()
