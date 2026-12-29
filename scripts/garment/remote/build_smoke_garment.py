#!/usr/bin/env python3
"""Procedural matte-cotton tunic for the harness smoke test (not a benchmark garment). CPU, render-python.

The tunic is the body surface moved outward, smoothed, kept at least 5 mm off the skin and cut at hem, cuffs and collar.
It is built on both bodies with the same topology; the max body version becomes the shape key max_weight_shoulder.
"""
import argparse
import json
import os
import sys

import bpy  # first: the bpy wheel provides bmesh and mathutils
import bmesh
import numpy as np
from mathutils import Vector
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import garment_common as gc  # noqa: E402

CLEAR = 0.005
ZONES = ["hips", "spine_1", "spine_2", "spine_3", "neck", "left_leg", "right_leg"] + \
        [f"{s}_{j}" for s in ("left", "right") for j in ("shoulder", "arm", "elbow")]


def drape(body, used, q):
    """Smoothed offset surface: bridges small body relief instead of copying it."""
    A = np.zeros((len(used), len(used)), np.float32)
    for k in range(4):
        A[q[:, k], q[:, (k + 1) % 4]] = A[q[:, (k + 1) % 4], q[:, k]] = 1
    A /= A.sum(1, keepdims=True)
    # The open border stays where it is; Laplacian smoothing alone would shrink it.
    e = np.sort(np.concatenate([q[:, [k, (k + 1) % 4]] for k in range(4)]), 1)
    e, c = np.unique(e, axis=0, return_counts=True)
    free = np.ones((len(used), 1))
    free[np.unique(e[c == 1])] = 0
    tree = cKDTree(body.v[body.surface])
    p = body.v[used] + body.n[used] * CLEAR * 1.6
    for i in range(60):
        if i < 40:
            p = p + 0.5 * free * (A @ p - p)
        _, near = tree.query(p, k=6)
        near = body.surface[near]
        gap = ((p[:, None] - body.v[near]) * body.n[near]).sum(2)
        w = gap.argmin(1)
        r = np.arange(len(p))
        p = p + body.n[near[r, w]] * np.maximum(CLEAR - gap[r, w], 0)[:, None]
    return p


def textures(size=1024, threads=64):
    """Plain weave, one tile = `threads` yarns. Returns base colour, roughness, normal."""
    y, x = np.mgrid[0:size, 0:size] / size * threads
    over = (np.floor(x) + np.floor(y)) % 2 == 0
    fx, fy = x % 1 - 0.5, y % 1 - 0.5
    h = np.where(over, np.cos(np.pi * fy) * (0.55 + 0.45 * np.cos(2 * np.pi * fx)), np.cos(np.pi * fx) * (0.55 + 0.45 * np.cos(2 * np.pi * fy)))
    rng = np.random.default_rng(7)
    yarn = np.where(over, rng.normal(0, 1, threads)[np.floor(y).astype(int)], rng.normal(0, 1, threads)[np.floor(x).astype(int)])
    g = [np.roll(h, -1, k) - np.roll(h, 1, k) for k in (1, 0)]
    n = np.dstack([-g[0] * 2.4, -g[1] * 2.4, np.ones_like(h)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    tone = (0.86 + 0.14 * h + 0.025 * yarn)[..., None]
    return np.clip(np.array([0.60, 0.68, 0.57]) * tone, 0, 1), np.clip(0.835 - 0.05 * h + 0.008 * yarn, 0, 1), n * 0.5 + 0.5


def image(name, rgb, srgb):
    h, w = rgb.shape[:2]
    im = bpy.data.images.new(name, w, h)
    im.colorspace_settings.name = "sRGB" if srgb else "Non-Color"
    px = np.ones((h, w, 4), np.float32)
    px[..., :3] = rgb if rgb.ndim == 3 else rgb[..., None]
    im.pixels.foreach_set(px.ravel())
    im.pack()
    return im


def fabric(repeat):
    m = bpy.data.materials.new("smoke_cotton")
    nt = m.node_tree
    N, L = nt.nodes.new, nt.links.new
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    for k, v in {"Metallic": 0.0, "Specular IOR Level": 0.25, "Sheen Weight": 0.45, "Sheen Roughness": 0.65}.items():
        b.inputs[k].default_value = v
    uv, mp = N("ShaderNodeUVMap"), N("ShaderNodeMapping")
    uv.uv_map = "UVMap"
    mp.inputs["Scale"].default_value = (repeat, repeat, 1)
    L(uv.outputs[0], mp.inputs["Vector"])
    base, rough, normal = textures()
    orm = np.dstack([np.ones_like(rough), rough, np.zeros_like(rough)])
    nodes = {}
    for name, arr, srgb in (("smoke_base_color", base, True), ("smoke_orm", orm, False), ("smoke_weave_normal", normal, False)):
        nodes[name] = N("ShaderNodeTexImage")
        nodes[name].image = image(name, arr, srgb)
        L(mp.outputs[0], nodes[name].inputs["Vector"])
    L(nodes["smoke_base_color"].outputs["Color"], b.inputs["Base Color"])
    sep, nm = N("ShaderNodeSeparateColor"), N("ShaderNodeNormalMap")
    L(nodes["smoke_orm"].outputs["Color"], sep.inputs[0])
    L(sep.outputs["Green"], b.inputs["Roughness"])
    L(nodes["smoke_weave_normal"].outputs["Color"], nm.inputs["Color"])
    L(nm.outputs[0], b.inputs["Normal"])
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    bodies = [gc.BodyPreset(p) for p in ("base", gc.MAX_KEY)]
    z = np.load(f"{gc.MANNEQUIN_DIR}/mannequin_presets.npz")
    b0 = bodies[0]
    zone = np.isin(b0.dom, [b0.joint_names.index(n) for n in ZONES]) & (b0.v[:, 2] > 0.70) & (b0.v[:, 2] < 1.44)
    faces = b0.quads[zone[b0.quads].all(1)]
    used, inv = np.unique(faces, return_inverse=True)
    q = inv.reshape(-1, 4)
    P = [drape(b, used, q) for b in bodies]

    # UV: arc-length-like cylindrical chart per part, in metres (weave scale only needs local isometry).
    joints = {str(n): z["joints_base"][i] for i, n in enumerate(z["joint_names"])}
    p0 = P[0]
    dom = np.array(b0.joint_names)[b0.dom[used]]
    side = np.where(np.char.startswith(dom, "left"), 1, -1)
    arm = np.isin(dom, [f"{s}_{j}" for s in ("left", "right") for j in ("arm", "elbow")])
    UV = np.zeros((len(q), 4, 2))
    arm_face = arm[q].mean(1) > 0.5
    for f_sel, k in ((~arm_face, 0), (arm_face & (side[q[:, 0]] > 0), 1), (arm_face & (side[q[:, 0]] < 0), -1)):
        c = p0[q[f_sel]]
        if k:
            s = "left" if k > 0 else "right"
            o, ax = joints[f"{s}_arm"], joints[f"{s}_elbow"] - joints[f"{s}_arm"]
            ax = ax / np.linalg.norm(ax)
            e1 = np.cross(ax, [0, 1, 0])
            e1 /= np.linalg.norm(e1)
            e2, rad = np.cross(ax, e1), 0.045
        else:
            o, ax, e1, e2, rad = np.array([0, 0.0, 0]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0]), 0.135
        d = c - o
        th = np.arctan2(d @ e2, d @ e1)
        th = np.where(np.ptp(th, axis=1, keepdims=True) > np.pi, np.where(th < 0, th + 2 * np.pi, th), th)
        UV[f_sel] = np.stack([th * rad, d @ ax], -1)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    me = bpy.data.meshes.new("smoke_top")
    me.from_pydata(p0.tolist(), [], q.tolist())
    me.uv_layers.new(name="UVMap").uv.foreach_set("vector", UV.astype(np.float32).ravel())
    ob = bpy.data.objects.new("smoke_top", me)
    bpy.context.scene.collection.objects.link(ob)
    ob.shape_key_add(name="Basis")
    ob.shape_key_add(name=gc.MAX_KEY).data.foreach_set("co", P[1].astype(np.float32).ravel())

    # Straight cuts; bmesh interpolates the shape key layer along with the positions.
    bm = bmesh.new()
    bm.from_mesh(me)
    tag = bm.verts.layers.int.new("arm")
    for v, t in zip(bm.verts, arm * side):
        v[tag] = int(t)

    def cut(co, no, part=None):
        f = [x for x in bm.faces if part is None or all(v[tag] == part for v in x.verts)]
        geom = f + list({e for x in f for e in x.edges}) + list({v for x in f for v in x.verts})
        bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-5, plane_co=co, plane_no=no, clear_outer=True)
    cut((0, 0, 0.80), (0, 0, -1))
    for s, k in (("left", 1), ("right", -1)):
        ax = joints[f"{s}_elbow"] - joints[f"{s}_arm"]
        cut(joints[f"{s}_arm"] + 0.72 * ax, ax, k)
    t = np.radians(25)
    cut((0, joints["neck"][1], 1.383), (0, -np.sin(t), np.cos(t)))
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    seen, parts = set(), []   # keep the largest connected piece
    for v in bm.verts:
        if v not in seen:
            stack, comp = [v], {v}
            while stack:
                for e in stack.pop().link_edges:
                    for o in e.verts:
                        if o not in comp:
                            comp.add(o)
                            stack.append(o)
            seen |= comp
            parts.append(comp)
    keep = max(parts, key=len)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v not in keep], context="VERTS")
    loops = sum(1 for e in bm.edges if e.is_boundary)
    bm.verts.layers.int.remove(tag)
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    me.materials.append(fabric(repeat=1 / 0.045))  # 64 yarns per 45 mm: 0.7 mm yarns, visible in the close-up
    ob["garment_slot"] = "top"

    # Web: the single outer layer, double sided. Blend: 1.5 mm solid cloth.
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    me.materials[0].use_backface_culling = False
    bpy.ops.export_scene.gltf(filepath=f"{a.out}/smoke_top.glb", export_format="GLB", export_yup=True, use_selection=True,
                              export_morph=True, export_morph_normal=False)
    sol = ob.modifiers.new("cloth_thickness", "SOLIDIFY")
    sol.thickness, sol.offset, sol.use_rim, sol.use_even_offset = 0.0015, 1.0, True, True
    # Smooth shading across the 90 degree rim paints dark patches along hem and cuffs: split sharp edges.
    split = ob.modifiers.new("sharp_rim", "EDGE_SPLIT")
    split.split_angle, split.use_edge_sharp = np.radians(50), False
    bpy.context.preferences.filepaths.save_version = 0  # no .blend1
    bpy.ops.wm.save_as_mainfile(filepath=f"{a.out}/smoke_top.blend", compress=True)
    with open(f"{a.out}/smoke_extra.json", "w") as f:
        json.dump({"note": "procedural smoke garment: no conversion model ran, so cold/warm inference times do not exist",
                   "licenses": [{"name": "google/gnm-v4 (body surface)", "license": "Apache-2.0"},
                                {"name": "Blender / bpy 5.2.6 (verification only)", "license": "GPL-3.0-or-later"}]}, f, indent=1)
    print(f"smoke_top: {len(me.vertices)} verts, {len(me.polygons)} faces, {loops} boundary edges, {len(parts)} pieces before cleanup")


if __name__ == "__main__":
    main()
