#!/usr/bin/env python3
"""Three deliberately imperfect raw meshes for the end-to-end test of fit_garment.py. CPU, render-python.

They are NOT benchmark garments: smooth hollow shapes whose widths follow the photo silhouettes (garment_meta.json), with the
defects a converter can produce: wrong scale and axis, about 3 % too tight at chest and hips, capped collar / cuffs / hem,
jagged cut edges, surface noise, no morph target, no UVs, no material.
"""
import argparse
import json
import os
import sys

import bpy  # first
import bmesh
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mesh_ops as mo  # noqa: E402

RNG = np.random.default_rng(11)


def tube(centres, hx, hy, axis_x=(1, 0, 0), n=48, power=2.3):
    """Closed loft of super-ellipses. axis_x: direction of hx; hy is always along Y."""
    bm = bmesh.new()
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c, s = np.cos(t), np.sin(t)
    X, Y = np.sign(c) * np.abs(c) ** (2 / power), np.sign(s) * np.abs(s) ** (2 / power)
    rings = [[bm.verts.new(Vector(o) + Vector(axis_x) * float(a * x) + Vector((0, float(b * y), 0))) for x, y in zip(X, Y)] for o, a, b in zip(centres, hx, hy)]
    for r, q in zip(rings, rings[1:]):
        for i in range(n):
            bm.faces.new((r[i], r[(i + 1) % n], q[(i + 1) % n], q[i]))
    bm.faces.new(rings[0]), bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("part")
    bm.to_mesh(me)
    ob = bpy.data.objects.new("part", me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def union(parts, voxel=0.006, smooth=8):
    for o in bpy.context.scene.objects:
        o.select_set(o in parts)
    bpy.context.view_layer.objects.active = parts[0]
    if len(parts) > 1:
        bpy.ops.object.join()
    ob = parts[0]
    r = ob.modifiers.new("r", "REMESH")
    r.mode, r.voxel_size = "VOXEL", voxel
    s = ob.modifiers.new("s", "SMOOTH")
    s.iterations = smooth
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(ob)
    return me


def cut_and_cap(me, regions, cap=True):
    """Deletes faces inside each region (jagged edge), then closes every hole with a membrane."""
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    for region in regions:
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if region(np.array(f.calc_center_median()), RNG.uniform(-0.004, 0.004))], context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for v in bm.verts:
        v.co += v.normal * float(RNG.normal(0, 0.0002))
    bm.to_mesh(me)
    bm.free()
    if not cap:
        return me
    m = mo.clean(mo.from_blender(me)[0])
    mo.fill_loops(m, [l for l in mo.ordered_loops(m) if len(l) > 2])
    return mo.to_blender(m, "capped")


def shirt_like(view, H, chest_hx, depth, angle, sleeve_r, collar_r, neck):
    """Torso with shoulders and collar, two hanging sleeves. H: garment height in metres."""
    p = view["width_profile"]
    alone = ~np.array(p["includes_sleeves"])  # rows where the photo shows the torso between two gaps
    t, w = np.array(p["t"])[alone], np.array(p["w"])[alone]
    z = np.linspace(0, 1, 40)
    low = z < 0.62
    ok = (t < 0.92) & (t > 0.42)
    if ok.sum() > 12:
        below = np.interp(1 - z, t[ok], w[ok])
    else:  # blazer photo: the sleeves hide the waist
        below = view["torso_width_below_armpit"] * np.interp(z, [0, 0.30, 0.62], [1.03, 0.94, 1.0])
    ref = view["torso_width_below_armpit"]
    top = np.interp(z, [0.62, 0.74, 0.84, 0.885, 0.915, 0.935, 0.955, 1.0], [1.0, 0.99, 0.95, 0.84, 0.66, collar_r / chest_hx * 1.08, collar_r / chest_hx, collar_r / chest_hx])
    prof = np.where(low, np.clip(below / ref, 0.85, 1.12), top)
    hx = chest_hx * prof
    hy = np.interp(z, [0, 0.62, 0.80, 0.93, 1.0], [depth, depth, 0.85 * depth, 0.066, 0.062])
    parts = [tube(np.c_[0 * z, 0 * z, z * H], hx, hy)]
    d = np.array([np.sin(angle), 0, -np.cos(angle)])
    u = np.linspace(0, 1, 24)
    L = view["sleeve_length"][0] * H * 1.08
    u = u ** 1.5  # finer rings at the sleeve head
    for s in (1, -1):
        o = np.array([chest_hx * 0.74, 0, 0.885 * H])
        c = o + u[:, None] * d * L
        r = np.interp(u, [0, 0.2, 0.6, 1], sleeve_r) * np.sqrt(np.clip(u / 0.16, 0.02, 1))  # rounded sleeve head
        parts.append(tube(c * [s, 1, 1], r, r * 1.08, axis_x=(float(np.cos(angle) * s), 0, float(np.sin(angle)))))
    me = union(parts)
    end = lambda s: (lambda p, e: (p * [s, 1, 1] - o) @ d > L - 0.022 + e and np.linalg.norm(np.cross(p * [s, 1, 1] - o, d)) < 0.075)
    return cut_and_cap(me, [lambda p, e: p[2] < 0.022 + e and abs(p[0]) < chest_hx * 1.15, end(1), end(-1), neck])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(a.meta) as f:
        g = json.load(f)["garments"]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    H = 0.66
    v = g["blazer"]["views"]["front"]
    vtip = (1 - v["neck_opening"]["v_depth"]) * H
    outer = shirt_like(v, H, 0.158, 0.118, np.radians(13), [0.078, 0.072, 0.060, 0.052], 0.075,
                       lambda p, e: p[2] > H - 0.022 + e or (p[1] < -0.01 and p[2] > vtip and abs(p[0]) < 0.075 * (p[2] - vtip) / (0.93 * H - vtip) + e))
    H2 = 0.70
    shirt = shirt_like(g["shirt"]["views"]["front"], H2, 0.156, 0.116, np.radians(17), [0.074, 0.066, 0.055, 0.046], 0.066, lambda p, e: p[2] > H2 - 0.022 + e)
    v = g["skirt"]["views"]["front"]
    H3 = 0.78
    z = np.linspace(0, 1, 40)
    w = np.interp(1 - z, v["width_profile"]["t"], v["width_profile"]["w"])
    hx = 0.170 * w / v["hip_width"]
    skirt = cut_and_cap(union([tube(np.c_[0 * z, 0 * z, z * H3], hx, hx * np.interp(z, [0, 0.5, 1], [0.62, 0.66, 0.74]))]),
                        [lambda p, e: p[2] < 0.022 + e, lambda p, e: p[2] > H3 - 0.022 + e])
    # Wrong unit and wrong axis for every file (applied to the vertices, so no node transform gives it away).
    jobs = {"dummy_outer": (outer, 100.0, Matrix.Rotation(np.pi / 2, 4, "Z")),     # centimetres, turned to the side
            "dummy_skirt": (skirt, 0.5, Matrix.Rotation(-np.pi / 2, 4, "X")),        # unit cube, lying on its back
            "dummy_top": (shirt, 39.37, Matrix.Rotation(np.pi, 4, "Z") @ Matrix.Rotation(np.pi / 2, 4, "X"))}  # inches, lying and turned round
    for name, (me, s, R) in jobs.items():
        me.transform(R @ Matrix.Scale(s, 4))
        ob = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(ob)
        for o in bpy.context.scene.objects:
            o.select_set(o == ob)
        bpy.ops.export_scene.gltf(filepath=f"{a.out}/{name}.glb", export_format="GLB", use_selection=True)
        print(name, len(me.polygons), "faces", np.ptp([x.co[:] for x in me.vertices], axis=0).round(2).tolist())


if __name__ == "__main__":
    main()
