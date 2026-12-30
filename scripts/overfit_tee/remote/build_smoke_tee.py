#!/usr/bin/env python3
"""Procedural white overfit drop-shoulder tee for the harness smoke test. NOT a benchmark garment: no photo and no model is used.

  build_smoke_tee.py --out <dir>        smoke_tee.blend, smoke_tee.glb (Draco), smoke_extra.json. CPU, render-python.

Shape: the zero level of a distance field. At neck and shoulder it lies 4 mm off the skin; below the bust it is a tube
around the convex hull of the body that never narrows downward, so the cloth hangs instead of following the waist.
"""
import argparse
import json
import os
import subprocess
import sys

import bpy  # first: the bpy wheel provides bmesh and mathutils
import bmesh
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import ConvexHull, cKDTree
from skimage.measure import marching_cubes

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tee_common as tc  # noqa: E402

VOXEL, HEM_Z, CUFF_T = 0.004, 0.775, 0.74
WEB_TRIS, TEX = 24_000, 2048
FABRIC, TEXT = 0.845, "Creativity doesn't sleep"
TRUNK = ("hips", "spine_1", "spine_2", "spine_3", "neck", "left_leg", "right_leg", "left_shoulder", "right_shoulder")
step = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))


def field(b, J):
    """Garment distance field on a grid. Negative inside the shirt."""
    arms = [b.joint_names.index(f"{s}_{j}") for s in ("left", "right") for j in ("arm", "elbow")]
    zone = np.isin(b.dom, [b.joint_names.index(n) for n in TRUNK] + arms) & (b.v[:, 2] > 0.62)
    q = b.quads[zone[b.quads].all(1)]
    s, r = (g.ravel() for g in np.meshgrid(*[(np.arange(5) + 0.5) / 5] * 2))
    w = np.stack([(1 - s) * (1 - r), s * (1 - r), s * r, (1 - s) * r], 1)  # 25 points per quad: vertices alone are too sparse
    P, N = (np.einsum("nk,qkc->qnc", w, a[q]).reshape(-1, 3) for a in (b.v, b.n))
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    is_arm = np.repeat(np.isin(b.dom[q[:, 0]], arms), len(w))
    lo, hi = np.array([-0.52, -0.27, 0.66]), np.array([0.52, 0.27, 1.50])
    ax = [np.arange(lo[i], hi[i], VOXEL) for i in range(3)]
    G = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    d, i = cKDTree(P).query(G, workers=-1)
    d = np.where(((G - P[i]) * N[i]).sum(1) >= 0, d, -d)
    x, y, z = G.T
    ease = 0.004 + 0.014 * step(z, 1.34, 1.20)                              # torso: 4 mm at the anchors, 18 mm at the chest
    t = np.zeros(len(G))
    for side in ("left", "right"):
        a, e = J[f"{side}_arm"], J[f"{side}_elbow"]
        k = (G - a) @ (e - a) / ((e - a) @ (e - a))
        t = np.where((x > 0) == (a[0] > 0), k, t)
        dn = np.array([0, 0, -1.0]) - (e - a) * (-(e - a)[2]) / ((e - a) @ (e - a))
        below = np.clip((G - a) @ (dn / np.linalg.norm(dn)) / 0.05, -1, 1)
        phi = np.arctan2((G - a) @ (dn / np.linalg.norm(dn)), y - a[1])
        sleeve = 0.004 + step(k, 0.05, 0.6) * (0.022 + 0.008 * below + 0.003 * np.cos(5 * phi + 4 * k))
        ease = np.where(is_arm[i] & ((x > 0) == (a[0] > 0)), np.maximum(sleeve, 0.004), ease)
    shape = [len(g) for g in ax]
    ease = gaussian_filter(ease.reshape(shape), 5).ravel()  # arm and torso rules meet at the shoulder: no step there
    f_body = d - ease

    # Hanging tube below the bust.
    yc, th = 0.0, np.linspace(-np.pi, np.pi, 181)
    u = np.stack([np.sin(th), -np.cos(th)], 1)
    zs, trunk = np.arange(0.66, 1.29, 0.01), P[~is_arm]
    yc = float(np.mean([np.ptp(trunk[abs(trunk[:, 2] - k) < 0.006, 1]) / 2 + trunk[abs(trunk[:, 2] - k) < 0.006, 1].min() for k in zs]))
    R = np.zeros((len(zs), len(th)))
    for k, h in enumerate(zs):
        c = trunk[abs(trunk[:, 2] - h) < 0.006][:, :2] - [0, yc]
        hull = ConvexHull(c)
        n, o = hull.equations[:, :2], -hull.equations[:, 2]
        dot = u @ n.T
        R[k] = np.where(dot > 1e-6, o / np.where(dot > 1e-6, dot, 1), np.inf).min(1)
    for k in range(len(zs) - 2, -1, -1):
        R[k] = np.maximum(R[k], R[k + 1] * 0.998)  # cloth never comes back in below a wider place
    R = gaussian_filter(R, (2, 3), mode=("nearest", "wrap"))
    a = np.arctan2(x, -(y - yc))
    at = map_coordinates(R, [(z - zs[0]) / 0.01, (a + np.pi) / (2 * np.pi) * 180], order=1, mode="nearest")
    amp = 0.017 * step(z, 1.20, 0.84)
    folds = 0.45 * np.cos(9 * a + 0.8 + 1.5 * (z - 1)) + 0.33 * np.cos(14 * a + 2.0 - 2.2 * (z - 1)) + 0.22 * np.cos(5 * a - 1.1 + 3 * (z - 1))
    f_tube = np.hypot(x, y - yc) - at - 0.026 - amp * folds + 9 * np.maximum(z - 1.13, 0) ** 2
    h = np.clip(0.5 + 0.5 * (f_tube - f_body) / 0.05, 0, 1)
    f = f_tube * (1 - h) + f_body * h - 0.05 * h * (1 - h)                  # smooth union: only ever moves outward
    return f.reshape(shape), lo


def cut_openings(me, b, J):
    bm = bmesh.new()
    bm.from_mesh(me)
    tag = bm.verts.layers.int.new("arm")
    side = np.array([1 if n in ("left_arm", "left_elbow") else -1 if n in ("right_arm", "right_elbow") else 0 for n in b.joint_names])
    co = np.array([v.co for v in bm.verts])
    near = side[b.dom[b.surface[cKDTree(b.v[b.surface]).query(co)[1]]]]
    for v, k in zip(bm.verts, near):
        v[tag] = int(k)

    def cut(p, n, part=None):
        fs = [f for f in bm.faces if part is None or all(v[tag] == part for v in f.verts)]
        geom = fs + list({e for f in fs for e in f.edges}) + list({v for f in fs for v in f.verts})
        bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-6, plane_co=p, plane_no=n, clear_outer=True)
    cut((0, 0, HEM_Z), (0, 0, -1))
    for s, k in (("left", 1), ("right", -1)):
        d = J[f"{s}_elbow"] - J[f"{s}_arm"]
        cut(J[f"{s}_arm"] + CUFF_T * d, d, k)
    t = np.radians(27)
    cut((0, J["neck"][1], 1.384), (0, -np.sin(t), np.cos(t)))
    todo, best = set(bm.verts), set()  # largest connected piece
    while todo:
        stack = [todo.pop()]
        comp = set(stack)
        while stack:
            for e in stack.pop().link_edges:
                for o in e.verts:
                    if o not in comp:
                        comp.add(o)
                        stack.append(o)
        todo -= comp
        best = max(best, comp, key=len)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v not in best], context="VERTS")
    bmesh.ops.triangulate(bm, faces=bm.faces)  # the cuts leave quads
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if sum(f.normal.y * f.calc_area() * f.calc_center_median().y for f in bm.faces) < 0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
    edges = [e for e in bm.edges if e.is_boundary]
    loops, seen = 0, set()
    for e in edges:
        if e not in seen:
            loops, stack = loops + 1, [e]
            while stack:
                c = stack.pop()
                if c not in seen:
                    seen.add(c)
                    stack += [o for v in c.verts for o in v.link_edges if o.is_boundary and o not in seen]
    bm.verts.layers.int.remove(tag)
    bm.to_mesh(me)
    bm.free()
    return loops


def unwrap(ob, J):
    """Two islands, front and back, stacked in the unit square. Returns metres per UV unit and the front island's placement."""
    me = ob.data
    v = np.array([p.co for p in me.vertices])
    f = np.array([p.vertices for p in me.polygons])
    c = v[f].mean(1)
    ya = np.interp(abs(c[:, 0]), [0.10, J["left_arm"][0], J["left_elbow"][0]], [0.0, J["left_arm"][1], J["left_elbow"][1]])
    front = c[:, 1] < ya
    edge = {}
    for i, p in enumerate(me.polygons):
        for k in p.edge_keys:
            edge.setdefault(k, []).append(i)
    for e in me.edges:
        s = edge[e.key]
        e.use_seam = bool(len(s) == 2 and front[s[0]] != front[s[1]])
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    me.uv_layers.new(name="UVMap")
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.unwrap(method="CONFORMAL", margin=0)
    bpy.ops.object.mode_set(mode="OBJECT")
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers[0].uv.foreach_get("vector", uv)
    uv = uv.reshape(-1, 3, 2)
    out, box = np.zeros_like(uv), {}
    for name, sel, sx in (("front", front, 1), ("back", ~front, -1)):
        a, t = uv[sel].reshape(-1, 2), v[f[sel]].reshape(-1, 3)[:, [0, 2]] * [sx, 1]  # what a viewer of that side sees
        ca, ct = a.mean(0), t.mean(0)
        M = (a - ca).T @ (t - ct)
        U, S, Vt = np.linalg.svd(M)
        D = np.diag([1, np.sign(np.linalg.det(U @ Vt))])
        Rm = U @ D @ Vt
        # Scale from surface area, not from the projection: UV units become cloth metres.
        tri3, tri2 = v[f[sel]], uv[sel]
        A3 = np.linalg.norm(np.cross(tri3[:, 1] - tri3[:, 0], tri3[:, 2] - tri3[:, 0]), axis=1).sum()
        e1, e2 = tri2[:, 1] - tri2[:, 0], tri2[:, 2] - tri2[:, 0]
        k = np.sqrt(A3 / abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum())
        out[sel] = ((a - ca) @ Rm * k + ct).reshape(-1, 3, 2)
        box[name] = (out[sel].min((0, 1)), out[sel].max((0, 1)))
    size = np.max([hi - lo for lo, hi in box.values()], 0)
    scale = min(0.98 / size[0], 0.485 / size[1])
    place = {}
    for name, sel, y0 in (("front", front, 0.75), ("back", ~front, 0.25)):
        mid = sum(box[name]) / 2
        out[sel] = (out[sel] - mid) * scale + [0.5, y0]
        place[name] = (mid, y0)
    me.uv_layers[0].uv.foreach_set("vector", out.astype(np.float32).ravel())
    return 1 / scale, place


def image(name, rgb, srgb):
    """rgb: H x W x 3, row 0 at the TOP."""
    h, w = rgb.shape[:2]
    im = bpy.data.images.new(name, w, h)
    im.colorspace_settings.name = "sRGB" if srgb else "Non-Color"
    px = np.ones((h, w, 4), np.float32)
    px[..., :3] = rgb[::-1]
    im.pixels.foreach_set(px.ravel())
    im.pack()
    return im


def base_texture(metres, place):
    rng = np.random.default_rng(3)
    n = gaussian_filter(rng.normal(0, 1, (TEX, TEX)), 1.2)
    white = np.clip(FABRIC + 0.006 * n / n.std(), 0, 0.860)[..., None]  # headroom below 0.88: JPEG overshoots next to black strokes
    white = white * np.array([1.0, 0.997, 0.990])
    ppm = TEX / metres
    path = f"{tc.GB}/envs/render/fonts/Ubuntu-LI.ttf"  # thin italic strokes: the closest thing to script in fonts-conda-forge
    S = 4  # supersampled strokes
    size = 10
    while ImageFont.truetype(path, size + 4).getlength(TEXT) < 0.50 * ppm * S:
        size += 4
    font = ImageFont.truetype(path, size)
    w, h = int(font.getlength(TEXT)) + 80, size * 2
    layer = Image.new("L", (w, h), 0)
    ImageDraw.Draw(layer).text((40, h // 4), TEXT, font=font, fill=255)
    layer = layer.rotate(48, expand=True, resample=Image.BICUBIC)
    layer = layer.resize((layer.width // S, layer.height // S), Image.LANCZOS)
    (mid, y0) = place["front"]
    cx, cy = (np.array([0.0, 1.075]) - mid) / metres + [0.5, y0]
    ink = Image.new("L", (TEX, TEX), 0)
    ink.paste(layer, (int(cx * TEX - layer.width / 2), int((1 - cy) * TEX - layer.height / 2)))
    k = np.asarray(ink).astype(float)[..., None] / 255
    return white * (1 - k) + 0.09 * k, round(float(ppm) / 1000, 2), os.path.basename(path)


def jersey_normal(size=TEX, wales=64):
    """Plain knit: columns of V-shaped stitches. One tile is `wales` columns wide."""
    y, x = np.mgrid[0:size, 0:size] / size * wales
    fx = x % 1 - 0.5
    leg = np.cos(np.pi * (2 * abs(fx) - 0.5))                      # two legs per column
    stitch = 0.5 + 0.5 * np.cos(2 * np.pi * (y - 1.1 * abs(fx)))   # V shape
    h = leg * (0.55 + 0.45 * stitch)
    g = [np.roll(h, -1, k) - np.roll(h, 1, k) for k in (1, 0)]     # row 0 is the top: green points up in the image
    s = 0.75 * size / 1024 * 64 / wales
    n = np.dstack([-g[0] * s, g[1] * s, np.ones_like(h)])
    return n / np.linalg.norm(n, axis=2, keepdims=True) * 0.5 + 0.5


def material(base, orm, normal, repeat):
    m = bpy.data.materials.new("smoke_cotton_jersey")
    nt = m.node_tree
    N, L = nt.nodes.new, nt.links.new
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    for k, v in {"Metallic": 0.0, "Specular IOR Level": 0.2, "Sheen Weight": 0.32, "Sheen Roughness": 0.65}.items():
        b.inputs[k].default_value = v
    uv, mp = N("ShaderNodeUVMap"), N("ShaderNodeMapping")
    uv.uv_map = "UVMap"
    mp.inputs["Scale"].default_value = (repeat, repeat, 1)
    L(uv.outputs[0], mp.inputs["Vector"])
    tb, to, tn = (N("ShaderNodeTexImage") for _ in range(3))
    tb.image, to.image, tn.image = base, orm, normal
    for t in (tb, to):
        L(uv.outputs[0], t.inputs["Vector"])
    L(mp.outputs[0], tn.inputs["Vector"])
    L(tb.outputs["Color"], b.inputs["Base Color"])
    sep, nm = N("ShaderNodeSeparateColor"), N("ShaderNodeNormalMap")
    L(to.outputs["Color"], sep.inputs[0])
    L(sep.outputs["Green"], b.inputs["Roughness"])
    L(sep.outputs["Blue"], b.inputs["Metallic"])
    L(tn.outputs["Color"], nm.inputs["Color"])
    L(nm.outputs[0], b.inputs["Normal"])
    g = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")  # the glTF exporter reads occlusion from this group
    g.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    n = N("ShaderNodeGroup")
    n.node_tree = g
    L(sep.outputs["Red"], n.inputs["Occlusion"])
    m.use_backface_culling = False
    return m, to


def bake_ao(ob, m, node):
    """Fold occlusion of the cloth alone, baked on the CPU into the AO channel."""
    s = bpy.context.scene
    s.render.engine, s.cycles.device, s.cycles.samples = "CYCLES", "CPU", 64
    s.world = s.world or bpy.data.worlds.new("w")
    s.world.light_settings.distance = 0.12
    im = bpy.data.images.new("ao_tmp", TEX, TEX, is_data=True)
    t = m.node_tree.nodes.new("ShaderNodeTexImage")
    t.image = im
    for n in m.node_tree.nodes:
        n.select = False
    t.select = True
    m.node_tree.nodes.active = t
    bpy.ops.object.bake(type="AO", margin=16)
    px = np.empty(TEX * TEX * 4, np.float32)
    im.pixels.foreach_get(px)
    ao = gaussian_filter(px.reshape(TEX, TEX, 4)[..., 0], 2.0)
    m.node_tree.nodes.remove(t)
    bpy.data.images.remove(im)
    q = np.empty(TEX * TEX * 4, np.float32)
    node.image.pixels.foreach_get(q)
    q = q.reshape(TEX, TEX, 4)
    q[..., 0] = np.clip(ao, 0, 1)
    node.image.pixels.foreach_set(q.ravel())
    node.image.pack()
    return [round(float(x), 3) for x in np.quantile(ao[ao > 0.02], [0.05, 0.5, 0.95])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    b = tc.body()
    J = {n: np.array(p) for n, p in tc.landmarks()["joints"].items()}
    f, lo = field(b, J)
    v, t, _, _ = marching_cubes(f, 0.0, spacing=(VOXEL,) * 3)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    me = bpy.data.meshes.new("smoke_tee")
    me.from_pydata((v + lo).tolist(), [], t.tolist())
    ob = bpy.data.objects.new("smoke_tee", me)
    bpy.context.scene.collection.objects.link(ob)
    loops = cut_openings(me, b, J)
    metres, place = unwrap(ob, J)
    base, px_mm, fnt = base_texture(metres, place)
    rng = np.random.default_rng(5)
    rough = gaussian_filter(rng.normal(0, 1, (TEX, TEX)), 1.5)
    orm = np.dstack([np.ones((TEX, TEX)), np.clip(0.84 + 0.012 * rough / rough.std(), 0.79, 0.89), np.zeros((TEX, TEX))])
    m, node = material(image("tee_base_color", base, True), image("tee_orm", orm, False), image("tee_jersey_normal", jersey_normal(), False), metres / 0.045)
    me.materials.append(m)
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    ao = bake_ao(ob, m, node)

    # Web: one decimated double-sided layer, Draco. Blend: the dense mesh as 1.4 mm solid cloth.
    dec = ob.modifiers.new("web", "DECIMATE")
    dec.ratio, dec.use_collapse_triangulate = min(1, WEB_TRIS / len(me.polygons)), True
    plain = f"{a.out}/plain.glb"
    # The exporter writes the sheen TINT as sheenColorFactor and drops the weight: put weight x tint into the tint for the export.
    bsdf = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    tint, keep = bsdf.inputs["Sheen Tint"], tuple(bsdf.inputs["Sheen Tint"].default_value)
    tint.default_value = [x * bsdf.inputs["Sheen Weight"].default_value for x in keep[:3]] + [1]
    bpy.ops.export_scene.gltf(filepath=plain, export_format="GLB", export_yup=True, use_selection=True, export_apply=True, export_image_format="JPEG", export_image_quality=97)
    tint.default_value = keep
    ob.modifiers.remove(dec)
    subprocess.run([f"{tc.GB}/tools/bin/draco-glb", "encode", plain, f"{a.out}/smoke_tee.glb"], check=True)
    os.remove(plain)
    sol = ob.modifiers.new("cloth_thickness", "SOLIDIFY")
    sol.thickness, sol.offset, sol.use_rim = 0.0014, 1.0, True
    split = ob.modifiers.new("sharp_rim", "EDGE_SPLIT")
    split.split_angle, split.use_edge_sharp = np.radians(50), False
    bpy.context.preferences.filepaths.save_version = 0  # no .blend1
    bpy.ops.wm.save_as_mainfile(filepath=f"{a.out}/smoke_tee.blend", compress=True)
    with open(f"{a.out}/smoke_extra.json", "w") as fh:
        json.dump({"note": "procedural smoke tee: no conversion model ran, so cold/warm inference times do not exist",
                   "licenses": [{"name": "google/gnm-v4 (body surface)", "license": "Apache-2.0"}, {"name": "three.js, react, react-dom, @react-three/fiber", "license": "MIT"},
                                {"name": "gltf-transform", "license": "MIT"}, {"name": "draco3dgltf", "license": "Apache-2.0"},
                                {"name": "Blender / bpy 5.2.6", "license": "GPL-3.0-or-later", "role": "verification_only"}]}, fh, indent=1)
    print(json.dumps({"vertices": len(me.vertices), "triangles": len(me.polygons), "open_boundaries": loops, "texel_density_px_per_mm": px_mm, "font": fnt, "ao_p5_p50_p95": ao}))


if __name__ == "__main__":
    main()
