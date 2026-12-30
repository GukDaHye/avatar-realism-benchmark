#!/usr/bin/env python3
"""Procedural untucked three-layer outfit for the harness smoke test. NOT a benchmark garment: no photo, model or simulation.

  build_smoke_outfit.py --out <dir>     smoke_{top,bottom,jacket}.{blend,glb}, occlusion_masks.json, smoke_extra.json. CPU, render-python.

Shapes are zero levels of distance fields on one grid, so nesting is constructed: the tee field is at least 8 mm outside the
trousers field, and the jacket field at least 9 mm outside the tee field. Layers are built in parallel processes.
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "overfit_tee", "remote")]
import ml_common as mc  # noqa: E402  (first: guard, then bpy)
import bmesh  # noqa: E402
import bpy  # noqa: E402
import ml_occlusion as occ  # noqa: E402
import numpy as np  # noqa: E402
import tee_common  # noqa: E402
tee_common.GB = mc.GB  # the Part 3 module is reused read only; nothing may resolve into its workspace
import build_smoke_tee as st  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from skimage.measure import marching_cubes  # noqa: E402

VOX, TEX, TEXT = st.VOXEL, 2048, "Creativity doesn't sleep"
SPEC = {"top": dict(tris=24_000, solid=0.0014, sheen=0.32, rough=0.84, rgb=(0.845, 0.842, 0.837), tint=(1, 1, 1)),
        "bottom": dict(tris=24_000, solid=0.0018, sheen=0.28, rough=0.82, rgb=(0.200, 0.202, 0.215), tint=(0.94, 0.95, 1)),
        "jacket": dict(tris=28_000, solid=0.0024, sheen=0.34, rough=0.80, rgb=(0.700, 0.535, 0.365), tint=(1, 0.88, 0.72))}
HEM = {"top": 0.775, "bottom": 0.055, "jacket": 0.70}
step = st.step


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def trousers_field(b, lo, shape):
    """Negative inside. Skin offset at waist and hip, one wide tube per leg, split between the legs below z = 0.70."""
    names = ("hips", "spine_1", "spine_2", "left_leg", "right_leg", "left_knee", "right_knee", "left_foot", "right_foot")
    q = b.quads[np.isin(b.dom, [b.joint_names.index(n) for n in names])[b.quads].all(1)]
    s, r = (g.ravel() for g in np.meshgrid(*[(np.arange(5) + 0.5) / 5] * 2))
    w = np.stack([(1 - s) * (1 - r), s * (1 - r), s * r, (1 - s) * r], 1)
    P, N = (np.einsum("nk,qkc->qnc", w, a[q]).reshape(-1, 3) for a in (b.v, b.n))
    G = np.stack(np.meshgrid(*[lo[i] + VOX * np.arange(shape[i]) for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
    d, i = cKDTree(P).query(G, workers=-1)
    d = np.where(((G - P[i]) * N[i]).sum(1) >= 0, d, -d)
    x, y, z = G.T
    body = d - (0.004 + 0.007 * step(z, 1.02, 0.90))
    t = np.clip((0.75 - z) / 0.69, 0, 1)
    cx, cy, rad = 0.116 + 0.014 * t, -0.022 + 0.046 * t, 0.108 + 0.012 * t
    a = np.arctan2(abs(x) - cx, -(y - cy))
    leg = np.hypot(abs(x) - cx, y - cy) - rad - 0.004 * np.cos(6 * a) * step(z, 0.70, 0.45) + 9 * np.maximum(z - 0.72, 0) ** 2
    return np.maximum(smin(body, leg, 0.03), 0.003 - 0.35 * np.maximum(z - 0.70, 0) - abs(x)).reshape(shape)


def bisect(bm, planes, region, drop):
    """Cut along planes inside a region of faces, then delete the faces for which drop(centre) holds."""
    for co, no in planes:
        fs = [f for f in bm.faces if region(f.calc_center_median())]
        bmesh.ops.bisect_plane(bm, geom=fs + list({e for f in fs for e in f.edges}) + list({v for f in fs for v in f.verts}), dist=1e-6, plane_co=co, plane_no=no)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if region(f.calc_center_median()) and drop(f.calc_center_median())], context="FACES")


def finish(bm):
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if sum(f.normal.y * f.calc_area() * f.calc_center_median().y for f in bm.faces) < 0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)


def cut(me, layer, b, J):
    if layer != "bottom":
        st.HEM_Z, st.CUFF_T = HEM[layer], 0.74 if layer == "top" else 1.65
        st.cut_openings(me, b, J)
        if layer == "top":
            return
    bm = bmesh.new()
    bm.from_mesh(me)
    if layer == "bottom":
        everywhere = lambda c: True
        bisect(bm, [((0, 0, HEM["bottom"]), (0, 0, 1)), ((0, 0, 1.035), (0, 0, 1))], everywhere, lambda c: not HEM["bottom"] < c.z < 1.035)
    else:
        edge = lambda z: 0.070 + (1.38 - z) / 0.68 * 0.055                    # half width of the front opening: 70 mm at the neck, 125 mm at the hem
        n = np.array([0.68, 0, 0.055]) / np.hypot(0.68, 0.055)
        front, vent = lambda c: c.y < -0.02 and abs(c.x) < 0.2, lambda c: c.y > 0 and c.z < 0.9 and abs(c.x) < 0.05
        bisect(bm, [((s * 0.070, 0, 1.38), (s * n[0], 0, n[2])) for s in (1, -1)], front, lambda c: abs(c.x) < edge(c.z))
        bisect(bm, [((0.002, 0, 0), (1, 0, 0)), ((-0.002, 0, 0), (1, 0, 0)), ((0, 0, 0.88), (0, 0, 1))], vent, lambda c: abs(c.x) < 0.002 and c.z < 0.88)
    finish(bm)
    bm.to_mesh(me)
    bm.free()


def unwrap(ob, J):
    """Conformal charts cut along the sides, every chart laid at its place in the front (upper half) or back (lower half) view."""
    me = ob.data
    v, f = np.array([p.co for p in me.vertices]), np.array([p.vertices for p in me.polygons])
    c = v[f].mean(1)
    front = c[:, 1] < np.interp(abs(c[:, 0]), [0.10, J["left_arm"][0], J["left_elbow"][0]], [0.0, J["left_arm"][1], J["left_elbow"][1]])
    edge = {}
    for i, p in enumerate(me.polygons):
        for k in p.edge_keys:
            edge.setdefault(k, []).append(i)
    link = []
    for e in me.edges:
        s = edge[e.key]
        e.use_seam = bool(len(s) == 2 and front[s[0]] != front[s[1]])
        if len(s) == 2 and not e.use_seam:
            link.append(s)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    link = np.array(link)
    chart = connected_components(coo_matrix((np.ones(len(link)), link.T), (len(f), len(f))), directed=False)[1]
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
    out = np.zeros_like(uv)
    for k in np.unique(chart):
        sel = chart == k
        a, t = uv[sel].reshape(-1, 2), v[f[sel]].reshape(-1, 3)[:, [0, 2]] * [1 if front[sel][0] else -1, 1]  # as a viewer of that side sees it
        ca, ct = a.mean(0), t.mean(0)
        U, _, Vt = np.linalg.svd((a - ca).T @ (t - ct))
        R = U @ np.diag([1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        T3, T2 = v[f[sel]], uv[sel]
        A3 = np.linalg.norm(np.cross(T3[:, 1] - T3[:, 0], T3[:, 2] - T3[:, 0]), axis=1).sum()
        e1, e2 = T2[:, 1] - T2[:, 0], T2[:, 2] - T2[:, 0]
        out[sel] = ((a - ca) @ R * np.sqrt(A3 / max(abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum(), 1e-12)) + ct).reshape(-1, 3, 2)
    box = {s: (out[m].min((0, 1)), out[m].max((0, 1))) for s, m in (("front", front), ("back", ~front))}
    size = np.max([hi - lo for lo, hi in box.values()], 0)
    scale, place = min(0.98 / size[0], 0.485 / size[1]), {}
    for s, m, y0 in (("front", front, 0.75), ("back", ~front, 0.25)):
        mid = sum(box[s]) / 2
        out[m] = (out[m] - mid) * scale + [0.5, y0]
        place[s] = (mid, y0)
    me.uv_layers[0].uv.foreach_set("vector", out.astype(np.float32).ravel())
    return 1 / scale, place


def base_texture(layer, metres, place):
    n = gaussian_filter(np.random.default_rng(3).normal(0, 1, (TEX, TEX)), 1.2)
    rgb = np.array(SPEC[layer]["rgb"]) * (1 + (0.006 if layer == "top" else 0.02) * (n / n.std())[..., None])
    if layer != "top":
        return np.clip(rgb, 0, 1)
    rgb = np.clip(rgb, 0, 0.860)  # headroom below 0.88: JPEG overshoots next to black strokes
    ppm, S, size, path = TEX / metres, 4, 10, f"{mc.GB}/envs/render/fonts/Ubuntu-LI.ttf"
    while ImageFont.truetype(path, size + 4).getlength(TEXT) < 0.31 * ppm * S:
        size += 4
    font = ImageFont.truetype(path, size)
    word = Image.new("L", (int(font.getlength(TEXT)) + 80, size * 2), 0)
    ImageDraw.Draw(word).text((40, size // 2), TEXT, font=font, fill=255)
    word = word.rotate(64, expand=True, resample=Image.BICUBIC)
    word = word.resize((word.width // S, word.height // S), Image.LANCZOS)
    mid, y0 = place["front"]
    cx, cy = (np.array([0.0, 1.07]) - mid) / metres + [0.5, y0]
    ink = Image.new("L", (TEX, TEX), 0)
    ink.paste(word, (int(cx * TEX - word.width / 2), int((1 - cy) * TEX - word.height / 2)))
    k = np.asarray(ink).astype(float)[..., None] / 255
    return rgb * (1 - k) + 0.09 * k


def twill_normal():
    y, x = np.mgrid[0:TEX, 0:TEX] / TEX * 64
    h = 0.5 + 0.5 * np.cos(2 * np.pi * (x + y))
    g = [np.roll(h, -1, k) - np.roll(h, 1, k) for k in (1, 0)]
    n = np.dstack([-g[0] * 1.2, g[1] * 1.2, np.ones_like(h)])
    return n / np.linalg.norm(n, axis=2, keepdims=True) * 0.5 + 0.5


def stage_layer(layer, out):
    s, name = SPEC[layer], f"smoke_{layer}"
    b, J = mc.body(), {n: np.array(p) for n, p in mc.landmarks()["joints"].items()}
    z = np.load(f"{out}/fields.npz")
    v, t, _, _ = marching_cubes(z[layer], 0.0, spacing=(VOX,) * 3)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    me = bpy.data.meshes.new(name)
    me.from_pydata((v + z[f"lo_{layer}"]).tolist(), [], t.tolist())
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    cut(me, layer, b, J)
    metres, place = unwrap(ob, J)
    r = gaussian_filter(np.random.default_rng(5).normal(0, 1, (TEX, TEX)), 1.5)
    orm = np.dstack([np.ones((TEX, TEX)), np.clip(s["rough"] + 0.012 * r / r.std(), 0.75, 0.89), np.zeros((TEX, TEX))])
    normal = st.jersey_normal() if layer == "top" else twill_normal()
    m, node = st.material(st.image(f"{layer}_base_color", base_texture(layer, metres, place), True), st.image(f"{layer}_orm", orm, False), st.image(f"{layer}_normal", normal, False), metres / 0.045)
    m.name = f"{name}_cloth"
    bsdf = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Sheen Weight"].default_value, bsdf.inputs["Sheen Tint"].default_value = s["sheen"], (*s["tint"], 1)
    me.materials.append(m)
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    st.bake_ao(ob, m, node)
    dec = ob.modifiers.new("web", "DECIMATE")
    dec.ratio, dec.use_collapse_triangulate = min(1, s["tris"] / len(me.polygons)), True
    tint, plain = bsdf.inputs["Sheen Tint"], f"{out}/{name}_plain.glb"
    tint.default_value = [x * s["sheen"] for x in s["tint"]] + [1]  # the exporter drops the weight: ship weight x tint
    bpy.ops.export_scene.gltf(filepath=plain, export_format="GLB", export_yup=True, use_selection=True, export_apply=True, export_image_format="JPEG", export_image_quality=97)
    tint.default_value = (*s["tint"], 1)
    ob.modifiers.remove(dec)
    subprocess.run([f"{mc.GB}/tools/bin/draco-glb", "encode", plain, f"{out}/{name}.glb"], check=True, stdout=subprocess.DEVNULL)
    os.remove(plain)
    sol = ob.modifiers.new("cloth_thickness", "SOLIDIFY")
    sol.thickness, sol.offset, sol.use_rim = s["solid"], 1.0, True
    split = ob.modifiers.new("sharp_rim", "EDGE_SPLIT")
    split.split_angle, split.use_edge_sharp = np.radians(50), False
    save(f"{out}/{name}.blend")
    return {"triangles": len(me.polygons)}


def save(path):
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=path, compress=True)


def stage_occlusion(inner, out):
    """Masks of one inner layer: found on the web files, then carried to the dense mesh by nearest triangle."""
    b, web = mc.body(), {}
    skin = mc.bvh(b.v, b.quads)
    outers = {"top": ("jacket",), "bottom": ("top", "jacket")}[inner]
    for k in (inner, *outers):
        web[k] = mc.gc.garment_arrays(mc.open_layer(f"{out}/smoke_{k}.glb"))[:2]
    v, t = web[inner]
    masks = {k: occ.hidden_triangles(v, t, mc.bvh(*web[k]), skin) for k in outers}
    ob = mc.open_layer(f"{out}/smoke_{inner}.blend")[0]
    me = ob.data
    dv, df = np.array([p.co for p in me.vertices]), np.array([p.vertices for p in me.polygons])
    near = cKDTree(v[t].mean(1)).query(dv[df].mean(1))[1]
    for k, m in masks.items():
        a = me.attributes.new(f"occluded_by_{k}", "BOOLEAN", "FACE")
        a.data.foreach_set("value", m[near])
    save(f"{out}/smoke_{inner}.blend")
    return occ.layer_entry(f"{out}/smoke_{inner}.glb", masks)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", nargs=2, help="internal")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    if a.stage:
        kind, layer = a.stage
        json.dump((stage_layer if kind == "layer" else stage_occlusion)(layer, out), open(f"{out}/{kind}_{layer}.json", "w"))
        return
    os.makedirs(out, exist_ok=True)

    def stages(kind, names):
        ps = {n: subprocess.Popen([sys.executable, os.path.abspath(__file__), "--out", out, "--stage", kind, n], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for n in names}
        res = {}
        for n, p in ps.items():
            log = p.communicate()[0]
            if p.returncode:
                raise SystemExit(f"{kind} {n} failed:\n{log[-3000:]}")
            res[n] = json.load(open(f"{out}/{kind}_{n}.json"))
            os.remove(f"{out}/{kind}_{n}.json")
        return res
    b, J = mc.body(), {n: np.array(p) for n, p in mc.landmarks()["joints"].items()}
    tee, lo = st.field(b, J)
    below = 160  # voxels between the tee grid and the floor grid: 0.66 -> 0.02
    low = np.array([lo[0], lo[1], lo[2] - below * VOX])
    trousers = trousers_field(b, low, (tee.shape[0], tee.shape[1], below + 116))
    wear = np.full(tee.shape, np.inf)
    wear[:, :, :116] = trousers[:, :, below:]
    z = lo[2] + VOX * np.arange(tee.shape[2])
    wear = wear + 9 * np.maximum(z - 1.03, 0) ** 2                             # the trousers end at 1.035: fade out above
    tee = np.minimum(smin(tee, np.minimum(wear, 1.0) - 0.010, 0.02), np.minimum(wear, 1.0) - 0.008)
    jacket = np.minimum(gaussian_filter(tee, 4) - 0.014, tee - 0.009)          # smoother than the tee: structured cloth shows no jersey folds
    np.savez(f"{out}/fields.npz", top=tee, jacket=jacket, bottom=trousers, lo_top=lo, lo_jacket=lo, lo_bottom=low)
    layers = stages("layer", list(SPEC))
    entries = stages("occlusion", ["top", "bottom"])
    os.remove(f"{out}/fields.npz")
    json.dump({"version": 1, "style": "untucked", "layers": entries}, open(f"{out}/occlusion_masks.json", "w"))
    lic = [("google/gnm-v4 (body surface)", "Apache-2.0"), ("three.js, react, react-dom, @react-three/fiber", "MIT"), ("gltf-transform", "MIT"), ("draco3dgltf", "Apache-2.0")]
    json.dump({"note": "procedural smoke outfit: no conversion model ran, so cold/warm inference times do not exist",
               "licenses": [{"name": n, "license": k} for n, k in lic] + [{"name": "Blender / bpy 5.2.6", "license": "GPL-3.0-or-later", "role": "verification_only"}]}, open(f"{out}/smoke_extra.json", "w"), indent=1)
    print(json.dumps({"layers": layers, "masked_web_triangles": {k: {o: sum(n for _, n in r["web_triangle_ranges"]) for o, r in e["hidden_by"].items()} for k, e in entries.items()}}))


if __name__ == "__main__":
    main()
