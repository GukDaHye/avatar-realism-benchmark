"""Shared helpers of the multi-layer harness. Path-free geometry and material code is imported from scripts/garment (read only).

Layer contract: one .blend and one web .glb per garment, metres, worn on the canonical mannequin, textures packed.
Blender axes everywhere in Python: +Z up, facing -Y, +X = subject-left. Every mesh is garment unless its name starts with
gnm_mannequin, it has a body_preset property, or it is a bone-shape helper of the glTF importer.
"""
import json
import os
import re
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "garment", "remote"), os.path.join(HERE, "..", "..", "remote")]
import ml_guard  # noqa: E402,F401
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402
import garment_common as gc  # noqa: E402
import verify_garment_metrics as vm  # noqa: E402

GB = ml_guard.GB
MANNEQUIN_DIR = f"{GB}/outputs/mannequin"
STAGING_DIR = f"{GB}/tmp/inputs"  # the only place where conversion jobs may put input photos and crops
BODY_BLEND = f"{MANNEQUIN_DIR}/gnm_mannequin.blend"
LAYERS = ("top", "bottom", "jacket")
STYLES = ("untucked", "tucked_in")


def pairs(present, style):
    """(name, inner, outer) for every active pair. Only top/bottom depends on the style."""
    order = {"top_vs_bottom": ("bottom", "top") if style == "untucked" else ("top", "bottom"),
             "top_vs_jacket": ("top", "jacket"), "bottom_vs_jacket": ("bottom", "jacket")}
    return [(n, i, o) for n, (i, o) in order.items() if i in present and o in present]


def body():
    return gc.BodyPreset("base", f"{MANNEQUIN_DIR}/mannequin_presets.npz")


def landmarks():
    with open(f"{MANNEQUIN_DIR}/mannequin_landmarks.json") as f:
        return json.load(f)["presets"]["base"]


def bvh(v, t):
    return BVHTree.FromPolygons(np.asarray(v, float).tolist(), np.asarray(t).tolist())


# --- GLB without an importer ------------------------------------------------------------------------------------------
def glb_json(path):
    with open(path, "rb") as f:
        magic, _, _ = struct.unpack("<III", f.read(12))
        n, kind = struct.unpack("<II", f.read(8))
        if magic != 0x46546C67 or kind != 0x4E4F534A:
            raise SystemExit(f"not a GLB file: {path}")
        g = json.loads(f.read(n))
        head = f.read(8)
        return g, f.read(struct.unpack("<II", head)[0]) if len(head) == 8 else b""


def is_draco(path):
    return "KHR_draco_mesh_compression" in glb_json(path)[0].get("extensionsUsed", [])


def decoded(path, folder):
    """Plain copy of a Draco GLB: the bpy wheel cannot read Draco."""
    if not is_draco(path):
        return path
    out = os.path.join(folder, "plain.glb")
    subprocess.run([f"{GB}/tools/bin/draco-glb", "decode", os.path.abspath(path), out], check=True, stdout=subprocess.DEVNULL)
    return out


def glb_triangles(path):
    """Rest-pose triangles in file order: (centroids in glTF axes, mean UV per triangle).

    Order = glTF mesh index, then primitive index, then index buffer. occlusion_masks.json and the web viewer use the same order.
    """
    with tempfile.TemporaryDirectory() as d:
        g, blob = glb_json(decoded(path, d))
    kind = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}

    def read(i):
        a, w = g["accessors"][i], {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[g["accessors"][i]["type"]]
        bv, t = g["bufferViews"][a["bufferView"]], np.dtype(kind[a["componentType"]])
        o, step = bv.get("byteOffset", 0) + a.get("byteOffset", 0), bv.get("byteStride") or t.itemsize * w
        raw = np.frombuffer(blob, np.uint8, step * (a["count"] - 1) + t.itemsize * w, o)
        x = np.lib.stride_tricks.as_strided(raw, (a["count"], t.itemsize * w), (step, 1)).copy().view(t).reshape(-1, w)
        return x / np.iinfo(t).max if a.get("normalized") else x
    C, U = [], []
    for me in g["meshes"]:
        for p in me["primitives"]:
            t = read(p["indices"]).reshape(-1, 3).astype(int)
            C.append(read(p["attributes"]["POSITION"])[t].mean(1))
            U.append(read(p["attributes"]["TEXCOORD_0"])[t].mean(1) if "TEXCOORD_0" in p["attributes"] else np.zeros((len(t), 2)))
    return np.concatenate(C), np.concatenate(U)


# --- loading ----------------------------------------------------------------------------------------------------------
def garment_meshes(scene=None):
    helpers = {b.custom_shape for o in bpy.data.objects if o.type == "ARMATURE" for b in o.pose.bones if b.custom_shape}
    return [o for o in (scene or bpy.context.scene).objects if o.type == "MESH" and o not in helpers and not o.hide_render
            and len(o.data.polygons) and not gc.is_body(o)]


def open_layer(path):
    """Garment objects of one file at frame 0."""
    vm.image_pixels.__defaults__[0].clear()  # it caches by image name: a .blend and its GLB share names
    if path.lower().endswith(".blend"):
        bpy.ops.wm.open_mainfile(filepath=os.path.abspath(path), load_ui=False, use_scripts=False)
        obs = garment_meshes()
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        with tempfile.TemporaryDirectory() as d:
            bpy.ops.import_scene.gltf(filepath=os.path.abspath(decoded(path, d)))
            for im in bpy.data.images:  # the file disappears with the folder
                if im.source == "FILE" and not im.packed_file:
                    im.pack()
        order = {m.get("name"): i for i, m in enumerate(glb_json(path)[0]["meshes"])}
        obs = sorted(garment_meshes(), key=lambda o: order.get(o.data.name, len(order)))
    bpy.context.scene.frame_set(0)
    if not obs:
        raise SystemExit(f"no garment mesh in {path}")
    return obs


# --- occlusion masks --------------------------------------------------------------------------------------------------
def expand(ranges, n):
    m = np.zeros(n, bool)
    for a, k in ranges:
        if a < 0 or a + k > n:
            raise SystemExit(f"occlusion range [{a}, {k}] does not fit {n} triangles")
        m[a:a + k] = True
    return m


def web_mask(occ, layer, present, path, uv):
    """Hidden triangles of a web layer when the layers in `present` are worn; None without a rule. uv: per-corner UVs as measured."""
    rules = {k: r for k, r in ((occ or {}).get("layers", {}).get(layer, {}).get("hidden_by") or {}).items() if k in present}
    if not rules:
        return None
    c, file_uv = glb_triangles(path)
    want = occ["layers"][layer]["web_triangle_count"]
    if not len(c) == len(uv) == want:
        raise SystemExit(f"{layer}: mask is for {want} triangles, file has {len(c)}, importer gave {len(uv)}")
    if any(np.linalg.norm(c[i] - p) > 1e-3 for i, p in occ["layers"][layer]["web_probes"]):
        raise SystemExit(f"{layer}: occlusion mask belongs to another file (probe triangles do not match)")
    if np.abs(uv.mean(1) - file_uv * [1, -1] - [0, 1]).max() > 1e-3:
        raise SystemExit(f"{layer}: the importer changed the triangle order; the mask cannot be applied")
    return np.logical_or.reduce([expand(r["web_triangle_ranges"], want) for r in rules.values()])


def blend_mask(occ, layer, present, obs):
    """Same for a .blend: boolean face attributes, which survive Solidify and other modifiers."""
    rules = [r["blend_face_attribute"] for k, r in ((occ or {}).get("layers", {}).get(layer, {}).get("hidden_by") or {}).items() if k in present]
    if not rules:
        return None
    dg, out = bpy.context.evaluated_depsgraph_get(), []
    for o in obs:
        ev = o.evaluated_get(dg)
        me = ev.to_mesh()
        me.calc_loop_triangles()
        poly = np.empty(len(me.loop_triangles), np.int32)
        me.loop_triangles.foreach_get("polygon_index", poly)
        out.append(polygon_flags(me, rules)[poly])
        ev.to_mesh_clear()
    return np.concatenate(out)


def polygon_flags(me, names):
    m = np.zeros(len(me.polygons), bool)
    for n in names:
        a = me.attributes.get(n)
        if a is None:
            continue
        if a.domain != "FACE" or a.data_type != "BOOLEAN":
            raise SystemExit(f"{me.name}: {n} must be a boolean face attribute")
        x = np.empty(len(me.polygons), bool)
        a.data.foreach_get("value", x)
        m |= x
    return m


# --- colour -----------------------------------------------------------------------------------------------------------
def principled(name):
    m = bpy.data.materials.get(name)
    return next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if m and m.node_tree else None


def base_color(mats, tri, uv):
    """(sRGB 0..1, Lab) of the base colour at samples; None when a material does not use a plain image or constant."""
    rgb, lab = np.full((len(uv), 3), np.nan), np.full((len(uv), 3), np.nan)
    for name in set(mats):
        sel, b = mats[tri] == name, principled(name)
        if not sel.any():
            continue
        c = vm.base_color_lab(b.inputs["Base Color"], uv[sel]) if b else None
        if c is None:
            return None, None
        lab[sel] = c
        s = b.inputs["Base Color"]
        if s.is_linked:
            n = s.links[0].from_node
            x = np.stack([vm.sample(n, uv[sel], k) for k in range(3)], 1)
            linear = n.image.colorspace_settings.name != "sRGB" or n.image.is_float
        else:
            x, linear = np.tile(np.array(s.default_value[:3]), (int(sel.sum()), 1)), True
        rgb[sel] = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 0) ** (1 / 2.4) - 0.055) if linear else x
    return rgb, lab


def visible_from(direction, v, t, p, tri, blockers, min_cos=0.3):
    """Samples that an observer at `direction` sees: facing it, with no cloth, body or other blocker in the way."""
    d = np.asarray(direction, float)
    n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-18)
    out, trees, D = np.zeros(len(p), bool), [bvh(v, t), *blockers], Vector(d)
    for i in np.flatnonzero(np.abs(n[tri] @ d) > min_cos):  # abs: winding is not trusted
        q = Vector(p[i] + d * 2e-4)
        out[i] = all(x.ray_cast(q, D, 2.0)[0] is None for x in trees)
    return out


def norm_name(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())
