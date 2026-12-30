"""Shared helpers of the tee harness. Geometry and material code is imported from scripts/garment (read only).

Garment contract: .blend in metres (+Z up, facing -Y) worn on the canonical mannequin, textures packed, plus a web .glb.
Every mesh is garment unless its name starts with gnm_mannequin or it has a body_preset property.
"""
import json
import os
import re
import struct
import subprocess
import sys
import tempfile

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "garment", "remote"), os.path.join(HERE, "..", "..", "remote")]
import garment_common as gc  # noqa: E402
import verify_garment_metrics as vm  # noqa: E402

GB = "/home/higgs/garment-tee-bench"
MANNEQUIN_DIR = f"{GB}/outputs/mannequin"
STAGING_DIR = f"{GB}/tmp/inputs"  # the only place where conversion jobs may put input photos and crops
BODY_BLEND = f"{MANNEQUIN_DIR}/gnm_mannequin.blend"


def body():
    return gc.BodyPreset("base", f"{MANNEQUIN_DIR}/mannequin_presets.npz")


def landmarks():
    with open(f"{MANNEQUIN_DIR}/mannequin_landmarks.json") as f:
        return json.load(f)["presets"]["base"]


def glb_json(path):
    """(glTF JSON, binary chunk) without any importer."""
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


def garment_meshes(scene=None):
    """Garment meshes, without the bone-shape helpers that Blender's glTF importer adds."""
    helpers = {b.custom_shape for o in bpy.data.objects if o.type == "ARMATURE" for b in o.pose.bones if b.custom_shape}
    return [o for o in (scene or bpy.context.scene).objects if o.type == "MESH" and o not in helpers and not o.hide_render
            and len(o.data.polygons) and not gc.is_body(o)]


def open_tee(path):
    vm.image_pixels.__defaults__[0].clear()  # it caches by image name: a .blend and its GLB share names
    if path.lower().endswith(".blend"):
        bpy.ops.wm.open_mainfile(filepath=os.path.abspath(path), load_ui=False, use_scripts=False)
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        with tempfile.TemporaryDirectory() as d:
            if is_draco(path):  # the bpy wheel cannot read Draco
                subprocess.run([f"{GB}/tools/bin/draco-glb", "decode", os.path.abspath(path), f"{d}/plain.glb"], check=True, stdout=subprocess.DEVNULL)
                path = f"{d}/plain.glb"
            bpy.ops.import_scene.gltf(filepath=os.path.abspath(path))
            for im in bpy.data.images:  # the file disappears with the folder
                if im.source == "FILE" and not im.packed_file:
                    im.pack()
    bpy.context.scene.frame_set(0)
    obs = garment_meshes()
    if not obs:
        raise SystemExit(f"no garment mesh in {path}")
    return obs


def bvh(v, t):
    return BVHTree.FromPolygons(np.asarray(v, float).tolist(), np.asarray(t).tolist())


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


def visible_from(direction, v, t, p, tri, skin, min_cos=0.3):
    """Samples that an observer at `direction` sees: facing it, with no cloth or body in the way."""
    d = np.asarray(direction, float)
    n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-18)
    out, tree, D = np.zeros(len(p), bool), bvh(v, t), Vector(d)
    for i in np.flatnonzero(np.abs(n[tri] @ d) > min_cos):  # abs: winding is not trusted
        q = Vector(p[i] + d * 2e-4)
        out[i] = tree.ray_cast(q, D, 2.0)[0] is None and skin.ray_cast(q, D, 2.0)[0] is None
    return out


def norm_name(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())
