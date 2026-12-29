"""Shared helpers of the garment harness: paths, body arrays, garment loading.

Fitted garment contract (.blend):
  - every mesh object is garment, except one named gnm_mannequin or carrying a body_preset property
  - metres, Blender axes, worn on the base mannequin; modifiers are evaluated
  - shape key "max_weight_shoulder" (value 1) = garment on the max mannequin
"""
import os

import bpy
import numpy as np

GB = "/home/higgs/garment-bench"
MANNEQUIN_DIR = f"{GB}/repo/outputs/mannequin"
STAGING_DIR = f"{GB}/tmp/inputs"  # the only place where conversion jobs may put input photos and crops
MAX_KEY = "max_weight_shoulder"


class BodyPreset:
    """Exterior skin of one mannequin preset, Blender coordinates, GNM vertex order."""

    def __init__(self, preset, path=None):
        z = np.load(path or f"{MANNEQUIN_DIR}/mannequin_presets.npz")
        self.v = z[preset].astype(float)
        self.quads = z["quads"][z["skin_exterior"][z["quads"]].all(1)]
        n = np.zeros_like(self.v)
        q = self.quads
        fn = np.cross(self.v[q[:, 2]] - self.v[q[:, 0]], self.v[q[:, 3]] - self.v[q[:, 1]])
        for k in range(4):
            np.add.at(n, q[:, k], fn)
        self.n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        self.surface = np.unique(q)
        self.joints = z["joints_base" if preset == "base" else "joints_max"]
        self.dom, self.joint_names = z["dominant_joint"], [str(x) for x in z["joint_names"]]


def is_body(ob):
    return "body_preset" in ob.keys() or ob.name.startswith("gnm_mannequin")


def garment_objects():
    return [o for o in bpy.context.scene.objects if o.type == "MESH" and not o.hide_render and len(o.data.polygons) and not is_body(o)]


def open_garment(path):
    if path.lower().endswith(".blend"):
        bpy.ops.wm.open_mainfile(filepath=os.path.abspath(path), load_ui=False, use_scripts=False)
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=os.path.abspath(path))
    obs = garment_objects()
    if not obs:
        raise SystemExit(f"no garment mesh in {path}")
    return obs


def set_preset(obs, preset):
    """Returns True when every garment object has the max-body shape key."""
    found = True
    for o in obs:
        keys = o.data.shape_keys.key_blocks if o.data.shape_keys else {}
        if MAX_KEY in keys:
            keys[MAX_KEY].slider_max = 1.0
            keys[MAX_KEY].value = float(preset == MAX_KEY)
        else:
            found = False
    bpy.context.view_layer.update()
    return found


def garment_arrays(obs):
    """Evaluated world-space vertices, triangles, triangle material names, per-corner UVs (or None)."""
    dg = bpy.context.evaluated_depsgraph_get()
    V, T, M, U, off = [], [], [], [], 0
    for o in obs:
        ev = o.evaluated_get(dg)
        me = ev.to_mesh()
        v = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", v)
        w = np.array(o.matrix_world)
        v = v.reshape(-1, 3) @ w[:3, :3].T + w[:3, 3]
        me.calc_loop_triangles()
        n = len(me.loop_triangles)
        t, l, m = np.empty(n * 3, np.int32), np.empty(n * 3, np.int32), np.empty(n, np.int32)
        me.loop_triangles.foreach_get("vertices", t)
        me.loop_triangles.foreach_get("loops", l)
        me.loop_triangles.foreach_get("material_index", m)
        if me.uv_layers:
            uv = np.empty(len(me.loops) * 2, np.float32)
            (me.uv_layers.active or me.uv_layers[0]).uv.foreach_get("vector", uv)
            U.append(uv.reshape(-1, 2)[l].reshape(-1, 3, 2))
        else:
            U.append(np.zeros((n, 3, 2), np.float32))
        names = [s.material.name if s.material else "" for s in o.material_slots] or [""]
        V.append(v), T.append(t.reshape(-1, 3) + off)
        M += [names[min(i, len(names) - 1)] for i in m]
        off += len(v)
        ev.to_mesh_clear()
    return np.concatenate(V), np.concatenate(T), np.array(M), np.concatenate(U)
