"""Shared helpers for the /verify scripts: asset loading, geometry, head anchors, neck seam.

Asset convention: metres; in Blender the subject faces -Y, up is +Z, subject-left is +X
(what a glTF asset with +Y up / +Z forward becomes on import).
"""
import os
import re

import bpy
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

EYE_RE = re.compile(r"(^|[^a-z])(eye|eyes|eyeball|eyeballs|cornea|sclera|iris|pupil)", re.I)
NOT_EYE_RE = re.compile(r"lash|brow|lid|socket|shadow", re.I)
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".exr", ".webp", ".tga")


def is_eye_name(name):
    return bool(EYE_RE.search(name.replace("_", " "))) and not NOT_EYE_RE.search(name)


def load_asset(path, textures=None):
    """Open a .blend/.glb/.gltf. Returns a list of image names whose file could not be found."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".blend":
        bpy.ops.wm.open_mainfile(filepath=os.path.abspath(path), load_ui=False, use_scripts=False)
    elif ext in (".glb", ".gltf"):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=os.path.abspath(path))
    else:
        raise SystemExit(f"unsupported input: {path}")

    by_name = {}
    for root, _, files in os.walk(textures or ""):
        by_name.update({f.lower(): os.path.join(root, f) for f in files})
    missing = []
    for im in bpy.data.images:
        if im.source != "FILE" or im.packed_file:
            continue
        base = os.path.basename(im.filepath.replace("\\", "/"))
        if base.lower() in by_name:  # the pushed textures win over stale absolute paths
            im.filepath = by_name[base.lower()]
            im.reload()
        elif not os.path.exists(bpy.path.abspath(im.filepath)):
            missing.append(im.name)
    bpy.context.view_layer.update()
    return missing


def render_meshes():
    return [o for o in bpy.context.scene.objects
            if o.type == "MESH" and not o.hide_render and len(o.data.polygons)]


def mesh_arrays(ob, evaluated=False):
    """World-space arrays: verts, triangles, per-triangle material index, per-triangle loops."""
    dg = bpy.context.evaluated_depsgraph_get()
    src = ob.evaluated_get(dg) if evaluated else ob
    me = src.to_mesh() if evaluated else ob.data
    v = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", v)
    m = np.array(ob.matrix_world, np.float64)
    v = v.reshape(-1, 3)
    if not np.allclose(m, np.eye(4), atol=1e-7):
        v = (v @ m[:3, :3].T + m[:3, 3]).astype(np.float32)
    me.calc_loop_triangles()
    n = len(me.loop_triangles)
    tri, loops, mat = np.empty(n * 3, np.int32), np.empty(n * 3, np.int32), np.empty(n, np.int32)
    me.loop_triangles.foreach_get("vertices", tri)
    me.loop_triangles.foreach_get("loops", loops)
    me.loop_triangles.foreach_get("material_index", mat)
    if evaluated:
        src.to_mesh_clear()
    return v, tri.reshape(-1, 3), mat, loops.reshape(-1, 3)


def scene_soup(evaluated=False):
    """All render meshes concatenated: verts, tris, per-triangle object / material names."""
    vs, ts, objs, mats, off = [], [], [], [], 0
    for ob in render_meshes():
        v, t, m, _ = mesh_arrays(ob, evaluated)
        names = [s.material.name if s.material else "" for s in ob.material_slots] or [""]
        vs.append(v)
        ts.append(t + off)
        objs += [ob.name] * len(t)
        mats += [names[min(i, len(names) - 1)] for i in m]
        off += len(v)
    if not vs:
        raise SystemExit("asset has no renderable mesh")
    return np.concatenate(vs), np.concatenate(ts), np.array(objs), np.array(mats)


def head_anchors(v, t, objs, mats):
    """Crown and eye line in metres. Uses eye geometry if it can be identified, else nominal offsets."""
    ok = np.isfinite(v).all(1)
    crown = float(v[ok, 2].max())
    names = {n: is_eye_name(n) for n in set(objs) | set(mats)}
    ids = np.unique(t[np.array([names[o] or names[m] for o, m in zip(objs, mats)], bool)])
    p = v[ids]
    p = p[(np.abs(p[:, 0]) < 0.06) & (p[:, 2] > crown - 0.18)] if len(p) else p
    r, l = p[p[:, 0] < -0.005], p[p[:, 0] > 0.005]
    if len(r) > 8 and len(l) > 8:
        mid = lambda q: (q.min(0) + q.max(0)) / 2
        right, left = mid(r), mid(l)
        method = "eye_geometry"
    else:
        z = crown - 0.104
        band = v[ok & (np.abs(v[:, 2] - z) < 0.01) & (np.abs(v[:, 0]) < 0.05)]
        y = float(band[:, 1].min()) + 0.022 if len(band) else 0.0
        right, left = np.array([-0.031, y, z]), np.array([0.031, y, z])
        method = "nominal_offsets_from_crown (no eye object/material name found)"
    return {"method": method, "crown_z": crown, "floor_z": float(v[ok, 2].min()),
            "eye_right": [float(x) for x in right], "eye_left": [float(x) for x in left],
            "eye_mid": [float(x) for x in (right + left) / 2]}


def weld_labels(v, tol):
    """Label vertices so that vertices within tol share a label (UV-seam splits, stitched rings)."""
    pairs = cKDTree(v).query_pairs(tol, output_type="ndarray")
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(v),) * 2)
    return connected_components(g, directed=False)[1]


def _loops_from_edges(edges):
    ids, inv = np.unique(edges, return_inverse=True)
    inv = inv.reshape(-1, 2)
    g = coo_matrix((np.ones(len(inv)), (inv[:, 0], inv[:, 1])), shape=(len(ids),) * 2)
    _, lab = connected_components(g, directed=False)
    return [edges[lab[inv[:, 0]] == k] for k in range(lab.max() + 1)]


def _point_segment_dist(p, a, b):
    ab = b - a
    out = np.empty(len(p))
    for i, q in enumerate(p):
        s = np.clip(((q - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-18), 0, 1)
        out[i] = np.linalg.norm(a + s[:, None] * ab - q, axis=1).min()
    return out


def neck_seam(v, t, mats, anchors, neck_z=None):
    """Locate the head/body junction and measure its gap.

    Returns a JSON-able dict plus {"points": (N,3) seam samples, "head_comp"/"comp": connectivity}.
    """
    lab = weld_labels(v, 1e-5)
    wt = lab[t]
    n = lab.max() + 1
    g = coo_matrix((np.ones(len(wt) * 2), (wt[:, [0, 1]].ravel(), wt[:, [1, 2]].ravel())), shape=(n, n))
    comp = connected_components(g, directed=False)[1][lab]  # per original vertex
    head = comp[np.argmax(v[:, 2])]
    body = comp[np.argmin(v[:, 2])]
    eye_z = anchors["eye_mid"][2]
    lo, hi = eye_z - 0.32, eye_z - 0.10
    central = np.hypot(v[:, 0], v[:, 1] - anchors["eye_mid"][1] - 0.08) < 0.16

    if head == body:
        band = central & (v[:, 2] > lo) & (v[:, 2] < hi)
        # A material change inside the neck band marks the junction; otherwise the narrowest section.
        first = {}
        border = []
        tt = np.where((band[t]).all(1))[0]
        for i in tt:
            for a, b in ((0, 1), (1, 2), (2, 0)):
                e = tuple(sorted((wt[i, a], wt[i, b])))
                j = first.setdefault(e, i)
                if mats[j] != mats[i]:
                    border += [t[i, a], t[i, b]]
        if neck_z is None and len(border) >= 16:
            pts, where = v[np.unique(border)], "material_boundary"
        else:
            if neck_z is None:
                zs = np.arange(eye_z - 0.24, eye_z - 0.13, 0.004)
                w = [np.ptp(v[central & (np.abs(v[:, 2] - z) < 0.006), 0])
                     if (central & (np.abs(v[:, 2] - z) < 0.006)).sum() > 8 else 9 for z in zs]
                neck_z = float(zs[int(np.argmin(w))])
                where = "narrowest_neck_section"
            else:
                where = "user_neck_z"
            pts = v[central & (np.abs(v[:, 2] - neck_z) < 0.006)].copy()
            pts[:, 2] = neck_z
        info = {"method": "shared_topology", "seam_location": where, "neck_seam_gap_mm": 0.0,
                "seam_z_m": float(pts[:, 2].mean())}
        return info, {"points": pts, "comp": comp, "head": head, "body": body}

    # Separate surfaces: compare the open boundary ring of the head with that of the body.
    e = np.sort(np.concatenate([wt[:, [0, 1]], wt[:, [1, 2]], wt[:, [2, 0]]]), axis=1)
    rep = np.empty(n, np.int64)
    rep[lab] = np.arange(len(v))
    uniq, cnt = np.unique(e, axis=0, return_counts=True)
    bnd = rep[uniq[cnt == 1]]

    def rings(which):
        b = bnd[comp[bnd[:, 0]] == which]
        out = []
        for r in (_loops_from_edges(b) if len(b) else []):
            p = v[np.unique(r)]
            if np.ptp(p[:, 0]) > 0.06 and lo < p[:, 2].mean() < hi:  # neck sized, not an eye/mouth hole
                out.append(r)
        return out

    hr, br = rings(head), rings(body)
    if not hr or not br:
        return {"method": "failed", "neck_seam_gap_mm": None, "seam_z_m": None,
                "error": f"no open neck ring found (head rings={len(hr)}, body rings={len(br)}); "
                         "head and body are disconnected"}, None
    h = min(hr, key=lambda r: v[r][..., 2].mean())
    b = min(br, key=lambda r: abs(v[r][..., 2].mean() - v[h][..., 2].mean()))
    ph, pb = v[np.unique(h)], v[np.unique(b)]
    d1 = _point_segment_dist(ph, v[b[:, 0]], v[b[:, 1]])
    d2 = _point_segment_dist(pb, v[h[:, 0]], v[h[:, 1]])
    d = np.concatenate([d1, d2]) * 1000
    info = {"method": "boundary_ring_to_ring", "seam_location": "open_boundary_rings",
            "neck_seam_gap_mm": round(float(d.max()), 4), "gap_mean_mm": round(float(d.mean()), 4),
            "head_ring_vertices": len(ph), "body_ring_vertices": len(pb),
            "seam_z_m": float(ph[:, 2].mean())}
    return info, {"points": np.concatenate([ph, pb]), "comp": comp, "head": head, "body": body}
