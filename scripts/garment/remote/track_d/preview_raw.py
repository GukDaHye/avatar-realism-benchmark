#!/usr/bin/env python3
"""Unlit front, back, side and mid-height section of the raw (.npz) or prepared (.glb) SAM 3D Objects meshes -> one PNG. CPU, envs/track_d.
  preview_raw.py out.png raw1.npz [raw2.npz ...]
  BODY=gnm_mannequin_base.glb preview_raw.py out.png fitted.glb ...   adds the mannequin in orange: orange inside a garment = clipping"""
import os
import sys

import cv2
import numpy as np
import open3d as o3d

S = 520
rows = []
for path in sys.argv[2:]:
    z = dict(np.load(path)) if path.endswith(".npz") else None
    if z is None:  # textured GLB
        import trimesh
        m = trimesh.load(path, force="mesh")
        z = {"v": np.c_[m.vertices[:, 0], -m.vertices[:, 2], m.vertices[:, 1]], "f": m.faces, "c": m.visual.to_color().vertex_colors[:, :3] / 255.0}
    v, f, c = z["v"].astype(np.float32), z["f"].astype(np.uint32), z["c"]
    v = v - (v.max(0) + v.min(0)) / 2
    h = np.ptp(v, 0).max() * 1.08
    sc = o3d.t.geometry.RaycastingScene(nthreads=8)
    sc.add_triangles(o3d.core.Tensor(v), o3d.core.Tensor(f))
    a, b = np.meshgrid((np.arange(S) + 0.5) / S - 0.5, 0.5 - (np.arange(S) + 0.5) / S)
    a, b, o = a * h, b * h, np.zeros((S, S))
    tiles = []
    for name, org, d in (("-Y", (a, o - 2, b), (0, 1, 0)), ("+Y", (-a, o + 2, b), (0, -1, 0)), ("+X", (o + 2, a, b), (-1, 0, 0)), ("top", (a, b, o + 2), (0, 0, -1)), ("below", (a, -b, o - 2), (0, 0, 1)),
                         ("cut at x = 0.4 half width, from +X", (o + 0.4 * np.ptp(v[:, 0]) / 2, a, b), (-1, 0, 0)), ("cut at y = 0, front half from inside", (-a, o, b), (0, -1, 0))):
        r = np.dstack([np.dstack(org), np.broadcast_to(np.array(d, float), (S, S, 3))]).astype(np.float32)
        ans = sc.cast_rays(o3d.core.Tensor(r))
        t, tri, uv, n = (ans[k].numpy() for k in ("t_hit", "primitive_ids", "primitive_uvs", "primitive_normals"))
        hit = np.isfinite(t)
        im = np.full((S, S, 3), 0.25)
        k = f[tri[hit]]
        u = uv[hit]
        col = c[k[:, 0]] * (1 - u.sum(1))[:, None] + c[k[:, 1]] * u[:, :1] + c[k[:, 2]] * u[:, 1:]
        im[hit] = 0.55 * col + 0.45 * np.abs(n[hit] @ np.array(d, float))[:, None]
        im = (im[..., ::-1] * 255).clip(0, 255).astype(np.uint8).copy()
        cv2.putText(im, name, (8, 24), 0, 0.7, (255, 255, 255), 2)
        tiles.append(im)
    # Section at 45 % height, depth stretched 3 times.
    im = np.full((S, S, 3), 255, np.uint8)
    zc = v[:, 2].min() + 0.45 * np.ptp(v[:, 2])
    s = v[np.abs(v[:, 2] - zc) < 0.004]
    for x, y in np.c_[(s[:, 0] / h + 0.5) * S, (0.5 - 3 * s[:, 1] / h) * S].astype(int):
        cv2.circle(im, (int(x), int(y)), 1, (0, 0, 0), -1)
    cv2.putText(im, "section 45 %, depth x3", (8, 24), 0, 0.6, (0, 0, 255), 2)
    rows.append(np.hstack(tiles + [im]))
cv2.imwrite(sys.argv[1], np.vstack(rows))
