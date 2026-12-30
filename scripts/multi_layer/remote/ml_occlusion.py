"""Which triangles of an inner layer can never be seen while an outer layer is worn, and the occlusion_masks.json format.

{"version": 1, "layers": {"top": {"web_triangle_count": N, "web_probes": [[triangle, [x, y, z]], ...],
  "hidden_by": {"jacket": {"web_triangle_ranges": [[first, count], ...], "blend_face_attribute": "occluded_by_jacket"}}}}}

Triangles are numbered as ml_common.glb_triangles does (decoded file order). Probe centroids, in glTF axes, let every reader
check that mask and file belong together. A rule applies only while its outer layer is worn, so taking the jacket off
brings the sleeves back.
"""
import numpy as np
from mathutils import Vector
from scipy.spatial import cKDTree

import ml_common as mc

KEEP_MARGIN_M = 0.012  # cloth this close to a visible triangle stays


def directions(n):
    k = np.arange(n) + 0.5
    z, a = 1 - 2 * k / n, np.pi * (1 + 5 ** 0.5) * k
    return np.stack([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z], 1)


def hidden_triangles(v, t, outer, skin, rays=64):
    """True where every ray from the triangle ends on the outer layer or the body. outer, skin: BVH trees."""
    c = v[t].mean(1)
    hid, D = np.ones(len(t), bool), [Vector(d) for d in directions(rays)]
    for i, p in enumerate(c):
        q = Vector(p)
        for d in D:
            if outer.ray_cast(q, d, 3.0)[0] is None and skin.ray_cast(q, d, 3.0)[0] is None:
                hid[i] = False
                break
    if hid.any() and not hid.all():
        hid &= cKDTree(c[~hid]).query(c)[0] > KEEP_MARGIN_M
    return hid


def to_ranges(mask):
    e = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return [[int(a), int(b - a)] for a, b in zip(e[::2], e[1::2])]


def layer_entry(glb, masks):
    """masks: {outer layer: bool per triangle in file order}."""
    c, _ = mc.glb_triangles(glb)
    ids = np.linspace(0, len(c) - 1, 12).astype(int)
    return {"web_triangle_count": len(c), "web_probes": [[int(i), [round(float(x), 5) for x in c[i]]] for i in ids],
            "hidden_by": {k: {"web_triangle_ranges": to_ranges(m), "blend_face_attribute": f"occluded_by_{k}"} for k, m in masks.items()}}
