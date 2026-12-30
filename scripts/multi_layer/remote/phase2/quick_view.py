#!/usr/bin/env python3
"""Fast grey pictures of settled states for development (Warp ray casting, about a second). Not evidence: /verify renders the real files.

  quick_view.py --out x.png [--zoom z0,z1,halfwidth] [--views front,left45,side,back] state.npz ...      colours: white tee, dark trousers, skin
"""
import argparse
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
import ml_guard  # noqa: E402
import numpy as np  # noqa: E402
import warp as wp  # noqa: E402
from PIL import Image  # noqa: E402


@wp.kernel
def shoot(m: wp.uint64, o: wp.array(dtype=wp.vec3), d: wp.vec3, light: wp.vec3, face: wp.array(dtype=int), n: wp.array(dtype=wp.vec3), lit: wp.array(dtype=float)):
    i = wp.tid()
    q = wp.mesh_query_ray(m, o[i], d, 10.0)
    face[i] = -1
    if q.result:
        k = q.normal
        if wp.dot(k, d) > 0.0:
            k = -k
        face[i] = q.face
        n[i] = k
        p = o[i] + d * q.t + k * 1.0e-3
        s = wp.mesh_query_ray(m, p, light, 3.0)
        lit[i] = wp.where(s.result, 0.25, 1.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("states", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--zoom", default="0.0,1.55,0.42")
    ap.add_argument("--views", default="front,left45,side,back")
    ap.add_argument("--height", type=int, default=900)
    a = ap.parse_args()
    wp.config.quiet = True
    z = np.load(f"{ml_guard.GB}/outputs/mannequin/mannequin_presets.npz")
    q = z["quads"]
    V, F, C = [z["base"]], [np.r_[q[:, [0, 1, 2]], q[:, [0, 2, 3]]]], [np.tile([205, 165, 140], (2 * len(q), 1))]
    for f in a.states:
        s = np.load(f)
        top, jacket = os.path.basename(f).startswith("top"), os.path.basename(f).startswith("jacket")
        F.append(s["triangles"] + sum(map(len, V))), V.append(s["vertices"] + s["normals"] * (0.0014 if top else 0.0024 if jacket else 0.0018))
        C.append(np.tile([235, 235, 232] if top else [190, 145, 105] if jacket else [105, 107, 115], (len(s["triangles"]), 1)))
    V, F, C = map(np.concatenate, (V, F, C))
    m = wp.Mesh(points=wp.array(V.astype(np.float32), dtype=wp.vec3), indices=wp.array(F.ravel().astype(np.int32), dtype=int))
    z0, z1, w = map(float, a.zoom.split(","))
    H, W = a.height, int(a.height * 2 * w / (z1 - z0))
    out = []
    for name in a.views.split(","):
        t = np.radians({"front": 0, "left45": 45, "right45": -45, "side": 90, "back": 180}[name])
        d, r = np.array([-np.sin(t), np.cos(t), 0]), np.array([np.cos(t), np.sin(t), 0])
        y, x = np.mgrid[0:H, 0:W]
        o = r * ((x.ravel() + 0.5) / W * 2 - 1)[:, None] * w + [0, 0, 1] * (z1 - (y.ravel()[:, None] + 0.5) / H * (z1 - z0)) - 2 * d
        l = -0.55 * d - 0.45 * r + [0, 0, 0.7]
        f, n, lit = wp.zeros(H * W, dtype=int), wp.zeros(H * W, dtype=wp.vec3), wp.zeros(H * W, dtype=float)
        wp.launch(shoot, H * W, [m.id, wp.array(o.astype(np.float32), dtype=wp.vec3), wp.vec3(*d), wp.vec3(*(l / np.linalg.norm(l)))], [f, n, lit])
        f, n = f.numpy(), n.numpy()
        s = 0.25 + 0.80 * np.clip(n @ (l / np.linalg.norm(l)), 0, 1) * lit.numpy()
        im = np.where(f[:, None] >= 0, C[f] * s[:, None], 60)
        out.append(im.reshape(H, W, 3))
    Image.fromarray(np.clip(np.concatenate(out, 1), 0, 255).astype(np.uint8)).save(a.out)


main()
