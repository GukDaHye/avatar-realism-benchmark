#!/usr/bin/env python3
"""Quick look at settled cloth without textures: one raking light, Warp ray casting, about a second per picture. Development only.
  preview.py out.png state[+state...] [state...] --views 0,-45,180 [--zoom 1 --at x,y,z]     one row per outfit, one column per view"""
import argparse

import common as co
import numpy as np
import warp as wp
from PIL import Image

COLOR = {"tee": (.85, .85, .84), "top": (.85, .85, .84), "bot": (.30, .30, .32), "jac": (.62, .46, .33)}


@wp.kernel
def cast(mesh: wp.uint64, o: wp.array(dtype=wp.vec3), d: wp.vec3, N: wp.array(dtype=wp.vec3), key: wp.vec3, face: wp.array(dtype=int), out: wp.array(dtype=float)):
    i = wp.tid()
    q = wp.mesh_query_ray(mesh, o[i], d, 10.0)
    face[i] = -1
    if q.result:
        m = wp.mesh_get(mesh)
        a, b, c = m.indices[3 * q.face], m.indices[3 * q.face + 1], m.indices[3 * q.face + 2]
        n = wp.normalize(N[a] * q.u + N[b] * q.v + N[c] * (1.0 - q.u - q.v))
        if wp.dot(n, d) > 0.0:
            n = -n
        p = o[i] + d * q.t
        lit = wp.max(0.0, wp.dot(n, key))
        if wp.mesh_query_ray(mesh, p + n * 0.002, key, 0.15).result:
            lit = lit * 0.35
        face[i] = q.face
        out[i] = 0.22 + 0.10 * wp.max(0.0, -wp.dot(n, d)) + 0.72 * lit


def shot(V, T, N, C, view, zoom, at, px=620, dev="cuda:0"):
    a = np.radians(view)
    f, r, u = np.array([np.sin(a), -np.cos(a), 0]), np.array([np.cos(a), np.sin(a), 0]), np.array([0, 0, 1.0])
    y, x = np.mgrid[0:px, 0:px]
    s = zoom / px
    o = at + f * 2 + r * ((x.ravel() - px / 2) * s)[:, None] - u * ((y.ravel() - px / 2) * s)[:, None]
    vec = lambda q: wp.array(np.asarray(q, np.float32), dtype=wp.vec3, device=dev)
    m = wp.Mesh(points=vec(V), indices=wp.array(T.astype(np.int32).ravel(), dtype=int, device=dev))
    k = -r * 0.62 + u * 0.62 + f * 0.48
    face, out = wp.zeros(len(o), dtype=int, device=dev), wp.zeros(len(o), dtype=float, device=dev)
    wp.launch(cast, len(o), [m.id, vec(o), wp.vec3(*(-f)), vec(N), wp.vec3(*(k / np.linalg.norm(k)))], [face, out], device=dev)
    i, l = face.numpy(), out.numpy()
    im = np.where((i >= 0)[:, None], C[np.maximum(i, 0)] * l[:, None], 0.8)
    return (np.clip(im, 0, 1).reshape(px, px, 3) ** (1 / 1.5) * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"), ap.add_argument("states", nargs="+"), ap.add_argument("--views", default="0,-45,180"), ap.add_argument("--zoom", type=float), ap.add_argument("--at")
    a = ap.parse_args()
    wp.config.quiet = True
    rows = []
    for s in a.states:
        V, T, N, C, o = [], [], [], [], 0
        for n in s.split("+"):
            z = np.load(f"{co.STATES}/{n}.npz")
            V.append(z["vertices"]), T.append(z["triangles"] + o), N.append(z["normals"]), C.append(np.tile(COLOR[n[:3]], (len(z["triangles"]), 1)))
            o += len(V[-1])
        V, T, N, C = map(np.concatenate, (V, T, N, C))
        at = np.array(list(map(float, a.at.split(",")))) if a.at else (V.min(0) + V.max(0)) / 2
        rows.append(np.concatenate([shot(V, T, N, C, float(v), a.zoom or 1.08 * np.ptp(V, 0).max(), at) for v in a.views.split(",")], 1))
    Image.fromarray(np.concatenate(rows)).save(a.out)


if __name__ == "__main__":
    main()
