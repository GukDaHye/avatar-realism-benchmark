#!/usr/bin/env python3
"""Web form of a Warp simulation: the Mode 2 web mesh carried by the simulated cloth, as a morph-target GLB and a compact cache.

  export_warp_web.py --garment c_blazer

Writes outputs/phase25/warp_glbs/track_<garment>_warp_preview.glb (23 morph targets, position + normal, 24-frame clip),
track_<garment>_warp_cache_i16.bin (int16 positions + int8 normals), work/<garment>/warp_web.npy and warp_web_stats.json.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p25  # noqa: E402
from rwt_springbone import FPS, FRAMES, YUP, Writer, web_source  # noqa: E402


def normals(P, f, group):
    n = np.zeros((group.max() + 1, 3))
    fn = np.cross(P[f[:, 1]] - P[f[:, 0]], P[f[:, 2]] - P[f[:, 0]])
    for k in range(3):
        np.add.at(n, group[f[:, k]], fn)
    n = n[group]
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)


BARY = np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4], [1, 1, 0], [0, 1, 1], [1, 0, 1]], float)
BARY /= BARY.sum(1, keepdims=True)


def clear_skin(p, f, surf, place, margin=0.0015, rounds=12):
    """The web faces are larger than the simulated ones and cut through the skin where cloth rests on it: move their corners out."""
    far = surf.gap(p)[0]
    near = np.flatnonzero((far[f] < 0.012).any(1))
    moved = np.zeros(len(p))
    if not len(near):
        return p, moved
    q, n = p.copy(), place.max() + 1
    for _ in range(rounds):
        g, o, *_ = surf.gap(np.einsum("sk,fkd->fsd", BARY, q[f[near]]).reshape(-1, 3))
        g, o = g.reshape(len(near), -1), o.reshape(len(near), -1, 3)
        k = g.argmin(1)
        need, way = margin - g[np.arange(len(near)), k], o[np.arange(len(near)), k]
        bad = need > 1e-5
        if not bad.any():
            break
        # every corner takes the largest push asked for by its faces; copies of one point move together
        c = place[f[near[bad]]].ravel()
        w = np.repeat(need[bad], 3)
        size = np.zeros(n)
        np.maximum.at(size, c, w)
        d = np.zeros((n, 3))
        np.add.at(d, c, np.repeat(way[bad], 3, 0) * w[:, None])
        d *= (size / np.maximum(np.linalg.norm(d, axis=1), 1e-12))[:, None]
        q += d[place]
    return q, np.linalg.norm(q - p, axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--garment", required=True)
    g = ap.parse_args().garment
    d = f"{p25.WORK}/{g}"
    z = np.load(f"{d}/prepared.npz")
    X = np.load(f"{d}/warp_display.npy").astype(float)
    j, blob, at, f = web_source(g)
    wp, wn = at["POSITION"] @ YUP, at["NORMAL"] @ YUP
    emb = p25.Embedding(wp, wn, z["v0"], z["f"])
    mo = np.load(f"{p25.WORK}/body_motion_24f.npz")
    place = np.unique(np.round(wp * 1e6), axis=0, return_inverse=True)[1].ravel()
    P, moved = zip(*[clear_skin(emb(x), f, p25.Surface(b.astype(float), mo["collider_triangles"]), place) for x, b in zip(X, mo["verts"])])
    P, moved = np.stack(P), np.stack(moved)
    np.save(f"{d}/warp_web.npy", P.astype(np.float32))
    # copies along UV seams share position and normal; hard edges keep separate normals
    group = np.unique(np.round(np.concatenate([wp * 1e5, wn * 1e2], 1)), axis=0, return_inverse=True)[1].ravel()
    N = np.stack([normals(p, f, group) for p in P])
    PY, NY = (P @ YUP.T).astype(np.float32), (N @ YUP.T).astype(np.float32)
    w = Writer(j, blob)
    A = dict(POSITION=w.add(PY[0], "VEC3", 34962, True), NORMAL=w.add(NY[0], "VEC3", 34962), TEXCOORD_0=w.add(at["TEXCOORD_0"], "VEC2", 34962), TEXCOORD_1=w.add(at["TEXCOORD_1"], "VEC2", 34962))
    targets = [dict(POSITION=w.add(PY[k] - PY[0], "VEC3", 34962, True), NORMAL=w.add(NY[k] - NY[0], "VEC3", 34962)) for k in range(1, FRAMES)]
    prim = dict(attributes=A, targets=targets, indices=w.add(f.astype(np.uint16 if len(wp) < 65535 else np.uint32).ravel(), "SCALAR", 34963), material=0)
    t = w.add((np.arange(FRAMES) / FPS).astype(np.float32), "SCALAR", bounds=True)
    val = w.add(np.eye(FRAMES, dtype=np.float32)[:, 1:].ravel(), "SCALAR")
    w.j.update(scene=0, scenes=[{"nodes": [0]}], nodes=[{"name": g, "mesh": 0}], meshes=[{"name": g, "primitives": [prim], "weights": [0.0] * (FRAMES - 1)}],
               animations=[{"name": "arm_raise_and_walk_24f", "samplers": [{"input": t, "output": val, "interpolation": "LINEAR"}], "channels": [{"sampler": 0, "target": {"node": 0, "path": "weights"}}]}])
    o = "outputs/phase25/warp_glbs"
    os.makedirs(o, exist_ok=True)
    glb, cache = f"{o}/track_{g}_warp_preview.glb", f"{o}/track_{g}_warp_cache_i16.bin"
    w.save(glb)
    lo, hi = PY.min((0, 1)), PY.max((0, 1))
    with open(cache, "wb") as fh:  # 6 floats bounds, then positions, then normals, frame by frame
        fh.write(np.r_[lo, hi].astype("<f4").tobytes() + np.round((PY - lo) / (hi - lo) * 65535 - 32768).astype("<i2").tobytes() + np.round(NY * 127).astype("i1").tobytes())
    mb = lambda n: round(n / 1e6, 3)
    st = dict(garment=g, vertex_count=len(wp), tri_count=len(f), morph_targets=FRAMES - 1, glb_size_mb=mb(os.path.getsize(glb)), vertex_cache_24f_mb=mb(PY.nbytes + NY.nbytes), vertex_cache_24f_positions_only_mb=mb(PY.nbytes),
              vertex_cache_24f_int16_mb=mb(os.path.getsize(cache)), int16_step_mm=round(float((hi - lo).max() / 65535 * 1000), 4), display_cache_24f_mb=mb(X.astype(np.float32).nbytes), web_vertices_moved_max=int((moved > 1e-5).sum(1).max()), web_move_max_mm=round(float(moved.max()) * 1000, 2), textures_mb=mb(sum(j["bufferViews"][i["bufferView"]]["byteLength"] for i in j["images"])))
    with open(f"{d}/warp_web_stats.json", "w") as fh:
        json.dump(st, fh, indent=1)
    print(json.dumps(st))


if __name__ == "__main__":
    main()
