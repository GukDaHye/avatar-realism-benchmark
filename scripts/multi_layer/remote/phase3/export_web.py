#!/usr/bin/env python3
"""Web files of both architectures except the Draco step. CPU only.

  export_web.py [--tag b]
Arch B: glb/plain_b_<layer>.glb (F00 shape, textures, `_ML` references), cache/arch_b_<layer>_int16.bin, _topology_u16.bin, manifest.json
Body:   glb/plain_body.glb, the mannequin with skin and the shared 64-joint skeleton + 25-key clip. Arch A binds its garments to these joints.

Cache: control points = welded web grid (inner face) + points of the sewn-on pieces, int16 per axis over the bounds of all frames.
The player adds the cloth thickness and computes the normals, so no normals are stored and no seam can crack.
`_ML` (uint16 x 4) = control point, kind (0 outer, 1 inner, 2 / 3 rim, 4 sewn-on piece), neighbour that gives the rim direction, 0.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import layers as ly  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

import glb as gl  # noqa: E402
from motion import FPS, FRAMES, Motion  # noqa: E402


def layer(n, tag, out):
    L = ly.Layer(n).web()
    X = np.load(f"{ly.WORK}/{tag}_{n}_web.npy").astype(float)
    assert X.shape[1] == L.n0 + len(L.trim0) < 65536
    g, x = L.glb, X[0]
    pos, N, tn, off = L.render_vertices(x[:L.n0], x[L.n0:]), ly.normals(x[:L.n0], L.T0), None, 0
    if len(L.trim0):
        tn = ly.normals(x[L.n0:], L.trim_t0)
    for prim, r in zip(g.j["meshes"][0]["primitives"], L.refs):
        v, k = r[:, 0], r[:, 1]
        nrm = N[np.minimum(v, L.n0 - 1)] * np.where(k == ly.INNER, -1, 1)[:, None]
        q = (k == ly.RIM_OUTER) | (k == ly.RIM_INNER)
        e = x[v[q]] - x[r[q, 2]]
        nrm[q] = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
        q = k == ly.TRIM
        if q.any():
            nrm[q] = tn[v[q] - L.n0]
        g.replace_positions(prim, pos[off:off + len(v)], nrm)
        prim["attributes"]["_ML"] = g.add(np.c_[r, 0 * v].astype(np.uint16), "VEC4", 34962)
        off += len(v)
    g.j["asset"]["generator"] = "multi-layer phase 3, arch B"
    g.moving_ao()
    g.save(f"{ly.OUT}/glb/plain_b_{n}.glb")
    Y = X @ gl.YUP.T
    lo, hi = Y.min((0, 1)), Y.max((0, 1))
    q = np.round((Y - lo) / (hi - lo) * 65535 - 32768).astype("<i2")
    err = np.abs((q.astype(float) + 32768) / 65535 * (hi - lo) + lo - Y).max() * 1000
    f, t = f"arch_b_{n}_int16.bin", f"arch_b_{n}_topology_u16.bin"
    q.tofile(f"{out}/{f}")
    tri = np.concatenate([L.T0, L.trim_t0 + L.n0]).astype("<u2")
    tri.tofile(f"{out}/{t}")
    return dict(cache=f, topology=t, base_glb=f"arch_b_{n}.glb", points=X.shape[1], grid_points=L.n0, triangles=len(tri), min=lo.tolist(), max=hi.tolist(), thickness_m=L.h, quantisation_error_max_mm=round(float(err), 4),
                cache_bytes=q.nbytes, topology_bytes=tri.nbytes, cache_gzip_bytes=len(gzip.compress(q.tobytes(), 6)), loop_jump_f23_to_f00_mm=dict(zip(("p50", "p99", "max"), np.percentile(np.linalg.norm(X[-1] - X[0], axis=1) * 1000, [50, 99, 100]).round(1).tolist())))


def body():
    m = Motion()
    g = gl.Glb(f"{ly.GB}/outputs/mannequin/gnm_mannequin_base.glb")
    assert all(not {"matrix", "rotation", "scale", "translation"} & set(n) for n in g.j["nodes"])
    tree, worst = cKDTree(m.v0 @ gl.YUP.T), 0
    top = np.argsort(-m.W, 1)[:, :4]
    w = np.take_along_axis(m.W, top, 1)
    for me in g.j["meshes"]:
        for prim in me["primitives"]:
            prim.pop("targets", None)
            d, i = tree.query(g.read(prim["attributes"]["POSITION"]))
            worst = max(worst, float(d.max()))
            prim["attributes"]["JOINTS_0"] = g.add(np.where(w[i] > 0, top[i], 0).astype(np.uint8), "VEC4", 34962)
            prim["attributes"]["WEIGHTS_0"] = g.add(w[i].astype(np.float32), "VEC4", 34962)
        me.pop("weights", None)
    for n in g.j["nodes"]:
        if "mesh" in n:
            n["skin"] = 0
    T = np.stack([m.fk(float(k)) for k in range(FRAMES + 1)])
    g.skeleton(m.names, m.parents.tolist(), m.J, T[:, :, :3, :3], np.stack([m.joints(x) for x in T]), np.arange(FRAMES + 1) / FPS, "ml_motion_24f")
    g.save(f"{ly.OUT}/glb/plain_body.glb")
    return dict(match_max_mm=round(1000 * worst, 4), weight_cut_max=float((1 - w.sum(1)).max()))


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--tag", default="b")
a = ap.parse_args()
out = f"{ly.OUT}/cache"
os.makedirs(out, exist_ok=True), os.makedirs(f"{ly.OUT}/glb", exist_ok=True)
man = dict(format="multi-layer vertex cache 1", frames=FRAMES, fps=FPS, dtype="int16 little endian, frame / point / xyz", decode="p = (q + 32768) / 65535 * (max - min) + min, glTF axes, metres",
           kinds={"0": "outer face: x + thickness * n", "1": "inner face: x, normal -n", "2": "rim, outer edge", "3": "rim, inner edge", "4": "sewn-on piece: x, normal n"}, note="F00 is the static Gate 3 state (Case 3B). One pass, not a closed loop.",
           layers={n: layer(n, a.tag, out) for n in ly.OUTFIT})
man["total_cache_mb"] = round(sum(v["cache_bytes"] + v["topology_bytes"] for v in man["layers"].values()) / 1e6, 3)
json.dump(man, open(f"{out}/manifest.json", "w"), indent=1)
print({n: (v["points"], round(v["cache_bytes"] / 1e6, 3), v["quantisation_error_max_mm"], v["loop_jump_f23_to_f00_mm"]) for n, v in man["layers"].items()}, man["total_cache_mb"], body())
