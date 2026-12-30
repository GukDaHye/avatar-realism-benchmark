#!/usr/bin/env python3
"""Physics 2 web files (base GLB + int16 cache) and the skinned test body for the player. CPU.

  export_web.py --staged <dir> --out <outputs/phase25>

Cache: only the welded web grid (one point per place on the cloth, inner face), int16 per axis over the bounds of all frames.
The player adds the 1.4 mm thickness and computes normals itself, so there are no normals to store and no seams to crack.
`_TEE` in the base GLB (uint16 x 4) = welded vertex, kind (0 outer, 1 inner, 2 / 3 rim), neighbour for the rim direction, 0.
"""
import argparse
import gzip
import json
import os

import numpy as np
from scipy.spatial import cKDTree

from motion import FPS, FRAMES, Motion
from tee_state import GB, WORK, State, fi
import web_tee as wt


def tee(a):
    st = State(a.staged)
    X = np.load(f"{WORK}/warp_web.npy").astype(float)
    parts = wt.build(st.P0, fi.layout(st.P1), X[0], st.T0)
    p = f"{WORK}/warp_plain.glb"
    fi.write_glb(p, parts, wt.images(f"{a.staged}/winner.glb"))
    g = wt.Glb(p)
    for prim, d in zip(g.j["meshes"][0]["primitives"], parts.values()):
        prim["attributes"]["_TEE"] = g.add(d["ref"].astype(np.uint16), "VEC4", 34962)
    g.j["asset"]["generator"] = "overfit-tee phase 2.5, physics 2"
    g.moving_ao()
    g.save(p)
    Y = X @ wt.YUP.T
    lo, hi = Y.min((0, 1)), Y.max((0, 1))
    q = np.round((Y - lo) / (hi - lo) * 65535 - 32768).astype("<i2")
    err = np.abs((q.astype(float) + 32768) / 65535 * (hi - lo) + lo - Y).max() * 1000
    out = f"{a.out}/warp_cache"
    os.makedirs(out, exist_ok=True)
    f = f"{out}/overfit_tee_physics2_warp_int16.bin"
    q.tofile(f)
    tri = st.T0.astype(np.uint16)
    assert len(X[0]) < 65536
    tri.astype("<u2").tofile(f"{out}/overfit_tee_physics2_topology_u16.bin")
    m = dict(format="overfit-tee vertex cache 1", cache="overfit_tee_physics2_warp_int16.bin", topology="overfit_tee_physics2_topology_u16.bin", base_glb="overfit_tee_physics2_base.glb", frames=FRAMES, fps=FPS, vertices=len(X[0]), triangles=len(tri), dtype="int16 little endian, frame / vertex / xyz",
             decode="p = (q + 32768) / 65535 * (max - min) + min, glTF axes, metres", min=lo.tolist(), max=hi.tolist(), thickness_m=fi.THICK, quantisation_error_max_mm=round(float(err), 4), cache_bytes=os.path.getsize(f), cache_mb=round(os.path.getsize(f) / 1e6, 3),
             topology_mb=round(tri.nbytes / 1e6, 3), cache_gzip_mb=round(len(gzip.compress(q.tobytes(), 6)) / 1e6, 3), loop_jump_f23_to_f00_mm=dict(zip(("p50", "p99", "max"), np.percentile(np.linalg.norm(X[-1] - X[0], axis=1) * 1000, [50, 99, 100]).round(1).tolist())),
             kinds={"0": "outer face: x + thickness * n", "1": "inner face: x, normal -n", "2": "rim, outer edge", "3": "rim, inner edge"}, note="F00 is the static Gate 2 drape. The cache is one pass, not a closed loop.")
    with open(f"{out}/manifest.json", "w") as h:
        json.dump(m, h, indent=1)
    print({k: m[k] for k in ("vertices", "cache_mb", "cache_gzip_mb", "quantisation_error_max_mm", "loop_jump_f23_to_f00_mm")})


def body():
    m = Motion()
    p = f"{GB}/outputs/mannequin/gnm_mannequin_base.glb"
    g = wt.Glb(p)
    assert all("matrix" not in n and "rotation" not in n and "scale" not in n and "translation" not in n for n in g.j["nodes"]), g.j["nodes"]
    tree, worst = cKDTree(m.v0 @ wt.YUP.T), 0
    top = np.argsort(-m.W, 1)[:, :4]
    w = np.take_along_axis(m.W, top, 1)
    for me in g.j["meshes"]:
        for prim in me["primitives"]:
            prim.pop("targets", None)
            d, i = tree.query(g.positions(prim))
            worst = max(worst, d.max())
            prim["attributes"]["JOINTS_0"] = g.add(np.where(w[i] > 0, top[i], 0).astype(np.uint8), "VEC4", 34962)
            prim["attributes"]["WEIGHTS_0"] = g.add(w[i].astype(np.float32), "VEC4", 34962)
        me.pop("weights", None)
    for n in g.j["nodes"]:
        if "mesh" in n:
            n["skin"] = 0
    g.j.pop("animations", None)
    T = np.stack([m.fk(float(k)) for k in range(FRAMES + 1)])
    g.skeleton(m.names, m.parents.tolist(), m.J, T[:, :, :3, :3], np.stack([m.joints(x) for x in T]), np.arange(FRAMES + 1) / FPS, "tee_motion_24f")
    g.save(f"{WORK}/body_plain.glb")
    print("body", [n.get("name") for n in g.j["nodes"][:4]], "match max mm", round(worst * 1000, 4), "cut weight", float((1 - w.sum(1)).max()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--staged", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tee(a), body()
