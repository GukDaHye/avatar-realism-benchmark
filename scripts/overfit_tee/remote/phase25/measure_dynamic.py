#!/usr/bin/env python3
"""24-frame metrics of both methods, measured the same way. CPU, render-python (the clipping test of /verify, unchanged).

  measure_dynamic.py [--methods rwt,warp]        writes work/measure.json

Clipping: body vertices with cloth inside the posed skin, as share of the covered vertices; complete skin, no body mask; dense mesh and
both layers of the web mesh. Air gap: the cloth points that lie in each /verify zone at F00 are followed through all frames.
Swing: motion of the hem in the frame of the hips and of the cuffs in the frame of the upper arm, against F00.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys

import bpy  # noqa: F401  (before mathutils)
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..")]
from tee_common import landmarks, vm  # noqa: E402

GB = "/home/higgs/garment-tee-bench"
W = f"{GB}/outputs/phase25/work"
THICK, FRAMES = 0.0014, 24
Z = dict(np.load(f"{GB}/outputs/mannequin/mannequin_presets.npz"))
MO = dict(np.load(f"{W}/body_motion.npz"))  # read before the workers fork
G = dict(np.load(f"{W}/grid.npz"))   # triangles, zones of hem and cuffs of both meshes
NAMES = [str(x) for x in Z["joint_names"]]


class Posed:
    """Body object with the interface clipping() expects."""

    def __init__(self, v):
        self.v, self.quads = v.astype(float), Z["quads"][Z["skin_exterior"][Z["quads"]].all(1)]
        q = self.quads
        fn, n = np.cross(self.v[q[:, 2]] - self.v[q[:, 0]], self.v[q[:, 3]] - self.v[q[:, 1]]), np.zeros_like(self.v)
        for k in range(4):
            np.add.at(n, q[:, k], fn)
        self.n, self.surface = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12), np.unique(q)
        self.dom, self.joint_names = Z["dominant_joint"], NAMES


def normals(x, t):
    n, f = np.zeros_like(x), np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]])
    for k in range(3):
        np.add.at(n, t[:, k], f)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)


def zones(x, t):
    """Zone masks on dense vertices at F00, same definitions as verify_tee_metrics.airgap."""
    b, lm = Posed(MO["verts"][0]), landmarks()
    skin, cloth = BVHTree.FromPolygons(b.v.tolist(), b.quads.tolist()), BVHTree.FromPolygons(x.tolist(), t.tolist())
    arm = np.zeros(len(x), int)
    inner = np.ones(len(x), bool)
    side = np.array([1 if n in ("left_arm", "left_elbow") else -1 if n in ("right_arm", "right_elbow") else 0 for n in NAMES])
    for i, p in enumerate(x):
        q = Vector(p)
        loc, _, f, d = skin.find_nearest(q)
        arm[i] = side[b.dom[b.quads[f][0]]]
        if d > 2e-3:
            u = (loc - q) / d
            inner[i] = cloth.ray_cast(q + u * 5e-4, u, d - 1e-3)[0] is None
    zb, zw, yb, yw = (lm["rings"][r]["center"][k] for k in (2, 1) for r in ("bust", "waist"))
    X, Y, H = x.T
    tor = inner & (arm == 0)
    out = {"chest": tor & (abs(H - zb) < 0.04) & (Y < yb - 0.02) & (abs(X) < 0.12), "waist": tor & (abs(H - zw) < 0.04), "back": tor & (H > zw) & (H < zb) & (Y > (yb + yw) / 2 + 0.02) & (abs(X) < 0.12)}
    c = np.zeros(len(x), bool)
    for s in ("left", "right"):
        ids = G[f"sleeve_{s}"]
        c[np.unique(ids[-7:])] = True           # last 21 mm of the sleeve
    out["cuff"] = c & inner
    return out


def one(job):
    m, k = job
    b = Posed(MO["verts"][k])
    x, t = np.load(f"{W}/{m}_dense.npy", mmap_mode="r")[k].astype(float), G["dense_tri"]
    w, u = np.load(f"{W}/{m}_web.npy", mmap_mode="r")[k].astype(float), G["web_tri"]
    skin = BVHTree.FromPolygons(b.v.tolist(), b.quads.tolist())
    gap = np.empty(len(x))
    for i, p in enumerate(x):
        q = Vector(p)
        loc, n, _, d = skin.find_nearest(q)
        gap[i] = d if (q - loc).dot(n) >= 0 else -d
    both = np.r_[w, w + THICK * normals(w, u)]
    return m, k, vm.clipping(b, x, t), vm.clipping(b, both, np.r_[u, u + len(w)]), gap * 1000


def summary(c):
    p = np.array([x["clipping_pct"] or 0.0 for x in c])
    return dict(mean=round(float(p.mean()), 4), peak=round(float(p.max()), 4), worst_frame=int(p.argmax()), max_depth_mm=max(x["max_penetration_mm"] for x in c), penetrating_vertices=[x["penetrating_vertices"] for x in c],
                covered_vertices=[x["coverage_band_vertices"] for x in c], per_frame=p.tolist())


def swing(X, idx, joint, frames=slice(None)):
    T = MO["joint_transforms"][:, NAMES.index(joint)]
    return np.einsum("fba,fvb->fva", T[:, :3, :3], X[:, idx].astype(float) - T[:, None, :3, 3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="rwt,warp")
    ms = ap.parse_args().methods.split(",")
    x0, t = np.load(f"{W}/{ms[0]}_raw.npy" if ms[0] == "warp" else f"{W}/warp_raw.npy", mmap_mode="r")[0].astype(float), G["dense_tri"]
    zn = zones(x0, t)
    with mp.get_context("fork").Pool(12) as p:
        res = p.map(one, [(m, k) for m in ms for k in range(FRAMES)], chunksize=1)
    out = {"zones_points": {n: int(z.sum()) for n, z in zn.items()}}
    pc = lambda a, q: round(float(np.percentile(a, q)), 2)
    ref = np.load(f"{W}/rwt_nospring_dense.npy") if os.path.exists(f"{W}/rwt_nospring_dense.npy") else None
    for m in ms:
        r = sorted((x for x in res if x[0] == m), key=lambda x: x[1])
        X, g = np.load(f"{W}/{m}_dense.npy"), np.stack([x[4] for x in r])
        d = {"clipping_dense": summary([x[2] for x in r]), "clipping_web": summary([x[3] for x in r])}
        d["air_gap_mm"] = {n: dict(f00_p50=pc(g[0, z], 50), all_frames_p50=pc(g[:, z], 50), min_frame_p50=round(float(np.median(g[:, z], 1).min()), 2), min_frame=int(np.median(g[:, z], 1).argmin()), p50_per_frame=np.median(g[:, z], 1).round(1).tolist()) for n, z in zn.items()}
        d["min_clearance_mm_per_frame"], d["cloth_points_inside_body"] = g.min(1).round(2).tolist(), int((g < 0).sum())
        hem, sw = np.unique(np.r_[G["front"][0], G["back"][0]]), {}
        quad = {"front": G["front"][0][32:97], "back": G["back"][0][32:97], "left": np.r_[G["front"][0][-24:], G["back"][0][-24:]], "right": np.r_[G["front"][0][:24], G["back"][0][:24]]}
        for n, idx, j in [("hem", hem, "hips"), *((f"hem_{q}", i, "hips") for q, i in quad.items()), ("cuff_left", np.unique(G["sleeve_left"][-1]), "left_arm"), ("cuff_right", np.unique(G["sleeve_right"][-1]), "right_arm")]:
            L = swing(X, idx, j)
            a = np.linalg.norm(L - L[0], axis=2) * 1000
            p95 = np.percentile(a, 95, axis=1)
            sw[n] = dict(amplitude_p95_mm=round(float(p95.max()), 1), max_mm=round(float(a.max()), 1), frame=int(p95.argmax()), arm_raise_mm=round(float(p95[:8].max()), 1), walk_mm=round(float(p95[8:16].max()), 1), twist_mm=round(float(p95[16:].max()), 1),
                         vertical_range_mm=round(float(np.ptp(L[:, :, 2].mean(1)) * 1000), 1))
            if ref is not None:
                o = X[:, idx].astype(float) - ref[:, idx]
                sw[n]["secondary_vs_plain_skinning_p95_mm"] = round(float(np.percentile(np.linalg.norm(o - o[0], axis=2), 95, axis=1).max() * 1000), 1)
        d["swing"] = sw
        a = np.diff(X.astype(float), 2, axis=0)
        d["frame_jerk_p99_mm"] = round(float(np.percentile(np.linalg.norm(a, axis=2), 99) * 1000), 1)
        out[m] = d
        print(m, "clip dense", d["clipping_dense"]["mean"], d["clipping_dense"]["peak"], "web", d["clipping_web"]["mean"], d["clipping_web"]["peak"], d["clipping_web"]["worst_frame"], "| gaps", {n: (v["f00_p50"], v["all_frames_p50"], v["min_frame_p50"]) for n, v in d["air_gap_mm"].items()},
              "| min", min(d["min_clearance_mm_per_frame"]), "| swing", {n: (v["amplitude_p95_mm"], v.get("secondary_vs_plain_skinning_p95_mm")) for n, v in sw.items()}, flush=True)
    with open(f"{W}/measure{'' if set(ms) == {'rwt', 'warp'} else '_' + '_'.join(ms)}.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
