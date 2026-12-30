#!/usr/bin/env python3
"""24-frame penetration of both architectures with the /verify tests, unchanged (clipping, inter_layer). CPU, render-python, verification only.

  measure.py masks                 occlusion masks: a triangle is hidden only if it is hidden in ALL 24 frames -> glb/arch_{a,b}_occlusion_masks.json
  measure.py run [--what a_web,a_dense,b_web,b_dense,a_untucked,a_live,b_live,a_untucked_live]    -> work/measure_<what>.json

web = the shipped files as the browser poses them (file_*.npz). dense = the simulation grid with cloth thickness and sewn-on pieces, no mask.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "phase2"), os.path.join(HERE, "..")]
import ml_common as mc  # noqa: E402  (first: guard, then bpy)
import ml_occlusion as occ  # noqa: E402
import numpy as np  # noqa: E402
import verify_ml_metrics as vmm  # noqa: E402
from ml_common import vm  # noqa: E402

import layers as ly  # noqa: E402

FRAMES, W = 24, ly.WORK
MO = np.load(f"{W}/body_motion.npz")["verts"]
BASE = mc.body()
# worn sets: slot -> file name
OUTFITS = {"a": {"top": "top", "bottom": "bottom", "jacket": "jacket"}, "b": {"top": "top", "bottom": "bottom", "jacket": "jacket"}, "a_untucked": {"top": "top_untucked", "bottom": "bottom", "jacket": "jacket_fit"}}


class Posed:
    """The body preset with the vertices of one frame."""

    def __init__(self, k):
        self.__dict__.update(BASE.__dict__)
        self.v = MO[k].astype(float)
        q, n = self.quads, np.zeros_like(self.v)
        f = np.cross(self.v[q[:, 2]] - self.v[q[:, 0]], self.v[q[:, 3]] - self.v[q[:, 1]])
        for i in range(4):
            np.add.at(n, q[:, i], f)
        self.n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def web(arch, n):
    if (arch, n) not in CACHE:
        z = np.load(f"{W}/file_{arch}_{n}.npz")
        CACHE[(arch, n)] = (z["v"], z["t"])
    return CACHE[(arch, n)]


def dense(arch, n):
    """Both faces of the cloth, closed at the rims, plus the sewn-on pieces."""
    if (arch, n, 1) not in CACHE:
        L = ly.Layer(n)
        tv, tq = L.dense_trims()
        CACHE[(arch, n, 1)] = (np.load(f"{W}/{arch}_{n}_dense.npy", mmap_mode="r"), L, np.concatenate([tq[:, [0, 1, 2]], tq[:, [0, 2, 3]]]))
    return CACHE[(arch, n, 1)]


def dense_frame(arch, n, k):
    from grid import shell
    X, L, tt = dense(arch, n)
    x, c = X[k].astype(float), len(L.X1)
    V, T = shell(x[:c], ly.normals(x[:c], L.T1), L.h, L.T1)
    return np.concatenate([V, x[c:]]), np.concatenate([T, tt + len(V)])


CACHE = {}


# --- masks ------------------------------------------------------------------------------------------------------------
def hide(job):
    arch, inner, outer, k = job
    (v, t), (ov, ot) = web(arch, inner), web(arch, outer)
    return job, np.packbits(occ.hidden_triangles(v[k].astype(float), t, mc.bvh(ov[k], ot), mc.bvh(MO[k], BASE.quads)))


def masks():
    pairs = [("a", "top", "bottom"), ("a", "top", "jacket"), ("a", "bottom", "jacket"), ("a", "top_untucked", "jacket_fit"), ("a", "bottom", "jacket_fit"), ("a", "bottom", "top_untucked")] + [("b", "top", "bottom"), ("b", "top", "jacket"), ("b", "bottom", "jacket")]
    pairs = [p for p in pairs if os.path.exists(f"{W}/file_{p[0]}_{p[1]}.npz")]
    for a, i, o in pairs:
        web(a, i), web(a, o)
    with mp.get_context("fork").Pool(34) as p:
        res = p.map(hide, [(*q, k) for q in pairs for k in range(FRAMES)], chunksize=1)
    log = {}
    for arch in sorted({p[0] for p in pairs}):
        J = {"version": 1, "rule": "hidden in all 24 frames", "layers": {}}
        by = {}
        for a, i, o in pairs:
            if a == arch:
                n = len(web(a, i)[1])
                m = np.stack([np.unpackbits(r)[:n].astype(bool) for (x, y, z, _), r in res if (x, y, z) == (a, i, o)])
                by.setdefault(i, {})[o] = m.all(0)
                log[f"{a}: {i} hidden by {o}"] = dict(at_f00=int(m[0].sum()), in_all_frames=int(m.all(0).sum()), triangles=n)
        for i, m in by.items():
            if "jacket_fit" in m:                                                            # one rule per slot: hidden under both shapes of the blazer
                q = m.pop("jacket_fit")
                m["jacket"] = m["jacket"] & q if "jacket" in m else q
            J["layers"][i] = occ.layer_entry(f"{ly.OUT}/glb/arch_{arch}_{i}.glb", m)
        json.dump(J, open(f"{ly.OUT}/glb/arch_{arch}_occlusion_masks.json", "w"))
    json.dump(log, open(f"{W}/masks.json", "w"), indent=1)
    print(json.dumps(log, indent=0))


# --- penetration ------------------------------------------------------------------------------------------------------
def get(what):
    """-> outfit, geometry, slots, prefix of the pose files (al / bl: vertices read back from the browser)"""
    live = what.endswith("_live")
    q = what.removesuffix("_live")
    arch, kind = (q, "web") if q in OUTFITS else q.rsplit("_", 1)
    return arch, kind, OUTFITS[arch], arch[0] + "l" * live


def test(job):
    what, k, pair = job
    arch, kind, slots, f = get(what)
    b = Posed(k)
    shape = lambda s: tuple(np.asarray(q) for q in ((web(f, slots[s])[0][k].astype(float), web(f, slots[s])[1]) if kind == "web" else dense_frame(f, slots[s], k)))
    mask = lambda s, worn: None
    if kind == "web":
        J = MASKS[f[0]]["layers"]

        def mask(s, worn):
            r = J.get(slots[s], {}).get("hidden_by", {})
            r = [v for q, v in r.items() if q in [slots[w].replace("_fit", "") for w in worn if w != s]]
            return np.logical_or.reduce([mc.expand(v["web_triangle_ranges"], len(web(f, slots[s])[1])) for v in r]) if r else None
    if pair in slots:
        v, t = shape(pair)
        return job, vmm.body_penetration(b, v, t, mask(pair, slots))
    style = "untucked" if arch == "a_untucked" else "tucked_in"
    i, o = next((i, o) for n, i, o in mc.pairs(list(slots), style) if n == pair)
    return job, vmm.inter_layer(b, shape(i), shape(o), mask(i, slots), rim_allowance=pair == "top_vs_bottom" and style == "tucked_in", n=70_000)


def run(whats):
    global MASKS
    t0 = time.time()
    MASKS = {a: json.load(open(f"{ly.OUT}/glb/arch_{a}_occlusion_masks.json")) for a in "ab" if os.path.exists(f"{ly.OUT}/glb/arch_{a}_occlusion_masks.json")}
    names = ["top", "bottom", "jacket", "top_vs_bottom", "top_vs_jacket", "bottom_vs_jacket"]
    for w in whats:                                                                          # read once, before the fork
        _, kind, slots, f = get(w)
        for s in slots.values():
            web(f, s) if kind == "web" else dense(f, s)
    with mp.get_context("fork").Pool(36) as p:
        res = p.map(test, [(w, k, n) for w in whats for n in names[::-1] for k in range(FRAMES)], chunksize=1)
    for w in whats:
        out = {"style": "untucked" if "untucked" in w else "tucked_in", "geometry": "browser" if w.endswith("_live") else get(w)[1], "samples_per_pair": 70_000, "body": {}, "pairs": {}}
        for n in names:
            r = [q for (x, _, y), q in sorted((r for r in res), key=lambda r: r[0][1]) if x == w and y == n]
            s = lambda key: [q[key] or 0.0 for q in r]
            st = lambda v: dict(mean=round(float(np.mean(v)), 4), peak=round(float(np.max(v)), 4), worst_frame=int(np.argmax(v)))
            d = dict(**st(s("penetration_pct")), raw_unmasked=st(s("penetration_pct_raw_unmasked")), per_frame=s("penetration_pct"), per_frame_raw=s("penetration_pct_raw_unmasked"))
            if "_vs_" in n:
                d.update(over_waistband_rim_pct=st(s("over_waistband_rim_pct")), intersecting_triangles=s("intersecting_triangles"), intersecting_triangles_raw=s("intersecting_triangles_raw"), max_depth_mm=max(s("max_depth_mm")),
                         without_torso_way=st(s("penetration_pct_without_torso_way")), centre_worst=r[int(np.argmax(s("penetration_pct")))]["penetrating_centre"])
                out["pairs"][n] = d
            else:
                d.update(max_depth_mm=max(q["visible"]["max_penetration_mm"] for q in r), penetrating_vertices=[q["visible"]["penetrating_vertices"] for q in r])
                out["body"][n] = d
        json.dump(out, open(f"{W}/measure_{w}.json", "w"), indent=1)
        print(w, {n: (d["mean"], d["peak"], d["worst_frame"], "raw", d["raw_unmasked"]["mean"], d["raw_unmasked"]["peak"], "depth", d["max_depth_mm"], *(("cut", max(d["intersecting_triangles"]), max(d["intersecting_triangles_raw"]), "rim", d["over_waistband_rim_pct"]["peak"], d["centre_worst"]) if "centre_worst" in d else ()))
                  for n, d in {**out["body"], **out["pairs"]}.items()}, flush=True)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job", choices=["masks", "run"])
    ap.add_argument("--what", default="a_web,a_dense,b_web,b_dense,a_untucked")
    a = ap.parse_args()
    masks() if a.job == "masks" else run(a.what.split(","))
