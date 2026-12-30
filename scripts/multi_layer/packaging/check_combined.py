#!/usr/bin/env python3
"""Is outfit_3layer_combined.glb still the Gate 3 Case 3B outfit? Compares the finished Draco file, triangle by triangle, with the source GLBs. CPU, envs/warp python.  check_combined.py --combined f.glb"""
import argparse
import json
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import measure_package as mp  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

SRC = f"{mp.GB}/outputs/gate3/gate3_3layer_tucked_in"


def meshes(g):
    for me in g.j["meshes"]:
        v = [(g.read(p["attributes"]["POSITION"]), g.read(p["indices"]).reshape(-1, 3).astype(int), g.read(p["attributes"]["TEXCOORD_0"])) for p in me["primitives"]]
        yield me["name"], np.concatenate([np.hstack([x[t].reshape(len(t), 9), uv[t].reshape(len(t), 6)]) for x, t, uv in v])


ap = argparse.ArgumentParser()
ap.add_argument("--combined", required=True)
a = ap.parse_args()
shift = np.array(json.load(open(os.path.join(os.path.dirname(a.combined), "combine.json")))["shift_m"])
out = {}
for name, t in meshes(mp.decoded(a.combined)):
    src = next(m for _, m in meshes(mp.decoded(f"{SRC}/case3b_{name[3:]}.glb")))
    rolls = [np.r_[np.roll(np.arange(9).reshape(3, 3), k, 0).ravel(), 9 + np.roll(np.arange(6).reshape(3, 2), k, 0).ravel()] for k in range(3)]      # the encoder may start a triangle at another corner
    tree, back = cKDTree(np.concatenate([src[:, r] for r in rolls])), np.r_[np.tile(shift, 3), np.zeros(6)]
    d, i = tree.query(t - back)
    moved = tree.query(t - back + np.r_[np.tile([0.001, 0, 0], 3), np.zeros(6)])[0]                                                                    # known answer: 1 mm off must be found
    out[name] = dict(control_moved_1mm_median=round(float(np.median(moved)), 6), triangles=len(t), farthest_from_its_source_triangle=float(d.max()), source_triangles_used=len(np.unique(i % len(src))))
    ok = d.max() < 5e-4 < np.median(moved) and out[name]["source_triangles_used"] >= 0.999 * len(t)
    out[name]["ok"] = bool(ok)
print(json.dumps(out, indent=1))
raise SystemExit(not all(v["ok"] for v in out.values()))
