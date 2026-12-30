#!/usr/bin/env python3
"""Is the JavaScript spring solver the same as rig.simulate? Runs the Python solver on what the browser gets: the 24 fps clip with linear / slerp keys, posed 120 times a second.
The baked clip was solved on the continuous motion curve, so live and baked springs differ where the motion starts or stops between two keys. -> work/live_springs.json"""
import json
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys  # noqa: E402

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import layers as ly  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation, Slerp  # noqa: E402

import glb as gl  # noqa: E402
import rig  # noqa: E402
from motion import Motion  # noqa: E402

m = Motion()
F = np.stack([m.fk(float(k)) for k in range(25)])
n, par = F.shape[1], [int(p) for p in m.parents]
world = np.stack([m.joints(q) for q in F])
loc_r = np.stack([F[:, i, :3, :3] if par[i] < 0 else np.einsum("fba,fbc->fac", F[:, par[i], :3, :3], F[:, i, :3, :3]) for i in range(n)], 1)
loc_t = np.stack([world[:, i] if par[i] < 0 else np.einsum("fba,fb->fa", F[:, par[i], :3, :3], world[:, i] - world[:, par[i]]) for i in range(n)], 1)
S = [Slerp(np.arange(25), Rotation.from_matrix(loc_r[:, i])) for i in range(n)]


class Clip:
    names = m.names

    def __init__(self):
        T = np.arange(0, 24, 0.2)                                                            # browser poses, 120 Hz
        R, P = np.zeros((len(T), n, 3, 3)), np.zeros((len(T), n, 3))
        k = np.minimum(T.astype(int), 23)
        u = (T - k)[:, None]
        for i in range(n):
            r, t = S[i](T).as_matrix(), loc_t[k, i] * (1 - u) + loc_t[k + 1, i] * u
            R[:, i], P[:, i] = (r, t) if par[i] < 0 else (R[:, par[i]] @ r, P[:, par[i]] + np.einsum("fab,fb->fa", R[:, par[i]], t))
        self.M = np.tile(np.eye(4), (len(T), n, 1, 1))
        self.M[..., :3, :3], self.M[..., :3, 3] = R, P - np.einsum("fnab,nb->fna", R, m.J)

    def fk(self, t):                                                                         # between two poses the browser solver blends anchors linearly
        a = min(t / 0.2, len(self.M) - 1.0)
        k = min(int(a + 1e-9), len(self.M) - 2)
        return self.M[k] + (self.M[k + 1] - self.M[k]) * (a - k)


rig.HZ = 240                                                                                 # the browser fits whole steps of at most 1 / 192 s into each 1 / 120 s pose: two of 1 / 240 s
J = json.load(open(f"{ly.OUT}/web/r3f_dynamic.json"))["methods"]["arch_a_live"]["spring_positions"]
clip, out = Clip(), {}
for g in ly.SOURCES:
    B, _ = rig.springs(ly.Layer(g).web())
    box = json.load(open(f"{ly.WORK}/rig.json"))["springs"][g]
    for b in B:
        b["box"] = box[b["name"]]["box_m"]
    ref, base, live = rig.simulate(B, clip), np.load(f"{ly.WORK}/a_{g}.npz")["pos"], np.array(J[g])[:24] @ gl.YUP
    e = lambda x: 1000 * np.linalg.norm(live - x, axis=2)
    out[g] = dict(js_minus_python_on_the_same_clip_max_mm=round(float(e(ref).max()), 3), js_minus_baked_max_mm=round(float(e(base).max()), 1), js_minus_baked_per_frame_max_mm=e(base).max(1).round(1).tolist())
    print(g, out[g])
json.dump(out, open(f"{ly.WORK}/live_springs.json", "w"), indent=1)
