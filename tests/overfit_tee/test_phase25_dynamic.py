#!/usr/bin/env python3
"""Known-answer tests of Phase 2.5. H200, CPU, a few seconds:   $GB/envs/phase25/bin/python tests/overfit_tee/test_phase25_dynamic.py"""
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts/overfit_tee/remote/phase25"))
import numpy as np  # noqa: E402

import geom  # noqa: E402
import rwt_spring as rs  # noqa: E402
from motion import FRAMES, Motion  # noqa: E402

O, res = "/home/higgs/garment-tee-bench/outputs/phase25", {}


def check(n, ok, v):
    res[n] = {"ok": bool(ok), "value": v}
    print("ok  " if ok else "FAIL", n, v)


# unit sphere: closest distance, inside
u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 97)[:-1], np.linspace(0, np.pi, 49)[1:-1])
P = np.stack([np.sin(v) * np.cos(u), np.sin(v) * np.sin(u), np.cos(v)], -1).reshape(-1, 3)
V = np.r_[P, [[0, 0, 1], [0, 0, -1]]]
i = np.arange(47 * 96).reshape(47, 96)
j = np.roll(i, -1, 1)
F = np.concatenate([np.stack([i[:-1], i[1:], j[1:]], -1).reshape(-1, 3), np.stack([i[:-1], j[1:], j[:-1]], -1).reshape(-1, 3),
                    np.stack([np.full(96, len(P)), i[0], j[0]], 1), np.stack([np.full(96, len(P) + 1), j[-1], i[-1]], 1)])
q = np.array([[2, 0, 0], [0, 0, 1.5], [0.2, 0.1, 0], [0, 0.7, 0.3]])
d = np.sqrt(geom.point_mesh_squared_distance(q, V, F)[0])
check("closest distance to a sphere", np.abs(d - abs(np.linalg.norm(q, axis=1) - 1)).max() < 3e-3, d.round(4).tolist())
check("inside a sphere", geom.inside(q, V, F).astype(int).tolist() == [0, 0, 1, 1], geom.inside(q, V, F).astype(int).tolist())
L = geom.cotmatrix(V, F)
check("cotangent matrix: constants are in the kernel", abs(L @ np.ones(len(V))).max() < 1e-9, float(abs(L @ np.ones(len(V))).max()))


# spring solver: a joint that jumps 10 mm and stays; the mass must overshoot like the damped oscillator and settle
class Step:
    names = ["root"]

    def fk(self, t):
        T = np.eye(4)[None].copy()
        T[0, 0, 3] = 0.0 if t <= 0 else 0.010
        return T


b = dict(name="s", kind="hem", parent="root", rest=np.zeros(3), follow={"root": 1.0}, box=((-9, 9),) * 3)
x = rs.simulate([b], Step(), 24 * 4)[:, 0, 0] * 1000
z = rs.SPRING["hem"]["zeta"]
over, want = x.max() / 10 - 1, np.exp(-np.pi * z / np.sqrt(1 - z * z))
check("spring: settles on the anchor", abs(x[-1] - 10) < 0.05, round(float(x[-1]), 3))
check("spring: overshoots, at least like the undriven oscillator", want - 0.05 < over < want + 0.35, {"measured": round(float(over), 3), "without carry": round(float(want), 3)})
b["box"] = ((-0.004, 0.004),) * 3
y = rs.simulate([b], Step(), 24)[:, 0, 0] * 1000
check("spring: lag never leaves the box", y.max() <= 14 + 1e-6, round(float(y.max()), 3))

# delivered int16 cache against the simulation
m = json.load(open(f"{O}/warp_cache/manifest.json"))
c = np.fromfile(f"{O}/warp_cache/{m['cache']}", "<i2").reshape(m["frames"], m["vertices"], 3).astype(float)
g = (c + 32768) / 65535 * (np.array(m["max"]) - m["min"]) + m["min"]
e = np.abs(np.stack([g[..., 0], -g[..., 2], g[..., 1]], -1) - np.load(f"{O}/work/warp_web.npy")).max() * 1000
check("cache decodes to the simulated positions", e < 0.02, round(float(e), 4))

# motion: contract angles
mo = dict(np.load(f"{O}/work/body_motion.npz"))
n = [str(k) for k in Motion().names]
T = mo["joint_transforms"]
yaw = np.degrees(np.arctan2(T[:, n.index("spine_3"), 1, 0], T[:, n.index("spine_3"), 0, 0]))
check("motion: chest yaw +25 at F18 and -25 at F22", abs(yaw[18] - 25) < 1.5 and abs(yaw[22] + 25) < 1.5, [round(float(yaw[k]), 1) for k in (0, 18, 22)])
check("motion: F00 is the mannequin", np.abs(mo["verts"][0] - Motion().v0).max() < 1e-4 and len(mo["verts"]) == FRAMES, float(np.abs(mo["verts"][0] - Motion().v0).max()))
k = json.load(open(f"{O}/work/inside.json"))
check("penetration test: finds cloth pushed 8 mm in, none in the result", all(sum(d["control"]) > 1000 and sum(d["dense"]) + sum(d["web"]) == 0 for d in k.values()), {a: sum(d["control"]) for a, d in k.items()})
bad = [a for a, r in res.items() if not r["ok"]]
json.dump(res, open(f"{O}/work/tests.json", "w"), indent=1)
print(f"{len(res) - len(bad)}/{len(res)}")
sys.exit(bool(bad))
