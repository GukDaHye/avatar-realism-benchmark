#!/usr/bin/env python3
"""All 24 poses of the SHIPPED web files (decoded Draco, int16 cache), computed as the browser does. -> work/file_<arch>_<name>.npz: v (24, n, 3) Blender axes, t (file order)"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json  # noqa: E402
import sys  # noqa: E402

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import layers as ly  # noqa: E402
import numpy as np  # noqa: E402

import glb as gl  # noqa: E402


def parts(g):
    """Primitives in file order with vertex offsets."""
    o = 0
    for me in g.j["meshes"]:
        for p in me["primitives"]:
            n = g.j["accessors"][p["attributes"]["POSITION"]]["count"]
            yield p, o, n
            o += n


def arch_a(n, fit=False):
    g, z = gl.Glb(f"{ly.WORK}/decoded/arch_a_{n}.glb"), np.load(f"{ly.WORK}/a_{n}.npz")
    names = [str(x) for x in z["names"]]
    J = [names.index(g.j["nodes"][i]["name"]) for i in g.j["skins"][0]["joints"]]
    T = z["TT"][:, J, :3]
    V, F = [], []
    for p, o, c in parts(g):
        A = p["attributes"]
        x, j, w = (g.read(A["POSITION"]) @ gl.YUP).astype(float), g.read(A["JOINTS_0"]).astype(int), g.read(A["WEIGHTS_0"]).astype(float)
        w /= w.sum(1, keepdims=True)
        if fit:
            x += g.read(A["_FIT"]) @ gl.YUP
        h = np.c_[x, np.ones(len(x))]
        V.append(np.stack([np.einsum("vk,vkab,vb->va", w, t[j], h) for t in T])), F.append(g.read(p["indices"]).reshape(-1, 3).astype(int) + o)
    return np.concatenate(V, 1), np.concatenate(F)


def arch_b(n, man):
    g, m = gl.Glb(f"{ly.WORK}/decoded/arch_b_{n}.glb"), man["layers"][n]
    q = np.fromfile(f"{ly.OUT}/cache/{m['cache']}", "<i2").reshape(man["frames"], -1, 3).astype(float)
    lo, hi = np.array(m["min"]), np.array(m["max"])
    X = ((q + 32768) / 65535 * (hi - lo) + lo) @ gl.YUP
    t = np.fromfile(f"{ly.OUT}/cache/{m['topology']}", "<u2").reshape(-1, 3).astype(int)
    P = list(parts(g))
    R = [np.rint(g.read(p["attributes"]["_ML"])).astype(int) for p, _, _ in P]
    out = []
    for x in X:
        N = ly.normals(x, t)
        out.append(np.concatenate([x[r[:, 0]] + m["thickness_m"] * N[r[:, 0]] * np.isin(r[:, 1], (0, 2))[:, None] for r in R]))
    return np.stack(out), np.concatenate([g.read(p["indices"]).reshape(-1, 3).astype(int) + o for p, o, _ in P])


man = json.load(open(f"{ly.OUT}/cache/manifest.json")) if os.path.exists(f"{ly.OUT}/cache/manifest.json") else None
v, t = arch_a("jacket", True)
np.savez(f"{ly.WORK}/file_a_jacket_fit.npz", v=v.astype(np.float32), t=t)
for arch, n in [("a", n) for n in ly.SOURCES] + ([("b", n) for n in ly.OUTFIT] if man else []):
    v, t = arch_a(n) if arch == "a" else arch_b(n, man)
    g = gl.Glb(f"{ly.WORK}/decoded/arch_{arch}_{n}.glb")
    rest = np.concatenate([g.read(p["attributes"]["POSITION"]) for p, _, _ in parts(g)]) @ gl.YUP
    print(arch, n, v.shape, len(t), "F00 against the file's own rest pose, max mm", round(1000 * float(np.abs(v[0] - rest).max()), 3))
    np.savez(f"{ly.WORK}/file_{arch}_{n}.npz", v=v.astype(np.float32), t=t)
