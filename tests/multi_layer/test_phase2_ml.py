#!/usr/bin/env python3
"""Gate 2 known-answer and artifact tests. On the H200, from the repo folder, after run_gate2.sh (about half a minute, small GPU jobs):
  bash scripts/multi_layer/gpu_lock_h200.sh envs/warp/bin/python -B tests/multi_layer/test_phase2_ml.py [--gate2 <dir>] [--out-json f]"""
import argparse
import json
import os
import sys

ROOT = "/home/higgs/multi-layer-bench"
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(REPO, "scripts", "multi_layer", "remote", "phase2"), os.path.join(REPO, "scripts", "multi_layer", "remote")]
import ml_guard  # noqa: E402,F401
import numpy as np  # noqa: E402
import warp as wp  # noqa: E402

import cloth as cl  # noqa: E402
import drape as dr  # noqa: E402
import finish as fi  # noqa: E402
import grid as gr  # noqa: E402
import tee_pattern as tp  # noqa: E402
import trouser_pattern as tr  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--gate2", default=f"{ROOT}/outputs/gate2")
ap.add_argument("--out-json")
a = ap.parse_args()
results = {}


def check(name, ok, value):
    results[name] = {"ok": bool(ok), "value": value}
    print(("ok   " if ok else "FAIL ") + name, value, flush=True)


wp.config.quiet = True
wp.init()
dev = wp.get_device("cuda:0")


def sheet(n=21, size=0.2, z=0.0):
    """Flat square cloth with the interface Cloth expects."""
    x = np.linspace(-size / 2, size / 2, n)
    X, Y = np.meshgrid(x, x)
    P = dict(ids={"s": np.arange(n * n).reshape(n, n)}, flat={"s": np.stack([X, Y], 2)}, sign={"s": 1}, n=n * n, mirror=np.arange(n * n), level=np.zeros(n * n))
    return gr.add_quads(P), np.c_[X.ravel(), Y.ravel(), np.full(n * n, z)]


def tube(r=0.1, h=0.3, n=64):
    t, z = np.linspace(0, 2 * np.pi, n, endpoint=False), np.linspace(0, h, 9)
    V = np.array([[r * np.cos(q), r * np.sin(q), w] for w in z for q in t])
    i = np.arange(len(V)).reshape(len(z), n)
    j = np.roll(i, -1, 1)
    q = np.stack([i[:-1], j[:-1], j[1:], i[1:]], -1).reshape(-1, 4)
    return V, np.r_[q[:, [0, 1, 2]], q[:, [0, 2, 3]]]


# --- an open tube becomes a volume with a known inside
V, F = gr.solid(*tube())
E = {}
for t in F.tolist():
    for p, q in ((0, 1), (1, 2), (2, 0)):
        E[(t[p], t[q])] = E.get((t[p], t[q]), 0) + 1
c = cl.Collider(V, F, dev, 0.0)
g, _ = fi.gaps(np.array([[0, 0, 0.29], [0.08, 0, 0.15], [0.12, 0, 0.15], [0, 0, 0.32]]), c.mesh, dev)
check("capped_tube_is_closed", all(E.get((q, p)) == 1 for p, q in E), len(F))
check("capped_tube_signs", np.allclose(g, [-0.01, -0.02, 0.02, 0.02], atol=1.5e-3), g.round(4).tolist())

X, T = tube()
V, F = gr.shell(X, gr.vertex_normals(X, T), 0.002, T)
E = {}
for t in F.tolist():
    for p, q in ((0, 1), (1, 2), (2, 0)):
        E[(t[p], t[q])] = E.get((t[p], t[q]), 0) + 1
g, _ = fi.gaps(np.array([[0.05, 0, 0.15], [0.101, 0, 0.15], [0.11, 0, 0.15]]), cl.Collider(V, F, dev, 0.0).mesh, dev)
check("cloth_shell_closed_and_hollow", all(E.get((q, p)) == 1 for p, q in E) and g[0] > 0.04 and g[1] < 0 and g[2] > 0.007, g.round(4).tolist())

# --- frozen cloth does not move, free cloth lands on the layer below at the layer distance
fab = dict(density=0.17, bend=1.8e-6, stretch=5000.0, friction=0.15, drag=2.0)
P, X = sheet(z=0.012)
box = np.array([[x, y, z] for z in (-0.05, 0.0) for y in (-0.2, 0.2) for x in (-0.2, 0.2)], float)
bt = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4], [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]])
S = cl.Cloth(P, dev, fab, np.ones(P["n"]), 32, 12)
Y, _ = S.settle(X, [cl.Collider(box, bt, dev, cl.LAYER)], 16)
check("cloth_rests_at_layer_distance", abs(Y[:, 2] - cl.LAYER).max() < 3e-4, [round(1000 * float(q), 3) for q in (Y[:, 2].min(), Y[:, 2].max())])
fr = X[:, 1] > 0
Y, _ = S.settle(X, [cl.Collider(box, bt, dev, cl.LAYER)], 8, frozen=fr)
check("frozen_vertices_stay", np.abs(Y[fr] - X[fr]).max() < 1e-6 and Y[~fr, 2].min() < 0.010, float(np.abs(Y[fr] - X[fr]).max()))
Y, _ = S.settle(X * [1, 1, 0], [cl.Collider(box, bt, dev, 0.005, inside=True)], 6)
check("envelope_keeps_cloth_inside", Y[:, 2].max() < -0.0049, round(1000 * float(Y[:, 2].max()), 3))

# --- trouser pattern
P = tr.build(2)
e, l, diag, T = gr.constraints(P)
edges = {}
for t in T.tolist():
    for p, q in ((0, 1), (1, 2), (2, 0)):
        edges[(t[p], t[q])] = edges.get((t[p], t[q]), 0) + 1
check("trousers_manifold_and_oriented", max(edges.values()) == 1, len(T))
check("trousers_have_three_openings", len(gr.boundary_loops(T)) == 3, [len(q) for q in gr.boundary_loops(T)])
check("trousers_mirror", (P["mirror"][P["mirror"]] == np.arange(P["n"])).all(), P["n"])
check("trousers_no_zero_edges", l.min() > 1e-3, round(1000 * float(l.min()), 3))
band = float(np.ptp(P["flat"]["band"][0, :, 0]))
check("waistband_length_is_four_quarters", abs(band - 4 * P["size"]["quarter"]) < 1e-6, round(band, 4))
f = P["feet"][0]
w = P["x"]["front"][:, f[1]] - P["x"]["front"][:, f[0]]
i = int(np.searchsorted(P["depth"], 0.05))
check("pleats_open_below_the_band", abs(w[0] - P["size"]["pleat_seam"]) < 1e-9 and w[i] > 0.9 * P["size"]["pleat_intake"], [round(1000 * float(q), 1) for q in (w[0], w[i])])

# --- tee: taking it in below the waist leaves the UV layout and everything above alone
A, B = tp.build(1), tp.build(1)
tp.tuck(B, dr.RIM_Y, {k: (lambda z: 0 * z + 0.36) for k in ("front", "back")}, tr.SIZE["rim_z"])
ea, la, *_ = gr.constraints(A)
eb, lb, *_ = gr.constraints(B)
y = np.minimum(tp.pattern_y(A)[ea[:, 0]], tp.pattern_y(A)[ea[:, 1]])
check("tuck_keeps_uv_and_upper_cloth", all((A["flat"][n] == B["flat"][n]).all() for n in A["flat"]) and np.abs(la - lb)[y > dr.RIM_Y + 0.145].max() < 1e-9, float(np.abs(la - lb)[y > dr.RIM_Y + 0.145].max()))
row = B["cells"]["front"][2]
check("tuck_width_below", abs(np.linalg.norm(row[:, 0] - row[:, 1], axis=1).sum() - 0.36) < 2e-3, round(float(np.linalg.norm(row[:, 0] - row[:, 1], axis=1).sum()), 4))

# --- saved states
b = dr.Bench(os.path.join(REPO, "outputs", "multi_layer", "gate1"))
skin = b.body("bottom")
Z = {n: np.load(f"{a.gate2}/states/{n}.npz") for n in ("bottom_on_body", "top_untucked", "top_tucked", "bottom_over_tucked_top")}
for n, z in Z.items():
    g = fi.gaps(z["vertices"], skin.mesh, dev)[0]
    check(f"{n}_outside_skin", g.min() >= dr.MIN_SKIN - 1e-5, round(1000 * float(g.min()), 3))
z = Z["top_tucked"]
hid = z["tucked"]
g = fi.gaps(z["vertices"][z["pattern_y"] < dr.RIM_Y - 0.03], skin.mesh, dev)[0]
E = {n: np.load(f"{a.gate2}/states/{n}_finished.npz") for n in Z}
for n, q in E.items():
    g2 = fi.gaps(q["vertices"], skin.mesh, dev)[0]
    check(f"{n}_finished_outside_skin", g2.min() >= dr.MIN_SKIN - 1e-5, round(1000 * float(g2.min()), 3))
# The wall of the trousers goes on 20 mm straight up from the rim: the rim is not level, and a tee vertex 1 mm above its lowest part but well
# inward of the cloth is not outside. Without this the distance to the imaginary lid of the waist opening is measured.
B, T = E["bottom_over_tucked_top"]["vertices"], E["bottom_over_tucked_top"]["triangles"]
loop = np.array(max(gr.boundary_loops(T), key=lambda l: B[l][:, 2].mean()))
up, nxt = len(B) + np.arange(len(loop)), np.roll(np.arange(len(loop)), -1)
V, F = gr.solid(np.r_[B, B[loop] + [0, 0, 0.02]], np.r_[T, np.stack([loop[nxt], loop, up], 1), np.stack([loop[nxt], up, up[nxt]], 1)])
d = fi.gaps(E["top_tucked"]["vertices"][z["pattern_y"] < dr.RIM_Y - 0.008], cl.Collider(V, F, dev, 0).mesh, dev)[0]
check("tucked_hem_inside_trousers", d.max() < -dr.TEE_T, {"closest_mm": round(-1000 * float(d.max()), 2), "median_mm": round(-1000 * float(np.median(d)), 2)})
check("pushed_hem_keeps_skin_limit", g.min() >= dr.MIN_SKIN - 1e-5, round(1000 * float(g.min()), 3))
r = json.load(open(f"{a.gate2}/states/drape.json"))
check("trouser_strain_p99_below_5", r["bottom_on_body"]["strain_pct"]["all_p99"] < 5, {k: r[k]["strain_pct"]["all_p99"] for k in Z if k in r})
bad = sum(q["ok"] is False for q in results.values())
print(f"{len(results) - bad}/{len(results)} ok")
if a.out_json:
    json.dump(results, open(a.out_json, "w"), indent=1)
sys.exit(bool(bad))
