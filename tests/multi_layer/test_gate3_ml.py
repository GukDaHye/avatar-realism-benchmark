#!/usr/bin/env python3
"""Gate 3 known-answer and artifact tests. On the H200, from the repo folder, after run_gate3.sh (under a minute, small GPU jobs):
  bash scripts/multi_layer/gpu_lock_h200.sh envs/warp/bin/python -B tests/multi_layer/test_gate3_ml.py [--gate3 <dir>] [--out-json f]"""
import argparse
import hashlib
import json
import os
import struct
import sys

ROOT = "/home/higgs/multi-layer-bench"
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(REPO, "scripts", "multi_layer", "remote", p) for p in ("phase25", "phase2", "")]
import ml_guard  # noqa: E402,F401
import numpy as np  # noqa: E402

import cloth as cl  # noqa: E402
import drape3 as d3  # noqa: E402
import finish as fi  # noqa: E402
import grid as gr  # noqa: E402
import jacket_finish as jf  # noqa: E402
import jacket_pattern as jp  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--gate2", default=f"{ROOT}/outputs/gate2/states")
ap.add_argument("--gate3", default=f"{ROOT}/outputs/gate3")
ap.add_argument("--out-json")
a = ap.parse_args()
G1 = os.path.join(REPO, "outputs", "multi_layer", "gate1")
results = {}


def check(name, ok, value):
    results[name] = {"ok": bool(ok), "value": value}
    print(("ok   " if ok else "FAIL ") + name, value, flush=True)


mm = lambda v: round(1000 * float(v), 3)
b = d3.Bench3(G1, a.gate2)
dev = b.dev
P = jp.build(b.form(), b.lm["joints"], 2)
W = jp.half_grid(P)

# --- pattern
_, l, _, T = gr.constraints(P)
edges = {}
for t in T.tolist():
    for p, q in ((0, 1), (1, 2), (2, 0)):
        edges[(t[p], t[q])] = edges.get((t[p], t[q]), 0) + 1
loops = gr.boundary_loops(T)
check("jacket_manifold_and_oriented", max(edges.values()) == 1, len(T))
check("jacket_openings_outline_and_two_cuffs", len(loops) == 3, [len(q) for q in loops])
check("jacket_mirror", (P["mirror"][P["mirror"]] == np.arange(P["n"])).all() and np.abs(P["form"][P["mirror"]] * [-1, 1, 1] - P["form"]).max() < 1e-5, P["n"])
check("jacket_no_short_edges", l.min() > 1.5e-3, mm(l.min()))
L_, R_ = P["ids"]["back_left"][:, 0], P["ids"]["back_right"][:, 0]
sl = np.flatnonzero(L_ != R_)
z = P["flat"]["back_left"][:, 0, 1]
check("vent_is_one_slit_from_the_hem", len(sl) > 0 and (sl == np.arange(len(sl))).all() and abs(z[sl[-1] + 1] - z[0] - jp.SIZE["vent"]) < 0.02, round(float(z[sl[-1] + 1] - z[0]), 4))
f = P["form"][P["ids"]["front_left"][:, 0]]
check("front_is_open", (f[:, 0] > 0.02).all(), {"half_gap_mm_min": mm(f[:, 0].min()), "max": mm(f[:, 0].max())})
check("web_grid_is_subset", np.abs(W["form"] - P["form"][W["used"]]).max() == 0 and len(gr.boundary_loops(gr.constraints(W)[3])) == 3, W["n"])
k = jp.bend_factors(P, b.fabric("jacket")[1])
i = P["ids"]
r, c = i["front_left"].shape
check("stiffness_zones", k[i["stand"]].min() >= 12 and k[i["front_left"][-1]].max() >= 12 and k[i["back_left"][r // 3, c // 3]] <= 1.01, {"collar": float(k[i["stand"]].min()), "shoulder": float(k[i["front_left"][-1]].max()), "back": float(k[i["back_left"][r // 3, c // 3]])})
P2, S = b.jacket()
q = d3.angles(P2["form"], S.S.numpy())
check("form_is_the_rest_shape", np.abs(S.RB.numpy() - q).max() < 1e-4 and np.degrees(np.abs(q)).max() > 5, round(float(np.degrees(np.abs(q)).max()), 1))

# --- signed height above one side of the cloth, fold angle
x = np.linspace(-0.1, 0.1, 5)
X, Y = np.meshgrid(x, x)
n = np.arange(25).reshape(5, 5)
c4 = np.stack([n[:-1, :-1], n[:-1, 1:], n[1:, 1:], n[1:, :-1]], -1).reshape(-1, 4)
tr = np.r_[c4[:, [0, 1, 2]], c4[:, [0, 2, 3]]]
col = cl.Collider(np.c_[X.ravel(), Y.ravel(), np.zeros(25)], tr, dev, 0.0)
h, _ = jf.height(np.array([[0.013, 0.021, 0.004], [0.013, 0.021, -0.003]]), col.mesh, dev)
check("height_has_a_sign", np.allclose(h, [0.004, -0.003], atol=1e-5), h.round(5).tolist())
fold = np.array([[0, 0, 0], [0, 1, 0], [1, 0, 0], [-1, 0, 0], [0, 0, -1.0]])
q = np.degrees(d3.angles(fold, np.array([[0, 1, 2, 3], [0, 1, 2, 4]])))
check("fold_angle", abs(q[0]) < 1e-6 and abs(abs(q[1]) - 90) < 1e-6, q.round(3).tolist())

# --- weave tile repeats without a step
rng = np.random.default_rng(3)
im = np.clip(0.5 + 0.05 * rng.standard_normal((900, 900, 1)), 0, 1).astype(np.float32).repeat(3, 2)
w = jf.weave_tile(im, (100, 100, 740, 740))[..., 0]
inner, wrap = np.abs(np.diff(w, axis=0)).mean(), np.abs(w[0] - w[-1]).mean()
check("weave_tile_wraps", wrap < 1.6 * inner and abs(w.mean()) < 0.01, [round(float(v), 4) for v in (inner, wrap, w.mean())])

# --- saved states, both cases
old = {ln.split()[1]: ln.split()[0] for ln in open(f"{a.gate3}/gate2_before.sha256")}
now = {k: hashlib.sha256(open(os.path.join(a.gate2, k), "rb").read()).hexdigest() for k in old}
check("gate2_states_unchanged", old == now, len(old))
log = json.load(open(f"{a.gate3}/states/drape3.json"))
CASE = {"3a": "gate3_3layer_untucked", "3b": "gate3_3layer_tucked_in"}
for case, (word, top, bottom) in d3.OUTFITS.items():
    name = f"jacket_over_{word}"
    raw, z = np.load(f"{a.gate3}/states/{name}.npz"), np.load(f"{a.gate3}/states/{name}_finished.npz")
    lim = {"skin": 0.0030, top: 0.0010, bottom: 0.0010}
    g = {"skin": fi.gaps(z["vertices"], b.body("bottom").mesh, dev)[0]}
    for m in (top, bottom):
        lay = b.worn_below[m]
        g[m] = fi.gaps(z["vertices"], cl.Collider(*gr.solid(lay["out"], lay["tri"]), dev, 0.0).mesh, dev)[0]
    check(f"{name}_finished_outside_all_layers", all(g[m].min() >= lim[m] for m in g), {m: mm(v.min()) for m, v in g.items()})
    d = np.linalg.norm(z["vertices"] - raw["vertices"], axis=1)
    check(f"{name}_finish_is_a_small_correction", d.max() < 0.010, {"max_mm": mm(d.max()), "p99_mm": mm(np.percentile(d, 99))})
    check(f"{name}_strain_p99_below_5", log[name]["strain_pct"]["all_p99"] < 5, log[name]["strain_pct"]["all_p99"])
    v = log[name]["settle_speed_p99_m_s"][-1][-1]
    c = log[name]["collar_strain_pct_min_max"]
    check(f"{name}_comes_to_rest_with_a_smooth_collar", v < 0.1 and max(map(abs, c)) < 5, {"speed_p99_m_s": v, "collar_strain_pct": c})
    fr = z["vertices"][P["ids"]["front_left"][:, 0]], z["vertices"][P["ids"]["front_right"][:, 0]]
    gap = fr[0][:, 0] - fr[1][:, 0]
    check(f"{name}_front_stays_open", gap.min() > 0.05, {"min_mm": mm(gap.min()), "max_mm": mm(gap.max())})
    o = f"{a.gate3}/{CASE[case]}"
    with open(f"{o}/case{case}_jacket.glb", "rb") as f:
        blob = f.read()
    J = json.loads(blob[20:20 + struct.unpack("<I", blob[12:16])[0]])
    tris = sum(J["accessors"][p["indices"]]["count"] // 3 for m in J["meshes"] for p in m["primitives"])
    check(f"case{case}_web_budget", tris <= 30000 and len(blob) <= 5e6 and "KHR_draco_mesh_compression" in J["extensionsUsed"], {"triangles": tris, "bytes": len(blob)})
    mat = {m["name"]: m for m in J["materials"]}
    sheen = {k: m.get("extensions", {}).get("KHR_materials_sheen", {}).get("sheenColorFactor") for k, m in mat.items()}
    check(f"case{case}_three_materials", len(mat) == 3 and sum(max(v or [0]) > 0.2 for v in sheen.values()) == 1, sheen)
    M = json.load(open(f"{o}/occlusion_masks_{case}.json"))
    seen = {k: sorted(v["hidden_by"]) for k, v in M["layers"].items()}
    check(f"case{case}_masks_hide_both_layers", all("jacket" in seen[k] for k in ("top", "bottom")), seen)

bad = sum(q["ok"] is False for q in results.values())
print(f"{len(results) - bad}/{len(results)} ok")
if a.out_json:
    json.dump(results, open(a.out_json, "w"), indent=1)
sys.exit(bool(bad))
