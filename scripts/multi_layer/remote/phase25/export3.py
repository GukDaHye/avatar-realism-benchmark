#!/usr/bin/env python3
"""Settled blazer -> finished state, textures, web mesh and plain GLB of one case. Conversion path: numpy, scipy, Pillow, Warp. No Blender.

  export3.py --case 3a|3b --gate1 <dir> --gate2 <states dir> --states <gate 3 states dir> --out <case dir>

The inner garments are the finished files of Gate 2, unchanged. Only the blazer is cleared: against skin, tee and trousers, on the simulation grid and on the web grid.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "phase2"), os.path.join(HERE, "..")]
import ml_guard  # noqa: E402,F401
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import cloth as cl  # noqa: E402
import drape3 as d3  # noqa: E402
import finish as fi  # noqa: E402
import grid as gr  # noqa: E402
import jacket_finish as jf  # noqa: E402
import jacket_pattern as jp  # noqa: E402
import trouser_pattern as tr  # noqa: E402

SKIN, CLOTH = 0.0036, 0.0016


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", required=True, choices=list(d3.OUTFITS))
    for k in ("gate1", "gate2", "states", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    t0 = time.time()
    b = d3.Bench3(a.gate1, a.gate2)
    P1 = jp.build(b.form(), b.lm["joints"], 2)
    P0 = jp.half_grid(P1)
    name = f"jacket_over_{d3.OUTFITS[a.case][0]}"
    X1 = np.load(f"{a.states}/{name}.npz")["vertices"]
    T1, T0 = gr.constraints(P1)[3], gr.constraints(P0)[3]
    trim0 = fi.trim_height(tr.build(1))

    def below(level):
        out = [(b.body("bottom"), SKIN, None)]
        for n in d3.OUTFITS[a.case][1:]:
            w = b.worn_below[n]
            if level:
                V, T = w["out"], w["tri"]
            else:
                z = np.load(f"{a.gate2}/{n}_finished.npz")
                V, T = z["vertices_web"], z["triangles_web"]
                V = V + gr.vertex_normals(V, T) * np.reshape(z["thickness_m"] + (trim0 if n.startswith("bottom") else np.zeros(len(V))), (-1, 1))
            out.append((cl.Collider(*gr.solid(V, T), b.dev, 0.0), CLOTH, None))
        return out
    log, X = {}, {}
    for level, Y, P, T in ((1, X1, P1, T1), (0, None, P0, T0)):
        Y = X[1][P0["used"]] if Y is None else Y
        lay = below(level)
        X[level], log["sim" if level else "web"] = fi.clear(Y, T, lay, b.dev, k=3 if level else 8, normals=gr.vertex_normals(Y, T), thick=d3.JACKET_T)
        log["sim" if level else "web"]["max_move_mm"] = round(1000 * float(np.linalg.norm(X[level] - Y, axis=1).max()), 2)
    N = {1: gr.vertex_normals(X[1], T1), 0: gr.vertex_normals(X[0], T0)}
    np.savez_compressed(f"{a.states}/{name}_finished.npz", vertices=X[1], vertices_web=X[0], normals=N[1], triangles=T1, triangles_web=T0, thickness_m=d3.JACKET_T)

    parts = {k: jf.trims(P1 if k else P0, X[k], N[k], b.dev, bool(k)) for k in (1, 0)}
    for k in (1, 0):  # nothing sewn on may reach skin or inner garments
        p = parts[k].arrays()[0]
        log[f"trims_{'sim' if k else 'web'}_min_mm"] = [round(1000 * float(fi.gaps(p, c.mesh, b.dev)[0].min()), 2) for c, _, _ in below(k)]
    L, d, x0, room, put = jf.layout(P1)
    jf.place_trims(L, d, x0, room, put, parts[1])
    pre = b.presets["jacket"]
    pbr, nm, lining = pre["pbr"], pre["pbr"]["normal_map"], pre["lining"]
    out1, (tp, _, tq, _) = X[1] + N[1] * d3.JACKET_T, parts[1].arrays()
    tt = np.concatenate([tq[:, [0, 1, 2]], tq[:, [0, 2, 3]]])
    mir = lambda v: (v + v[P1["mirror"]]) / 2                                                 # both halves share back and sleeve texture
    top = mir(fi.fold_ao(out1, T1, N[1], b.dev, 0.10, others=[(tp + 0.0, tt)]))
    fold = mir(fi.fold_ao(out1, T1, N[1], b.dev, 0.035))
    n = P1["ids"]
    rgb = lambda f: np.asarray(Image.open(f"{a.gate1}/cutouts/{f}.png").convert("RGB")).astype(np.float32) / 255
    tex, med = jf.textures(P1, L, parts[1], {"front": rgb("jacket_front_shell_delit_2k"), "back": rgb("jacket_back_delit_2k")}, lining, np.maximum(top, 0.45), fold, jf.Surface(P1, X[1], N[1]), pbr["roughness"], b.dev)
    o = f"{a.out}/jacket"
    os.makedirs(f"{o}/textures", exist_ok=True)
    normal = Image.open(f"{a.gate1}/{nm['file']}").convert("RGB")
    half = np.asarray(normal.resize((1024, 1024), Image.BOX)).astype(np.float32) / 255
    flat = np.ones((8, 8, 3), np.float32) * [0.5, 0.5, 1.0]
    im = {"base": (fi.jpeg(tex["base_web"], 95), "image/jpeg"), "orm": (fi.jpeg(tex["orm"], 92), "image/jpeg"), "normal_cloth": (fi.jpeg(half, 92), "image/jpeg"), "normal_lining": (fi.png(flat), "image/png"), "normal_horn": (fi.png(flat), "image/png")}
    look = {**pbr, "materials": {"lining": {"sheen_weight": 0.0, "specular_ior_level": lining["specular_ior_level"]}, "horn": {"sheen_weight": 0.0, "specular_ior_level": 0.5}}}
    web = jf.web_parts(P0, X[0], N[0], L, nm["tile_m"], parts[0])
    fi.write_glb(f"{o}/plain.glb", "ml_jacket", web, im, look)
    with open(f"{o}/textures/base.png", "wb") as f:
        f.write(fi.png(tex["base"], compress_level=2))
    with open(f"{o}/textures/orm.png", "wb") as f:
        f.write(fi.png(tex["orm"], compress_level=2))
    normal.save(f"{o}/textures/normal_cloth.png", compress_level=2)
    uv0, uv1, face = [], [], []
    for m in n:
        for lst, u in ((uv0, jf.uv_px(L, m, P1["flat"][m]) / fi.TEX), (uv1, P1["flat"][m] * [1, -1] / nm["tile_m"])):
            c = gr.corners(u).reshape(-1, 4, 2)
            lst.append((c if P1["sign"][m] > 0 else c[:, ::-1]) * [1, -1] + [0, 1])
        face.append(jf.faced(P1, m, 2).ravel())
    p, _, q, mat = parts[1].arrays()
    u, w = jf.trim_px(L, parts[1]) / fi.TEX, np.concatenate([v for _, v in parts[1].uv]) * [1, -1] / nm["tile_m"]
    np.savez(f"{o}/author.npz", vertices=X[1], quads=P1["quads"], corner_uv=np.concatenate(uv0), corner_uv1=np.concatenate(uv1), faced=np.concatenate(face), trim_vertices=p, trim_quads=q, trim_horn=mat == "horn",
             trim_uv=u[q] * [1, -1] + [0, 1], trim_uv1=w[q] * [1, -1] + [0, 1])
    tee = np.load(f"{a.gate2}/{d3.OUTFITS[a.case][1]}.npz")
    f = tee["flat_front"]
    sel = (f[..., 1] > (-0.40 if a.case == "3b" else -0.56)) & (f[..., 1] < -0.10) & (abs(f[..., 0]) < 0.17)
    gap = {}
    for m, w_ in zip(("tee", "trousers"), below(1)[1:]):                                       # air between the finished layers
        g = fi.gaps(X[1], w_[0].mesh, b.dev)[0]
        g = g[g < 0.06]
        gap[m] = dict(zip(("min", "p50", "p90"), (round(1000 * float(v), 2) for v in np.percentile(g, [0, 50, 90]))))
    r = {"case": a.case, "clearance": log, "finished_gap_mm": gap, "web_triangles": {k: len(v["tri"]) for k, v in web.items()}, "texels_per_mm_web": round(d / 1000, 3), "bytes": {k: len(v) for k, (v, _) in im.items()}, "cloth_srgb_median": med.round(4).tolist(),
         "lettering_xyz": b.worn_below[d3.OUTFITS[a.case][1]]["X"][tee["grid_front"][sel]].mean(0).round(4).tolist(), "export_sec": round(time.time() - t0, 2), "loaded_modules": sorted({m.split(".")[0] for m in sys.modules if not m.startswith("_")})}
    json.dump(r, open(f"{a.out}/export.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in r.items() if k != "loaded_modules"}))


if __name__ == "__main__":
    main()
