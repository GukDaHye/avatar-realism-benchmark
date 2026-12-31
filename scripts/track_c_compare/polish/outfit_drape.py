#!/usr/bin/env python3
"""The tucked-in outfit settled again, one layer at a time: body > tucked tee > trousers > open blazer. Warp XPBD 64 substeps x 24 iterations.
  outfit_drape.py inner | inner_finish | jacket | jacket_finish       -> outputs/states/{top_tucked,bottom_over_tucked_top,jacket_over_tucked}{,_finished}.npz, outfit_<step>.json"""
import json
import sys
import time

import common as co
import numpy as np
import cloth as cl
import drape as dr
import drape3 as d3
import finish as fi
import grid as gr
import sculpt as sc
import tee_pattern as tp
import trouser_pattern as tr

TEE_BEND, TEE_PRINT = 0.8e-6, 3.0                       # was 1.8e-6 and 8
LEG_BEND, SLEEVE_BEND, BACK_BEND = 0.45, 0.45, 0.6      # factors on the free parts only; waistband, collar, lapel, shoulder and front edges keep their stiffness
tr.SIZE.update(pleats=(0.052, 0.080), length=0.968)     # pleats moved 40 mm inwards, out from under the blazer edge; 15 mm more length breaks above the foot


def soften():
    old = tr.bend_factors

    def legs(P, zones):
        k = old(P, zones)
        for n, a in P["ids"].items():
            if n != "band":
                d = P["depth"][:, None] * np.ones(a.shape)
                f = 1 + (LEG_BEND - 1) * gr.smooth((d - 0.20) / 0.12)
                free = k[a] < 2                                                               # creases, hems, seams stay as they are
                k[a] = np.where(free, f, k[a])
        return k
    tr.bend_factors = legs
    import jacket_pattern as jp
    jold = jp.bend_factors

    def coat(P, zones):
        k = jold(P, zones)
        for sd in ("left", "right"):
            for n, f in ((f"sleeve_{sd}", SLEEVE_BEND), (f"back_{sd}", BACK_BEND)):
                a = P["ids"][n]
                k[a] = np.where(k[a] < 1.5, f, k[a])
        return k
    jp.bend_factors = coat


def bench():
    soften()
    b = dr.Bench(co.GATE1)
    b.out, b.resume = co.STATES, False
    t = b.presets["top"]["xpbd"]
    t["bend"], t["zones_bending_factor"]["print_static"] = TEE_BEND, TEE_PRINT
    return b


def finished(b, P, T, name, X, thick):
    np.savez_compressed(f"{co.STATES}/{name}_finished.npz", vertices=X, normals=gr.vertex_normals(X, T), triangles=T, thickness_m=thick)


def inner():
    t0 = time.time()
    b = bench()
    b.run(["2b"], co.STATES)
    json.dump({"settle_sec": b.clock, "states": b.log}, open(f"{co.STATES}/outfit_inner_settle.json", "w"), indent=1)
    inner_finish(t0, b)


def inner_finish(t0=None, b=None):
    """Relief and clearance on the saved solver states; nothing is settled again."""
    t0, b = t0 or time.time(), b or bench()
    log = json.load(open(f"{co.STATES}/outfit_inner_settle.json"))
    f, k = b.meta["top"]["front"], b.meta["top"]["back"]
    Pt = tp.build(2, f["hem_width"] / f["chest_width"], k["chest_width"] / f["chest_width"])
    Pb = tr.build(2)
    Tt, Tb = gr.constraints(Pt)[3], gr.constraints(Pb)[3]
    skin, vn = b.body("bottom"), gr.vertex_normals
    top = np.load(f"{co.STATES}/top_tucked.npz")["vertices"]
    top, log["tee_from_skin"] = fi.clear(top, Tt, [(skin, dr.MIN_SKIN, None)], b.dev, k=3, normals=vn(top, Tt), thick=dr.TEE_T)
    low = np.load(f"{co.STATES}/bottom_over_tucked_top.npz")["vertices"]
    h = sc.trousers(Pb)
    low = sc.apply(low, vn(low, Tb), h, Tb, vn)
    face = cl.Collider(*gr.solid(top + vn(top, Tt) * dr.TEE_T, Tt), b.dev, 0.0)
    low, log["trousers_from_skin_and_tee"] = fi.clear(low, Tb, [(skin, 0.0032, None), (face, 0.0012, None)], b.dev, k=3, normals=vn(low, Tb), thick=dr.BOTTOM_T)
    hh = np.broadcast_to(dr.BOTTOM_T + fi.trim_height(Pb), len(low))
    band = cl.Collider(*gr.shell(low, vn(low, Tb), hh, Tb), b.dev, 0.0)
    top, log["tee_from_waistband"] = fi.clear(top, Tt, [(band, 0.0008, None), (skin, dr.MIN_SKIN, None)], b.dev, k=4, normals=vn(top, Tt), thick=dr.TEE_T)
    finished(b, Pt, Tt, "top_tucked", top, dr.TEE_T), finished(b, Pb, Tb, "bottom_over_tucked_top", low, dr.BOTTOM_T)
    log["relief_mm_min_max"] = [round(1000 * float(v), 2) for v in (h.min(), h.max())]
    log["sec"] = round(time.time() - t0, 1)
    json.dump(log, open(f"{co.STATES}/outfit_inner.json", "w"), indent=1)
    print(json.dumps(log))


def jacket_bench():
    """The blazer keeps the rest form of Part 4, built around BOTH frozen outfits of that benchmark (states_p4); it is settled over, and cleared against, the new layers."""
    b, both = d3.Bench3(co.GATE1, f"{co.GB}/outputs/states_p4"), d3.OUTFITS
    form = b.form()
    b.form = lambda: form
    d3.OUTFITS = {"3b": both["3b"]}
    b.worn_below = d3.Bench3(co.GATE1, co.STATES).worn_below
    d3.OUTFITS = both
    return b


def jacket():
    t0 = time.time()
    soften()
    b = jacket_bench()
    b.frames = d3.FRAMES
    b.run3(["3b"], co.STATES)
    json.dump({"settle_sec": b.clock, "states": b.log}, open(f"{co.STATES}/outfit_jacket_settle.json", "w"), indent=1)
    jacket_finish(t0, b)


def jacket_finish(t0=None, b=None):
    soften() if b is None else None
    t0, b = t0 or time.time(), b or jacket_bench()
    log = json.load(open(f"{co.STATES}/outfit_jacket_settle.json"))
    import jacket_pattern as jp
    P = jp.build(b.form(), b.lm["joints"], 2)
    T, vn = gr.constraints(P)[3], gr.vertex_normals
    X = np.load(f"{co.STATES}/jacket_over_tucked.npz")["vertices"]
    h = sc.blazer(P)
    X = sc.even_border(P, sc.apply(X, vn(X, T), h, T, vn))
    layers = [(b.body("bottom"), 0.0036, None)] + [(cl.Collider(*gr.solid(w["out"], w["tri"]), b.dev, 0.0), 0.0016, None) for w in (b.worn_below[n] for n in d3.OUTFITS["3b"][1:])]
    X, log["clearance"] = fi.clear(X, T, layers, b.dev, k=3, normals=vn(X, T), thick=d3.JACKET_T)
    finished(b, P, T, "jacket_over_tucked", X, d3.JACKET_T)
    log["relief_mm_min_max"] = [round(1000 * float(v), 2) for v in (h.min(), h.max())]
    log["sec"] = round(time.time() - t0, 1)
    json.dump(log, open(f"{co.STATES}/outfit_jacket.json", "w"), indent=1)
    print(json.dumps(log))


if __name__ == "__main__":
    for step in sys.argv[1:]:
        {"inner": inner, "inner_finish": inner_finish, "jacket": jacket, "jacket_finish": jacket_finish}[step]()
