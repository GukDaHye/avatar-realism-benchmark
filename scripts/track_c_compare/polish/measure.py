#!/usr/bin/env python3
"""Penetration of the finished files. render-python, CPU.   measure.py tee|outfit   -> outputs/build/measure_<what>.json
Reads the DECODED Draco GLB (what is shipped, moved back onto the mannequin) and, for the outfit, also the complete dense garments, hidden cloth included.
Same definitions as Parts 1-4: clipping() for skin against cloth, inter_layer() for cloth against cloth."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "ml"), os.path.join(HERE, "..", "ml", "phase3")]
import ml_common as mc  # noqa: E402
import verify_ml_metrics as ve  # noqa: E402
import numpy as np  # noqa: E402
from glb import Glb, YUP  # noqa: E402

B = f"{mc.GB}/outputs/build"


def shipped(what):
    g, shift = Glb(f"{B}/{what}_decoded.glb"), np.array(json.load(open(f"{B}/{what}_export.json"))["shift_gltf_m"])
    out = {}
    for n in g.j["nodes"]:
        if "mesh" in n:
            v, t, o = [], [], 0
            for p in g.j["meshes"][n["mesh"]]["primitives"]:
                x = g.read(p["attributes"]["POSITION"])
                v.append(x), t.append(g.read(p["indices"]).reshape(-1, 3).astype(int) + o)
                o += len(x)
            v = np.concatenate(v).astype(float)
            assert np.isfinite(v).all()
            out[n["name"]] = ((v - shift) @ YUP, np.concatenate(t))
    return out


def dense():
    out = {}
    for n, f in (("tee", "top_tucked"), ("trousers", "bottom_over_tucked_top"), ("blazer", "jacket_over_tucked")):
        z = np.load(f"{mc.GB}/outputs/states/{f}_finished.npz")
        x, t, k = z["vertices"], z["triangles"], len(z["vertices"])
        out[n] = (np.r_[x, x + z["normals"] * float(z["thickness_m"])], np.r_[t[:, ::-1], t + k])
    return out


def job(a):
    kind, x, y, rim, push = a
    b = mc.body()
    if kind == "body":
        r = mc.vm.clipping(b, *x)
        return {k: r[k] for k in ("clipping_pct", "penetrating_vertices", "coverage_band_vertices", "max_penetration_mm")}
    if push:                                                                                 # known error: inner cloth moved outwards
        n = np.zeros_like(x[0])
        f = np.cross(x[0][x[1][:, 1]] - x[0][x[1][:, 0]], x[0][x[1][:, 2]] - x[0][x[1][:, 0]])
        for k in range(3):
            np.add.at(n, x[1][:, k], f)
        x = (x[0] + push * n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12), x[1])
    r = ve.inter_layer(b, x, y, rim_allowance=rim, n=60_000 if push else 150_000)
    return {k: r[k] for k in ("penetration_pct", "over_waistband_rim_pct", "covered_samples", "penetrating_samples", "max_depth_mm", "intersecting_triangles", "gap_mm_p1_p50", "penetrating_centre")}


def main():
    what = sys.argv[1]
    jobs, S = {}, {"shipped_glb": shipped(what)}
    if what == "outfit":
        S["complete_dense"] = dense()
    for k, G in S.items():
        for n, g in G.items():
            jobs[f"{k}:skin_vs_{n}"] = ("body", g, None, False, 0)
        if what == "outfit":
            jobs[f"{k}:tee_under_trousers"] = ("pair", G["tee"], G["trousers"], True, 0)
            jobs[f"{k}:tee_under_blazer"], jobs[f"{k}:trousers_under_blazer"] = ("pair", G["tee"], G["blazer"], False, 0), ("pair", G["trousers"], G["blazer"], False, 0)
    first = next(iter(S["shipped_glb"].values()))
    jobs["control:cloth_shrunk_to_93_pct"] = ("body", (first[0] * [0.93, 0.93, 1], first[1]), None, False, 0)
    if what == "outfit":
        jobs["control:tee_pushed_12mm_out_under_blazer"] = ("pair", S["complete_dense"]["tee"], S["complete_dense"]["blazer"], False, 0.012)
    with ProcessPoolExecutor(min(len(jobs), 10)) as ex:
        r = dict(zip(jobs, ex.map(job, jobs.values())))
    r["triangles"] = {n: len(g[1]) for n, g in S["shipped_glb"].items()}
    json.dump(r, open(f"{B}/measure_{what}.json", "w"), indent=1)
    for k, v in r.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()
