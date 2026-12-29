#!/usr/bin/env python3
"""Same weight transfer with the MIT code of the paper's author instead of the GPL-3.0 add-on. CPU only.

  rwt_license_crosscheck.py --garment c_blazer      writes work/<garment>/rwt_crosscheck.json

Uses vendor/RobustSkinWeightsTransferCode/src/utils.py (MIT) with libigl (MPL-2.0) and compares the raw 64-joint weights with
sentfromspacevr/robust-weight-transfer (GPL-3.0) on the same input. One renamed libigl call is mapped and the fixed-value
solve is done with scipy.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.sparse import csc_matrix, diags
from scipy.sparse.linalg import splu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p25  # noqa: E402
from build_dynamic_motion import FRAMES, Motion  # noqa: E402

sys.path.insert(0, "vendor/robust-weight-transfer")
import weighttransfer as gpl  # noqa: E402

sys.path.insert(0, "vendor/RobustSkinWeightsTransferCode/src")
import igl  # noqa: E402
import utils as mit  # noqa: E402

igl.barycentric_coordinates_tri = lambda p, a, b, c: igl.barycentric_coordinates(*(np.ascontiguousarray(x, np.float64) for x in (p, a, b, c)))  # renamed since 2024


def inpaint(V, F, W, ok):
    L = 2 * igl.cotmatrix(V, F)
    M = igl.massmatrix(V, F, igl.MASSMATRIX_TYPE_VORONOI)
    Q = csc_matrix(-L + L @ diags(1 / M.diagonal()) @ L)
    u, b = np.flatnonzero(~ok), np.flatnonzero(ok)
    out = W.copy()
    out[u] = splu(Q[u][:, u].tocsc()).solve(-(Q[u][:, b] @ W[b]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--garment", required=True)
    g = ap.parse_args().garment
    z = np.load(f"{p25.WORK}/{g}/prepared.npz")
    m = Motion()
    q = m.quads[m.ext[m.quads].all(1)]
    tri = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    used, inv = np.unique(tri, return_inverse=True)
    bv, bf = m.v0[used].astype(np.float64), inv.reshape(-1, 3).astype(np.int64)
    comp, f = z["comp"], z["f"]
    idx = np.flatnonzero(comp == 0)
    mp = np.full(len(comp), -1)
    mp[idx] = np.arange(len(idx))
    cv, cf = z["v"][idx].astype(np.float64), mp[f[(comp[f] == 0).all(1)]].astype(np.int64)
    bn, cn, W = p25.vertex_normals(bv, bf), p25.vertex_normals(cv, cf), m.W[used].astype(np.float64)
    dist = 0.05 * np.linalg.norm(np.ptp(cv, axis=0))
    e, _ = p25.edges(cf)
    t0 = time.time()
    ok1, W1 = gpl.find_matches_closest_surface(bv, bf, bn, cv, cn, W, dist ** 2, 30.0, True)
    I1 = gpl.inpaint(cv, cf, W1, ok1, False)
    S1 = gpl.smooth_weights(cv, I1, ok1, e, 10, 0.2, dist)
    t1 = time.time()
    ok2, W2 = mit.find_matches_closest_surface(bv, bf, bn, cv, cf, cn, W, dist ** 2, 30.0)
    I2 = inpaint(cv, cf, W2, ok2)
    S2, _ = mit.smooth(cv, cf, I2, ok2, dist)
    t2 = time.time()
    fix = lambda w: np.clip(w, 0, None) / np.clip(w, 0, None).sum(1, keepdims=True)
    S1, S2 = fix(np.asarray(S1, float)), fix(S2)
    T = np.stack([m.fk(float(k)) for k in range(FRAMES)])
    pose = lambda w, t: np.einsum("nk,kab,nb->na", w, t[:, :3], np.c_[cv, np.ones(len(cv))], optimize=True)
    d = np.concatenate([np.linalg.norm(pose(S1, T[k]) - pose(S2, T[k]), axis=1) for k in (6, 15, 21)]) * 1000
    tv = np.abs(S1 - S2).sum(1) / 2
    pc = lambda x: [round(float(v), 4) for v in np.percentile(x, (50, 95, 100))]
    r = dict(garment=g, matched_differs_pct=round(100 * float((ok1 != ok2).mean()), 3), weight_difference_p50_p95_max=pc(tv), skinned_position_difference_mm_p50_p95_max_F06_F15_F21=pc(d),
             gpl_sec=round(t1 - t0, 2), mit_python_sec=round(t2 - t1, 2))
    with open(f"{p25.WORK}/{g}/rwt_crosscheck.json", "w") as fh:
        json.dump(r, fh, indent=1)
    print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
