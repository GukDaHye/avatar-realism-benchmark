#!/usr/bin/env python3
"""Overfit rest shapes: anchors at 3-5 mm, everything else keeps or gains ease. Never moves loose cloth towards the skin. CPU only.

  prepare_overfit_garments.py [--only c_blazer,...]

Input work/<garment>/source.npz (Mode 2 .blend, untouched). Output work/<garment>/prepared.npz:
  v, f, comp           display mesh with ease (same order and UVs as the .blend)
  anchor, ease         vertex masks (display); inner = first cloth layer above the skin
  sv, sf, s_anchor     even simulation mesh of the main cloth, its pinned vertices, s_layer pairs (stacked layers)
Ease is a displacement along the smoothed outward direction: the solve spreads it over about 5 cm, so photo-driven
wrinkles of the source mesh are kept.
"""
import argparse
import json
import os

import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

import p25
from build_dynamic_motion import Motion

ANCHOR_MM = 4.0
# target gap in mm: (chest, waist, hip, sleeve)
EASE = {"blazer": (15, 24, 20, 16), "shirt": (12, 20, 17, 14)}
SKIRT_EASE = {"c": (9, 24), "b": (9, 32)}  # added room at hip and hem: the hem must reach about 1.2 m (C, mid calf) / 1.0 m (B, knee) for a 22 degree stride
SIM_EDGE = 0.0085
ARMS = ("arm", "elbow", "hand")


def first_layer(v, f, comp, surf, gap, close):
    """True for vertices with no other cloth between them and the skin."""
    s = p25.Surface(v, f)
    inner = comp == 0
    hit = np.zeros(len(v), bool)
    vn = s.vn
    for t in (0.35, 0.6, 0.85):  # sample points on the way to the skin; cloth closer than 1.2 mm there is another layer
        p = v + (close - v) * t
        _, _, c = s.query(p, k=12)
        d = np.linalg.norm(c - p, axis=1)
        hit |= (d < 0.0012) & (np.linalg.norm(p - v, axis=1) > 0.0022)
    return inner & ~hit


def seam_pairs(v, f, loops, limit=0.004, apart=0.08):
    """Open edges that meet without being joined (front and back panel at the side seam): each vertex with its partner."""
    if not loops:
        return np.zeros((0, 2), int)
    b = np.concatenate(loops)
    e, _ = p25.edges(f)
    A = p25.adjacency(len(v), e, np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1))
    along = dijkstra(A, indices=b, limit=apart)[:, b]
    q = np.linalg.norm(v[b][:, None] - v[b][None], axis=2)
    q[np.isfinite(along)] = 1.0
    ok = q.min(1) < limit
    return np.unique(np.sort(np.stack([b[ok], b[q.argmin(1)[ok]]], 1), 1), axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    a = ap.parse_args()
    m = Motion()
    q = m.quads[m.ext[m.quads].all(1)]
    body = p25.Surface(m.v0, np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]))
    jn = np.array(m.names)[m.dom]
    is_arm = np.array([any(x.endswith(k) or "_hand_" in x for k in ARMS) for x in jn])
    # ridge of the shoulder: y of the highest skin point per |x|
    top = body.v[np.unique(body.f)]
    xs = np.linspace(0.05, 0.17, 25)
    ridge = np.array([top[(np.abs(np.abs(top[:, 0]) - x) < 0.006) & (top[:, 2] > 1.15)][:, 1:][np.argmax(top[(np.abs(np.abs(top[:, 0]) - x) < 0.006) & (top[:, 2] > 1.15)][:, 2])] for x in xs])
    for name in (a.only.split(",") if a.only else p25.GARMENTS):
        g, d = name[2:], f"{p25.WORK}/{name}"
        z = np.load(f"{d}/source.npz")
        v0, f, comp = z["v"], z["f"], z["comp"]
        n = len(v0)
        gap, out, bv, close = body.gap(v0)
        inner = first_layer(v0, f, comp, body, gap, close)
        loops = p25.boundary_loops(f[(comp[f] == 0).all(1)], n)
        if g == "skirt":
            ztop = v0[:, 2].max()
            anchor = v0[:, 2] > ztop - 0.032
            hip_z, sk = 0.80, SKIRT_EASE[name[0]]
            zz = np.clip((hip_z - v0[:, 2]) / (hip_z - v0[:, 2].min()), 0, 1)
            up = np.clip((v0[:, 2] - hip_z) / (ztop - 0.04 - hip_z), 0, 1)
            target_add = np.where(v0[:, 2] < hip_z, sk[0] + (sk[1] - sk[0]) * zz, sk[0] * (1 - up ** 2)) / 1000
            t = target_add
        else:
            x = np.abs(v0[:, 0])
            ry = np.interp(x, xs, ridge[:, 0])
            on_top = (x > 0.05) & (x < 0.165) & (np.abs(close[:, 1] - ry) < (0.022 if g == "blazer" else 0.020)) & (out[:, 2] > 0.45) & ~is_arm[bv]
            neck = (close[:, 2] > 1.345) & (np.abs(v0[:, 0]) < 0.10)
            if g == "blazer":
                neck &= close[:, 1] > 0.0
            else:
                ring = [l for l in loops if v0[l, 2].mean() > 1.25 and np.abs(v0[l, 0].mean()) < 0.03]
                if ring:
                    neck |= cKDTree(v0[np.concatenate(ring)]).query(v0)[0] < 0.010
            anchor = (on_top | neck) & (gap < 0.030)
            c, w, h, s = EASE[g]
            zl = v0[:, 2]
            tors = np.interp(zl, [0.80, 0.95, 1.05, 1.17, 1.24], [h, h, w, c, c])
            want = np.where(is_arm[bv], s, tors) / 1000
            t = np.maximum(want - gap, 0.0)
        anchor &= inner
        t = np.where(anchor, ANCHOR_MM / 1000 - gap, t)
        # solve on the first layer; other layers and parts move with the first-layer cloth beneath them
        e, _ = p25.edges(f)
        edge = float(np.median(np.linalg.norm(v0[e[:, 0]] - v0[e[:, 1]], axis=1)))
        wgt = np.where(anchor, 400.0, np.where(inner, 1.0, 1e-4))
        far = np.flatnonzero(~inner)
        near = cKDTree(v0[inner]).query(v0[far], k=4)[1]
        links = np.stack([np.repeat(far, 4), np.flatnonzero(inner)[near].ravel()], 1)
        # both edges of a side seam get the same ease, otherwise the seam opens; a skirt vent stays free
        seam = seam_pairs(v0, f[(comp[f] == 0).all(1)], loops) if g != "skirt" else np.zeros((0, 2), int)
        E = np.concatenate([e, np.repeat(links, 6, axis=0), np.repeat(seam, 200, axis=0)])
        disp = p25.smooth_field(n, E, t, wgt, 0.035 if g != "skirt" else 0.02, edge)
        direction = p25.smooth_field(n, E, out, np.where(inner, 1.0, 1e-4), 0.04, edge)
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        v = v0 + direction * disp[:, None]
        # loose cloth is never closer to the skin than before (4 cm transition around the anchors excepted)
        for _ in range(4):
            g1, o1, *_ = body.gap(v)
            need = np.where(anchor, 0.0032, 0.0040) - g1
            if (need <= 0).all():
                break
            v += o1 * np.maximum(need, 0)[:, None]
        g1, _, _, _ = body.gap(v)
        ease = inner & ~anchor & (cKDTree(v0[anchor]).query(v0)[0] > 0.04)
        # simulation mesh of the main cloth
        idx = np.flatnonzero(comp == 0)
        back = np.full(n, -1)
        back[idx] = np.arange(len(idx))
        sv, sf = v[idx], back[f[(comp[f] == 0).all(1)]]
        if name[0] == "b":
            sv, sf = p25.even_remesh(sv, sf, SIM_EDGE)
        near_i = cKDTree(v).query(sv)[1]
        s_anchor = anchor[near_i]
        # layer pairs: cloth lying on cloth (lapel, collar, facing), geodesically far apart
        se, cnt = p25.edges(sf)
        A = p25.adjacency(len(sv), se)
        ring = A
        for _ in range(3):
            ring = ring + ring @ A
        pairs = cKDTree(sv).query_pairs(0.0085, output_type="ndarray")
        mask = np.asarray(ring[pairs[:, 0], pairs[:, 1]]).ravel() == 0
        pairs = pairs[mask]
        L = np.linalg.norm(sv[se[:, 0]] - sv[se[:, 1]], axis=1) * 1000
        np.savez(f"{d}/prepared.npz", v=v, f=f, comp=comp, v0=v0, anchor=anchor, ease=ease, inner=inner, sv=sv, sf=sf, s_anchor=s_anchor, s_layer=pairs)
        pc = lambda x, k: [round(float(np.percentile(x * 1000, p)), 2) for p in k]
        girth = lambda V, z0: None
        far_ = lambda V: pc(np.linalg.norm(V[seam[:, 0]] - V[seam[:, 1]], axis=1), (50, 100)) if len(seam) else None
        rep = {"garment": name, "seam_pairs": len(seam), "seam_gap_mm_p50_max_source_prepared": [far_(v0), far_(v)], "anchor_vertices": int(anchor.sum()), "ease_vertices": int(ease.sum()),
               "source_gap_mm": {"anchor_p5_p50_p95": pc(gap[anchor], (5, 50, 95)), "ease_p25_p50_p75": pc(gap[ease], (25, 50, 75))},
               "prepared_gap_mm": {"anchor_p5_p50_p95": pc(g1[anchor], (5, 50, 95)), "ease_p25_p50_p75": pc(g1[ease], (25, 50, 75)), "min": round(float(g1.min() * 1000), 2)},
               "sim_mesh": {"vertices": len(sv), "triangles": len(sf), "edge_mm_p1_p50_max": [round(float(x), 2) for x in (np.percentile(L, 1), np.median(L), L.max())],
                            "nonmanifold_edges": int((cnt > 2).sum()), "boundary_edges": int((cnt == 1).sum()), "pinned": int(s_anchor.sum()), "layer_pairs": len(pairs)}}
        if g == "skirt":
            from scipy.spatial import ConvexHull
            for lab, zz0 in (("hip_0.78", 0.78), ("knee_0.47", 0.47), ("hem", v0[:, 2].min() + 0.02)):
                rep.setdefault("girth_m_source_prepared", {})[lab] = [round(float(ConvexHull(V[np.abs(V[:, 2] - zz0) < 0.006][:, :2]).area), 3) for V in (v0, v)]
        with open(f"{d}/prepare_report.json", "w") as fh:
            json.dump(rep, fh, indent=1)
        print(json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
