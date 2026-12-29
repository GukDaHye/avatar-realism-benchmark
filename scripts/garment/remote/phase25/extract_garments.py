#!/usr/bin/env python3
"""Read the six Mode 2 garments of Tracks B and C into plain arrays. CPU only, render-python.

  extract_garments.py --out outputs/phase25/work

<track>_<garment>/source.npz
  v, f        vertices and triangles of the fitted .blend (single layer; thickness is a modifier), base body
  comp        connected component per vertex (0 = the largest = the cloth, others = buttons, flaps, collar parts)
  sv, sf      simulation mesh of the cloth: Track C uses the cloth as it is, Track B a decimated copy (about 15k vertices)
"""
import argparse
import os

import bpy
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

GB = "/home/higgs/garment-bench"
GARMENTS = ("blazer", "skirt", "shirt")


def source_blend(track, g):
    d = f"{GB}/worktrees/garment-track-{track}/outputs/track_{track}/mode2/{g}"
    return f"{d}/conversion/{g}_mode2.blend" if track == "c" else f"{d}/{g}.blend"


def arrays(me):
    v = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", v)
    me.calc_loop_triangles()
    f = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", f)
    return v.reshape(-1, 3), f.reshape(-1, 3)


def components(n, f):
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]]])
    _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
    order = np.argsort(-np.bincount(lab))
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return rank[lab]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sim-vertices", type=int, default=15000)
    a = ap.parse_args()
    for t in "cb":
        for g in GARMENTS:
            bpy.ops.wm.open_mainfile(filepath=source_blend(t, g), load_ui=False, use_scripts=False)
            ob = next(o for o in bpy.data.objects if o.type == "MESH")
            assert np.allclose(np.array(ob.matrix_world), np.eye(4)), "object transform is not identity"
            v, f = arrays(ob.data)
            comp = components(len(v), f)
            keep = np.flatnonzero(comp == 0)
            idx = np.full(len(v), -1)
            idx[keep] = np.arange(len(keep))
            sv, sf = v[keep], idx[f[(comp[f] == 0).all(1)]]
            if len(sv) > a.sim_vertices * 1.6:
                me = bpy.data.meshes.new("sim")
                me.from_pydata(sv.tolist(), [], sf.tolist())
                o = bpy.data.objects.new("sim", me)
                bpy.context.scene.collection.objects.link(o)
                m = o.modifiers.new("d", "DECIMATE")
                m.ratio, m.use_collapse_triangulate = a.sim_vertices / len(sv), True
                ev = o.evaluated_get(bpy.context.evaluated_depsgraph_get())
                sv, sf = arrays(ev.to_mesh())
            d = os.path.join(a.out, f"{t}_{g}")
            os.makedirs(d, exist_ok=True)
            np.savez(os.path.join(d, "source.npz"), v=v, f=f, comp=comp, sv=sv, sf=sf)
            e = np.linalg.norm(sv[sf] - sv[np.roll(sf, 1, 1)], axis=2) * 1000
            print(f"[extract] {t}_{g} display {len(v)} v / {len(f)} t, {comp.max() + 1} parts; sim {len(sv)} v / {len(sf)} t, "
                  f"edge mm p1 {np.percentile(e, 1):.1f} p50 {np.median(e):.1f} max {e.max():.1f}", flush=True)


if __name__ == "__main__":
    main()
