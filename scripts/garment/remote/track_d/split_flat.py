#!/usr/bin/env python3
"""Separates the sleeves from the torso while the garment is still flat. CPU, render-python.

  split_flat.py --skin blazer_skin.npz --meta garment_meta.json --garment blazer --out blazer_split.npz
Once the torso is opened, the crease between sleeve and torso is gone and fit_garment.py cannot find it. On the flat mesh a straight crease line
(split_sleeves of the engine) leaves the crease near the hem and webs sleeve and torso together, so the cut is a minimum cut here: the shortest
path through thin places, up to the armpit height. Both sides are closed with a strip that zips the front edge to the back edge.
"""
import argparse
import json
import os
import sys

import bpy  # noqa: F401  first: provides mathutils
import numpy as np
from mathutils import Vector
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "phase1"))
import body_fit as bf  # noqa: E402
import mesh_ops as mo  # noqa: E402


def close_tears(m, skirt):
    """Holes from folds that the model drew through both layers. Hem, neck, waistband and cuffs (the lowest point of a sleeve) stay open."""
    n = 0
    for _ in range(2):
        far = np.abs(m.v[:, 0]) > 0.75 * np.abs(m.v[:, 0]).max()
        ends = [m.v[s][m.v[s][:, 2] < m.v[s][:, 2].min() + 0.03].mean(0) for s in (far & (m.v[:, 0] > 0), far & (m.v[:, 0] < 0))]
        todo = []
        for l in mo.ordered_loops(m):
            q = m.v[l]
            mid, per = q.mean(0), np.linalg.norm(q - np.roll(q, 1, 0), axis=1).sum()
            cuff = per > 0.12 and min(np.linalg.norm(mid - e) for e in ends) < 0.12 and np.abs(mid[0]) > 0.3
            inner = 0.10 < mid[2] < 0.86 and q[:, 2].min() > 0.03 and (skirt or per < 0.7)  # a skirt has no opening there, whatever its size
            if len(l) > 2 and not cuff and (per < 0.10 or inner):
                todo.append(l)
        n += len(todo)
        if todo:
            mo.fill_loops(m, todo)
    return n


def sleeve_faces(m, za, line, tip, pieces):
    """+1 / -1 for the faces of the left / right sleeve below za, by minimum cut."""
    c = m.v[m.f].mean(1)
    n, _ = m.fn()
    low = np.flatnonzero(c[:, 2] < za)
    tree = m.bvh()
    thick = np.full(len(m.f), 0.2)
    near = np.abs(np.abs(c[:, 0]) - line(c[:, 2])) < 0.12
    for i in low[near[low]]:  # distance to the layer behind
        s = -1.0 if n[i, 1] > 0 else 1.0
        h = tree.ray_cast(Vector(c[i] + [0, s * 1e-4, 0]), Vector((0, s, 0)), 0.2)
        thick[i] = h[3] if h[0] is not None else 0.0
    idx = np.full(len(m.f), -1)
    idx[low] = np.arange(len(low))
    e = np.sort(m.f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
    face = np.repeat(np.arange(len(m.f)), 3)
    o = np.lexsort((e[:, 1], e[:, 0]))
    e, face = e[o], face[o]
    same = np.flatnonzero((e[1:] == e[:-1]).all(1))
    a, b, length = face[same], face[same + 1], np.linalg.norm(m.v[e[same][:, 0]] - m.v[e[same][:, 1]], axis=1)
    ok = (idx[a] >= 0) & (idx[b] >= 0)
    a, b, length = a[ok], b[ok], length[ok]
    concave = ((c[b] - c[a]) * n[a]).sum(1) > 1e-5
    t = (thick[a] + thick[b]) / 2
    cap = np.maximum(length * (0.004 + t) * np.where(concave, 0.5, 1.0) * 1e7, 1).astype(np.int32)
    N = len(low)
    x, z, out = c[low, 0], c[low, 2], np.zeros(len(m.f), int)
    top = np.array([np.quantile(np.abs(c[np.abs(c[:, 2] - q) < 0.01][:, 0]), 0.995) for q in np.linspace(0, za, 60)])
    wide = np.interp(z, np.linspace(0, za, 60), top)
    piece = None if pieces is None else pieces[m.f].min(1) + pieces[m.f].max(1)
    for k in (1, -1):
        l = line(z)
        sleeve = (x * k > l + 0.45 * np.maximum(wide - l, 0.02)) & (z > tip)
        torso = (x * k < 0.72 * l) & (z > tip)
        if piece is not None:  # below the gap the mesh pieces are known
            sleeve |= (z < tip - 0.01) & (piece[low] == 2 * k)
            torso |= (z < tip - 0.01) & (piece[low] != 2 * k)
        big = np.int32(2**30)
        s, d = np.flatnonzero(torso), np.flatnonzero(sleeve)
        i = np.r_[idx[a], idx[b], np.full(len(s), N), d]
        j = np.r_[idx[b], idx[a], s, np.full(len(d), N + 1)]
        G = coo_matrix((np.r_[cap, cap, np.full(len(s) + len(d), big)], (i, j)), (N + 2, N + 2)).tocsr()
        R = G - maximum_flow(G, N, N + 1).flow
        R.data = (R.data > 0).astype(np.int8)
        R.eliminate_zeros()
        reach = np.zeros(N + 2, bool)
        reach[breadth_first_order(R, N, return_predecessors=False)] = True
        out[low[~reach[:N]]] = k
    # Connected areas without a seed fall to the side they lie on; tiny islands join their surroundings.
    nb = mo.face_neighbours(m.f)
    area = m.fn()[1]
    lab = mo.components(len(m.f), nb[out[nb[:, 0]] == out[nb[:, 1]]])
    small = np.bincount(lab, area)[lab] < 0.004 * area.sum()
    out[small] = np.where(np.abs(c[small, 0]) > line(c[small, 2]), np.sign(c[small, 0]), 0) * (c[small, 2] < za)
    return out


def tracked_loops(m):
    """ordered_loops drops faces at pinched corners and renumbers the vertices. Returns the loops and the old number of every vertex."""
    kept, pick = [np.arange(len(m.v))], m.pick

    def tracked(keep):
        kept[0] = kept[0][pick(keep)]
    m.pick = tracked
    loops = mo.ordered_loops(m)
    del m.pick
    return loops, kept[0]


def split(m, part, za):
    """Gives torso and sleeves their own vertices below za and zips each side shut. Returns vertex labels, report."""
    v, f = m.v, m.f.copy()
    upper = np.zeros(len(v), bool)
    upper[f[m.v[f].mean(1)[:, 2] >= za].ravel()] = True
    label, new = np.zeros(len(v), int), [v]
    count = len(v)
    for k in (1, -1):
        s = part == k
        used = np.unique(f[s])
        used = used[~upper[used]]
        label[used] = k
        shared = np.intersect1d(used, np.unique(f[~s]))
        to = np.arange(count)
        to = np.r_[np.arange(len(v)), np.zeros(count - len(v), int)]
        to[shared] = count + np.arange(len(shared))
        f[s] = to[f[s]]
        label = np.r_[label, np.full(len(shared), k)]
        label[shared] = 0
        new.append(v[shared])
        count += len(shared)
    m.v, m.f = np.concatenate(new), f
    loops, kept = tracked_loops(m)
    label = label[kept]
    faces, zipped = [], []
    for l in loops:
        a = label[l]
        q = m.v[l]
        if not (a != 0).any() or not (a == 0).any() or q[:, 2].max() < za - 0.05:
            continue
        k = np.sign(a.sum())
        inside = (a == k).astype(int)
        jumps = np.flatnonzero(inside != np.roll(inside, 1))
        zipped.append(len(jumps))
        if len(jumps) != 2:
            continue
        i, j = jumps
        A, B = l[i:j], np.r_[l[j:], l[:i]]
        # The two ends at the armpit are shared, so both strips meet in one underarm edge.
        if label[A[0]] == 0:
            A, B = B, A  # A = sleeve side
        A = np.r_[B[-1], A, B[0]]
        for chain in (A, B):
            p, r = 0, len(chain) - 1
            while r - p > 1:
                d1 = np.linalg.norm(m.v[chain[p + 1]] - m.v[chain[r]])
                d2 = np.linalg.norm(m.v[chain[p]] - m.v[chain[r - 1]])
                if d1 <= d2:
                    faces.append([chain[p], chain[p + 1], chain[r]])
                    p += 1
                else:
                    faces.append([chain[p], chain[r - 1], chain[r]])
                    r -= 1
    if faces:
        m.f = np.concatenate([m.f, np.array(faces)])
        m.mat = np.zeros(len(m.f), int)
    return label, {"cut_loops_jumps": zipped, "zip_faces": len(faces)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("skin", "meta", "garment", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    z = np.load(a.skin)
    lo, hi = z["v"].min(0), z["v"].max(0)
    c, H = np.array([(lo[0] + hi[0]) / 2, np.median(z["v"][:, 1]), lo[2]]), hi[2] - lo[2]
    m = mo.outward(mo.clean(mo.Mesh((z["v"] - c) / H, z["f"])))
    rep, za = {"tears_closed": close_tears(m, a.garment == "skirt")}, 1.0
    label = np.zeros(len(m.v), int)
    if a.garment != "skirt":
        with open(a.meta) as fh:
            half = json.load(fh)["garments"][a.garment]["views"]["front"]["torso_width_below_armpit"] / 2
        za = 0.64
        tip, pieces = bf.pieces_below(m, 1.0, 1.0)
        tip = 0.05 if tip is None else tip
        fit = bf.crease(m.v, tip + 0.02, za, 1.0, half) if tip < za - 0.1 else None
        line = (lambda q: fit[0] + fit[1] * np.asarray(q)) if fit else (lambda q: np.full(np.shape(q), half))
        label, r = split(m, sleeve_faces(m, za, line, tip, pieces), za)
        rep |= {"gap_top": round(float(tip), 3), "seed_line": "crease" if fit else "photo"} | r
        mo.outward(m)
        got = bf.pieces_below(m, 1.0, 1.0)[0]
        rep["separate_after_cut"] = None if got is None else round(float(got), 3)
    # Loose scraps, for example a strip between two hem folds.
    e = m.edges()[0]
    lab = mo.components(len(m.v), e)[m.f[:, 0]]
    area = np.bincount(lab, m.fn()[1])
    n = len(m.f)
    label = label[m.pick(area[lab] > 0.02 * area.sum())]
    rep["scrap_faces_removed"] = n - len(m.f)
    size = np.ptp(m.v, 0).max()  # the same test as mo.clean, but without its weld, which would join the cut
    key = np.unique(np.round(m.v / (size * 1e-5)).astype(np.int64), axis=0, return_inverse=True)[1].ravel()[m.f]
    part = np.sort(key, 1)
    ok = (part[:, 0] != part[:, 1]) & (part[:, 1] != part[:, 2])
    first = np.zeros(len(part), bool)
    first[np.unique(np.c_[part, label[m.f].max(1), label[m.f].min(1)], axis=0, return_index=True)[1]] = True
    rep["repeated_faces_removed"] = int((~(ok & first)).sum())
    label = label[m.pick(ok & first)]
    for _ in range(20):  # flaps: one edge open, another shared by three faces
        u, inv, count = np.unique(np.sort(m.f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1), axis=0, return_inverse=True, return_counts=True)
        k = count[inv.ravel()].reshape(-1, 3)
        flap = (k == 1).any(1) & (k == 3).any(1)
        if not flap.any():
            break
        rep["flap_faces_removed"] = rep.get("flap_faces_removed", 0) + int(flap.sum())
        label = label[m.pick(~flap)]
    loops, kept = tracked_loops(m)
    label, n = label[kept], len(m.v)  # never by position: both sides of the cut lie on the same points
    pin = [l for l in loops if len(l) > 2 and np.linalg.norm(m.v[l] - np.roll(m.v[l], 1, 0), axis=1).sum() < 0.12]
    if pin:  # fans, because a flat triangulation of a crumpled rim repeats existing faces and the engine drops those again
        mid = np.array([m.v[l].mean(0) + [0, 2e-4 * (i + 1), 0] for i, l in enumerate(pin)])  # never two centres on one point: the weld would drop both fans
        m.v = np.concatenate([m.v, mid])
        m.f = np.concatenate([m.f] + [np.c_[l, np.roll(l, -1), np.full(len(l), n + i)] for i, l in enumerate(pin)])
        m.mat = np.zeros(len(m.f), int)
        mo.outward(m)
    rep["pinholes_closed"] = len(pin)
    label = np.r_[label, label[cKDTree(m.v[:n]).query(m.v[n:])[1]]] if len(m.v) > n else label
    np.savez_compressed(a.out, v=m.v * H + c, f=m.f, label=label, za=za)
    rep["rims"] = [(round(p, 3), i_.round(2).tolist()) for i_, p in ((m.v[i].mean(0), p) for i, p in mo.rim_loops(m)) if p > 0.03]
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
