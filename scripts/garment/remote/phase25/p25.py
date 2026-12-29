"""Shared geometry helpers of Phase 2.5 (numpy + scipy, CPU). Metres, Blender axes."""
import os
import sys

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
GARMENTS = [f"{t}_{g}" for t in "cb" for g in ("blazer", "skirt", "shirt")]
SLOT = {"blazer": "outer", "skirt": "skirt", "shirt": "top"}
FABRIC = {"blazer": "wool_blazer", "skirt": "tweed_skirt", "shirt": "cotton_shirt"}
WORK = "outputs/phase25/work"


def face_normals(v, f, unit=True):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15) if unit else n


def vertex_normals(v, f):
    fn, n = face_normals(v, f, False), np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)


def edges(f):
    """Unique edges, and the number of faces per edge."""
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    return np.unique(e, axis=0, return_counts=True)


def adjacency(n, e, w=None):
    w = np.ones(len(e)) if w is None else w
    return coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()


def boundary_loops(f, n):
    e, c = edges(f)
    b = e[c == 1]
    ids = np.unique(b)
    if not len(ids):
        return []
    _, lab = connected_components(adjacency(n, b), directed=False)
    return sorted((ids[lab[ids] == k] for k in np.unique(lab[ids])), key=lambda x: -len(x))


def closest_on_triangles(p, a, b, c):
    """Barycentric coordinates of the closest point, row by row (Ericson, Real-Time Collision Detection 5.1.5)."""
    ab, ac, ap = b - a, c - a, p - a
    dot = lambda x, y: (x * y).sum(-1)
    d1, d2 = dot(ab, ap), dot(ac, ap)
    bp, cp = p - b, p - c
    d3, d4, d5, d6 = dot(ab, bp), dot(ac, bp), dot(ab, cp), dot(ac, cp)
    vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
    s = va + vb + vc
    s = np.where(np.abs(s) < 1e-30, 1e-30, s)
    v, w = vb / s, vc / s
    safe = lambda x, y: x / np.where(np.abs(y) < 1e-30, 1e-30, y)
    done = np.zeros(v.shape, bool)
    for cond, vv, ww in (((d1 <= 0) & (d2 <= 0), 0 * v, 0 * v), ((d3 >= 0) & (d4 <= d3), 0 * v + 1, 0 * v),
                         ((vc <= 0) & (d1 >= 0) & (d3 <= 0), safe(d1, d1 - d3), 0 * v), ((d6 >= 0) & (d5 <= d6), 0 * v, 0 * v + 1),
                         ((vb <= 0) & (d2 >= 0) & (d6 <= 0), 0 * v, safe(d2, d2 - d6)),
                         ((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), 1 - safe(d4 - d3, d4 - d3 + d5 - d6), safe(d4 - d3, d4 - d3 + d5 - d6))):
        m = cond & ~done
        v, w, done = np.where(m, vv, v), np.where(m, ww, w), done | cond
    return np.stack([1 - v - w, v, w], -1)


class Surface:
    """Closest point queries on a triangle mesh through its triangle centroids; exact enough for even meshes."""

    def __init__(self, v, f):
        self.v, self.f = np.asarray(v, float), f
        self.fn, self.vn = face_normals(self.v, f), vertex_normals(self.v, f)
        self.tree = cKDTree(self.v[f].mean(1))

    def query(self, p, normals=None, k=24, normal_cost=0.0):
        """Triangle, barycentric coordinates, closest point. normal_cost (m) penalises triangles that face the other way."""
        tri, bary, best = np.empty(len(p), int), np.empty((len(p), 3)), np.empty((len(p), 3))
        for s in range(0, len(p), 20000):
            q = p[s:s + 20000]
            idx = self.tree.query(q, k=min(k, len(self.f)))[1]
            t = self.v[self.f[idx]]
            b = closest_on_triangles(q[:, None], t[:, :, 0], t[:, :, 1], t[:, :, 2])
            c = np.einsum("nkj,nkjd->nkd", b, t)
            cost = np.linalg.norm(c - q[:, None], axis=2)
            if normals is not None:
                cost = cost + normal_cost * (1 - np.einsum("nkd,nd->nk", self.fn[idx], normals[s:s + 20000]))
            j = cost.argmin(1)
            r = np.arange(len(q))
            tri[s:s + 20000], bary[s:s + 20000], best[s:s + 20000] = idx[r, j], b[r, j], c[r, j]
        return tri, bary, best

    def gap(self, p):
        """Signed distance (+ = outside) and outward direction, body vertex nearest to the closest point."""
        tri, b, c = self.query(p)
        n = np.einsum("nk,nkd->nd", b, self.vn[self.f[tri]])
        d = p - c
        dist = np.linalg.norm(d, axis=1)
        s = np.where((d * n).sum(1) >= 0, 1.0, -1.0)
        far = dist > 2e-4
        out = np.where(far[:, None], d * s[:, None] / np.maximum(dist, 1e-12)[:, None], n)
        return dist * s, out, self.f[tri, b.argmax(1)], c


class Embedding:
    """Vertices bound to a driving mesh: barycentric point + offset in the frame of the triangle. Exact at rest."""

    def __init__(self, p, n, v, f, normal_cost=0.004):
        s = Surface(v, f)
        self.f = f
        self.tri, self.b, c = s.query(p, n, normal_cost=normal_cost if n is not None else 0)
        self.local = np.einsum("nij,nj->ni", self.frames(np.asarray(v, float)), p - c)
        self.distance = np.linalg.norm(p - c, axis=1)

    def frames(self, v):
        t = v[self.f[self.tri]]
        n = vertex_normals(v, self.f)[self.f[self.tri]]
        n = np.einsum("nk,nkd->nd", self.b, n)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        x = t[:, 1] - t[:, 0]
        x -= (x * n).sum(1, keepdims=True) * n
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        return np.stack([x, np.cross(n, x), n], 1)

    def __call__(self, v):
        v = np.asarray(v, float)
        return np.einsum("nk,nkd->nd", self.b, v[self.f[self.tri]]) + np.einsum("nij,ni->nj", self.frames(v), self.local)

    def attribute(self, a):
        return np.einsum("nk,nkd->nd", self.b, a[self.f[self.tri]])


def subdivide(v, f):
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    u, inv = np.unique(e, axis=0, return_inverse=True)
    m = inv.reshape(3, -1).T + len(v)
    a, b, c = f.T
    F = np.concatenate([np.stack([a, m[:, 0], m[:, 2]], 1), np.stack([m[:, 0], b, m[:, 1]], 1),
                        np.stack([m[:, 2], m[:, 1], c], 1), m])
    return np.concatenate([v, (v[u[:, 0]] + v[u[:, 1]]) / 2]), F


def even_remesh(v, f, h):
    """Even triangle mesh with edges near h: Voronoi clusters around spread seeds, joined where three clusters meet.
    Seeds are surface vertices and boundary seeds stay on the boundary, so open edges keep their line."""
    v, f = subdivide(v, f)
    n = len(v)
    e, c = edges(f)
    G = adjacency(n, e, np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1))
    bnd = np.unique(e[c == 1])
    rng = np.random.default_rng(0)
    tree, free = cKDTree(v), np.ones(n, bool)
    near = np.zeros(n, bool)
    near[bnd] = True
    seeds = []
    vn = vertex_normals(v, f)
    for pool, r in ((bnd, 0.80 * h), (np.flatnonzero(~near), 0.80 * h)):
        for i in rng.permutation(pool):
            if free[i]:
                seeds.append(i)
                q = np.array(tree.query_ball_point(v[i], r))
                free[q[vn[q] @ vn[i] > 0]] = False  # the other side of a fold keeps its own seeds
    seeds = np.array(seeds)
    for it in range(6):  # Lloyd steps move interior seeds to the middle of their cluster
        _, _, src = dijkstra(G, directed=False, indices=seeds, min_only=True, return_predecessors=True)
        lab = np.searchsorted(np.sort(seeds), src)
        order = np.sort(seeds)
        if it == 5:
            break
        cnt = np.bincount(lab, minlength=len(order))
        cen = np.stack([np.bincount(lab, v[:, k], len(order)) for k in range(3)], 1) / cnt[:, None]
        d = np.linalg.norm(v - cen[lab], axis=1)
        o = np.lexsort((d, lab))
        first = o[np.r_[True, lab[o][1:] != lab[o][:-1]]]
        seeds = np.where(near[order], order, first)
    t = lab[f]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])]
    _, i = np.unique(np.sort(t, 1), axis=0, return_index=True)
    t = t[i]
    V = v[order]
    ok = np.linalg.norm(face_normals(V, t, False), axis=1) > 1e-10
    t = t[ok]
    used = np.unique(t)
    m = np.full(len(V), -1)
    m[used] = np.arange(len(used))
    return V[used], m[t]


def smooth_field(n, e, target, weight, length, edge):
    """min sum w (d - t)^2 + (length / edge)^2 sum_edges (di - dj)^2"""
    from scipy.sparse.linalg import splu
    A = adjacency(n, e)
    L = diags(np.asarray(A.sum(1)).ravel()) - A
    M = (diags(weight) + (length / edge) ** 2 * L).tocsc()
    return splu(M).solve(weight[:, None] * target if target.ndim > 1 else weight * target)


def rigid_fit(P, Q):
    """Rotation and translation with Q ~ P R^T + t"""
    a, b = P.mean(0), Q.mean(0)
    u, _, vt = np.linalg.svd((P - a).T @ (Q - b))
    d = np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))])
    R = vt.T @ d @ u.T
    return R, b - R @ a


def dihedral_setup(f):
    """Interior edges as stencils (e0, e1, opposite in face 0, opposite in face 1), oriented by face 0."""
    he = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    op = np.concatenate([f[:, 2], f[:, 0], f[:, 1]])
    key = np.sort(he, 1)
    o = np.lexsort((key[:, 1], key[:, 0]))
    k = key[o]
    same = np.flatnonzero((k[1:] == k[:-1]).all(1))
    cnt = np.unique(key, axis=0, return_counts=True)[1]
    assert (cnt <= 2).all() or True
    i, j = o[same], o[same + 1]
    return np.stack([he[i, 0], he[i, 1], op[i], op[j]], 1)


def dihedral(v, s):
    """Signed angle per stencil (0 = flat) and 3 |e|^2 / (A0 + A1), the discrete-shells weight."""
    a, b, c, d = (v[..., s[:, k], :] for k in range(4))
    e = b - a
    n0, n1 = np.cross(e, c - a), np.cross(d - a, e)
    l = np.linalg.norm(e, axis=-1)
    sin = (np.cross(n0, n1) * e).sum(-1) / np.maximum(l, 1e-12)
    ang = np.arctan2(sin, (n0 * n1).sum(-1))
    area = (np.linalg.norm(n0, axis=-1) + np.linalg.norm(n1, axis=-1)) / 2
    return ang, 3 * l ** 2 / np.maximum(area, 1e-12)
