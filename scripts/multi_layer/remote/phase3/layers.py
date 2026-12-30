"""The garments of Phase 3 as one common form ("bundle"), read from the finished Gate 2 / Gate 3 files. numpy / scipy only, read only.

A bundle has a simulation grid (level 1) and a web grid (level 0, every second row and column), both the INNER face of the cloth, and the
sewn-on pieces (lapels, collar, flaps, buttons, belt loops) as extra points that ride on the grid. Web render vertices are references
into the control points [web grid, web trims]: (point, kind, neighbour), kind 0 outer face, 1 inner face, 2 / 3 rim, 4 trim point.
"""
import os
import sys

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..")]
import ml_guard  # noqa: E402
import glb as gl  # noqa: E402

GB = ml_guard.GB
OUT = f"{GB}/outputs/phase3"
WORK = f"{OUT}/work"
G2, G3 = f"{GB}/outputs/gate2", f"{GB}/outputs/gate3"
OUTER, INNER, RIM_OUTER, RIM_INNER, TRIM = range(5)
THICK = {"top": 0.0014, "bottom": 0.0018, "jacket": 0.0024}
# name: (layer, finished state, raw state, folder with plain.glb and author.npz, file names in states/)
SOURCES = {"top": ("top", f"{G2}/states/top_tucked", f"{G2}/case2b_tucked_in/top", f"{G3}/states/case3b_top"),
           "bottom": ("bottom", f"{G2}/states/bottom_over_tucked_top", f"{G2}/case2b_tucked_in/bottom", f"{G3}/states/case3b_bottom"),
           "jacket": ("jacket", f"{G3}/states/jacket_over_tucked", f"{G3}/gate3_3layer_tucked_in/jacket", f"{G3}/states/case3b_jacket"),
           "top_untucked": ("top", f"{G2}/states/top_untucked", f"{G2}/case2a_untucked/top", f"{G3}/states/case3a_top")}
OUTFIT = ("top", "bottom", "jacket")                                                        # Case 3B, wearing order


def normals(X, T):
    n, f = np.zeros_like(X), np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])
    for k in range(3):
        for c in range(3):
            n[:, c] += np.bincount(T[:, k], f[:, c], len(X))
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)


def neighbour_mean(T, n):
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    e = np.unique(np.r_[e, e[:, ::-1]], axis=0)
    c = np.maximum(np.bincount(e[:, 0], minlength=n), 1)
    return csr_matrix((1 / c[e[:, 0]], (e[:, 0], e[:, 1])), (n, n))


def lift(grids, half, n1, n0):
    """Sparse (n1 x n0): value on the simulation grid from the web grid, bilinear per piece, averaged where pieces share a seam."""
    I, J, V = [], [], []
    for m, a in grids.items():
        b = half[m]
        r, c = np.indices(a.shape)
        for dr, dc in ((0, 0), (0, 1), (1, 0), (1, 1)):
            w = np.where(r % 2, 0.5, 1.0 - dr) * np.where(c % 2, 0.5, 1.0 - dc)
            q = w > 0
            I.append(a[q]), J.append(b[np.minimum((r // 2 + dr), b.shape[0] - 1)[q], np.minimum((c // 2 + dc), b.shape[1] - 1)[q]]), V.append(w[q])
    M = coo_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (n1, n0)).tocsr()
    s = np.asarray(M.sum(1)).ravel()
    assert (s > 0).all()
    return csr_matrix((1 / s, (np.arange(n1), np.arange(n1))), (n1, n1)) @ M


class Layer:
    def __init__(self, name):
        self.name = name
        self.layer, state, self.dir, self.files = SOURCES[name]
        z, raw = np.load(f"{state}_finished.npz"), np.load(f"{state}.npz")
        self.h = THICK[self.layer]
        assert abs(float(z["thickness_m"]) - self.h) < 1e-9
        self.X1, self.T1, self.X0, self.T0 = z["vertices"].astype(float), z["triangles"].astype(int), z["vertices_web"].astype(float), z["triangles_web"].astype(int)
        self.raw = raw
        self.pieces = [k[5:] for k in raw.files if k.startswith("grid_")]
        self.g1 = {k: raw[f"grid_{k}"] for k in self.pieces}
        self.flat = {k: raw[f"flat_{k}"] for k in self.pieces}
        # Web numbering: found from the positions, then proved by the triangles (every web triangle must lie on neighbouring grid cells).
        half1 = {k: a[::2, ::2] for k, a in self.g1.items()}
        self.sub, self.g0 = self.web_numbering(half1)
        self.U = lift(self.g1, self.g0, len(self.X1), len(self.X0))

    def web_numbering(self, half1):
        """Dense vertex behind every web vertex. The web grid was numbered by the pattern code of its phase, so it is rebuilt from there."""
        f = f"{WORK}/numbering_{self.name}.npz"
        z = np.load(f)
        g0 = {k: z[k] for k in self.pieces}
        sub = np.empty(len(self.X0), int)
        for k in self.pieces:
            sub[g0[k]] = half1[k]
        d = np.linalg.norm(self.X1[sub] - self.X0, axis=1)
        assert np.percentile(d, 99) < 0.004 and d.max() < 0.02, (self.name, float(d.max()))
        return sub, g0

    # --- web file
    def web(self):
        """GLB before Draco, and its render vertices as references. Fills ctrl (rest control points), ref, prim sizes."""
        g = gl.Glb(f"{self.dir}/plain.glb")
        N0 = normals(self.X0, self.T0)
        cand = np.concatenate([self.X0 + self.h * N0, self.X0])
        tree, n0 = cKDTree(cand), len(self.X0)
        nb = [[] for _ in range(n0)]
        for a, b, c in self.T0.tolist():
            nb[a] += [b, c]
            nb[b] += [a, c]
            nb[c] += [a, b]
        refs, tp, tn, tt = [], [], [], []
        off, worst = n0, 0.0
        for p in g.j["meshes"][0]["primitives"]:
            pos, nrm, tri = (g.read(p["attributes"]["POSITION"]) @ gl.YUP).astype(float), (g.read(p["attributes"]["NORMAL"]) @ gl.YUP).astype(float), g.read(p["indices"]).reshape(-1, 3).astype(int)
            ref = np.zeros((len(pos), 3), int)
            d, i = tree.query(pos)
            hit = d < 2e-6
            v, outer = i % n0, i < n0
            cosn = (nrm * N0[v]).sum(1)
            kind = np.full(len(pos), TRIM)
            kind[hit & outer & (cosn > 0.9999)] = OUTER
            kind[hit & ~outer & (cosn < -0.9999)] = INNER
            for k in np.flatnonzero(hit & (kind == TRIM)):                                    # a rim: its normal points away from a grid neighbour, or is a rounded outward direction
                q = np.array(nb[v[k]])
                e = self.X0[v[k]] - self.X0[q]
                c = e @ nrm[k] / np.linalg.norm(e, axis=1)
                if hit[k]:
                    kind[k], ref[k, 2] = RIM_OUTER if outer[k] else RIM_INNER, q[c.argmax()]
            grid = kind != TRIM
            worst = max(worst, float(d[grid].max(initial=0.0)))
            ref[grid, 0], ref[:, 1] = v[grid], kind
            own = np.flatnonzero(~grid)
            new = np.full(len(pos), -1)
            new[own] = off + np.arange(len(own))
            ref[own, 0] = new[own]
            off += len(own)
            tp.append(pos[own]), tn.append(nrm[own])
            t = new[tri]
            mixed = tri[(t >= 0).any(1) & ~(t >= 0).all(1)]
            assert not len(mixed), (self.name, "a triangle mixes grid and trim points", pos[mixed[0]], d[mixed[0]])
            tt.append(t[(t >= 0).all(1)])
            refs.append(ref)
        self.glb, self.refs, self.n0 = g, refs, n0
        self.trim0, self.trim_n0, self.trim_t0 = np.concatenate(tp), np.concatenate(tn), np.concatenate(tt) - n0
        self.tris = [g.read(p["indices"]).reshape(-1, 3).astype(int) for p in g.j["meshes"][0]["primitives"]]
        self.ref_error_mm = 1000 * worst
        return self

    def dense_trims(self):
        z = np.load(f"{self.dir}/author.npz")
        return (z["trim_vertices"].astype(float), z["trim_quads"].astype(int)) if "trim_vertices" in z.files else (np.zeros((0, 3)), np.zeros((0, 4), int))

    def render_vertices(self, X, trim):
        """All render vertices of the web file at grid shape X and trim points, as the browser computes them. Order: primitives as in the file."""
        N = normals(X, self.T0)
        C = np.concatenate([X, trim])
        out = []
        for r in self.refs:
            v, k = r[:, 0], r[:, 1]
            p = C[v].copy()
            o = (k == OUTER) | (k == RIM_OUTER)
            p[o] += self.h * N[v[o]]
            out.append(p)
        return np.concatenate(out)

    def render_triangles(self):
        o, out = 0, []
        for r, t in zip(self.refs, self.tris):
            out.append(t + o)
            o += len(r)
        return np.concatenate(out)


# --- sewn-on pieces ---------------------------------------------------------------------------------------------------
def groups(p, tri):
    """Connected pieces; points at the same place count as connected."""
    _, same = np.unique(np.round(p, 5), axis=0, return_inverse=True)
    same = same.ravel()
    n = same.max() + 1
    e = same[np.concatenate([tri[:, [k, (k + 1) % tri.shape[1]]] for k in range(tri.shape[1])])]
    return connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)), directed=False)[1][same]


class Ride:
    """Trim points on a moving grid: blend of the rigid motions of the nearest cloth. Small pieces (buttons, belt loops) stay rigid."""

    def __init__(self, X, T, h, p, tri, near=0.007, k=16, rigid=0.05):
        self.X, self.T, self.p = X, T, p
        self.empty = not len(p)
        if self.empty:
            return
        N = normals(X, T)
        q = p.copy()
        lab = groups(p, tri)
        for g in range(lab.max() + 1):
            s = lab == g
            if np.ptp(p[s], axis=0).max() < rigid:
                q[s] = p[s].mean(0)
        d, i = cKDTree(X + h * N).query(q, k=k)
        w = np.exp(-0.5 * ((d - d[:, :1]) / near) ** 2)
        self.i, self.w = i, w / w.sum(1, keepdims=True)
        self.A = neighbour_mean(T, len(X))
        self.F0 = self.frames(X)
        self.local = np.einsum("nkba,nkb->nka", self.F0[self.i], p[:, None] - X[self.i])

    def frames(self, X):
        """Rotation per vertex: smoothed normal, tangent from a fixed mesh direction."""
        n = normals(X, self.T)
        for _ in range(3):
            n = 0.4 * n + 0.6 * (self.A @ n)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        if not hasattr(self, "tan"):                                                          # neighbour differences, weighted by how far they lie along one direction at rest
            a = np.where(np.abs(n[:, 2:]) < 0.8, [[0, 0, 1.0]], [[1.0, 0, 0]])
            a = a - (a * n).sum(1, keepdims=True) * n
            a /= np.linalg.norm(a, axis=1, keepdims=True)
            A = self.A.tocoo()
            self.tan = csr_matrix((((X[A.col] - X[A.row]) * a[A.row]).sum(1), (A.row, A.col)), A.shape)
            self.sum = np.asarray(self.tan.sum(1))
        t = self.tan @ X - self.sum * X
        for _ in range(3):
            t = 0.4 * t + 0.6 * (self.A @ t)
        t -= (t * n).sum(1, keepdims=True) * n
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        return np.stack([t, np.cross(n, t), n], 2)

    def at(self, X):
        if self.empty:
            return self.p.copy()
        F = self.frames(X)
        return np.einsum("nk,nka->na", self.w, X[self.i] + np.einsum("nkab,nkb->nka", F[self.i], self.local))

    def blend(self, W):
        """Values of the grid at the trim points."""
        return np.einsum("nk,nkj->nj", self.w, W[self.i]) if not self.empty else np.zeros((0, W.shape[1]))
