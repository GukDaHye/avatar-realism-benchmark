"""GNM-native garment templates: quad grid panels lofted around the mannequin and sized by the photo.

A garment is a list of Panels. A panel is a rows x cols grid of 3D points with photo coordinates at every point, so one grid carries the
geometry, the UV island and the photo projection. Torso halves run side seam/armhole -> centre and hem -> shoulder/neck; a sleeve is one
grid from armhole to cuff. Halves and sleeves share seam points and become one cloth; collar, lapels, flaps and buttons lie on top.
"""
import json
import os
import sys

import bpy  # noqa: F401  first: provides mathutils
import cv2
import numpy as np
from mathutils import Vector
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import ConvexHull

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "phase1"), os.path.join(HERE, "..")]
import body_fit as bf  # noqa: E402
from landmarks import BACK_DEFAULTS, LANDMARKS  # noqa: E402

SLOT = {"blazer": "outer", "skirt": "skirt", "shirt": "top"}
# ease: smallest and largest distance of the cloth from the skin's hull (m); drop: how fast cloth may fall inwards below a wide section
CFG = {
    "blazer": dict(ease=(0.0125, 0.024), drop=0.30, shoulder=0.171, pad=0.010, sleeve=(0.011, 0.019), over=0.0035),
    "shirt": dict(ease=(0.013, 0.030), drop=0.13, shoulder=0.176, pad=0.0055, sleeve=(0.010, 0.022), over=0.0022),
    "skirt": dict(ease=(0.0048, 0.020), drop=0.05),
}
step = bf.step


class Panel:
    """X (r,c,3) metres, photo {view: (r,c,2)} pixels, weight {view: (r,c)}; metric (r,c,2) cloth coordinates in metres."""

    def __init__(self, name, X, photo, main=False, ref=None, **kw):
        self.name, self.X, self.photo, self.main, self.ref = name, np.asarray(X, float), photo, main, ref
        self.info = kw

    def flip_cols(self):
        self.X = self.X[:, ::-1]
        self.photo = {k: v[:, ::-1] for k, v in self.photo.items()}
        for k in ("w_front", "ref_rows"):
            if k in self.info and np.ndim(self.info[k]) == 2:
                self.info[k] = self.info[k][:, ::-1]
        self.info["flipped"] = not self.info.get("flipped", False)

    def normals(self):
        dc, dr = np.gradient(self.X, axis=1), np.gradient(self.X, axis=0)
        n = np.cross(dc, dr)
        return n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-12)


# --- small geometry ---------------------------------------------------------------------------------------------------
def along(line, t):
    """Points of a polyline at arc-length fractions t."""
    p = np.asarray(line, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return np.stack([np.interp(np.asarray(t) * s[-1], s, c) for c in p.T], -1)


def at_y(line, y):
    p = np.asarray(line, float)
    p = p[np.argsort(p[:, 1])]
    return np.interp(y, p[:, 1], p[:, 0])


def coons(bottom, top, left, right):
    """bottom, top (c,k); left, right (r,k): grid (r,c,k) with these edges."""
    r, c = len(left), len(bottom)
    v, u = np.linspace(0, 1, r)[:, None, None], np.linspace(0, 1, c)[None, :, None]
    ruled = (1 - v) * bottom[None] + v * top[None] + (1 - u) * left[:, None] + u * right[:, None]
    return ruled - ((1 - u) * (1 - v) * bottom[0] + u * (1 - v) * bottom[-1] + (1 - u) * v * top[0] + u * v * top[-1])


def seg(a, b, n):
    return max(2, int(round(np.linalg.norm(np.subtract(a, b)) / n)))


class Rings:
    """Convex cloth sections around a set of skin points: support function of every slab, plus ease."""

    PH = np.linspace(0, 2 * np.pi, 240, endpoint=False)

    def __init__(self, pts, grid, band, centre=None, smooth_g=1.5, smooth_phi=4.0):
        self.g, self.c = grid, centre
        D = np.stack([np.cos(self.PH), np.sin(self.PH)], 1)
        h = np.full((len(grid), len(self.PH)), np.nan)
        for i, g in enumerate(grid):
            s = pts[np.abs(pts[:, 2] - g) < band][:, :2]
            if len(s) >= 8:
                h[i] = (s @ D.T).max(0)
        ok = ~np.isnan(h[:, 0])
        for k in range(h.shape[1]):
            h[:, k] = np.interp(grid, grid[ok], h[ok, k])
        h = gaussian_filter1d(h, smooth_g, axis=0, mode="nearest")
        self.h = gaussian_filter1d(h, smooth_phi, axis=1, mode="wrap")

    def girth(self, h=None):
        return (self.h if h is None else h).sum(1) * (self.PH[1] - self.PH[0])  # Cauchy: perimeter = integral of the support function

    def fall(self, drop, z_from=None):
        """Going down, cloth moves inwards by at most drop metres per metre."""
        for i in range(len(self.g) - 2, -1, -1):
            k = drop if z_from is None or self.g[i] < z_from else 9
            self.h[i] = np.maximum(self.h[i], self.h[i + 1] - k * (self.g[i + 1] - self.g[i]))

    def rise(self, slope, z_to):
        """Going up, a section may shrink by at most slope metres per metre: cloth flares gradually towards a wider place below."""
        for i in range(1, int(np.searchsorted(self.g, z_to))):
            self.h[i] = np.maximum(self.h[i], self.h[i - 1] - slope * (self.g[i] - self.g[i - 1]))

    def curves(self, ease, n=161):
        """Per grid level the ring as two halves of n points: x- to x+ over -y, and x+ to x- over +y, equal arc steps."""
        h = self.h + ease[:, None]
        d = np.gradient(np.concatenate([h[:, -2:], h, h[:, :2]], 1), self.PH[1], axis=1)[:, 2:-2]
        cs, sn = np.cos(self.PH), np.sin(self.PH)
        p = np.stack([h * cs - d * sn, h * sn + d * cs], -1)
        m = len(self.PH) // 2
        out = []
        for idx in (np.arange(m, 2 * m + 1) % (2 * m), np.arange(0, m + 1)):
            q = p[:, idx]
            q = np.stack([along(x, np.linspace(0, 1, n)) for x in q])
            out.append(q)
        return out

    def look(self, table, g, f):
        """Bilinear table[g, f]; g beyond the grid uses the last ring."""
        gi = np.clip((np.asarray(g) - self.g[0]) / (self.g[1] - self.g[0]), 0, len(self.g) - 1.001)
        fi = np.clip(np.asarray(f), 0, 1) * (table.shape[1] - 1)  # f = 1 must hit the last point exactly, or seams do not weld
        a, b = gi.astype(int), np.minimum(fi.astype(int), table.shape[1] - 2)
        u, v = (gi - a)[..., None], (fi - b)[..., None]
        return (table[a, b] * (1 - u) + table[a + 1, b] * u) * (1 - v) + (table[a, b + 1] * (1 - u) + table[a + 1, b + 1] * u) * v


# --- photo ------------------------------------------------------------------------------------------------------------
class Photo:
    def __init__(self, cutouts, key):
        self.rgba = cv2.imread(os.path.join(cutouts, key + "_delit_rgba.png"), cv2.IMREAD_UNCHANGED)
        self.mask = cv2.imread(os.path.join(cutouts, key + "_mask.png"), 0) > 127
        r, c = np.where(self.mask)
        self.y0, self.y1, self.x0, self.x1 = r.min(), r.max(), c.min(), c.max()

    def outline(self, side, y):
        """Outermost mask pixel on viewer-left (0) or viewer-right (1), smoothed over 20 px."""
        w = self.mask.shape[1]
        has = self.mask.any(1)
        x = np.where(has, self.mask.argmax(1) if side == 0 else w - 1 - self.mask[:, ::-1].argmax(1), np.nan)
        rows = np.flatnonzero(has)
        x = np.interp(np.arange(len(x)), rows, x[rows])
        return np.interp(y, np.arange(len(x)), gaussian_filter1d(x, 6))

    def edge_y(self, x, top):
        h = self.mask.shape[0]
        y = np.where(self.mask.any(0), self.mask.argmax(0) if top else h - 1 - self.mask[::-1].argmax(0), np.nan)
        ok = np.flatnonzero(~np.isnan(y))
        y = np.interp(np.arange(len(y)), ok, y[ok])
        return np.interp(x, np.arange(len(y)), gaussian_filter1d(y, 6))


# --- sleeves and upper body -------------------------------------------------------------------------------------------
class Arm:
    """Cloth tube along one arm. Fraction q: 0 underside, 0.5 at the front (or back), 1 on top."""

    def __init__(self, body, sgn, ease, width):
        side = "left" if sgn > 0 else "right"
        A, E, W = (body.joint(f"{side}_{j}") for j in ("arm", "elbow", "hand"))
        l1, l2 = np.linalg.norm(E - A), np.linalg.norm(W - E)
        self.len = l1 + l2
        g = np.arange(-0.10, self.len + 0.081, 0.01)
        line = np.where((g < l1)[:, None], A + g[:, None] * (E - A) / l1, E + (g - l1)[:, None] * (W - E) / l2)
        line = gaussian_filter1d(line, 3, axis=0, mode="nearest")
        line[:4], line[-4:] = line[4] + (g[:4, None] - g[4]) * (E - A) / l1, line[-5] + (g[-4:, None] - g[-5]) * (W - E) / l2
        t = np.gradient(line, axis=0)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        front = np.array([0, -1.0, 0]) + t[:, 1:2] * t
        front /= np.linalg.norm(front, axis=1, keepdims=True)
        up = np.cross(front, t) * sgn
        up *= np.sign(up[:, 2:3])
        ids = body.surface[np.isin(body.surf_dom[body.surface], [f"{side}_arm", f"{side}_elbow", f"{side}_hand"])]
        p = body.v[ids]
        k = np.argmin(((p[:, None] - line[None, ::1]) ** 2).sum(2), 1)
        s = g[k] + ((p - line[k]) * t[k]).sum(1)
        loc = np.c_[((p - line[k]) * front[k]).sum(1), ((p - line[k]) * up[k]).sum(1), s]
        # ring halves split about the up axis: ring "x" is up, "y" is minus front
        self.R = Rings(np.c_[loc[:, 1], -loc[:, 0], loc[:, 2]][s > 0.10], g, 0.008, smooth_g=2.0, smooth_phi=8.0)
        body_g = self.R.girth()
        e = np.clip((width(g / self.len) - body_g) / (2 * np.pi), *ease)
        self.ease = gaussian_filter1d(e, 1.5)
        self.line, self.front, self.up, self.t, self.g = line, front, up, t, g
        self.tab = self.R.curves(self.ease)  # [0]: down -> up over the front, [1]: up -> down over the back

    def point(self, s, q, back, grow=0.0):
        """q 0 underside -> 1 top, on the front or the back half."""
        p = self.R.look(self.tab[1 if back else 0], s, 1 - q if back else q)
        i = lambda a: np.stack([np.interp(s, self.g, c) for c in a.T], -1)
        up, fr = i(self.up), i(self.front)
        r = p[..., :1] * up - p[..., 1:] * fr
        return i(self.line) + r * (1 + np.asarray(grow)[..., None] / np.maximum(np.linalg.norm(r, axis=-1, keepdims=True), 1e-6))

    def coord(self, p):
        k = np.argmin(((p[..., None, :] - self.line) ** 2).sum(-1), -1)
        return self.g[k] + ((p - self.line[k]) * self.t[k]).sum(-1)


def top_height(body, x, y):
    h = body.tree.ray_cast(Vector((x, y, 1.60 if abs(x) > 0.10 else 1.415)), Vector((0, 0, -1)))
    return h[0][2]


class Neck:
    """Points around the neck base: angle 0 front, +-90 deg sides (+ = +X), 180 back."""

    def __init__(self, ring, body):
        self.body = body
        self.c, self.n = np.array(ring["center"]), np.array(ring["normal"])
        p = np.array(ring["points"]) - self.c
        self.f = np.array([0, -1.0, 0]) + self.n[1] * self.n
        self.f /= np.linalg.norm(self.f)
        self.s = np.array([1.0, 0, 0])
        a, r = np.arctan2(p @ self.s, p @ self.f), np.linalg.norm(p, axis=1)
        o = np.argsort(a)
        th = np.linspace(-np.pi, np.pi, 181)
        self.th, self.r = th, gaussian_filter1d(np.interp(th, a[o], r[o], period=2 * np.pi)[:-1], 3, mode="wrap")
        self.r = np.r_[self.r, self.r[0]]

    def __call__(self, a, out, up):
        a = np.asarray(a, float)
        w = (a + np.pi) % (2 * np.pi) - np.pi
        r = np.interp(w, self.th, self.r) + out
        up = np.broadcast_to(np.asarray(up, float), a.shape)
        for i in np.ndindex(a.shape):  # the neck narrows above its base: measure it there
            if up[i] > 0.004:
                d = np.cos(a[i]) * self.f + np.sin(a[i]) * self.s
                hit = self.body.tree.ray_cast(Vector(self.c + up[i] * self.n), Vector(d), 0.2)
                if hit[0] is not None:
                    r = np.array(r, float)
                    r[i] = 0.35 * r[i] + 0.65 * (hit[3] + out)
        return self.c + (r * np.cos(a))[..., None] * self.f + (r * np.sin(a))[..., None] * self.s + np.asarray(up)[..., None] * self.n


def relax(panels, body, fixed, anchor, lo, near, rounds=26):
    """Thin-plate surface through the fixed points that stays outside the skin and lies close where near is set.

    fixed: bool per panel grid; anchor: weight per panel grid towards the start position; near: largest gap (inf: free)."""
    X = np.concatenate([p.X.reshape(-1, 3) for p in panels])
    key = np.round(X * 1e6).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    x0 = X[first]
    n = len(x0)
    fx, an, nr = np.zeros(n, bool), np.zeros(n), np.full(n, np.inf)
    np.logical_or.at(fx, inv, np.concatenate([f.ravel() for f in fixed]))
    np.maximum.at(an, inv, np.concatenate([a.ravel() for a in anchor]))
    np.minimum.at(nr, inv, np.concatenate([a.ravel() for a in near]))
    I, J, off = [], [], 0
    for p in panels:
        r, c = p.X.shape[:2]
        g = inv[off:off + r * c].reshape(r, c)
        off += r * c
        I += [g[:-1].ravel(), g[:, :-1].ravel()]
        J += [g[1:].ravel(), g[:, 1:].ravel()]
    e = np.unique(np.sort(np.c_[np.concatenate(I), np.concatenate(J)], 1), axis=0)
    e = e[e[:, 0] != e[:, 1]]
    A = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr()
    # A free edge is smoothed as a curve of its own. Averaging it with its inner neighbours would pull it inwards and fold the grid.
    rim = np.zeros(n, bool)
    off = 0
    for p in panels:
        r, c = p.X.shape[:2]
        if p.info.get("free_edge"):
            rim[inv[off:off + r * c].reshape(r, c)[:, -1]] = True
        off += r * c
    C = A.tocoo()
    keep = ~rim[C.row] | rim[C.col]
    C = coo_matrix((C.data[keep], (C.row[keep], C.col[keep])), (n, n)).tocsr()
    L = (diags(np.ones(n)) - diags(1 / np.asarray(C.sum(1)).ravel()) @ C).tocsr()
    B = (L.T @ L + 0.004 * (diags(np.asarray(A.sum(1)).ravel()) - A)).tocsr()
    fr, fi = np.flatnonzero(~fx), np.flatnonzero(fx)
    x = x0.copy()
    push, pw = np.zeros((n, 3)), np.zeros(n)
    log = []
    for it in range(rounds):
        w = an + pw
        rhs = an[:, None] * x0 + pw[:, None] * push
        x[fr] = splu((B[fr][:, fr] + diags(w[fr])).tocsc()).solve(rhs[fr] - B[fr][:, fi] @ x[fi])
        gap, d = np.full(n, 1.0), np.zeros((n, 3))
        gap[fr], d[fr] = body.gap(x[fr])
        low, far = gap < lo, (gap > nr)
        log.append(int((low & ~fx).sum()))
        hit = low | far
        push = np.where(hit[:, None], x + ((np.where(low, lo * 1.08, np.minimum(nr, 1)) - gap)[:, None]) * d, push)
        pw = np.where(low & ~fx, 3.0, np.where(far & ~fx, 0.15, pw * 0.8))
    bad = fr[gap[fr] < lo]
    x[bad] += ((lo - gap)[:, None] * d)[bad]
    X, off = x[inv], 0
    for p in panels:
        k = p.X.shape[0] * p.X.shape[1]
        p.X = X[off:off + k].reshape(p.X.shape)
        off += k
    return {"skin_contacts_per_round": log}


class Lift:
    """Photo point on a finished panel -> 3D point above its surface."""

    def __init__(self, panels, view):
        P = np.concatenate([p.photo[view].reshape(-1, 2) for p in panels])
        J = []
        for p in panels:  # dX/dP, to continue the surface a little beyond the panel edge
            d = lambda a: np.stack([np.gradient(a, axis=1), np.gradient(a, axis=0)], -1)
            J.append((d(p.X) @ np.linalg.pinv(d(p.photo[view]), rcond=1e-2)).reshape(-1, 3, 2))
        J = np.concatenate(J)
        X = np.concatenate([p.X.reshape(-1, 3) for p in panels])
        N = np.concatenate([p.normals().reshape(-1, 3) for p in panels])
        _, k = np.unique(np.round(P, 2), axis=0, return_index=True)
        P, self.d, self.J = P[k], np.c_[X, N][k], J[k]
        self.i, self.nn, self.P = LinearNDInterpolator(P, self.d), NearestNDInterpolator(P, np.arange(len(P))), P
        t = self.i.tri.simplices  # Delaunay also spans notches of the outline: such long triangles are not cloth
        e = np.max([np.linalg.norm(P[t[:, a]] - P[t[:, b]], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))], 0)
        self.bad = np.r_[e > 3.0 * np.median(e), True]

    def __call__(self, p, off):
        p = np.asarray(p, float)
        shape = p.shape[:-1]
        p = p.reshape(-1, 2)
        v = self.i(p)
        miss = np.isnan(v[:, 0]) | self.bad[self.i.tri.find_simplex(p)]
        if miss.any():
            i = self.nn(p[miss]).astype(int)
            v[miss] = self.d[i]
            v[miss, :3] += np.einsum("nij,nj->ni", self.J[i], p[miss] - self.P[i])
        v = v.reshape(*shape, 6)
        n = v[..., 3:] / np.linalg.norm(v[..., 3:], axis=-1, keepdims=True)
        return v[..., :3] + n * np.asarray(off)[..., None]


# --- garments ---------------------------------------------------------------------------------------------------------
def inset(lm, kind):
    """Moves the sampled outline a few pixels into the cloth: the outermost pixels hold background, edge shadow and mask steps."""
    out = {}
    for view, L in lm.items():
        L = dict(L)
        w = 11 if kind == "blazer" else 9
        sh = lambda line, dx, dy=0: [(x + dx, y + dy) for x, y in line]
        for key, dx in (("armhole", 0), ("side", w), ("inner", -9)):
            L[key] = tuple(sh(L[key][k], (dx if k == 0 else -dx)) for k in (0, 1))
        L["armhole"] = tuple([(L["side"][k][0][0], L["side"][k][0][1])] + list(L["armhole"][k][1:]) for k in (0, 1))
        L["side"] = tuple(list(L["side"][k][:-1]) + [(L["side"][k][-1][0], L["side"][k][-1][1] - 8)] for k in (0, 1))
        hem = [sh(L["hem"][k], 0, -8) for k in (0, 1)]
        for k in (0, 1):
            hem[k][0] = L["side"][k][-1]
        L["hem"] = tuple(hem)
        L["cuff_outer"] = tuple((x, y - 9) for x, y in L["cuff_outer"])
        L["inner"] = tuple(list(L["inner"][k][:-1]) + [(L["inner"][k][-1][0], L["inner"][k][-1][1] - 9)] for k in (0, 1))
        if "edge" in L:
            L["edge"] = tuple([(x + (-4 if k == 0 else 4) * (y > 1270), y - (8 if i == 0 else 0)) for i, (x, y) in enumerate(L["edge"][k])] for k in (0, 1))
        out[view] = L
    return out


def even_photo(panels, view, fixed):
    """Harmonic photo coordinates on the finished surface: no kinks or bunching between the fixed edges. Halves are solved together."""
    X = np.concatenate([p.X.reshape(-1, 3) for p in panels])
    P = np.concatenate([p.photo[view].reshape(-1, 2) for p in panels])
    fx = np.concatenate([f.ravel() for f in fixed])
    _, first, inv = np.unique(np.round(np.c_[X * 1e5, P * 10]).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    _, T_, *_ = triangles(panels)
    t, x, n = inv[T_], X[first], len(first)
    free = np.ones(n, bool)
    np.logical_and.at(free, inv, ~fx)
    I, J, W = [], [], []
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):  # cotangent weight of edge bc, seen from corner a
        u, v = x[t[:, b]] - x[t[:, a]], x[t[:, c]] - x[t[:, a]]
        w = np.maximum((u * v).sum(1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-12), 0.02)
        I += [t[:, b], t[:, c]]
        J += [t[:, c], t[:, b]]
        W += [w, w]
    A = coo_matrix((np.concatenate(W), (np.concatenate(I), np.concatenate(J))), (n, n)).tocsr()
    L = (diags(np.asarray(A.sum(1)).ravel()) - A).tocsr()
    q = P[first].copy()
    i, k = np.flatnonzero(free), np.flatnonzero(~free)
    q[i] = splu(L[i][:, i].tocsc()).solve(-(L[i][:, k] @ q[k]))
    q, off = q[inv], 0
    for p in panels:
        m = p.X.shape[0] * p.X.shape[1]
        p.photo[view] = q[off:off + m].reshape(p.photo[view].shape)
        off += m


def torso(kind, lm, photos, body, neck, h, scale, rep):
    """Four torso halves (front viewer-left, front viewer-right, back viewer-left, back viewer-right) and two sleeves."""
    cfg, F = CFG[kind], lm["front"]
    lo = {"blazer": 0.0085, "shirt": 0.0042}[kind]
    blazer = kind == "blazer"
    A0, S0 = np.array(F["armhole"][0][0]), np.array(F["armhole"][0][-1])
    ys = 0.012
    xS = cfg["shoulder"]
    # shoulder line (left side, +X): from the neck point to the tip, straight and padded
    aN = np.radians(97)
    Np = neck(aN, 0.013 if blazer else 0.0075, 0.000)
    Np[2] = max(Np[2], top_height(body, Np[0], Np[1]) + lo)
    tip = np.array([xS, ys, top_height(body, 0.150, ys) + cfg["pad"] + (0.002 if blazer else -0.004)])
    k = np.linspace(0, 1, 40)
    line = Np + (tip - Np) * k[:, None]
    skin = np.array([top_height(body, min(x, 0.150), y) for x, y in line[:, :2]]) + cfg["pad"]
    up = np.maximum(skin - line[:, 2], 0)
    line[:, 2] += gaussian_filter1d(np.r_[0, up[1:-1], 0], 3)
    line[1:-1, 2] += 0.002 * np.sin(np.pi * k[1:-1])
    zA = min(tip[2] - (A0[1] - S0[1]) * scale, 1.185)
    z_side = tip[2] - (F["side"][0][-1][1] - S0[1]) * scale
    rep["armpit_z_m"], rep["side_hem_z_m"] = round(float(zA), 4), round(float(z_side), 4)

    # rings below the armpit
    grid = np.arange(0.40, zA + 0.031, 0.01)
    trunk = body.trunk
    R = Rings(trunk, grid, 0.008, smooth_g=1.5, smooth_phi=5.0)
    body_g = R.girth()
    R.fall(cfg["drop"], 1.17)
    R.h = gaussian_filter1d(R.h, 2.0, axis=0, mode="nearest")
    y_of = np.interp(grid, [z_side, zA], [F["side"][0][-1][1], A0[1]])
    want = 2 * (at_y(F["side"][1], y_of) - at_y(F["side"][0], y_of) + (22 if blazer else 18)) * scale
    e = np.clip((want - R.girth()) / (2 * np.pi), *cfg["ease"])
    e = gaussian_filter1d(e, 2, mode="nearest")
    tab = R.curves(e)
    for z, name in ((1.195, "chest"), (1.05, "waist"), (0.84, "hip")):
        i = min(np.searchsorted(grid, z), len(grid) - 1)
        rep[f"{name}_girth_m"] = {"body": round(float(body_g[i]), 3), "photo_flat_x2": round(float(want[i]), 3), "garment": round(float(R.girth()[i] + 2 * np.pi * e[i]), 3)}

    na = seg((0, 0), (0, 0.235), h)
    nl = seg((0, z_side), (0, zA), h)
    n_sh = max(5, int(round((0.27 if blazer else 0.125) / h))) if not blazer else int(round(0.25 / h))
    n_nf = 0 if blazer else int(round(0.125 / h))
    n_nb = int(round((0.06 if blazer else 0.125) / h))
    views = [("front", 0, -1), ("front", 1, 1), ("back", 0, 1), ("back", 1, -1)]
    half, fixed, anchor, near = [], [], [], []
    for view, k, sg in views:
        L = lm[view]
        arm, side, hem = (np.array(L[x][k], float) for x in ("armhole", "side", "hem"))
        nk = n_nf if view == "front" else n_nb
        nc = n_sh + nk
        cx = L["axis"]
        yA, yS, ysd = arm[0][1], arm[-1][1], side[-1][1]
        if blazer and view == "front":
            edge = np.array(L["edge"][k], float)
            low = np.array([p for p in edge if p[1] > yA] + [(at_y(edge, yA), yA)])
            high = np.array([(at_y(edge, yA), yA)] + [p for p in edge if p[1] < yA])
            Ptop = along([arm[-1], high[-1]], np.linspace(0, 1, nc + 1))
        else:
            n0, n1, n2 = L["neck"]
            low, high = np.array([hem[-1], (cx, yA)]), np.array([(cx, yA), n1])
            Nq = np.array(n0 if k == 0 else n2, float)
            a = np.linspace(0, np.pi / 2, nk + 1)
            arc = np.c_[n1[0] + (Nq[0] - n1[0]) * np.cos(a), Nq[1] + (n1[1] - Nq[1]) * np.sin(a)]
            Ptop = np.r_[along([arm[-1], Nq], np.linspace(0, 1, n_sh + 1)), arc[1:]]
        # lower grid
        tl = np.linspace(0, 1, nl + 1)
        cols = np.linspace(0, 1, nc + 1)
        Pl = coons(along(hem, cols), along([arm[0], low[-1]], cols), along(side[::-1], tl), along(low, tl))
        z = zA + (Pl[..., 1] - yA) / (ysd - yA) * (z_side - zA)
        xl, xr = at_y(L["side"][0], np.minimum(Pl[..., 1], ysd)), at_y(L["side"][1], np.minimum(Pl[..., 1], ysd))
        f = (Pl[..., 0] - xl) / (xr - xl)
        f = np.where(f < 0.5, f * 0.5 / ((cx - xl) / (xr - xl)), 1 - (1 - f) * 0.5 / (1 - (cx - xl) / (xr - xl)))
        xy = R.look(tab[0 if view == "front" else 1], z, f)
        Xl = np.dstack([xy, z])
        if blazer and view == "front":  # lap: viewer-left panel above, viewer-right below
            m = step((f - 0.38) / 0.09) if k == 0 else step((0.62 - f) / 0.09)
            nrm = np.dstack([xy - np.array([0, -0.03]), 0 * z])
            nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
            fade = 1 - step((z - zA + 0.10) / 0.10)
            Xl += nrm * (m * fade * (0.0026 if k == 0 else -0.0019))[..., None]
        # upper grid
        a = np.linspace(0, np.pi, na + 1)  # armpit -> front/back -> tip
        Al, Tp = Xl[-1, 0], tip * [sg, 1, 1]
        d = np.array([0, -1.0 if view == "front" else 1.0, 0]) * (0.072 if view == "front" else 0.066)
        arm3 = (Al + Tp) / 2 - (Tp - Al) / 2 * np.cos(a)[:, None] + d * np.sin(a)[:, None]
        arm3[0], arm3[-1] = Al, Tp
        shl = along(line[::-1] * [sg, 1, 1], np.linspace(0, 1, n_sh + 1))
        if nk:
            th = np.linspace(aN, 0 if view == "front" else np.pi, nk + 1)[1:] * sg
            top3 = np.r_[shl, neck(th, 0.0075 if not blazer else 0.012, 0.0)]
            if view == "back" and sg < 0:
                top3[-1] = neck(np.pi, 0.0075 if not blazer else 0.012, 0.0)
        else:
            top3 = shl
        tu = np.linspace(0, 1, na + 1)
        r3 = Xl[-1, -1] + (top3[-1] - Xl[-1, -1]) * tu[:, None]
        r3[:, 1] += (-0.02 if view == "front" else 0.02) * np.sin(np.pi * tu)
        Xu = coons(Xl[-1], top3, arm3, r3)
        # photo rows follow the height of the armhole line
        ta = tu
        Pu = coons(Pl[-1], Ptop, along(arm, ta), along(high, ta))
        X, P = np.r_[Xl, Xu[1:]], np.r_[Pl, Pu[1:]]
        X[:, -1, 0] = np.where(blazer and view == "front", X[:, -1, 0], 0)
        p = Panel(f"{view}_{'LR'[k]}", X, {view: P}, main=True, view=view, k=k, sg=sg, nl=nl, free_edge=blazer and view == "front")
        fx, an, nr = np.zeros(X.shape[:2], bool), np.full(X.shape[:2], 2e-4), np.full(X.shape[:2], np.inf)
        fx[:nl - 1] = True
        fx[-1] = True
        near_gap = {"blazer": 0.013, "shirt": 0.012}[kind]
        rows = np.arange(X.shape[0])[:, None] - nl
        nr[(rows > 0.45 * na) & (np.arange(nc + 1)[None] > 1)] = near_gap
        half.append(p), fixed.append(fx), anchor.append(an), near.append(nr)

    # sleeves
    arms, sleeves = {}, []
    for sg, kf, kb in ((-1, 0, 1), (1, 1, 0)):
        fr = next(p for p in half if p.info["view"] == "front" and p.info["sg"] == sg)
        bk = next(p for p in half if p.info["view"] == "back" and p.info["sg"] == sg)
        ins = lambda k: 10 if k == 0 else -10
        out = [photos["front"].outline(kf, y) + ins(kf) for y in np.linspace(S0[1] + 4, F["cuff_outer"][kf][1], 40)]
        outer = {"front": np.c_[out, np.linspace(S0[1] + 4, F["cuff_outer"][kf][1], 40)]}
        if "back" in photos:
            yb = np.linspace(lm["back"]["armhole"][kb][-1][1] + 4, lm["back"]["cuff_outer"][kb][1], 40)
            outer["back"] = np.c_[photos["back"].outline(kb, yb) + ins(kb), yb]
        else:
            outer["back"] = outer["front"].copy()
            outer["back"][:, 0] = 2 * lm["back"]["axis"] - outer["front"][:, 0]
        inner = {"front": np.array(F["inner"][kf], float), "back": np.array(lm["back"]["inner"][kb], float)}

        def width(u):
            o, i = along(outer["front"], np.clip(u, 0, 1)), along(inner["front"], np.clip(u, 0, 1))
            d = np.gradient(o, axis=0)
            d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
            return 2 * (19 + np.abs((o - i)[:, 0] * d[:, 1] - (o - i)[:, 1] * d[:, 0])) * scale  # 19 px: both insets
        arm = arms[sg] = Arm(body, sg, cfg["sleeve"], width)
        r0 = np.r_[fr.X[nl:, 0], bk.X[nl:, 0][::-1][1:]]  # armhole loop: armpit, front, tip, back, armpit
        nq = len(r0)
        q = np.r_[np.linspace(0, 1, na + 1), np.linspace(1, 0, na + 1)[1:]]
        back = np.r_[np.zeros(na + 1, bool), np.ones(na, bool)]
        s0 = np.minimum(arm.coord(r0), 0.105)
        s_end = arm.len + (0.004 if blazer else 0.010)
        nr_ = seg((0, 0), (0, s_end - 0.03), h)
        g = np.linspace(0, 1, nr_ + 1)
        s = s0[None] + (s_end - s0[None]) * g[:, None]
        grow = np.zeros_like(s)
        cuff = s_end - 0.066
        if not blazer:  # sleeve blouses slightly above a separate cuff band
            grow = 0.0045 * np.exp(-((s - cuff + 0.022) / 0.022) ** 2) * (s < cuff) - 0.0022 * step((s - cuff) / 0.006)
        T = np.stack([arm.point(s[:, j], np.full(nr_ + 1, q[j]), back[j], grow[:, j]) for j in range(nq)], 1)
        b = step(s / 0.14 * 0 + g[:, None] * nr_ * h / 0.13)
        X = (1 - b)[..., None] * (r0[None] + (s - s0)[..., None] * arm.t[12]) + b[..., None] * T
        X[0] = r0
        X[:, -1] = X[:, 0]
        ph = {}
        for view, k, sel in (("front", kf, ~back), ("back", kb, np.r_[np.zeros(na, bool), True, np.ones(na, bool)])):
            qq = q[sel]
            edge = along(np.array(lm[view]["armhole"][k], float), qq)
            O, In = along(outer[view], g), along(inner[view], g)
            qc = 0.5 * qq + 0.25 * (1 - np.cos(np.pi * qq)) if blazer else qq
            Pq = In[:, None] + (O - In)[:, None] * qc[None, :, None]
            Pq += ((1 - g) ** 2)[:, None, None] * (edge - (In[0] + (O[0] - In[0]) * qc[:, None]))[None]
            ph[view] = Pq
        full = {"front": np.concatenate([ph["front"], np.repeat(ph["front"][:, -1:], na, 1)], 1),
                "back": np.concatenate([np.repeat(ph["back"][:, :1], na, 1), ph["back"]], 1)}
        p = Panel(f"sleeve_{'R' if sg < 0 else 'L'}", X, full, main=True, view="sleeve", sg=sg, na=na, s=s, cuff=cuff, k=kf)
        fx = np.zeros(X.shape[:2], bool)
        fx[int(np.ceil(0.15 / h)):] = True
        sleeves.append(p), fixed.append(fx), anchor.append(np.full(fx.shape, 2e-4)), near.append(np.full(fx.shape, np.inf))
    rep["relax"] = relax(half + sleeves, body, fixed, anchor, lo, near)
    if blazer:  # the roll line runs in one sweep from the button to the neck, although chest and shoulder part were built separately
        for p in half[:2]:
            e = p.X[:, -1].copy()
            a = int(np.argmin(np.abs(p.photo["front"][:, -1, 1] - F["lapel_roll"][p.info["k"]][0][1]))) - 1
            c = e[a:].copy()
            for _ in range(int(2 * (0.045 / h) ** 2)):
                c[1:-1] = 0.5 * c[1:-1] + 0.25 * (c[:-2] + c[2:])
            w = np.linalg.norm(p.X - e[:, None], axis=2)
            fall = (1 - step(w / 0.09))[a:, :, None]
            fall[:, 0] = 0
            fall[-1] = 0
            p.X[a:] += (c - e[a:])[:, None] * fall
            q = p.X[a:].reshape(-1, 3)
            g, d = body.gap(q)
            p.X[a:] = (q + np.maximum(lo - g, 0)[:, None] * d).reshape(p.X[a:].shape)

    def edges(p, front_edge):
        f = np.zeros(p.X.shape[:2], bool)
        f[:nl], f[-1], f[:, 0] = True, True, True
        f[:, -1] |= front_edge
        return f
    if blazer:
        for p in half[:2]:
            even_photo([p], "front", [edges(p, True)])
    else:
        even_photo(half[:2], "front", [edges(p, False) for p in half[:2]])
    even_photo(half[2:], "back", [edges(p, False) for p in half[2:]])
    rep["sleeve_ease_mm"] = (arms[1].ease * 1000).round(1).tolist()[10::8]
    return half, sleeves, {"line": line, "N": Np, "aN": aN, "tip": tip, "zA": zA, "z_side": z_side, "arms": arms}


def slit(panels, L, slit_top, width_m, over, h):
    """Opens the centre-back column below slit_top: one edge laps over, and a strip of cloth lies underneath."""
    a, b = panels
    out = []
    c = {}
    for p, up in ((a, True), (b, False)):
        col = -1 if not p.info.get("flipped") else 0
        y = p.photo["back"][:, col, 1]
        t = step((y - slit_top) / 60.0)
        n = p.normals()[:, col]
        c[up] = (p, col, y, t, n)
    p, col, y, t, n = c[True]
    base = p.X[:, col].copy()
    p.X[:, col] = base + n * (t * 0.0022)[:, None]
    q, col2, _, _, n2 = c[False]
    q.X[:, col2] = base + n2 * (t * 0.0002)[:, None] - np.array([1, 0, 0]) * (t * 0.0012)[:, None] * np.sign(p.info["sg"]) * 1
    r = np.flatnonzero(y > slit_top - 30)
    if len(r) < 2:
        return out
    cen, nn = base[r], n[r]
    w = np.linspace(-1, 1, 5) * width_m / 2
    X = cen[:, None] - nn[:, None] * (over + 0.0005) + np.array([1.0, 0, 0]) * w[None, :, None]
    X[0, :, 2] += 0.004
    P = np.stack([np.full((len(r), 5), float(L["axis"])) + np.linspace(-1, 1, 5) * 70, np.repeat(y[r][:, None], 5, 1)], -1)
    out.append(Panel("slit_underlay", X, {"back": P}, view="back", plain=True, ref=nn.mean(0)))
    return out


def collar(name, cols, ns, nt, bulge, src, plain_rows=True):
    """cols: list of dicts B, F, O (3D), PF, PO (photo), view weight wf. Rows: ns up the stand, then nt down the fall."""
    X, Pf, Pb, W = [], [], [], []
    for c in cols:
        B, Fo, O = (np.asarray(c[k], float) for k in "BFO")
        st = np.linspace(0, 1, ns + 1)[:, None]
        stand = B + (Fo - B) * st
        out = c["out"]
        t = np.linspace(0, 1, nt + 1)[1:]
        mid = (Fo + O) / 2 + out * bulge + np.array([0, 0, 0.35 * bulge])
        ctl = 2 * mid - (Fo + O) / 2
        fall = ((1 - t) ** 2)[:, None] * Fo + (2 * t * (1 - t))[:, None] * ctl + (t ** 2)[:, None] * O
        if "path" in c:  # front end of a notched collar: follow the notch
            fall = c["path"](t)
        X.append(np.r_[stand, fall])
        tt = np.r_[np.zeros(ns + 1), t]
        for key, acc in (("f", Pf), ("b", Pb)):
            a, b = c.get("PF" + key), c.get("PO" + key)
            if a is not None:  # off the outline
                a, b = np.asarray(a, float), np.asarray(b, float)
                a, b = a + (b - a) * 0.14, b + (a - b) * 0.05
            if a is None:
                acc.append(np.zeros((len(tt), 2)))
            elif key == "f" and "Ppath" in c:
                acc.append(np.r_[np.repeat([a], ns + 1, 0), c["Ppath"](t)])
            else:
                acc.append(np.asarray(a) + (np.subtract(b, a)) * tt[:, None])
        W.append(np.full(len(tt), c["wf"]))
    X = np.stack(X, 1)
    s = X.copy()  # front and back photo meet at the shoulder: even out the fall there, keep the front ends
    for _ in range(4):
        s[ns:, 3:-3] = (0.5 * s + 0.25 * (np.roll(s, 1, 1) + np.roll(s, -1, 1)))[ns:, 3:-3]
    X = s
    return Panel(name, X, {"front": np.stack(Pf, 1), "back": np.stack(Pb, 1)}, view="collar", w_front=np.stack(W, 1), ns=ns, ref="collar")


def button(lift, x, y, r_px, scale, off):
    """Domed disc with a rim, 12 segments; photo coordinates stay those of the photographed button."""
    a = np.linspace(0, -2 * np.pi, 13)
    c = lift(np.array([[x, y]], float), np.array([off]))[0]
    ex, ey = (lift(np.array([[x + d[0], y + d[1]], [x - d[0], y - d[1]]], float), np.array([off, off])) for d in ((25, 0), (0, 25)))
    ex = (ex[0] - ex[1]) / np.linalg.norm(ex[0] - ex[1])
    ey = ey[0] - ey[1]
    ey -= (ey @ ex) * ex
    ey /= np.linalg.norm(ey)
    n = np.cross(ey, ex)
    X, P = [], []
    for rr, up in ((1.0, 0.0), (0.96, 0.0012), (0.72, 0.0014), (0.05, 0.0008)):
        d = np.stack([rr * np.cos(a), rr * np.sin(a)], 1) * r_px
        P.append(d + [x, y])
        X.append(c + (d[:, :1] * ex + d[:, 1:] * ey) * scale + n * up)
    X = np.stack(X)
    return Panel(f"button_{int(y)}", X, {"front": np.stack(P)}, view="front", button=True, ref=np.array([0, -1.0, 0]))


def build(kind, meta, photos, landmarks_json, body, h):
    """Returns (panels, report). photos: {"front": Photo[, "back": Photo]}: the back entry exists only in Mode 2."""
    lm = LANDMARKS[kind]
    with open(landmarks_json) as f:
        rings = json.load(f)["presets"]["base"]["rings"]
    rep = {"grid_spacing_m": h}
    if kind == "skirt":
        return skirt(lm, photos, body, h, rep), rep
    F0 = lm["front"]
    lm = inset(lm, kind)
    neck = Neck(rings["neck_base"], body)
    F = lm["front"]
    cfg = CFG[kind]
    Lpx = np.linalg.norm(np.subtract(F["cuff_outer"][0], F["armhole"][0][-1]))
    tipz = top_height(body, 0.150, 0.012) + cfg["pad"]
    L3 = np.linalg.norm(np.array([cfg["shoulder"], 0.012, tipz]) - (body.joint("left_elbow") + [0.036, 0, 0.028])) \
        + np.linalg.norm(body.joint("left_hand") - body.joint("left_elbow"))
    scale = L3 / Lpx
    H = meta["views"]["front"]["mask_bbox_px"]
    rep["metres_per_pixel"], rep["garment_height_m"] = round(float(scale), 7), round(float((H[3] - H[1]) * scale), 4)
    rep["scale_rule"] = "photo sleeve length (shoulder tip to cuff) = arm length of the mannequin; torso length and widths follow from the same scale"
    half, sleeves, ctx = torso(kind, lm, photos, body, neck, h, scale, rep)
    panels = half + sleeves
    B = lm["back"]
    for p in panels:
        orient(p, body)
    over = cfg["over"]
    lf, lb = [Lift([p], "front") for p in half[:2]], Lift(half[2:], "back")
    lfa = Lift(half[:2], "front")
    thick = {"blazer": 0.0028, "shirt": 0.0015}[kind]
    aN = ctx["aN"]
    cols = []
    if kind == "blazer":
        cl = {}
        nfc, nbc, nt = 4, max(8, int(round(0.20 / h))), 5
        for k, sg in ((0, -1), (1, 1)):
            roll, outer = np.array(F["lapel_roll"][k], float), np.array(F["lapel_outer"][k], float)
            notch, fold, cout = np.array(F["notch"][k], float), np.array(F["collar_fold"][k], float), np.array(F["collar_outer"][k], float)
            nr, nc = seg((0, 0), (0, 0.29), h), 6
            g, t = np.linspace(0, 1, nr + 1), np.r_[0, 0.05, np.linspace(0.16, 1, nc - 1)]
            pan = half[k]
            ec = 0 if pan.info.get("flipped") else -1
            eP, eX, eN = pan.photo["front"][:, ec], pan.X[:, ec], pan.normals()[:, ec]
            on_edge = lambda y, tab, eP=eP: np.stack([np.interp(-np.asarray(y, float), -eP[:, 1], c) for c in tab.T], -1)  # rows run upwards: y falls
            a, b = along(roll, g), along(outer, g)
            a = on_edge(a[:, 1], eP)  # exactly the front edge of the panel, so lapel and front share one fold line
            tn = np.linalg.norm(notch - roll[-1]) / (np.linalg.norm(notch - roll[-1]) + np.linalg.norm(outer[-1] - notch))
            top = along([roll[-1], notch, outer[-1]], t)
            P = a[:, None] + (b - a)[:, None] * t[None, :, None]
            P += (g ** 6)[:, None, None] * (top - P[-1])[None]
            w = np.linalg.norm(b - a, axis=1) * scale
            d = t[None] * w[:, None]
            off = over + 0.0042 * np.exp(-((d - 0.006) / 0.010) ** 2) * step(w / 0.03)[:, None]
            off[:, 0] = 0.0008
            X = lf[k](P, off)
            X[:, 0] = on_edge(a[:, 1], eX) + on_edge(a[:, 1], eN) * 0.0008
            dirn = (b - a) / np.maximum(np.linalg.norm(b - a, axis=1), 25)[:, None]
            P = P + dirn[:, None] * (9 * (1 - t) - 3 * t)[None, :, None]  # keep off the lining at the roll and off the edge shadow
            panels.append(Panel(f"lapel_{'RL'[k]}", X, {"front": P}, view="front", ref=np.array([0, -1.0, 0]), lapel=True))
            # collar columns from the gorge to the shoulder line
            Nn = neck(aN * sg, 0.0165, 0.021)
            Pg = lambda s, nt_=notch, ro=roll[-1], tp=cout[0]: along([ro, nt_, tp], s)
            lst = []
            for j in range(nfc + 1):
                u = j / nfc
                pf, po = along(fold, u), along(cout, u)
                on = lambda off, y=pf[1]: on_edge(y, eX) + on_edge(y, eN) * off
                B0 = on(0.0006)
                raise_ = step(u) ** 1.2
                Fo = on(over + 0.0025) * (1 - raise_) + Nn * raise_
                base = B0 * (1 - raise_) + (neck(aN * sg, 0.0125, 0.0) + 0) * raise_
                O = lf[k](po, np.array(over + 0.0004 + 0.0010 * u))
                nrm = lf[k](po, np.array(1.0)) - lf[k](po, np.array(0.0))
                c = dict(B=base, F=Fo, O=O, PFf=pf, POf=po, wf=1.0, out=nrm)
                if j < nfc:
                    tt = np.linspace(0, 1, nt + 1)[1:]
                    straight = lambda s, a_=pf, b_=po: a_ + (b_ - a_) * np.asarray(s)[:, None]
                    m = (1 - u) ** 2
                    Pp = lambda s, m_=m, st=straight, pg=Pg: st(s) * (1 - m_) + pg(s) * m_
                    base_l = lf[k](Pp(tt), over + 0.0004 + 0.003 * np.exp(-tt / 0.2))
                    path = base_l + (Fo - on(over + 0.0025)) * ((1 - tt) ** 1.5)[:, None]
                    c["Ppath"], c["path"] = Pp, (lambda s, v=path: v)
                lst.append(c)
            cl[k] = lst
        th = np.linspace(-aN, -(2 * np.pi - aN), nbc + 1)[1:-1]  # wearer's right side, round the back, to the left
        mid = []
        for j, a in enumerate(th):
            u = (j + 1) / nbc  # 0 right (viewer-right in the back photo) -> 1 left
            pf, po = along(np.array(B["collar_fold"])[::-1], u), along(np.array(B["collar_outer"])[::-1], u)
            O = lb(along(np.array(B["collar_lift"])[::-1], u), np.array(over + 0.001))
            Fo = neck(a, 0.0165, 0.021 + 0.007 * np.sin(np.pi * u))
            out = neck(a, 1.0, 0.0) - neck(a, 0.0, 0.0)
            mid.append(dict(B=neck(a, 0.0115, 0.001), F=Fo, O=O, PFb=pf, POb=po, wf=0.0, out=out))
        for k in (0, 1):  # shoulder column: both photos meet here
            e = cl[k][-1]
            e["PFb"], e["POb"] = (B["collar_fold"][-1], B["collar_outer"][-1]) if k == 0 else (B["collar_fold"][0], B["collar_outer"][0])
        mid[0]["PFf"], mid[0]["POf"] = cl[0][-1]["PFf"], cl[0][-1]["POf"]
        mid[-1]["PFf"], mid[-1]["POf"] = cl[1][-1]["PFf"], cl[1][-1]["POf"]
        cols = cl[0] + mid + cl[1][::-1]
        panels.append(collar("collar", cols, 3, nt, 0.004, F))
        for i, c in enumerate(F["flaps"]):
            c = np.array(c, float)
            n1, n2 = seg((0, 0), (0, 0.095), h), 3
            u, v = np.linspace(0, 1, n1 + 1), np.linspace(0, 1, n2 + 1)
            P = coons(along(c[[3, 2]], u), along(c[[0, 1]], u), along(c[[3, 0]], v), along(c[[2, 1]], v))
            ed = 0.0010 * np.minimum(1, np.minimum(1 - v, 1)[:, None] * 3)
            panels.append(Panel(f"flap_{'RL'[i]}", lf[i](P, over + ed + 0 * P[..., 0]), {"front": P}, view="front", ref=np.array([0, -1.0, 0])))
    else:
        nfc, nbc, nt = max(5, int(round(0.10 / h))), max(8, int(round(0.20 / h))), 5
        cl = {}
        for k, sg in ((0, -1), (1, 1)):
            fold, cout = np.array(F["collar_fold"][k], float), np.array(F["collar_outer"][k], float)
            lst = []
            for j in range(nfc + 1):
                u = j / nfc
                a = aN * u * sg
                pf, po = along(fold, u), along(cout, u)
                hgt = 0.013 + 0.015 * step(u * 1.1)
                Fo = neck(a, 0.0105 + 0.002 * u, hgt)
                O = lf[k](along(np.array(F["collar_lift"][k], float), u), np.array(over + 0.0012))
                out = neck(a, 1.0, 0.0) - neck(a, 0.0, 0.0)
                lst.append(dict(B=neck(a, 0.0065, 0.001), F=Fo, O=O, PFf=pf, POf=po, wf=1.0, out=out))
            cl[k] = lst
        th = np.linspace(-aN, -(2 * np.pi - aN), nbc + 1)[1:-1]
        mid = []
        for j, a in enumerate(th):
            u = (j + 1) / nbc
            pf, po = along(np.array(B["collar_fold"])[::-1], u), along(np.array(B["collar_outer"])[::-1], u)
            out = neck(a, 1.0, 0.0) - neck(a, 0.0, 0.0)
            mid.append(dict(B=neck(a, 0.0065, 0.001), F=neck(a, 0.0125, 0.028 + 0.004 * np.sin(np.pi * u)), O=lb(along(np.array(B["collar_lift"])[::-1], u), np.array(over + 0.0015)),
                            PFb=pf, POb=po, wf=0.0, out=out))
        for k in (0, 1):
            e = cl[k][-1]
            e["PFb"], e["POb"] = (B["collar_fold"][-1], B["collar_outer"][-1]) if k == 0 else (B["collar_fold"][0], B["collar_outer"][0])
        mid[0]["PFf"], mid[0]["POf"] = cl[0][-1]["PFf"], cl[0][-1]["POf"]
        mid[-1]["PFf"], mid[-1]["POf"] = cl[1][-1]["PFf"], cl[1][-1]["POf"]
        panels.append(collar("collar", cl[0] + mid + cl[1][::-1], 3, nt, 0.0035, F))
    for x, y, r in F["buttons"]:
        panels.append(button(lf[0] if kind == "blazer" else lfa, x, y, r, scale, thick + 0.0004))
    if kind == "blazer":
        yA, yh = B["armhole"][0][0][1], B["hem"][0][-1][1]
        top = B["slit_top"] if "back" in photos else yh - BACK_DEFAULTS[kind]["slit_fraction"] * (yh - yA)
        rep["vent"] = {"top_photo_y": round(float(top), 1), "source": "back photo" if "back" in photos else "template default"}
        panels += slit(half[2:], B, top, 0.055, 0.0033, h)
    for p in panels:
        orient(p, body)
    return panels, rep


def orient(p, body):
    """Column order such that columns x rows points outwards."""
    n = p.normals()
    if p.info.get("view") == "collar":
        k = p.info["ns"] + 2
        c = p.X[:, :].mean((0, 1))
        ref = (p.X[k:] - np.array([0, -0.015, 0])) * [1, 1, 0]
        s = (n[k:] * ref).sum()
    elif p.ref is not None:
        s = (n * p.ref).sum()
    else:
        q = p.X[1:-1, 1:-1].reshape(-1, 3)
        s = (n[1:-1, 1:-1].reshape(-1, 3) * body.gap(q)[1]).sum()
    if s < 0:
        p.flip_cols()


def skirt(lm, photos, body, h, rep):
    cfg = CFG["skirt"]
    ph = photos["front"]
    z_top = 1.062
    waist = bf.girth(body.trunk, 1.045, 0.008)
    prof = lambda P, y: P.outline(1, y) - P.outline(0, y)
    yw = ph.y0 + 60
    scale = (waist + 2 * np.pi * 0.0055) / (2 * prof(ph, yw))
    y1 = ph.y1 - 26
    z_hem = z_top - (y1 - ph.y0) * scale
    rep["metres_per_pixel"], rep["garment_height_m"], rep["side_hem_z_m"] = round(float(scale), 7), round(float(z_top - z_hem), 4), round(float(z_hem), 4)
    rep["scale_rule"] = "photo waistband width x 2 = waist girth of the mannequin plus 5.5 mm ease; length and hip width follow from the same scale"
    grid = np.arange(z_hem - 0.03, z_top + 0.021, 0.01)
    R = Rings(body.trunk, grid, 0.008, smooth_g=1.2, smooth_phi=6.0)
    body_g = R.girth()
    R.fall(0.0, 0.80)  # a pencil skirt hangs from the hip; it does not follow the legs
    R.rise(0.09, 0.74)
    R.h = gaussian_filter1d(R.h, 1.5, axis=0, mode="nearest")
    y_of = ph.y0 + (z_top - grid) / scale
    want = 2 * prof(ph, np.clip(y_of, ph.y0 + 30, y1 - 10)) * scale
    e = np.clip((want - R.girth()) / (2 * np.pi), *cfg["ease"])
    e = np.where(grid > 1.0, np.minimum(e, 0.0062), e)
    e = gaussian_filter1d(e, 2.5, mode="nearest")
    tab = R.curves(e)
    for z, name in ((1.05, "waist"), (0.76, "hip"), (z_hem + 0.02, "hem")):
        i = np.searchsorted(grid, z)
        rep[f"{name}_girth_m"] = {"body": round(float(body_g[i]), 3), "photo_flat_x2": round(float(want[i]), 3), "garment": round(float(R.girth()[i] + 2 * np.pi * e[i]), 3)}
    panels = []
    nr, nc = seg((0, z_hem), (0, z_top), h), seg((0, 0), (0, 0.25), h)
    for view, k, sg in (("front", 0, -1), ("front", 1, 1), ("back", 0, 1), ("back", 1, -1)):
        P0 = photos.get(view, ph)
        cx = lm[view]["axis"] if view in photos else lm["front"]["axis"]
        bot = P0.y1 - 26
        u, v = np.linspace(0, 1, nc + 1), np.linspace(0, 1, nr + 1)
        # rows straight in cloth: the photo's waist edge dips at the centre, and so does the 3D edge
        xs = lambda y: P0.outline(k, y) + (13 if k == 0 else -13)
        yt_side = P0.y0 + 26
        xx = np.linspace(P0.x0 + 40 + 0.13 * (P0.x1 - P0.x0), P0.x1 - 40 - 0.13 * (P0.x1 - P0.x0), 60)
        fit = np.polyfit(xx - cx, P0.edge_y(xx, True), 4)
        ytop = lambda x: np.polyval([fit[0], 0, fit[2], 0, fit[4]], x - cx) + 10  # symmetric waist curve, no hook or notch
        P = np.zeros((nr + 1, nc + 1, 2))
        for j in range(nc + 1):
            xt = xs(yt_side + 14) + (cx - xs(yt_side + 14)) * u[j]
            yt = max(ytop(xt), P0.y0 + 7)
            yy = bot + (yt - bot) * v
            side = xs(np.clip(yy, yt_side, bot - 6))
            P[:, j, 1] = yy
            P[:, j, 0] = side + (cx - side) * u[j]
        yt_ref = P[-1, 0, 1]
        z = z_top - (P[..., 1] - yt_ref) / (bot - yt_ref) * (z_top - z_hem)
        f = 0.5 * u if k == 0 else 1 - 0.5 * u
        xy = R.look(tab[0 if view == "front" else 1], z, np.broadcast_to(f, z.shape))
        X = np.dstack([xy, z])
        X[:, -1, 0] = 0
        p = Panel(f"{view}_{'LR'[k]}", X, {view: P}, main=True, view=view, k=k, sg=sg, nl=nr)
        band = step(((z_top - (P[..., 1] - yt_ref) * scale) - (z_top - 0.0415)) / 0.003)
        orient(p, body)
        nrm = p.normals()
        b2 = band if not p.info.get("flipped") else band[:, ::-1]
        p.X = p.X + nrm * (b2 * 0.0008)[..., None] * [1, 1, 0]
        panels.append(p)
    # weld the seams exactly again after the waistband offset
    for a, b, ca, cb in ((0, 3, 0, 0), (1, 2, 0, 0), (0, 1, -1, -1), (2, 3, -1, -1)):
        pa, pb = panels[a], panels[b]
        ia, ib = (c if not p.info.get("flipped") else (-1 if c == 0 else 0) for c, p in ((ca, pa), (cb, pb)))
        m = (pa.X[:, ia] + pb.X[:, ib]) / 2
        if ca == -1:
            m[:, 0] = 0
        pa.X[:, ia] = pb.X[:, ib] = m
    B = lm["back"]
    P0 = photos.get("back", ph)
    yh, yt = P0.y1 - 26, P0.y0
    top = B["slit_top"] if "back" in photos else yh - BACK_DEFAULTS["skirt"]["slit_fraction"] * (yh - yt)
    rep["kick_slit"] = {"top_photo_y": round(float(top), 1), "source": "back photo" if "back" in photos else "template default"}
    panels += slit(panels[2:], {"axis": lm["back"]["axis"] if "back" in photos else lm["front"]["axis"]}, top, 0.07, 0.0024, h)
    for p in panels[4:]:
        orient(p, body)
    return panels


def seams_side(p):
    """Column index of the side seam (or armhole) edge."""
    return 0 if not p.info.get("flipped") else -1


def triangles(panels, rects=None):
    """Concatenated vertices, triangles, corner grids; rects: panel name -> (u0, v0, u1, v1) in the atlas."""
    V, T, UV, M, main, off = [], [], [], [], [], 0
    for p in panels:
        r, c = p.X.shape[:2]
        i = np.arange(r * c).reshape(r, c) + off
        a, b, d, e = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]
        x = p.X
        short = np.linalg.norm(x[:-1, :-1] - x[1:, 1:], axis=2) <= np.linalg.norm(x[:-1, 1:] - x[1:, :-1], axis=2)
        t = np.where(short[..., None, None], np.stack([np.stack([a, b, d], -1), np.stack([a, d, e], -1)], 2), np.stack([np.stack([a, b, e], -1), np.stack([b, d, e], -1)], 2))
        T.append(t.reshape(-1, 3))
        V.append(p.X.reshape(-1, 3))
        u0, v0, u1, v1 = rects[p.name] if rects else (0, 0, 1, 1)
        g = np.dstack(np.meshgrid(np.linspace(u0, u1, c), np.linspace(v0, v1, r)))
        UV.append(g.reshape(-1, 2)), M.append(metric(p).reshape(-1, 2)), main.append(np.full(r * c, p.main))
        off += r * c
    T, UV, M = np.concatenate(T), np.concatenate(UV), np.concatenate(M)
    return np.concatenate(V), T, UV[T], M[T], np.concatenate(main)


def metric(p):
    """Cloth coordinates in metres: arc length across (from the middle column) and along the columns (mean row length)."""
    X = p.X
    du = np.linalg.norm(np.diff(X, axis=1), axis=2)
    u = np.concatenate([np.zeros((len(X), 1)), np.cumsum(du, 1)], 1)
    ref = 0 if p.info.get("flipped") else -1
    if p.info.get("view") == "sleeve":
        ref = X.shape[1] // 2
    u = u - u[:, ref][:, None]
    dv = np.linalg.norm(np.diff(X, axis=0), axis=2)
    v = np.concatenate([np.zeros((1, X.shape[1])), np.cumsum(dv, 0)], 0)
    return np.dstack([u, v])
