"""Fitting maths: torso/sleeve split, section-wise mapping onto the mannequin, signed-distance push-out, max-body transfer."""
import os
import sys

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from scipy.spatial import ConvexHull, cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import garment_common as gc  # noqa: E402
import mesh_ops as mo  # noqa: E402

# loose: how far cloth may stand off the body per side before a section is narrowed (metres). length: plausible garment height.
SLOTS = {
    "top": dict(ease=1.12, loose=0.045, sleeve_loose=0.028, length=(0.58, 0.72)),
    "outer": dict(ease=1.13, loose=0.040, sleeve_loose=0.028, length=(0.60, 0.74)),
    "skirt": dict(ease=1.04, loose=0.018, length=(0.45, 0.85)),
    "bottom": dict(ease=1.04, loose=0.018, length=(0.30, 1.05)),
}
step = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))


class Body(gc.BodyPreset):
    def __init__(self, preset):
        super().__init__(preset)
        self.tree = BVHTree.FromPolygons(self.v.tolist(), self.quads.tolist())
        names = np.array(self.joint_names)
        self.surf_dom = names[self.dom]
        self.is_arm = np.array([("arm" in d or "elbow" in d or "hand" in d) for d in self.surf_dom])
        s = self.surface
        self.trunk = self.v[s[~self.is_arm[s] & (self.surf_dom[s] != "head")]]
        self.kd = cKDTree(self.v[s])

    def joint(self, n):
        return self.joints[self.joint_names.index(n)]

    def gap(self, p):
        """Signed distance to the skin and outward direction for every point."""
        d, n = np.empty(len(p)), np.empty((len(p), 3))
        for i, q in enumerate(p):
            loc, nrm, _, dist = self.tree.find_nearest(Vector(q))
            r = np.subtract(q, loc)
            s = 1.0 if r @ np.array(nrm) >= 0 else -1.0
            d[i] = s * dist
            n[i] = s * r / dist if dist > 1e-3 else nrm
        return d, n


# --- cross sections ---------------------------------------------------------------------------------------------------
def girth(p, z, band=0.012):
    s = p[np.abs(p[:, 2] - z) < band][:, :2]
    return ConvexHull(s).area if len(s) > 8 else np.nan


def extents(p, h, grid, band, smooth):
    """Centre and half-width of two coordinates p[:, :2] in slabs of h. Gaps are interpolated."""
    out = np.full((len(grid), 4), np.nan)
    for i, g in enumerate(grid):
        s = p[np.abs(h - g) < band]
        if len(s) >= 12:
            lo, hi = np.quantile(s, 0.01, 0), np.quantile(s, 0.99, 0)
            out[i] = np.r_[(lo + hi) / 2, (hi - lo) / 2]
    ok = ~np.isnan(out[:, 0])
    if not ok.any():
        raise RuntimeError("no cross-section found")
    out = np.stack([np.interp(grid, grid[ok], out[ok, k]) for k in range(4)], 1)
    return gaussian_filter1d(out, smooth / np.median(np.diff(grid)), axis=0, mode="nearest")


class Curve:
    """Table over a grid, linear interpolation, constant outside."""

    def __init__(self, grid, val):
        self.g, self.v = grid, np.asarray(val)

    def __call__(self, x):
        return np.stack([np.interp(x, self.g, c) for c in self.v.T], 1) if self.v.ndim == 2 else np.interp(x, self.g, self.v)


# --- torso and sleeves ------------------------------------------------------------------------------------------------
def pieces_below(m, H, z1):
    """Highest level under which torso and both sleeves are separate pieces of the mesh."""
    v, e = m.v, m.edges()[0]
    for z in np.linspace(z1 - 0.15 * H, z1 - 0.93 * H, 79):
        low = v[:, 2] < z
        lab = mo.components(len(v), e[low[e].all(1)])
        ids, cnt = np.unique(lab[low & (v[:, 2] > z - 0.03 * H)], return_counts=True)
        x = {i: np.median(v[low & (v[:, 2] > z - 0.03 * H) & (lab == i), 0]) for i, c in zip(ids, cnt) if c > 12}
        ids = [i for i in x if np.ptp(v[low & (lab == i), 2]) > 0.03 * H]
        mid = min(ids, key=lambda i: abs(x[i]), default=None)
        left, right = [i for i in ids if x[i] > 0.1 * H], [i for i in ids if x[i] < -0.1 * H]
        if mid is not None and abs(x[mid]) < 0.08 * H and left and right:
            return z, np.where(low & np.isin(lab, left), 1, np.where(low & np.isin(lab, right), -1, 0))
    return None, None


def crease(v, z0, z1, H, guess):
    """|x| of the valley between torso and sleeve as a line a + b*z: thinnest place of the front-back depth in every slab."""
    zs, xs = [], []
    for z in np.linspace(z0, z1, 24):
        s = v[np.abs(v[:, 2] - z) < 0.012 * H]
        for sg in (1, -1):
            x = s[:, 0] * sg
            edge = np.arange(0.55 * guess, x.max() - 0.03 * H, 0.012 * H)
            if len(edge) < 6:
                continue
            depth = np.array([np.ptp(s[np.abs(x - c) < 0.01 * H, 1]) if (np.abs(x - c) < 0.01 * H).sum() > 3 else 0 for c in edge])
            i = 1 + depth[1:-1].argmin()
            if min(depth[:i].max(), depth[i:].max()) > depth[i] + 0.008 * H:
                zs.append(z), xs.append(edge[i])
    if len(xs) < 8:
        return None
    zs, xs = np.array(zs), np.array(xs)
    keep = np.ones(len(xs), bool)
    for _ in range(5):
        b, a = np.polyfit(zs[keep], xs[keep], 1)
        r = np.abs(xs - a - b * zs)
        keep = r < max(2.5 * np.median(r), 0.01 * H)
    return float(a), float(b), len(xs)


def split_sleeves(m, meta):
    """Label per vertex (0 torso, +1 / -1 sleeve) below the armpit, armpit z, torso half-width there, report.

    Where sleeve and torso are fused (hanging sleeves of a hanger photo), they are cut apart along the crease and both sides are closed."""
    v = m.v
    H, z1 = np.ptp(v[:, 2]), v[:, 2].max()
    f = meta["views"]["front"]
    frac = lambda z: round((z - (z1 - H)) / H, 3)
    z, label = pieces_below(m, H, z1)
    half = lambda lab, z: float(np.quantile(np.abs(v[(lab == 0) & (v[:, 2] < z) & (v[:, 2] > z - 0.05 * H), 0]), 0.99))
    if z is not None and z > z1 - 0.45 * H:
        return label, z, half(label, z), {"split": "mesh pieces", "armpit_height_fraction": frac(z)}
    za, tip = z1 - 0.36 * H, z if z is not None else z1 - 0.93 * H
    line = crease(v, tip + 0.02 * H, za, H, f["torso_width_below_armpit"] / 2 * H)
    rep = {"split": "crease line" if line else "photo line", "armpit_height_fraction": frac(za), "separate_below_fraction": frac(tip)}
    if line is None:
        line = (f["torso_width_below_armpit"] / 2 * H, 0.0, 0)
    fused = (v[:, 2] < za) & (v[:, 2] >= tip - 0.01 * H)
    side = np.where(np.abs(v[:, 0]) > line[0] + line[1] * v[:, 2], np.sign(v[:, 0]), 0).astype(int)
    label = np.where(fused, side, 0 if label is None else label)
    cross = (np.ptp(side[m.f], axis=1) != 0) & fused[m.f].any(1)
    xa = line[0] + line[1] * za
    before = m.v
    m.pick(~cross)
    loops = mo.ordered_loops(m)
    label = label[cKDTree(before).query(m.v)[1]]
    todo, extra, n = [], [], len(m.v)
    for l in loops:
        p = m.v[l]
        if np.linalg.norm(p - np.roll(p, 1, 0), axis=1).sum() < 0.15 * H or np.abs(np.abs(p[:, 0]) - line[0] - line[1] * p[:, 2]).max() > 0.12 * H:
            continue  # collar, cuff, hem
        a = (np.abs(p[:, 0]) > line[0] + line[1] * p[:, 2]).astype(int)
        a = (sum(np.roll(a, k) for k in range(-3, 4)) > 3).astype(int)
        jumps = np.flatnonzero(a != np.roll(a, 1))
        if len(jumps) == 0:
            todo.append(l)
        elif len(jumps) == 2:
            i, j = jumps
            A, B = l[i:j], np.r_[l[j:], l[:i]]
            k = 14  # underarm bridge from the front to the back end of the cut, shared by both patches
            t = np.linspace(0, 1, k + 2)[1:-1, None]
            bridge = np.arange(n + len(extra) * k, n + len(extra) * k + k)
            ends = (m.v[A[-1]] + m.v[B[0]]) / 2, (m.v[B[-1]] + m.v[A[0]]) / 2
            extra.append(ends[0] * (1 - t) + ends[1] * t)
            todo += [np.r_[A, bridge], np.r_[B, bridge[::-1]]]
    rep.update(faces_cut=int(cross.sum()), openings_closed=len(todo), patch_faces=mo.fill_loops(m, todo, np.concatenate(extra) if extra else None, blend=0.06 * H))
    # New vertices belong to the side of their neighbours.
    lab = np.zeros(len(m.v), int)
    lab[:n] = label
    known = np.zeros(len(m.v), bool)
    known[:n] = True
    A = mo.graph(len(m.v), m.edges()[0])
    for _ in range(200):
        if known.all():
            break
        s, c = A @ (lab * known).astype(float), A @ known.astype(float)
        new = ~known & (c > 0)
        lab[new] = np.sign(np.round(s[new] / c[new]))
        known |= new
    return lab, za, float(xa), rep


def sleeve_weight(m, label, za, xa):
    """0 torso, 1 sleeve, smooth across the armhole."""
    v = m.v
    w = np.where(v[:, 2] < za, np.abs(label), step((np.abs(v[:, 0]) - (xa - 0.06)) / 0.09)).astype(float)
    fixed = v[:, 2] < za - 0.035
    A = mo.graph(len(v), m.edges()[0])
    d = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    for _ in range(int(0.02 / np.median(np.linalg.norm(v[m.f[:, 0]] - v[m.f[:, 1]], axis=1)) * 4) + 4):
        w = np.where(fixed, w, 0.5 * w + 0.5 * (A @ w) / d)
    return w


class Sleeve:
    """Straight garment sleeve -> curved arm of the mannequin, section by section."""

    def __init__(self, v, sel, sgn, za, xa, z_top, body, slot, lo):
        self.sgn, s = sgn, v[sel]
        end = s[s[:, 2] < np.quantile(s[:, 2], 0.03)].mean(0)
        yc = np.median(v[(np.abs(v[:, 0] - sgn * xa) < 0.02) & (v[:, 2] > za), 1])
        self.G = np.array([sgn * xa, yc, (za + z_top) / 2 + 0.01])
        self.d = (end - self.G) / np.linalg.norm(end - self.G)
        self.g1, self.g2 = self.frame(self.d[None])
        t, q = self.local(s)
        self.L = float(np.quantile(t, 0.995))
        gt = np.arange(0, self.L + 0.01, 0.01)
        t0 = np.quantile(t, 0.02) + 0.03  # above this the slab also holds the sleeve head
        g = extents(q, t, gt[gt > t0], 0.008, 0.012)
        self.g = Curve(gt[gt > t0], g)
        side = "left" if sgn > 0 else "right"
        A, E, W = (body.joint(f"{side}_{j}") for j in ("arm", "elbow", "hand"))
        l1, l2 = np.linalg.norm(E - A), np.linalg.norm(W - E)
        self.arm_len = l1 + l2
        # The sleeve starts a little down the arm: a raised arm needs less cloth on top of the shoulder than a hanging sleeve has.
        self.s0 = 0.025
        r = (self.arm_len - self.s0) / self.L
        self.k = r if 0.75 < r < 1.35 else min(1.0, r)
        # Arm axis: joints, rounded at the elbow, then centred on the skin sections.
        gs = np.arange(0, self.arm_len + 0.02, 0.01)
        line = np.where((gs < l1)[:, None], A + gs[:, None] * (E - A) / l1, E + (gs - l1)[:, None] * (W - E) / l2)
        line = np.stack([gaussian_filter1d(np.r_[2 * c[0] - c[12:0:-1], c, 2 * c[-1] - c[-2:-14:-1]], 3)[12:-12] for c in line.T], 1)
        tan = np.gradient(line, axis=0)
        tan /= np.linalg.norm(tan, axis=1, keepdims=True)
        e1, e2 = self.frame(tan)
        arm = body.v[body.surface][np.isin(body.surf_dom[body.surface], [f"{side}_arm", f"{side}_elbow", f"{side}_hand"])]
        near = cKDTree(line).query(arm)[1]
        r = arm - line[near]
        b = extents(np.c_[(r * e1[near]).sum(1), (r * e2[near]).sum(1)], gs[near], gs, 0.012, 0.012)
        b[gs < 0.07] = b[np.searchsorted(gs, 0.07)]  # deltoid and armpit are not a tube
        fade = step(gs / 0.07)[:, None]
        self.axis, self.tan = Curve(gs, line + fade * (b[:, :1] * e1 + b[:, 1:2] * e2)), Curve(gs, tan)
        self.b = Curve(gs, b[:, 2:])
        self.lo, self.hi = lo, SLOTS[slot]["sleeve_loose"]

    @staticmethod
    def frame(t):
        e1 = np.array([0, 1.0, 0]) - t[:, 1:2] * t
        e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
        return e1, np.cross(t, e1)

    def local(self, p):
        q = p - self.G
        return q @ self.d, np.c_[q @ self.g1[0], q @ self.g2[0]]

    def __call__(self, p, panels=None):
        t, q = self.local(p)
        g = self.g(t)
        s = self.s0 + t * self.k
        want = np.clip(g[:, 2:], self.b(s) + self.lo, self.b(s) + self.hi)
        w = step((s - 0.02) / 0.10)[:, None]  # the sleeve head keeps its own size
        need = (self.b(s)[:, 0] + self.lo) / np.maximum(g[:, 2], 1e-3)
        c = q - g[:, :2]
        q = (q - w * g[:, :2]) * (1 + w * (want / np.maximum(g[:, 2:], 1e-3) - 1))
        if panels is not None:  # flat sleeve: front and back panel onto the two halves of an ellipse, as in map_torso
            n, relief = panels
            u = np.clip(np.abs(c[:, 1]) / np.maximum(g[:, 3], 1e-3), 0, 1)
            blown = np.sign(self.g1[0, 1]) * (n * (self.b(s)[:, 0] + self.lo + 0.4 * self.hi) * (1 - u ** 2.5) ** 0.4 + relief)
            k = step((s + 0.05) / 0.05) * step((need - 1.0) / 0.4)
            q[:, 0] = q[:, 0] * (1 - k) + blown * k
        tan = self.tan(s)
        tan /= np.linalg.norm(tan, axis=1, keepdims=True)
        e1, e2 = self.frame(tan)
        over = np.where(s < 0, s, np.where(s > self.arm_len, s - self.arm_len, 0))[:, None]
        return self.axis(s) + over * tan + q[:, :1] * e1 + q[:, 1:] * e2


def panels(v, f, edges):
    """For garments photographed flat: which panel a vertex belongs to (-1 front .. +1 back) and its relief in y without waves longer than about 3 cm."""
    A = mo.graph(len(v), edges)
    d = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    h = np.median(np.linalg.norm(v[f[:, 0]] - v[f[:, 1]], axis=1))
    n, y = mo.vertex_normals(v, f)[:, 1], v[:, 1]
    for i in range(int((0.03 / h) ** 2 * 1.5)):
        y = 0.5 * y + 0.5 * (A @ y) / d
        if i < (0.012 / h) ** 2 * 1.5:
            n = 0.5 * n + 0.5 * (A @ n) / d
    return np.clip(3 * n, -1, 1), v[:, 1] - y


def map_torso(v, w, body, slot, dz, lo, hem_free, panels=None):
    """Shift by dz, then scale every height section into [body + lo, body + loose] and centre it on the body."""
    p = v.copy()
    p[:, 2] += dz
    grid = np.arange(p[:, 2].min() - 0.01, p[:, 2].max() + 0.011, 0.01)
    t = w < 0.5
    g = extents(p[t][:, :2], p[t][:, 2], grid, 0.012, 0.015)
    # An edge is never level: the outermost sections hold only a part of the ring and look narrow and off-centre. Use the first whole ring
    # that the smoothing in extents() has not mixed with them (4 cm further in).
    pt = p[t]
    sector = ((np.arctan2(*(pt[:, :2] - np.median(pt[:, :2], 0)).T) / (2 * np.pi) + 0.5) * 16).astype(int) % 16
    whole = np.array([len(np.unique(sector[np.abs(pt[:, 2] - z) < 0.006])) == 16 for z in grid])
    near = np.flatnonzero(whole & (grid < grid[0] + 0.07))
    if len(near):
        k = min(near[0] + 4, len(grid) - 1)
        g[:k] = g[k]
    near = np.flatnonzero(whole & (grid > grid[-1] - 0.07))
    if len(near) and slot in ("skirt", "bottom"):
        k = max(near[-1] - 4, 0)
        g[k + 1:] = g[k]
    b = extents(body.trunk[:, :2], body.trunk[:, 2], np.clip(grid, 0.05, 1.42), 0.008, 0.012)
    loose = np.full(len(grid), SLOTS[slot]["loose"])
    if slot in ("skirt", "bottom"):
        waist, hip = 1.045, 0.78
        loose = np.interp(grid, [hem_free, hip - 0.12, hip, waist - 0.05, waist], [0.14, 0.06, loose[0], 0.010, lo + 0.002])
    # Free cloth below the hips hangs from the hips: it never narrows to a leg section.
    half = b[:, 2:].copy()
    want = np.clip(g[:, 2:], half + lo, half + loose[:, None])
    s = np.clip(want / np.maximum(g[:, 2:], 1e-3), 0.7, 1.5)
    s[:4], s[-3:] = s[4], s[-4]  # the last centimetres curl in raw meshes
    s = gaussian_filter1d(s, 2.0, axis=0, mode="nearest")
    ctr = b[:, :2].copy()
    if slot in ("skirt", "bottom", "top", "outer"):
        k = np.searchsorted(grid, 0.80)
        if 0 < k < len(grid):
            ctr[:k] = ctr[k] * 0.6 + ctr[:k] * 0.4  # do not follow the calves backwards
    ctr = gaussian_filter1d(ctr, 2.0, axis=0, mode="nearest")
    G, S, C = Curve(grid, g[:, :2]), Curve(grid, s), Curve(grid, ctr)
    q = p.copy()
    q[:, :2] = C(p[:, 2]) + (p[:, :2] - G(p[:, 2])) * S(p[:, 2])
    # A garment photographed flat has almost no depth. Scaling would blow up its folds, so front and back are moved apart onto an ellipse
    # and keep their relief.
    need = gaussian_filter1d((half[:, 1] + lo) / np.maximum(g[:, 3], 1e-3), 3.0, mode="nearest")
    flat = step((need - 1.35) / 0.4)
    if panels is not None and flat.max() > 0:
        n, relief = panels
        u = np.clip(np.abs(q[:, 0] - C(p[:, 2])[:, 0]) / np.interp(p[:, 2], grid, np.maximum(g[:, 2] * s[:, 0], 1e-3)), 0, 1)
        depth = np.interp(p[:, 2], grid, gaussian_filter1d(half[:, 1] + lo + 0.4 * loose, 2.0, mode="nearest"))
        blown = C(p[:, 2])[:, 1] + n * depth * np.maximum((1 - u ** 2.5) ** 0.4, 0.55 * np.clip(w / 0.3, 0, 1)) + relief  # an arm fills the armhole
        k = np.interp(p[:, 2], grid, flat) * (1 - step((p[:, 2] - p[:, 2].max() + 0.08) / 0.03))  # a collar has depth, and its two sides face both ways
        q[:, 1] = q[:, 1] * (1 - k) + blown * k
    return q, {"flat_garment_inflated_share": round(float((flat > 0.5).mean()), 3), "section_scale_x": [round(float(x), 3) for x in np.quantile(s[:, 0], [0, 0.5, 1])],
               "section_scale_y": [round(float(x), 3) for x in np.quantile(s[:, 1], [0, 0.5, 1])]}


# --- smooth displacement and push-out ---------------------------------------------------------------------------------
class Smoother:
    """Least squares: follow targets where weighted, smooth displacement elsewhere. Reach is in metres, so mesh density does not matter."""

    def __init__(self, v, f, reach=0.05):
        e = np.unique(np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1), axis=0)
        d = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
        A = mo.graph(len(v), e)
        self.L = (diags(np.asarray(A.sum(1)).ravel()) - A).tocsc()
        self.lam = (reach / max(np.median(d), 1e-4)) ** 2

    def __call__(self, u, w, weak=0.05, stiff=0.02):
        w = np.maximum(w, weak)
        return splu((diags(w) + self.lam * weak * stiff * 20 * self.L).tocsc()).solve(w[:, None] * u)


def rigid_blend(rest, p, f, free, rounds=20):
    """As-rigid-as-possible bend of the free vertices between the fixed ones: cloth turns with the arm instead of folding."""
    e = np.unique(np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1), axis=0)
    e = e[free[e].any(1)]
    use = np.unique(e)
    idx = np.full(len(rest), -1)
    idx[use] = np.arange(len(use))
    e, r, q, fr = idx[e], rest[use], p[use].copy(), free[use]
    A = mo.graph(len(use), e)
    L = (diags(np.asarray(A.sum(1)).ravel()) - A).tocsr()
    i, k = np.flatnonzero(fr), np.flatnonzero(~fr)
    lu = splu(L[i][:, i].tocsc())
    d = r[e[:, 0]] - r[e[:, 1]]
    for _ in range(rounds):
        g = q[e[:, 0]] - q[e[:, 1]]
        S = np.zeros((len(use), 3, 3))
        c = d[:, :, None] * g[:, None, :]
        np.add.at(S, e[:, 0], c), np.add.at(S, e[:, 1], c)
        U, _, Vt = np.linalg.svd(S)
        V = np.swapaxes(Vt, 1, 2)
        V[:, :, 2] *= np.sign(np.linalg.det(V @ np.swapaxes(U, 1, 2)))[:, None]
        R = V @ np.swapaxes(U, 1, 2)
        h = np.einsum("nij,nj->ni", (R[e[:, 0]] + R[e[:, 1]]) / 2, d)
        b = np.zeros_like(q)
        np.add.at(b, e[:, 0], h), np.add.at(b, e[:, 1], -h)
        q[i] = lu.solve(b[i] - L[i][:, k] @ q[k])
    out = p.copy()
    out[use] = q
    return out


def iron(p, v, f, sel, wavelength=0.07):
    """Removes waves shorter than wavelength (metres) from the displacement p inside sel: a thin-plate low-pass."""
    e = np.unique(np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1), axis=0)
    n, h = len(p), np.median(np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1))
    A = mo.graph(n, e)
    L = (diags(np.ones(n)) - diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A).tocsr()
    mu = (4 / (2 * np.pi * h / wavelength) ** 2) ** 2
    Q = (diags(np.ones(n)) + mu * (L.T @ L)).tocsr()
    i, k = np.flatnonzero(sel), np.flatnonzero(~sel)
    out = p.copy()
    out[i] = splu(Q[i][:, i].tocsc()).solve(p[i] - Q[i][:, k] @ p[k])
    return out


def body_side(body, p, f, depth_margin):
    """Skin vertices that stick through cloth (same test as /verify). Returns push vectors for the cloth vertices."""
    tree = BVHTree.FromPolygons(p.tolist(), f.tolist())
    lo, hi = p.min(0) - 0.02, p.max(0) + 0.02
    ids = body.surface[((body.v[body.surface] > lo) & (body.v[body.surface] < hi)).all(1)]
    u, n = np.zeros_like(p), 0
    for i in ids:
        q, d = Vector(body.v[i]), Vector(body.n[i])
        back = body.tree.ray_cast(q - d * 1e-4, -d, 0.6)[3]
        hit = tree.ray_cast(q, -d, (back if back else 0.15) / 2)
        if hit[0] is None:
            continue
        n += 1
        for k in f[hit[2]]:
            x = (hit[3] + depth_margin) * body.n[i]
            if x @ x > u[k] @ u[k]:
                u[k] = x
    return u, n


def push_out(p, f, body, lo, contact=None, hi=None, rounds=14, log=None):
    """Moves cloth to at least lo outside the skin with a smooth displacement; contact vertices are also drawn to within hi."""
    sm = Smoother(p, f)
    hist = []
    for it in range(rounds):
        g, n = body.gap(p)
        need = np.maximum(lo * 1.15 - g, 0) * (g < lo)
        if contact is not None:
            need = np.where(contact & (g > hi), -(g - (lo + hi) / 2) * 0.7, need)
        bad = int((g < lo - 2e-4).sum())
        hist.append(bad)
        if bad == 0 and np.abs(need).max() < 1.5e-3:
            break
        u = need[:, None] * n
        big = np.abs(need) > 1e-5
        d = sm(u, np.where(big, 1.0, 0.0))
        p = p + (d if it < rounds - 4 else np.where(big[:, None], u, 0.5 * d))
    skin, best = [], (np.inf, p)
    for _ in range(12):
        u, k = body_side(body, p, f, 0.6 * lo)
        skin.append(k)
        if k < best[0]:
            best = (k, p)
        if k == 0 or min(skin[-3:]) > 1.5 * best[0]:
            break
        u *= np.minimum(1, 0.02 / np.maximum(np.linalg.norm(u, axis=1), 1e-9))[:, None]  # small steps: a wrong hit must not tear the cloth
        big = (u ** 2).sum(1) > 0
        p = p + np.where(big[:, None], u, sm(u, big.astype(float)) * 0.7)
    p = best[1]
    if log is not None:
        log.update(cloth_vertices_too_close_per_round=hist, skin_vertices_through_cloth_per_round=skin)
    return p


def to_max(p, f, base, big, lo, log=None):
    """Cloth displacement base -> max body: the skin displacement nearby, spread smoothly, then the same push-out."""
    dist, near = base.kd.query(p, k=16)
    s = base.surface[near]
    w = np.exp(-((dist / (dist[:, :1] + 0.012)) ** 2) * 2)
    d = ((big.v - base.v)[s] * w[..., None]).sum(1) / w.sum(1, keepdims=True)
    d = Smoother(p, f, 0.04)(d, np.ones(len(p)))
    return push_out(p + d, f, big, lo, log=log)


def interpolate(src, val, dst, k=4):
    d, i = cKDTree(src).query(dst, k=k)
    w = 1 / np.maximum(d, 1e-6)
    return (val[i] * w[..., None]).sum(1) / w.sum(1, keepdims=True)
