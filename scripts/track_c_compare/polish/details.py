"""Raised pieces of blazer and trousers with real thickness, free edges and undersides: lapels, collar, pocket flaps, welts, buttons, vent underlap.
Adapted from Part 4 phase25/jacket_finish.py (sheet, trims), where the lapel edge was closed down to the cloth; here a gap stays open below it."""
import numpy as np
import warp as wp
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter1d

import finish as fi
import jacket_finish as jf
from grid import smooth

T, LAPEL_T, FLAP_T = jf.T, 0.0030, 0.0030
LAPEL_LIFT, COLLAR_LIFT, FLAP_LIFT = 0.0055, 0.0020, 0.0050      # m, free edge above the cloth below it
M, VY, CX = jf.M, jf.VY, jf.CX


class Parts(jf.Parts):
    def __init__(self):
        super().__init__()
        self.wall = []

    def grid(self, *a, **k):
        super().grid(*a, **k)
        self.wall.append(False)

    def rim(self, *a):
        super().rim(*a)
        self.wall[-1] = True

    def slab(self, name, low, nrm, h, uv, sides=("r0", "r1", "c0", "c1"), under=True, mat="cloth"):
        """Free cloth of thickness h whose lower face is `low`."""
        top = low + nrm * h
        self.grid(top, uv, nrm, name, mat)
        if under:
            self.grid(low, uv, -nrm, name + "_under", mat)
        for s in sides:
            e = {"r0": (0, slice(None)), "r1": (-1, slice(None)), "c0": (slice(None), 0), "c1": (slice(None), -1)}[s]
            i = {"r0": (1, slice(None)), "r1": (-2, slice(None)), "c0": (slice(None), 1), "c1": (slice(None), -2)}[s]
            self.rim(top[e], low[e], uv[e], jf.outward(top[e], top[i]), name)


def sheet(R, N, s, g, mesh, dev, width=0.081, dw=0.003, rounds=140):
    """jf.sheet with a lapel that stands off towards its free edge (LAPEL_LIFT) instead of lying flat."""
    t = np.gradient(R, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    D = np.cross(t, N)
    mid, h = (g[0] + g[1]) / 2, (g[1] - g[0]) / 2 - jf.GORGE_DROP
    q = np.clip(np.abs(s - mid) / h, 0, 3)
    b = np.interp(q, [0, 0.35, 0.65, 0.92, 1.15], [0.45, 0.75, 1.0, 0.5, 0.0])[:, None]
    D = gaussian_filter1d(D + b * N, 11, axis=0, mode="nearest")
    D -= (D * t).sum(1, keepdims=True) * t
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    w = np.arange(0, width + dw / 2, dw)
    ends = smooth(np.minimum(s, s[-1] - s) / 0.05)[:, None]
    lapel = smooth((q - 0.95) / 0.25)[:, None]
    lift = T + 0.0012 * (0.25 + 0.75 * ends) + 0.0030 * ends * np.sin(np.pi * np.clip(w / 0.075, 0, 1)) ** 0.8
    lift = lift + ends * (COLLAR_LIFT + (LAPEL_LIFT - COLLAR_LIFT) * lapel) * np.clip(w / 0.065, 0, 1.1) ** 1.5
    S = R[:, None] + D[:, None] * w[None, :, None] + N[:, None] * lift[..., None]
    first, ends_ = S[:, 0].copy(), S.copy()
    for k in range(rounds):
        A = S.copy()
        A[1:-1, 1:-1] = 0.4 * S[1:-1, 1:-1] + 0.2 * (S[2:, 1:-1] + S[:-2, 1:-1]) + 0.1 * (S[1:-1, 2:] + S[1:-1, :-2])
        A[1:-1, -1] = 0.5 * S[1:-1, -1] + 0.25 * (S[2:, -1] + S[:-2, -1])
        A[:, 1:] = gaussian_filter1d(A[:, 1:], 2.0, axis=0, mode="nearest")
        S = A
        gap, away = jf.height(S.reshape(-1, 3), mesh, dev)
        gap, away = gap.reshape(lift.shape), away.reshape(S.shape)
        d = (lift - T) - gap
        S += np.where(d > 0, np.minimum(d, 0.004), np.maximum(0.25 * d, -0.0008) * (gap < 0.05))[..., None] * away
        S[:, 0] = first
        S[[0, -1]] = ends_[[0, -1]]
        for j in range(1, len(w)):
            e = S[:, j] - S[:, j - 1]
            S[:, j] = S[:, j - 1] + e * (dw / np.maximum(np.linalg.norm(e, axis=1), 1e-9))[:, None]
    gap, away = jf.height(S.reshape(-1, 3), mesh, dev)
    S += (np.maximum(0.0006 - gap, 0)[:, None] * away).reshape(S.shape)
    n = np.cross(np.gradient(S, axis=0), np.gradient(S, axis=1))
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-12)
    n *= np.sign((n[:, 1] * N).sum())
    f = lambda a: RegularGridInterpolator((s, w), a, bounds_error=False, fill_value=None)
    return f(S), f(n), D


def button(parts, c, n, ex, r, name, seg, base, tall):
    """Turned horn: raised rounded rim, sunk centre, visible side. The four holes are drawn in its occlusion."""
    rr = np.array([0, 0.40, 0.58, 0.70, 0.82, 0.93, 1.0, 1.0, 0.94])
    hh = np.array([0.62, 0.62, 0.68, 0.92, 1.0, 0.94, 0.72, 0.30, 0.0]) * tall
    a = np.linspace(0, 2 * np.pi, seg + 1)
    ex = ex - n * (ex @ n)
    ex /= np.linalg.norm(ex)
    ey = np.cross(n, ex)
    u, w = rr[:, None] * np.cos(a), rr[:, None] * np.sin(a)
    p = c + r * (u[..., None] * ex + w[..., None] * ey) + (base + hh)[:, None, None] * n
    k = np.array([0, 0.40, 0.58, 0.70, 0.82, 0.93, 1.0, 1.06, 1.12])[:, None]                 # the side gets its own ring in the layout
    parts.grid(p, r * np.stack([k * np.cos(a), k * np.sin(a)], -1), np.broadcast_to(n, p.shape) + 0.3 * (p - c) / r, name, "horn", closed=True)


def blazer(P, X, N, dev):
    V, F = X + N * T, jf.triangles(P)
    mesh = wp.Mesh(points=wp.array(V.astype(np.float32), dtype=wp.vec3, device=dev), indices=wp.array(F.ravel().astype(np.int32), dtype=int, device=dev))
    S, out = jf.Surface(P, X, N), Parts()
    R, RN, s, g = jf.roll_line(P, X, N)
    f, fn, D = sheet(R, RN, s, g, mesh, dev)
    lap, col = jf.outlines(g[0], g[1] - g[0], True)
    at = lambda q, x: np.stack([np.interp(q, s, x[:, k]) for k in range(3)], -1)
    for name, G in (("lapel_left", lap), ("lapel_right", lap), ("collar", col)):
        q = (g[0] + G[..., 0]) if name != "lapel_right" else (g[1] - G[..., 0])
        pt = np.stack([q, G[..., 1]], -1)
        p, n = f(pt), fn(pt)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        grow = smooth(np.minimum(q, s[-1] - q) / 0.045)
        h = LAPEL_T * (0.08 + 0.92 * grow)
        if name == "collar":
            h = h * 1.12                                                                      # the collar lies over the lapel at the gorge: its edge stays visible
        top = p + n * h[..., None]
        q0, d0, n0, r0 = q[:, 0], at(q[:, 0], D), at(q[:, 0], RN), at(q[:, 0], R)
        d0 /= np.linalg.norm(d0, axis=1, keepdims=True)
        bulge = (0.0002 + 0.0032 * grow[:, 0])[:, None]
        full = ((top[:, 0] - r0) * n0).sum(1, keepdims=True)
        roll = [r0 + n0 * full * a - d0 * bulge * b for a, b in ((0.95, 0.42), (0.80, 0.80), (0.50, 1.0), (0.18, 0.75))][::-1]
        roll = [r0 - n0 * 0.0003 + d0 * 0.0012] + roll
        w0 = np.array([-0.0085, -0.0066, -0.0048, -0.0030, -0.0014])
        whole = np.concatenate([np.stack(roll, 1), top], 1)
        nn = np.concatenate([np.stack([n0 - 2 * d0 if j else -d0 for j in range(len(roll))], 1), n], 1)
        uv = np.concatenate([np.stack([np.broadcast_to(w0, (len(q0), len(w0))), np.repeat(G[:, :1, 0], len(w0), 1)], -1), G[..., ::-1]], 1)
        out.grid(whole, uv, nn, name)
        out.grid(p, G[..., ::-1], -n, name + "_under")
        for a, b, i in [(slice(None), -1, -2)] + ([(-1, slice(None), -2)] if name != "collar" else [(0, slice(None), 1), (-1, slice(None), -2)]):
            e, j = (a, b), (a, i) if isinstance(a, slice) else (i, b)
            out.rim(top[e], p[e], G[e][..., ::-1], jf.outward(top[e], top[j]), name)
    for sd in ("right", "left"):
        n = f"front_{sd}"
        q = jf.FLAP if sd == "right" else jf.FLAP * [-1, 1] + [2 * CX, 0]
        c = q.mean(0)
        base = S.photo(c, n)
        loc = (q - c) * [M * 1.10, -M * VY]
        loc = loc if sd == "right" else loc[[1, 0, 3, 2]]
        nv = 11
        x = jf.rounded(base + loc, 19, nv, 0.017)
        p, m = S.at(n, x)
        v = np.linspace(0, 1, nv)[:, None, None]
        out.slab(f"flap_{sd}", p + m * (T + 0.0003 + FLAP_LIFT * v ** 1.4), m, FLAP_T, x - base)
        j = np.array([loc[0] + [0, 0.0062], loc[1] + [0, 0.0062], loc[1] + [0, 0.0004], loc[0] + [0, 0.0004]])       # the jet above the flap: a rolled strip
        x = jf.rounded(base + j, 15, 5, 0.0004)
        p, m = S.at(n, x)
        out.grid(p + m * (T + np.array([-0.0002, 0.0014, 0.0019, 0.0014, -0.0002]))[:, None, None], x - base, m, f"jet_{sd}")
    c = jf.WELT.mean(0)
    base = S.photo(c, "front_left")
    x = jf.rounded(base + (jf.WELT - c) * [M * 1.10, -M * VY], 13, 6, 0.0015)
    p, m = S.at("front_left", x)
    lift = np.array([0.0016, 0.0013, 0.0009, 0.0006, 0.0003, 0.0001])[:, None, None]          # sewn at the lower edge, open at the top
    out.slab("welt", p + m * (T + lift), m, 0.0026, x - base)
    for x, y, r in jf.FRONT_BUTTONS:
        q = S.photo([x, y], "front_right")
        p, m = S.at("front_right", np.array([q, q + [0.006, 0]]))
        button(out, p[0], m[0], p[1] - p[0], r * M * 1.05, "button", 32, T + 0.0004, 0.0044)
    for sd, sg in (("left", 1), ("right", -1)):
        fl = P["flat"][f"sleeve_{sd}"]
        for k in range(4):
            q = np.array([sg * jf.CUFF_ROW[0], fl[-1, 0, 1] + jf.CUFF_ROW[1] + k * jf.CUFF_ROW[2]])
            p, m = S.at(f"sleeve_{sd}", np.array([q, q + [0.005, 0]]))
            button(out, p[0], m[0], p[1] - p[0], jf.CUFF_ROW[3], "cuff_button", 22, T + 0.0003, 0.0032)
    l, m = P["ids"]["back_left"][:, 0], P["ids"]["back_right"][:, 0]                           # vent underlap, as in Part 4
    rows = np.flatnonzero(l != m)
    rows = np.r_[rows, rows[-1] + 1]
    a, b, na = X[m[rows]], X[l[rows]], (N[m[rows]] + N[l[rows]]) / 2
    e = np.array([1.0, 0, 0]) - na * na[:, :1]
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    reach = np.linalg.norm(b - a, axis=1) + 0.018
    x = a[None] + e[None] * (np.linspace(0, 1, 6)[:, None] * (reach + 0.008) - 0.008)[..., None] - na[None] * 0.0016
    y = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]
    out.grid(x, np.stack([np.linspace(0, 1, 6)[:, None] * (reach + 0.008), np.broadcast_to(y, (6, len(y)))], -1), np.broadcast_to(na, x.shape), "vent")
    return out


def trousers(P, X, N, dev):
    """Belt loops, waist button, and buttoned double-welt pockets on the back."""
    th, out = 0.0018, Parts()
    for i, (side, cx) in enumerate(fi.LOOPS):
        s = np.array([-1, -1, -0.80, 0, 0.80, 1, 1]) * fi.LOOP_W / 2
        hs = np.array([-0.0004, 0.6, 1, 1, 1, 0.6, -0.0004]) * np.r_[1, [fi.LOOP_H] * 5, 1]
        t = np.r_[0, np.linspace(0, 1, 14), 1]
        ht = np.r_[-0.0004, 0.35, 0.8, np.ones(10), 0.8, 0.35, -0.0004]
        VV, SS = np.meshgrid(fi.LOOP_V[0] + t * (fi.LOOP_V[1] - fi.LOOP_V[0]), s, indexing="ij")
        p, n = fi.surface_at(P, X, N, side, cx + SS, VV)
        m = n[:, 3:4]
        ac = p[:, -1:] - p[:, :1]
        ac /= np.linalg.norm(ac, axis=2, keepdims=True)
        h = np.minimum(hs[None, :], np.where(ht[:, None] < 0, -0.0004, ht[:, None] * fi.LOOP_H))
        out.grid(p[:, 3:4] + ac * SS[..., None] + m * (th + h)[..., None], np.stack([SS + np.array([-1, 0, 0, 0, 0, 0, 1]) * 0.002, VV + np.r_[-0.002, 0 * t[1:-1], 0.002][:, None]], -1), np.broadcast_to(m, p.shape), f"loop_{i}")
    for side, cx, cv, r in fi.BUTTONS:
        c, n = fi.surface_at(P, X, N, side, np.array([cx, cx + 0.006]), np.array([cv, cv]))
        button(out, c[0], n[0], c[1] - c[0], r, "button", 26, th + (0.0002 if side == "front" else 0.0022), 0.0030)
    for k, x0 in enumerate((-0.1109, 0.1109)):
        for j, (v0, v1) in enumerate(((-0.0915, -0.0855), (-0.0988, -0.0925))):
            u, v = np.meshgrid(np.linspace(x0 - 0.064, x0 + 0.064, 29), np.linspace(v1, v0, 5))
            p, n = fi.surface_at(P, X, N, "back", u, v)
            h = np.array([0.0002, 0.0017, 0.0022, 0.0017, 0.0002])[:, None] * smooth((0.064 - np.abs(u - x0)) / 0.004) ** 0.5 - 0.0002
            out.grid(p + n * (th + h)[..., None], np.stack([u, v], -1), n, f"pocket_{k}{j}")
    return out


def pack(parts, size=1024, pad=6):
    """Shelf layout of every named piece at one density. Returns pixel boxes and uv0 per piece grid."""
    lo, hi = {}, {}
    for n, uv in parts.uv:
        lo[n], hi[n] = np.minimum(lo.get(n, 9), uv.min(0)), np.maximum(hi.get(n, -9), uv.max(0))
    for d in np.arange(4000, 300, -25.0):
        x = y = pad
        row, box, ok = 0, {}, True
        for n in sorted(lo, key=lambda n: -(hi[n] - lo[n])[1]):
            w, h = (hi[n] - lo[n]) * d
            if x + w + pad > size:
                x, y, row = pad, y + row + pad, 0
            if y + h + pad > size or w + 2 * pad > size:
                ok = False
                break
            box[n] = (x, y)
            x, row = x + w + pad, max(row, h)
        if ok:
            break
    assert ok, "details do not fit"
    uv0 = [np.stack([box[n][0] + (uv[:, 0] - lo[n][0]) * d, box[n][1] + (hi[n][1] - uv[:, 1]) * d], 1) / size for n, uv in parts.uv]
    return uv0, {n: dict(x=box[n][0], y=box[n][1], lo=lo[n], hi=hi[n], density=d) for n in box}


def as_parts(parts, cloth, horn, size=1024):
    """[(part dict, is wall)] with the occlusion layout in uv0 and metres in uv1."""
    uv0, box = pack(parts, size)
    out, off = [], np.cumsum([0] + [len(p) for p in parts.p])
    for i, q in enumerate(parts.q):
        q = q - off[i]
        P = parts.p[i]
        s = np.linalg.norm(P[q[:, 0]] - P[q[:, 2]], axis=1) <= np.linalg.norm(P[q[:, 1]] - P[q[:, 3]], axis=1)
        t = np.where(s[:, None, None], q[:, [[0, 1, 2], [0, 2, 3]]], q[:, [[0, 1, 3], [1, 2, 3]]]).reshape(-1, 3)
        n = parts.uv[i][0]
        out.append((dict(pos=P, nrm=parts.n[i], uv0=uv0[i], uv1=parts.uv[i][1] * [1, -1], tri=t, material=horn if "button" in n else cloth, name=n), parts.wall[i]))
    return out, box


def draw_holes(ao, box, size):
    """Four thread holes per button, and the worked buttonhole of the left lapel, as occlusion."""
    y, x = np.mgrid[0:size, 0:size] + 0.5
    for n, b in box.items():
        u, v = b["lo"][0] + (x - b["x"]) / b["density"], b["hi"][1] - (y - b["y"]) / b["density"]
        if "button" in n:
            r = b["hi"][0] / 1.12
            for i in (-1, 1):
                for j in (-1, 1):
                    ao = ao * (1 - 0.88 * smooth((0.115 * r + 0.6 / b["density"] - np.hypot(u - 0.21 * r * i, v - 0.21 * r * j)) * b["density"] / 1.2))
    return ao
