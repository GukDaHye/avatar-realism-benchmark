"""The open blazer as a welded quad grid. numpy / scipy only.

A blazer is not flat cloth: canvas, pads and pressing give it a shape of its own. The rest shape here is therefore a tailored 3D FORM: a smooth convex
hull around everything worn below (both outfits, mirrored), widened by the ease and the shoulder pads, cut along the seams of the photo. Rest lengths and
pressed angles of the cloth come from the form, so the solver bends the jacket away from its shape only where gravity and contact ask for it.
`flat` (metres, photo frame: x from the centre line, y = 0 at the collar top, negative downwards) is the texture layout of each piece.

Pieces: front, back (two halves, open vent in the centre seam) and sleeve, left and right, and the collar stand. Lapels, collar fall, flaps, welt and buttons are laid on
the settled cloth afterwards (jacket_trims.py).
"""
import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from grid import add_quads, corners, smooth

H = 0.735                                    # garment height: collar top to the lowest point of the front (metres)
SIZE = dict(ease=0.0035, hps=(0.100, 0.004), shoulder_x=0.204, shoulder_z=1.366, armpit_z=1.052, hem_front_z=0.700, hem_side_z=0.735, hem_back_z=0.722, neck_back_drop=0.004,
            gap_button=0.100, button_y=0.565, vent=0.205, vent_open=0.0015, stand=0.031, stand_front=0.010, cuff=0.285, elbow=0.330, bicep=0.462, sleeve_end=-0.004)
GRID = dict(ns=30, na=22, nf=18, nb=12, nl=34, nc=8, nr=2)  # web level; the simulation level doubles every count. nf - nc columns end in the shoulder seam
# Opening edge of the photo, half gap in garment heights at depth y (garment_meta.json, mean of both sides), continued around the rounded front corner.
EDGE_Y = np.array([0.0, 0.0762, 0.1916, 0.3065, 0.4214, 0.508, 0.5651, 0.6229, 0.7095, 0.7955, 0.8532, 0.9103, 0.9392, 0.970, 0.9875])
EDGE_X = np.array([0.0777, 0.0783, 0.0667, 0.0522, 0.0381, 0.0289, 0.0252, 0.0280, 0.0368, 0.0485, 0.0608, 0.0783, 0.0888, 0.1072, 0.1235])


class Form:
    """Convex support body: F(p) = soft maximum over directions n of (n.p - h(n)); the jacket's inner face is F = ease."""

    def __init__(self, points, k=330.0, n=1800):
        i = np.arange(n) + 0.5
        z, a = 1 - 2 * i / n, np.pi * (1 + 5 ** 0.5) * i
        self.N = np.stack([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z], 1)
        p = points[ConvexHull(points).vertices]
        self.h, self.k = (p @ self.N.T).max(0), k

    def value(self, p):
        q = p.reshape(-1, 3)
        s = (q @ self.N.T - self.h) * self.k
        m = s.max(1, keepdims=True)
        w = np.exp(s - m)
        t = w.sum(1, keepdims=True)
        return ((m + np.log(t)) / self.k).reshape(p.shape[:-1]), (w / t @ self.N).reshape(p.shape)

    def ease(self, p):
        return np.full(p.shape[:-1], SIZE["ease"] + 0.006)

    def project(self, p, rounds=4):
        for _ in range(rounds):
            f, g = self.value(p)
            p = p - ((f - self.ease(p)) / (g * g).sum(-1))[..., None] * g
        return p

    def ray(self, o, d):
        """First point of the surface seen from far outside against direction d (from inside o outwards)."""
        o, d = np.broadcast_arrays(np.asarray(o, float), np.asarray(d, float))
        d = d / np.linalg.norm(d, axis=-1, keepdims=True)
        t = np.full(o.shape[:-1], 0.6)
        for _ in range(60):
            p = o + t[..., None] * d
            f, g = self.value(p)
            t = t - (f - self.ease(p)) / np.maximum((g * d).sum(-1), 0.25)
        return o + t[..., None] * d


def arc(P, n, start=0.0, stop=1.0):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    q = np.linspace(start, stop, n + 1) * s[-1]
    return np.stack([np.interp(q, s, P[:, k]) for k in range(P.shape[1])], 1)


def winslow(G):
    """One step of elliptic grid smoothing: unlike plain averaging it does not fold the cells at a sharp corner such as the armpit."""
    xi, et = (G[1:-1, 2:] - G[1:-1, :-2]) / 2, (G[2:, 1:-1] - G[:-2, 1:-1]) / 2
    dot = lambda p, q: (p * q).sum(-1, keepdims=True)
    al, be, ga = dot(et, et), dot(xi, et), dot(xi, xi)
    x = (al * (G[1:-1, 2:] + G[1:-1, :-2]) + ga * (G[2:, 1:-1] + G[:-2, 1:-1]) - be / 2 * (G[2:, 2:] - G[2:, :-2] - G[:-2, 2:] + G[:-2, :-2])) / (2 * (al + ga))
    return 0.4 * G[1:-1, 1:-1] + 0.6 * x


def panel(form, L, R, B, T, pit, rounds=600):
    """Grid (rows hem to top, columns L to R) between four curves, relaxed on the form: plain averaging, near the armpit elliptic smoothing."""
    v, u = np.linspace(0, 1, len(L))[:, None, None], np.linspace(0, 1, len(B))[None, :, None]
    G = (1 - u) * L[:, None] + u * R[:, None] + (1 - v) * B[None] + v * T[None] - ((1 - u) * (1 - v) * B[0] + u * (1 - v) * B[-1] + (1 - u) * v * T[0] + u * v * T[-1])
    G[1:-1, 1:-1] = form.project(G[1:-1, 1:-1], 12)
    for r in range(rounds):
        k = np.exp(-(np.linalg.norm(G[1:-1, 1:-1] - pit, axis=-1, keepdims=True) / 0.07) ** 2)
        G[1:-1, 1:-1] = k * winslow(G) + (1 - k) * (0.4 * G[1:-1, 1:-1] + 0.15 * (G[:-2, 1:-1] + G[2:, 1:-1] + G[1:-1, :-2] + G[1:-1, 2:]))
        if r % 15 == 14 or r == rounds - 1:
            G[1:-1, 1:-1] = form.project(G[1:-1, 1:-1], 1)
    return G


def half_gap(z, zt):
    """Worn half width of the opening at height z: the photo's curve, the fronts swung apart as on a person wearing it open."""
    y = np.interp(zt - z, [0, H], [0, 1])
    s, x = SIZE, np.interp(y, EDGE_Y, EDGE_X) * H
    bx = np.interp(s["button_y"], EDGE_Y, EDGE_X) * H
    top = s["hps"][0] - np.interp(0.045, EDGE_Y, EDGE_X) * H
    return x + np.interp(y, [0.0, 0.045, 0.20, 0.36, s["button_y"], 1], [top, top, 0.060, 0.080, s["gap_button"] - bx, s["gap_button"] - bx - 0.004])


def build(form, joints, refine=2):
    s, g = SIZE, {k: v * refine for k, v in GRID.items()}
    ns, na, nf, nb, nl, nc = (g[k] for k in ("ns", "na", "nf", "nb", "nl", "nc"))
    up = np.array([0, 0, 1.0])
    hps = form.ray([s["hps"][0], s["hps"][1], 1.2], up)
    zt = hps[2] + 0.045 * H                                                                 # height of the collar top
    # --- boundary curves, left side
    t = np.linspace(0, np.pi, 241)                                                          # armhole loop, bottom to top, seen from the side
    aim = np.array([0.100, 0, 1.20])
    st = form.ray(aim + [0, 0.006, 0], [s["shoulder_x"] - aim[0], 0, s["shoulder_z"] - aim[2]])
    zc, rz = (s["shoulder_z"] + s["armpit_z"]) / 2, (s["shoulder_z"] - s["armpit_z"]) / 2

    def hole(front):
        y0, y1, w = -0.012, 0.006, (0.093 if front else 0.080)
        f = np.sin(t) ** (0.80 if front else 0.86)
        y = (y0 + (y1 - y0) * (1 - np.cos(t)) / 2) + (-1 if front else 1) * w * f * (1 - 0.16 * smooth((t - 1.6) / 1.5))
        z = zc - rz * np.cos(t)
        return form.ray(np.stack([0 * y + aim[0], y, 0 * y + aim[2]], 1), np.stack([0 * y + s["shoulder_x"] - aim[0], 0 * y, z - aim[2]], 1))
    hf, hb = hole(True), hole(False)
    pit = (hf[0] + hb[0]) / 2
    hf[0] = hb[0] = pit
    hf[-1] = hb[-1] = st
    zs = np.linspace(1.0, 0.0, 61)
    ang_side = np.arctan2(pit[1] + 0.02, pit[0])
    dirs = lambda a: np.stack([np.cos(a), np.sin(a), 0 * a], -1)
    side = form.ray(np.stack([0 * zs, 0 * zs - 0.02, s["hem_side_z"] + (pit[2] - s["hem_side_z"]) * zs], 1), dirs(np.full(61, ang_side)))
    side += (pit - side[0]) * zs[:, None] ** 3
    side = side[::-1]                                                                       # hem to armpit
    y = np.linspace(EDGE_Y[-1], 0.045, 400)
    z = zt - y * H * (zt - s["hem_front_z"]) / H
    x = half_gap(z, zt)
    edge = form.ray(np.stack([x, 0 * x, z], 1), [0, -1, 0])
    k = smooth((y[::-1][:120] - 0.045) / 0.10)[::-1][:, None]                               # the last centimetres rise over the collar bone to the neck point
    tail = edge[-120:].copy()
    edge[-120:] = form.project(tail * k + (1 - k) * (hps + (tail - tail[-1]) * [1, 1.0, 1.0]), 6)
    edge[-1] = hps
    ia = int(np.argmin(abs(edge[:, 2] - pit[2])))
    A0, A1 = np.arctan2(edge[0][1] + 0.02, edge[0][0]), ang_side
    q = np.linspace(0, 1, 121)
    low = s["hem_front_z"]
    zh = low + (edge[0][2] - low) * (1 - q / 0.22).clip(0) ** 2 + (s["hem_side_z"] - low) * smooth((q - 0.16) / 0.84)
    hem_f = form.ray(np.stack([0 * q, 0 * q - 0.02, zh], 1), dirs(A0 + (A1 - A0) * q))
    hem_f[0], hem_f[-1] = edge[0], side[0]
    zb = s["hem_side_z"] + (s["hem_back_z"] - s["hem_side_z"]) * smooth(q)
    hem_b = form.ray(np.stack([0 * q, 0 * q - 0.02, zb], 1), dirs(A1 + (np.pi / 2 - A1) * q))
    hem_b[0] = side[0]
    sh = form.ray(np.stack([np.linspace(st[0], hps[0], 80), np.linspace(st[1], hps[1], 80), np.full(80, 1.15)], 1), up)
    sh += (st - sh[0]) * (1 - smooth(np.linspace(0, 1, 80) / 0.4))[:, None]
    sh[-1] = hps
    cb_top = form.ray([0, 0.0, hps[2] - s["neck_back_drop"] - 0.012], [0, 1, 0])
    a = np.linspace(0, np.pi / 2, 60)
    neck = np.stack([hps[0] * np.cos(a) ** 0.85, hps[1] + (cb_top[1] - hps[1]) * np.sin(a), hps[2] + (cb_top[2] - hps[2]) * np.sin(a) ** 1.2], 1)
    neck = form.project(neck, 6)
    neck[0], neck[-1, 0] = hps, 0
    cb = form.ray(np.stack([0 * zs, 0 * zs - 0.02, s["hem_back_z"] + (neck[-1, 2] - s["hem_back_z"]) * zs[::-1]], 1), [0, 1, 0])
    cb[-1] = neck[-1]
    hem_b[-1] = cb[0]
    # --- panels: columns from the front edge / centre back to the side
    ig = len(edge) - 1 - int(np.searchsorted(np.cumsum(np.linalg.norm(np.diff(edge[::-1], axis=0), axis=1)), 0.078))   # the last 78 mm of the edge belong to the neckline
    two = lambda c, i: np.concatenate([arc(c[:i + 1], ns), arc(c[i:], na)[1:]])
    outer = lambda h: np.concatenate([arc(side, ns), arc(h, na)[1:]])
    G = {"front": panel(form, two(edge[:ig + 1], ia), outer(hf), arc(hem_f, nf), np.concatenate([arc(edge[ig:], nc), arc(sh[::-1], nf - nc)[1:]]), pit)}
    ic = int(np.argmin(abs(cb[:, 2] - pit[2])))
    C = two(cb, ic)
    top_b = np.concatenate([arc(neck[::-1], nb), arc(sh[::-1], nf - nc)[1:]])
    G["back"] = panel(form, C, outer(hb), arc(hem_b[::-1], nf - nc + nb), top_b, pit)
    G["back"][:, 0, 0] = 0
    vent = np.clip((s["vent"] - np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]) / s["vent"], 0, 1)
    for c in range(nb):                                                                     # the slit stands open a little
        G["back"][:, c, 0] += s["vent_open"] * vent * (1 - c / nb) ** 2
    G["sleeve"] = sleeve(form, joints, s, G["front"][ns:, -1], G["back"][ns:, -1], nl)
    G["stand"] = stand(G, s, g, hps)
    return assemble(G, s, g, zt)


def sleeve(form, J, s, hf, hb, nl):
    """Rows from the armhole to the cuff; columns underarm -> front -> shoulder -> back -> underarm."""
    loop = np.concatenate([hf, hb[::-1][1:]])
    n = len(loop) - 1
    A, E, W = (np.array(J[f"left_{k}"]) for k in ("arm", "elbow", "hand"))
    W = W + (W - E) / np.linalg.norm(W - E) * s["sleeve_end"]
    la, lf = np.linalg.norm(E - A), np.linalg.norm(W - E)
    t = np.linspace(0, la + lf, 400)
    ax = np.where((t < la)[:, None], A + (E - A) * (t / la)[:, None], E + (W - E) * ((t - la) / lf)[:, None])
    for _ in range(900):                                                                     # a soft elbow
        ax[1:-1] = 0.5 * ax[1:-1] + 0.25 * (ax[:-2] + ax[2:])
    d = np.gradient(ax, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    u = np.cross(d, [0, 1.0, 0])
    u /= np.linalg.norm(u, axis=1, keepdims=True)                                            # up and outwards
    w = np.cross(d, u)                                                                      # to the front (-y)
    w *= -np.sign(w[:, 1:2])
    girth = np.interp(t, [0.16, 0.25, la + 0.09, la + lf], [s["bicep"], s["bicep"] - 0.004, s["elbow"], s["cuff"]])
    top = np.interp(t, [0.16, 0.24, la + 0.12, la + lf], [0.093, 0.099, 0.060, 0.037])      # sleeve above the arm axis
    for _ in range(300):
        for q in (girth, top):
            q[1:-1] = 0.5 * q[1:-1] + 0.25 * (q[:-2] + q[2:])
    r = girth / (2 * np.pi)
    cu, cw = r * (1.02 + 0.08 * smooth((girth - 0.36) / 0.08)), r * (0.98 - 0.08 * smooth((girth - 0.36) / 0.08))
    cen = ax + u * (top - cu)[:, None]
    # column angles: arc positions of the armhole loop, bottom = 0, front first
    c = np.r_[0, np.cumsum(np.linalg.norm(np.diff(loop, axis=0), axis=1))]
    m = n // 2
    ph = np.r_[np.pi * c[:m + 1] / c[m], np.pi + np.pi * (c[m + 1:] - c[m]) / (c[-1] - c[m])]

    tube = cen[:, None] - cu[:, None, None] * np.cos(ph)[:, None] * u[:, None] + cw[:, None, None] * np.sin(ph)[:, None] * w[:, None]
    bottom = (1 + np.cos(ph)) / 2
    i1 = np.searchsorted(t, 0.180 + 0.080 * bottom)                                         # the armhole leans: under the arm the tube starts further out
    col = np.arange(n + 1)
    R1 = tube[i1, col]
    L = np.linalg.norm(R1 - loop, axis=1)
    d0 = np.stack([np.ones(n + 1), 0 * ph, -0.12 * (1 - bottom) - 0.35 * bottom + 0.16 * np.exp(-((ph - np.pi) / 0.9) ** 2)], 1)  # the roll of the sleeve head
    d0 /= np.linalg.norm(d0, axis=1, keepdims=True)
    e0 = np.linspace(0, 1, 60)[:, None, None]
    h00, h10, h01, h11 = 2 * e0 ** 3 - 3 * e0 ** 2 + 1, e0 ** 3 - 2 * e0 ** 2 + e0, -2 * e0 ** 3 + 3 * e0 ** 2, e0 ** 3 - e0 ** 2
    capS = h00 * loop + h10 * (L[:, None] * d0) + h01 * R1 + h11 * (L[:, None] * d[i1])
    q = np.linspace(0, 1, 160)[1:, None]
    k = i1 + q * (len(t) - 1 - i1)
    k0 = np.minimum(k.astype(int), len(t) - 2)
    S = np.concatenate([capS, tube[k0, col] * (1 - (k - k0))[..., None] + tube[k0 + 1, col] * (k - k0)[..., None]])      # dense rows x columns
    out = np.stack([arc(S[:, k], nl) for k in range(n + 1)], 1)
    for _ in range(12):
        q = out.copy()
        q[1:-1, 1:-1] = 0.5 * out[1:-1, 1:-1] + 0.125 * (out[:-2, 1:-1] + out[2:, 1:-1] + out[1:-1, :-2] + out[1:-1, 2:])
        q[1:-1, 0] = q[1:-1, -1] = 0.5 * out[1:-1, 0] + 0.125 * (out[:-2, 0] + out[2:, 0] + out[1:-1, 1] + out[1:-1, -2])
        out = q
    return out


def stand(G, s, g, hps):
    """Collar stand: rows neckline to fold, columns from the left front over the back to the right front."""
    ns, na, nb, nc, nr = (g[k] for k in ("ns", "na", "nb", "nc", "nr"))
    half = np.concatenate([G["front"][-1, :nc + 1], G["back"][-1, :nb + 1][::-1][1:]])  # front edge up to the neck point, then to the centre back
    c = np.r_[0, np.cumsum(np.linalg.norm(np.diff(half, axis=0), axis=1))] / 1.0
    i = nc
    ht = np.where(np.arange(len(half)) <= i, s["stand_front"] + (0.026 - s["stand_front"]) * smooth(c / c[i]), 0.026 + (s["stand"] - 0.026) * smooth((c - c[i]) / (c[-1] - c[i])))
    inn = np.array([0, -0.004, 0]) - half * [1, 1, 0]
    inn /= np.linalg.norm(inn, axis=1, keepdims=True)
    lean = np.interp(c, [0, c[i], c[-1]], [0.55, 0.34, 0.20])[:, None]
    d = np.array([0, 0, 1.0]) + lean * inn
    tg = np.gradient(half, axis=0)
    tg /= np.linalg.norm(tg, axis=1, keepdims=True)
    d -= (d * tg).sum(1, keepdims=True) * tg                                                 # at a right angle to the neckline, also where that runs down the front edge
    for _ in range(12):
        d[1:-1] = 0.5 * d[1:-1] + 0.25 * (d[:-2] + d[2:])
    d[-1, 0] = 0                                                                            # centre back
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    L = half[None] + np.linspace(0, 1, nr + 1)[:, None, None] * ht[:, None] * d
    R = L[:, ::-1][:, 1:] * [-1, 1, 1]
    return np.concatenate([L, R], 1)


def assemble(G, s, g, zt):
    ns, na = g["ns"], g["na"]
    cum = lambda x, ax: np.concatenate([np.zeros_like(np.take(x, [0], ax)[..., 0]), np.cumsum(np.linalg.norm(np.diff(x, axis=ax), axis=-1), ax)], ax)
    grids, flat, sign = {}, {}, {}
    up = lambda x: cum(x[::-1], 0)[::-1]                                                    # arc length from the top row down the columns
    f, b = G["front"], G["back"]
    yf = -(zt - f[-1:, :, 2]) - up(f)
    ff = np.stack([np.interp(-yf[:, :1] / H, EDGE_Y, EDGE_X) * H + cum(f, 1), yf], -1)
    fb = np.stack([cum(b, 1), -(zt - b[-1:, :, 2]) - up(b)], -1)
    sl = G["sleeve"]
    w = cum(sl, 1)
    fs = np.stack([w - w[:, -1:] / 2, -np.repeat(cum(sl, 0).mean(1, keepdims=True), sl.shape[1], 1)], -1)
    M = [-1, 1]
    for side, m in (("left", 1), ("right", -1)):
        k = np.array([m, 1, 1])
        grids[f"front_{side}"], grids[f"back_{side}"], grids[f"sleeve_{side}"] = f * k, b * k, sl * k
        flat[f"front_{side}"], flat[f"back_{side}"], flat[f"sleeve_{side}"] = ff * [m, 1], fb * [m, 1], fs * [m, 1]
    st = G["stand"]
    c = cum(st[:1], 1)
    grids["stand"], flat["stand"] = st, np.stack([np.repeat(c - c[:, -1:] / 2, len(st), 0) * -1, cum(st, 0).mean(1, keepdims=True).repeat(st.shape[1], 1)], -1)
    pts = np.concatenate([x.reshape(-1, 3) for x in grids.values()])
    _, first, inv = np.unique(np.round(pts, 7), axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    order = np.argsort(np.argsort(first))
    vid, X = order[inv], pts[np.sort(first)]
    ids, o = {}, 0
    for n, x in grids.items():
        ids[n] = vid[o:o + x[..., 0].size].reshape(x.shape[:2])
        o += x[..., 0].size
        i, j = x.shape[0] // 2, x.shape[1] // 4
        nn = np.cross(x[i, j + 1] - x[i, j], x[min(i + 1, len(x) - 1), j] - x[i - 1, j])
        c = np.array([0, -0.02, x[i, j, 2]]) if not n.startswith("sleeve") else x[i, :-1].mean(0)
        sign[n] = 1 if nn @ (x[i, j] - c) > 0 else -1
    d, mir = cKDTree(X).query(X * [-1, 1, 1])
    assert d.max() < 1e-5, f"not mirror symmetric: {d.max()}"
    lev = np.zeros(len(X))
    for n in ("front_left", "front_right", "back_left", "back_right"):
        lev[ids[n]] = np.maximum(lev[ids[n]], smooth((flat[n][..., 1] + 0.20) / 0.10))
    lev[ids["stand"]] = 1
    P = dict(ids=ids, flat=flat, sign=sign, n=len(X), size=dict(s), grid=g, form=X, mirror=mir, level=lev, cells={n: corners(X[a]) for n, a in ids.items()}, zt=zt)
    return add_quads(P)


def half_grid(P):
    """Web level: every second row and column of the same garment."""
    ids = {n: a[::2, ::2] for n, a in P["ids"].items()}
    used = np.unique(np.concatenate([a.ravel() for a in ids.values()]))
    new = np.full(P["n"], -1)
    new[used] = np.arange(len(used))
    X = P["form"][used]
    Q = dict(ids={n: new[a] for n, a in ids.items()}, flat={n: x[::2, ::2] for n, x in P["flat"].items()}, sign=P["sign"], n=len(used), size=P["size"], grid={k: v // 2 for k, v in P["grid"].items()},
             form=X, mirror=new[P["mirror"][used]], level=P["level"][used], cells={n: corners(X[new[a]]) for n, a in ids.items()}, zt=P["zt"], used=used)
    return add_quads(Q)


def canvas(P):
    """Weight of the interlining: 1 on the collar stand and within 30 mm of the neckline, 0 from 120 mm on."""
    s = P["ids"]["stand"]
    w = 1 - smooth((cKDTree(P["form"][s[0]]).query(P["form"])[0] - 0.030) / 0.090)
    for n in P["ids"]:
        if n.startswith("sleeve"):
            w[P["ids"][n]] = 0
    w[s] = 1
    return w


def bend_factors(P, zones):
    """Stiffness zones of the preset: pads and sleeve head, collar, the canvas under lapel and chest, front edges, hems."""
    k = np.ones(P["n"])
    up = lambda i, v: np.maximum.at(k, i.ravel(), np.broadcast_to(v, i.shape).ravel())
    ramp = lambda v, w: 1 + (v - 1) * smooth(w)
    for sd in ("left", "right"):
        for n in (f"front_{sd}", f"back_{sd}"):
            x, a = P["flat"][n], P["ids"][n]
            top = P["form"][a][..., 2]
            up(a, ramp(zones["shoulder_and_sleeve_head"], (top - 1.27) / 0.05))
            low = x[..., 1] - x[:1, :, 1]
            up(a, ramp(zones["hem_and_cuffs"], (0.045 - low) / 0.02))
        x, a = P["flat"][f"front_{sd}"], P["ids"][f"front_{sd}"]
        in_ = np.abs(x[..., 0]) - np.abs(x[:, :1, 0])
        up(a, ramp(zones["chest_canvas"], (x[..., 1] + 0.42) / 0.06))
        up(a, ramp(zones["lapel"], np.minimum((0.105 - in_) / 0.03, (x[..., 1] + 0.43) / 0.04)))
        up(a, ramp(zones["front_edges"], (0.045 - in_) / 0.02))
        x, a = P["flat"][f"sleeve_{sd}"], P["ids"][f"sleeve_{sd}"]
        cap = smooth((P["form"][a][..., 2] - 1.24) / 0.06)
        up(a, ramp(zones["shoulder_and_sleeve_head"], cap * (0.10 + x[..., 1]) / 0.05))
        up(a, ramp(zones["hem_and_cuffs"], (0.05 - (x[..., 1] - x[-1:, :, 1])) / 0.02))
    up(P["ids"]["stand"], zones["collar"])
    return k
