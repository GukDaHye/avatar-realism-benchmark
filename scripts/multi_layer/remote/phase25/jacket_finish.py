"""Settled blazer -> lapels, collar, pockets, buttons, textures, web mesh. numpy, scipy, Pillow and Warp only: no Blender on the conversion path.

The simulated shell ends at the roll line (front edge and top of the collar stand). Lapels and collar fall are laid on the settled cloth here: one smooth
sheet leaves the roll line, lies down on the garment, and the outlines of the photo (gorge seam, notch, lapel tip) are cut out of it.
"""
import numpy as np
import warp as wp
from PIL import Image
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator, RegularGridInterpolator
from scipy.ndimage import gaussian_filter1d

import finish as fi
import grid as gr
import jacket_pattern as jp
from grid import smooth

T = 0.0024                    # cloth thickness (contract)
M = jp.H / 1628               # metres per photo pixel
CX, TOP = 864.0, 338.0        # photo: centre line, collar top
VY = 1.08                     # worn length along the cloth / photo height
LAPEL_T, FLAP_T = 0.0020, 0.0022
GORGE_DROP = 0.036            # m, how far the collar reaches down the front edge before the lapel begins
# Photo pixels of the viewer's left half (notch, lapel tip, roll end: garment_meta.json; the curve of the lapel edge read off the picture).
GORGE, APEX, COLLAR_TIP, ROLL_END = (np.array(p) for p in ([731.0, 499.0], [645.8, 566.6], [607.2, 537.5], [820.8, 1213.5]))
LAPEL_EDGE = np.array([[592.7, 607.2], [600, 640], [632, 738], [690, 878], [745, 1012], [793, 1120], [814, 1180], [819.5, 1213.5]])
FLAP = np.array([[449.0, 1419.0], [600.0, 1451.0], [585.0, 1550.0], [437.0, 1513.0]])           # corners TL TR BR BL, viewer's left pocket
WELT = np.array([[1060.5, 837.4], [1206.0, 804.0], [1204.0, 853.0], [1046.6, 893.0]])
FRONT_BUTTONS, CUFF_ROW = [(789.5, 1268.7, 23), (764.5, 1505.1, 23)], (0.056, 0.037, 0.0135, 0.0066)   # cuff: x on the sleeve, height above the cuff, step, radius
BUTTONHOLES = [(949.9, 1266.6), (977.0, 1500.9)]


# --- the settled cloth in pattern coordinates -------------------------------------------------------------------------
class Surface:
    def __init__(self, P, X, N):
        self.f = {}
        for n, a in P["ids"].items():
            p = P["flat"][n].reshape(-1, 2)
            v = np.c_[X[a.ravel()], N[a.ravel()]]
            self.f[n] = (LinearNDInterpolator(p, v), NearestNDInterpolator(p, v))
        self.edge = {n: P["flat"][n][:, [0, -1]] for n in ("front_left", "front_right")}

    def at(self, n, x):
        v = self.f[n][0](x)
        bad = np.isnan(v).any(-1)
        if bad.any():
            v[bad] = self.f[n][1](x[bad])
        return v[..., :3], v[..., 3:] / np.linalg.norm(v[..., 3:], axis=-1, keepdims=True)

    def photo(self, p, n):
        """Photo pixels -> pattern metres of a front: distance from the front edge kept (a little wider: the worn front is), height along the cloth."""
        p, sg = np.asarray(p, float), 1 if n.endswith("left") else -1
        y = -(p[..., 1] - TOP) * M
        e = np.interp(-y / jp.H, jp.EDGE_Y, jp.EDGE_X) * jp.H
        yy = y * VY
        d = np.abs(p[..., 0] - CX) * M - e
        edge, side = (np.interp(yy, self.edge[n][:, k, 1], np.abs(self.edge[n][:, k, 0])) for k in (0, 1))
        wide = np.interp(-y, [0.10, 0.22, 0.34, 0.60], [0.172, 0.172, 0.196, 0.200]) - e         # front edge to armhole / side seam in the photo
        return np.stack([sg * (edge + d * np.interp(d, [0.02, 0.06], [1, 0]) + np.interp(d, [0.02, 0.06], [0, 1]) * d * np.clip((side - edge) / wide, 0.6, 1.15)), yy], -1)


@wp.kernel
def height_kernel(mesh: wp.uint64, p: wp.array(dtype=wp.vec3), h: wp.array(dtype=float), up: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    h[i] = 1.0
    q = wp.mesh_query_point_no_sign(mesh, p[i], 0.10)
    if q.result:
        up[i] = wp.mesh_eval_face_normal(mesh, q.face)
        h[i] = wp.dot(p[i] - wp.mesh_eval_position(mesh, q.face, q.u, q.v), up[i])


def height(p, mesh, dev):
    """Height above the outer face of the cloth and its normal. Cloth has two sides, so the nearest distance alone could settle a collar underneath."""
    h, up = wp.zeros(len(p), dtype=float, device=dev), wp.zeros(len(p), dtype=wp.vec3, device=dev)
    wp.launch(height_kernel, len(p), [mesh.id, wp.array(p.astype(np.float32), dtype=wp.vec3, device=dev)], [h, up], device=dev)
    return h.numpy().astype(float), up.numpy().astype(float)


# --- roll line and the sheet ------------------------------------------------------------------------------------------
def roll_line(P, X, N, step=0.003):
    """Left roll end -> up the left front -> around the neck on the stand -> down the right front. Returns points, outward normals, arc length, left / right gorge position."""
    fl, fr, st = P["ids"]["front_left"], P["ids"]["front_right"], P["ids"]["stand"]
    y = P["flat"]["front_left"][:, 0, 1]
    r0 = int(np.argmin(abs(y + (ROLL_END[1] - TOP) * M * VY)))
    k, e = st.shape[1] // 10, len(fl) - 1 - (len(fl) - 1) // 26                               # cut the corner between front edge and stand: cloth rolls in a curve
    a = np.concatenate([fl[r0:e, 0], st[-1, k:-k], fr[r0:e, 0][::-1]])
    p, n = X[a], N[a]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    g = (s[e - r0 - 1] - GORGE_DROP, s[len(a) - (e - r0)] + GORGE_DROP)
    m = int(round(s[-1] / step))
    q = np.linspace(0, s[-1], m + 1)
    at = lambda v: np.stack([np.interp(q, s, v[:, c]) for c in range(3)], 1)
    P_, N_ = at(p), gaussian_filter1d(at(n), 9, axis=0, mode="nearest")
    S = gaussian_filter1d(P_, 5.0, axis=0, mode="nearest")
    w = smooth(np.minimum(q, q[-1] - q) / 0.02)[:, None]
    return P_ * (1 - w) + S * w, N_ / np.linalg.norm(N_, axis=1, keepdims=True), q, g


def sheet(R, N, s, g, mesh, dev, width=0.081, dw=0.003, rounds=140):
    """Cloth that folds over at the roll line and lies on the garment: rows along the roll line, columns away from it. Column spacing stays exact."""
    t = np.gradient(R, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    D = np.cross(t, N)
    mid = (g[0] + g[1]) / 2
    h = (g[1] - g[0]) / 2
    h -= GORGE_DROP
    q = np.clip(np.abs(s - mid) / h, 0, 3)                                                    # 0 at the centre back, 1 at the gorge
    b = np.interp(q, [0, 0.35, 0.65, 0.92, 1.15], [0.45, 0.75, 1.0, 0.5, 0.0])[:, None]       # the collar also stands off outwards
    D = gaussian_filter1d(D + b * N, 11, axis=0, mode="nearest")
    D -= (D * t).sum(1, keepdims=True) * t
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    w = np.arange(0, width + dw / 2, dw)
    ends = smooth(np.minimum(s, s[-1] - s) / 0.05)[:, None]
    lift = T + 0.0012 * (0.25 + 0.75 * ends) + 0.0022 * ends * np.sin(np.pi * np.clip(w / 0.075, 0, 1)) ** 0.8       # a soft roll, not a pressed crease
    S = R[:, None] + D[:, None] * w[None, :, None] + N[:, None] * lift[..., None]
    first, ends_ = S[:, 0].copy(), S.copy()
    for k in range(rounds):
        A = S.copy()
        A[1:-1, 1:-1] = 0.4 * S[1:-1, 1:-1] + 0.2 * (S[2:, 1:-1] + S[:-2, 1:-1]) + 0.1 * (S[1:-1, 2:] + S[1:-1, :-2])
        A[1:-1, -1] = 0.5 * S[1:-1, -1] + 0.25 * (S[2:, -1] + S[:-2, -1])
        A[:, 1:] = gaussian_filter1d(A[:, 1:], 2.0, axis=0, mode="nearest")
        S = A
        gap, away = height(S.reshape(-1, 3), mesh, dev)
        gap, away = gap.reshape(lift.shape), away.reshape(S.shape)
        d = (lift - T) - gap                                                                  # mesh: the outer face
        S += np.where(d > 0, np.minimum(d, 0.004), np.maximum(0.25 * d, -0.0008) * (gap < 0.05))[..., None] * away
        S[:, 0] = first
        S[[0, -1]] = ends_[[0, -1]]
        for j in range(1, len(w)):                                                           # keep the width
            e = S[:, j] - S[:, j - 1]
            S[:, j] = S[:, j - 1] + e * (dw / np.maximum(np.linalg.norm(e, axis=1), 1e-9))[:, None]
    gap, away = height(S.reshape(-1, 3), mesh, dev)
    S += (np.maximum(0.0003 - gap, 0)[:, None] * away).reshape(S.shape)
    n = np.cross(np.gradient(S, axis=0), np.gradient(S, axis=1))
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-12)
    n *= np.sign((n[:, 1] * N).sum())
    f = lambda a: RegularGridInterpolator((s, w), a, bounds_error=False, fill_value=None)
    return f(S), f(n), f(np.concatenate([gap[:, None], away], 1).reshape(*lift.shape, 4)), D


def coons(L, R, B, T_):
    v, u = np.linspace(0, 1, len(L))[:, None, None], np.linspace(0, 1, len(B))[None, :, None]
    return (1 - u) * L[:, None] + u * R[:, None] + (1 - v) * B[None] + v * T_[None] - ((1 - u) * (1 - v) * B[0] + u * (1 - v) * B[-1] + (1 - u) * v * T_[0] + u * v * T_[-1])


def to_roll(p):
    """Photo pixels (viewer's left half) -> (along the roll line from the gorge, up positive; distance from it), metres."""
    up = (GORGE - ROLL_END) / np.linalg.norm(GORGE - ROLL_END)
    d = np.asarray(p, float) - GORGE
    return np.stack([d @ up, d @ np.array([up[1], -up[0]])], -1) * M


def outlines(length_front, length_neck, fine):
    """(s, w) grids: lapel (rows roll end -> gorge) and collar (rows left gorge -> right gorge). s counts from the left gorge, up and around the neck."""
    k = 2 if fine else 1
    a, tip, apex = to_roll(LAPEL_EDGE)[::-1], to_roll(LAPEL_EDGE[0]), to_roll(APEX)
    sc = length_front / (np.linalg.norm(GORGE - ROLL_END) * M)
    nr, c1, c2 = 22 * k, 4 * k, 3 * k
    line = lambda p, q, n: p + (q - p) * np.linspace(0, 1, n + 1)[:, None]
    a[0] = [-length_front / sc, 0.0015]
    R = jp.arc(a, nr)
    B = line(np.array([-length_front / sc, 0.0]), R[0], c1 + c2)
    T_ = np.concatenate([line(np.zeros(2), apex, c1), line(apex, tip, c2)[1:]])
    lapel = coons(line(B[0], T_[0], nr), R, B, T_)
    lapel[..., 0] *= sc
    ct, nl, c1, c2 = to_roll(COLLAR_TIP), 32 * k, 3 * k, 2 * k
    apex = apex * [sc, 1]
    end = np.concatenate([line(np.zeros(2), apex, c1), line(apex, ct, c2)[1:]])
    f = np.linspace(0, 1, nl // 2 + 1)
    out = np.stack([ct[0] + (length_neck / 2 - ct[0]) * f, np.interp(f, [0, 0.10, 0.30, 0.55, 1], [ct[1], 0.0545, 0.049, 0.045, 0.043])], 1)
    out[1:-1, 1] = gaussian_filter1d(out[:, 1], 1.2 * k, mode="nearest")[1:-1]
    out[0] = ct
    half = coons(line(np.zeros(2), np.array([length_neck / 2, 0]), nl // 2), out, end, line(np.array([length_neck / 2, 0]), out[-1], c1 + c2))
    other = half[::-1][1:] * [-1, 1] + [length_neck, 0]
    return lapel, np.concatenate([half, other])


# --- small solids -----------------------------------------------------------------------------------------------------
class Parts:
    """Collects raised pieces: positions, normals, layout metres per piece, quads, material."""

    def __init__(self):
        self.p, self.n, self.uv, self.q, self.mat, self.name, self.off = [], [], [], [], [], [], 0

    def grid(self, p, uv, out, name, mat="cloth", closed=False):
        r, c = p.shape[:2]
        i = np.arange(r * c).reshape(r, c)
        q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
        P = p.reshape(-1, 3)
        f = np.cross(P[q[:, 2]] - P[q[:, 0]], P[q[:, 3]] - P[q[:, 1]])
        if (f * np.asarray(out).reshape(-1, 3)[q].mean(1)).sum() < 0:
            q, f = q[:, ::-1], -f
        n = np.zeros_like(P)
        for k in range(4):
            np.add.at(n, q[:, k], f)
        if closed:                                                                            # first and last column are the same place
            m = n.reshape(r, c, 3)
            m[:, 0] = m[:, -1] = m[:, 0] + m[:, -1]
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        self.p.append(P), self.n.append(n), self.uv.append((name, uv.reshape(-1, 2))), self.q.append(q + self.off)
        self.mat += [mat] * len(q)
        self.name.append((name, len(P)))
        self.off += len(P)

    def rim(self, top, low, uv, out, name):
        """Side wall below an edge (n x 3 each), with its own normals: a crisp edge."""
        self.grid(np.stack([top, low], 0), np.stack([uv, uv], 0), np.stack([out, out], 0), name)

    def arrays(self):
        return np.concatenate(self.p), np.concatenate(self.n), np.concatenate(self.q), np.array(self.mat)


def outward(e, top):
    """Direction out of the piece at an edge polyline e whose piece lies towards `top`."""
    t = np.gradient(e, axis=0)
    d = e - top
    d -= (d * t).sum(1, keepdims=True) / np.maximum((t * t).sum(1, keepdims=True), 1e-16) * t
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)


def raised(parts, name, low, nrm, h, uv, sides):
    """A slab on the cloth: low (rows x cols x 3) lies on it, the top is h above; walls on the given sides."""
    top = low + nrm * np.asarray(h)[..., None]
    parts.grid(top, uv, nrm, name)
    for s in sides:
        e = {"r0": (0, slice(None)), "r1": (-1, slice(None)), "c0": (slice(None), 0), "c1": (slice(None), -1)}[s]
        i = {"r0": (1, slice(None)), "r1": (-2, slice(None)), "c0": (slice(None), 1), "c1": (slice(None), -2)}[s]
        o = outward(top[e], top[i])
        parts.rim(top[e], low[e] - 0.0002 * nrm[e] + 0.0002 * o, uv[e], o, name)


def button(parts, c, n, ex, r, name, seg):
    rr, hh = np.array([0, 0.50, 0.66, 0.86, 1.0, 0.97]), np.array([0.0014, 0.0014, 0.0022, 0.0024, 0.0013, -0.0004]) * (0.6 + 0.4 * r / 0.0104)
    a = np.linspace(0, 2 * np.pi, seg + 1)
    ex = ex - n * (ex @ n)
    ex /= np.linalg.norm(ex)
    ey = np.cross(n, ex)
    u, w = rr[:, None] * np.cos(a), rr[:, None] * np.sin(a)
    p = c + r * (u[..., None] * ex + w[..., None] * ey) + (T + 0.0006 + hh)[:, None, None] * n
    parts.grid(p, np.stack([u, w], -1), np.broadcast_to(n, p.shape) + 0.3 * (p - c) / r, name, "horn", closed=True)


def rounded(c, nu, nv, r):
    """Slab grid between four corners (TL TR BR BL, metres), lower corners rounded with radius r. Rows top to bottom."""
    c = np.asarray(c, float)
    w, h = np.linalg.norm(c[2] - c[3]), np.linalg.norm(c[3] - c[0])
    z = r * (1 - np.cos(np.linspace(0, np.pi / 2, 6 if nu > 12 else 4))) / w
    d = np.unique(np.round(np.r_[z, np.linspace(r / w, 1 - r / w, max(nu - 7, 3)), 1 - z], 6))
    e = np.minimum(d, 1 - d) * w
    v1 = 1 - (r - np.sqrt(np.maximum(r * r - np.maximum(r - e, 0) ** 2, 0))) / h
    v = np.linspace(0, 1, nv)[:, None] * v1[None]
    return (1 - v)[..., None] * (c[0] + (c[1] - c[0]) * d[:, None])[None] + v[..., None] * (c[3] + (c[2] - c[3]) * d[:, None])[None]


def trims(P, X, N, dev, fine):
    """Everything laid on the settled shell. Returns Parts; layout coordinates are metres in the frame of each piece (LAYOUT)."""
    V, F = X + N * T, triangles(P)
    mesh = wp.Mesh(points=wp.array(V.astype(np.float32), dtype=wp.vec3, device=dev), indices=wp.array(F.ravel().astype(np.int32), dtype=int, device=dev))
    S, out = Surface(P, X, N), Parts()
    R, RN, s, g = roll_line(P, X, N)
    f, fn, fg, D = sheet(R, RN, s, g, mesh, dev)
    lap, col = outlines(g[0], g[1] - g[0], fine)
    at = lambda q, x: np.stack([np.interp(q, s, x[:, k]) for k in range(3)], -1)
    for name, G in (("lapel_left", lap), ("lapel_right", lap), ("collar", col)):
        q = (g[0] + G[..., 0]) if name != "lapel_right" else (g[1] - G[..., 0])
        pt = np.stack([q, G[..., 1]], -1)
        p, n, c = f(pt), fn(pt), fg(pt)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        grow = smooth(np.minimum(q, s[-1] - q) / 0.045)                                       # the lapel rises out of the front edge at the roll end
        h = LAPEL_T * (0.08 + 0.92 * grow)
        top = p + n * h[..., None]
        # around the roll: from the top face over a round edge to the inner face of the shell
        q0, d0, n0, r0 = q[:, 0], at(q[:, 0], D), at(q[:, 0], RN), at(q[:, 0], R)
        d0 /= np.linalg.norm(d0, axis=1, keepdims=True)
        bulge = (0.0002 + 0.0026 * grow[:, 0])[:, None]
        k3 = ((0.92, 0.55), (0.45, 1.0), (0.10, 0.62)) if fine else ((0.62, 0.95), (0.12, 0.65))
        full = ((top[:, 0] - r0) * n0).sum(1, keepdims=True)
        roll = [r0 + n0 * full * a - d0 * bulge * b for a, b in k3][::-1]
        roll = [r0 - n0 * 0.0003 + d0 * 0.0012] + roll
        w0 = np.array([-0.0075, -0.0055, -0.0035, -0.0015])[-len(roll):]
        whole = np.concatenate([np.stack(roll, 1), top], 1)
        nn = np.concatenate([np.stack([n0 - 2 * d0 if j else -d0 for j in range(len(roll))], 1), n], 1)
        uv = np.concatenate([np.stack([np.broadcast_to(w0, (len(q0), len(w0))), np.repeat(G[:, :1, 0], len(w0), 1)], -1), G[..., ::-1]], 1)   # (away from the roll, along it)
        out.grid(whole, uv, nn, name)
        low = p - n * np.minimum(np.maximum(c[..., 0], 0.0), 0.0095)[..., None] + 0.0001 * n
        edges = [(slice(None), -1, -2)] + ([(-1, slice(None), -2)] if name != "collar" else [(0, slice(None), 1), (-1, slice(None), -2)])
        for a, b, i in edges:
            e = (a, b)
            j = (a, i) if isinstance(a, slice) else (i, b)
            o = outward(top[e], top[j])
            out.rim(top[e], low[e] + 0.0003 * o, G[e][..., ::-1], o, name)
    nu, nv = (17, 9) if fine else (10, 4)
    for sd in ("right", "left"):                                                              # the viewer's left pocket is on the wearer's right front
        n = f"front_{sd}"
        q = FLAP if sd == "right" else FLAP * [-1, 1] + [2 * CX, 0]
        c = q.mean(0)
        base = S.photo(c, n)
        loc = (q - c) * [M * 1.10, -M * VY]
        loc = loc if sd == "right" else loc[[1, 0, 3, 2]]
        x = rounded(base + loc, nu, nv, 0.017)
        p, m = S.at(n, x)
        lift = T + 0.0004 + 0.0012 * np.linspace(0, 1, nv)[:, None] ** 2
        raised(out, f"flap_{sd}", p + m * (T - 0.0002), m, lift - T + FLAP_T + 0 * p[..., 0], x - base, ("r0", "r1", "c0", "c1"))
    c = WELT.mean(0)
    base = S.photo(c, "front_left")
    x = rounded(base + (WELT - c) * [M * 1.10, -M * VY], 7 if fine else 7, 5 if fine else 3, 0.002)
    p, m = S.at("front_left", x)
    raised(out, "welt", p + m * (T - 0.0002), m, 0.0015 + 0 * p[..., 0], x - base, ("r0", "r1", "c0", "c1"))
    for x, y, r in FRONT_BUTTONS:
        q = S.photo([x, y], "front_right")
        p, m = S.at("front_right", np.array([q, q + [0.006, 0]]))
        button(out, p[0], m[0], p[1] - p[0], r * M * 1.05, "button", 28 if fine else 18)
    for sd, sg in (("left", 1), ("right", -1)):
        fl = P["flat"][f"sleeve_{sd}"]
        for k in range(4):
            q = np.array([sg * (CUFF_ROW[0] - 0.0012 * k * 0), fl[-1, 0, 1] + CUFF_ROW[1] + k * CUFF_ROW[2]])
            p, m = S.at(f"sleeve_{sd}", np.array([q, q + [0.005, 0]]))
            button(out, p[0], m[0], p[1] - p[0], CUFF_ROW[3], "cuff_button", 20 if fine else 10)
    # underlap of the back vent: cloth behind the slit, sewn to the wearer's right half, reaching under the left one
    l, m = P["ids"]["back_left"][:, 0], P["ids"]["back_right"][:, 0]
    rows = np.flatnonzero(l != m)
    rows = np.r_[rows, rows[-1] + 1]
    a, b, na = X[m[rows]], X[l[rows]], (N[m[rows]] + N[l[rows]]) / 2
    e = np.array([1.0, 0, 0]) - na * na[:, :1]
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    reach = np.linalg.norm(b - a, axis=1) + 0.018
    x = a[None] + e[None] * (np.linspace(0, 1, 6)[:, None] * (reach + 0.008) - 0.008)[..., None] - na[None] * 0.0016
    y = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]
    uv = np.stack([np.linspace(0, 1, 6)[:, None] * (reach + 0.008), np.broadcast_to(y, (6, len(y)))], -1)
    out.grid(x, uv, np.broadcast_to(na, x.shape), "vent_underlap")
    return out


def triangles(P):
    q = P["quads"]
    return np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])


# --- texture layout ---------------------------------------------------------------------------------------------------
def layout(P, pad=7):
    """Fronts side by side, one back half and one sleeve (their mirror images share them), stand, and a column for the trims."""
    box = {n: (P["flat"][n].min((0, 1)), P["flat"][n].max((0, 1))) for n in ("front_left", "front_right", "back_left", "sleeve_left", "stand")}
    size = {n: hi - lo for n, (lo, hi) in box.items()}
    d = (fi.TEX - 4 * pad) / (max(size[n][1] for n in ("front_left", "back_left")) + size["sleeve_left"][1] + size["stand"][1])
    L, x = {}, pad
    for n in ("front_right", "front_left", "back_left"):
        L[n] = dict(x=float(x), y=float(pad), density=float(d), lo=box[n][0], hi=box[n][1])
        x += size[n][0] * d + pad
    y = 2 * pad + max(size["front_left"][1], size["back_left"][1]) * d
    L["sleeve_left"] = dict(x=float(pad), y=float(y), density=float(d), lo=box["sleeve_left"][0], hi=box["sleeve_left"][1])
    L["stand"] = dict(x=float(pad), y=float(y + pad + size["sleeve_left"][1] * d), density=float(d), lo=box["stand"][0], hi=box["stand"][1])
    x0 = int(max(x, size["sleeve_left"][0] * d + 2 * pad)) + 4                               # column of the trims
    room = fi.TEX - x0 - pad
    L["_trims"] = {}

    def put(n, x, y, lo, hi, dens=d):
        L["_trims"][n] = dict(x=float(x), y=float(y), density=float(dens), lo=np.array(lo, float), hi=np.array(hi, float))
        return (hi[0] - lo[0]) * dens, (hi[1] - lo[1]) * dens
    return L, d, x0, room, put


def place_trims(L, d, x0, room, put, parts, pad=7):
    """Boxes from the pieces' own coordinates; long pieces upright."""
    lo, hi = {}, {}
    for n, uv in parts.uv:
        lo[n], hi[n] = np.minimum(lo.get(n, 9), uv.min(0)), np.maximum(hi.get(n, -9), uv.max(0))
    x, y, row = x0, pad, 0
    scale = min(1.0, (room - 2 * pad) / (sum(hi[n][0] - lo[n][0] for n in ("lapel_left", "lapel_right", "collar")) * d))
    for n in ("lapel_left", "lapel_right", "collar"):
        w, h = put(n, x, y, lo[n] - 0.001, hi[n] + 0.001, d * scale)
        x, row = x + w + pad, max(row, h)
    y, x = y + row + pad, x0
    for n in ("flap_left", "flap_right", "welt"):
        w, h = put(n, x, y, lo[n] - 0.001, hi[n] + 0.001)
        if x + w > fi.TEX - pad:
            x, y = x0, y + 130
            w, h = put(n, x, y, lo[n] - 0.001, hi[n] + 0.001)
        x += w + pad
    y += 130
    put("button", x0, y, (-1.1, -1.1), (1.1, 1.1), 58), put("cuff_button", x0 + 140, y, (-1.1, -1.1), (1.1, 1.1), 44)
    put("vent_underlap", x0, y + 140, lo["vent_underlap"] - 0.001, hi["vent_underlap"] + 0.001)
    L["_facing"] = (x0 + 250, int(y), x0 + 250 + 150, int(y) + 126)
    assert y + 140 + (hi["vent_underlap"][1] + 0.002) * d < fi.TEX and x0 + 400 < fi.TEX, "texture layout is full"
    return L


def uv_px(L, name, x):
    """Metres of a shell piece -> pixels. Right back and sleeve use the mirrored left ones."""
    if name in ("back_right", "sleeve_right"):
        name, x = name.replace("right", "left"), x * [-1, 1]
    return fi.to_px(L, name, x)


def trim_px(L, parts):
    out = []
    for n, uv in parts.uv:
        b = L["_trims"][n]
        out.append(np.stack([b["x"] + (uv[:, 0] - b["lo"][0]) * b["density"], b["y"] + (b["hi"][1] - uv[:, 1]) * b["density"]], 1))
    return np.concatenate(out)


# --- textures ---------------------------------------------------------------------------------------------------------
def seams(L, P, n, x, S, dev):
    """Darkness (0..1) of seam lines and stitches at pattern positions x of piece n. The shape comes from the mesh, these are only lines."""
    line = lambda d, w: np.exp(-(d / w) ** 2)
    to = lambda a: fi.polyline_distance(x, np.asarray(a), dev)
    o = np.zeros(len(x))
    g = P["flat"][n]
    ns = P["grid"]["ns"]
    if n.startswith("front"):
        sg = 1 if n.endswith("left") else -1
        dart = np.array([[594.7, 999.9], [573.9, 1455]])
        dart = S.photo(dart if sg < 0 else dart * [-1, 1] + [2 * CX, 0], n)
        o = np.maximum(o, 0.62 * line(to(dart), 0.0007))
        o = np.maximum(o, 0.55 * line(to(g[:ns + 1, -1]), 0.0010))                             # side seam
        o = np.maximum(o, 0.80 * line(to(g[ns:, -1]), 0.0013))                                 # armhole
        o = np.maximum(o, 0.55 * line(to(g[-1, P["grid"]["nc"]:]), 0.0010))                    # shoulder
        f = FLAP if sg < 0 else FLAP[[1, 0, 3, 2]] * [-1, 1] + [2 * CX, 0]
        b, c = S.photo(f.mean(0), n), f.mean(0)
        jet = b + (f[:2] - c) * [M * 1.10, -M * VY] + [0, 0.0055]
        o = np.maximum(o, np.maximum(0.75 * line(to(jet), 0.0008), 0.35 * line(to(jet - [0, 0.0035]), 0.0008)))
        if sg > 0:
            q = S.photo(WELT.mean(0), n) + (WELT[[3, 2]] - WELT.mean(0)) * [M * 1.10, -M * VY]
            o = np.maximum(o, 0.6 * line(to(q), 0.0011))
            q = S.photo(WELT.mean(0), n) + (WELT[[0, 1, 2]] - WELT.mean(0)) * [M * 1.10, -M * VY]
            o = np.maximum(o, np.maximum(0.55 * line(to(q[1:]), 0.0010), 0.9 * line(to(q[:2] + [0, 0.0006]), 0.0013)))
    elif n.startswith("back"):
        o = np.maximum(o, 0.62 * line(np.abs(x[:, 0]), 0.0009))                                # centre back
        o = np.maximum(o, np.maximum(0.55 * line(to(g[:ns + 1, -1]), 0.0010), 0.80 * line(to(g[ns:, -1]), 0.0013)))
        side = np.array([[0.214, -0.205], [0.196, -0.275], [0.184, -0.36], [0.182, -0.45], [0.190, -0.58], [0.197, -0.80]])
        o = np.maximum(o, 0.55 * line(to(jp.arc(side, 40)), 0.0008))                           # side panel seam
        o = np.maximum(o, 0.55 * line(to(g[-1, P["grid"]["nb"]:]), 0.0010))
        y0 = g[0, 0, 1] + jp.SIZE["vent"]
        q = x - [0, y0]
        t = np.clip((q[:, 0] * 0.040 - q[:, 1] * 0.014) / (0.040 ** 2 + 0.014 ** 2), 0, 1)
        d = np.hypot(q[:, 0] - 0.040 * t, q[:, 1] + 0.014 * t)
        o = np.maximum(o, 0.45 * line(d, 0.0005) * (np.cos(2 * np.pi * t * 0.0424 / 0.0034) > -0.3))   # stitches above the vent
    elif n.startswith("sleeve"):
        o = np.maximum(o, 0.80 * line(to(g[0]), 0.0013))
        w = np.interp(x[:, 1], g[::-1, 0, 1], g[::-1, -1, 0]) / g[-1, -1, 0]
        up = x[:, 1] - g[-1, 0, 1]
        o = np.maximum(o, 0.55 * line(x[:, 0] - (CUFF_ROW[0] + 0.012) * w, 0.0008) * (x[:, 1] < -0.02))  # back seam of the sleeve
        o = np.maximum(o, 0.55 * line(x[:, 0] - (CUFF_ROW[0] + 0.012) * w, 0.0013) * (up < 0.10))         # its open end at the cuff
        o = np.maximum(o, 0.45 * line(np.abs(x[:, 0]) - g[-1, -1, 0] * w, 0.0009))
    return o


def weave_tile(im, box, over=48):
    """Repeating piece of flat cloth as a zero-mean difference. Cross-faded, not mirrored: a mirrored twill shows diamonds."""
    d = fi.plain_weave(im, box)
    d = d[:d.shape[0] // 2, :d.shape[1] // 2]
    w = np.sqrt(np.linspace(0, 1, over, dtype=np.float32))
    for ax in (0, 1):
        d = np.moveaxis(d, ax, 0)
        k = w[:, None, None]
        d = np.concatenate([d[:over] * k + d[-over:] * k[::-1], d[over:-over]])
        d = np.moveaxis(d, 0, ax)
    return np.pad(d, ((0, 3), (0, 3), (0, 0)), "wrap")[:-3, :-3]


def textures(P, L, parts, photos, lining, ao_wide, ao_fold, S, rough_w, dev, size=2 * fi.TEX):
    """Cloth: measured colour and weave of the photos, seam lines from the pattern, buttonholes and horn from the photo. ORM: occlusion, roughness."""
    keep = ("front_right", "front_left", "back_left", "sleeve_left", "stand")
    Q = {"ids": {n: P["ids"][n] for n in keep}, "flat": P["flat"]}
    A = fi.Atlas(Q, dev, L)
    look = A.lookup(size)
    piece = np.where(look[2] < 12, A.piece[look[0]], -1)
    k = size // fi.TEX
    front, back = photos["front"], photos["back"]
    med = np.array([np.median(im[y0:y1, x0:x1].reshape(-1, 3), 0) for im, (x0, y0, x1, y1) in ((front, (610, 520, 760, 1100)), (back, (780, 1300, 1100, 1816)))]).mean(0)
    tile = weave_tile(back, (780, 1300, 1100, 1816))
    gy, gx = np.mgrid[0:size, 0:size].astype(np.float32)
    dens = L["front_left"]["density"] * k
    px = 1.4 / M                                                                              # canvas pixels per metre
    out = med + 1.15 * fi.cubic(tile, (gx.ravel() / dens * px) % tile.shape[1], (gy.ravel() / dens * px) % tile.shape[0], dev)
    shade = np.zeros(size * size)
    for i, n in enumerate(keep):
        t = np.flatnonzero(piece == i)
        x = fi.from_px(L, n, (np.stack([t % size, t // size], 1) + 0.5) / k)
        shade[t] = seams(L, P, n, x, S, dev)
        if n == "front_left":                                                                 # worked buttonholes: photo minus its own surroundings
            for h in BUTTONHOLES:
                d = (x - S.photo(np.array(h), n)) * [1, 1 / VY]
                m = (np.abs(d) < [0.014, 0.008]).all(1)
                c = np.array(h) + d[m] / M * [1, -1]
                q = fi.cubic(front, c[:, 0] * 1.4 - 57.6 - 0.5, c[:, 1] * 1.4 - 268.1 - 0.5, dev)
                win = smooth((0.014 - np.abs(d[m, 0])) / 0.003) * smooth((0.008 - np.abs(d[m, 1])) / 0.003)
                out[t[m]] += (win[:, None] * (q - np.median(q, 0))).astype(np.float32)
    out = out.reshape(size, size, 3)
    shade = shade.reshape(size, size)
    fold, wide = (A.bake(v, look, size) for v in (ao_fold, ao_wide))
    rng = np.random.default_rng(5)
    soft = lambda n: np.asarray(Image.fromarray(rng.normal(0, 1, (n, n)).astype(np.float32)).resize((size, size), Image.BICUBIC))
    orm_ao, rough = np.clip(wide ** 1.4 * (1 - 0.35 * shade), 0.30, 1), np.clip(rough_w + 0.010 * soft(400) - 0.02 * shade, 0.79, 0.90)
    keep_l = 1 - 0.14 * (1 - np.exp(-5 * np.clip(1 - fold, 0, 1))) - 0.46 * shade
    ink = {}
    for n, b in L["_trims"].items():
        x0, y0 = int(b["x"] * k) - 6, int(b["y"] * k) - 6
        x1, y1 = int((b["x"] + (b["hi"][0] - b["lo"][0]) * b["density"]) * k) + 7, int((b["y"] + (b["hi"][1] - b["lo"][1]) * b["density"]) * k) + 7
        sl = (slice(max(y0, 0), min(y1, size)), slice(max(x0, 0), min(x1, size)))
        yy, xx = np.mgrid[sl]
        u = b["lo"][0] + ((xx + 0.5) / k - b["x"]) / b["density"]
        v = b["hi"][1] - ((yy + 0.5) / k - b["y"]) / b["density"]
        keep_l[sl], orm_ao[sl] = 1.0, 0.97
        if "button" in n:
            # horn: the photo's own button; the small cuff buttons from the back photo
            im, (cx, cy, r), (tx, ty) = (front, (789.5, 1268.7, 21.5), (-57.6, -268.1)) if n == "button" else (back, (171.9, 1635.3, 12.5), (-56.9, -264.6))
            q = fi.cubic(im, (cx + u.ravel() * r) * 1.4 + tx - 0.5, (cy - v.ravel() * r) * 1.4 + ty - 0.5, dev).reshape(*u.shape, 3)
            rr = np.hypot(u, v)[..., None]
            dark = np.median(q[(rr[..., 0] > 0.5) & (rr[..., 0] < 0.85)], 0)
            q = np.clip(q, 0, 0.36) if n == "button" else np.clip(q * 0.75, 0, 0.30)
            out[sl] = np.where(rr < 0.93, q, dark * (1 if n == "button" else 0.75))
            rough[sl] = 0.34
        elif n.startswith("flap") or n == "welt":
            keep_l[sl] -= 0.10 * np.exp(-((v - (b["hi"][1] - 0.001)) / 0.0012) ** 2)
        elif n == "lapel_left":                                                               # lapel buttonhole of the photo
            up = (GORGE - ROLL_END) / np.linalg.norm(GORGE - ROLL_END)
            h, sc = to_roll([2 * CX - 1072.8, 635.4]), -b["lo"][1] / (np.linalg.norm(GORGE - ROLL_END) * M)
            dx, dy = u - h[1], v / sc - h[0]
            m = (np.abs(dx) < 0.021) & (np.abs(dy) < 0.014)
            p = np.stack([dx[m], dy[m]], 1)
            # back from (away, along) to the mirrored photo half
            d = (p[:, 1:] * up + p[:, :1] * np.array([up[1], -up[0]])) / M
            q = fi.cubic(front, (1072.8 - d[:, 0]) * 1.4 - 57.6 - 0.5, (635.4 + d[:, 1]) * 1.4 - 268.1 - 0.5, dev)
            win = smooth((0.021 - np.abs(dx[m])) / 0.006) * smooth((0.014 - np.abs(dy[m])) / 0.006)
            tmp = out[sl]
            tmp[m] += (win[:, None] * (q - np.median(q, 0))).astype(np.float32)
            out[sl] = tmp
    base = fi.to_srgb(fi.to_linear(np.clip(out, 0, 1)) * keep_l[..., None])
    x0, y0, x1, y1 = (v * k for v in L["_facing"])
    base[y0:y1, x0:x1] = lining["base_color_srgb"]
    row = fi.FACING_TONES[1] + (fi.FACING_TONES[0] - fi.FACING_TONES[1]) * np.clip((np.arange(y0, y1) - y0 - 8 * k) / (y1 - y0 - 16 * k), 0, 1)
    orm_ao[y0:y1, x0:x1], rough[y0:y1, x0:x1] = row[:, None] ** 1.6, lining["roughness"]
    half = lambda a: a.reshape(fi.TEX, k, fi.TEX, k, *a.shape[2:]).mean((1, 3))
    return dict(base=base, base_web=half(base), orm=half(np.dstack([orm_ao, rough, 0 * rough]))), med


# --- web mesh ---------------------------------------------------------------------------------------------------------
FACED = dict(front=3, hem=2)                                                                  # web columns / rows whose inside is camel cloth, not lining


def faced(P, n, k=1):
    """Cells whose inside shows the cloth: the facing along the front edge and the turned-up hem."""
    r, c = (v - 1 for v in P["ids"][n].shape)
    m = np.zeros((r, c), bool)
    if n.startswith("front"):
        m[:, :FACED["front"] * k] = True
    if n.startswith(("front", "back")):
        m[:FACED["hem"] * k] = True
    if n.startswith("sleeve"):
        m[-FACED["hem"] * k:] = True
    if n == "stand":
        m[:] = True
    return m


def web_parts(P, X, N, L, tile, parts):
    """Outer layer, lining (whole torso, the visible end of the sleeves), rims, trims. {material: arrays}"""
    out = {}
    add = lambda mat, *a: out.setdefault(mat, []).append(a)
    fl = lambda v: v.reshape(-1, v.shape[-1])
    e = np.concatenate([np.sort(P["quads"][:, [a, b]], 1) for a, b in ((0, 1), (1, 2), (2, 3), (3, 0))])
    u, c = np.unique(e, axis=0, return_counts=True)
    border = {tuple(x) for x in u[c == 1].tolist()}
    x0, y0, x1, y1 = L["_facing"]
    for n, a in P["ids"].items():
        sg, flat = P["sign"][n], P["flat"][n]
        uv0, uv1 = uv_px(L, n, flat) / fi.TEX, flat * [1, -1] / tile
        x, m = X[a], N[a]
        idx = np.arange(a.size).reshape(a.shape)
        q = gr.corners(idx)
        add("cloth", fl(x + T * m), fl(m), fl(uv0), fl(uv1), q.reshape(-1, 4) if sg > 0 else q.reshape(-1, 4)[:, ::-1])
        inner = np.ones(q.shape[:2], bool)
        if n.startswith("sleeve"):
            inner[:-5] = False
        f = faced(P, n)
        for mat, sel in (("cloth", inner & f), ("lining", inner & ~f)):
            if sel.any():
                i = q[sel]
                R, C = np.indices(a.shape)
                depth = np.minimum(R, C) if n.startswith("front") else np.minimum(R, a.shape[0] - 1 - R) if n.startswith("back") else a.shape[0] - 1 - R
                tone = np.clip(0.92 - 0.035 * depth, 0.60, 1).ravel()
                along = (C / (a.shape[1] - 1)).ravel()
                add(mat, fl(x), fl(-m), fl(uv0) if mat == "cloth" else fi.facing_uv(L, tone, along), fl(uv1), i[:, ::-1] if sg > 0 else i)
        for line, nxt, l0 in ((a[0], a[1], uv0[0]), (a[-1], a[-2], uv0[-1]), (a[:, 0], a[:, 1], uv0[:, 0]), (a[:, -1], a[:, -2], uv0[:, -1])):
            on = np.array([tuple(sorted(z)) in border for z in zip(line[:-1].tolist(), line[1:].tolist())])
            if not on.any():
                continue
            o, i = X[line] + T * N[line], X[line]
            d = outward(X[line], X[nxt])
            k = np.flatnonzero(on)
            K = len(line)
            qq = np.stack([k, k + 1, k + 1 + K, k + K], 1)
            j = k[len(k) // 2]
            flip = np.cross(o[j + 1] - o[j], i[j] - o[j]) @ d[j] < 0
            add("cloth", np.r_[o, i], np.r_[d, d], np.r_[l0, l0], np.r_[l0, l0] * 30, qq[:, ::-1] if flip else qq)
    p, m, q, mat = parts.arrays()
    px, uv = trim_px(L, parts) / fi.TEX, np.concatenate([v for _, v in parts.uv]) * [1, -1] / tile
    for k in ("cloth", "horn"):
        add(k, p, m, px, uv, q[mat == k])
    res = {}
    for k, lst in out.items():
        off, acc = 0, [[] for _ in range(5)]
        for z in lst:
            for j in range(4):
                acc[j].append(z[j])
            acc[4].append(z[4] + off)
            off += len(z[0])
        P_, N_, U0, U1, Q = (np.concatenate(z) for z in acc)
        used, inv = np.unique(Q, return_inverse=True)
        P_, N_, U0, U1, Q = P_[used], N_[used], U0[used], U1[used], inv.reshape(Q.shape)
        d02, d13 = np.linalg.norm(P_[Q[:, 0]] - P_[Q[:, 2]], axis=1), np.linalg.norm(P_[Q[:, 1]] - P_[Q[:, 3]], axis=1)
        t = np.where((d02 <= d13)[:, None, None], Q[:, [[0, 1, 2], [0, 2, 3]]], Q[:, [[0, 1, 3], [1, 2, 3]]]).reshape(-1, 3)
        area = np.linalg.norm(np.cross(P_[t[:, 1]] - P_[t[:, 0]], P_[t[:, 2]] - P_[t[:, 0]]), axis=1)
        res[k] = dict(pos=P_, nrm=N_, uv0=U0, uv1=U1, tri=t[area > 1e-10])
    return res
