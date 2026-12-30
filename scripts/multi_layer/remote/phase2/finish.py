"""From the settled cloth to textures and a web GLB. numpy, Pillow and Warp only: no Blender on the conversion path."""
import io
import json
import struct

import numpy as np
import warp as wp
from PIL import Image

from grid import coarsen

TEX, RIB_TILE = 2048, 0.0192  # TEX: size of the layout square; textures may be finer
SHEEN_INK, ALBEDO_CLIP = 0.03, 0.860
PIECES = ("front", "back", "sleeve_left", "sleeve_right", "rib")


# --- clearance --------------------------------------------------------------------------------------------------------
@wp.kernel
def signed_gap(mesh: wp.uint64, p: wp.array(dtype=wp.vec3), gap: wp.array(dtype=float), away: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    gap[i] = 1.0
    q = wp.mesh_query_point_sign_winding_number(mesh, p[i], 0.06)
    if q.result:
        d = p[i] - wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        l = wp.length(d)
        gap[i] = l * q.sign
        away[i] = wp.mesh_eval_face_normal(mesh, q.face)
        if l > 2.0e-4:
            away[i] = d / l * q.sign


def gaps(P, mesh, dev):
    g, w = wp.zeros(len(P), dtype=float, device=dev), wp.zeros(len(P), dtype=wp.vec3, device=dev)
    wp.launch(signed_gap, len(P), [mesh.id, wp.array(P.astype(np.float32), dtype=wp.vec3, device=dev)], [g, w], device=dev)
    return g.numpy().astype(float), w.numpy().astype(float)


def clear(X, T, layers, dev, k=5, rounds=40, normals=None, thick=0.0):
    """Lift faces that come closer to a collider than its target. Coarse faces bridge curved surfaces although their corners are clear.
    layers: [(collider, target, vertices it acts on or None)]. normals: also keep the outer face (thick along the normal) clear of the FIRST
    layer (the skin); in an armpit fold it is the side that looks at the skin."""
    a, b = np.meshgrid(np.arange(k + 1), np.arange(k + 1))
    m = a + b <= k
    W = np.stack([a[m], b[m], k - a[m] - b[m]], 1) / k
    X, info = X.copy(), {}
    for r in range(rounds):
        moved = False
        for j, (c, target, on) in enumerate(layers):
            t_on = np.arange(len(T)) if on is None else np.flatnonzero(on[T].all(1))
            P = np.einsum("sk,tkc->tsc", W, X[T[t_on]]).reshape(-1, 3)
            gap, away = gaps(P, c.mesh, dev)
            if normals is not None and j == 0:
                g2, w2 = gaps(P + thick * np.einsum("sk,tkc->tsc", W, normals[T[t_on]]).reshape(-1, 3), c.mesh, dev)
                away = np.where((g2 < gap)[:, None], w2, away)
                gap = np.minimum(gap, g2)
            info.setdefault(j, [float(gap.min()), 0.0])[1] = float(gap.min())
            bad = np.flatnonzero(gap < target)
            if not len(bad):
                continue
            moved = True
            push, wt = np.zeros_like(X), np.zeros(len(X))
            t, s = t_on[bad // len(W)], bad % len(W)
            for q in range(3):
                f = W[s, q] * (target + 1e-4 - gap[bad])
                np.add.at(push, T[t, q], f[:, None] * away[bad]), np.add.at(wt, T[t, q], W[s, q])
            X += 1.2 * push / np.maximum(wt, 1e-9)[:, None]
        if not moved:
            break
    return X, {"min_before_after_mm": [[round(1000 * q, 3) for q in info[j]] for j in sorted(info)], "rounds": r}


# --- ambient occlusion ------------------------------------------------------------------------------------------------
@wp.kernel
def occlusion(mesh: wp.uint64, p: wp.array(dtype=wp.vec3), n: wp.array(dtype=wp.vec3), rays: int, reach: float, out: wp.array(dtype=float)):
    i = wp.tid()
    st = wp.rand_init(11, i)
    t = wp.normalize(wp.cross(n[i], wp.vec3(0.31, 0.77, 0.55)))
    b = wp.cross(n[i], t)
    s = float(0.0)
    for k in range(rays):
        r, a = wp.sqrt(wp.randf(st)), 6.2831853 * wp.randf(st)
        d = r * wp.cos(a) * t + r * wp.sin(a) * b + wp.sqrt(wp.max(0.0, 1.0 - r * r)) * n[i]
        q = wp.mesh_query_ray(mesh, p[i] + 1.0e-3 * n[i], d, reach)
        if q.result:
            s += 1.0 - q.t / reach
    out[i] = 1.0 - s / float(rays)


def fold_ao(X, T, N, dev, reach, rays=384, smooth=6, others=()):
    """others: (vertices, triangles) of the other worn garments, which also shade this one."""
    n0, S, F = len(X), [X], [T]
    for v, t in others:
        F.append(t + sum(map(len, S))), S.append(v)
    V = lambda a: wp.array(a.astype(np.float32), dtype=wp.vec3, device=dev)
    m = wp.Mesh(points=V(np.concatenate(S)), indices=wp.array(np.concatenate(F).ravel().astype(np.int32), dtype=int, device=dev))
    o = wp.zeros(len(X), dtype=float, device=dev)
    wp.launch(occlusion, len(X), [m.id, V(X), V(N), rays, reach], [o], device=dev)
    a = o.numpy().astype(float)
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    n = np.bincount(e.ravel(), minlength=len(X))
    for _ in range(smooth):  # where layers touch, single vertices go black
        a = 0.5 * a + 0.5 * (np.bincount(e[:, 0], a[e[:, 1]], len(X)) + np.bincount(e[:, 1], a[e[:, 0]], len(X))) / n
    return a


# --- texture layout ---------------------------------------------------------------------------------------------------
FACING_PATCH, FACING_TONES = (1580, 1560, 2030, 2030), (0.5, 1.0)  # empty corner of the atlas (px); linear light factor


def tee_layout(P, front_density=2100.0, pad=10):
    """Pixel placement of every piece in the 2048 square. The front keeps most of the texels: it carries the lettering."""
    box = {n: (P["flat"][n].min((0, 1)), P["flat"][n].max((0, 1))) for n in PIECES}
    size = {n: hi - lo for n, (lo, hi) in box.items()}
    out, f = {}, front_density
    out["front"] = (pad, pad, f)
    col = 2 * pad + size["front"][0] * f
    db = (TEX - pad - col) / size["back"][0]
    out["back"] = (col, pad, db)
    y = 2 * pad + size["front"][1] * f
    ds = min((TEX - y - 2 * pad) / (2 * size["sleeve_left"][1]), size["front"][0] * f / size["sleeve_left"][0])
    out["sleeve_left"], out["sleeve_right"] = (pad, y, ds), (pad, y + pad + size["sleeve_left"][1] * ds, ds)
    out["rib"] = (col, 2 * pad + size["back"][1] * db, min(db, (TEX - pad - col) / size["rib"][0]))
    out = {n: dict(x=float(x), y=float(y), density=float(d), lo=box[n][0], hi=box[n][1]) for n, (x, y, d) in out.items()}
    return {**out, "_facing": FACING_PATCH}


def trouser_layout(P, pad=9):
    """Four leg panels side by side, waistband above them, belt loops and buttons in the corner next to the waistband."""
    box = {n: (x.min((0, 1)), x.max((0, 1))) for n, x in P["flat"].items()}
    legs = [n for n in box if n != "band"]
    wide = sum(box[n][1][0] - box[n][0][0] for n in legs)
    row = 104
    d = min((TEX - 5 * pad) / wide, (TEX - row - 2 * pad) / P["size"]["length"])
    out, x = {"band": dict(x=float(pad), y=float(pad), density=float(min(1600, 1.35 * d)), lo=box["band"][0], hi=box["band"][1])}, pad
    for n in legs:
        out[n] = dict(x=float(x), y=float(row), density=float(d), lo=box[n][0], hi=box[n][1])
        x += (box[n][1][0] - box[n][0][0]) * d + pad
    x0 = int(pad + np.ptp(P["flat"]["band"][0, :, 0]) * out["band"]["density"]) + 16
    trims = []
    for i in range(len(LOOPS)):  # loops lie on their side
        c, r = i % 3, i // 3
        trims.append((x0 + c * 168, 8 + r * 44, x0 + c * 168 + 160, 8 + r * 44 + 36))
    for i in range(len(BUTTONS)):
        trims.append((x0 + 510 + i * 66, 8, x0 + 510 + i * 66 + 58, 66))
    out["_trims"], out["_facing"] = trims, (x0 + 340, 52, x0 + 500, 92)
    return out


def to_px(L, name, x):
    """Pattern metres -> pixels from the top left. The back is laid out as seen from behind."""
    l = L[name]
    u = (l["hi"][0] - x[..., 0]) if name == "back" else (x[..., 0] - l["lo"][0])
    return np.stack([l["x"] + u * l["density"], l["y"] + (l["hi"][1] - x[..., 1]) * l["density"]], -1)


def from_px(L, name, p):
    l = L[name]
    u = (p[..., 0] - l["x"]) / l["density"]
    return np.stack([l["hi"][0] - u if name == "back" else l["lo"][0] + u, l["hi"][1] - (p[..., 1] - l["y"]) / l["density"]], -1)


@wp.kernel
def nearest_face(mesh: wp.uint64, size: int, scale: float, face: wp.array(dtype=int), uv: wp.array(dtype=wp.vec2), far: wp.array(dtype=float)):
    i = wp.tid()
    p = wp.vec3((float(i % size) + 0.5) * scale, (float(i // size) + 0.5) * scale, 0.0)
    q = wp.mesh_query_point_no_sign(mesh, p, 1.0e5)
    if q.result:
        far[i] = wp.length(p - wp.mesh_eval_position(mesh, q.face, q.u, q.v))
        face[i] = q.face
        uv[i] = wp.vec2(q.u, q.v)


class Atlas:
    """Per-piece (unwelded) vertices of the simulation mesh in pixel space, and lookup of cloth values at texels."""

    def __init__(self, P, dev, L):
        self.L, self.P, self.dev = L, P, dev
        vid, px, tri, piece, off = [], [], [], [], 0
        for k, n in enumerate(P["ids"]):
            a = P["ids"][n]
            g = np.arange(a.size).reshape(a.shape) + off
            q = np.stack([g[:-1, :-1], g[:-1, 1:], g[1:, 1:], g[1:, :-1]], -1).reshape(-1, 4)
            t = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
            vid.append(a.ravel()), px.append(to_px(self.L, n, P["flat"][n]).reshape(-1, 2)), tri.append(t), piece.append(np.full(len(t), k))
            off += a.size
        self.vid, self.px, self.tri, self.piece = (np.concatenate(x) for x in (vid, px, tri, piece))
        pts = np.c_[self.px, np.zeros(len(self.px))].astype(np.float32)
        self.mesh = wp.Mesh(points=wp.array(pts, dtype=wp.vec3, device=dev), indices=wp.array(self.tri.ravel().astype(np.int32), dtype=int, device=dev))

    def lookup(self, size):
        f, uv, far = (wp.zeros(size * size, dtype=k, device=self.dev) for k in (int, wp.vec2, float))
        wp.launch(nearest_face, size * size, [self.mesh.id, size, TEX / size], [f, uv, far], device=self.dev)
        f, uv = f.numpy(), uv.numpy()
        return f, np.c_[uv, 1 - uv.sum(1)], far.numpy()

    def bake_corners(self, value, look, size):
        """The same for values per unwelded vertex (order: pieces, then grid)."""
        f, w = look[:2]
        return (value[self.tri[f]] * w).sum(1).reshape(size, size)

    def bake(self, value, look, size):
        """Vertex values -> image; texels outside the pieces take the nearest edge value, so no seam can bleed."""
        f, w = look[:2]
        return (value[self.vid[self.tri[f]]] * w).sum(1).reshape(size, size)


# --- photo ------------------------------------------------------------------------------------------------------------
@wp.func
def cr(t: float, k: int):
    """Catmull-Rom weights."""
    if k == 0:
        return ((-0.5 * t + 1.0) * t - 0.5) * t
    if k == 1:
        return (1.5 * t - 2.5) * t * t + 1.0
    if k == 2:
        return ((-1.5 * t + 2.0) * t + 0.5) * t
    return (0.5 * t - 0.5) * t * t


@wp.kernel
def cubic_kernel(im: wp.array2d(dtype=wp.vec3), p: wp.array(dtype=wp.vec2), out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    x, y = p[i][0], p[i][1]
    x0, y0 = int(wp.floor(x)), int(wp.floor(y))
    fx, fy = x - float(x0), y - float(y0)
    s = wp.vec3(0.0, 0.0, 0.0)
    for a in range(4):
        for b in range(4):
            s = s + cr(fy, a) * cr(fx, b) * im[wp.clamp(y0 + a - 1, 0, im.shape[0] - 1), wp.clamp(x0 + b - 1, 0, im.shape[1] - 1)]
    out[i] = s


def cubic(im, x, y, dev):
    """Bicubic samples of an H x W x 3 array at pixel-centre coordinates."""
    o = wp.zeros(len(x), dtype=wp.vec3, device=dev)
    wp.launch(cubic_kernel, len(x), [wp.array(np.ascontiguousarray(im, np.float32), dtype=wp.vec3, ndim=2, device=dev), wp.array(np.stack([x, y], 1).astype(np.float32), dtype=wp.vec2, device=dev)], [o], device=dev)
    return o.numpy()


@wp.kernel
def curve_kernel(c: wp.array(dtype=wp.vec2), p: wp.array(dtype=wp.vec2), out: wp.array(dtype=float)):
    i = wp.tid()
    m = float(1.0e9)
    for k in range(c.shape[0] - 1):
        a, d = c[k], c[k + 1] - c[k]
        t = wp.clamp(wp.dot(p[i] - a, d) / wp.max(wp.dot(d, d), 1.0e-14), 0.0, 1.0)
        m = wp.min(m, wp.length_sq(p[i] - a - t * d))
    out[i] = wp.sqrt(m)


def polyline_distance(p, c, dev):
    o = wp.zeros(len(p), dtype=float, device=dev)
    wp.launch(curve_kernel, len(p), [wp.array(np.asarray(c, np.float32), dtype=wp.vec2, device=dev), wp.array(p.astype(np.float32), dtype=wp.vec2, device=dev)], [o], device=dev)
    return o.numpy()


def photo_frame(side):
    """Canvas pixel of the pattern origin and canvas pixels per garment height."""
    lm = side["landmarks_canvas_px"]
    k = side["canvas"]["scale"]
    return dict(cx=(lm["viewer_left"]["armpit"][0] + lm["viewer_right"]["armpit"][0]) / 2, top=side["bbox_photo_px"][1] * k + side["canvas"]["translate"][1], height=side["height_px"] * k)


def printed(P, ink, reach=0.012):
    """0..1 per vertex: how close the cloth is to printed strokes (front piece only)."""
    im, fr = ink
    s = fr["height"] / P["size"]["length"]
    r = int(reach * s)
    a = im[..., 0]
    small = a[:a.shape[0] // 16 * 16, :a.shape[1] // 16 * 16].reshape(a.shape[0] // 16, 16, -1, 16).max((1, 3))
    k = max(1, r // 16)
    d = np.max([np.roll(small, (i, j), (0, 1)) for i in range(-k, k + 1) for j in range(-k, k + 1) if i * i + j * j <= k * k + 1], 0)
    for _ in range(3):
        d = (d + np.roll(d, 1, 0) + np.roll(d, -1, 0) + np.roll(d, 1, 1) + np.roll(d, -1, 1)) / 5
    x, out = P["flat"]["front"], np.zeros(P["n"])
    r, c = (fr["top"] - x[..., 1] * s) / 16, (fr["cx"] + x[..., 0] * s) / 16
    out[P["ids"]["front"]] = d[np.clip(r.astype(int), 0, d.shape[0] - 1), np.clip(c.astype(int), 0, d.shape[1] - 1)]
    return out


to_linear = lambda s: np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
to_srgb = lambda x: np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 0) ** (1 / 2.4) - 0.055)


def tee_seams(P, name, x, dev):
    """Darkening (0..1) of stitch lines and seam joints, in pattern metres. Fine lines only; drape comes from the mesh."""
    s, X, Y = P["size"], x[..., 0], x[..., 1]
    line = lambda d, w: np.exp(-(d / w) ** 2)
    dash = lambda t: 0.45 + 0.55 * (np.cos(2 * np.pi * t / 0.0032) > -0.45)
    out = np.zeros(X.shape, np.float32)
    if name in ("front", "back"):
        h = Y + s["length"]
        out = np.maximum(out, 0.50 * np.maximum(line(h - 0.0200, 0.0005), line(h - 0.0145, 0.0005)) * dash(X))  # cover stitch
        G = P["flat"][name]
        edge = np.concatenate([G[P["grid"]["ns"]:, -1], G[-1, ::-1][:P["grid"]["nsh"] + 1]])                     # armhole + shoulder
        near = (np.abs(X) > s["neck_w"] - 0.02) & (Y > s["armpit_y"] - 0.02)
        d = polyline_distance(np.stack([np.abs(X[near]), Y[near]], -1), edge, dev)
        out[near] = np.maximum(out[near], 0.85 * line(d, 0.0011))
        neck = G[-1, P["grid"]["nsh"]:P["grid"]["nx"] - P["grid"]["nsh"] + 1]
        near = (np.abs(X) < s["neck_w"] + 0.03) & (Y > -0.13)
        d = polyline_distance(np.stack([X[near], Y[near]], -1), neck, dev)
        out[near] = np.maximum(out[near], np.maximum(1.0 * line(d, 0.0013), 0.45 * line(d - 0.0050, 0.0005)))
        side = np.abs(X) - np.interp(Y, G[:P["grid"]["ns"] + 1, -1, 1], G[:P["grid"]["ns"] + 1, -1, 0])
        out = np.maximum(out, 0.55 * line(side, 0.0009) * (Y < s["armpit_y"]))
    elif name == "rib":
        out = np.maximum(out, 1.0 * line(Y, 0.0012))
    else:
        h = Y + s["sleeve_under"]
        out = np.maximum(out, 0.50 * np.maximum(line(h - 0.0200, 0.0005), line(h - 0.0145, 0.0005)) * dash(X))
        d = polyline_distance(x.reshape(-1, 2), P["flat"][name][0], dev).reshape(X.shape)
        out = np.maximum(out, 0.85 * line(d, 0.0011))
    return out


def tee_textures(P, atlas, photos, ao_wide, ao_fold, sheen_w, rough_w):
    """Base colour (4096 and 2048), occlusion/roughness, sheen. photos: front, front_ink, back (RGB 0..1) with their frames."""
    big = 2 * TEX
    look = atlas.lookup(TEX)
    lookb = atlas.lookup(big)
    pb, ps = np.where(lookb[2] < 14, atlas.piece[lookb[0]], -1), np.where(look[2] < 14, atlas.piece[look[0]], -1)  # 14 px bleed around each piece
    base, ink, shade = np.empty((big * big, 3), np.float32), np.zeros(big * big, np.float32), np.zeros(TEX * TEX, np.float32)
    base[:] = np.median(photos["back"][0][::16, ::16].reshape(-1, 3), 0)
    grid = lambda i, n: (np.stack([i % n, i // n], 1) + 0.5) * (TEX / n)
    density = {}
    for k, n in enumerate(PIECES):
        i = np.flatnonzero(ps == k)
        shade[i] = tee_seams(P, n, from_px(atlas.L, n, grid(i, TEX)), atlas.dev)
        i = np.flatnonzero(pb == k)
        x = from_px(atlas.L, n, grid(i, big))
        src = "front" if n == "front" else "back"
        im, fr = photos[src]
        s = fr["height"] / P["size"]["length"]
        X, Y = x[:, 0], x[:, 1]
        if n == "back":
            X = -X
        elif n != "front":  # sleeves and rib: plain cloth of the back picture, away from its outline
            X, Y = 0.55 * X, Y * 0.8 - 0.33
        cx, cy = fr["cx"] + X * s - 0.5, fr["top"] - Y * s - 0.5
        base[i] = cubic(im, cx, cy, atlas.dev)
        if n == "front":
            ink[i] = cubic(photos["front_ink"][0], cx, cy, atlas.dev)[:, 0]
        density[n] = round(atlas.L[n]["density"] / 1000, 3)
    base, ink, shade = base.reshape(big, big, 3), np.clip(ink, 0, 1).reshape(big, big), shade.reshape(TEX, TEX)
    up = lambda a: np.asarray(Image.fromarray(a.astype(np.float32)).resize((big, big), Image.BICUBIC))
    fold = atlas.bake(ao_fold, look, TEX)
    keep = 1 - 0.090 * (1 - np.exp(-5 * np.clip(1 - up(fold), 0, 1))) - 0.055 * up(shade)      # linear light; at most 14 % darker, no hard limit line
    base = to_srgb(to_linear(np.clip(base, 0, 1)) * keep[..., None])
    rng = np.random.default_rng(4)
    grain = np.asarray(Image.fromarray(rng.normal(0, 1, (TEX, TEX)).astype(np.float32)).resize((big, big), Image.BICUBIC))
    base = np.clip(base + 0.0022 * grain[..., None] * (1 - ink[..., None]), 0, ALBEDO_CLIP)
    half = lambda a: a.reshape(TEX, 2, TEX, 2, *a.shape[2:]).mean((1, 3))
    base2, ink2, shade2 = half(base), half(ink), shade
    x0, y0, x1, y1 = FACING_PATCH                                                              # plain cloth, lighter towards the top: inside of the openings
    row = FACING_TONES[1] + (FACING_TONES[0] - FACING_TONES[1]) * np.clip((np.arange(y0, y1) - y0 - 8) / (y1 - y0 - 16), 0, 1)
    base2[y0:y1, x0:x1] = to_srgb(to_linear(np.median(photos["back"][0][::16, ::16].reshape(-1, 3), 0)) * (0.9 + 0.1 * row)[:, None, None])  # nearly plain: darkness inside is occlusion, not dye
    ao = np.clip(atlas.bake(ao_wide, look, TEX) ** 1.6 * (1 - 0.25 * shade2), 0, 1)
    ao[y0:y1, x0:x1] = row[:, None] ** 1.6
    n = np.asarray(Image.fromarray(rng.normal(0, 1, (TEX // 4, TEX // 4)).astype(np.float32)).resize((TEX, TEX), Image.BICUBIC))
    rough = np.clip(rough_w + 0.005 + 0.012 * n - 0.045 * ink2, 0.785, 0.895)
    sheen = sheen_w + (SHEEN_INK - sheen_w) * ink2
    return dict(base4k=base, base2k=base2, orm=np.dstack([ao, rough, 0 * ao]), sheen=sheen, ink=ink2, density=density)


def tile_normal(h, strength):
    g = [(np.roll(h, -1, k) - np.roll(h, 1, k)) * strength for k in (1, 0)]  # row 0 is the top: green points up in the image
    n = np.dstack([-g[0], g[1], np.ones_like(h)])
    return n / np.linalg.norm(n, axis=2, keepdims=True) * 0.5 + 0.5


def rib_tile(size=512, ribs=8, courses=24):
    y, x = np.mgrid[0:size, 0:size] / size
    f = np.abs(np.sin(np.pi * x * ribs)) ** 0.7
    return tile_normal(4.5 * f + 0.5 * f * (0.5 + 0.5 * np.cos(2 * np.pi * (y * courses - 0.5 * np.abs((x * ribs * 2) % 1 - 0.5)))), 1.6)


def png(a, **kw):
    b = io.BytesIO()
    Image.fromarray(np.round(np.clip(a, 0, 1) * 255).astype(np.uint8)).save(b, "PNG", **kw)
    return b.getvalue()


def jpeg(a, q):
    b = io.BytesIO()
    Image.fromarray(np.round(np.clip(a, 0, 1) * 255).astype(np.uint8)).save(b, "JPEG", quality=q, subsampling=0, optimize=True)
    return b.getvalue()


# --- web mesh ---------------------------------------------------------------------------------------------------------
def facing_uv(L, tone, along):
    """A darker inside through the occlusion map, not through vertex colours: importers and /verify then still see one plain base-colour image."""
    x0, y0, x1, y1 = L["_facing"]
    m = 8 if y1 - y0 > 100 else 4
    t = (FACING_TONES[1] - np.clip(tone, *FACING_TONES)) / (FACING_TONES[1] - FACING_TONES[0])
    return np.stack([x0 + m + along * (x1 - x0 - 2 * m), y0 + m + t * (y1 - y0 - 2 * m)], -1) / TEX


def inside_rows(P):
    """{piece: [(first row, last row, first column, last column, row at the opening)]}: turned-in cloth that can be seen through the openings."""
    g = P["grid"]
    if "band" in P["ids"]:
        R = len(P["depth"]) - 1
        d = {n: [(R - 6, R, 0, None, R)] for n in P["ids"] if n != "band"}
        return {**d, "band": [(0, g["band"], 0, None, g["band"])]}, {**{n: R for n in d}, "band": g["band"]}
    top = g["ns"] + g["na"]
    d = {"front": [(0, 8, 0, g["nx"], 0), (top - 5, top, g["nsh"] - 2, g["nx"] - g["nsh"] + 2, top)], "rib": [(0, g["nr"], 0, None, g["nr"])], "sleeve_left": [(3, g["nl"], 0, None, g["nl"])]}
    d["back"], d["sleeve_right"] = d["front"], d["sleeve_left"]
    return d, {"front": 0, "back": 0, "sleeve_left": g["nl"], "sleeve_right": g["nl"], "rib": g["nr"]}


def web_parts(P0, X, N, atlas, thick, tile, trims=None):
    """The coarse grid as web mesh: outer layer, turned-in facing at the openings, and the rim between them."""
    out, (facing, rims) = {}, inside_rows(P0)
    add = lambda mat, *a: out.setdefault(mat, []).append(a)
    fl = lambda v: v.reshape(-1, v.shape[-1])
    for n, a in P0["ids"].items():
        sg, mat, flat = P0["sign"][n], "rib" if n == "rib" else "cloth", P0["flat"][n]
        uv0, uv1 = to_px(atlas.L, n, flat) / TEX, flat * [1, -1] / (RIB_TILE if n == "rib" else tile)
        x, m = X[a], N[a]
        R, C = a.shape[0] - 1, a.shape[1] - 1
        idx = np.arange(a.size).reshape(a.shape)
        quad = lambda r0, r1, c0, c1: np.stack([idx[r0:r1, c0:c1], idx[r0:r1, c0 + 1:c1 + 1], idx[r0 + 1:r1 + 1, c0 + 1:c1 + 1], idx[r0 + 1:r1 + 1, c0:c1]], -1).reshape(-1, 4)
        q = quad(0, R, 0, C)
        along = np.tile(np.linspace(0, 1, C + 1), R + 1)
        add(mat, fl(x + thick * m), fl(m), fl(uv0), fl(uv1), q if sg > 0 else q[:, ::-1])
        for r0, r1, c0, c1, opening in facing[n]:
            q = quad(r0, r1, c0, C if c1 is None else c1)
            tone = np.clip(0.80 - 0.030 * np.abs(np.arange(R + 1) - opening)[:, None].repeat(C + 1, 1), 0.55, 1).ravel()
            add(mat, fl(x), fl(-m), facing_uv(atlas.L, tone, along), fl(uv1), q[:, ::-1] if sg > 0 else q)
        r = rims[n]
        o, i = x[r] + thick * m[r], x[r]
        e = x[r] - x[r + 1 if r == 0 else r - 1]
        e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
        k = np.arange(C)
        q = np.stack([k, k + 1, k + 1 + C + 1, k + C + 1], 1)
        flip = (np.cross(o[1] - o[0], i[0] - o[0]) * e[0]).sum() < 0
        add(mat, np.r_[o, i], np.r_[e, e], facing_uv(atlas.L, np.repeat([0.97, 0.85], C + 1), np.tile(along[:C + 1], 2)), np.r_[uv1[r], uv1[r]], q[:, ::-1] if flip else q)
    if trims is not None:
        add("cloth", *trims)
    res = {}
    for mat, parts in out.items():
        off, acc = 0, [[] for _ in range(5)]
        for p in parts:
            for k in range(4):
                acc[k].append(p[k])
            acc[4].append(p[4] + off)
            off += len(p[0])
        P_, N_, U0, U1, Q = (np.concatenate(z) for z in acc)
        d02, d13 = np.linalg.norm(P_[Q[:, 0]] - P_[Q[:, 2]], axis=1), np.linalg.norm(P_[Q[:, 1]] - P_[Q[:, 3]], axis=1)
        s = (d02 <= d13)[:, None, None]                                                      # shorter diagonal
        T = np.where(s, Q[:, [[0, 1, 2], [0, 2, 3]]], Q[:, [[0, 1, 3], [1, 2, 3]]]).reshape(-1, 3)
        area = np.linalg.norm(np.cross(P_[T[:, 1]] - P_[T[:, 0]], P_[T[:, 2]] - P_[T[:, 0]]), axis=1)
        res[mat] = dict(pos=P_, nrm=N_, uv0=U0, uv1=U1, tri=T[area > 1e-12])
    return res


def write_glb(path, name, parts, images, look):
    """images: role -> (bytes, mime); roles base, orm, normal_<material>, optional sheen. look: PBR numbers of the fabric preset.
    look["materials"], optional: {material: other numbers}, for a lining or buttons."""
    blob, views, acc = bytearray(), [], []

    def view(b, target=None):
        while len(blob) % 4:
            blob.append(0)
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(b), **({"target": target} if target else {})})
        blob.extend(b)
        return len(views) - 1

    def accessor(a, kind, ct, target, mm=False):
        d = {"bufferView": view(a.tobytes(), target), "componentType": ct, "count": len(a), "type": kind}
        if mm:
            d.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        acc.append(d)
        return len(acc) - 1
    ax = lambda v: np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1).astype(np.float32)               # Blender -> glTF axes
    prims = []
    for k, d in enumerate(parts.values()):
        nn = d["nrm"] / np.maximum(np.linalg.norm(d["nrm"], axis=1, keepdims=True), 1e-12)
        prims.append({"attributes": {"POSITION": accessor(ax(d["pos"]), "VEC3", 5126, 34962, True), "NORMAL": accessor(ax(nn), "VEC3", 5126, 34962),
                                     "TEXCOORD_0": accessor(d["uv0"].astype(np.float32), "VEC2", 5126, 34962), "TEXCOORD_1": accessor(d["uv1"].astype(np.float32), "VEC2", 5126, 34962)},
                      "indices": accessor(d["tri"].ravel().astype(np.uint32), "SCALAR", 5125, 34963), "material": k})
    names = list(images)
    imgs = [{"name": f"{name}_{n}", "mimeType": images[n][1], "bufferView": view(images[n][0])} for n in names]
    tex = lambda n, uv=0, **kw: {"index": names.index(n), "texCoord": uv, **kw}

    def ext(m):
        k = {**look, **look.get("materials", {}).get(m, {})}
        sheen = {"sheenColorFactor": [round(k["sheen_weight"] * t, 5) for t in k["sheen_tint_srgb"]], "sheenRoughnessFactor": k["sheen_roughness"]}
        if "sheen" in images:
            sheen["sheenColorTexture"] = tex("sheen")
        return {"KHR_materials_sheen": sheen, "KHR_materials_specular": {"specularFactor": 2 * k["specular_ior_level"]}}
    mats = [{"name": f"{name}_{m}", "doubleSided": True,
             "pbrMetallicRoughness": {"baseColorTexture": tex("base"), "metallicRoughnessTexture": tex("orm"), "metallicFactor": 0.0, "roughnessFactor": 1.0},
             "occlusionTexture": tex("orm", strength=1.0), "normalTexture": tex(f"normal_{m}", 1, scale=0.9),
             "extensions": ext(m)} for m in parts]
    g = {"asset": {"version": "2.0", "generator": "multi-layer phase 2"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": name}],
         "meshes": [{"name": name, "primitives": prims}], "materials": mats, "textures": [{"source": i, "sampler": 0} for i in range(len(names))], "images": imgs,
         "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}], "accessors": acc, "bufferViews": views, "buffers": [{"byteLength": 0}],
         "extensionsUsed": ["KHR_materials_sheen", "KHR_materials_specular"]}
    while len(blob) % 4:
        blob.append(0)
    g["buffers"][0]["byteLength"] = len(blob)
    j = json.dumps(g, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(j) + len(blob)) + struct.pack("<II", len(j), 0x4E4F534A) + j + struct.pack("<II", len(blob), 0x004E4942) + blob)


# --- trims of the trousers --------------------------------------------------------------------------------------------
# Photo positions in metres (1826 photo px = 1 m): x from the centre line as the viewer sees it, v above (+) or below (-) the waist seam.
LOOPS = [("front", -0.0850), ("front", 0.0873), ("back", -0.1352), ("back", 0.0), ("back", 0.1352)]
LOOP_V, LOOP_W, LOOP_H = (-0.0105, 0.0415), 0.0105, 0.0022
BUTTONS = [("front", 0.0125, 0.0211, 0.0104), ("back", -0.1112, -0.0965, 0.0083), ("back", 0.1106, -0.0965, 0.0083)]  # side, x, v, radius


def ring_x(P, side, x):
    """Photo x -> coordinate along the waistband (0 = centre front)."""
    if side == "front":
        return x
    g = float(np.ptp(P["flat"]["band"][0, :, 0])) / 2
    return x + g if x < 0 else x - g


def trim_height(P):
    """Extra thickness (m) of the waistband vertices under belt loops and the button, for everything that collides with the trousers."""
    h = np.zeros(P["n"])
    a, x = P["ids"]["band"], P["flat"]["band"]
    for side, c in LOOPS:
        u = np.abs(x[..., 0] - ring_x(P, side, c))
        if side == "back" and c == 0:
            u = np.minimum(np.abs(x[..., 0] - x[..., 0].min()), np.abs(x[..., 0] - x[..., 0].max()))
        h[a] = np.maximum(h[a], (LOOP_H + 0.0006) * (u < LOOP_W / 2 + 0.006))
    s, c, v, r = BUTTONS[0]
    h[a] = np.maximum(h[a], 0.0032 * (np.hypot(x[..., 0] - c, x[..., 1] - v) < r + 0.006))
    return h


def surface_at(P, X, N, side, x, v):
    """Outer cloth position and normal at photo positions (x, v) of the trousers; arrays of equal shape."""
    x, v = np.broadcast_arrays(np.asarray(x, float), np.asarray(v, float))
    p, n = np.empty((x.size, 3)), np.empty((x.size, 3))
    B, bf = P["ids"]["band"], P["flat"]["band"]
    for i, (a, h) in enumerate(zip(x.ravel(), v.ravel())):
        if h >= 0:
            ids, row, cols = B, h / P["size"]["band"] * (B.shape[0] - 1), bf[0, :, 0]
            q = float(ring_x(P, side, a))
        else:
            left = (a > 0) == (side == "front")
            ids = P["ids"][f"{side}_{'left' if left else 'right'}"]
            row, q = float(np.interp(-h, P["depth"], np.arange(len(P["depth"])))), abs(a)
        r = min(int(row), ids.shape[0] - 2)
        acc_p, acc_n = 0, 0
        for rr, wr in ((r, 1 - (row - r)), (r + 1, row - r)):
            c = cols if h >= 0 else P["x"][side][rr]
            k = min(max(int(np.searchsorted(c, q)) - 1, 0), len(c) - 2)
            t = np.clip((q - c[k]) / max(c[k + 1] - c[k], 1e-9), 0, 1)
            for kk, wk in ((k, 1 - t), (k + 1, t)):
                acc_p, acc_n = acc_p + wr * wk * X[ids[rr, kk]], acc_n + wr * wk * N[ids[rr, kk]]
        p.reshape(-1, 3)[i], n.reshape(-1, 3)[i] = acc_p, acc_n / np.linalg.norm(acc_n)
    return p.reshape(*x.shape, 3), n.reshape(*x.shape, 3)


def make_trims(P, X, N, L, thick):
    """Belt loops and buttons as small raised pieces over the cloth: (positions, normals, uv0, uv1, quads)."""
    parts, off = [], 0

    def grid_piece(p, uv, closed=False):
        nonlocal off
        r, c = p.shape[:2]
        i = np.arange(r * c).reshape(r, c)
        q = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
        parts.append((p.reshape(-1, 3), uv.reshape(-1, 2), q + off))
        off += r * c
    for (side, cx), box in zip(LOOPS, L["_trims"]):
        s = np.array([-1, -1, -0.80, 0, 0.80, 1, 1]) * LOOP_W / 2
        hs = np.array([-0.0004, 0.6, 1, 1, 1, 0.6, -0.0004]) * np.r_[1, [LOOP_H] * 5, 1]
        t = np.r_[0, np.linspace(0, 1, 12), 1]
        ht = np.r_[-0.0004, 0.45, 0.8, np.ones(8), 0.8, 0.45, -0.0004]
        v = LOOP_V[0] + t * (LOOP_V[1] - LOOP_V[0])
        V, S = np.meshgrid(v, s, indexing="ij")
        p, n = surface_at(P, X, N, side, cx + S, V)
        base = p[:, 3:4]                                                                     # a flat strip: it does not follow the cloth sideways
        m = n[:, 3:4] / np.linalg.norm(n[:, 3:4], axis=2, keepdims=True)
        across = p[:, -1:] - p[:, :1]
        across /= np.linalg.norm(across, axis=2, keepdims=True)
        h = np.minimum(hs[None, :], np.where(ht[:, None] < 0, -0.0004, ht[:, None] * LOOP_H))
        p = base + across * S[..., None] + m * (thick + h)[..., None]
        x0, y0, x1, y1 = box
        uv = np.stack([x0 + 3 + t[:, None].repeat(len(s), 1) * (x1 - x0 - 6), y0 + 3 + (S / LOOP_W + 0.5) * (y1 - y0 - 6)], -1) / TEX
        grid_piece(p, uv)
    for (side, cx, cv, rad), box in zip(BUTTONS, L["_trims"][len(LOOPS):]):
        rr, hh = np.array([0, 0.55, 0.72, 0.92, 1.0, 1.0]), np.array([0.0016, 0.0016, 0.0021, 0.0022, 0.0014, -0.0004])
        a = np.linspace(0, 2 * np.pi, 25)
        u, w = rr[:, None] * np.cos(a), rr[:, None] * np.sin(a)
        c, n = surface_at(P, X, N, side, np.array([cx]), np.array([cv]))
        q, _ = surface_at(P, X, N, side, np.array([cx + 0.006]), np.array([cv]))
        n = n[0]
        ex = q[0] - c[0]
        ex -= n * (ex @ n)
        ex /= np.linalg.norm(ex)
        ey = np.cross(n, ex)
        p = c[0] + rad * (u[..., None] * ex + w[..., None] * ey) + (thick + hh)[:, None, None] * n
        x0, y0, x1, y1 = box
        grid_piece(p, np.stack([(x0 + x1) / 2 + u * (x1 - x0) * 0.46, (y0 + y1) / 2 - w * (y1 - y0) * 0.46], -1) / TEX)
    p, uv, q = (np.concatenate([a[k] for a in parts]) for k in range(3))
    # Outward orientation and normals per piece (all pieces are bumps on the cloth).
    nrm = np.zeros_like(p)
    for a in parts:
        ids = np.unique(a[2])
        f = np.cross(p[a[2][:, 2]] - p[a[2][:, 0]], p[a[2][:, 3]] - p[a[2][:, 1]])
        mid = p[ids].mean(0)
        axis = mid - [0, mid[1] * 0 - 0.02, mid[2]]
        s = np.sign((f @ (mid * [1, 1, 0] - [0, -0.03, 0])).sum())
        if s < 0:
            sel = np.isin(q[:, 0], ids)
            q[sel] = q[sel][:, ::-1]
            f = -f
        aq = a[2]
        for k in range(4):
            np.add.at(nrm, aq[:, k], f)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    return p, nrm, uv, uv * 0.05, q


# --- trouser textures -------------------------------------------------------------------------------------------------
M_PX = 1826 * 1.4                                                                             # canvas pixels per metre
FRAME = {"front": dict(cx=863.5 * 1.4 - 57.6, seam=360.4 * 1.4 - 273.7, curve=-2070.0, scale=0.9357 / 0.953),
         "back": dict(cx=863.5 * 1.4 - 56.9, seam=320.8 * 1.4 - 273.7, curve=500.0, scale=0.9554 / 0.953)}
CREASE_X = {"front": ((0.29, 0.33, 0.54, 0.69, 0.91), (0.089, 0.089, 0.0983, 0.1025, 0.1096)), "back": ((0.29, 0.40, 0.95), (0.092, 0.094, 0.1127))}


def photo_px(side, x, v):
    """Photo metres (x from the centre line, v above the waist seam) -> canvas pixels. The seam line is curved in the photo, straight on the pattern."""
    f = FRAME[side]
    bend = f["curve"] * np.clip(x, -0.15, 0.15) ** 2 * (1 - np.clip(-v / 0.20, 0, 1))
    return f["cx"] + x * M_PX - 0.5, f["seam"] + bend - v * M_PX * f["scale"] - 0.5


def plain_weave(im, box=(690, 1500, 1010, 2012)):
    """Mirror-tiled piece of flat cloth without its slow shading, as a zero-mean difference."""
    x0, y0, x1, y1 = box
    a = im[y0:y1, x0:x1]
    k = np.exp(-(np.arange(-30, 31) / 12.0) ** 2 / 2)
    k /= k.sum()
    pad = np.pad(a, ((30, 30), (30, 30), (0, 0)), "reflect")
    low = np.apply_along_axis(lambda r: np.convolve(r, k, "valid"), 0, pad)
    low = np.apply_along_axis(lambda r: np.convolve(r, k, "valid"), 1, low)
    d = a - low
    d -= d.mean((0, 1))
    d = np.concatenate([d, d[::-1]], 0)
    return np.concatenate([d, d[:, ::-1]], 1).astype(np.float32)


def trouser_textures(P, atlas, photos, masks, ao_wide, ao_fold, rough_w, size=2 * TEX):
    """photos, masks: front, back. A point of the pattern shows the photo at the same distance from the centre line (above) or from the leg crease
    (below), 1:1, so nothing is stretched; cloth the photo does not show (inside the pleats, around the sides) is the same weave."""
    s, L, dev = P["size"], atlas.L, atlas.dev
    look = atlas.lookup(size)
    piece = np.where(look[2] < 14, atlas.piece[look[0]], -1)
    names = list(P["ids"])
    A = {k: [] for k in ("xa", "xb", "v", "plain", "side", "inner", "mix", "pocket")}
    for n in names:
        shape = P["ids"][n].shape
        z = np.zeros(shape)
        if n == "band":
            x = P["flat"][n][..., 0]
            rows = dict(xa=x, xb=x, v=P["flat"][n][..., 1], plain=z, side=z + 1, inner=z + 1, mix=z, pocket=z + 1)
        else:
            side = n.split("_")[0]
            X, d = P["x"][side], np.repeat(P["depth"][:, None], shape[1], 1)
            sg = 1 if n in ("front_left", "back_right") else -1
            net, plain = X.copy(), z.copy()
            if side == "front":
                (a0, a1), (b0, b1) = P["feet"]
                w1, w2 = X[:, a1] - X[:, a0], X[:, b1] - X[:, b0]
                for c in range(shape[1]):
                    net[:, c] = X[:, c] if c <= a0 else X[:, a0] if c < a1 else X[:, c] - w1 if c <= b0 else X[:, b0] - w1 if c < b1 else X[:, c] - w1 - w2
                plain[:, a0 + 1:a1], plain[:, b0 + 1:b1] = 1, 1
            crease = X[:, P["crease"][side == "back"]][:, None]
            leg = np.interp(d, *CREASE_X[side]) + X - crease
            m = np.clip((d - 0.16) / 0.14, 0, 1)
            pocket = np.where((d < 0.165) & (side == "front"), (X[:, -1:] - 0.040 * (1 - d / 0.165)) - X, 1.0)
            rows = dict(xa=sg * net, xb=sg * np.maximum(leg, 0.0), v=-d, plain=plain, side=X[:, -1:] - X, inner=X - X[:, :1], mix=m * m * (3 - 2 * m), pocket=pocket)
        for k, q in rows.items():
            A[k].append(q.ravel())
    val = {k: atlas.bake_corners(np.concatenate(q), look, size).ravel() for k, q in A.items()}
    med = np.median(photos["front"][1500:2012, 690:1010].reshape(-1, 3), 0)
    tile = plain_weave(photos["front"])
    gx, gy = np.meshgrid(np.arange(size), np.arange(size))
    dens = np.array([L[n]["density"] for n in names])[np.maximum(piece, 0)] * size / TEX
    ty, tx = (gy.ravel() / dens * M_PX) % (tile.shape[0] - 1), (gx.ravel() / dens * M_PX) % (tile.shape[1] - 1)
    out = med + cubic(tile, tx, ty, dev)
    half = float(np.ptp(P["flat"]["band"][0, :, 0])) / 2
    band = names.index("band")
    for side in ("front", "back"):
        on = np.array([n.startswith(side) for n in names])[np.maximum(piece, 0)] & (piece >= 0)
        q = val["xa"]
        on |= (piece == band) & ((np.abs(q) < half / 2) == (side == "front"))
        i = np.flatnonzero(on)
        xa = val["xa"][i]
        if side == "back":
            xa = np.where(piece[i] == band, np.where(xa > 0, xa - half, xa + half), xa)
        col, wt = 0, 0
        for x, w in ((xa, 1 - val["mix"][i]), (val["xb"][i], val["mix"][i])):
            cx, cy = photo_px(side, x, val["v"][i])
            seen = cubic(masks[side], cx, cy, dev)[:, 0].clip(0, 1) * (1 - np.clip(val["plain"][i] * 1.6, 0, 1))
            col, wt = col + (w * seen)[:, None] * cubic(photos[side], cx, cy, dev), wt + w * seen
        out[i] = col + (1 - wt)[:, None] * out[i]
    line = lambda d, w: np.exp(-(d / w) ** 2)
    p = piece >= 0
    leg = p & (piece != band)
    shade = np.zeros(len(out))
    shade[leg] = np.maximum(0.55 * line(val["side"][leg], 0.0009), 0.40 * line(val["inner"][leg], 0.0009))
    front = leg & np.array([n.startswith("front") for n in names])[np.maximum(piece, 0)]
    shade[front] = np.maximum(shade[front], np.maximum(0.80 * line(val["pocket"][front], 0.0010), 0.25 * line(val["pocket"][front] - 0.0062, 0.0005)))
    shade[p] = np.maximum(shade[p], 0.55 * line(val["v"][p], 0.0008))
    fold = atlas.bake(ao_fold, look, size).ravel()
    keep = 1 - 0.16 * (1 - np.exp(-5 * np.clip(1 - fold, 0, 1))) - 0.45 * shade
    base = to_srgb(to_linear(np.clip(out, 0, 1)) * keep[:, None]).reshape(size, size, 3)
    k = size // TEX
    for (side, cx, *_), (x0, y0, x1, y1), what in zip(LOOPS + BUTTONS, L["_trims"], ["loop"] * len(LOOPS) + ["button"] * len(BUTTONS)):
        yy, xx = np.mgrid[y0 * k:y1 * k, x0 * k:x1 * k]
        u, w = (xx + 0.5 - x0 * k) / ((x1 - x0) * k), (yy + 0.5 - y0 * k) / ((y1 - y0) * k)
        if what == "loop":
            cc = 0.0 if side == "back" and cx else cx                                         # the side loops of the back are seen edge-on: use the centre one
            X, V = cc + (w - 0.5) * LOOP_W * 1.05, LOOP_V[0] + u * (LOOP_V[1] - LOOP_V[0])
            if side == "front":
                X = X + np.sign(cc) * 0.0  # the photo's loops lean slightly; the strip stays upright
        else:
            b = next(q for q in BUTTONS if q[0] == side and q[1] == cx)
            X, V = cx + (u - 0.5) * 2 * b[3] / 0.92, b[2] - (w - 0.5) * 2 * b[3] / 0.92
        px, py = photo_px(side, X.ravel(), V.ravel())
        base[y0 * k:y1 * k, x0 * k:x1 * k] = cubic(photos[side], px, py, dev).reshape(*X.shape, 3)
    x0, y0, x1, y1 = L["_facing"]
    base[y0 * k:y1 * k, x0 * k:x1 * k] = med
    look2 = atlas.lookup(TEX)
    ao = np.clip(atlas.bake(ao_wide, look2, TEX) ** 1.4, 0, 1)
    row = FACING_TONES[1] + (FACING_TONES[0] - FACING_TONES[1]) * np.clip((np.arange(y0, y1) - y0 - 4) / (y1 - y0 - 8), 0, 1)
    rng = np.random.default_rng(4)
    n = np.asarray(Image.fromarray(rng.normal(0, 1, (TEX // 4, TEX // 4)).astype(np.float32)).resize((TEX, TEX), Image.BICUBIC))
    rough = np.clip(rough_w + 0.012 * n, 0.745, 0.895)
    for i, (a0, b0, a1, b1) in enumerate(L["_trims"]):
        ao[b0:b1, a0:a1] = 0.95
        if i >= len(LOOPS):
            rough[b0:b1, a0:a1] = 0.45                                                        # horn buttons
    ao[y0:y1, x0:x1] = row[:, None] ** 1.6
    return dict(base=np.clip(base, 0, 1).astype(np.float32), orm=np.dstack([ao, rough, 0 * ao]))
