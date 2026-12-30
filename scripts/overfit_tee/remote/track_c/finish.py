"""From the settled cloth to textures and a web GLB. numpy, Pillow and Warp only: no Blender on the conversion path."""
import io
import json
import struct

import numpy as np
import warp as wp
from PIL import Image

import pattern as pt

TEX, THICK, JERSEY_TILE, RIB_TILE = 2048, 0.0014, 0.0228, 0.0192
SHEEN, SHEEN_INK, ALBEDO_CLIP = 0.28, 0.03, 0.860
PIECES = ("front", "back", "sleeve_left", "sleeve_right", "rib")


# --- clearance --------------------------------------------------------------------------------------------------------
@wp.kernel
def signed_gap(mesh: wp.uint64, p: wp.array(dtype=wp.vec3), gap: wp.array(dtype=float), away: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    gap[i] = 1.0
    q = wp.mesh_query_point_sign_normal(mesh, p[i], 0.06)
    if q.result:
        d = p[i] - wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        l = wp.length(d)
        gap[i] = l * q.sign
        away[i] = wp.mesh_eval_face_normal(mesh, q.face)
        if l > 2.0e-4:
            away[i] = d / l * q.sign


def clear_skin(X, T, body, dev, target, k=5, rounds=40, normals=None):
    """Lift faces that cut closer to the skin than target. Coarse faces bridge curved skin although their corners are clear.
    normals: also keep the outer face of the cloth (THICK along the normal) clear; in an armpit fold it is the side that looks at the skin."""
    a, b = np.meshgrid(np.arange(k + 1), np.arange(k + 1))
    m = a + b <= k
    W = np.stack([a[m], b[m], k - a[m] - b[m]], 1) / k
    X, first = X.copy(), None
    for r in range(rounds):
        P = np.einsum("sk,tkc->tsc", W, X[T]).reshape(-1, 3)
        g, w = wp.zeros(len(P), dtype=float, device=dev), wp.zeros(len(P), dtype=wp.vec3, device=dev)
        wp.launch(signed_gap, len(P), [body.mesh.id, wp.array(P.astype(np.float32), dtype=wp.vec3, device=dev)], [g, w], device=dev)
        gap, away = g.numpy().astype(float), w.numpy().astype(float)
        if normals is not None:
            P = P + THICK * np.einsum("sk,tkc->tsc", W, normals[T]).reshape(-1, 3)
            wp.launch(signed_gap, len(P), [body.mesh.id, wp.array(P.astype(np.float32), dtype=wp.vec3, device=dev)], [g, w], device=dev)
            g2, w2 = g.numpy().astype(float), w.numpy().astype(float)
            away = np.where((g2 < gap)[:, None], w2, away)
            gap = np.minimum(gap, g2)
        first = float(gap.min()) if first is None else first
        bad = np.flatnonzero(gap < target)
        if not len(bad):
            break
        push, wt = np.zeros_like(X), np.zeros(len(X))
        t, s = bad // len(W), bad % len(W)
        for c in range(3):
            q = W[s, c] * (target + 1e-4 - gap[bad])
            np.add.at(push, T[t, c], q[:, None] * away[bad]), np.add.at(wt, T[t, c], W[s, c])
        X += 1.2 * push / np.maximum(wt, 1e-9)[:, None]
    return X, {"min_before_mm": round(first * 1000, 3), "min_after_mm": round(float(gap.min()) * 1000, 3), "rounds": r}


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


def fold_ao(X, T, N, dev, reach, rays=384, smooth=6):
    V = lambda a: wp.array(a.astype(np.float32), dtype=wp.vec3, device=dev)
    m = wp.Mesh(points=V(X), indices=wp.array(T.ravel().astype(np.int32), dtype=int, device=dev))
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


def layout(P, front_density=2100.0, pad=10):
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
    return {n: dict(x=float(x), y=float(y), density=float(d), lo=box[n][0], hi=box[n][1]) for n, (x, y, d) in out.items()}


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

    def __init__(self, P, dev):
        self.L, self.P, self.dev = layout(P), P, dev
        vid, px, tri, piece, off = [], [], [], [], 0
        for k, n in enumerate(PIECES):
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


def seam_shade(P, name, x, dev):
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


def textures(P, atlas, photos, ao_wide, ao_fold):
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
        shade[i] = seam_shade(P, n, from_px(atlas.L, n, grid(i, TEX)), atlas.dev)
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
    rough = np.clip(0.845 + 0.012 * n - 0.045 * ink2, 0.785, 0.895)
    sheen = SHEEN + (SHEEN_INK - SHEEN) * ink2
    return dict(base4k=base, base2k=base2, orm=np.dstack([ao, rough, 0 * ao]), sheen=sheen, ink=ink2, density=density)


def tile_normal(h, strength):
    g = [(np.roll(h, -1, k) - np.roll(h, 1, k)) * strength for k in (1, 0)]  # row 0 is the top: green points up in the image
    n = np.dstack([-g[0], g[1], np.ones_like(h)])
    return n / np.linalg.norm(n, axis=2, keepdims=True) * 0.5 + 0.5


def jersey_tile(size=768, wales=24, courses=28):
    """Face side of single jersey: columns of V-shaped loops, slightly uneven yarn. Seamless."""
    y, x = np.mgrid[0:size, 0:size] / size
    rng = np.random.default_rng(8)
    f = np.fft.fft2(rng.normal(0, 1, (size, size)))
    k = np.hypot(*np.meshgrid(np.fft.fftfreq(size) * size, np.fft.fftfreq(size) * size))
    wob = lambda c: (lambda a: a / a.std())(np.real(np.fft.ifft2(f * np.exp(-(k / c) ** 2))))
    u, v = x * wales + 0.05 * wob(10), y * courses + 0.07 * wob(14)
    fx = u % 1 - 0.5
    leg = np.sqrt(np.clip(1 - ((np.abs(fx) - 0.25) / 0.27) ** 2, 0, 1))
    loop = 0.5 + 0.5 * np.cos(2 * np.pi * (v - 0.9 * np.abs(fx)))
    return tile_normal(leg * (0.55 + 0.45 * loop) * (1 + 0.10 * wob(30)), 1.5)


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
def facing_uv(tone, along):
    """A darker inside through the occlusion map, not through vertex colours: importers and /verify then still see one plain base-colour image."""
    x0, y0, x1, y1 = FACING_PATCH
    t = (FACING_TONES[1] - np.clip(tone, *FACING_TONES)) / (FACING_TONES[1] - FACING_TONES[0])
    return np.stack([x0 + 8 + along * (x1 - x0 - 16), y0 + 8 + t * (y1 - y0 - 16)], -1) / TEX


def web_mesh(P0, P1, X1, N1, atlas, body, dev):
    """Every second vertex of the simulation grid: outer layer, turned-in facing at the openings, and the rim between them."""
    n0 = P0["n"]
    X, N = np.zeros((n0, 3)), np.zeros((n0, 3))
    for n in PIECES:
        X[P0["ids"][n]], N[P0["ids"][n]] = X1[P1["ids"][n][::2, ::2]], N1[P1["ids"][n][::2, ::2]]
    T0 = np.concatenate([P0["quads"][:, [0, 1, 2]], P0["quads"][:, [0, 2, 3]]])
    X, info = clear_skin(X, T0, body, dev, 0.0032, k=6, normals=N)
    out = {"jersey": [], "rib": []}
    g = P0["grid"]
    facing = {"front": [(0, 8, 0, g["nx"]), (g["ns"] + g["na"] - 5, g["ns"] + g["na"], g["nsh"] - 2, g["nx"] - g["nsh"] + 2)], "rib": [(0, g["nr"], 0, None)],
              "sleeve_left": [(3, g["nl"], 0, None)]}
    facing["back"], facing["sleeve_right"] = facing["front"], facing["sleeve_left"]
    rims = {"front": 0, "back": 0, "sleeve_left": -1, "sleeve_right": -1, "rib": -1}

    def add(mat, pos, nrm, uv0, uv1, q):
        out[mat].append((pos, nrm, uv0, uv1, q))
    for n in PIECES:
        a, sg, mat = P0["ids"][n], P0["sign"][n], "rib" if n == "rib" else "jersey"
        flat = P0["flat"][n]
        uv0, uv1 = to_px(atlas.L, n, flat) / TEX, flat * [1, -1] / (RIB_TILE if n == "rib" else JERSEY_TILE)
        x, m = X[a], N[a]
        idx = np.arange(a.size).reshape(a.shape)
        quad = lambda r0, r1, c0, c1: np.stack([idx[r0:r1, c0:c1], idx[r0:r1, c0 + 1:c1 + 1], idx[r0 + 1:r1 + 1, c0 + 1:c1 + 1], idx[r0 + 1:r1 + 1, c0:c1]], -1).reshape(-1, 4)
        R, C = a.shape[0] - 1, a.shape[1] - 1
        q = quad(0, R, 0, C)
        fl = lambda v: v.reshape(-1, v.shape[-1])
        along = np.tile(np.linspace(0, 1, C + 1), R + 1)
        add(mat, fl(x + THICK * m), fl(m), fl(uv0), fl(uv1), q if sg > 0 else q[:, ::-1])
        d = np.zeros(a.shape)                                                                # rows away from the opening
        for r0, r1, c0, c1 in facing[n]:
            q = quad(r0, r1, c0, C if c1 is None else c1)
            opening = rims[n] % (R + 1) if (n not in ("front", "back") or r0 == 0) else R
            d = np.abs(np.arange(R + 1) - opening)[:, None].repeat(C + 1, 1)
            col = np.clip(0.80 - 0.030 * d, 0.55, 1).ravel()
            add(mat, fl(x), fl(-m), facing_uv(col, along), fl(uv1), q[:, ::-1] if sg > 0 else q)
        r = rims[n] % (R + 1)                                                                # rim strip
        o, i = x[r] + THICK * m[r], x[r]
        e = x[r] - x[r + 1 if r == 0 else r - 1]
        e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
        k = np.arange(C)
        q = np.stack([k, k + 1, k + 1 + C + 1, k + C + 1], 1)
        t = np.cross(o[1] - o[0], i[0] - o[0])
        flip = (t * e[0]).sum() < 0
        add(mat, np.r_[o, i], np.r_[e, e], facing_uv(np.repeat([0.97, 0.85], C + 1), np.tile(along[:C + 1], 2)), np.r_[uv1[r], uv1[r]], q[:, ::-1] if flip else q)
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
        res[mat] = dict(pos=P_, nrm=N_, uv0=U0, uv1=U1, tri=T)
    return res, info


def write_glb(path, parts, images):
    """images: name -> (bytes, mime). One mesh, two primitives (jersey, rib)."""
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
    for k, (m, d) in enumerate(parts.items()):
        nn = d["nrm"] / np.linalg.norm(d["nrm"], axis=1, keepdims=True)
        prims.append({"attributes": {"POSITION": accessor(ax(d["pos"]), "VEC3", 5126, 34962, True), "NORMAL": accessor(ax(nn), "VEC3", 5126, 34962),
                                     "TEXCOORD_0": accessor(d["uv0"].astype(np.float32), "VEC2", 5126, 34962), "TEXCOORD_1": accessor(d["uv1"].astype(np.float32), "VEC2", 5126, 34962)},
                      "indices": accessor(d["tri"].ravel().astype(np.uint32), "SCALAR", 5125, 34963), "material": k})
    names = list(images)
    imgs = [{"name": n, "mimeType": images[n][1], "bufferView": view(images[n][0])} for n in names]
    tex = lambda n, uv=0, **kw: {"index": names.index(n), "texCoord": uv, **kw}
    mats = [{"name": f"tee_{m}", "doubleSided": True,
             "pbrMetallicRoughness": {"baseColorTexture": tex("tee_base_color"), "metallicRoughnessTexture": tex("tee_orm"), "metallicFactor": 0.0, "roughnessFactor": 1.0},
             "occlusionTexture": tex("tee_orm", strength=1.0), "normalTexture": tex(f"tee_{m}_normal", 1, scale=s),
             "extensions": {"KHR_materials_sheen": {"sheenColorFactor": [SHEEN] * 3, "sheenColorTexture": tex("tee_sheen"), "sheenRoughnessFactor": 0.65},
                            "KHR_materials_specular": {"specularFactor": 0.4}}} for m, s in (("jersey", 0.9), ("rib", 0.9))]
    g = {"asset": {"version": "2.0", "generator": "overfit-tee track C"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "overfit_tee"}],
         "meshes": [{"name": "overfit_tee", "primitives": prims}], "materials": mats, "textures": [{"source": i, "sampler": 0} for i in range(len(names))], "images": imgs,
         "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}], "accessors": acc, "bufferViews": views, "buffers": [{"byteLength": 0}],
         "extensionsUsed": ["KHR_materials_sheen", "KHR_materials_specular"]}
    while len(blob) % 4:
        blob.append(0)
    g["buffers"][0]["byteLength"] = len(blob)
    j = json.dumps(g, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(j) + len(blob)) + struct.pack("<II", len(j), 0x4E4F534A) + j + struct.pack("<II", len(blob), 0x004E4942) + blob)
