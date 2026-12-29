"""Bakes the de-lit photos into the UV islands of the template panels: base colour and tangent normal, one atlas per garment.

Every panel is a rectangle in the atlas whose texels follow the panel's grid, so a texel's photo position is the interpolated photo grid.
Mode 1 has no back photo: back texels get cloth quilted from a clean patch of the front photo, plus template seam lines.
"""
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d

import build_gnm_templates as T

PAD = 10
# relief: height of photo detail (m per unit of log-luminance): fine = threads, mid = stitches and creases
RELIEF = {"blazer": dict(fine=0.00016, mid=0.0010), "shirt": dict(fine=0.00016, mid=0.0016), "skirt": dict(fine=0.00016, mid=0.0004)}
FLATTEN = {"blazer": (0.55, 0.022), "shirt": (0.0, 0.022), "skirt": (0.88, 0.013)}  # share of the photo's leftover soft shading removed, its size (m)
SHADOW = {"blazer": (5.0, 0.9), "shirt": (7.0, 0.85), "skirt": (99.0, 0.0)}  # shade deeper than this many L* below the mean is lifted by this share


def to_lab(rgb8):
    return cv2.cvtColor(np.asarray(rgb8, np.float32) / 255.0, cv2.COLOR_BGR2LAB)


def from_lab(lab):
    return np.clip(cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2BGR), 0, 1)


class Cloth:
    """One photo as Lab without background: garment colours continue past the outline."""

    def __init__(self, photo, kind, scale):
        solid = cv2.erode((photo.rgba[..., 3] > 250).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        idx = distance_transform_edt(~solid, return_distances=False, return_indices=True)
        lab = to_lab(photo.rgba[..., :3])[idx[0], idx[1]]
        self.solid = solid
        k, size = FLATTEN[kind]
        if k:
            s = size / scale
            w = gaussian_filter(solid.astype(np.float32), s) + 1e-6
            low = np.dstack([gaussian_filter(lab[..., i] * solid, s) / w for i in range(3)])
            lab = lab - k * (low - lab[solid].mean(0))
        deep, share = SHADOW[kind]
        if share:  # shade under the sleeve belongs to the light of the photo, not to the cloth
            s = 0.006 / scale
            w = gaussian_filter(solid.astype(np.float32), s) + 1e-3
            low = np.dstack([gaussian_filter(lab[..., i] * solid, s) / w for i in range(3)])
            low = low[idx[0], idx[1]]
            m = lab[solid].mean(0)
            lack = np.maximum(m[0] - deep - low[..., 0], 0)
            k = np.clip(lack / 6, 0, 1)[..., None]
            lab = lab + np.dstack([share * lack, 0 * lack, 0 * lack]) - k * share * (low - m) * [0, 1, 1]
        self.lab = lab.astype(np.float32)
        self.mean = lab[solid].mean(0)

    def at(self, xy):
        return cv2.remap(self.lab, xy[..., 0].astype(np.float32), xy[..., 1].astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def quilt(src, hh, ww, block=72, over=24, seed=0, keep_low=False, fold_px=14):
    """Image quilting (Efros and Freeman): blocks of src chosen to agree with their neighbours, joined along the best cut."""
    rng = np.random.default_rng(seed)
    if not keep_low:  # threads only: folds and shading of the patch would repeat visibly
        src = src - np.dstack([gaussian_filter(src[..., i], fold_px) for i in range(3)])
        src = np.clip(src, -2.2 * src.std((0, 1)), 2.2 * src.std((0, 1))) + 40.0  # crease lines
    src = src.astype(np.float32)
    stepb = block - over
    ny, nx = int(np.ceil((hh - over) / stepb)), int(np.ceil((ww - over) / stepb))
    out = np.zeros((ny * stepb + over, nx * stepb + over, 3), np.float32)
    H, W = src.shape[:2]

    def cut(e):  # minimal path from top to bottom through e (block, over): True on the new block's side
        c = e.copy()
        for i in range(1, len(c)):
            c[i] += np.minimum(c[i - 1], np.minimum(np.r_[np.inf, c[i - 1][:-1]], np.r_[c[i - 1][1:], np.inf]))
        m, j = np.zeros(e.shape, np.float32), int(c[-1].argmin())
        for i in range(len(c) - 1, -1, -1):
            if i < len(c) - 1:
                lo = max(j - 1, 0)
                j = lo + int(c[i][lo:j + 2].argmin())
            m[i, j:] = 1
        return cv2.GaussianBlur(m, (5, 1), 1.2)
    for y in range(ny):
        for x in range(nx):
            ys, xs = y * stepb, x * stepb
            old = out[ys:ys + block, xs:xs + block]
            cost = np.zeros((H - block + 1, W - block + 1), np.float32)
            if x:
                cost += cv2.matchTemplate(src, old[:, :over], cv2.TM_SQDIFF)[:, :W - block + 1]
            if y:
                cost += cv2.matchTemplate(src, old[:over], cv2.TM_SQDIFF)[:H - block + 1]
            if x or y:
                best = np.argpartition(cost.ravel(), 12)[:12]
                i, j = np.unravel_index(rng.choice(best), cost.shape)
            else:
                i, j = rng.integers(0, cost.shape[0]), rng.integers(0, cost.shape[1])
            new = src[i:i + block, j:j + block]
            m = np.ones((block, block), np.float32)
            if x:
                m[:, :over] *= cut(((new[:, :over] - old[:, :over]) ** 2).sum(2))
            if y:
                m[:over] *= cut(((new[:over] - old[:over]) ** 2).sum(2).T).T
            out[ys:ys + block, xs:xs + block] = old * (1 - m[..., None]) + new * m[..., None]
    return out[:hh, :ww]


def pack(sizes, side):
    """Shelf packing of (name, h, w); returns boxes or None when they do not fit."""
    boxes, x, y, shelf = {}, 0, 0, 0
    for name, h, w in sorted(sizes, key=lambda s: -s[1]):
        h, w = h + 2 * PAD, w + 2 * PAD
        if x + w > side:
            x, y, shelf = 0, y + shelf, 0
        if w > side or y + h > side:
            return None
        boxes[name] = (x + PAD, y + PAD, w - 2 * PAD, h - 2 * PAD)
        x, shelf = x + w, max(shelf, h)
    return boxes


def view_is_back(p):
    return p.info["view"] == "back"


def layout(panels, side):
    ext = []
    for p in panels:
        m = T.metric(p)
        ext.append((p.name, float(np.ptp(m[..., 1], axis=0).max()), float(np.ptp(m[..., 0], axis=1).max())))
    d = 6000.0
    while True:
        boxes = pack([(n, max(int(h * d), 24), max(int(w * d), 24)) for n, h, w in ext], side)
        if boxes:
            return boxes, d
        d *= 0.98


def grid_to_texels(a, w, h):
    """(r, c[, k]) grid values at texel centres; row 0 of the result is the last grid row (image top)."""
    r, c = a.shape[:2]
    x = np.linspace(0, c - 1, w, dtype=np.float32)
    y = np.linspace(r - 1, 0, h, dtype=np.float32)
    X, Y = np.meshgrid(x, y)
    a = np.asarray(a, np.float32)
    if a.ndim == 2:
        return cv2.remap(a, X, Y, cv2.INTER_LINEAR)
    return np.dstack([cv2.remap(a[..., i], X, Y, cv2.INTER_LINEAR) for i in range(a.shape[2])])


def line_mark(d, width):
    return np.exp(-(d / width) ** 2)


def back_seams(kind, p, xy, scale, lm):
    """Template seam lines for a synthesised back (Mode 1): distance based darkening (L*) and groove depth (m)."""
    x, y = xy[..., 0], xy[..., 1]
    dL, z = np.zeros(x.shape, np.float32), np.zeros(x.shape, np.float32)

    def add(d_px, L, depth, w=0.0011):
        nonlocal dL, z
        g = line_mark(d_px * scale, w)
        dL -= L * g
        z -= depth * g
    B = lm["back"]
    ax = B["axis"]
    if kind == "blazer" and p.info["view"] == "back" and not p.info.get("plain"):
        add(x - ax, 4.5, 0.0006)
        arm, hem = np.array(B["armhole"][0][2]), np.array(B["hem"][0][1])
        t = np.clip((y - arm[1]) / (hem[1] - arm[1]), 0, 1)
        off = (ax - arm[0]) * (1 - t) ** 2.2 + (ax - 566) * (1 - (1 - t) ** 2.2) - 26 * np.sin(np.pi * np.clip(t * 1.1, 0, 1)) ** 2
        d = np.abs(np.abs(x - ax) - off) + np.where(y < arm[1], 1e3, 0)
        add(d, 4.0, 0.0006)
        dL -= 0.9 * line_mark(d * scale, 0.012)
    if kind == "shirt" and p.info["view"] == "back":
        yy = 733 + 0.00005 * (x - ax) ** 2
        add(y - yy, 7.0, 0.0006)
        for o in (7, 15):
            add(y - yy + o, 2.0, 0.0002, 0.0006)
    if kind == "skirt" and not p.info.get("plain"):
        add(x - ax, 5.0, 0.0005)
        band = 499 - 11 * ((x - ax) / 350) ** 2
        add(y - band, 17.0, 0.0010, 0.0014)
        for sd in (-1, 1):  # waist darts
            t = np.clip((y - band) / 185, 0, 1)
            d = np.where((y > band) & (y < band + 185), x - ax - sd * (212 + 18 * t), 1e3)
            add(d, 9.0 * (1 - 0.6 * t), 0.0006)
    return dL, z


def bake(kind, panels, photos, scale, side=4096):
    """Returns base colour (BGR float), normal (RGB float), UV rectangles, report."""
    lm = T.LANDMARKS[kind]
    if kind == "skirt" and "back" not in photos:
        lm = {"front": lm["front"], "back": {"axis": lm["front"]["axis"]}}
    cloth = {v: Cloth(ph, kind, scale) for v, ph in photos.items()}
    mode2 = "back" in photos
    boxes, density = layout(panels, side)
    F = cloth["front"]
    if mode2:  # exposure and white balance of the two photos
        cloth["back"].lab += F.mean - cloth["back"].mean
    x0, y0, x1, y1 = lm["front"]["patch"]
    canvas = quilt(F.lab[y0:y1, x0:x1], int(0.95 / scale), int(0.75 / scale), keep_low=kind == "skirt", block=64 if kind == "skirt" else 72, fold_px=4 if kind == "shirt" else 14)
    canvas += F.mean - canvas.mean((0, 1))
    if kind == "blazer":  # clean cloth, not the mean that includes the seams and buttons
        canvas += F.lab[y0:y1, x0:x1].mean((0, 1)) - canvas.mean((0, 1))
    tex, extra_z, maps = {}, {}, {}

    def plain(m):
        """Quilted cloth in metric cloth coordinates; mirrored at the canvas border."""
        u, v = m[..., 0] / scale + canvas.shape[1] / 2, canvas.shape[0] - 40 - m[..., 1] / scale
        return cv2.remap(canvas, u.astype(np.float32), v.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)

    for p in panels:
        _, _, w, h = boxes[p.name]
        m = grid_to_texels(T.metric(p), w, h)
        pos = {v: grid_to_texels(P, w, h) for v, P in p.photo.items()}
        view = p.info["view"]
        z = np.zeros((h, w), np.float32)
        if p.info.get("plain"):
            col = plain(m)
        elif view in ("front", "back"):
            if view in cloth:
                col = cloth[view].at(pos[view])
            else:
                dL, z = back_seams(kind, p, pos["back"], scale, lm)
                col = plain(m)
                col[..., 0] += dL
        else:  # sleeve: front half | back half; collar: weight per column
            if view == "sleeve":
                na, n = p.info["na"], p.X.shape[1] - 1
                wf = np.where(np.arange(n + 1) <= na, 1.0, 0.0)
                wf = wf[::-1] if p.info.get("flipped") else wf
                wt = np.zeros((h, w), np.float32)
                xg = np.linspace(0, n, w)
                fr = xg <= na if not p.info.get("flipped") else xg >= n - na
                wt[:, fr] = 1
                wt = cv2.GaussianBlur(wt, (0, 0), 0.0025 * density)
            else:
                wt = grid_to_texels(p.info["w_front"], w, h)
            a = cloth["front"].at(pos["front"])
            b = cloth["back"].at(pos["back"]) if mode2 else plain(m)
            if view == "collar" and not mode2:
                b = plain(m[..., ::-1])
            col = a * wt[..., None] + b * (1 - wt[..., None])
            if view == "sleeve":
                maps[p.name] = (fr, wt)
        if view == "sleeve" and not mode2 and kind == "shirt":  # cuff seam continues around the wrist
            s = grid_to_texels(p.info["s"][:, ::-1] if p.info.get("flipped") else p.info["s"], w, h)
            g = line_mark(s - p.info["cuff"], 0.0012) * (1 - wt)
            col[..., 0] -= 6 * g
            z -= 0.0006 * g
        tex[p.name], extra_z[p.name] = col.astype(np.float32), z

    rep = {"atlas_px": side, "texels_per_metre": round(density), "photo_px_per_metre": round(1 / scale), "back_source": "back photo" if mode2 else "quilted front cloth"}
    rep["seams"] = harmonise(kind, panels, tex, density, mode2, maps)

    base, nrm = np.zeros((side, side, 3), np.float32), np.full((side, side, 3), (0.5, 0.5, 1.0), np.float32)
    rects = {}
    q = RELIEF[kind]
    for p in panels:
        x, y, w, h = boxes[p.name]
        t = tex[p.name]
        L = t[..., 0]
        lum = np.log(np.maximum(L, 2) + 8)
        px = density
        fine = lum - gaussian_filter(lum, 0.0010 * px)
        mid = gaussian_filter(lum, 0.0007 * px) - gaussian_filter(lum, 0.010 * px)
        k = 0.35 if p.info.get("button") else 1.0
        if p.info.get("plain") or (view_is_back(p) and not mode2):
            k = 0.6
        zz = k * (q["fine"] * fine + q["mid"] * np.clip(mid, -0.6, 0.6)) + extra_z[p.name]
        m = grid_to_texels(T.metric(p), w, h)
        du = max(float(np.abs(np.gradient(m[..., 0], axis=1)).mean()), 1e-5)
        dv = max(float(np.abs(np.gradient(m[..., 1], axis=0)).mean()), 1e-5)
        gx, gy = np.gradient(zz, axis=1) / du, -np.gradient(zz, axis=0) / dv  # image rows run downwards
        n = np.dstack([-gx, -gy, np.ones_like(gx)])
        n[..., :2] = np.clip(n[..., :2], -0.8, 0.8)
        n /= np.linalg.norm(n, axis=2, keepdims=True)
        ys, xs = slice(y - PAD, y + h + PAD), slice(x - PAD, x + w + PAD)
        base[ys, xs] = cv2.copyMakeBorder(from_lab(t), PAD, PAD, PAD, PAD, cv2.BORDER_REPLICATE)
        nrm[ys, xs] = cv2.copyMakeBorder((n * 0.5 + 0.5).astype(np.float32), PAD, PAD, PAD, PAD, cv2.BORDER_REPLICATE)
        rects[p.name] = ((x + 0.5) / side, 1 - (y + h - 0.5) / side, (x + w - 0.5) / side, 1 - (y + 0.5) / side)
    free = base.sum(2) == 0
    base[free] = np.median(base[~free], 0)
    return base, nrm, rects, rep


def harmonise(kind, panels, tex, density, mode2, maps):
    """Removes the colour step across the side, armhole-side and sleeve seams.

    Along a seam the mean Lab of a 25 mm strip on both sides is compared every row; both sides move towards each other
    (Mode 2: half each; Mode 1: only the synthesised back) and the shift fades out 90 mm from the seam."""
    P = {p.name: p for p in panels}
    strip = max(4, int(0.022 * density))
    fade = 0.09 * density
    rep = {}

    def edge(p):
        """View of the texture with the side seam at column 0."""
        t = tex[p.name]
        return t[:, ::-1] if p.info.get("flipped") else t

    def match(a, b, name, both):
        """a, b: views (rows, cols, 3), seam at column 0 of both."""
        ha, hb = len(a), len(b)
        n = 256
        res = lambda s: np.stack([np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(s)), c) for c in s.T], 1)
        inset = max(2, int(0.002 * density))
        A, B = res(a[:, inset:strip].mean(1)), res(b[:, inset:strip].mean(1))
        d = A - B
        rep[name] = {"mean_abs_dL_before": round(float(np.abs(d[:, 0]).mean()), 2)}
        d = gaussian_filter1d(d, 5, axis=0, mode="nearest")
        for t, hh, sg in ((a, ha, -0.5 if both else 0.0), (b, hb, 0.5 if both else 1.0)):
            if sg == 0:
                continue
            dd = np.stack([np.interp(np.linspace(0, 1, hh), np.linspace(0, 1, n), c) for c in d.T], 1)
            x = np.arange(t.shape[1])
            f = 0.5 * (1 + np.cos(np.pi * np.clip((x - strip * 0.5) / fade, 0, 1)))
            t += (sg * dd[:, None] * f[None, :, None]).astype(np.float32)
        A, B = res(a[:, inset:strip].mean(1)), res(b[:, inset:strip].mean(1))
        rep[name]["mean_abs_dL_after"] = round(float(np.abs((A - B)[:, 0]).mean()), 2)
    def even_out(a, b):
        """Crease and edge shading of a wrinkled flat-lay photo is light, not cloth colour, and it differs between front and back.
        Its slow part (over 5 mm) is replaced by one common colour curve along the seam: fully up to 45 mm, gone at 100 mm. Fine wrinkles stay."""
        w = min(int(0.1 * density), a.shape[1], b.shape[1])
        low = [cv2.GaussianBlur(np.ascontiguousarray(t[:, :w]), (0, 0), 0.005 * density) for t in (a, b)]
        n = 256
        k = int(0.045 * density)
        row = [np.stack([np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(l)), c) for c in l[:, :k].mean(1).T], 1) for l in low]
        common = gaussian_filter1d((row[0] + row[1]) / 2, 30, axis=0, mode="nearest")
        f = 1 - T.step((np.arange(w) - k) / max(1, w - k))
        for t, l in zip((a, b), low):
            c = np.stack([np.interp(np.linspace(0, 1, len(t)), np.linspace(0, 1, n), x) for x in common.T], 1)
            t[:, :w] += ((c[:, None] - l) * f[None, :, None]).astype(np.float32)

    for a, b, name in (("front_L", "back_R", "right side seam"), ("front_R", "back_L", "left side seam")):
        match(edge(P[a]), edge(P[b]), name, mode2)
        if kind == "shirt":
            even_out(edge(P[a]), edge(P[b]))
    for n, (fr, _) in maps.items():
        t = tex[n]
        k = int(np.flatnonzero(np.diff(fr.astype(int)))[0]) + 1
        left, right = t[:, :k], t[:, k:]
        front_left = bool(fr[0])
        f, b = (left, right) if front_left else (right, left)
        # seam on top of the arm: adjacent columns; underside seam: outer columns
        match(f[:, ::-1] if front_left else f, b if front_left else b[:, ::-1], n + " top seam", mode2)
        match(f if front_left else f[:, ::-1], b[:, ::-1] if front_left else b, n + " underside seam", mode2)
        if kind == "shirt":
            even_out(f if front_left else f[:, ::-1], b[:, ::-1] if front_left else b)
    if kind == "skirt" and not mode2:  # pattern runs on across the side seam: the front cloth reflected over the first 25 mm
        for a, b in (("front_L", "back_R"), ("front_R", "back_L")):
            f, g = edge(P[a]), edge(P[b])
            w = min(int(0.03 * density), f.shape[1], g.shape[1])
            s = cv2.resize(f[:, :w].copy(), (w, g.shape[0]))
            k = T.step(1 - (np.arange(w) - 0.3 * w) / (0.7 * w)).astype(np.float32)[None, :, None]
            g[:, :w] = g[:, :w] * (1 - k) + s * k
    return rep
