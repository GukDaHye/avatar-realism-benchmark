"""Image operations for a white tee on a nearly equal backdrop (numpy, OpenCV; no model, nothing generative).

Facts about the two photos that the code relies on, all measured:
  backdrop  uniform grey 239 and neutral; cloth 225-241 and one or two levels warmer (b* about 1); its median is 1-2 levels darker
  shadows   dark and neutral, only below the hem and the sleeve openings
  chroma    stored at a quarter of the resolution in 8 px JPEG blocks: usable as evidence for cloth, useless as texture
"""
import cv2
import numpy as np

SCALE = 3.25                 # photo px -> canvas px, the same for front and back, so both keep one cloth scale
CANVAS = (2304, 2688)        # width, height
MEDIAN_SRGB, CLIP_SRGB = 0.845, 0.86
FOLD_KEEP = 0.45             # share of fold shading that stays in the albedo
INK_L = 13.0                 # L* of the lettering; the photo's stroke cores have 12.7
Y = np.array([0.2126, 0.7152, 0.0722], np.float32)

lin = lambda x: np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)
srgb = lambda x: np.where(x <= 0.0031308, x * 12.92, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - 0.055).astype(np.float32)
lab = lambda s: cv2.cvtColor(np.asarray(s, np.float32), cv2.COLOR_RGB2LAB)     # sRGB 0..1
lstar = lambda y: 116 * np.cbrt(np.maximum(y, 0.008856)) - 16
ystar = lambda l: ((l + 16) / 116) ** 3
G = lambda x, s: cv2.GaussianBlur(np.asarray(x, np.float32), (0, 0), s)
disk = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
luma = lambda im8: im8.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)


def stretched(im8):
    """Contrast copy for SAM 2.1: 205..255 opened to the full range. On the raw photo SAM cuts into neckline and shoulders."""
    s = np.clip((im8.astype(np.float32) - 205) / 50, 0, 1) ** 1.3 * 255
    return cv2.bilateralFilter(s.astype(np.uint8), 7, 20, 5)


def masked(x, w, sigma):
    """Normalised Gaussian mean of x where w = 1. Falls back to wider windows where the first one sees nothing."""
    out, todo = np.zeros_like(x, np.float32), np.ones(x.shape, bool)
    for s in (sigma, 2 * sigma, 4 * sigma, 8 * sigma):
        k = G(w, s)
        ok = todo & (k > 0.02)
        out[ok] = (G(x * w, s) / np.maximum(k, 1e-6))[ok]
        todo &= ~ok
    out[todo] = np.average(x, weights=w)
    return out


# --- silhouette -------------------------------------------------------------------------------------------------------
def evidence(im8):
    """Cloth seen without SAM: a pixel area that is both darker than the backdrop and warmer than neutral."""
    bg = np.median(im8[:12].reshape(-1, 3), 0)
    y = luma(im8)
    dark = G(luma(bg[None, None].astype(np.float32))[0, 0] - y, 2.5)
    warm = G(im8[..., 0].astype(np.float32) - im8[..., 2], 2.0)
    return (dark > 1.0) & (warm > 1.0), bg


def outline(im8, logits):
    """SAM 2.1 logits -> closed sub-pixel polygon (photo coordinates) and a report."""
    h, w = logits.shape
    m = (logits > 0).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(m)
    m = (cc == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
    _, hole = cv2.connectedComponents(1 - m)
    m = (hole != hole[0, 0]).astype(np.uint8)         # everything not reachable from the corner: fills pinholes
    ys = np.flatnonzero(m.any(1))
    ev, _ = evidence(im8)
    # Shoulders and neck cast no shadow, so there every bit of cloth evidence next to the mask is cloth.
    top = np.arange(h)[:, None] < ys[0] + 0.12 * np.ptp(ys)
    near = cv2.dilate(m, disk(18)) > 0
    add = ev & top & near
    grown = cv2.morphologyEx((add | (m > 0)).astype(np.uint8), cv2.MORPH_OPEN, disk(4)) | m
    added = int(grown.sum() - m.sum())
    U = 4
    soft = G(cv2.resize(grown.astype(np.float32), None, fx=U, fy=U, interpolation=cv2.INTER_LINEAR), 1.6 * U)
    cs, _ = cv2.findContours((soft > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    p = max(cs, key=cv2.contourArea)[:, 0].astype(np.float64)
    p = (p + 0.5) / U - 0.5
    p = resample(p, 1.0)
    p, fit = tidy(p, im8)
    t = np.roll(p, -2, 0) - np.roll(p, 2, 0)
    nrm = np.stack([t[:, 1], -t[:, 0]], 1) / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    if polygon_area(p) < 0:
        nrm = -nrm                                   # outward
    # Openings with a shadow behind them: put the edge where the cloth starts to fall into the shadow.
    y = G(luma(im8), 0.6)
    d = np.arange(-9, 7.01, 0.25)
    S = p[:, None] + nrm[:, None] * d[None, :, None]
    prof = cv2.remap(y, S[..., 0].astype(np.float32), S[..., 1].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    cloth = np.median(prof[:, d <= -5], 1)
    low = prof[:, (d >= -4) & (d <= 5)].min(1)
    shadow = (nrm[:, 1] > 0.35) & (cloth - low > 6)
    move = np.zeros(len(p))
    for i in np.flatnonzero(shadow):
        lim = cloth[i] - 0.35 * (cloth[i] - low[i])
        hit = np.flatnonzero((prof[i] < lim) & (d >= -5))
        if len(hit):
            move[i] = np.clip(d[hit[0]] - 0.25, -4, 3)
    ok = shadow.astype(float)
    move = smooth(move * ok, 5) / np.maximum(smooth(ok, 5), 1e-3) * smooth(ok, 6)
    # Side edges: the cloth turns away in a 2-3 px dark line and SAM cuts inside it. The edge is the outer side of that line,
    # half way back to the backdrop.
    bg = float(np.median(luma(im8)[:12]))
    lo, hi = p.min(0), p.max(0)
    sides = ~shadow & (p[:, 1] > lo[1] + 0.12 * (hi[1] - lo[1])) & (nrm[:, 1] < 0.35)
    line = np.full(len(p), np.nan)
    for i in np.flatnonzero(sides):
        j = np.argmin(np.where(np.abs(d) <= 4, prof[i], 999))
        out = np.flatnonzero((prof[i] > (prof[i, j] + bg) / 2) & (np.arange(len(d)) > j))
        if len(out) and bg - prof[i, j] > 1.5:
            line[i] = np.clip(d[out[0]], -1, 4.5)
    seen = ~np.isnan(line)
    near = [np.nanmedian(np.r_[line, line, line][len(p) + i - 12:len(p) + i + 13]) if seen[np.arange(i - 12, i + 13) % len(p)].any() else 0 for i in range(len(p))]
    move = move + smooth(np.where(sides, near, 0.0), 5)
    q = p + nrm * move[:, None]
    return q, {"sam_pixels": int(m.sum()), "cloth_evidence_pixels_added_at_top": added, "shadow_edge_points": int(shadow.sum()), "side_edge_shift_px_median": round(float(np.nanmedian(line)), 2),
               "shadow_edge_shift_px_median": round(float(np.median(move[shadow])), 2) if shadow.any() else 0.0, **fit}


def tidy(p, im8):
    """Outline without the 8 px steps of the JPEG blocks.

    Shoulders and neck are single smooth curves in cloth, but their contrast is one grey level, so the raw contour follows
    the blocks. Each point moves to the first cloth seen from outside (one grey level), then each edge is fitted as one
    low-order curve with outlier rejection, and they meet at the high shoulder points. Other edges are smoothed
    and corners (sleeve ends, armpits, hem ends) stay.
    """
    a, b = (np.stack([smooth(p[:, i], s) for i in (0, 1)], 1) for s in (1.5, 6))
    keep = smooth((np.linalg.norm(a - b, axis=1) > 0.9).astype(float), 5)[:, None]
    keep = np.clip(keep * 2, 0, 1)
    q = a * keep + b * (1 - keep)
    n = len(q)
    lo, hi = q.min(0), q.max(0)
    W, H, cx = *(hi - lo), (lo[0] + hi[0]) / 2
    if polygon_area(q) < 0:
        q, a = q[::-1].copy(), a[::-1].copy()        # image coordinates, y down: positive area runs left -> top -> right
    x, y = q.T
    dev = G(np.median(luma(im8)[:12]) - luma(im8), 1.0)
    T = np.roll(q, -3, 0) - np.roll(q, 3, 0)
    N = np.stack([T[:, 1], -T[:, 0]], 1) / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)      # outward
    r = np.arange(10, -10.01, -0.25)                 # from outside to inside
    S = (q[:, None] + N[:, None] * r[None, :, None]).astype(np.float32)
    prof = cv2.remap(dev, S[..., 0], S[..., 1], cv2.INTER_LINEAR)
    run = cv2.blur(prof, (13, 1), anchor=(0, 0), borderType=cv2.BORDER_REPLICATE)       # mean of the next 3 px inwards
    hit = (prof > 0.7) & (run > 1.0)
    snap = np.where(hit.any(1), r[hit.argmax(1)], np.nan)
    d = np.abs(x - cx)
    side = lambda k: np.flatnonzero((x - cx) * k > 0)
    # High shoulder points: top of the strong part of the edge (two grey levels), where one-level blocks do not reach.
    strong = cv2.morphologyEx((dev > 1.6).astype(np.uint8), cv2.MORPH_OPEN, np.ones((4, 4), np.uint8)) > 0
    strong[:int(lo[1]) - 8] = False
    peak, corner = {}, {}
    for k in (-1, 1):
        c = np.arange(*sorted((int(cx + k * 0.13 * W), int(cx + k * 0.26 * W))))
        c = c[strong[:int(lo[1] + 0.12 * H), c].any(0)]
        t = strong[:, c].argmax(0)
        b = np.argmax(-t + 0.12 * np.abs(c - cx))
        corner[k] = np.array([c[b], t[b] - 0.5], float)
        peak[k] = int(np.argmin(np.linalg.norm(q - corner[k], axis=1)))
    tip = {k: (lambda i: i[np.argmax(d[i])])(side(k)[y[side(k)] < lo[1] + 0.5 * H]) for k in (-1, 1)}
    idx = lambda i, j: (np.arange((j - i) % n + 1) + i) % n
    seen = q + N * np.nan_to_num(snap)[:, None]

    def robust(u, v, deg, ok, pin):
        w = ok.astype(float)
        for _ in range(8):
            w[pin] = 400                             # the corners are points of the curve
            f = np.polynomial.Polynomial.fit(u, v, deg, w=np.sqrt(w) + 1e-6)
            e = v - f(u)
            w = ok / (1 + (e / 1.0) ** 2)
        return f, np.abs(e[ok])
    E = 10                                           # px next to a corner that do not take part in the fit
    neck = idx(peak[-1], peak[1])[E:-E]
    nk = np.r_[corner[-1][None], seen[neck], corner[1][None]]
    f_neck, e = robust(nk[:, 0], nk[:, 1], 3, np.r_[True, ~np.isnan(snap[neck]), True], [0, -1])
    devs, arcs, meet = [e], {}, {}
    for k in (-1, 1):
        arc = idx(tip[-1], peak[-1]) if k < 0 else idx(peak[1], tip[1])[::-1]        # both tip -> peak
        P = seen[arc]
        P = q[arc] + (P - q[arc]) * np.clip(np.arange(len(arc)) / 60, 0, 1)[:, None]       # joins the unsnapped side edge
        P[-1] = corner[k]
        ax = (P[-1] - P[0]) / np.linalg.norm(P[-1] - P[0])
        no = np.array([-ax[1], ax[0]])
        u, v = (P - P[0]) @ ax, (P - P[0]) @ no
        ok = ~np.isnan(snap[arc]) & (np.arange(len(arc)) < len(arc) - E)
        ok[:12] = ok[-1] = True
        f, e = robust(u, v, 4, ok, [-1])
        devs.append(e)
        U = np.arange(0, u[-1] + 20, 0.5)
        fade = np.clip(U / 50, 0, 1)
        C = P[0] + U[:, None] * ax + (f(U) * fade + np.interp(U, u[:90], smooth(v, 4)[:90] * np.clip(np.arange(90) / 12, 0, 1) + v[:90] * np.clip(1 - np.arange(90) / 12, 0, 1)) * (1 - fade))[:, None] * no
        near = np.flatnonzero(np.abs(U - u[-1]) < 3)
        cut = near[np.argmin(np.abs(C[near, 1] - f_neck(C[near, 0])))]
        arcs[k], meet[k] = C[:cut + 1], C[cut]
    xs = np.arange(meet[-1][0] + 1, meet[1][0], 1.0)
    gap = [meet[k][1] - f_neck(meet[k][0]) for k in (-1, 1)]                          # zero where the curves cross
    yn = f_neck(xs) + gap[0] * np.clip(1 - (xs - xs[0]) / 40, 0, 1) ** 2 + gap[1] * np.clip(1 - (xs[-1] - xs) / 40, 0, 1) ** 2
    rest = q[idx(tip[1], tip[-1])][1:-1]
    out = np.r_[arcs[-1], np.stack([xs, yn], 1), arcs[1][::-1], rest]
    out = resample(out, 1.0)
    out = np.stack([smooth(out[:, i], 1.2) for i in (0, 1)], 1)
    dev = np.concatenate(devs)
    return out, {"top_curve_fit_deviation_px": {"median": round(float(np.median(dev)), 2), "p95": round(float(np.quantile(dev, 0.95)), 2), "max": round(float(dev.max()), 2)},
                 "high_shoulder_photo_px": [meet[k].round(1).tolist() for k in (-1, 1)], "neck_shoulder_gap_px": [round(float(g), 2) for g in gap]}


def smooth(x, s):
    k = np.exp(-0.5 * (np.arange(-int(4 * s) - 1, int(4 * s) + 2) / s) ** 2)
    r = len(k) // 2
    return np.convolve(np.r_[x[-r:], x, x[:r]], k / k.sum(), "valid")


def resample(p, step):
    q = np.r_[p, p[:1]]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    t = np.linspace(0, s[-1], int(s[-1] / step), endpoint=False)
    return np.stack([np.interp(t, s, q[:, i]) for i in (0, 1)], 1)


polygon_area = lambda p: 0.5 * float((p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]).sum())


def raster(poly, size, ss=4):
    """Anti-aliased coverage of a polygon given in pixel-centre coordinates."""
    w, h = size
    im = np.zeros((h * ss, w * ss), np.uint8)
    q = (poly + 0.5) * ss - 0.5
    cv2.fillPoly(im, [np.round(q * 16).astype(np.int32)], 255, lineType=cv2.LINE_8, shift=4)
    return cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


# --- canvas -----------------------------------------------------------------------------------------------------------
class Canvas:
    """Photo -> canvas: one fixed scale, garment box centred."""

    def __init__(self, poly):
        lo, hi = poly.min(0), poly.max(0)
        self.t = np.array(CANVAS) / 2 - SCALE * (lo + hi) / 2
        if ((hi - lo) * SCALE > np.array(CANVAS) - 24).any():
            raise ValueError("garment does not fit the canvas")

    def points(self, p):
        return p * SCALE + self.t

    def image(self, x, inter=cv2.INTER_CUBIC):
        M = np.array([[SCALE, 0, self.t[0]], [0, SCALE, self.t[1]]])
        return cv2.warpAffine(np.asarray(x, np.float32), M, CANVAS, flags=inter, borderMode=cv2.BORDER_REPLICATE)


# --- ink --------------------------------------------------------------------------------------------------------------
def ink_coverage(im8, alpha):
    """Lettering coverage 0..1 per photo pixel, and the pixels of the small neck label (kept as cloth detail)."""
    y = lin(im8.astype(np.float32) / 255) @ Y
    inside = alpha > 0.5
    core = cv2.erode(inside.astype(np.uint8), disk(5)) > 0
    rough = core & (luma(im8) < 205)
    n, cc, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(rough.astype(np.uint8), cv2.MORPH_CLOSE, disk(7)))
    keep, label = np.zeros_like(rough), np.zeros_like(rough)
    ys = np.flatnonzero(inside.any(1))
    for i in range(1, n):
        c = cc == i
        x0, y0, bw, bh = st[i, :4]
        if y0 + bh < ys[0] + 0.10 * np.ptp(ys):
            label |= c                                # printed size label inside the back neck
        elif y[c].min() < 0.25 and st[i, 4] > 20:     # strokes are much darker than any fold
            keep |= c
    if not keep.any():
        return np.zeros_like(y), label
    region = cv2.dilate(keep.astype(np.uint8), disk(4)) > 0
    cloth = masked(y, (core & ~region & ~label).astype(np.float32), 5)
    black = float(np.quantile(y[keep & (y < 0.05)], 0.25))
    k = np.clip((cloth - y) / (cloth - black), 0, 1) * region
    return np.where(k < 0.04, 0, k).astype(np.float32), label      # below: JPEG ringing


def along(u, vx, vy, half, sigma, reduce="mean"):
    """Gaussian mean (or maximum) of u on a short line through every pixel in direction (vx, vy)."""
    h, w = u.shape
    X, Yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    acc, tot = np.zeros_like(u), 0.0
    for t in np.linspace(-half, half, 2 * int(np.ceil(half)) + 1, dtype=np.float32):
        v = cv2.remap(u, X + t * vx, Yy + t * vy, cv2.INTER_LINEAR)
        if reduce == "max":
            acc = np.maximum(acc, v)
        else:
            g = float(np.exp(-0.5 * (t / sigma) ** 2))
            acc, tot = acc + g * v, tot + g
    return acc if reduce == "max" else acc / tot


def upscale_ink(k, canvas):
    """Lanczos, smoothing along the strokes only, then an edge ramp whose level follows the stroke's own peak.

    A hairline thinner than a photo pixel is stored as a wide grey line whose grey changes with the pixel phase. Plain
    upscaling keeps it grey, a fixed threshold cuts it into beads. Here the stroke direction comes from the structure tensor;
    the peak is taken across the stroke and averaged along it, so a hairline is drawn dark, thin and in one piece.
    """
    full = np.clip(canvas.image(k, cv2.INTER_LANCZOS4), 0, 1)
    ys, xs = np.nonzero(full > 0.02)
    if not len(ys):
        return np.zeros_like(full)
    y0, y1, x0, x1 = max(ys.min() - 40, 0), ys.max() + 40, max(xs.min() - 40, 0), xs.max() + 40
    u = G(full[y0:y1, x0:x1], 0.35 * SCALE)
    r = np.sqrt(u)                                   # square root: hairlines next to bold strokes keep a say in the direction
    gx, gy = cv2.Sobel(r, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(r, cv2.CV_32F, 0, 1, ksize=3)
    s = 1.4 * SCALE
    Jxx, Jyy, Jxy = G(gx * gx, s), G(gy * gy, s), G(gx * gy, s)
    th = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)        # normal direction
    coh = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2) / (Jxx + Jyy + 1e-7)
    nx, ny = np.cos(th), np.sin(th)
    c = np.clip((coh - 0.35) / 0.35, 0, 1)
    for _ in range(2):
        u = along(u, -ny, nx, 10, 4.5) * c + u * (1 - c)
    peak = along(u, nx, ny, 0.8 * SCALE, 1, "max")
    peak = along(peak, -ny, nx, 14, 7.0) * c + G(peak, 1.5) * (1 - c)
    # Edge position. A stroke of full depth ends at half its peak. A thin one was blurred to the width w, and its real width is
    # w times its peak value (the ink amount is what the photo keeps). Gaussian profile: v = 2^-(2d/w)^2.
    w = 1.75 * SCALE
    d = np.sqrt(np.maximum(-np.log2(np.clip(u / np.maximum(peak, 0.08), 1e-4, 1)), 0)) * w / 2
    half = np.maximum(np.clip(peak / 0.92, 0, 1) * w / 2, 1.15)
    v = np.clip(half - d + 0.5, 0, 1) * np.clip((peak - 0.13) / 0.05, 0, 1)      # weaker peaks are JPEG ringing
    v = G(v, 0.5)
    n, cc, st, _ = cv2.connectedComponentsWithStats((v > 0.2).astype(np.uint8), connectivity=8)
    small = np.isin(cc, [i for i in range(1, n) if st[i, 4] < 60])
    v[cv2.dilate(small.astype(np.uint8), disk(2)) > 0] = 0
    out = np.zeros_like(full)
    out[y0:y1, x0:x1] = v
    return out


# --- cloth ------------------------------------------------------------------------------------------------------------
def lr_delta(L, m):
    """Mean L* of the viewer-left third minus the right third, row by row, so the outline cancels."""
    d, n = [], []
    for y in range(0, m.shape[0], 4):
        x = np.flatnonzero(m[y])
        if len(x) > 60:
            c = len(x) // 3
            d.append(L[y, x[:c]].mean() - L[y, x[-c:]].mean())
            n.append(len(x))
    return float(np.average(d, weights=n))


def cloth_layer(im8, alpha, k, skip=None):
    """Cloth luminance without ink, without the dark outline and backdrop colour at the edge. Linear Y, photo size."""
    y = lin(im8.astype(np.float32) / 255) @ Y
    good = cv2.erode((alpha > 0.5).astype(np.uint8), disk(5)) > 0
    good &= cv2.dilate((k > 0).astype(np.uint8), disk(3)) == 0
    if skip is not None:
        good &= cv2.dilate(skip.astype(np.uint8), disk(5)) == 0
    w = good.astype(np.float32)
    fill = masked(y, w, 4)
    soft = G(w, 1.2)
    y = np.where(good, y, fill) * soft + fill * (1 - soft)
    return y, good


def delight(y, good, k):
    """Log-luminance: remove the slow light field, keep part of the folds, drop the 1-level JPEG blocks. Returns L* offsets."""
    h, w = y.shape
    g = good.astype(np.float32)
    logy = np.log(np.maximum(y, 1e-3))
    base = np.median(logy[good])
    x = np.clip(logy - base, -0.25, 0.25)
    low = masked(x, g, 0.10 * w)
    low = low + masked(x - low, g, 0.06 * w)
    fold = FOLD_KEEP * G(x - low, 3.0)
    ramp = (np.arange(w, dtype=np.float32) - w / 2) / w
    cloth = good & (cv2.dilate((k > 0).astype(np.uint8), disk(3)) == 0)
    for _ in range(4):                               # exact zero of the reported left-right measure
        e0, e1 = (lr_delta(lstar(0.68 * np.exp(fold + s * ramp)), cloth) for s in (0, 0.05))
        fold = fold - 0.05 * e0 / (e1 - e0) * ramp
    return fold


def white_from(offset, chroma):
    """Log offsets -> sRGB cloth at the calibrated level: median of the largest channel 0.845, never above 0.86."""
    c = chroma / chroma.max()
    x = srgb(np.exp(offset)[..., None] * c * lin(np.float32(MEDIAN_SRGB)))
    top = x.max(-1, keepdims=True)
    knee = 0.850
    span = CLIP_SRGB - knee                          # soft shoulder: bright folds keep their order instead of clipping flat
    t = np.where(top > knee, knee + span * np.tanh((top - knee) / span), top)
    return x * t / top


def dither8(s, rng, limit=None):
    """8 bit with one level of noise: smooth cloth would show steps. `limit` is a hard cap in 8-bit units."""
    v = np.floor(s * 255 + rng.random(s.shape[:2] + (1,), np.float32))
    return np.clip(v, 0, 255 if limit is None else limit).astype(np.uint8)


def phase_noise(sample, shape, rng, feather=0.18):
    """Texture with the power spectrum of a clean cloth patch and random phase: same tone statistics, no copied structure."""
    h, w = sample.shape
    win = lambda n: np.clip(np.minimum(np.arange(n) + 1, n - np.arange(n)) / (feather * n), 0, 1)
    q = (sample - sample.mean()) * np.outer(np.sin(win(h) * np.pi / 2), np.sin(win(w) * np.pi / 2))
    big = np.zeros(shape, np.float32)
    big[:h, :w] = q
    F = np.fft.rfft2(big) * np.exp(1j * np.angle(np.fft.rfft2(rng.normal(size=shape))))
    out = np.fft.irfft2(F, shape)
    return (out / out.std() * sample.std()).astype(np.float32)


def largest_clean_rect(good, step=8):
    """Largest axis-parallel rectangle of clean cloth: histogram method on a coarse grid. (y0, y1, x0, x1)"""
    h, w = (n // step for n in good.shape)
    g = good[:h * step, :w * step].reshape(h, step, w, step).all((1, 3))
    H, best = np.zeros(w, int), (0, None)
    for i in range(h):
        H = np.where(g[i], H + 1, 0)
        for a in range(w):
            m = H[a]
            for b in range(a, w):
                m = min(m, H[b])
                if not m:
                    break
                if m * (b - a + 1) > best[0]:
                    best = (m * (b - a + 1), (i - m + 1, i + 1, a, b + 1))
    return tuple(v * step for v in best[1])
