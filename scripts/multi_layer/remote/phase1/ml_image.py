"""Image operations for the dark trousers and the camel blazer on a pale studio backdrop (numpy, OpenCV; nothing generative).

Cloth and backdrop differ by 40-65 L*, so SAM 2.1 only says WHAT the garment is; the photo's own colours say WHERE it ends.
Both garments use one scale on the 2304 x 2688 canvas of the tee, front and back alike.
"""
import cv2
import numpy as np

import tee_image as ti

SCALE = 1.4                                          # photo px -> canvas px
CANVAS = ti.CANVAS
FOLD_KEEP = 0.45                                     # share of fold shading that stays in the albedo, as for the tee
G, disk = ti.G, ti.disk
LAB = lambda im8: ti.lab(im8.astype(np.float32) / 255)


def rgb_from_lab(L):
    return np.clip(cv2.cvtColor(L.astype(np.float32), cv2.COLOR_LAB2RGB), 0, 1)


def blur(x, s):
    """Gaussian; wide ones on a reduced grid (at least 5 grid px per sigma), where the result is smooth anyway: 60x faster."""
    f = int(s // 5)
    if f < 2:
        return G(x, s)
    h, w = x.shape
    q = cv2.resize(np.asarray(x, np.float32), (max(w // f, 8), max(h // f, 8)), interpolation=cv2.INTER_AREA)
    return cv2.resize(G(q, s / f), (w, h), interpolation=cv2.INTER_LINEAR)


def masked(x, w, sigma):
    """Mean of x where w = 1. Falls back to wider windows only where the first one sees nothing."""
    w = np.asarray(w, np.float32)
    out, todo = np.zeros(x.shape, np.float32), np.ones(x.shape, bool)
    for s in (sigma, 2 * sigma, 4 * sigma, 8 * sigma):
        k = blur(w, s)
        ok = todo & (k > 0.02)
        out[ok] = (blur(x * w, s) / np.maximum(k, 1e-6))[ok]
        todo &= ~ok
        if not todo.any():
            return out
    out[todo] = np.average(x, weights=w)
    return out


def largest(m):
    n, cc, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    return cc == 1 + np.argmax(st[1:, 4]) if n > 1 else m.astype(bool)


def fill_small(m, area):
    n, cc, st, _ = cv2.connectedComponentsWithStats((~m).astype(np.uint8), connectivity=4)
    return m | np.isin(cc, [i for i in range(1, n) if st[i, 4] < area])


def mean3(im, w, s):
    return np.stack([masked(im[..., c], w.astype(np.float32), s) for c in range(3)], -1)


def unmix(im, m, inside, outside, reach):
    """Share of the inside colour in every pixel near the edge of m: I = a F + (1 - a) B with F, B averaged on each side.
    Returns a (0..1) and the colour distance |F - B| (Lab)."""
    core, far = inside & (cv2.erode(m.astype(np.uint8), disk(reach)) > 0), outside & (cv2.dilate(m.astype(np.uint8), disk(reach)) == 0)
    F, B = mean3(im, core, 3), mean3(im, far, 3)
    d = F - B
    n2 = (d * d).sum(-1)
    return np.clip(((im - B) * d).sum(-1) / np.maximum(n2, 1), 0, 1), np.sqrt(n2)


def silhouette(im8, logits):
    """Coverage 0..1 in photo pixels and a report. SAM picks the garment, colour decides within 45 px of its edge."""
    L = LAB(im8)
    sam = fill_small(largest(logits > 0), 400)
    every = np.ones_like(sam)
    # The backdrop is pale and neutral, a cast shadow on it stays neutral and light: camel has colour, charcoal and horn are dark.
    # SAM alone frays at thin parts next to deep shade (inner back hem, cuff buttons on the outline).
    bg = np.median(L[:120].reshape(-1, 3), 0)
    q = np.stack([G(L[..., i], 0.7) for i in range(3)], -1)
    cloth = (np.hypot(q[..., 1] - bg[1], q[..., 2] - bg[2]) > 9) | (q[..., 0] < 0.62 * bg[0])
    zone = cv2.dilate(sam.astype(np.uint8), disk(45)) > 0
    core = cv2.erode(sam.astype(np.uint8), disk(6)) > 0
    m = fill_small(largest(core | (zone & cloth)), 400)
    a, _ = unmix(L, m, every, every, 5)               # once more with the corrected edge
    d_in, d_out = (cv2.distanceTransform(q.astype(np.uint8), cv2.DIST_L2, 5) for q in (m, ~m))
    a = np.where(d_in > 3, 1, np.where(d_out > 3, 0, a)).astype(np.float32)
    keep = largest(a > 0.5)
    a[cv2.dilate(keep.astype(np.uint8), disk(3)) == 0] = 0
    return a, {"sam_pixels": int(sam.sum()), "final_pixels": int((a > 0.5).sum()), "moved_by_colour_pixels": int((sam ^ (a > 0.5)).sum()), "sam_iou": round(float((sam & (a > .5)).sum() / (sam | (a > .5)).sum()), 5)}


def region_edge(im8, region, alpha, reach=5, tall=False):
    """Soft edge of an inner region (lining, inside of the waistband) against the shell cloth, by the same unmixing."""
    L = LAB(im8)
    inside = alpha > 0.99
    m = region & (alpha > 0.5)
    a, dist = unmix(L, m, inside, inside, reach)
    di, do = (cv2.distanceTransform(q.astype(np.uint8), cv2.DIST_L2, 5) for q in (m, ~m))
    sharp = dist > 9                                  # otherwise the colours do not tell the sides apart: keep the SAM edge
    band = (di <= reach) & (do <= reach)
    out = np.where(band & sharp, a, m).astype(np.float32)
    k = G(out, 2.0) > 0.5                             # a cloth edge is smooth: no single-pixel steps
    k = fill_small(cv2.morphologyEx(k.astype(np.uint8), cv2.MORPH_OPEN, disk(2)) > 0, 300)
    k &= alpha > 0.5
    if tall:
        k = smooth_sides(k, alpha)
    # what is left of the shell between the region and the outline is a thread of a few pixels: it belongs to the region
    rest = ((alpha > 0.5) & ~k).astype(np.uint8)
    solid = cv2.dilate(cv2.morphologyEx(rest, cv2.MORPH_OPEN, disk(5)), disk(7)) > 0
    k |= (rest > 0) & ~solid & (cv2.dilate(k.astype(np.uint8), disk(9)) > 0)
    return k, {"edge_px_with_clear_colour_pct": round(100 * float(sharp[(di <= 1) & m].mean()), 1)}


# --- canvas -----------------------------------------------------------------------------------------------------------
class Canvas:
    """Photo -> canvas: fixed scale, garment box centred."""

    def __init__(self, alpha):
        ys, xs = np.flatnonzero((alpha > 0.5).any(1)), np.flatnonzero((alpha > 0.5).any(0))
        lo, hi = np.array([xs[0], ys[0]], float), np.array([xs[-1], ys[-1]], float)
        if ((hi - lo) * SCALE > np.array(CANVAS) - 24).any():
            raise ValueError("garment does not fit the canvas")
        self.t = np.array(CANVAS) / 2 - SCALE * (lo + hi) / 2

    def image(self, x, inter=cv2.INTER_LANCZOS4):
        M = np.array([[SCALE, 0, self.t[0]], [0, SCALE, self.t[1]]])
        return cv2.warpAffine(np.asarray(x, np.float32), M, CANVAS, flags=inter, borderMode=cv2.BORDER_REPLICATE)

    def mask(self, a):
        """Upscaled coverage with an edge ramp of about 1.5 canvas px."""
        return np.clip((G(self.image(a, cv2.INTER_CUBIC), 0.8) - 0.5) * 1.8 + 0.5, 0, 1).astype(np.float32)


def smooth_sides(k, alpha, window=61, sigma=6):
    """Left and right border of a tall region as smooth curves x(y): bumps where dark edge and dark lining look alike go."""
    ys = np.flatnonzero(k.any(1))
    ys = np.arange(ys[0], ys[-1] + 1)
    row = [np.flatnonzero(k[y]) for y in ys]
    out = k.copy()
    out[ys[0]:ys[-1] + 1] = False
    ends = []
    # the hem is not level, so the last rows hold only a part of the width: continue the sides straight from the last full row
    wide = np.array([q[-1] - q[0] if len(q) else 0 for q in row])
    last = len(ys) - 80 + int(np.flatnonzero(wide[-80:] > 0.97 * np.maximum.accumulate(wide[-80:]))[-1]) - 3
    for i in (0, -1):
        x = np.array([q[i] if len(q) else np.nan for q in row], float)
        x = np.interp(ys, ys[~np.isnan(x)], x[~np.isnan(x)])
        x[last:] = np.polyval(np.polyfit(ys[last - 40:last], x[last - 40:last], 1), ys[last:])
        n = 3 * window
        pad = np.r_[2 * x[0] - x[n:0:-1], x, 2 * x[-1] - x[-2:-n - 2:-1]]          # point reflection keeps the slope at the ends
        med = np.median(np.lib.stride_tricks.sliding_window_view(pad, window), 1)
        g = np.exp(-0.5 * (np.arange(-4 * sigma, 4 * sigma + 1) / sigma) ** 2)
        x = np.convolve(med, g / g.sum(), "same")[n - window // 2:][:len(ys)]
        ends.append(x)
    cols = np.arange(k.shape[1])
    for j, y in enumerate(ys):
        out[y] = (cols >= ends[0][j]) & (cols <= ends[1][j])
    return out & (alpha > 0.5)


def soft_region(k, alpha):
    """Region mask for upscaling: carried past the outline, so no thread of shell survives there, and with smooth sides."""
    out = cv2.dilate(k.astype(np.uint8), disk(5)) > 0
    return G((k | (out & (alpha <= 0.5))).astype(np.float32), 1.6)


# --- de-lighting ------------------------------------------------------------------------------------------------------
def discs(shape, buttons, grow=0):
    m = np.zeros(shape, np.uint8)
    for x, y, r in buttons:
        cv2.circle(m, (int(round(x)), int(round(y))), int(r + grow), 1, -1)
    return m > 0


def clean_edge(L, region, rim=4, keep=None):
    """Colours of a region continued outwards: rim pixels hold backdrop or the neighbouring cloth and are replaced.
    keep: buttons that form the outline themselves; they lose one pixel only."""
    good = cv2.erode(region.astype(np.uint8), disk(rim)) > 0
    if keep is not None:
        good |= keep & (cv2.erode(region.astype(np.uint8), disk(1)) > 0) & (L[..., 0] < 42)
    fill = mean3(L, good, 2.5)
    return np.where(good[..., None], L, fill), good


def delight(L, good, buttons, target, fold_keep=FOLD_KEEP):
    """Lab photo colours -> Lab albedo. Three bands: the slow light field goes, folds are reduced, seams and weave stay.

    Buttons and their threads keep their own contrast: they are dark things, not dark light.
    """
    h, w = good.shape
    disc = discs(good.shape, buttons, 3)
    g = (good & ~disc).astype(np.float32)
    logy = np.log(np.maximum(ti.ystar(L[..., 0]), 1e-4))
    base = float(np.median(logy[g > 0]))
    x = logy - base
    xc = np.clip(x, -1.4, 0.9)
    fine = masked(xc, g, 5.0)                         # everything wider than about 10 px
    s = 0.045 * w
    low = masked(fine, g, s)
    low = low + masked(fine - low, g, 0.6 * s)
    fold = np.where(disc, 0, fine - low)
    soft = G(disc.astype(np.float32), 1.5)
    # Towards the outline the cloth curves away and the neighbouring piece throws shade: that is form, not albedo, and it would
    # meet a different shade across the side seam. Seams, creases and weave are in the fine band and stay.
    inward = cv2.distanceTransform(good.astype(np.uint8), cv2.DIST_L2, 5) / 90
    calm = np.clip(inward, 0, 1)
    calm = calm * calm * (3 - 2 * calm)
    keep = fold_keep * (0.15 + 0.85 * calm)
    tone = (x - fine) + keep * fold
    tone = np.where(tone > 0.30, 0.30 + 0.25 * np.tanh((tone - 0.30) / 0.25), tone)         # specks of gloss are light, not dye
    tone = tone * (1 - soft) + (x - low) * soft       # inside a button: only the light field is removed
    ab = np.empty(L.shape[:2] + (2,), np.float32)
    for i in (0, 1):
        c = L[..., i + 1]
        lo = masked(c, g, 0.6 * s)
        ab[..., i] = np.where(disc, c, target[i + 1] + (0.15 + 0.35 * calm) * (G(c, 1.2) - lo))
    cloth = g > 0
    ramp = (np.arange(w, dtype=np.float32) - w / 2) / w
    t0 = np.log(ti.ystar(target[0]))
    lum = lambda q: ti.lstar(np.exp(t0 + q))
    for _ in range(5):                                # exact zero of the reported left-right measure, exact median
        tone = tone - np.median(tone[cloth])
        e0, e1 = (ti.lr_delta(lum(tone + q * ramp), cloth) for q in (0, 0.05))
        tone = tone - 0.05 * e0 / (e1 - e0) * ramp
    tone = tone - np.median(tone[cloth])
    out = np.dstack([lum(tone), ab]).astype(np.float32)
    return np.where(good[..., None], out, mean3(out, good, 2.5)), cloth        # beyond the cloth: its own edge colours continued
