"""Lighting removal for flat or hanging garments (numpy, OpenCV; linear light in and out).

The garment is one cloth, so slow changes of brightness and tint across it are lighting. In log space:
  low   very smooth field (sigma ~11 % of the image width): removed
  mid   folds and soft sheen, edge-preserving: partly removed (`fold` per fabric)
  high  weave, seams, buttons, stitching: untouched
Chroma is handled apart from brightness, because dividing 8-bit colour amplifies its noise in dark cloth.
"""
import cv2
import numpy as np

FOLD = {"wool_blazer": 0.40, "tweed_skirt": 0.40, "cotton_shirt": 0.50}
EDGE = {"wool_blazer": 0.02, "tweed_skirt": 0.30, "cotton_shirt": 0.02}  # contrast above sqrt(EDGE) counts as pattern, not fold
Y = np.array([0.2126, 0.7152, 0.0722], np.float32)


def lab(rgb_lin):
    x = np.clip(rgb_lin, 0, 1).astype(np.float32)
    s = np.where(x <= 0.0031308, x * 12.92, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - 0.055).astype(np.float32)
    return cv2.cvtColor(s, cv2.COLOR_RGB2LAB)


def masked(x, w, sigma):
    f = max(1, int(sigma // 8))
    h, wd = x.shape[:2]
    small = lambda z: cv2.resize(z, (wd // f, h // f), interpolation=cv2.INTER_AREA) if f > 1 else z
    k = cv2.GaussianBlur(small(w), (0, 0), sigma / f)
    y = cv2.GaussianBlur(small(x * w), (0, 0), sigma / f) / np.maximum(k, 1e-5)
    return cv2.resize(y, (wd, h), interpolation=cv2.INTER_CUBIC) if f > 1 else y


def guided(x, w, r, eps):
    """Masked self-guided filter: flat where contrast is low, follows edges stronger than sqrt(eps)."""
    b = lambda z: cv2.blur(z, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)
    n = np.maximum(b(w), 1e-4)
    m = b(x * w) / n
    v = np.maximum(b(x * x * w) / n - m * m, 0)
    a = v / (v + eps)
    return b(a * w) / n * x + b((m - a * m) * w) / n


def lr_delta(L, m):
    """Mean L* of the viewer-left third minus the right third of every row, so silhouette asymmetry cancels."""
    d, n = [], []
    for y in range(0, m.shape[0], 4):
        x = np.flatnonzero(m[y])
        if len(x) > 60:
            k = len(x) // 3
            d.append(L[y, x[:k]].mean() - L[y, x[-k:]].mean())
            n.append(len(x))
    return float(np.average(d, weights=n))


def tb_delta(L, m):
    y = np.flatnonzero(m.any(1))
    a, b = np.quantile(y, [1 / 3, 2 / 3]).astype(int)
    return float(L[:a][m[:a]].mean() - L[b:][m[b:]].mean())


def lab_stats(rgb, m):
    return [round(float(v), 2) for v in lab(rgb)[m].astype(float).mean(0)]


def band_energy(logy, m, lo, hi):
    g = cv2.GaussianBlur(logy, (0, 0), lo) - cv2.GaussianBlur(logy, (0, 0), hi) if lo else logy - cv2.GaussianBlur(logy, (0, 0), hi)
    return float((g[m] ** 2).mean())


def white_reference(photo8, alpha, cfg):
    """Tint of the light from the off-white wall or backdrop next to the garment. The oak floor offers no neutral."""
    if cfg["slot"] == "top":
        return None
    x = photo8.astype(np.float32) / 255
    x = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    far = cv2.dilate((alpha > 0).astype(np.uint8), np.ones((61, 61), np.uint8)) == 0
    y = x @ Y
    sel = far & (y > np.quantile(y[far], 0.5))
    c = np.median(x[sel], 0)
    return (c / (c @ Y)).astype(np.float32)


def delight(rgb, alpha, inner, photo8, photo_alpha, cfg):
    h, w = alpha.shape
    m, cloth = alpha > 0.5, (alpha > 0.5) & ~inner
    core = (cv2.erode(cloth.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0).astype(np.float32)
    x = np.maximum(rgb, 1e-5).astype(np.float32)
    y = x @ Y
    logy = np.log(np.maximum(y, 1e-4))
    ref = float(np.median(logy[core > 0]))
    clipped = np.clip(logy, ref - 0.9, ref + 0.9)  # buttons, deep creases and glints do not bend the light field
    low = masked(clipped, core, 0.11 * w)
    for _ in range(2):  # the wide window lags near the silhouette: repeat on the remainder
        low = low + masked(clipped - low, core, 0.07 * w)
    mid = guided(clipped - low, core, int(0.022 * w), EDGE[cfg["fabric"]])
    mid = cv2.GaussianBlur(mid, (0, 0), 3)
    k = FOLD[cfg["fabric"]]
    level = float((low * core).sum() / core.sum())
    gain = np.exp(-(low - level) - k * mid)
    gain = np.where(inner, np.exp(-(low - level)), gain)
    ynew = y * gain
    # What is left of a straight left-right light gradient: one log-linear term, solved on the reported measure.
    ramp = (np.arange(w, dtype=np.float32) - w / 2) / w
    Lstar = lambda v: 116 * np.cbrt(np.maximum(v, 0.008856)) - 16
    for _ in range(4):
        e0, e1 = lr_delta(Lstar(ynew), cloth), lr_delta(Lstar(ynew * np.exp(0.1 * ramp)), cloth)
        ynew = ynew * np.exp(np.clip(-0.1 * e0 / (e1 - e0), -0.4, 0.4) * ramp)
    # Exact mean brightness of the front cloth: de-lighting must neither wash out nor crush.
    ynew *= float(y[core > 0].mean() / ynew[core > 0].mean())

    # Chroma: keep ratios to luminance, take out the slow tint drift, then the measured tint of the light.
    c = x / np.maximum(y, 1e-4)[..., None]
    noise = np.clip((0.02 - y) / 0.015, 0, 1)[..., None]  # 8-bit steps in near-black cloth
    cs = np.dstack([masked(c[..., i], m.astype(np.float32), 2.5) for i in range(3)])
    c = c * (1 - noise) + cs * noise
    drift = np.dstack([masked(np.clip(c[..., i], 0, 4), core, 0.09 * w) for i in range(3)])
    mean = np.array([np.median(c[..., i][core > 0]) for i in range(3)], np.float32)
    c = c * np.where(inner[..., None], 1, np.clip(mean / np.maximum(drift, 1e-3), 0.7, 1.4))
    white = white_reference(photo8, photo_alpha, cfg)
    if white is not None:
        c = c / white
    c = c / np.maximum(c @ Y, 1e-4)[..., None]
    out = np.clip(c * ynew[..., None], 0, 1)

    L0, L1, C = lab(rgb)[..., 0], lab(out)[..., 0], core > 0
    ly = np.log(np.maximum(out @ Y, 1e-4))
    r = lambda v: round(v, 3)
    rep = {"photo_lr_delta_L": r(lr_delta(L0, cloth)), "delit_lr_delta_L": r(lr_delta(L1, cloth)),
           "photo_top_bottom_delta_L": r(tb_delta(L0, cloth)), "delit_top_bottom_delta_L": r(tb_delta(L1, cloth)),
           "mean_lab_before": lab_stats(rgb, cloth), "mean_lab_after": lab_stats(out, cloth),
           "low_frequency_L_std_before": r(float(masked(L0, core, 0.06 * w)[C].std())), "low_frequency_L_std_after": r(float(masked(L1, core, 0.06 * w)[C].std())),
           "high_frequency_energy_retention": r(band_energy(ly, C, 0, 3) / band_energy(logy, C, 0, 3)),
           "weave_band_energy_retention": r(band_energy(ly, C, 1.5, 8) / band_energy(logy, C, 1.5, 8)),
           "light_tint_removed_rgb": None if white is None else white.round(4).tolist(), "fold_shading_removed_fraction": k}
    return out, rep
