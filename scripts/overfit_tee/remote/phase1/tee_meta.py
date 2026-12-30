"""Garment proportions from the outline polygon (photo pixels; lengths are also given relative to the garment height)."""
import numpy as np

import tee_image as ti


def span(poly, y):
    """x where the outline crosses height y, sorted."""
    a, b = poly, np.roll(poly, -1, 0)
    c = (a[:, 1] <= y) != (b[:, 1] <= y)
    t = (y - a[c, 1]) / (b[c, 1] - a[c, 1])
    return np.sort(a[c, 0] + t * (b[c, 0] - a[c, 0]))


def landmarks(poly):
    lo, hi = poly.min(0), poly.max(0)
    H, W, cx = hi[1] - lo[1], hi[0] - lo[0], (lo[0] + hi[0]) / 2
    pick = lambda m, f: poly[np.flatnonzero(m)[np.argmax(f[m])]]
    x, y = poly.T
    out = {}
    for s, k in (("viewer_left", -1), ("viewer_right", 1)):
        side = (x - cx) * k > 0
        d = (x - cx) * k
        out[s] = {"sleeve_tip": pick(side & (y < lo[1] + 0.5 * H), d),
                  # high point of the shoulder: farthest above the line from sleeve tip to neck centre
                  "high_shoulder": pick(side & (y < lo[1] + 0.12 * H) & (d < 0.30 * W) & (d > 0.10 * W), -y + 0.25 * d)}
        t = out[s]["sleeve_tip"]
        under = side & (y > t[1]) & (y < t[1] + 0.2 * H)
        out[s]["armpit"] = pick(under, -d - 0.35 * y)  # inner corner under the sleeve
    return lo, hi, out


def garment_meta(poly, cv):
    lo, hi, lm = landmarks(poly)
    H, W = hi[1] - lo[1], hi[0] - lo[0]
    L, R = lm["viewer_left"], lm["viewer_right"]
    ang = lambda a, b: float(np.degrees(np.arctan2(b[1] - a[1], abs(b[0] - a[0]))))
    neck = (poly[:, 0] > L["high_shoulder"][0]) & (poly[:, 0] < R["high_shoulder"][0]) & (poly[:, 1] < lo[1] + 0.2 * H)
    hps = (L["high_shoulder"][1] + R["high_shoulder"][1]) / 2
    hem, chest = span(poly, hi[1] - 0.03 * H), span(poly, max(L["armpit"][1], R["armpit"][1]) + 0.02 * H)
    r = lambda v: round(float(v), 4)
    return {"bbox_photo_px": [r(v) for v in (*lo, *hi)], "width_px": r(W), "height_px": r(H), "width_height_ratio": r(W / H),
            "neck_opening_width": r((R["high_shoulder"][0] - L["high_shoulder"][0]) / H), "outer_neck_edge_drop": r((np.quantile(poly[neck, 1], 0.9) - hps) / H),
            "chest_width": r((chest[-1] - chest[0]) / H), "hem_width": r((hem[-1] - hem[0]) / H), "sleeve_span": r((R["sleeve_tip"][0] - L["sleeve_tip"][0]) / H),
            "shoulder_slope_deg": {k: r(ang(v["high_shoulder"], v["sleeve_tip"])) for k, v in lm.items()},
            "sleeve_opening_length": {k: r(np.hypot(*(v["armpit"] - v["sleeve_tip"])) / H) for k, v in lm.items()},
            "sleeve_opening_angle_deg": {k: r(ang(v["sleeve_tip"], v["armpit"])) for k, v in lm.items()},
            "sleeve_tip_drop": {k: r((v["sleeve_tip"][1] - lo[1]) / H) for k, v in lm.items()},
            "landmarks_photo_px": {k: {n: [r(c) for c in p] for n, p in v.items()} for k, v in lm.items()},
            "landmarks_canvas_px": {k: {n: [r(c) for c in cv.points(p)] for n, p in v.items()} for k, v in lm.items()}}


def neckline(im8, poly, label):
    """Front neck line: the faint shaded curve below the size label. Only its darkest points are visible, so a parabola is fitted."""
    lo, hi, lm = landmarks(poly)
    H = hi[1] - lo[1]
    a, b = lm["viewer_left"]["high_shoulder"], lm["viewer_right"]["high_shoulder"]
    cx, half = (a[0] + b[0]) / 2, (b[0] - a[0]) / 2
    y = ti.luma(im8)
    dark = ti.G(y, 8) - ti.G(y, 1.5)
    ys = np.flatnonzero(label.any(1))
    y0 = int(ys[-1] + 14 if len(ys) else lo[1] + 0.08 * H)
    y1 = int(lo[1] + 0.19 * H)
    pts = []
    for x in range(int(cx - 0.62 * half), int(cx + 0.62 * half), 3):
        c = dark[y0:y1, x]
        if c.max() > 0.5:
            pts.append((x, y0 + int(c.argmax()), c.max()))
    meta = {"front_neck_points": len(pts), "front_neck_drop": None}
    if len(pts) >= 12:
        p = np.array(pts, float)
        u = (p[:, 0] - cx) / half                    # symmetric curve through the high shoulder points: y = bottom - (bottom - hps) u^2
        hps = (a[1] + b[1]) / 2
        z = (p[:, 1] - hps * u**2) / (1 - u**2)      # each point's estimate of the bottom
        bottom = float(np.median(z))
        meta.update(front_neck_drop=round((bottom - hps) / H, 4), front_neck_bottom_photo_px=round(bottom, 1), front_neck_fit_residual_px=round(float(np.median(np.abs(z - bottom))), 2),
                    front_neck_note="faint line in the photo; it may be the neck edge or the seam below the rib, the photo does not show which")
    return {"meta": meta}
