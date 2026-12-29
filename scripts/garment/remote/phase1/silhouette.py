"""Silhouette metadata from the binary garment masks (numpy). Lengths are fractions of the garment height unless noted."""
import cv2
import numpy as np


def runs(row):
    d = np.flatnonzero(np.diff(np.r_[0, row.astype(np.int8), 0]))
    return list(zip(d[::2], d[1::2]))


def describe(c, m, inner):
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)) > 0  # zip slot, hanger bar
    m |= inner
    ys, xs = np.where(m)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    H, W = y1 - y0, x1 - x0
    # Symmetry axis: centre of the central run, median over the lower part.
    ax = float(np.median([np.mean(max(runs(m[y]), key=lambda r: r[1] - r[0])) for y in range(int(y0 + 0.5 * H), int(y0 + 0.85 * H), 8)]))
    prof, merged = [], []
    sleeves = c["slot"] in ("top", "outer")
    for t in np.linspace(0.01, 0.99, 50):
        row = runs(m[int(y0 + t * H)])
        r = next((r for r in row if r[0] <= ax < r[1]), None)
        prof.append(0.0 if r is None else (r[1] - r[0]) / H)
        merged.append(bool(sleeves and len([q for q in row if q[1] - q[0] > 0.03 * H]) < 3))
    at = lambda t: round(float(np.interp(t, np.linspace(0.01, 0.99, 50), prof)), 4)
    out = {"mask_bbox_px": [int(x0), int(y0), int(x1), int(y1)], "aspect_ratio_w_h": round(W / H, 4), "axis_x_px": round(ax, 1),
           "width_profile": {"t": np.linspace(0.01, 0.99, 50).round(3).tolist(), "w": np.round(prof, 4).tolist(),
                             "includes_sleeves": merged}}
    if not sleeves:
        k = np.linspace(0.12, 0.5, 40)
        out.update(waist_width=at(0.03), hip_width=round(max(at(t) for t in k), 4), hip_position=round(float(k[np.argmax([at(t) for t in k])]), 3), hem_width=at(0.96))
        return out
    # Torso below the armpits: rows with three runs (sleeve, torso, sleeve).
    rows = [(y, runs(m[y])) for y in range(y0, y1, 2)]
    big = [(y, [q for q in r if q[1] - q[0] > 0.03 * H]) for y, r in rows]
    three = [(y, r) for y, r in big if len(r) == 3 and r[1][0] <= ax < r[1][1] and y > y0 + 0.3 * H]
    if three:
        w = np.array([(y, r[1][1] - r[1][0]) for y, r in three], float)
        s = lambda y: (y - y0) / H
        lo = w[w[:, 1].argmin()]
        out.update(armpit_gap_start=round(s(w[0, 0]), 4), torso_width_below_armpit=round(w[:max(1, len(w) // 8), 1].mean() / H, 4),
                   waist_width=round(lo[1] / H, 4), waist_position=round(s(lo[0]), 4))
    out["hem_width"] = round(float(np.mean([r[1] - r[0] for y, rr in big for r in rr if r[0] <= ax < r[1] and 0.86 < (y - y0) / H < 0.9])) / H, 4)
    ang, length, cuffs = [], [], []
    top = [r for y, r in big if 0.10 < (y - y0) / H < 0.2]
    for s in (0, 1):  # viewer-left, viewer-right
        side = m.copy()
        if s == 0:
            side[:, int(ax):] = False
        else:
            side[:, :int(ax)] = False
        # Cuff: lowest part of the outermost 12 % of the garment. Shoulder tip: outermost point at the upper sleeve head.
        xx = np.where(side.any(0))[0]
        edge = xx.min() + 0.12 * W if s == 0 else xx.max() - 0.12 * W
        cy, cx = np.where(side & ((np.arange(m.shape[1]) < edge) if s == 0 else (np.arange(m.shape[1]) > edge)))
        low = cy > cy.max() - 0.06 * H
        cuff = np.array([cx[low].mean(), cy[low].mean()])
        ty = int(y0 + 0.15 * H)
        tx = np.flatnonzero(side[ty])
        tip = np.array([tx.min() if s == 0 else tx.max(), ty], float)
        d = cuff - tip
        ang.append(float(np.degrees(np.arctan2(abs(d[0]), d[1])))), length.append(float(np.hypot(*d) / H)), cuffs.append(cuff.round(1).tolist())
        out.setdefault("shoulder_tips_px", []).append(tip.round(1).tolist())
    out.update(sleeve_angle_from_vertical_deg=[round(v, 2) for v in ang], sleeve_length=[round(v, 4) for v in length], cuff_centres_px=cuffs,
               sleeve_span=round(W / H, 4), shoulder_width=round((out["shoulder_tips_px"][1][0] - out["shoulder_tips_px"][0][0]) / H, 4))
    if inner.any():
        iy = np.where(inner)[0]
        out["neck_opening"] = {"v_depth": round(float((np.quantile(iy, 0.999) - y0) / H), 4), "area_fraction": round(float(inner.sum() / m.sum()), 5),
                               "width": round(float(np.ptp(np.where(inner)[1]) / H), 4)}
    return out


def garment_meta(items):
    """items: key -> (config, mask, inner mask). Front and back of one garment are compared after mirroring the back."""
    g = {}
    for k, (c, m, inner) in items.items():
        e = g.setdefault(c["garment"], {"slot": c["slot"], "fabric": c["fabric"], "views": {}})
        e["views"][c["side"]] = {"photo": c["file"], "key": k, **describe(c, m, inner)}
    for name, e in g.items():
        if len(e["views"]) < 2:
            continue
        f, b = e["views"]["front"], e["views"]["back"]
        mf, mb = (next(m for c, m, _ in items.values() if c["garment"] == name and c["side"] == s) for s in ("front", "back"))

        def norm(m, v, flip):
            x0, y0, x1, y1 = v["mask_bbox_px"]
            s = 800 / (y1 - y0)
            A = np.array([[s, 0, 700 - s * v["axis_x_px"]], [0, s, 50 - s * y0]], float)
            r = cv2.warpAffine(m.astype(np.uint8) * 255, A, (1400, 900), flags=cv2.INTER_AREA) > 127
            return r[:, ::-1] if flip else r
        a, d = norm(mf, f, False), norm(mb, b, True)
        px = lambda v, i, j: v["mask_bbox_px"][j] - v["mask_bbox_px"][i]
        e["front_back_match"] = {"height_ratio_back_front": round(px(b, 1, 3) / px(f, 1, 3), 4), "width_ratio_back_front": round(px(b, 0, 2) / px(f, 0, 2), 4),
                                 "hem_width_ratio": round(b["hem_width"] / f["hem_width"], 4),
                                 "scale_back_to_front": round(px(f, 1, 3) / px(b, 1, 3), 4), "mirrored_silhouette_iou": round(float((a & d).sum() / (a | d).sum()), 4)}
    return {"units": "fraction of the garment height in the photo", "garments": g}
