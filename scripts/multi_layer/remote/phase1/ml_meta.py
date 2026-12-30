"""Proportions of trousers and blazer from the coverage masks (photo pixels). Lengths are fractions of the garment height in the
same photo, unless the name says px. viewer_left = left in the picture = the wearer's right on a front photo."""
import numpy as np

r = lambda v, n=4: round(float(v), n)


def runs(row):
    d = np.diff(np.r_[0, row.astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def box(m):
    ys, xs = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
    return int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1


def profile(m, y0, H, n=41):
    """Outer runs at evenly spaced heights: [height fraction, [x0, x1], ...] with x relative to the box centre."""
    x0, _, x1, _ = box(m)
    cx = (x0 + x1) / 2
    out = []
    for f in np.linspace(0.005, 0.995, n):
        out.append([r(f, 3)] + [[r((a - cx) / H), r((b - cx) / H)] for a, b in runs(m[int(y0 + f * H)]) if b - a > 8])
    return out


def trousers(m, waist_interior=None):
    x0, y0, x1, y1 = box(m)
    H = y1 - y0
    at = lambda y: [q for q in runs(m[int(y)]) if q[1] - q[0] > 8]
    split = [y for y in range(y0 + int(0.15 * H), y1 - int(0.05 * H)) if len(at(y)) >= 2]
    crotch = split[0]
    up = {y: at(y)[-1][1] - at(y)[0][0] for y in range(y0 + int(0.02 * H), crotch, 2)}
    hip = max((y for y in up if y < y0 + 0.9 * (crotch - y0)), key=lambda y: up[y])
    front_top = y0
    if waist_interior is not None and waist_interior.any():
        c = (x0 + x1) // 2
        front_top = int(np.flatnonzero(waist_interior[:, c - 40:c - 20].any(1))[-1]) + 1
    leg = lambda y: [r((b - a) / H) for a, b in at(y)[:2]]
    bottoms = [int(np.flatnonzero(m[:, a:b].any(1))[-1]) for a, b in at(y1 - 0.05 * H)[:2]]
    knee = (crotch + y1) / 2
    n = at(y1 - 0.04 * H)
    return {"bbox_photo_px": [x0, y0, x1, y1], "height_px": H, "waist_width_at_top": r(up[min(up)] / H), "waistband_top_y_front_centre": r((front_top - y0) / H), "hip_width": r(up[hip] / H), "hip_y": r((hip - y0) / H),
            "waist_to_hip_ratio": r(up[min(up)] / up[hip]), "crotch_y": r((crotch - y0) / H), "rise": r((crotch - front_top) / H), "inseam": r((np.mean(bottoms) - crotch) / H),
            "rise_to_inseam_ratio": r((crotch - front_top) / (np.mean(bottoms) - crotch)), "thigh_width_each_leg": leg(crotch + 0.03 * H), "knee_width_each_leg": leg(knee), "hem_width_each_leg": leg(y1 - 0.04 * H),
            "gap_between_hems": r((n[1][0] - n[0][1]) / H), "hem_to_knee_ratio": r(np.mean(leg(y1 - 0.04 * H)) / np.mean(leg(knee))), "outline_profile": profile(m, y0, H)}


def blazer(m, marks, opening=None, buttons=()):
    x0, y0, x1, y1 = box(m)
    H, cx = y1 - y0, (x0 + x1) / 2
    at = lambda y: [q for q in runs(m[int(y)]) if q[1] - q[0] > 8]
    split = [y for y in range(y0 + int(0.3 * H), y1) if len(at(y)) >= 3 and at(y)[0][1] < cx < at(y)[-1][0]]
    jump = np.flatnonzero(np.diff(split) > 1)
    blocks = np.split(np.array(split), jump + 1)
    split = [int(y) for y in max(blocks, key=len)]
    arm, cuff_y = split[0], split[-1]                # sleeves and body are separate between these heights
    w = {}
    for y in range(arm + 6, y1 - int(0.05 * H), 2):  # body = everything between the sleeves (the front may show a gap at the hem)
        q = at(y)[1:-1] if y <= cuff_y else at(y)
        if q:
            w[y] = q[-1][1] - q[0][0]
    waist = min((y for y in w if y < arm + 0.35 * H), key=lambda y: w[y])
    sl = np.array([marks["sleeve_head_viewer_left"][0], marks["sleeve_head_viewer_right"][0]])
    half = {}
    for k, name in ((0, "viewer_left"), (-1, "viewer_right")):
        q = {y: at(y)[k] for y in split}
        cuff = np.array([sum(q[cuff_y - int(0.03 * H)]) / 2, cuff_y])
        v = cuff - sl[k]
        wide = lambda y: r((q[y][1] - q[y][0]) * np.cos(np.arctan2(abs(v[0]), v[1])) / H)      # across the sleeve, not level
        half[name] = {"length_head_to_cuff": r(np.hypot(*v) / H), "cuff_width": wide(cuff_y - int(0.03 * H)), "width_at_elbow": wide((arm + cuff_y) // 2), "angle_from_vertical_deg": r(np.degrees(np.arctan2(abs(v[0]), v[1])), 1)}
    out = {"bbox_photo_px": [x0, y0, x1, y1], "height_px": H, "shoulder_width_between_sleeve_heads": r((sl[1][0] - sl[0][0]) / H), "shoulder_drop_from_collar_top": r((sl[:, 1].mean() - y0) / H), "armpit_visible_y": r((arm - y0) / H),
           "chest_width_at_armpit": r(w[min(w)] / H), "waist_width": r(w[waist] / H), "waist_y": r((waist - y0) / H), "hem_width": r(w[max(w)] / H), "sleeve": half, "outline_profile": profile(m, y0, H)}
    if opening is not None:
        prof, ys = [], np.flatnonzero(opening.any(1))
        for f in np.linspace(0.02, 0.98, 33):
            y = int(ys[0] + f * (ys[-1] - ys[0]))
            q = max(runs(opening[y]), key=lambda q: q[1] - q[0], default=None)
            if q:
                prof.append([r((y - y0) / H), r((q[0] - cx) / H), r((q[1] - cx) / H)])
        g = [(b - a, y) for y, a, b in prof if 0.35 < y < 0.8]
        roll = (np.array(marks["lapel_roll_end_viewer_left"][0]) + np.array(marks["lapel_roll_end_viewer_right"][0])) / 2
        out["open_front"] = {"opening_area_px": int(opening.sum()), "opening_share_of_garment_pct": r(100 * opening.sum() / m.sum(), 2), "opening_y_range": [r((ys[0] - y0) / H), r((ys[-1] - y0) / H)],
                             "smallest_gap": r(min(g)[0]), "smallest_gap_y": r(min(g)[1]), "gap_at_neck": r(prof[6][2] - prof[6][1]), "gap_near_hem": r(prof[-4][2] - prof[-4][1]),
                             "lapel_v_depth_from_collar_top": r((roll[1] - y0) / H), "edges_y_left_right": prof}
        out["front_buttons_y"] = [r((b[1] - y0) / H) for b in buttons[:2]]
    else:
        v = marks["centre_back_vent"]
        out["vent_length"] = r((v[1][1] - v[0][1]) / H)
    return out
