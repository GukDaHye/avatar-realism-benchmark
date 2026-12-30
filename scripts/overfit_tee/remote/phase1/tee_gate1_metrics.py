#!/usr/bin/env python3
"""Gate 1 numbers, measured on the written files. envs/prep, CPU only: tee_gate1_metrics.py --runs <dir with mode1, mode2> --out <gate1>

Writes preprocess_metrics.json and tee_meta.json. Reports numbers only, never a verdict.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tee_image as ti  # noqa: E402

INK_L, GHOST_DL = 60, 6           # same limits as back_ink() of verify_tee_metrics.py


def read(p, flag=cv2.IMREAD_COLOR):
    im = cv2.imread(p, flag)
    if im is None:
        raise FileNotFoundError(p)
    return im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2RGB if im.shape[2] == 3 else cv2.COLOR_BGRA2RGBA)


lab8 = lambda im: ti.lab(im[..., :3].astype(np.float32) / 255)
r = lambda v, n=3: round(float(v), n)
med = lambda a: [r(v) for v in np.median(a, 0)]


def ciede2000(a, b):
    (L1, a1, b1), (L2, a2, b2) = a, b
    C = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2
    g = 0.5 * (1 - np.sqrt(C**7 / (C**7 + 25.0**7)))
    a1, a2 = (1 + g) * a1, (1 + g) * a2
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    h1, h2 = np.degrees(np.arctan2(b1, a1)) % 360, np.degrees(np.arctan2(b2, a2)) % 360
    dh = (h2 - h1 + 180) % 360 - 180 if C1 * C2 else 0
    hm, Lm, Cm = (h1 + dh / 2) % 360, (L1 + L2) / 2, (C1 + C2) / 2
    dH = 2 * np.sqrt(C1 * C2) * np.sin(np.radians(dh / 2))
    c = lambda x: np.cos(np.radians(x))
    T = 1 - 0.17 * c(hm - 30) + 0.24 * c(2 * hm) + 0.32 * c(3 * hm + 6) - 0.20 * c(4 * hm - 63)
    SL, SC, SH = 1 + 0.015 * (Lm - 50) ** 2 / np.sqrt(20 + (Lm - 50) ** 2), 1 + 0.045 * Cm, 1 + 0.015 * Cm * T
    RT = -2 * np.sqrt(Cm**7 / (Cm**7 + 25.0**7)) * np.sin(np.radians(60 * np.exp(-(((hm - 275) / 25) ** 2))))
    return float(np.sqrt(((L2 - L1) / SL) ** 2 + ((C2 - C1) / SC) ** 2 + (dH / SH) ** 2 + RT * (C2 - C1) / SC * dH / SH))


def halo(L, alpha, ink, inner=8, far=(14, 45), bins=120):
    """Edge ring against the cloth just inside, whole outline and the worst of `bins` stretches of it. Canvas pixels."""
    on = alpha > 127
    d = cv2.distanceTransform(on.astype(np.uint8), cv2.DIST_L2, 5)
    clean = cv2.dilate((ink > 8).astype(np.uint8), ti.disk(9)) == 0
    ring, core = (alpha > 12) & (d <= inner) & clean, (d > far[0]) & (d <= far[1]) & clean
    cy, cx = np.array(np.nonzero(on)).mean(1)
    Y, X = np.indices(on.shape)
    b = ((np.arctan2(Y - cy, X - cx) + np.pi) / (2 * np.pi) * bins).astype(int).clip(0, bins - 1)
    m = lambda s: np.bincount(b[s], L[s], bins) / np.maximum(np.bincount(b[s], minlength=bins), 1)
    ok = (np.bincount(b[ring], minlength=bins) > 50) & (np.bincount(b[core], minlength=bins) > 50)
    e = (m(ring) - m(core))[ok]
    ref = m(core)[b]
    return {"mean": r(L[ring].mean() - L[core].mean()), "worst_local_abs": r(np.abs(e).max()), "stretches": int(ok.sum())}, int((ring & (L < ref - 3)).sum())


def boundary(im8, poly):
    """Signed distance (photo px) from the cut line to the edge seen in the photo, per region. Positive = cloth outside the cut."""
    y = ti.G(ti.luma(im8), 0.6)
    bg = float(np.median(y[:12]))
    p = ti.resample(poly, 1.0)
    if ti.polygon_area(p) < 0:
        p = p[::-1]
    t = np.roll(p, -3, 0) - np.roll(p, 3, 0)
    n = np.stack([t[:, 1], -t[:, 0]], 1) / np.linalg.norm(t, axis=1, keepdims=True)
    d = np.arange(-10, 10.01, 0.25)
    S = (p[:, None] + n[:, None] * d[None, :, None]).astype(np.float32)
    prof = cv2.remap(y, S[..., 0], S[..., 1], cv2.INTER_LINEAR)
    cloth, low = np.median(prof[:, d <= -5], 1), prof[:, d >= -4].min(1)
    shadow = (n[:, 1] > 0.35) & (cloth - low > 6)
    lo, hi = p.min(0), p.max(0)
    H, W, cx = hi[1] - lo[1], hi[0] - lo[0], (lo[0] + hi[0]) / 2
    x, v = p.T
    reg = np.full(len(p), "side_seams", object)
    top = v < lo[1] + 0.12 * H
    reg[top & (np.abs(x - cx) < 0.21 * W)] = "collar"
    reg[(v < lo[1] + 0.42 * H) & (reg != "collar") & (np.abs(x - cx) >= 0.21 * W)] = "sleeves_and_shoulders"
    reg[v > hi[1] - 0.015 * H] = "hem"
    e = np.full(len(p), np.nan)
    for i in range(len(p)):
        if shadow[i]:                                # cloth ends where it is half way down into the shadow
            c = (prof[i] < (cloth[i] + low[i]) / 2) & (d >= -5)
            e[i] = d[c.argmax()] if c.any() else np.nan
        else:                                        # outer side of the darkest line near the cut, half way to the backdrop
            j = int(np.argmin(np.where(np.abs(d) <= 5, prof[i], 999)))
            c = np.flatnonzero(prof[i, j:] > (prof[i, j] + bg) / 2)
            e[i] = d[j + c[0]] if len(c) and bg - prof[i, j] >= 1.5 else np.nan
    # one JPEG block is 8 px long: compare over 17 px of outline
    e = np.array([np.nanmedian(q) if np.isfinite(q := np.take(e, range(i - 8, i + 9), mode="wrap")).sum() >= 5 else np.nan for i in range(len(p))])
    out = {}
    for k in ("collar", "sleeves_and_shoulders", "side_seams", "hem"):
        q = e[(reg == k) & ~np.isnan(e)]
        out[k] = {"edge_points": int((reg == k).sum()), "with_visible_edge_pct": r(100 * len(q) / max((reg == k).sum(), 1), 1),
                  "cut_to_photo_edge_px_median": r(np.median(q), 2), "p5": r(np.quantile(q, 0.05), 2), "p95": r(np.quantile(q, 0.95), 2),
                  "cloth_lost_px2": r(np.maximum(q - 0.5, 0).sum(), 1), "integrity_pct": r(100 * (1 - np.maximum(q - 0.5, 0).sum() / (20 * len(q))), 3)}
    return out


def fabric(im, alpha, ink):
    L = lab8(im)
    on = (cv2.erode((alpha > 250).astype(np.uint8), ti.disk(6)) > 0) & (cv2.dilate((ink > 0).astype(np.uint8), ti.disk(4)) == 0)
    px = im[..., :3][on]
    enc = [cv2.imdecode(cv2.imencode(".jpg", cv2.cvtColor(im[..., :3], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1).max() / 255 for q in (97, 90)]
    return L, on, {"lr_delta_L": r(ti.lr_delta(L[..., 0], on), 4), "fabric_lab_median": med(L[on]), "fabric_L_std": r(L[..., 0][on].std()),
                   "fabric_L_p1_p99": [r(v) for v in np.percentile(L[..., 0][on], [1, 99])],
                   "distinct_rgb": int(len(np.unique(px, axis=0))), "albedo_median_srgb": r(np.median(px.max(1)) / 255, 4), "albedo_max_srgb": r(im[..., :3].max() / 255, 4),
                   "albedo_max_srgb_after_jpeg_q97_q90": [r(e, 4) for e in enc]}


def back_checks(im, alpha, front_ink):
    L = lab8(im)
    on = alpha > 127
    ref = float(np.median(L[on, 0]))
    smooth = L[..., 0] - ti.G(L[..., 0], 40)
    corr = {}
    for name, k in (("same_side", front_ink), ("mirrored", front_ink[:, ::-1])):
        k = ti.G(k / 255.0, 3)
        corr[name] = r(np.corrcoef(smooth[on], k[on])[0, 1], 4)
        s = (k > 0.5) & on
        corr[name + "_L_difference_under_letters"] = r(L[s, 0].mean() - L[on & (k < 0.01), 0].mean(), 4)
    return {"mode1_back_dark_ink_bleed_pct": r(100 * (L[on, 0] < INK_L).mean(), 4), "back_ghosting_pct": r(100 * (L[on, 0] < ref - GHOST_DL).mean(), 4),
            "back_min_L": r(L[on, 0].min()), "back_median_L": r(ref), "letter_correlation": corr}


def lettering(k_up, k, cv_t, L_out, fab_on, L_med):
    ys, xs = np.nonzero(k_up > 127)
    pts = np.stack([xs, ys], 1).astype(float)
    w, V = np.linalg.eigh(np.cov((pts - pts.mean(0)).T))
    ax = V[:, 1] * np.sign(V[0, 1])
    along = (pts - pts.mean(0)) @ ax
    core = cv2.erode((k_up > 250).astype(np.uint8), ti.disk(2)) > 0
    line = (k_up > 200) & ~core
    ring = (cv2.dilate((k_up > 0).astype(np.uint8), ti.disk(6)) > 0) & (k_up == 0)
    n_out = cv2.connectedComponentsWithStats((k_up > 100).astype(np.uint8), connectivity=8)
    n_in = cv2.connectedComponentsWithStats((k > 0.12).astype(np.uint8), connectivity=8)
    base = cv2.warpAffine(k, np.float32([[ti.SCALE, 0, cv_t[0]], [0, ti.SCALE, cv_t[1]]]), ti.CANVAS, flags=cv2.INTER_CUBIC)
    g = lambda a: ti.G(a, 2 * ti.SCALE)
    a, b = g(base), g(k_up / 255.0)
    s = (a > 0.02) | (b > 0.02)
    # strokes of the photo that have no dark output within one photo pixel
    seen, drawn = base > 0.25, cv2.dilate((k_up > 127).astype(np.uint8), ti.disk(3)) > 0
    return {"bbox_canvas_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())], "tilt_deg_from_horizontal": r(-np.degrees(np.arctan2(ax[1], ax[0])), 2),
            "length_along_tilt_px": r(np.ptp(along), 1)}, \
        {"ink_L_core_median": r(np.median(L_out[core])), "ink_L_core_p5_p95": [r(v) for v in np.percentile(L_out[core], [5, 95])],
         "ink_L_thin_strokes_median": r(np.median(L_out[line])), "white_ring_L_above_fabric": r(np.quantile(L_out[ring], 0.99) - np.quantile(L_out[fab_on], 0.99)),
         "ring_L_median_minus_fabric": r(np.median(L_out[ring]) - L_med), "ink_amount_ratio_output_to_photo": r(k_up.sum() / 255 / base.sum(), 4),
         "coverage_correlation_with_photo": r(np.corrcoef(a[s], b[s])[0, 1], 4), "photo_strokes_missing_in_output_pct": r(100 * (seen & ~drawn).sum() / seen.sum(), 3),
         "pieces_photo": int((n_in[2][1:, 4] >= 4).sum()), "pieces_output": int((n_out[2][1:, 4] >= 40).sum())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--front", required=True)
    ap.add_argument("--back", required=True)
    a = ap.parse_args()
    run = {m: json.load(open(f"{a.runs}/{m}/{m}_run.json")) for m in ("mode1", "mode2")}
    vram = {m: json.load(open(f"{a.runs}/vram_{m}.json")) for m in run}
    M2, M1 = f"{a.runs}/mode2/", f"{a.runs}/mode1/"
    ink = read(M2 + "front_ink_mask_2k.png", 0)
    k = np.load(M2 + "_diag_ink.npz")["k"].astype(np.float32) / 255
    photo = {"front": read(a.front), "back": read(a.back)}
    res, meta, labs, ons = {}, {}, {}, {}
    zero = np.zeros_like(ink)
    for s in ("front", "back"):
        info = run["mode2"]["images"][s]
        poly = np.array(json.load(open(f"{M2}{s}_outline.json"))["photo_px"])
        cut, out, alpha = read(f"{M2}{s}_cutout_rgba.png", -1), read(f"{M2}{s}_delit_2k.png"), read(f"{M2}{s}_mask_2k.png", 0)
        kk = ink if s == "front" else zero
        big = cv2.warpAffine(photo[s], np.float32([[ti.SCALE, 0, info["canvas"]["translate"][0]], [0, ti.SCALE, info["canvas"]["translate"][1]]]), ti.CANVAS, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        L, on, f = fabric(out, alpha, kk)
        before, sh0 = halo(lab8(big)[..., 0], alpha, kk)
        after, sh1 = halo(lab8(cut)[..., 0], cut[..., 3], kk)
        delit, sh2 = halo(L[..., 0], alpha, kk)
        labs[s], ons[s] = L, on
        res[s] = {"sam2_score": info["sam2_score"], "outline": {q: info[q] for q in info if q not in ("canvas", "sam2_score", "photo_lr_delta_L", "photo_fabric_lab_median")},
                  "edge_halo_delta_l": {"photo_colours_without_edge_treatment": before, "cutout": after, "delit": delit},
                  "residual_shadow_px": {"photo_colours_without_edge_treatment": sh0, "cutout": sh1, "delit": sh2, "unit": "canvas px (3.25 per photo px)"},
                  "collar_sleeve_hem_integrity": boundary(photo[s], poly), "lr_delta_L": {"photo": info["photo_lr_delta_L"], "delit": f.pop("lr_delta_L")}, "delit": f}
        meta[s] = {**run["mode2"]["meta"][s], "canvas": info["canvas"], "photo_fabric_lab_median": info["photo_fabric_lab_median"], "delit_fabric_lab_median": f["fabric_lab_median"], "delit_fabric_L_std": f["fabric_L_std"]}
    box, res["lettering"] = lettering(ink, k, run["mode2"]["images"]["front"]["canvas"]["translate"], labs["front"][..., 0], ons["front"], np.median(labs["front"][ons["front"], 0]))
    t, H = np.array(run["mode2"]["images"]["front"]["canvas"]["translate"]), meta["front"]["height_px"]
    x0, y0, x1, y1 = box["bbox_canvas_xyxy"]
    lo = np.array(meta["front"]["bbox_photo_px"][:2]) * ti.SCALE + t
    meta["front"]["lettering"] = {**box, "text": "Creativity doesn't sleep", "bbox_rel_to_garment_xywh": [r(v / (H * ti.SCALE), 4) for v in (x0 - lo[0], y0 - lo[1], x1 - x0, y1 - y0)]}
    # Mode 1 back
    b1, a1 = read(M1 + "mode1_inferred_back_2k.png"), read(M1 + "mode1_inferred_back_mask_2k.png", 0)
    L1, on1, f1 = fabric(b1, a1, zero)
    m1, m2 = np.median(L1[on1], 0), np.median(labs["back"][ons["back"]], 0)
    both = on1 & ons["back"]
    pix = np.linalg.norm(cv2.blur(L1, (33, 33))[both] - cv2.blur(labs["back"], (33, 33))[both], axis=1)
    iou = ((a1 > 127) & (read(M2 + "back_mask_2k.png", 0) > 127)).sum() / ((a1 > 127) | (read(M2 + "back_mask_2k.png", 0) > 127)).sum()
    res["mode1_back"] = {**back_checks(b1, a1, ink), "delit": f1, "source": run["mode1"]["images"]["mode1_back"],
                         "vs_mode2_back": {"note": "computed here, after and outside the Mode 1 process", "delta_e2000_median_colour": r(ciede2000(m1, m2)), "delta_e76_median_colour": r(np.linalg.norm(m1 - m2)),
                                           "delta_e76_local_33px_mean_p95": [r(pix.mean()), r(np.quantile(pix, 0.95))], "outline_iou": r(iou, 4)}}
    # side seams: outer 8 % of the width below the armpits. Front viewer-left meets back viewer-right.
    def band(s, k):
        q = meta[s]
        Y = int(max(v["armpit"][1] for v in q["landmarks_canvas_px"].values()) + 60)
        on = ons[s] if s != "mode1" else on1
        L = labs[s] if s != "mode1" else L1
        px = []
        for y in range(Y, on.shape[0] - 300, 4):
            x = np.flatnonzero(on[y])
            if len(x) > 200:
                n = int(0.08 * len(x))
                px.append(L[y, x[:n] if k < 0 else x[-n:]])
        return np.median(np.concatenate(px), 0)
    meta["mode1"] = meta["front"]
    seam = {n: {"viewer_left_of_front": r(ciede2000(band("front", -1), band(s, 1))), "viewer_right_of_front": r(ciede2000(band("front", 1), band(s, -1)))} for n, s in (("mode2_front_back", "back"), ("mode1_front_inferred", "mode1"))}
    del meta["mode1"]
    f1m, f2m = read(M1 + "front_delit_2k.png").astype(int), read(M2 + "front_delit_2k.png").astype(int)
    timing = {m: {**{q: vram[m].get(q) for q in ("peak_vram_own_gb", "peak_vram_gpu_gb", "residual_vram_own_mib", "foreign_active", "wall_sec")}, **run[m]["timing"]} for m in run}
    out = {"gate_verdict": None, "generated_for": "overfit-tee-benchmark Gate 1", "resolution": list(ti.CANVAS), "photo_to_canvas_scale": ti.SCALE, "runtime": timing, **res,
           "side_seam_delta_e2000": seam, "mode1_vs_mode2_front_delit": {"mean_abs_8bit": r(np.abs(f1m - f2m).mean(), 4), "note": "SAM 2.1 logits differ slightly between processes"},
           "inputs_read": {m: run[m]["inputs_read"] for m in run}, "temp_input_residuals": {m: run[m]["temp_input_residuals"] for m in run},
           "loaded_modules": sorted(set(run["mode1"]["loaded_modules"]) | set(run["mode2"]["loaded_modules"]))}
    json.dump(out, open(f"{a.out}/preprocess_metrics.json", "w"), indent=1)
    json.dump({"units": "lengths without a unit are fractions of the garment height in the same photo; viewer_left = left in the picture = the wearer's right on the front", **meta}, open(f"{a.out}/tee_meta.json", "w"), indent=1)
    print(json.dumps({q: v for q, v in out.items() if q != "loaded_modules"}, indent=1))


if __name__ == "__main__":
    main()
