#!/usr/bin/env python3
"""Gate 1 numbers of the six photos, measured on the written files. envs/prep, CPU only.

  ml_gate1_metrics.py --samples assets/samples --runs <gate1/runs> --out <gate1>
Writes preprocess_metrics.json and garment_meta.json. Numbers only, never a verdict.
"""
import argparse
import json
import os
import sys
from multiprocessing.pool import ThreadPool

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "..", "overfit_tee", "remote", "phase1")]
import ml_image as mi  # noqa: E402
import tee_gate1_metrics as gm  # noqa: E402
import tee_image as ti  # noqa: E402
from photo_specs import PHOTOS  # noqa: E402

r, read = gm.r, gm.read
SIDES = ("front", "back")


def warp(x, c, inter=cv2.INTER_LINEAR):
    s, t = c["scale"], c["translate"]
    return cv2.warpAffine(x, np.float32([[s, 0, t[0]], [0, s, t[1]]]), tuple(c["size"]), flags=inter, borderMode=cv2.BORDER_REPLICATE)


def rim(L, alpha, skip, inner=8, far=(14, 45), bins=120):
    """Edge ring minus the cloth just inside (dL*). A pale halo is positive. Worst of `bins` stretches of the outline, and pixels
    more than 6 L* lighter than their stretch."""
    on = alpha > 127
    d = cv2.distanceTransform(on.astype(np.uint8), cv2.DIST_L2, 5)
    ring, core = (alpha > 127) & (d <= inner) & ~skip, (d > far[0]) & (d <= far[1]) & ~skip
    cy, cx = np.array(np.nonzero(on)).mean(1)
    Y, X = np.indices(on.shape)
    b = ((np.arctan2(Y - cy, X - cx) + np.pi) / (2 * np.pi) * bins).astype(int).clip(0, bins - 1)
    mean = lambda s: np.bincount(b[s], L[s], bins) / np.maximum(np.bincount(b[s], minlength=bins), 1)
    ok = (np.bincount(b[ring], minlength=bins) > 50) & (np.bincount(b[core], minlength=bins) > 50)
    e, ref = (mean(ring) - mean(core))[ok], mean(core)[b]
    return {"ring_minus_cloth_dL_mean": r(L[ring].mean() - L[core].mean()), "worst_pale_stretch_dL": r(max(e.max(), 0)), "pale_px_over_6L": int((ring & (L > ref + 6)).sum())}


def edge_position(im8, alpha):
    """Distance (photo px) from the cut line to the place where the photo is half way between cloth and backdrop, along the normal."""
    y = ti.G(ti.luma(im8), 0.5)
    cs, _ = cv2.findContours((cv2.resize(alpha, None, fx=4, fy=4, interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    p = (max(cs, key=cv2.contourArea)[:, 0].astype(float) + 0.5) / 4 - 0.5
    p = ti.resample(np.stack([ti.smooth(p[:, i], 6) for i in (0, 1)], 1), 1.0)
    t = np.roll(p, -4, 0) - np.roll(p, 4, 0)
    n = np.stack([t[:, 1], -t[:, 0]], 1) / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    n *= np.sign(ti.polygon_area(p))
    d = np.arange(-8, 8.01, 0.25)
    S = (p[:, None] + n[:, None] * d[None, :, None]).astype(np.float32)
    prof = cv2.remap(y, S[..., 0], S[..., 1], cv2.INTER_LINEAR)
    c, b = np.median(prof[:, d <= -3], 1), np.median(prof[:, d >= 4], 1)
    ok = b - c > 25
    cross = prof > ((b + c) / 2)[:, None]
    e = np.where(cross.any(1), d[cross.argmax(1)], np.nan)
    e = e[ok & ~np.isnan(e)]
    return {"outline_points": len(p), "with_clear_edge_pct": r(100 * ok.mean(), 1), "photo_edge_minus_cut_px_median": r(np.median(e), 2), "p5": r(np.quantile(e, 0.05), 2), "p95": r(np.quantile(e, 0.95), 2),
            "cloth_outside_cut_over_1px_pct": r(100 * (e > 1).mean(), 2), "backdrop_inside_cut_over_1px_pct": r(100 * (e < -1).mean(), 2)}


def seams(kind, labs, ons):
    """Side seams: outer 8 % of each piece, front viewer-left against back viewer-right, median colour of 12 height bands."""
    def bands(side, pick):
        on, L = ons[side], labs[side]
        ys = np.flatnonzero(on.any(1))
        lo, hi = {"top": (0.45, 0.93), "bottom": (0.08, 0.95), "jacket": (0.52, 0.90)}[kind]
        rows = np.linspace(ys[0] + lo * np.ptp(ys), ys[0] + hi * np.ptp(ys), 240).astype(int)
        px = []
        for y in rows:
            d = np.diff(np.r_[0, on[y].astype(np.int8), 0])
            q = [(a, b) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if b - a > 60]
            if kind == "jacket":                      # sleeve | body | sleeve; the open front splits the body in two
                if len(q) < 3:
                    px.append(None)
                    continue
                q = q[1:-1]
            if not q:
                px.append(None)
                continue
            a, b = q[0] if pick == "left" else q[-1]
            n = max(int(0.08 * (q[-1][1] - q[0][0])), 6)
            px.append(L[y, a:a + n] if pick == "left" else L[y, b - n:b])
        return [np.median(np.concatenate(c), 0) if (c := [v for v in px[i:i + 20] if v is not None]) else None for i in range(0, 240, 20)]
    out = {}
    for name, f, b in (("viewer_left_of_front", "left", "right"), ("viewer_right_of_front", "right", "left")):
        A, B = bands("front", f), bands("back", b)
        e = [gm.ciede2000(p, q) for p, q in zip(A, B) if p is not None and q is not None]
        ma, mb = (np.median([v for v in X if v is not None], 0) for X in (A, B))
        out[name] = {"median_colour": r(gm.ciede2000(ma, mb)), "bands_mean": r(np.mean(e)), "bands_worst": r(np.max(e)), "bands": len(e)}
    return out


def coloured(n, photo, run, P):
    info, q, z = run["images"][n], PHOTOS[n], np.load(f"{P}/_{n}.npz")
    c = info["canvas"]
    alpha, cut, de = read(f"{P}/{n}_mask_2k.png", 0), read(f"{P}/{n}_cutout_rgba.png", -1), read(f"{P}/{n}_delit_2k.png")
    inner = warp(z["inner"].astype(np.uint8) * 255, c) > 8
    disc = warp(mi.discs(z["inner"].shape, q["buttons"], 5).astype(np.uint8) * 255, c) > 8
    skip = disc | (cv2.dilate(inner.astype(np.uint8), ti.disk(12)) > 0)
    cloth = warp(z["cloth"].astype(np.uint8) * 255, c) > 250
    big = warp(photo, c, cv2.INTER_CUBIC)
    L0, L1, Lc = gm.lab8(big), gm.lab8(de), gm.lab8(cut)
    a = z["alpha"].astype(np.float32) / 255
    band = lambda L, lo, hi: float((ti.G(L[..., 0], lo) - ti.G(L[..., 0], hi))[cv2.erode(cloth.astype(np.uint8), ti.disk(9)) > 0].std())
    fine = lambda L: float((L[..., 0] - ti.G(L[..., 0], 4))[cloth].std())
    chroma = lambda L: np.hypot(L[..., 1], L[..., 2])
    solid = (alpha > 127) & ~skip
    pale = solid & (Lc[..., 0] > 55) & (chroma(Lc) < 6)
    H, W = a.shape
    yy, xx = np.mgrid[:H, :W]
    mark = {f"star_{i}": int(((np.hypot(xx - x, yy - y) < 60) & (a > 0)).sum()) for i, (x, y) in enumerate(q["marks"])}
    cloth_lab = np.median(L1[cloth], 0)
    return {"sam2_score": info["sam2_score"], "sam_mask": {k: info[k] for k in ("sam_pixels", "final_pixels", "moved_by_colour_pixels", "sam_iou")},
            "edge_halo": {"photo_colours_same_mask": rim(L0[..., 0], alpha, skip), "cutout": rim(Lc[..., 0], alpha, skip), "delit": rim(L1[..., 0], alpha, skip)},
            "residual_shadow_or_backdrop_px": int(pale.sum()), "edge_position": edge_position(photo, a), "watermark_px_in_mask": mark, "garment_pieces": int(cv2.connectedComponents((alpha > 127).astype(np.uint8))[0] - 1),
            "lr_delta_L": {"photo": r(ti.lr_delta(L0[..., 0], cloth)), "delit": r(ti.lr_delta(L1[..., 0], cloth), 4)},
            "delit": {"fabric_lab_median": gm.med(L1[cloth]), "fabric_L_p1_p99": [r(v) for v in np.percentile(L1[..., 0][cloth], [1, 99])], "chroma_median": r(np.median(chroma(L1)[cloth])), "albedo_max_srgb": r(de[cloth].max() / 255, 4)},
            "photo_fabric_lab_median": info["photo_fabric_lab_median"], "delta_e2000_delit_vs_photo_median": r(gm.ciede2000(np.array(info["photo_fabric_lab_median"]), cloth_lab)),
            "fold_shading_L_std_6_to_40px": {"photo": r(band(L0, 6, 40)), "delit": r(band(L1, 6, 40))}, "fine_detail_L_std_below_4px": {"photo": r(fine(L0)), "delit": r(fine(L1))}}, L0, L1, cloth


def opening(photo, run, P):
    n, z = "jacket_front", np.load(f"{P}/_jacket_front.npz")
    inner, a = z["inner"], z["alpha"] > 127
    lining2k, m2k = (read(f"{P}/jacket_front_{k}_mask_2k.png", 0) for k in ("lining", "opening"))
    L = mi.LAB(cv2.GaussianBlur(photo, (0, 0), 1.2))
    # hue tells camel from taupe in light and in shade: chroma relative to lightness
    sat = np.hypot(L[..., 1], L[..., 2]) / np.maximum(L[..., 0], 12)
    c = run["images"][n]["canvas"]
    lin = cv2.warpAffine(lining2k, np.float32([[1 / c["scale"], 0, -c["translate"][0] / c["scale"]], [0, 1 / c["scale"], -c["translate"][1] / c["scale"]]]), (photo.shape[1], photo.shape[0])) > 127
    shell = a & ~inner & ~mi.discs(a.shape, PHOTOS[n]["buttons"], 6)
    d_in, d_out = (cv2.distanceTransform(q.astype(np.uint8), cv2.DIST_L2, 5) for q in (inner, ~inner))
    near = lin & (d_in > 2) & (d_in < 25) & (L[..., 0] > 50), shell & (d_out > 2) & (d_out < 25) & (L[..., 0] > 50)
    cut = (np.median(sat[near[0]]) + np.median(sat[near[1]])) / 2
    ed = {}
    for k, col in (("viewer_left_lapel", 0), ("viewer_right_lapel", -1)):    # straightness: residual to a smooth curve
        ys = [y for y in range(*np.flatnonzero(inner.any(1))[[0, -1]]) if inner[y].any()][60:-60]
        x = np.array([np.flatnonzero(inner[y])[col] for y in ys], float)
        res = x - ti.smooth(np.r_[x], 12)
        ed[k] = {"jitter_px_std": r(res[40:-40].std()), "largest_step_px": r(np.abs(np.diff(x)).max(), 1)}
    return {"lit_px_checked": [int(q.sum()) for q in near], "photo_px": int(inner.sum()), "canvas_px": int((m2k > 127).sum()), "share_of_garment_pct": r(100 * inner.sum() / a.sum(), 2), "pieces": int(cv2.connectedComponents(inner.astype(np.uint8))[0] - 1),
            "lining_px": int(lin.sum()), "parts_px": run["images"][n]["lining"]["parts_px"], "lining_colour": {k: v for k, v in run["images"][n]["lining"].items() if k != "parts_px"},
            "colour_check_near_the_edge": {"note": "2-25 px from the edge, lit pixels only (L* > 50): chroma / L* rises in shade and cannot tell the cloths apart there, not even deep inside the lining",
                                           "hue_lining_median": r(np.median(sat[near[0]])), "hue_camel_median": r(np.median(sat[near[1]])), "camel_coloured_px_inside_lining_pct": r(100 * (sat[near[0]] > cut).mean(), 2),
                                           "lining_coloured_px_on_the_shell_pct": r(100 * (sat[near[1]] < cut).mean(), 2)},
            "edge_smoothness": ed, "sam_edge_agreement": run["images"][n]["inner_region_edge"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("samples", "runs", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    P = f"{a.runs}/prep"
    run, vram = json.load(open(f"{P}/prep_run.json")), json.load(open(f"{a.runs}/vram.json"))
    photo = {n: read(os.path.join(a.samples, f)) for n, f in run["input_files"].items()}
    ink = read(f"{P}/top_ink_mask_2k.png", 0)
    k = np.load(f"{P}/_top_ink.npz")["k"].astype(np.float32) / 255
    res = {}

    def top(side):
        n = "top_" + side
        info = run["images"][n]
        kk = ink if side == "front" else np.zeros_like(ink)
        poly = np.array(info["outline_photo_px"])
        alpha, cut, de = read(f"{P}/{n}_mask_2k.png", 0), read(f"{P}/{n}_cutout_rgba.png", -1), read(f"{P}/{n}_delit_2k.png")
        L0 = gm.lab8(warp(photo[n], info["canvas"], cv2.INTER_CUBIC))
        L1, on, f = gm.fabric(de, alpha, kk)
        h = {q: gm.halo(L, alpha if q != "cutout" else cut[..., 3], kk) for q, L in (("photo_colours_same_mask", L0[..., 0]), ("cutout", gm.lab8(cut)[..., 0]), ("delit", L1[..., 0]))}
        out = {"sam2_score": info["sam2_score"], "edge_halo": {q: {"ring_minus_cloth_dL_mean": v[0]["mean"], "worst_stretch_abs_dL": v[0]["worst_local_abs"]} for q, v in h.items()}, "residual_shadow_px": {q: v[1] for q, v in h.items()},
               "collar_sleeve_hem_integrity": gm.boundary(photo[n], poly), "lr_delta_L": {"photo": info["photo_lr_delta_L"], "delit": f.pop("lr_delta_L")}, "delit": f, "photo_fabric_lab_median": info["photo_fabric_lab_median"]}
        if side == "front":
            box, out["lettering"] = gm.lettering(ink, k, info["canvas"]["translate"], L1[..., 0], on, np.median(L1[on, 0]))
            m = run["meta"][n]
            H, t = m["height_px"] * ti.SCALE, np.array(info["canvas"]["translate"])
            lo = np.array(m["bbox_photo_px"][:2]) * ti.SCALE + t
            x0, y0, x1, y1 = box["bbox_canvas_xyxy"]
            m["lettering"] = {**box, "text": "Creativity doesn't sleep", "bbox_rel_to_garment_xywh": [r(v / H, 4) for v in (x0 - lo[0], y0 - lo[1], x1 - x0, y1 - y0)]}
        return out, L0, L1, on
    names = [f"{g}_{s}" for g in ("top", "bottom", "jacket") for s in SIDES]
    with ThreadPool(7) as pool:                       # one thread per photo; the array work releases the interpreter lock
        op = pool.apply_async(opening, (photo["jacket_front"], run, P))
        got = dict(zip(names, pool.map(lambda n: top(n[4:]) if n[:3] == "top" else coloured(n, photo[n], run, P), names)))
        res = {n: got[n][0] for n in names}
        sd = {}
        for g in ("top", "bottom", "jacket"):
            on = {s: got[f"{g}_{s}"][3] for s in SIDES}
            before, after = (seams(g, {s: got[f"{g}_{s}"][i] for s in SIDES}, on) for i in (1, 2))
            sd[g] = {"photo": before, "delit": after}
        res_open = op.get()
    keep = ("peak_vram_own_gb", "peak_vram_gpu_gb", "residual_vram_own_mib", "foreign_active", "wall_time_sec")
    lib = {n: {"peak_vram_own_gb": vram["peak_vram_own_gb"], **run["timing"]["per_photo"][n]} for n in names}
    out = {"gate_verdict": None, "generated_for": "multi-layer-benchmark Gate 1", "resolution": list(ti.CANVAS), "photo_to_canvas_scale": {"top": ti.SCALE, "bottom": mi.SCALE, "jacket": mi.SCALE},
           "runtime": {**{q: vram.get(q) for q in keep}, **{q: v for q, v in run["timing"].items() if q != "per_photo"}, "per_photo": lib, "note": "one process segments all six photos; the VRAM monitor sees the process, not the photo"},
           "images": res, "jacket_opening": res_open, "side_seam_delta_e2000": sd, "temp_input_residuals": run["temp_input_residuals"], "loaded_modules": run["loaded_modules"]}
    json.dump(out, open(f"{a.out}/preprocess_metrics.json", "w"), indent=1)
    g = {}
    for x in ("top", "bottom", "jacket"):
        g[x] = {s: {**run["meta"][f"{x}_{s}"], "canvas": run["images"][f"{x}_{s}"]["canvas"], "photo_fabric_lab_median": run["images"][f"{x}_{s}"]["photo_fabric_lab_median"],
                    "delit_fabric_lab_median": res[f"{x}_{s}"]["delit"]["fabric_lab_median"], "delit_fabric_L_p1_p99": res[f"{x}_{s}"]["delit"]["fabric_L_p1_p99"]} for s in SIDES}
        g[x]["side_seam_delta_e2000"] = sd[x]["delit"]
    g["jacket"]["lining"] = res_open["lining_colour"]
    json.dump({"units": "lengths without a unit are fractions of the garment height in the same photo; viewer_left = left in the picture = the wearer's right on the front. Canvas px = photo px * scale + translate.",
               "limits": "flat photos: widths are half girths of cloth lying flat or on an invisible form, not worn girths. The photos carry no absolute scale. Points named read_by_eye are +-5 px.", **g}, open(f"{a.out}/garment_meta.json", "w"), indent=1)
    print(json.dumps({q: v for q, v in out.items() if q != "loaded_modules"}, indent=1))


if __name__ == "__main__":
    main()
