#!/usr/bin/env python3
"""Common 2D preprocessing of the six garment photos: SAM 2.1 cutout, de-lighting, silhouette metadata. envs/prep.

  gpu_lock_h200.sh python3 vram_monitor_h200.py --out-json v.json -- envs/prep/bin/python preprocess_garments.py --out outputs/gate1_garment

Outputs per photo in <out>/cutouts/: *_mask.png (8-bit alpha of real garment pixels), *_cutout.png (photo colours),
*_delit_rgba.png (input of every Phase 2 track; the strip hidden by the hanger bar is filled with lining) and *_inner.png
(garment inside seen through the neck opening, not front cloth). Photos are staged by hygiene.staged_job and always deleted.
"""
import argparse
import json
import os
import shutil
import sys
import time

BOOT = time.time() - (float(open("/proc/uptime").read().split()[0]) - int(open("/proc/self/stat").read().rsplit(")", 1)[1].split()[19]) / os.sysconf("SC_CLK_TCK"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from delight import delight, lab_stats  # noqa: E402
from garment_photos import PHOTOS, S  # noqa: E402
from hygiene import residuals, staged_job  # noqa: E402
from silhouette import garment_meta  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
lin = lambda x: np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)
srgb = lambda x: np.where(x <= 0.0031308, x * 12.92, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - 0.055).astype(np.float32)
to_lab = lambda rgb8: cv2.cvtColor(rgb8.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
disk = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


class Segmenter:
    """facebook/sam2.1-hiera-large in the official code and precision (bf16 autocast)."""

    def __init__(self):
        import torch
        from huggingface_hub import hf_hub_download
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        self.torch = torch
        ckpt = hf_hub_download("facebook/sam2.1-hiera-large", "sam2.1_hiera_large.pt", token=False)
        self.p = SAM2ImagePredictor(build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", ckpt, device="cuda"))

    def __call__(self, rgb, prompts):
        """One encoder pass, then a mask for every prompt set."""
        t, out = self.torch, []
        with t.inference_mode(), t.autocast("cuda", dtype=t.bfloat16):
            self.p.set_image(rgb)
            for q in prompts:
                pts = np.array(q["pos"] + q["neg"], np.float32) * S
                lab = np.r_[np.ones(len(q["pos"])), np.zeros(len(q["neg"]))].astype(np.int32)
                kw = dict(point_coords=pts, point_labels=lab, box=np.array(q["box"], np.float32) * S, multimask_output=False)
                _, score, low = self.p.predict(return_logits=True, **kw)
                m, score, _ = self.p.predict(return_logits=True, mask_input=low, **kw)  # one refinement step
                out.append((m[0].astype(np.float32), float(score[0])))
        t.cuda.synchronize()
        return out


def blur_in(x, w, sigma):
    """Mean of x over pixels with weight w, Gaussian window."""
    k = cv2.GaussianBlur(w, (0, 0), sigma)
    y = cv2.GaussianBlur(x * (w[..., None] if x.ndim == 3 else w), (0, 0), sigma)
    return y / np.maximum(k[..., None] if x.ndim == 3 else k, 1e-6), k


def refine(rgb, logits, cfg, inner, band=14):
    """SAM 2 decides what is garment; colour decides where its edge is at full resolution."""
    m0 = (logits > 0).astype(np.uint8)
    L = to_lab(rgb)
    wood = (L[..., 2] > 9) & (L[..., 1] > 1) & (L[..., 0] > 22)  # oak floor, hanger, brass hook
    wood = cv2.medianBlur(wood.astype(np.uint8), 5) > 0
    if cfg["slot"] == "skirt":
        wood[:] = False  # beige yarns; the backdrop is not wood
    if "protect" in cfg:
        x0, y0, x1, y1 = (int(v * S) for v in cfg["protect"])
        wood[y0:y1, x0:x1] = False
    if cfg.get("hanger"):
        light = cv2.medianBlur((L[..., 0] > 48).astype(np.uint8), 5) > 0
        # Navy cloth and lining have b* < 0, so any warm pixel is hanger, also the shaded ends of the bar.
        # Not below the hanger: the brown horn buttons are warm too. There only the bright wall is background.
        warm = cv2.GaussianBlur(L[..., 2], (0, 0), 1.5) > 1.5
        ys = np.flatnonzero(m0.any(1))
        near_top = np.arange(len(m0))[:, None] < ys[0] + 0.14 * np.ptp(ys)
        wall = cv2.medianBlur((L[..., 0] > 60).astype(np.uint8), 5) > 0
        wood = np.where(near_top, wood | light | (warm & (L[..., 0] > 4)), wall)
    not_garment = cv2.morphologyEx(wood.astype(np.uint8), cv2.MORPH_OPEN, disk(2))
    inner_core, outer_core = cv2.erode(m0, disk(band)), cv2.dilate(m0, disk(band))
    gc = np.where(m0 > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    gc[inner_core > 0], gc[outer_core == 0] = cv2.GC_FGD, cv2.GC_BGD
    gc[not_garment > 0] = cv2.GC_BGD
    # Full-frame GrabCut models the photo's own background; the band limits what it may change.
    cv2.grabCut(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), gc, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    m = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, disk(2)), cv2.MORPH_CLOSE, disk(2))
    if cfg.get("hanger"):
        # Margin for contact shadow and glow, but only where the hanger is (lining and shoulders): elsewhere it eats real cloth.
        smooth = lambda k, r, sg: cv2.GaussianBlur(cv2.morphologyEx(k, cv2.MORPH_CLOSE, disk(r)).astype(np.float32), (0, 0), sg) > 0.5
        bar = smooth(cv2.dilate(not_garment & inner.astype(np.uint8), disk(6)), 25, 9) & inner
        shoulders = smooth(cv2.dilate(not_garment, disk(5)), 5, 3) & near_top & ~inner_core.astype(bool)
        m[inner & ~bar] = 1  # lining next to the bar is real cloth
        not_garment = np.where(inner, bar, (not_garment > 0) | shoulders).astype(np.uint8)
    if cfg["slot"] == "top":
        # Floor in deep shadow between sleeve and body: nearly black patches open to the outside.
        dark = cv2.morphologyEx(((L[..., 0] < 17) & (m > 0)).astype(np.uint8), cv2.MORPH_OPEN, disk(2))
        rim = cv2.dilate((m == 0).astype(np.uint8), disk(4))
        ys = np.flatnonzero(m.any(1))
        n, lab, st, ce = cv2.connectedComponentsWithStats(dark)
        for i in range(1, n):
            hit = lab == i
            # Below the armpits only: the same darkness under the collar is cloth.
            if st[i, 4] > 60 and 0.35 < (ce[i][1] - ys[0]) / np.ptp(ys) < 0.85 and (rim[hit] > 0).any():
                m[cv2.dilate(hit.astype(np.uint8), disk(3)) > 0] = 0
    m[not_garment > 0] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    keep = np.isin(lab, [i for i in range(1, n) if st[i, 4] > 0.02 * m.sum()])
    holes = (~keep).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(holes)
    for i in range(1, n):  # pinholes are texture; real gaps are larger or have the colour of the surroundings
        if st[i, 4] < 250 and not not_garment[lab == i].mean() > 0.3:
            keep |= lab == i
    m = keep.astype(np.uint8)

    # Soft edge: project each edge pixel between the local cloth and background colours (linear light).
    x = lin(rgb.astype(np.float32) / 255)
    sure_f, sure_b = cv2.erode(m, disk(4)).astype(np.float32), (cv2.dilate(m, disk(4)) == 0).astype(np.float32)
    F, kf = blur_in(x, sure_f, 6)
    B, kb = blur_in(x, sure_b, 6)
    d = F - B
    a = ((x - B) * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-5)
    edge = (cv2.dilate(m, disk(2)) > 0) & (cv2.erode(m, disk(2)) == 0) & (kf > 1e-3) & (kb > 1e-3) & ((d * d).sum(-1) > 2e-3)
    alpha = m.astype(np.float32)
    alpha[edge] = np.clip((a[edge] - 0.12) / 0.76, 0, 1)
    alpha[(cv2.dilate(m, disk(2)) == 0)] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats((alpha > 0.02).astype(np.uint8))
    alpha[~np.isin(lab, [i for i in range(1, n) if st[i, 4] > 0.02 * m.sum()])] = 0  # detached edge specks
    # Colour of edge pixels without the background that shines through.
    clean = np.where((alpha < 0.98)[..., None] & (kf > 1e-3)[..., None], F, x)
    return alpha, clean, dict(wood=wood & ((L[..., 0] > 22) if cfg.get("hanger") else True))


def fill_bar(rgb_lin, alpha, inner):
    """Hanger bar across the lining: a hole in the photo cutout. For the de-lit image, continue the lining into it."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((alpha < 0.99).astype(np.uint8))
    rim = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])))
    hole = np.isin(lab, [i for i in range(1, n) if i not in rim and st[i, 4] > 250 and inner[lab == i].mean() > 0.3])
    if not hole.any():
        return rgb_lin, alpha, 0
    grown = hole | ((cv2.dilate(hole.astype(np.uint8), disk(12)) > 0) & inner)  # with the contact shadow
    good = (alpha > 0.99) & (cv2.erode(inner.astype(np.uint8), disk(3)) > 0) & ~grown
    out, a = rgb_lin.copy(), alpha.copy()
    for x in np.flatnonzero(grown.any(0)):
        ys, h = np.flatnonzero(good[:, x]), np.flatnonzero(grown[:, x])
        up, dn = ys[ys < h[0]], ys[ys > h[-1]]
        if len(up) < 5 and len(dn) < 5:
            continue
        for y in h:  # mirror the real lining texture from both sides and cross-fade
            pu = up[np.abs(up - (2 * up[-1] - y)).argmin()] if len(up) >= 5 else None
            pv = dn[np.abs(dn - (2 * dn[0] - y)).argmin()] if len(dn) >= 5 else None
            t = 0 if pv is None else 1 if pu is None else (y - up[-1]) / (dn[0] - up[-1])
            out[y, x] = (1 - t) * rgb_lin[pu if pu is not None else pv, x] + t * rgb_lin[pv if pv is not None else pu, x]
    # Column-wise fill leaves vertical streaks: average a little across columns, then add back fine texture.
    soft = cv2.GaussianBlur(out, (0, 0), 3)
    out[grown] = 0.6 * soft[grown] + 0.4 * out[grown]
    a[hole] = 1
    return out, a, int(hole.sum())


def save(path, rgb, alpha):
    im = np.dstack([np.clip(srgb(rgb) * 255 + 0.5, 0, 255), np.clip(alpha * 255 + 0.5, 0, 255)]).astype(np.uint8)
    im[im[..., 3] == 0] = 0  # no hidden background colours under transparent pixels
    cv2.imwrite(path, cv2.cvtColor(im, cv2.COLOR_RGBA2BGRA))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "gate1_garment"))
    ap.add_argument("--samples", default=os.path.join(ROOT, "assets", "samples"))
    ap.add_argument("--only", help="comma-separated photo keys")
    ap.add_argument("--fail-at", choices=["segment", "delight"], help="raise there (hygiene test)")
    a = ap.parse_args()
    todo = {k: v for k, v in PHOTOS.items() if not a.only or k in a.only.split(",")}
    cut = os.path.join(a.out, "cutouts")
    os.makedirs(cut, exist_ok=True)
    report, metas = {}, {}
    with staged_job("preprocess") as job:
        for k, c in todo.items():
            shutil.copyfile(os.path.join(a.samples, c["file"]), os.path.join(job, c["file"]))
        read = lambda c: cv2.cvtColor(cv2.imread(os.path.join(job, c["file"]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        images = {k: read(c) for k, c in todo.items()}
        ask = lambda c: [c] + ([c["inner"]] if "inner" in c else [])
        t = time.time()
        seg = Segmenter()
        load_sec = time.time() - t
        raw, first = {}, None
        for k, c in todo.items():
            raw[k] = seg(images[k], ask(c))
            if first is None:
                first = time.time() - BOOT  # process start -> first mask
                if a.fail_at == "segment":
                    raise RuntimeError("forced failure after the first mask")
        warm = {}
        for k, c in todo.items():
            t = time.time()
            seg(images[k], ask(c))
            warm[k] = round(time.time() - t, 4)
        stats = {"cold_start_sec": round(first, 3), "warm_infer_sec": round(float(np.median(list(warm.values()))), 4),
                 "model_load_sec": round(load_sec, 3), "warm_per_image_sec": warm,
                 "torch_max_allocated_mib": round(seg.torch.cuda.max_memory_allocated() / 2**20, 1), "precision": "bf16 autocast"}
        if os.environ.get("GARMENT_STATS_JSON"):
            with open(os.environ["GARMENT_STATS_JSON"], "w") as f:
                json.dump(stats, f)
        del seg

        for k, c in todo.items():
            t = time.time()
            rgb = images[k]
            inner = np.zeros(rgb.shape[:2], bool)
            if "inner" in c:
                inner = cv2.morphologyEx((raw[k][1][0] > 0).astype(np.uint8), cv2.MORPH_CLOSE, disk(30)) > 0
            alpha, clean, aux = refine(rgb, raw[k][0][0], c, inner)
            save(f"{cut}/{k}_cutout.png", clean, alpha)
            cv2.imwrite(f"{cut}/{k}_mask.png", np.uint8(alpha * 255 + 0.5))
            cv2.imwrite(f"{cut}/{k}_inner.png", np.uint8(inner & (alpha > 0.5)) * 255)
            if a.fail_at == "delight":
                raise RuntimeError("forced failure between segmentation and de-lighting")
            fr, fa, filled = (fill_bar(clean, alpha, inner) if c.get("hanger") and inner.any() else (clean, alpha, 0))
            delit, dl = delight(fr, fa, inner & (fa > 0.5), rgb, alpha, c)
            save(f"{cut}/{k}_delit_rgba.png", delit, fa)
            hard = alpha > 0.5
            sam = raw[k][0][0] > 0
            report[k] = {"source": c["file"], "slot": c["slot"], "fabric": c["fabric"], "side": c["side"], "sam2_score": round(raw[k][0][1], 4),
                         "mask_pixels": int(hard.sum()), "sam2_vs_refined_iou": round(float((sam & hard).sum() / (sam | hard).sum()), 5),
                         "wood_or_wall_coloured_pixels_in_mask": int((aux["wood"] & hard).sum()), "hanger_bar_pixels_filled_in_delit": filled,
                         "components": int(cv2.connectedComponents((alpha > 0.02).astype(np.uint8))[0] - 1), **dl, "cpu_sec": round(time.time() - t, 2)}
            metas[k] = (c, hard, inner & hard)
            print(k, json.dumps(report[k]), flush=True)
    left = residuals()
    meta = garment_meta(metas)
    with open(os.path.join(a.out, "garment_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    with open(os.path.join(a.out, "preprocess_metrics.json"), "w") as f:
        json.dump({"gate_verdict": None, "model": {"name": "facebook/sam2.1-hiera-large", "license": "Apache-2.0", "code": "github.com/facebookresearch/sam2"},
                   "timing": stats, "temp_input_residuals": left, "images": report}, f, indent=1)
    print("temp_input_residuals", left)


if __name__ == "__main__":
    main()
