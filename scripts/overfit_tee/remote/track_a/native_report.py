#!/usr/bin/env python3
"""What TRELLIS.2 itself painted, before any correction: back bleed / mirrored text and front lettering sharpness, for every seed.
  native_report.py --raw outputs/track_a/raw --front front_delit_2k.png --ink front_ink_mask_2k.png --meta tee_meta.json --out-json x.json --sheet x.png
Same dark-ink and ghosting limits as /verify (L* < 60; 6 below the cloth). Correlations use the back image with its slow shading removed."""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_shell as bs  # noqa: E402
import panels as pn  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
for k in ("raw", "front", "ink", "meta", "out-json", "sheet"):
    ap.add_argument(f"--{k}", required=True)
a = ap.parse_args()
meta = json.load(open(a.meta))["front"]
lab = lambda x: cv2.cvtColor(np.float32(np.clip(x, 0, 1)), cv2.COLOR_RGB2LAB)
pink = np.asarray(Image.open(a.ink).convert("L")).astype(np.float32) / 255
s, t = meta["canvas"]["scale"], np.array(meta["canvas"]["translate"])
box = np.array(meta["bbox_photo_px"]) * s + np.r_[t, t]


def ncc(x, y, m):
    x, y = x[m] - x[m].mean(), y[m] - y[m].mean()
    return round(float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum() + 1e-12)), 4)


def edge_mm(ink, k):
    """Ink amount divided by total gradient: mean 0-1 ramp width of the strokes, as the median of local values. Smaller = sharper."""
    gx, gy = cv2.Sobel(ink, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(ink, cv2.CV_32F, 0, 1, ksize=3) / 8
    g = np.hypot(gx, gy)
    mid = (ink > 0.4) & (ink < 0.6)
    return round(float(1 / np.median(g[mid]) * k), 3) if mid.any() else None


out, row = {}, []
for p in sorted(glob.glob(f"{a.raw}/seed*/ovoxel.pt"), key=lambda q: int(q.split("seed")[-1].split("/")[0])):
    seed = p.split("seed")[-1].split("/")[0]
    v, f, attr, h = pn.load(p)
    V = pn.views(v, f, attr, h)
    on = V["front"]["on"] | V["back"]["on"]
    c = bs.outline(on)
    lo, hi = c.min(0), c.max(0)
    H = float(hi[1] - lo[1])
    er = cv2.erode(on.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    L = {k: lab(V[k]["col"][..., :3])[..., 0] for k in V}
    ref = float(np.median(np.concatenate([L[k][er] for k in V])))
    # photo ink in the same pixel grid
    j, i = np.mgrid[0:pn.PX, 0:pn.PX]
    x, z = (i + 0.5) / pn.PX - 0.5, 0.5 - (j + 0.5) / pn.PX
    ph = map_coordinates(pink, [box[1] + (hi[1] - z) / H * (box[3] - box[1]), box[0] + (x - lo[0]) / (hi[0] - lo[0]) * (box[2] - box[0])], order=1, mode="constant")
    cloth = float(np.median(L["front"][er]))
    dark = float(np.quantile(L["front"][er & (ph > 0.95)], 0.1)) if (ph > 0.95).any() else 13.0
    ink = np.clip((cloth - L["front"]) / max(cloth - dark, 1), 0, 1) * er
    g = lambda q, w: gaussian_filter(np.where(er, q, np.median(q[er])), w)
    bb = g(L["back"], 2) - g(L["back"], 40)
    sm = gaussian_filter(ph.astype(np.float32), 2)
    m_photo = ph > 0.5
    n, _ = cv2.connectedComponents((ink > 0.5).astype(np.uint8))
    n2, _ = cv2.connectedComponents(m_photo.astype(np.uint8))
    d = json.load(open(os.path.join(os.path.dirname(p), "raw_info.json")))
    mm = 690.0 / (H * pn.PX)
    out[seed] = {**{k: d[k] for k in ("raw_poly_count", "raw_vertices", "voxels", "resolution")},
                 "cloth_L": {k: round(float(np.median(L[k][er])), 2) for k in L},
                 "back": {"dark_ink_pct": round(100 * float((L["back"][er] < 60).mean()), 4), "ghosting_pct": round(100 * float((L["back"][er] < ref - 6).mean()), 4), "min_L": round(float(L["back"][er].min()), 2),
                          "L_p1_p50_p99": np.quantile(L["back"][er], [0.01, 0.5, 0.99]).round(2).tolist(),
                          "corr_with_front_ink_through_cloth": ncc(-bb, sm, er), "corr_with_front_ink_readable_from_behind": ncc(-bb, np.roll(sm[:, ::-1], int(round((lo[0] + hi[0]) * pn.PX)), 1), er)},
                 "front": {"ink_L_p10": round(dark, 2), "ink_iou_with_photo": round(float(((ink > 0.5) & m_photo).sum() / ((ink > 0.5) | m_photo).sum()), 4), "ink_corr_with_photo": ncc(ink.astype(np.float32), ph.astype(np.float32), er),
                           "photo_strokes_missing_pct": round(100 * float((m_photo & (cv2.dilate(ink, np.ones((5, 5), np.uint8)) < 0.3)).sum() / m_photo.sum()), 2),
                           "stroke_pieces_native_photo": [n - 1, n2 - 1], "edge_ramp_mm_native_photo": [edge_mm(ink.astype(np.float32), mm), edge_mm(ph.astype(np.float32), mm)]}}
    if len(row) < 5:
        r = [np.where(on[..., None], np.clip(V[k]["col"][..., :3], 0, 1), 0.25) for k in ("front", "back")]
        r[1] = r[1][:, ::-1]
        # back with its contrast x6 around the cloth: ghosts would show
        q = np.where(on, np.clip(0.5 + (L["back"] - np.median(L["back"][er])) / 100 * 6, 0, 1), 0)[:, ::-1]
        row.append(np.concatenate([cv2.resize(np.float32(k), (640, 640), interpolation=cv2.INTER_AREA) for k in (*r, np.dstack([q] * 3))], 0))
    print(seed, json.dumps(out[seed]), flush=True)
    torch.cuda.empty_cache()
with open(a.out_json, "w") as fh:
    json.dump(out, fh, indent=1)
Image.fromarray((np.concatenate(row, 1) * 255).astype(np.uint8)).save(a.sheet)
