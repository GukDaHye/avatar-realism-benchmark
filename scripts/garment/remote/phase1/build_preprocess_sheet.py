#!/usr/bin/env python3
"""preprocess_sheet.png: 6 photos x [original | SAM 2 mask overlay | cutout on neutral checker | de-lit cutout]."""
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from garment_photos import PHOTOS  # noqa: E402

out, samples = sys.argv[1:3]
W, H, PAD, LAB = 600, 800, 10, 62
F = "/home/higgs/garment-bench/envs/render/fonts/DejaVuSans.ttf"
font = lambda s: ImageFont.truetype(F, s) if os.path.exists(F) else ImageFont.load_default(s)
with open(f"{out}/preprocess_metrics.json") as f:
    M = json.load(f)
yy, xx = np.mgrid[0:2304, 0:1728]
check = np.where(((yy // 48 + xx // 48) % 2 == 0)[..., None], 150, 120).astype(np.float32).repeat(3, 2)


def over(p, bg):
    im = cv2.cvtColor(cv2.imread(p, cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA).astype(np.float32)
    a = im[..., 3:] / 255
    return im[..., :3] * a + bg * (1 - a)


sheet = Image.new("RGB", (4 * (W + PAD) + PAD, 100 + len(PHOTOS) * (H + LAB + PAD)), (28, 28, 28))
d = ImageDraw.Draw(sheet)
t, v = M["timing"], M.get("vram", {})
d.text((14, 12), "Gate 1 common preprocessing: SAM 2.1 hiera-large + de-lighting", font=font(30), fill=(240, 240, 240))
d.text((14, 56), f"cold start {t['cold_start_sec']} s   warm {t['warm_infer_sec']} s/image   peak VRAM {v.get('peak_vram_gb')} GB   residual {v.get('residual_vram_mib')} MiB"
       f"   temp inputs left {M['temp_input_residuals']}   |  columns: original, SAM 2 mask overlay, cutout, de-lit cutout", font=font(20), fill=(220, 220, 220))
for i, (k, c) in enumerate(PHOTOS.items()):
    m, y = M["images"][k], 100 + i * (H + LAB + PAD)
    d.text((14, y), f"{k}   slot {m['slot']}   fabric {m['fabric']}   SAM 2 score {m['sam2_score']}   wood/wall coloured pixels in mask {m['wood_or_wall_coloured_pixels_in_mask']}", font=font(19), fill=(235, 235, 235))
    d.text((14, y + 28), f"left-right L* {m['photo_lr_delta_L']:+.2f} -> {m['delit_lr_delta_L']:+.2f}    Lab {m['mean_lab_before']} -> {m['mean_lab_after']}    "
           f"high-frequency energy kept {m['high_frequency_energy_retention']}", font=font(19), fill=(200, 210, 220))
    photo = cv2.cvtColor(cv2.imread(f"{samples}/{c['file']}"), cv2.COLOR_BGR2RGB).astype(np.float32)
    a = (cv2.imread(f"{out}/cutouts/{k}_mask.png", 0).astype(np.float32) / 255)[..., None]
    inner = cv2.imread(f"{out}/cutouts/{k}_inner.png", 0) > 0
    tint = np.where(inner[..., None], np.array([255, 170, 0.0]), np.array([0, 230, 120.0]))
    ov = photo * (1 - 0.45 * a) + tint * 0.45 * a
    edge = cv2.morphologyEx((a[..., 0] > 0.5).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)) > 0
    ov[edge] = (255, 40, 40)
    for j, im in enumerate((photo, ov, over(f"{out}/cutouts/{k}_cutout.png", check), over(f"{out}/cutouts/{k}_delit_rgba.png", check))):
        sheet.paste(Image.fromarray(np.uint8(np.clip(im, 0, 255))).resize((W, H), Image.LANCZOS), (PAD + j * (W + PAD), y + LAB))
sheet.save(f"{out}/preprocess_sheet.png", optimize=True)
print("sheet", sheet.size)
