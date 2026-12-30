#!/usr/bin/env python3
"""Labelled comparison sheets: work/../sheets/physics1_vs_physics2_{cycles,r3f}_strip.png.   sheets.py <outputs/phase25>"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

O = sys.argv[1]
os.makedirs(f"{O}/sheets", exist_ok=True)
font = lambda s: ImageFont.load_default(s)
ROWS = (("Physics 1: RWT + SpringBone", "rwt", "physics1_live"), ("Physics 2: Warp XPBD", "warp", "physics2_cache"))
TITLE = {"f00": "F00 start", "f04": "F04 arms 90°", "f10": "F10 walk", "f14": "F14 walk", "f18": "F18 twist +25°", "f22": "F22 twist -25°"}


def sheet(out, head, blocks, w):
    """blocks: list of (block title, [column names], path function)"""
    M, T, H, L = 16, 64, 34, 46
    first = Image.open(blocks[0][2](ROWS[0], blocks[0][1][0]))
    h = round(first.height * w / first.width)
    W = L + max(len(b[1]) for b in blocks) * (w + 6) + M
    S = Image.new("RGB", (W, T + sum(H + 2 * (h + 6) for _ in blocks) + M), (24, 24, 26))
    d, y = ImageDraw.Draw(S), T
    d.text((M, 16), head, fill=(240, 240, 240), font=font(24))
    for title, cols, path in blocks:
        for c, n in enumerate(cols):
            k, v = n.split("_")
            d.text((L + c * (w + 6) + 4, y + 6), f"{TITLE[k]}, {v}", fill=(220, 220, 220), font=font(19))
        y += H
        for r in ROWS:
            tag = Image.new("RGB", (h, L - 6), (24, 24, 26))
            ImageDraw.Draw(tag).text((h // 2, 18), r[0], fill=(255, 205, 120), font=font(22), anchor="mm")
            S.paste(tag.rotate(90, expand=True), (2, y))
            for c, n in enumerate(cols):
                S.paste(Image.open(path(r, n)).convert("RGB").resize((w, h), Image.LANCZOS), (L + c * (w + 6), y))
            y += h + 6
    S.save(out)
    print(out, S.size)


cyc = lambda r, n: f"{O}/renders/{r[1]}_{n}.png"
web = lambda r, n: f"{O}/work/web/{r[2]}/{n}.png"
sheet(f"{O}/sheets/physics1_vs_physics2_cycles_strip.png", "Cycles CUDA, ACES 2.0 +0.75 EV, 5600 K soft key, FOV 40°", [("front", ["f00_front", "f04_front", "f04_oblique", "f10_front", "f14_front", "f18_front", "f22_front"], cyc), ("back", ["f04_back", "f10_back", "f18_back"], cyc)], 440)
sheet(f"{O}/sheets/physics1_vs_physics2_r3f_strip.png", "React Three Fiber, headless Chrome, WebGL2 (Physics 1: springs solved live; Physics 2: int16 cache)", [("front", [f"f{k}_front" for k in ("04", "10", "18", "22")], web), ("back", [f"f{k}_back" for k in ("04", "10", "18", "22")], web)], 560)
ex = {}
for f in sorted(os.listdir(f"{O}/renders")):
    if f.endswith(".png"):
        p = np.asarray(Image.open(f"{O}/renders/{f}").convert("RGB"))
        ex[f[:-4]] = {"clipped_white_pct_of_image": round(100 * float((p.min(2) >= 250).mean()), 4), "brightest_pixel_min_rgb": int(p.min(2).max())}
json.dump(ex, open(f"{O}/work/exposure.json", "w"), indent=1)
print("clipped max", max(v["clipped_white_pct_of_image"] for v in ex.values()), "brightest", max(v["brightest_pixel_min_rgb"] for v in ex.values()))
