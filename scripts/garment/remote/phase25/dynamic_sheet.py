#!/usr/bin/env python3
"""Dynamic contact sheets: top row RWT + SpringBone, bottom row Warp XPBD (render-python; render under gpu_lock_h200.sh).

  dynamic_sheet.py render --garment c_blazer [--samples 160]     ten Cycles shots -> outputs/phase25/renders/<garment>/
  dynamic_sheet.py build  --garment c_blazer                     sheet with the numbers of phase25_metrics.json
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GB = "/home/higgs/garment-bench"
W, H = 660, 860
METHODS = (("rwt", "rwt_springbone", "METHOD 1  RWT + SpringBone"), ("warp", "warp_xpbd", "METHOD 2  NVIDIA Warp XPBD"))
TITLES = ["F00  Rest A-pose", "F06  Arm raise +45°", "F15  Walk, left stride", "F21  Walk, right stride", "F15  Side / hem close-up"]


def views(g):
    skirt = g.endswith("skirt")
    return [("f00", 0, 0, [0, 0, 0.86], 1.86), ("f06", 6, 0, [0, 0, 0.86], 2.36), ("f15", 15, 35, [0, 0, 0.82], 2.02), ("f21", 21, 35, [0, 0, 0.82], 2.02),
            ("f15_closeup", 15, 80, [0, 0, 0.55] if skirt else [0, 0, 0.98], 0.92 if skirt else 0.80)]


def render(g, spp):
    from extract_garments import source_blend
    d = os.path.abspath(f"outputs/phase25/renders/{g}")
    os.makedirs(d, exist_ok=True)
    shots = [dict(garment=os.path.abspath(source_blend(g[0], g[2:])), cache=os.path.abspath(f"outputs/phase25/work/{g}/{m}_display.npy"), frame=k, az=az, target=t, span=s, size=[W, H], out=f"{d}/{m}_{n}.png")
             for m, _, _ in METHODS for n, k, az, t, s in views(g)]
    with open(f"{d}/jobs.json", "w") as f:
        json.dump(dict(body=os.path.abspath("outputs/phase25/work/body_motion_24f.npz"), hdri=os.path.abspath("tmp/neutral_studio.exr"), samples=spp, shots=shots), f)
    subprocess.run([sys.executable, f"{HERE}/render_frames.py", "--jobs", f"{d}/jobs.json"], check=True)


def build(g):
    from PIL import Image, ImageDraw
    sys.path.insert(0, os.path.join(HERE, ".."))
    from render_garment_verify import font
    with open("outputs/phase25/phase25_metrics.json") as f:
        G = json.load(f)["garments"][f"track_{g}"]
    P, BAR, TOP = 10, 62, 84
    im = Image.new("RGB", (5 * W + 6 * P, TOP + 2 * (H + BAR + P)), (24, 24, 26))
    dr = ImageDraw.Draw(im)
    dr.text((P + 4, 12), f"Phase 2.5  Track {g[0].upper()}  {g[2:]}  Mode 2 (front + back)", font=font(32, True), fill=(255, 255, 255))
    dr.text((P + 4, 52), "24 frames at 24 fps on the GNM body.  Clipping: share of the complete skin (no body mask) under the cloth.  Cycles CUDA, ACES 2.0 +0.75 EV, neutral HDRI, FOV 40°.", font=font(20), fill=(190, 190, 190))
    for r, (m, key, title) in enumerate(METHODS):
        q = G[key]
        y = TOP + r * (H + BAR + P)
        dr.rectangle((0, y, im.width, y + BAR - 4), fill=(44, 52, 66) if r == 0 else (62, 50, 40))
        dr.text((P + 4, y + 4), title, font=font(23, True), fill=(255, 255, 255))
        t = f"bake {q['h200_warm_sec']:.1f} s (CPU)" if m == "rwt" else f"24 frames {q['h200_warm_sec']:.1f} s warm ({q['ms_per_frame']:.0f} ms/frame), cold {q['h200_cold_sec']:.1f} s"
        w = f"{q['bone_count']} bones, GLB {q['glb_size_mb']:.2f} MB" if m == "rwt" else f"vertex cache {q['vertex_cache_24f_mb']:.2f} MB (int16 {q['vertex_cache_24f_int16_mb']:.2f}), morph GLB {q['glb_size_mb']:.2f} MB"
        dr.text((P + 4, y + 32), f"air gap anchor {q['air_gap_anchor_median_mm']:.1f} / ease p50 {q['air_gap_ease_median_mm']:.1f} / p75 {q['air_gap_ease_p75_mm']:.1f} mm   |   clipping mean {q['dynamic_clipping_pct_mean']:.3f} % peak {q['dynamic_clipping_pct_peak']:.3f} %"
                f"   |   hem swing {q['hem_swing_amplitude_mm']:.0f} mm   |   H200 {t}   |   peak VRAM {q['peak_vram_gb']:.2f} GB   |   R3F {w}", font=font(20), fill=(235, 235, 235))
        for i, (n, *_) in enumerate(views(g)):
            x = P + i * (W + P)
            c = Image.open(f"outputs/phase25/renders/{g}/{m}_{n}.png").convert("RGB")
            d2 = ImageDraw.Draw(c)
            d2.rectangle((0, 0, 330, 34), fill=(24, 24, 26))
            d2.text((8, 5), TITLES[i], font=font(20, True), fill=(255, 255, 255))
            im.paste(c, (x, y + BAR))
    out = f"outputs/phase25/sheets/track_{g}_dynamic_sheet.png"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    im.save(out, optimize=True)
    print(out, im.size)


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["render", "build"])
    ap.add_argument("--garment", required=True)
    ap.add_argument("--samples", type=int, default=160)
    a = ap.parse_args()
    render(a.garment, a.samples) if a.step == "render" else build(a.garment)
