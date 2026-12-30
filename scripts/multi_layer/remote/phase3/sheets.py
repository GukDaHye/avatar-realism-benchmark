#!/usr/bin/env python3
"""The two comparison sheets of Phase 3. envs/warp python (Pillow)."""
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

GB = os.environ["GB"]
O = f"{GB}/outputs/phase3"
FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"]
F = next((f for f in FONTS if os.path.exists(f)), None)
font = lambda s: ImageFont.truetype(F, s) if F else ImageFont.load_default(s)
A, B = "ARCH A  skinned GLBs + live spring bones", "ARCH B  Warp XPBD, int16 vertex caches"


def sheet(out, title, rows, foot, w=600, h=800, left=70):
    """rows: [(label, [(caption, path)])]"""
    n = max(len(r) for _, r in rows)
    S = Image.new("RGB", (left + n * w, 90 + len(rows) * (h + 44) + 26 * len(foot) + 20), (24, 24, 26))
    d = ImageDraw.Draw(S)
    d.text((left, 24), title, font=font(34), fill=(255, 255, 255))
    for i, (label, tiles) in enumerate(rows):
        y = 90 + i * (h + 44)
        t = Image.new("RGB", (h, left), (24, 24, 26))
        ImageDraw.Draw(t).text((10, 18), label, font=font(24), fill=(255, 214, 120) if label.startswith("ARCH A") else (140, 205, 255))
        S.paste(t.rotate(90, expand=True), (0, y))
        for k, (cap, p) in enumerate(tiles):
            im = Image.open(p).convert("RGB")
            S.paste(im.resize((w, h), Image.LANCZOS), (left + k * w, y))
            d.text((left + k * w + 10, y + h + 8), cap, font=font(22), fill=(230, 230, 230))
    for k, f in enumerate(foot):
        d.text((left, 96 + len(rows) * (h + 44) + 26 * k), f, font=font(20), fill=(170, 170, 170))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    S.save(out, optimize=True)
    print(out, S.size)


if "cycles" in sys.argv[1:] or len(sys.argv) == 1:
    i = json.load(open(f"{O}/cycles/render_info_ab.json"))
    f = [("F00 rest", "f00_front"), ("F04 arms 90 deg", "f04_front"), ("F04 armpit and sleeve", "f04_armpit"), ("F10 walk A", "f10_front"), ("F14 walk B", "f14_front"), ("F18 twist +25", "f18_front"), ("F22 twist -25", "f22_front")]
    b = [("F04 back", "f04_back"), ("F10 back", "f10_back"), ("F18 back", "f18_back")]
    t = lambda m, q, s="": [(f"{s}{c}", f"{O}/cycles/{m}_{n}.png") for c, n in q]
    sheet(f"{O}/sheets/arch_a_vs_arch_b_cycles_strip.png", "Arch A / Arch B, 24-frame motion, Case 3B (tucked tee, trousers, open blazer) - Cycles", [(A, t("a", f)), (B, t("b", f)), ("BACK VIEWS   left: Arch A, right: Arch B", t("a", b, "Arch A  ") + t("b", b, "Arch B  "))],
          [f"Cycles CUDA {i['samples']} samples, no denoise, ACES 2.0 {i['exposure_ev']:+.2f} EV, 5600 K studio HDRI, FOV {i['fov_deg']:g}. Simulation grid of the .blend garments, NOTHING masked: any poke through a layer would show."])
if "r3f" in sys.argv[1:] or len(sys.argv) == 1:
    r = json.load(open(f"{O}/web/r3f_dynamic.json"))["methods"]
    f = [("F04", "f04_front"), ("F10", "f10_front"), ("F18", "f18_front"), ("F22", "f22_front"), ("F04 back", "f04_back"), ("F04 armpit", "f04_armpit")]
    c = r["arch_a_live"]["triangles_drawn"]
    p = lambda m, q: [(k, f"{O}/web/{m}/{n}.png") for k, n in q]
    more = [(f"jacket OFF: tee {c['all_on']['top']} -> {c['jacket_off']['top']} triangles", "f10_jacket_off"), ("live swap: untucked tee", "f10_untucked")]
    foot = [f"{r['arch_a_live']['webgl_version']}, {r['arch_a_live']['renderer']}, three r{r['arch_a_live']['three_revision']}, 900 x 1200. Arch A: springs solved live, runtime occlusion mask ON (jacket hides tee and trouser triangles; OFF restores them).",
            f"ms/frame (median of 3 runs, whole scene): Arch A {r['arch_a_live']['scene']['ms_per_frame_median_of_runs']:.2f}, Arch B {r['arch_b_cache']['scene']['ms_per_frame_median_of_runs']:.2f}"]
    sheet(f"{O}/sheets/arch_a_vs_arch_b_r3f_strip.png", "Arch A / Arch B - real Chrome WebGL2, React Three Fiber", [(A, p("arch_a_live", f + more)), (B, p("arch_b_cache", f))], foot)
