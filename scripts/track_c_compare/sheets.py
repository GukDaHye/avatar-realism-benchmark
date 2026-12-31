#!/usr/bin/env python3
"""standalone_compare_sheet.png and comparison_sheet.png from a staged folder. CPU only, Pillow.  sheets.py <stage>"""
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

S = sys.argv[1]
W, LAB, PAD, BG, FG, DIM, HEAD = 4600, 520, 12, "#18181a", "#f4f4f4", "#b0b0b5", "#ffd479"
COL = {"a": "#ff9d6b", "c": "#8cc8ff"}
font = lambda n: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", n)
at = lambda *p: os.path.join(S, *p)
load = lambda *p: Image.open(at(*p)).convert("RGB")


def text(s, size, colour=FG, top=10, bottom=14, width=W):
    rows = s.split("\n")
    im = Image.new("RGB", (width, top + bottom + int(size * 1.35) * len(rows)), BG)
    d = ImageDraw.Draw(im)
    for k, r in enumerate(rows):
        assert d.textlength(r, font(size)) <= width - 4, r
        d.text((4, top + k * int(size * 1.35)), r, colour, font(size))
    return im


def widths(ratios):
    h = int((W - LAB - PAD * len(ratios)) / sum(ratios))
    return h, [int(h * r) for r in ratios]


def header(names, ratios, size=32):
    im, x = Image.new("RGB", (W, size + 26), BG), LAB + PAD
    d = ImageDraw.Draw(im)
    for n, w in zip(names, widths(ratios)[1]):
        assert d.textlength(n, font(size)) <= w, n
        d.text((x, 8), n, FG, font(size))
        x += w + PAD
    return im


def row(title, notes, colour, tiles, ratios):
    h, ws = widths(ratios)
    im = Image.new("RGB", (W, h + PAD), BG)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 8, h), colour)
    y = 20
    for lines, size, c in ((title, 38, colour), (notes, 26, DIM)):
        for r in lines:
            assert d.textlength(r, font(size)) <= LAB - 30, r
            d.text((26, y), r, c, font(size))
            y += int(size * 1.4)
        y += 14
    assert y <= h, title
    x = LAB + PAD
    for t, w in zip(tiles, ws):
        assert abs(t.width / t.height - w / h) < 0.01, (title, t.size)
        im.paste(t.resize((w, h), Image.LANCZOS), (x, 0))
        x += w + PAD
    return im


def stack(parts, path, margin=50):
    im = Image.new("RGB", (W + 2 * margin, sum(p.height for p in parts) + 2 * margin), BG)
    y = margin
    for p in parts:
        im.paste(p, (margin, y))
        y += p.height
    im.save(path, optimize=True)
    print(os.path.basename(path), im.size, round(os.path.getsize(path) / 1e6, 1), "MB")


def fit(im, w=W):
    return im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)


# --- live model-viewer pictures
M = json.load(open(at("package_metrics.json")))
G, pg = M["models"], M["page"]
rows = [("track_c_tee_standalone.glb", ["Track C", "Single tee"], "c"), ("track_a_tee_standalone_baseline.glb", ["Track A", "Mode 2 baseline"], "a"), ("track_c_3layer_standalone.glb", ["Track C", "3-layer outfit"], "c")]
live = [header(["Front 0°", "Left 45°", "Back 180°", "Lettering close-up"], [1] * 4)]
for i, (f, title, c) in enumerate(rows):
    g = G[f]
    ms = pg["switch_again_ms"][f]["median"]
    live.append(row(title, [f"{g['size_mb']:.2f} MB, Draco {g['draco_primitives']}", f"{g['triangles']:,} triangles", f"Box centre {g['bbox_center_offset_mm']:.3f} mm off origin", f"Tee colour max sRGB {g['albedo_white_srgb_max']}", f"Clipped white {max(g['rendered_clipped_white_pct'].values()):.1f} %", f"Switch {ms:.0f} ms once loaded",
                            "", "Camera " + ("3.2 m, close-up 1.15 m" if i == 2 else "1.75 m, close-up 1.05 m")] + (["(same for both tees)"] if i < 2 else []), COL[c], [load("shots", f"{i}_{v}.png") for v in ("front", "left45", "back", "lettering")], [1] * 4))
live.append(text(f"index.html in real headless Chrome, WebGL2, {pg['renderer']}. <model-viewer> 4.4.0, ACES, exposure 0.95, field of view 30°. First model after {pg['first_model_ms']['median']:.0f} ms (local server).\n"
                 f"All outside hosts blocked: {M['external_requests']} external requests, {M['console_errors']} console errors. The Track A shape and textures are the frozen ones; only its position was moved to the origin. Measurements only, no verdict.", 28, DIM))
stack([text("Track C and Track A as standalone web models", 56)] + live, at("standalone_compare_sheet.png"))

# --- master sheet
R7 = [0.8, 0.8, 0.8, 0.8, 1, 1, 0.8]
V7 = ["renders/front", "renders/left45", "renders/right45", "renders/back", "renders/lettering_closeup", "renders/waist_armpit_airgap_closeup", "web_renders/r3f_front"]
one = [header(["Front 0°", "Left 45°", "Right 45°", "Back 180°", "Lettering close-up", "Air-gap close-up", "WebGL2 R3F front"], R7)]
for t, m, score, how in (("a", 1, ["Visual Veto 38/100"], "front photo only"), ("a", 2, ["82.7/100"], "front and back photo"), ("c", 1, ["93.3/100"], "front photo only"), ("c", 2, ["94.7/100 WINNER"], "front and back photo")):
    d = json.load(open(at(f"track_{t}", f"mode{m}", "metrics.json")))
    assert d["render"]["hdri"]["pixel_sha256"].startswith("e2fba469")
    one.append(row([f"Track {t.upper()} Mode {m}"] + score, [how, "Baseline, untouched" if t == "a" else "Pattern + Warp XPBD", f"Penetration {max(d['clipping_pct_dense'], d['clipping_pct_web']):.1f} %", f"Side seam dE2000 {d['side_seam_delta_e']}", f"Web GLB {d['glb_size_mb']:.2f} MB, {d['web_poly_count']:,} tri", f"Peak VRAM {d['peak_vram_own_gb']:.2f} GB", f"Clipped white {d['rendered_clipped_white_pct']:.1f} %"],
                   COL[t], [load(f"track_{t}", f"mode{m}", v + ".png") for v in V7], R7))
head = lambda s, n="": [text(s, 54, HEAD, 60, 4 if n else 18)] + ([text(n, 30, DIM, 4, 18)] if n else [])
p1, p2 = load("strips", "tee_cycles.png"), load("strips", "tee_r3f.png")
h = int((W - 40) / (p1.width / p1.height + p2.width / p2.height))
pair = Image.new("RGB", (W, h), BG)
w1 = round(h * p1.width / p1.height)
pair.paste(p1.resize((w1, h), Image.LANCZOS), (0, 0))
pair.paste(p2.resize((W - 40 - w1, h), Image.LANCZOS), (w1 + 40, 0))
sub = lambda s: text(s, 36, FG, 22, 12)
stack([text("Track A (frozen baseline) and Track C on the same mannequin", 72, bottom=0)]
      + head("1  Single tee, one to one", "Same cameras and light for all four rows: Cycles, ACES 2.0 +0.75 EV, 5600K studio HDRI, FOV 40°. Last column: Chrome WebGL2, React Three Fiber. Scores: Orchestrator, overfit-tee benchmark.") + one
      + head("2  Track C three-layer extension: untucked (3A) and tucked in (3B), Cycles and R3F", "Track A: N/A — single unlayered voxel mesh") + [fit(load("strips", "ml_gate3.png"))]
      + head("3  24-frame motion: arms 90°, walk, ±25° twist", "Track A: N/A — the baseline has a static standing pose only") + [sub("Track C single tee: Cycles (left), Chrome R3F (right)"), pair, sub("Track C three layers: Cycles"), fit(load("strips", "ml_cycles.png")), sub("Track C three layers: Chrome R3F"), fit(load("strips", "ml_r3f.png"))]
      + head("4  Live <model-viewer> page: Track C tee, Track A Mode 2 baseline, Track C three layers") + live, at("comparison_sheet.png"))
