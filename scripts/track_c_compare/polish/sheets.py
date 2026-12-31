#!/usr/bin/env python3
"""The three sheets from staged pictures. Pillow, CPU.   sheets.py <stage>
stage: before/*.png, after/*.png (same cameras), package_metrics.json, comparison_old.png"""
import json
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

S = sys.argv[1]
W, M, PAD, BG, FG, DIM, HEAD, OLD, NEW = 2800, 40, 14, "#18181a", "#f4f4f4", "#b0b0b5", "#ffd479", "#ff9d6b", "#7fd6a0"
font = lambda n: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", n)
IN = W - 2 * M


def text(s, size, colour=FG, top=8, bottom=10):
    rows = s.split("\n")
    im = Image.new("RGB", (IN, top + bottom + int(size * 1.35) * len(rows)), BG)
    d = ImageDraw.Draw(im)
    for k, r in enumerate(rows):
        assert d.textlength(r, font(size)) <= IN, (d.textlength(r, font(size)), r)
        d.text((0, top + k * int(size * 1.35)), r, colour, font(size))
    return im


def tile(which, name, w):
    """The whole page; shots.py has hidden the button bar."""
    im = Image.open(f"{S}/{which}/{name}.png").convert("RGB")
    n = im.width
    assert im.size == (n, n), im.size
    return im.resize((w, w), Image.LANCZOS)


def row(cells, size=26):
    """cells: [(caption, colour, image)]"""
    w = cells[0][2].width
    im = Image.new("RGB", (IN, w + size + 24), BG)
    d = ImageDraw.Draw(im)
    for k, (cap, col, t) in enumerate(cells):
        x = k * (w + PAD)
        assert d.textlength(cap, font(size)) <= w, cap
        d.text((x, 4), cap, col, font(size))
        im.paste(t, (x, size + 14))
    return im


def pairs(items, per=2):
    w, out = (IN - (2 * per - 1) * PAD) // (2 * per), []
    for i in range(0, len(items), per):
        cells = []
        for name, cap in items[i:i + per]:
            cells += [(f"BEFORE  {cap}", OLD, tile("before", name, w)), ("AFTER", NEW, tile("after", name, w))]
        out.append(row(cells))
    return out


def stack(parts, path):
    im = Image.new("RGB", (W, sum(p.height for p in parts) + 2 * M), BG)
    y = M
    for p in parts:
        im.paste(p, (M if p.width < W else 0, y))
        y += p.height
    im.save(path, optimize=True)
    print(path.split("/")[-1], im.size)


D = json.load(open(f"{S}/package_metrics.json"))
G = D["models"]
T, A, O = (G[k] for k in ("track_c_tee_standalone.glb", "track_a_tee_standalone_baseline.glb", "track_c_3layer_standalone.glb"))
L = D["lighting"]
common = f"Real headless Chrome, WebGL2, {D['page']['renderer'].split(',')[1].strip()}, <model-viewer> 4.4.0. Measurements only, no verdict."

stack([text("Track C before and after the texture, fold and light polish", 50)]
      + [text("Same page, same cameras (angle, distance, target, field of view), 900 px viewport at 2x. BEFORE: built-in neutral light, exposure 0.95. AFTER: studio_raking.hdr, exposure 0.92.\n" + common, 24, DIM)]
      + [text("Single white tee", 38, HEAD, 26)] + pairs([("tee_left45", "Left 45°"), ("tee_back", "Back 180°"), ("tee_lettering", "Lettering close-up"), ("tee_macro_lettering", "Lettering and knit, macro"), ("tee_weave_script", "Knit and script, 6 cm wide"), ("tee_weave_back", "Knit on the back, 6 cm wide")])
      + [text("Three-layer outfit", 38, HEAD, 26)] + pairs([("outfit_front", "Front 0°"), ("outfit_left45", "Left 45°"), ("outfit_back", "Back 180°"), ("outfit_macro_lapel", "Lapel and waist, macro"), ("outfit_macro_welt", "Lapel and chest welt, macro"), ("outfit_macro_sleeve", "Hip pocket, macro"), ("outfit_macro_pleats", "Pleats, macro"), ("outfit_weave_trousers", "Trouser twill, 7 cm wide"), ("outfit_weave_lapel", "Lapel twill, 11 cm wide"), ("outfit_weave_waist", "Pleat beside the front, 10 cm wide")]), f"{S}/before_vs_after_texture_wrinkle.png")


def facts(g):
    pen = [v for k, v in g.get("penetration", {}).items() if k.startswith("shipped")]
    p = f"penetration max {max(v.get('clipping_pct', v.get('penetration_pct', 0)) for v in pen):.2f} %, " if pen else ""
    return f"{g['size_mb']:.2f} MB, Draco {g['draco_primitives']}, {g['triangles']:,} triangles, {p}white albedo max {g['albedo_white_srgb_max']}, clipped white {max(g['rendered_clipped_white_pct'].values()):.1f} %"


four = (IN - 3 * PAD) // 4
live = []
for key, title, col, g in (("tee", "Track C single tee", "#8cc8ff", T), ("trackA", "Track A Mode 2 baseline (file unchanged)", "#ff9d6b", A), ("outfit", "Track C three-layer outfit", "#8cc8ff", O)):
    live += [text(f"{title}:  {facts(g)}", 27, col, 22, 4), row([(c, FG, tile("after", f"{key}_{v}", four)) for v, c in (("front", "Front 0°"), ("left45", "Left 45°"), ("back", "Back 180°"), ("lettering", "Lettering close-up"))])]
note = text(f"index.html with studio_raking.hdr ({L['bytes'] / 1000:.0f} kB, fill / key {L['fill_over_key']:.2f}), ACES, exposure {L['exposure']}, shadow {L['shadow-intensity']}. Cameras: tees 1.75 m, close-up 1.05 m; outfit 3.2 m, close-up 1.15 m; field of view 30°.\n"
            f"All outside hosts blocked: {D['external_requests']} external requests, {D['console_errors']} console errors. " + common, 24, DIM)
rep = {m["name"]: m["normalTexture"]["repeat"][0] for g in (T, O) for m in g["materials"] if m["normalTexture"]}
macro = [text("Tight close-ups: weave and occlusion", 38, HEAD, 26), text(f"512 px tiles repeated with KHR_texture_transform per metre of cloth: jersey {rep['tee_jersey']:.0f}, trouser twill {rep['trousers_twill']:.0f}, blazer twill {rep['blazer_twill']:.0f}. Base colour and 2K occlusion are not repeated.", 24, DIM)]
macro += [row([(c, FG, tile("after", v, four)) for v, c in r]) for r in ((("tee_macro_lettering", "Knit through the script"), ("tee_macro_back", "Back folds"), ("outfit_macro_welt", "Lapel and chest welt"), ("outfit_macro_lapel", "Lapel, blouse and waistband")),
                                                                           (("outfit_macro_sleeve", "Jetted pocket flap"), ("outfit_macro_pocket", "Pleats beside the front edge"), ("outfit_macro_pleats", "Pleats into the leg crease"), ("outfit_macro_twill", "Trouser twill")),
    (("tee_weave_script", "Knit through the script, 6 cm wide"), ("tee_weave_back", "Knit on the back, 6 cm wide"), ("outfit_weave_trousers", "Trouser twill, 7 cm wide"), ("outfit_weave_lapel", "Lapel twill, 11 cm wide")))]
stack([text("Track C and Track A as standalone web models", 50)] + live + [note] + macro, f"{S}/standalone_compare_sheet.png")

# --- master sheet: sections 1 to 3 stay as they are, section 4 is new
old = Image.open(f"{S}/comparison_old.png").convert("RGB")
a = np.asarray(old).astype(int)
gold = np.flatnonzero(((abs(a[:, :1400] - [255, 212, 121]).max(2) < 24).sum(1)) > 3)
starts = gold[np.r_[True, np.diff(gold) > 40]]
print("section headings at", starts.tolist())
assert len(starts) == 4 and old.width == W
stack([old.crop((0, M, W, int(starts[3]) - 30))] + [text("4  Live <model-viewer> page after the polish: Track C tee, Track A Mode 2 baseline, Track C three layers", 34, HEAD, 26)] + live + [note] + macro, f"{S}/comparison_sheet.png")
