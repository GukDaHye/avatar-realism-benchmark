#!/usr/bin/env python3
"""multi_layer_web_preview_sheet.png and unified_multi_layer_sheet.png from a staged folder. CPU only, envs/render python (Pillow). Called by sheets.sh.  sheets.py <stage>"""
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

S = sys.argv[1]
W, PAD, BG, FG, DIM, HEAD = 4000, 12, "#18181a", "#f4f4f4", "#a8a8ac", "#ffd479"
font = lambda n: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", n)
at = lambda *p: os.path.join(S, *p)


def load(path, back="#d9d9d9"):
    im = Image.open(path)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        b = Image.new("RGBA", im.size, back)
        b.alpha_composite(im)
        im = b
    return im.convert("RGB")


def line(tiles, size=30):
    """Pictures of one height that fill the width, each with a caption below."""
    room = W - PAD * (len(tiles) - 1)
    h = int(room / sum(i.width / i.height for i, _ in tiles))
    out, x = Image.new("RGB", (W, h + size + 26), BG), 0
    d = ImageDraw.Draw(out)
    for i, t in tiles:
        w = round(h * i.width / i.height)
        out.paste(i.resize((w, h), Image.LANCZOS), (x, 0))
        assert d.textlength(t, font(size)) <= w, f"caption too long: {t}"
        d.text((x + 4, h + 8), t, FG, font(size))
        x += w + PAD
    return out


def text(s, size, colour=FG, top=10, bottom=14):
    rows = s.split("\n")
    im = Image.new("RGB", (W, top + bottom + int(size * 1.35) * len(rows)), BG)
    d = ImageDraw.Draw(im)
    for k, r in enumerate(rows):
        assert d.textlength(r, font(size)) <= W, r
        d.text((4, top + k * int(size * 1.35)), r, colour, font(size))
    return im


def stack(parts, path, margin=50):
    im = Image.new("RGB", (W + 2 * margin, sum(p.height for p in parts) + 2 * margin), BG)
    y = margin
    for p in parts:
        im.paste(p, (margin, y))
        y += p.height
    im.save(path, optimize=True)
    print(path, im.size, round(os.path.getsize(path) / 1e6, 1), "MB")


def fit(im):
    return im.resize((W, round(im.height * W / im.width)), Image.LANCZOS)


M = json.load(open(at("package_metrics.json")))
st, tm, F = M["interaction"]["states"], M["timing"], M["files"]
n = lambda s, k: f"{next(l['drawn'] for l in st[s]['drawn'] if l['name'] == k):,}"
shot = lambda k: load(at("shots", k + ".png"))
c = F["outfit_3layer_combined.glb"]
preview = [
    line([(shot("tucked_front"), f"1  Jacket ON, tucked in: tee {n('start', 'top')} tri"), (shot("tucked_walk"), "Same outfit, clip frame 10"), (shot("jacket_off_front"), f"2  Jacket OFF: tee {n('jacket_off', 'top')} tri"),
          (shot("untucked_front"), "3  Live swap: untucked, jacket ON"), (shot("untucked_jacket_off"), "Untucked, jacket OFF")]),
    line([(shot("combined_front"), "4  Combined file, front"), (shot("combined_right45"), "Combined file, 45°"), (shot("combined_back"), "Combined file, back"), (shot("combined_left45"), "Combined file, -45°"), (shot("combined_above"), "Combined file, 45° from above")]),
    text(f"Real headless Chrome, {M['browser']['webgl_version']}, {M['browser']['renderer']}. Unmodified package, real button clicks, all outside hosts blocked: {M['offline']['external_requests']} external requests, {M['console']['errors']} console errors.\n"
         f"Median ms: first picture {tm['first_picture_ms']['median']}, jacket off {tm['jacket_off_ms']['median']} / on {tm['jacket_on_ms']['median']}, untucked first load {tm['swap_first_load_ms']['median']}, swap when loaded {tm['swap_loaded_ms']['median']}, combined file load {tm['combined_load_ms']['median']} (local server).\n"
         f"outfit_3layer_combined.glb: {c['size_mb']} MB Draco, {c['triangles']:,} triangles, bounding-box centre {c['bbox_center_offset_mm']} mm from the origin, no body.", 27, DIM)]
stack([text("Three-layer web package in real Chrome WebGL2 (React Three Fiber)", 52)] + preview, at("multi_layer_web_preview_sheet.png"))

photo = {"top": ("tee_lettering_{}.jpg", "Tee"), "bottom": ("bottom_{}.png", "Trousers"), "jacket": ("jacket_{}.png", "Jacket")}


def box(im, ratio=6 / 7):                              # common frame, so that all tiles of a line have one size
    w, h = max(im.width, round(im.height * ratio)), max(im.height, round(im.width / ratio))
    b = Image.new("RGB", (w, h), im.getpixel((3, 3)))
    b.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
    return b


def renders(case, names):
    return [(load(at(case, k + ".png")), t) for k, t in names]


mask, jacket = Image.open(at("cutouts", "jacket_front_opening_mask.png")).convert("L"), load(at("photos", "jacket_front.png"))
over = Image.composite(Image.blend(jacket, Image.new("RGB", jacket.size, "#ff2fb0"), 0.6), jacket, mask)
V2 = [("front", "front"), ("back", "back"), ("waistline_closeup", "waistline")]
V3 = [("front", "front"), ("left45", "left 45°"), ("back", "back"), ("waistline_closeup", "waistline"), ("armpit_sleeve_overlap_closeup", "armpit and sleeve overlap"), ("open_jacket_lettering_closeup", "lettering in the open front")]
named = lambda case, V: [(k, f"{case} {t}") for k, t in V]
head = lambda s: text(s, 50, HEAD, 46, 18)
stack([
    text("Multi-layer benchmark: tee, trousers and open blazer from photos to a web outfit", 68, bottom=0),
    head("1  Gate 1: photos, SAM 2.1 cutouts, open-jacket mask"),
    line([(box(load(at("photos", f.format(s)))), f"{t} {s}, photo") for f, t in photo.values() for s in ("front", "back")] + [(box(mask.convert("RGB")), "Jacket opening mask")]),
    line([(load(at("cutouts", f"{k}_{s}_cutout_rgba.png")), f"{t} {s}, cutout") for k, (_, t) in photo.items() for s in ("front", "back")] + [(box(over), "Mask on the photo")]),
    head("2  Gate 2: two layers, untucked (2A) and tucked in (2B), Cycles"),
    line(renders("case2a_untucked", named("2A", V2)) + renders("case2b_tucked_in", named("2B", V2))),
    head("3  Gate 3: three layers, untucked (3A) and tucked in (3B), Cycles"),
    line(renders("gate3_3layer_untucked", named("3A", V3))), line(renders("gate3_3layer_tucked_in", named("3B", V3))),
    head("4  Phase 3: 24-frame motion, Arch A (skinned, live springs) and Arch B (Warp vertex cache)"),
    fit(load(at("sheets", "arch_a_vs_arch_b_cycles_strip.png"))), fit(load(at("sheets", "arch_a_vs_arch_b_r3f_strip.png"))),
    head("5  Phase 4: web package, live mix and match and the combined file")] + preview, at("unified_multi_layer_sheet.png"))
