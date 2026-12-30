#!/usr/bin/env python3
"""gate3_3layer_sheet.png from the /verify pictures of both cases. Pillow only: gate3_sheet.py <dir with gate3_3layer_untucked and gate3_3layer_tucked_in>"""
import glob
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

G = sys.argv[1]
CASES = [("gate3_3layer_untucked", "Case 3A  untucked: body > trousers > tee > open blazer"), ("gate3_3layer_tucked_in", "Case 3B  tucked in: body > tee > trousers > open blazer")]
VIEWS = [("renders/front.png", "Cycles front"), ("renders/left45.png", "Cycles left45"), ("renders/back.png", "Cycles back"), ("renders/waistline_closeup.png", "Cycles waistline_closeup"),
         ("renders/armpit_sleeve_overlap_closeup.png", "Cycles armpit_sleeve_overlap_closeup"), ("renders/open_jacket_lettering_closeup.png", "Cycles open_jacket_lettering_closeup"), ("web_renders/r3f_front.png", "WebGL2 r3f_front")]
fonts = glob.glob("/home/higgs/multi-layer-bench/envs/render/fonts/Ubuntu-R.ttf") + glob.glob("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
F = lambda s: ImageFont.truetype(fonts[0], s) if fonts else ImageFont.load_default(s)
H, HEAD, CAP, GAP = 860, 132, 34, 10
rows = []
for case, title in CASES:
    m = json.load(open(f"{G}/{case}/metrics.json"))
    X = m["inter_layer_penetration_pct"]["pairs"]
    q = lambda p, k: f"{X[p]['dense'][k]} / {X[p]['web'][k]}"
    pair = lambda p: f"{p} {q(p, 'penetration_pct')} % masked, {q(p, 'penetration_pct_raw_unmasked')} % raw, cuts {q(p, 'intersecting_triangles')} (raw {q(p, 'intersecting_triangles_raw')})"
    lay = m["layers"]
    text = [title, "dense / web:   " + "     ".join(pair(p) for p in ("top_vs_bottom", "top_vs_jacket", "bottom_vs_jacket")),
            f"skin penetration worst {m['body_garment_penetration_pct']['worst']} %     gap p50 mm: tee to blazer {X['top_vs_jacket']['dense']['gap_mm_p1_p50']}, trousers to blazer {X['bottom_vs_jacket']['dense']['gap_mm_p1_p50']} (p1, p50)     over waistband rim {q('top_vs_bottom', 'over_waistband_rim_pct')} %",
            f"GLB MB {' + '.join(str(lay[k]['glb_size_mb']) for k in lay)} ({', '.join(lay)})     triangles {' + '.join(str(lay[k]['web_poly_count']) for k in lay)}     R3F {m['r3f_ms_per_frame']} ms/frame (median of 3)     tee albedo max {m['albedo_white_srgb_max']}, clipped white {m['rendered_clipped_white_pct']} %"]
    ims = [Image.open(f"{G}/{case}/{v}").convert("RGB") for v, _ in VIEWS]
    ims = [i.resize((round(i.width * H / i.height), H), Image.LANCZOS) for i in ims]
    r = Image.new("RGB", (sum(i.width for i in ims) + GAP * (len(ims) + 1), HEAD + CAP + H + GAP), (28, 28, 28))
    d, x = ImageDraw.Draw(r), GAP
    for k, t in enumerate(text):
        d.text((GAP, 6 + (0 if not k else 36 + (k - 1) * 30)), t, font=F(28 if not k else 22), fill=(255, 255, 255) if not k else (215, 215, 215))
    for i, (_, t) in zip(ims, VIEWS):
        d.text((x, HEAD + 4), t, font=F(22), fill=(230, 230, 230))
        r.paste(i, (x, HEAD + CAP))
        x += i.width + GAP
    rows.append(r)
s = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)), (28, 28, 28))
y = 0
for r in rows:
    s.paste(r, (0, y))
    y += r.height
s.save(os.path.join(G, "gate3_3layer_sheet.png"), optimize=True)
print("sheet", s.size)
