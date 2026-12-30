#!/usr/bin/env python3
"""case2a_vs_case2b_sheet.png from the /verify pictures of both cases. Pillow only: gate2_sheet.py <dir with case2a_untucked and case2b_tucked_in>"""
import glob
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

G = sys.argv[1]
CASES = [("case2a_untucked", "Case 2A  untucked: body > trousers > tee"), ("case2b_tucked_in", "Case 2B  tucked in: body > tee > trousers")]
VIEWS = [("renders/front.png", "Cycles front"), ("renders/left45.png", "Cycles left45"), ("renders/back.png", "Cycles back"), ("renders/waistline_closeup.png", "Cycles waistline_closeup"),
         ("web_renders/r3f_front.png", "WebGL2 r3f_front"), ("web_renders/r3f_waistline.png", "WebGL2 r3f_waistline")]
fonts = glob.glob("/home/higgs/multi-layer-bench/envs/render/fonts/Ubuntu-R.ttf") + glob.glob("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
F = lambda s: ImageFont.truetype(fonts[0], s) if fonts else ImageFont.load_default(s)
H, HEAD, CAP, GAP = 900, 132, 34, 10
rows = []
for case, title in CASES:
    m = json.load(open(f"{G}/{case}/metrics.json"))
    p = m["inter_layer_penetration_pct"]["pairs"]["top_vs_bottom"]
    q = lambda k: f"{p['dense'][k]} / {p['web'][k]}"
    ease = {k: m["layers"][k]["airgap_ease_mm"] for k in ("top", "bottom")}
    text = [f"{title}", f"top_vs_bottom dense / web: {q('penetration_pct')} % masked, {q('penetration_pct_raw_unmasked')} % raw, intersecting triangles {q('intersecting_triangles')} (raw {q('intersecting_triangles_raw')}), over waistband rim {q('over_waistband_rim_pct')} %",
            f"skin penetration worst {m['body_garment_penetration_pct']['worst']} %    ease p50 mm: tee chest {ease['top']['chest_p50']}, waist {ease['top']['waist_p50']}, back {ease['top']['back_p50']};  trousers waistband {ease['bottom']['waistband_p50']}, hip {ease['bottom']['hip_p50']}, hem {ease['bottom']['hem_p50']}",
            f"GLB MB {m['layers']['top']['glb_size_mb']} + {m['layers']['bottom']['glb_size_mb']}    R3F {m['r3f_ms_per_frame']} ms/frame (median of 3)    tee albedo max {m['albedo_white_srgb_max']}, clipped white {m['rendered_clipped_white_pct']} %"]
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
s.save(os.path.join(G, "case2a_vs_case2b_sheet.png"), optimize=True)
print("sheet", s.size)
