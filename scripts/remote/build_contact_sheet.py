#!/usr/bin/env python3
"""Build contact_sheet.png from metrics.json and renders/. Needs Pillow."""
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

ORDER = ["full_body", "upper_body", "face_closeup"]
ANGLES = ["front", "left45", "right45", "side"]
CELL_W, CELL_H, PAD, LABEL = 600, 800, 12, 34


def font(size, bold=False):
    path = f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf"
    return ImageFont.truetype(path, size) if os.path.exists(path) else ImageFont.load_default(size)


def main(out_dir):
    with open(os.path.join(out_dir, "metrics.json")) as f:
        m = json.load(f)
    rd = m["render"]
    shots = {(r["framing"], r["angle"]): r for r in rd["renders"]}
    rows = [[shots.get((f, a)) for a in ANGLES] for f in ORDER if any(k[0] == f for k in shots)]
    extra = [r for k, r in shots.items() if k[0] not in ORDER]
    rows += [(extra[i:i + 4] + [None] * 4)[:4] for i in range(0, len(extra), 4)]

    fmt = lambda x, u="": "n/a" if x is None else f"{x}{u}"
    lines = [f"/verify  {m['asset']}   mode={m['mode']}   {m['created_at']}",
             f"FOV {rd['fov_deg']:.0f}°   {rd['view_transform']} (exposure {rd['exposure_ev']:+.2f} EV)   "
             f"HDRI neutral_studio   {rd['cycles_backend']} {rd['samples']} spp, no denoise   Blender {rd['blender_version']}",
             f"verts {m['vertex_count']:,}   tris {m['poly_count']:,}   UV coverage {fmt(m['uv_coverage_pct'], '%')}   "
             f"UV out of bounds {fmt(m['uv_out_of_bounds_pct'], '%')}   peak VRAM {fmt(m['peak_vram_gb'], ' GB')}"]
    if m["mode"] == "full":
        lines.append(f"neck seam gap {fmt(m['neck_seam_gap_mm'], ' mm')}   neck ΔE2000 {fmt(m['neck_color_delta_e'])}")
    head = 30 + 40 * len(lines)
    sheet = Image.new("RGB", (PAD + 4 * (CELL_W + PAD), head + len(rows) * (CELL_H + LABEL + PAD) + PAD), (28, 28, 28))
    d = ImageDraw.Draw(sheet)
    for i, line in enumerate(lines):
        d.text((PAD + 4, 16 + 40 * i), line, font=font(28 if i == 0 else 23, i == 0), fill=(240, 240, 240))
    for y, row in enumerate(rows):
        for x, s in enumerate(row):
            if s is None:
                continue
            px, py = PAD + x * (CELL_W + PAD), head + y * (CELL_H + LABEL + PAD)
            d.text((px + 4, py + 5), f"{s['framing']} · {s['angle']} ({s['azimuth_deg']:+d}°) · {s['px_per_mm']} px/mm"
                   if s["framing"] in ORDER else f"{s['framing']} · {s['angle']}", font=font(19), fill=(225, 225, 225))
            with Image.open(os.path.join(out_dir, s["file"])) as im:
                im = im.convert("RGB")
                im.thumbnail((CELL_W, CELL_H), Image.LANCZOS)
                sheet.paste(im, (px + (CELL_W - im.width) // 2, py + LABEL + (CELL_H - im.height) // 2))
    sheet.save(os.path.join(out_dir, "contact_sheet.png"), optimize=True)
    print(f"[contact_sheet] {sheet.width}x{sheet.height}")


if __name__ == "__main__":
    main(sys.argv[1])
