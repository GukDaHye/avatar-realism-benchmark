#!/usr/bin/env python3
"""Build Phase 2 2x2 comparison sheet and Phase 3 unified master sheet (CPU-only Pillow)."""
import argparse
import os
from PIL import Image, ImageDraw, ImageFont


def load_font(size, bold=False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/home/higgs/garment-tee-bench/envs/render/fonts/DejaVuSans-Bold.ttf" if bold else "/home/higgs/garment-tee-bench/envs/render/fonts/DejaVuSans.ttf",
    ]
    for p in candidates:
        if os.path.isfile(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def fit_tile(path, w, h, bg=(26, 26, 28)):
    im = Image.open(path).convert("RGB")
    scale = min(w / im.width, h / im.height)
    nw, nh = max(1, int(round(im.width * scale))), max(1, int(round(im.height * scale)))
    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (w, h), bg)
    canvas.paste(im, ((w - nw) // 2, (h - nh) // 2))
    return canvas


def build_2x2_sheet(root, out_path):
    cols = [
        ("Front (0°)", "renders/front.png"),
        ("Back (180°)", "renders/back.png"),
        ("Left 45° / Side Seam", "renders/left45.png"),
        ("Lettering Close-up", "renders/lettering_closeup.png"),
        ("Air-Gap Close-up", "renders/waist_armpit_airgap_closeup.png"),
        ("WebGL2 R3F Front", "web_renders/r3f_front.png"),
    ]
    rows = [
        (
            "Track C × Mode 2 [WINNER · 94.7/100 PASS]",
            "GNM Overfit Template + Warp XPBD | Front+Back | Clip 0.0% | Seam ΔE 0.26 | Back Ink 0.0% | 1.60 MB Draco | 0.98 GB VRAM | R3F 4.02 ms",
            (46, 160, 67),
            os.path.join(root, "outputs/overfit_tee/track_c/mode2"),
        ),
        (
            "Track C × Mode 1 [RUNNER-UP · 93.3/100 PASS]",
            "GNM Overfit Template + Warp XPBD | Front-Only (Inferred Back) | Clip 0.0% | Seam ΔE 0.15 | Back Ink 0.0% | 1.59 MB Draco | 0.98 GB VRAM | R3F 4.07 ms",
            (56, 139, 253),
            os.path.join(root, "outputs/overfit_tee/track_c/mode1"),
        ),
        (
            "Track A × Mode 2 [PASS · 82.7/100]",
            "TRELLIS.2-4B 1024³ NC-Free + 2-Photo UV | Clip 0.0% | Seam ΔE 0.02 | Back Ink 0.0% | 2.63 MB Draco | 24.23 GB (9.47 GB low) | R3F 7.98 ms",
            (210, 153, 34),
            os.path.join(root, "outputs/overfit_tee/track_a/mode2"),
        ),
        (
            "Track A × Mode 1 [VISUAL VETO FAIL · 38/100]",
            "TRELLIS.2-4B 1024³ NC-Free Native Zero-Shot | Front lettering unreadable (IoU 0.03–0.07 across 5 seeds; 4/5 seeds hallucinate back marks)",
            (248, 81, 73),
            os.path.join(root, "outputs/overfit_tee/track_a/mode1"),
        ),
    ]

    tw, th = 420, 480
    pad = 14
    header_h = 110
    col_h = 44
    row_hdr = 64
    W = pad + len(cols) * (tw + pad)
    H = header_h + col_h + len(rows) * (row_hdr + th + pad) + pad

    img = Image.new("RGB", (W, H), (16, 17, 20))
    draw = ImageDraw.Draw(img)
    f_title = load_font(34, bold=True)
    f_sub = load_font(19)
    f_col = load_font(20, bold=True)
    f_row = load_font(24, bold=True)
    f_meta = load_font(17)

    draw.text((22, 16), "overfit-tee-benchmark — Phase 2 (Gate 2) 2×2 Matrix: Track C vs Track A × Mode 1 vs Mode 2", fill=(242, 245, 248), font=f_title)
    draw.text((22, 62), "Same GNM Mannequin · Cycles CUDA (ACES 2.0 +0.75 EV, 5600K soft-key HDRI, FOV 40°) + Real Headless Chrome WebGL2 R3F · Pure Commercial License Stack", fill=(175, 182, 192), font=f_sub)

    for ci, (cname, _) in enumerate(cols):
        x = pad + ci * (tw + pad)
        draw.rectangle([x, header_h, x + tw, header_h + col_h - 6], fill=(32, 35, 42))
        draw.text((x + 12, header_h + 8), cname, fill=(230, 234, 240), font=f_col)

    y = header_h + col_h
    for title, meta, badge_col, base_dir in rows:
        draw.rectangle([pad, y, W - pad, y + row_hdr - 6], fill=(26, 29, 36))
        draw.rectangle([pad, y, pad + 10, y + row_hdr - 6], fill=badge_col)
        draw.text((pad + 22, y + 6), title, fill=badge_col, font=f_row)
        draw.text((pad + 22, y + 36), meta, fill=(200, 206, 214), font=f_meta)
        y += row_hdr
        for ci, (_, rel) in enumerate(cols):
            x = pad + ci * (tw + pad)
            p = os.path.join(base_dir, rel)
            tile = fit_tile(p, tw, th, bg=(22, 24, 28))
            img.paste(tile, (x, y))
        y += th + pad

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img.save(out_path, optimize=True)
    print(f"Saved {out_path} ({img.size[0]}x{img.size[1]}, {os.path.getsize(out_path)/1e6:.2f} MB)")


def build_unified_sheet(root, sheet_2x2_path, out_path):
    W = 2620
    pad = 24
    bg = (14, 15, 18)
    f_h1 = load_font(38, bold=True)
    f_h2 = load_font(25, bold=True)
    f_sub = load_font(19)

    p_2x2 = Image.open(sheet_2x2_path).convert("RGB")
    p_dyn_cycles = Image.open(os.path.join(root, "outputs/overfit_tee/phase25/sheets/physics1_vs_physics2_cycles_strip.png")).convert("RGB")
    p_dyn_r3f = Image.open(os.path.join(root, "outputs/overfit_tee/phase25/sheets/physics1_vs_physics2_r3f_strip.png")).convert("RGB")
    p_standalone = Image.open(os.path.join(root, "deliverables/overfit_tee_web_share/standalone_web_preview_sheet.png")).convert("RGB")

    # Resize panels to fit W - 2*pad cleanly
    cw = W - 2 * pad
    def scale_w(im, target_w):
        h = int(round(im.height * (target_w / im.width)))
        return im.resize((target_w, h), Image.Resampling.LANCZOS)

    i_2x2 = scale_w(p_2x2, cw)
    half_w = (cw - pad) // 2
    i_dyn_c = scale_w(p_dyn_cycles, int(cw * 0.58))
    i_dyn_r = scale_w(p_dyn_r3f, cw - pad - i_dyn_c.width)
    dyn_h = max(i_dyn_c.height, i_dyn_r.height)
    i_stand = scale_w(p_standalone, cw)

    # Row 1: Input photos + Gate 1 cutouts (4 tiles)
    g1_tiles = [
        ("Input Front (880×1017)", os.path.join(root, "assets/samples/tee_lettering_front.jpg")),
        ("Input Back (785×950)", os.path.join(root, "assets/samples/tee_lettering_back.jpg")),
        ("Gate 1 Front De-lit 2K", os.path.join(root, "outputs/overfit_tee/gate1/cutouts/front_delit_2k.png")),
        ("Gate 1 Mode 1 Inferred Back", os.path.join(root, "outputs/overfit_tee/gate1/cutouts/mode1_inferred_back_2k.png")),
    ]
    g1_w = (cw - 3 * pad) // 4
    g1_h = 380

    H = 120 + 48 + g1_h + pad + 48 + i_2x2.height + pad + 48 + dyn_h + pad + 48 + i_stand.height + pad * 2
    canvas = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(canvas)

    draw.text((pad, 20), "overfit-tee-benchmark — Unified End-to-End Verification & Packaging Overview", fill=(245, 248, 250), font=f_h1)
    draw.text((pad, 72), "Winner: Track C × Mode 2 (94.7/100 static · 92.0/100 Warp XPBD · 87.5/100 MIT RWT+SpringBone) | Pure Commercial Stack (Zero NC/GPL) | Standalone Draco GLB 3.86 MB", fill=(165, 195, 225), font=f_sub)

    y = 120
    # Section 1
    draw.text((pad, y + 6), "1. Inputs & Gate 1 Preprocessing (SAM 2.1 Apache-2.0 · White-on-Bright Edge Refinement · De-lighting ΔL* ≤ 0.01 · 2K Cursive)", fill=(230, 235, 242), font=f_h2)
    y += 48
    for idx, (lbl, path) in enumerate(g1_tiles):
        x = pad + idx * (g1_w + pad)
        tile = fit_tile(path, g1_w, g1_h - 30, bg=(28, 30, 36))
        canvas.paste(tile, (x, y))
        draw.rectangle([x, y + g1_h - 30, x + g1_w, y + g1_h], fill=(24, 26, 32))
        draw.text((x + 10, y + g1_h - 26), lbl, fill=(215, 220, 228), font=f_sub)
    y += g1_h + pad

    # Section 2
    draw.text((pad, y + 6), "2. Phase 2 (Gate 2) 2×2 Matrix — Track C vs Track A × Mode 1 (Front-Only) vs Mode 2 (Front+Back)", fill=(230, 235, 242), font=f_h2)
    y += 48
    canvas.paste(i_2x2, (pad, y))
    y += i_2x2.height + pad

    # Section 3
    draw.text((pad, y + 6), "3. Phase 2.5 Dynamic 24-Frame Motion (90° Arm Abduction + Walk + ±25° Twist) — Physics 1 (MIT RWT+SpringBone) vs Physics 2 (NVIDIA Warp XPBD)", fill=(230, 235, 242), font=f_h2)
    y += 48
    canvas.paste(i_dyn_c, (pad, y))
    canvas.paste(i_dyn_r, (pad + i_dyn_c.width + pad, y))
    y += dyn_h + pad

    # Section 4
    draw.text((pad, y + 6), "4. Phase 3 Colleague Website Share Package — Standalone Draco GLB (3.86 MB, Centered 0,0,0, Shaded Interior) in Live Chrome <model-viewer>", fill=(230, 235, 242), font=f_h2)
    y += 48
    canvas.paste(i_stand, (pad, y))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    canvas.save(out_path, optimize=True)
    print(f"Saved {out_path} ({canvas.size[0]}x{canvas.size[1]}, {os.path.getsize(out_path)/1e6:.2f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    p2 = os.path.join(args.out_dir, "phase2_2x2_comparison_sheet.png")
    pu = os.path.join(args.out_dir, "unified_comparison_sheet.png")
    build_2x2_sheet(args.root, p2)
    build_unified_sheet(args.root, p2, pu)


if __name__ == "__main__":
    main()
