#!/usr/bin/env python3
"""Build unified Phase 3 Garment Comparison Sheet (Mode 1 · Mode 2 Back · Phase 2.5 Dynamic)."""
from __future__ import annotations

import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps


def load_font(size: int, bold: bool = False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def fit_tile(img_path: Path, tw: int, th: int, bg=(42, 42, 46)) -> Image.Image:
    im = Image.open(img_path).convert("RGB")
    im = ImageOps.contain(im, (tw, th), method=Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (tw, th), bg)
    canvas.paste(im, ((tw - im.width) // 2, (th - im.height) // 2))
    return canvas


def draw_panel(canvas, draw, x, y, w, h, img_path: Path, title: str, subtitle: str, f_t, f_s, bg=(42, 42, 46)):
    lh = 44
    draw.rectangle([x, y, x + w, y + h], fill=(26, 28, 34), outline=(74, 78, 88), width=1)
    tile = fit_tile(img_path, w - 4, h - lh - 4, bg=bg)
    canvas.paste(tile, (x + 2, y + lh + 2))
    draw.text((x + 10, y + 5), title, fill=(244, 246, 250), font=f_t)
    draw.text((x + 10, y + 25), subtitle, fill=(176, 184, 198), font=f_s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path(args.assets_dir)

    W = 3000
    pad = 24
    gap = 14
    header_h = 114
    sec_h = 34
    rh = 520
    dyn_h = 560
    footer_h = 36

    H = header_h + 3 * (sec_h + rh + gap) + (sec_h + dyn_h + gap) + (sec_h + dyn_h) + pad + footer_h
    canvas = Image.new("RGB", (W, H), (16, 18, 22))
    draw = ImageDraw.Draw(canvas)

    f_h1 = load_font(32, bold=True)
    f_h2 = load_font(18, bold=False)
    f_sec = load_font(20, bold=True)
    f_t = load_font(15, bold=True)
    f_s = load_font(12, bold=False)

    draw.rectangle([0, 0, W, header_h], fill=(22, 26, 36))
    draw.line([(0, header_h - 1), (W, header_h - 1)], fill=(80, 92, 120), width=2)
    draw.text((pad, 14), "garment-conversion-benchmark — Phase 3 Unified Comparison Sheet (Track A / B / C / D · Mode 1 vs 2 · Phase 2.5 Dynamics)", fill=(248, 250, 255), font=f_h1)
    draw.text((pad, 58), "Track C GNM Template (96/100 M2, 0GB) | Track B SwiftTailor (84/100 M2, 8.9GB) | Track A TRELLIS.2 1536 (79/100 M2, 43.4GB) | Track D SAM3D-Obj (75/100 M2, 21.9GB)", fill=(188, 200, 224), font=f_h2)
    draw.text((pad, 85), "Standardized /verify on H200 NVL · GNM Mannequin (37,105 verts, Apache 2.0) · ACES 2.0 (+0.75 EV) · FOV 40° · Neutral 5600K HDRI · All Clipping < 0.07%", fill=(148, 158, 178), font=f_s)

    y = header_h + 12
    uw = W - 2 * pad
    pw5 = (uw - gap * 4) // 5

    # Row 1: Blazer Front (Mode 1/2)
    draw.text((pad, y), "1. Structured Navy Wool Blazer (garment_top_blazer) — Front Comparison across All 4 Tracks", fill=(226, 234, 248), font=f_sec)
    y += sec_h
    for i, (fn, t, s) in enumerate([
        ("input_blazer_front.png", "Input: Blazer Front", "Wooden hanger removed by SAM 2"),
        ("track_a_blazer_m2_front.png", "Track A: TRELLIS.2 (1536)", "79/100 · 43.4GB (low_vram 27.1GB)"),
        ("track_b_blazer_m2_front.png", "Track B: SwiftTailor", "84/100 · 8.9GB · U-neck (no lapels)"),
        ("track_c_blazer_m2_front.png", "Track C: GNM Template", "96/100 · 0GB · crisp 3D notched lapels"),
        ("track_d_blazer_m2_front.png", "Track D: SAM 3D Objects", "75/100 · 21.9GB · 4.1s warm"),
    ]):
        draw_panel(canvas, draw, pad + i * (pw5 + gap), y, pw5, rh, root / fn, t, s, f_t, f_s)
    y += rh + gap

    # Row 2: Skirt Front (Mode 1/2)
    draw.text((pad, y), "2. Houndstooth Tweed Midi Skirt (garment_bottom_skirt) — Front Texture & Silhouette Comparison", fill=(226, 234, 248), font=f_sec)
    y += sec_h
    for i, (fn, t, s) in enumerate([
        ("input_skirt_front.png", "Input: Tweed Skirt Front", "Houndstooth weave + pencil shape"),
        ("track_a_skirt_m2_front.png", "Track A: TRELLIS.2 (1536)", "Wide A-line · houndstooth blurred"),
        ("track_b_skirt_m2_front.png", "Track B: SwiftTailor", "Strong sewn skirt · crisp tweed!"),
        ("track_c_skirt_m2_front.png", "Track C: GNM Template", "Crisp pencil + waistband + weave"),
        ("track_d_skirt_m2_front.png", "Track D: SAM 3D Objects", "Houndstooth lost (grey) · short hem"),
    ]):
        draw_panel(canvas, draw, pad + i * (pw5 + gap), y, pw5, rh, root / fn, t, s, f_t, f_s)
    y += rh + gap

    # Row 3: Wrinkled Shirt Front (Mode 1/2)
    draw.text((pad, y), "3. Wrinkled Cotton Shirt on Floor (garment_wrinkled_photo) — Indoor Lighting & Collar Comparison", fill=(226, 234, 248), font=f_sec)
    y += sec_h
    for i, (fn, t, s) in enumerate([
        ("input_shirt_front.png", "Input: Wrinkled Shirt", "Hardwood floor removed + de-lit"),
        ("track_a_shirt_m2_front.png", "Track A: TRELLIS.2 (1536)", "Collar present · ragged edges/fins"),
        ("track_b_shirt_m2_front.png", "Track B: SwiftTailor", "Round neckline (buttoned collar lost)"),
        ("track_c_shirt_m2_front.png", "Track C: GNM Template", "Crisp collar, placket, pocket, hem"),
        ("track_d_shirt_m2_front.png", "Track D: SAM 3D Objects", "Good collar shape · shoulder fold flap"),
    ]):
        draw_panel(canvas, draw, pad + i * (pw5 + gap), y, pw5, rh, root / fn, t, s, f_t, f_s)
    y += rh + gap

    # Row 4: Mode 1 vs Mode 2 Back (180°) Comparison (6 columns)
    draw.text((pad, y), "4. Mode 1 (Front-Only) vs Mode 2 (Front+Back) — Back 180° Detail Gain (Blazer Vent · Skirt Zipper/Slit · Shirt Yoke/Box Pleat)", fill=(226, 234, 248), font=f_sec)
    y += sec_h
    pw6 = (uw - gap * 5) // 6
    for i, (fn, t, s) in enumerate([
        ("track_c_blazer_m1_back.png", "Blazer · Mode 1 Back", "Track C · default seam · dE 1.39"),
        ("track_c_blazer_m2_back.png", "Blazer · Mode 2 Back", "Real center seam + vent · dE 1.76"),
        ("track_c_skirt_m1_back.png", "Skirt · Mode 1 Back", "Track C · no zipper · dE 1.83"),
        ("track_c_skirt_m2_back.png", "Skirt · Mode 2 Back", "Real concealed zip + slit · dE 2.33"),
        ("track_c_shirt_m1_back.png", "Shirt · Mode 1 Back", "Track C · plain synthetic · dE 1.88"),
        ("track_c_shirt_m2_back.png", "Shirt · Mode 2 Back", "Real yoke + box pleat · dE 2.04"),
    ]):
        draw_panel(canvas, draw, pad + i * (pw6 + gap), y, pw6, dyn_h, root / fn, t, s, f_t, f_s)
    y += dyn_h + gap

    # Row 5: Phase 2.5 Dynamics (Track C Skirt & Blazer/Shirt — RWT+SpringBone vs NVIDIA Warp GPU XPBD)
    draw.text((pad, y), "5. Phase 2.5 Overfit Air-Gap & 24-Frame Dynamic Motion — RWT+SpringBone (Realtime 60fps) vs NVIDIA Warp GPU XPBD (High-Realism Physics)", fill=(226, 234, 248), font=f_sec)
    y += sec_h
    pw3 = (uw - gap * 2) // 3
    for i, (fn, t, s) in enumerate([
        ("p25_c_blazer.png", "Track C Blazer — RWT (top) vs Warp XPBD (bottom)", "Ease 16.3mm · Clip 0.0% · RWT 1.73MB vs Warp 0.68GB / 7.4s"),
        ("p25_c_skirt.png", "Track C Skirt — RWT (top) vs Warp XPBD (bottom)", "RWT 173% stretch vs Warp 8.5% strain · Clip 0.032% · natural drape"),
        ("p25_c_shirt.png", "Track C Shirt — RWT (top) vs Warp XPBD (bottom)", "RWT armpit web vs Warp natural underarm folds · hem swing 44mm"),
    ]):
        draw_panel(canvas, draw, pad + i * (pw3 + gap), y, pw3, dyn_h, root / fn, t, s, f_t, f_s, bg=(22, 24, 28))

    draw.text((pad, H - footer_h + 8), "Generated by Orchestrator & Verifier (Neon) — garment-conversion-benchmark · 2026-12-29", fill=(135, 142, 158), font=f_s)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, quality=95)
    print(f"Saved {out} ({W}x{H})")


if __name__ == "__main__":
    main()
