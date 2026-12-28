#!/usr/bin/env python3
"""Build unified Phase 3 final comparison sheet (Track A vs Track B + Gate 1 + Distortion)."""
from __future__ import annotations

import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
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
    x = (tw - im.width) // 2
    y = (th - im.height) // 2
    canvas.paste(im, (x, y))
    return canvas


def draw_panel(canvas: Image.Image, draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int,
               img_path: Path, title: str, subtitle: str, font_t, font_s, bg=(42, 42, 46)) -> None:
    label_h = 46
    draw.rectangle([x, y, x + w, y + h], fill=(28, 28, 32), outline=(72, 72, 80), width=1)
    tile = fit_tile(img_path, w - 4, h - label_h - 4, bg=bg)
    canvas.paste(tile, (x + 2, y + label_h + 2))
    draw.text((x + 10, y + 6), title, fill=(242, 244, 248), font=font_t)
    draw.text((x + 10, y + 26), subtitle, fill=(175, 182, 195), font=font_s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path(args.assets_dir)

    W = 2800
    pad = 24
    gap = 16
    header_h = 112
    sec_h = 34
    row1_h = 620
    row2_h = 540
    row3_h = 520
    row4_h = 500
    footer_h = 36

    H = (
        header_h
        + sec_h + row1_h + gap
        + sec_h + row2_h + gap
        + sec_h + row3_h + gap
        + sec_h + row4_h
        + pad + footer_h
    )

    canvas = Image.new("RGB", (W, H), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)

    f_h1 = load_font(32, bold=True)
    f_h2 = load_font(18, bold=False)
    f_sec = load_font(20, bold=True)
    f_t = load_font(16, bold=True)
    f_s = load_font(13, bold=False)

    # Header banner
    draw.rectangle([0, 0, W, header_h], fill=(24, 26, 34))
    draw.line([(0, header_h - 1), (W, header_h - 1)], fill=(75, 85, 110), width=2)
    draw.text((pad, 16), "avatar-realism-benchmark — Phase 3 Final Comparison Sheet (Gate 1 · Track A · Track B)", fill=(248, 250, 255), font=f_h1)
    draw.text(
        (pad, 60),
        "Shared Frozen Gate 1 Head (93/100)  |  Track A: GNM Head + GNM Body (92/100, 37K verts, Apache 2.0)  |  Track B: GNM Head + SAM 3D Body -> MHR (90/100, 141K verts, SAM License)",
        fill=(185, 198, 220),
        font=f_h2,
    )
    draw.text(
        (pad, 84),
        "Standardized /verify: FOV 40° · ACES 2.0 (+0.75 EV) · Neutral 5600K Studio HDRI · Cycles OPTIX 512/256 spp (no denoise) · RTX 5080 16GB (All Peak VRAM < 10 GB, Residual 0 MiB)",
        fill=(145, 156, 175),
        font=f_s,
    )

    y = header_h + 12
    usable_w = W - 2 * pad

    # Row 1: Full Body (5 columns)
    draw.text((pad, y), "1. Full Body Comparison (1.5 px/mm · 2K Textures · Canonical 38° A-Pose)", fill=(225, 232, 245), font=f_sec)
    y += sec_h
    cols5 = 5
    pw5 = (usable_w - gap * (cols5 - 1)) // cols5
    r1 = [
        (root / "test_body_fitted.png", "Input: Fitted Photo", "test_body_fitted.png (reference)"),
        (root / "track_a_full_front.png", "Track A: GNM Body", "164.6 cm · 57.2 L · hip 97.4 cm"),
        (root / "track_b_fitted_full_front.png", "Track B: SAM3D (Fitted)", "167.0 cm · 64.5 L · hip 105.4 cm"),
        (root / "track_b_loose_full_front.png", "Track B: SAM3D (Loose)", "167.7 cm · 67.4 L · vol +4.5%"),
        (root / "test_body_loose.png", "Input: Loose Photo", "test_body_loose.png (blazer + slacks)"),
    ]
    for i, (p, t, s) in enumerate(r1):
        draw_panel(canvas, draw, pad + i * (pw5 + gap), y, pw5, row1_h, p, t, s, f_t, f_s)
    y += row1_h + gap

    # Row 2: Upper Body & Side Silhouette (5 columns)
    draw.text((pad, y), "2. Upper Body & Profile Comparison (3.9 px/mm · 4K Textures · Front / 45° / 90°)", fill=(225, 232, 245), font=f_sec)
    y += sec_h
    r2 = [
        (root / "track_a_upper_front.png", "Track A · Upper Front", "GNM shared mesh · 37,105 verts"),
        (root / "track_a_upper_left45.png", "Track A · Upper Left45", "Neck gap 0.0 mm · dE2000 0.871"),
        (root / "track_b_fitted_upper_front.png", "Track B (Fitted) · Upper Front", "MHR welded · 141,269 verts"),
        (root / "track_b_fitted_upper_left45.png", "Track B (Fitted) · Upper Left45", "Neck gap 0.0 mm · dE2000 0.402"),
        (root / "track_b_loose_upper_front.png", "Track B (Loose) · Upper Front", "Chest +3.6% · Waist +4.5% vs fitted"),
    ]
    for i, (p, t, s) in enumerate(r2):
        draw_panel(canvas, draw, pad + i * (pw5 + gap), y, pw5, row2_h, p, t, s, f_t, f_s)
    y += row2_h + gap

    # Row 3: Face Preservation & Neck Seam Close-ups (5 columns)
    draw.text((pad, y), "3. Gate 1 Face Fidelity (7.9 px/mm · 4K + Micro-Normal) & Neck Seam Close-ups", fill=(225, 232, 245), font=f_sec)
    y += sec_h
    r3 = [
        (root / "gate1_face_front.png", "Gate 1 Frozen Head", "93/100 · dL* 0.02 · Mole 100%"),
        (root / "track_a_face_front.png", "Track A Face", "vs Gate 1 mean dE76: 0.12 (0 px shift)"),
        (root / "track_b_fitted_face_front.png", "Track B Face", "vs Gate 1 mean dE76: 0.50 (0 px shift)"),
        (root / "track_a_neck_left45.png", "Track A Neck Seam (Left45)", "Shared topology · 0.0 mm · dE 0.871"),
        (root / "track_b_fitted_neck_left45.png", "Track B Neck Seam (Left45)", "Welded collar · 0.0 mm · dE 0.402"),
    ]
    for i, (p, t, s) in enumerate(r3):
        draw_panel(canvas, draw, pad + i * (pw5 + gap), y, pw5, row3_h, p, t, s, f_t, f_s)
    y += row3_h + gap

    # Row 4: Detail Crop (left 1/3) + Track B Fitted vs Loose Distortion Heatmap (right 2/3)
    draw.text((pad, y), "4. Skin Micro-Relief & Mole Verification (18 px/mm) vs Track B Clothing Volume Distortion (Fitted vs Loose)", fill=(225, 232, 245), font=f_sec)
    y += sec_h
    w_left = int(usable_w * 0.31)
    w_right = usable_w - w_left - gap
    draw_panel(
        canvas, draw, pad, y, w_left, row4_h,
        root / "gate1_detail_crop.png",
        "Gate 1 Detail Crop (18 px/mm)",
        "Right cheek mole (L* 45.45), pores, SSS, fuzz sheen, cornea clearcoat",
        f_t, f_s,
    )
    draw_panel(
        canvas, draw, pad + w_left + gap, y, w_right, row4_h,
        root / "track_b_distortion.png",
        "Track B (SAM 3D Body -> MHR): Fitted vs Loose Clothing Distortion",
        "Chamfer 1.88 mm · p95 4.63 mm · Hausdorff 12.93 mm · Shoulder +0.7% · Chest +3.6% · Waist +4.5% · Hip +1.4% · Volume +4.5%",
        f_t, f_s, bg=(250, 250, 250),
    )

    draw.text(
        (pad, H - footer_h + 8),
        "Generated by Orchestrator & Verifier (Neon) — avatar-realism-benchmark · 2026-12-29",
        fill=(130, 138, 152),
        font=f_s,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=95)
    print(f"Saved {out_path} ({W}x{H})")


if __name__ == "__main__":
    main()
