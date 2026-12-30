#!/usr/bin/env python3
"""Gate 1 review sheet from the written files. envs/prep, CPU only."""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tee_image as ti  # noqa: E402

W, PAD, INK = 3600, 24, (30, 30, 30)
S, C2 = ti.SCALE, ti.CANVAS


def text(im, s, x, y, k=1.0, c=INK):
    cv2.putText(im, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, k, c, max(1, int(round(k * 1.8))), cv2.LINE_AA)


def backdrop(shape, kind):
    h, w = shape
    if kind == "magenta":
        return np.full((h, w, 3), (255, 0, 255), np.float32)
    y, x = np.indices((h, w)) // 48
    return np.repeat(np.where((x + y) % 2, 62, 34)[..., None], 3, 2).astype(np.float32)


def over(rgba, kind):
    a = rgba[..., 3:].astype(np.float32) / 255
    return (rgba[..., :3] * a + backdrop(rgba.shape[:2], kind) * (1 - a)).astype(np.uint8)


def row(title, cells, note=None):
    """cells: (caption, image). Images are scaled to one height that fills the width."""
    n = len(cells)
    ratio = [c[1].shape[1] / c[1].shape[0] for c in cells]
    h = int((W - PAD * (n + 1)) / sum(ratio))
    top = 104 if note else 72
    out = np.full((h + top + 52, W, 3), 250, np.uint8)
    text(out, title, PAD, 48, 1.35)
    if note:
        text(out, note, PAD, 88, 0.85, (90, 90, 90))
    x = PAD
    for (cap, im), q in zip(cells, ratio):
        w = int(h * q)
        f = cv2.INTER_AREA if im.shape[0] > h else cv2.INTER_NEAREST
        out[top:top + h, x:x + w] = cv2.resize(im, (w, h), interpolation=f)
        text(out, cap, x, top + h + 36, 0.85)
        x += w + PAD
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("runs", "out", "front", "back"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    rd = lambda p, f=1: (lambda im: im if im.ndim == 2 else im)(cv2.imread(p, f))          # stays BGR(A)
    M1, M2 = f"{a.runs}/mode1/", f"{a.runs}/mode2/"
    m, meta = json.load(open(f"{a.out}/preprocess_metrics.json")), json.load(open(f"{a.out}/tee_meta.json"))
    ph = {"front": rd(a.front), "back": rd(a.back)}
    cut = {s: rd(f"{M2}{s}_cutout_rgba.png", -1) for s in ph}
    de = {s: rd(f"{M2}{s}_delit_2k.png") for s in ph}
    al = {s: rd(f"{M2}{s}_mask_2k.png", 0) for s in ph}
    b1, ba = rd(M1 + "mode1_inferred_back_2k.png"), rd(M1 + "mode1_inferred_back_mask_2k.png", 0)
    big = {s: cv2.warpAffine(ph[s], np.float32([[S, 0, meta[s]["canvas"]["translate"][0]], [0, S, meta[s]["canvas"]["translate"][1]]]), C2, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE) for s in ph}
    small = lambda im: cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    rows = [row("1  Original photos and SAM 2.1 cutouts (dark checkerboard, magenta)", [("front photo", small(big["front"])), ("front cutout", small(over(cut["front"], "dark"))), ("front cutout", small(over(cut["front"], "magenta"))),
                ("back photo", small(big["back"])), ("back cutout", small(over(cut["back"], "dark"))), ("back cutout", small(over(cut["back"], "magenta")))])]
    lm = {s: meta[s]["landmarks_canvas_px"] for s in ph}
    spots = lambda s: [("neck", 1152, int(lm[s]["viewer_left"]["high_shoulder"][1] + 170)), ("left sleeve", int(lm[s]["viewer_left"]["sleeve_tip"][0] + 270), int(lm[s]["viewer_left"]["sleeve_tip"][1] + 60)),
                       ("right sleeve", int(lm[s]["viewer_right"]["sleeve_tip"][0] - 270), int(lm[s]["viewer_right"]["sleeve_tip"][1] + 60)), ("hem", 640, 2688 - 260)]
    crop = lambda im, x, y, w=560, h=400: im[max(y - h // 2, 0):max(y - h // 2, 0) + h, int(np.clip(x - w // 2, 0, C2[0] - w)):int(np.clip(x - w // 2, 0, C2[0] - w)) + w]
    for s in ph:
        boost = np.clip((big[s].astype(np.float32) - 215) * 10, 0, 255).astype(np.uint8)
        poly = (np.array(json.load(open(f"{M2}{s}_outline.json"))["photo_px"]) * S + np.array(meta[s]["canvas"]["translate"]))
        cv2.polylines(boost, [np.round(poly * 16).astype(np.int32)], True, (0, 0, 255), 2, cv2.LINE_AA, 4)
        for kind, im in (("photo, contrast x10, cut line in red", boost), ("cutout on dark", over(cut[s], "dark")), ("cutout on magenta", over(cut[s], "magenta"))):
            rows.append(row(f"2  Edge crops, {s}: {kind}", [(n, crop(im, x, y)) for n, x, y in spots(s)]))
    lr = lambda s: f"L-R dL* {m[s]['lr_delta_L']['photo']:+.3f} -> {m[s]['lr_delta_L']['delit']:+.3f}"
    show = lambda im, k: np.where(k[..., None] > 127, im, np.uint8(im * 0.45))
    x8 = lambda im, k: np.where(k[..., None] > 127, np.clip((im.astype(np.float32) - 196) * 7, 0, 255).astype(np.uint8), 0)
    rows.append(row("3  De-lit albedo, 2304 x 2688 (area outside the garment dimmed)", [(f"front, {lr('front')}", small(show(de["front"], al["front"]))), (f"back, Mode 2, {lr('back')}", small(show(de["back"], al["back"]))),
                    ("back inferred in Mode 1 (front photo only)", small(show(b1, ba))), ("ink mask", small(cv2.cvtColor(rd(M2 + "front_ink_mask_2k.png", 0), cv2.COLOR_GRAY2BGR)))]))
    rows.append(row("4  The same three with contrast x7: folds, light and any ghost of the letters would show here", [("front", small(x8(de["front"], al["front"]))), ("back, Mode 2", small(x8(de["back"], al["back"]))), ("back inferred in Mode 1", small(x8(b1, ba)))][:3]))
    x0, y0, x1, y1 = meta["front"]["lettering"]["bbox_canvas_xyxy"]
    cx = np.linspace(x0 + 330, x1 - 330, 4).astype(int)
    cy = np.linspace(y1 - 300, y0 + 260, 4).astype(int)
    w2 = (W - 3 * PAD) // 2
    for i, (x, y) in enumerate(zip(cx, cy)):
        c = [crop(im, x, y, 880, 560) for im in (big["front"], de["front"])]
        h = 560 * w2 // 880
        rows.append(row("5  Lettering 1:1 (one output pixel = 2 sheet pixels). Left: original photo pixels. Right: de-lit 2K output" if i == 0 else f"5  Lettering, part {i + 1}", [("photo", c[0]), ("output", c[1])]))
        del h
    sheet = np.vstack(rows)
    cv2.imwrite(f"{a.out}/preprocess_sheet.png", sheet)
    print("sheet", sheet.shape)


if __name__ == "__main__":
    main()
