#!/usr/bin/env python3
"""fitted_vs_track_a.png (photo | render | neck insets) and a pixel comparison of the face with the Gate 1 renders. CPU."""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "phase1"))
from common import lin_to_lab, srgb_to_lin  # noqa: E402

BG = 0x6E


def subject_rows(im):
    m = (np.abs(np.asarray(im).astype(int) - BG).max(2) > 3).any(1)
    r = np.flatnonzero(m)
    return r[0], r[-1]


def label(d, xy, text):
    d.text(xy, text, fill=(240, 240, 240), font_size=30)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--photo", required=True)
    ap.add_argument("--verify", required=True)
    ap.add_argument("--gate1", required=True)
    a = ap.parse_args()
    op = lambda p: Image.open(p).convert("RGB")
    H, G, T = 2000, 24, 60
    photo, body = op(a.photo), op(f"{a.verify}/renders/full_body_front.png")
    # Equal figure height (crown to floor): photo rows 209 (hair top) and 2605 (shoe sole).
    y0, y1 = subject_rows(body)
    want = 0.86 * H

    def place(im, top, bottom):
        s = want / (bottom - top)
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
        t = round(top * s - 0.07 * H)
        out = Image.new("RGB", (im.width, H), (BG,) * 3)
        out.paste(im, (0, -t))
        return out
    left, right = place(photo, 209, 2605), place(body, y0, y1)
    ih = (H - G) // 2
    zp = photo.crop((330, 180, 1180, 1000)).resize((round(850 * ih / 820), ih), Image.LANCZOS)
    up = op(f"{a.verify}/renders/upper_body_front.png")
    w, h = up.size
    zr = up.crop((round(w * 0.10), 60, round(w * 0.90), 60 + round(w * 0.80 * 820 / 850))).resize(zp.size, Image.LANCZOS)
    sheet = Image.new("RGB", (left.width + right.width + zp.width + 2 * G, H + T), (32,) * 3)
    d = ImageDraw.Draw(sheet)
    x = 0
    for im, name in ((left, "test_body_fitted.png (input)"), (right, "Track A: full_body front (same figure height)")):
        sheet.paste(im, (x, T))
        label(d, (x + 12, 12), name)
        x += im.width + G
    sheet.paste(zp, (x, T))
    sheet.paste(zr, (x, T + ih + G))
    label(d, (x + 12, 12), "head, neck, shoulders: photo (top), Track A upper_body (bottom)")
    sheet.save(f"{a.verify}/fitted_vs_track_a.png")

    # Face against Gate 1: same camera rule; align by phase correlation, compare skin pixels.
    rep, cells = {}, []
    for ang in ("front", "left45", "right45", "side"):
        p, q = (op(f"{r}/renders/face_closeup_{ang}.png") for r in (a.gate1, a.verify))
        A, B = np.asarray(p).astype(np.float32), np.asarray(q).astype(np.float32)
        gray = lambda x: cv2.GaussianBlur(x.mean(2), (0, 0), 2)
        (dx, dy), conf = cv2.phaseCorrelate(gray(A), gray(B), cv2.createHanningWindow(A.shape[1::-1], cv2.CV_32F))
        B2 = cv2.warpAffine(B, np.float32([[1, 0, -dx], [0, 1, -dy]]), A.shape[1::-1], flags=cv2.INTER_LINEAR)
        la, lb = (lin_to_lab(srgb_to_lin(cv2.GaussianBlur(x, (0, 0), 1.5) / 255)) for x in (A, B2))
        m = np.zeros(A.shape[:2], bool)
        m[60:int(A.shape[0] * 0.70), 60:-60] = True
        m &= (np.abs(A - BG).max(2) > 4) & (np.abs(B2 - BG).max(2) > 4)
        e = np.linalg.norm(la - lb, axis=2)[m]
        rep[ang] = {"shift_px": [round(dx, 2), round(dy, 2)], "delta_e76_mean": round(float(e.mean()), 3),
                    "delta_e76_p95": round(float(np.percentile(e, 95)), 3), "delta_L_mean": round(float((lb - la)[..., 0][m].mean()), 3)}
        cells.append((p.resize((590, 786), Image.LANCZOS), q.resize((590, 786), Image.LANCZOS)))
    rep["note"] = "upper 70 % of the frame; the remaining difference includes light bounced and blocked by the new body, and noise"
    s = Image.new("RGB", (4 * 600, 2 * 796 + 50), (32,) * 3)
    for i, (p, q) in enumerate(cells):
        s.paste(p, (i * 600, 50))
        s.paste(q, (i * 600, 50 + 796))
    label(ImageDraw.Draw(s), (12, 8), "face_closeup: frozen Gate 1 render (top), Track A (bottom)")
    s.save(f"{a.verify}/gate1_vs_track_a_face.png")
    with open(f"{a.verify}/face_vs_gate1.json", "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
