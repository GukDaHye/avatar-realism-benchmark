#!/usr/bin/env python3
"""Reference comparisons for one Track B body, on the CPU (pillow, numpy, opencv-python-headless).

Writes <verify>/<name>_vs_track_b_<name>.png (photo | render | neck insets), <verify>/gate1_vs_track_b_face.png and
<verify>/face_vs_gate1.json. The Gate 1 reference must be the LOCAL frozen render folder; the remote copy is older.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "remote", "phase1"))
from common import lin_to_lab, srgb_to_lin  # noqa: E402

BG = 0x6E
PHOTO_ROWS = (209, 2605)  # hair top and shoe sole, the same in both photos


def subject_rows(im):
    r = np.flatnonzero((np.abs(np.asarray(im).astype(int) - BG).max(2) > 3).any(1))
    return r[0], r[-1]


def label(d, xy, text):
    d.text(xy, text, fill=(240, 240, 240), font_size=30)


def body_sheet(photo, renders, name, path):
    H, G, T = 2000, 24, 60
    body, upper = (Image.open(f"{renders}/{k}_front.png").convert("RGB") for k in ("full_body", "upper_body"))

    def place(im, top, bottom):
        s = 0.86 * H / (bottom - top)
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
        out = Image.new("RGB", (im.width, H), (BG,) * 3)
        out.paste(im, (0, -round(top * s - 0.07 * H)))
        return out
    left, right = place(photo, *PHOTO_ROWS), place(body, *subject_rows(body))
    ih = (H - G) // 2
    zp = photo.crop((330, 180, 1180, 1000)).resize((round(850 * ih / 820), ih), Image.LANCZOS)
    w = upper.width
    zr = upper.crop((round(w * .1), 60, round(w * .9), 60 + round(w * .8 * 820 / 850))).resize(zp.size, Image.LANCZOS)
    sheet = Image.new("RGB", (left.width + right.width + zp.width + 2 * G, H + T), (32,) * 3)
    d, x = ImageDraw.Draw(sheet), 0
    for im, text in ((left, f"test_body_{name}.png (input)"), (right, f"Track B {name}: full_body front (same figure height)")):
        sheet.paste(im, (x, T))
        label(d, (x + 12, 12), text)
        x += im.width + G
    sheet.paste(zp, (x, T))
    sheet.paste(zr, (x, T + ih + G))
    label(d, (x + 12, 12), f"head, neck, shoulders: photo (top), Track B {name} upper_body (bottom)")
    sheet.save(path)


def face_sheet(gate1, renders, name, out):
    rep, cells = {}, []
    for ang in ("front", "left45", "right45", "side"):
        p, q = (Image.open(f"{r}/face_closeup_{ang}.png").convert("RGB") for r in (gate1, renders))
        A, B = np.asarray(p).astype(np.float32), np.asarray(q).astype(np.float32)
        gray = lambda x: cv2.GaussianBlur(x.mean(2), (0, 0), 2)
        (dx, dy), _ = cv2.phaseCorrelate(gray(A), gray(B), cv2.createHanningWindow(A.shape[1::-1], cv2.CV_32F))
        B2 = cv2.warpAffine(B, np.float32([[1, 0, -dx], [0, 1, -dy]]), A.shape[1::-1], flags=cv2.INTER_LINEAR)
        la, lb = (lin_to_lab(srgb_to_lin(cv2.GaussianBlur(x, (0, 0), 1.5) / 255)) for x in (A, B2))
        m = np.zeros(A.shape[:2], bool)
        m[60:int(A.shape[0] * .70), 60:-60] = True
        m &= (np.abs(A - BG).max(2) > 4) & (np.abs(B2 - BG).max(2) > 4)
        e = np.linalg.norm(la - lb, axis=2)[m]
        rep[ang] = {"shift_px": [round(dx, 2), round(dy, 2)], "delta_e76_mean": round(float(e.mean()), 3),
                    "delta_e76_p95": round(float(np.percentile(e, 95)), 3),
                    "delta_L_mean": round(float((lb - la)[..., 0][m].mean()), 3)}
        cells.append([im.resize((590, 786), Image.LANCZOS) for im in (p, q)])
    rep["note"] = ("upper 70 % of the frame, after removing the shift; what remains includes light bounced and blocked "
                   "by the new body, and render noise")
    s = Image.new("RGB", (2400, 2 * 796 + 50), (32,) * 3)
    for i, (p, q) in enumerate(cells):
        s.paste(p, (i * 600, 50))
        s.paste(q, (i * 600, 846))
    label(ImageDraw.Draw(s), (12, 8), f"face_closeup: frozen Gate 1 render (top), Track B {name} (bottom)")
    s.save(f"{out}/gate1_vs_track_b_face.png")
    with open(f"{out}/face_vs_gate1.json", "w") as f:
        json.dump(rep, f, indent=1)
    print(name, json.dumps(rep))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", choices=["fitted", "loose"], required=True)
    ap.add_argument("--photo", required=True)
    ap.add_argument("--verify", required=True, help="outputs/track_b/verify_<name>")
    ap.add_argument("--gate1-renders", required=True)
    a = ap.parse_args()
    renders = f"{a.verify}/renders"
    body_sheet(Image.open(a.photo).convert("RGB"), renders, a.name, f"{a.verify}/{a.name}_vs_track_b_{a.name}.png")
    face_sheet(a.gate1_renders, renders, a.name, a.verify)


if __name__ == "__main__":
    main()
