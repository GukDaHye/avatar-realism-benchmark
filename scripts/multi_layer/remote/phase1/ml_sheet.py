#!/usr/bin/env python3
"""Gate 1 review sheet from the written files. envs/prep, CPU only: ml_sheet.py --samples assets/samples --gate1 <gate1>"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "..", "overfit_tee", "remote", "phase1")]
import tee_sheet as ts  # noqa: E402
from tee_sheet import W, over, row  # noqa: E402

FILES = {"top_front": "tee_lettering_front.jpg", "top_back": "tee_lettering_back.jpg", **{f"{g}_{s}": f"{g}_{s}.png" for g in ("bottom", "jacket") for s in ("front", "back")}}
K = 1728 / 1659


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--gate1", required=True)
    a = ap.parse_args()
    C = f"{a.gate1}/cutouts/"
    rd = lambda p, f=1: cv2.imread(p, f)
    m, meta, pre = (json.load(open(f"{a.gate1}/{f}.json")) for f in ("preprocess_metrics", "garment_meta", "fabric_presets"))
    can = {n: meta[n.split("_")[0]][n.split("_")[1]]["canvas"] for n in FILES}
    M = lambda n: np.float32([[can[n]["scale"], 0, can[n]["translate"][0]], [0, can[n]["scale"], can[n]["translate"][1]]])
    big = {n: cv2.warpAffine(rd(os.path.join(a.samples, f)), M(n), (2304, 2688), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) for n, f in FILES.items()}
    cut, de, al = {n: rd(f"{C}{n}_cutout_rgba.png", -1) for n in FILES}, {n: rd(f"{C}{n}_delit_2k.png") for n in FILES}, {n: rd(f"{C}{n}_mask_2k.png", 0) for n in FILES}
    small = lambda im: cv2.resize(im, None, fx=0.45, fy=0.45, interpolation=cv2.INTER_AREA)
    rows = []
    for g in ("top", "bottom", "jacket"):
        cells = []
        for s in ("front", "back"):
            n = f"{g}_{s}"
            cells += [(f"{n}: photo", small(big[n])), ("cutout, dark checkerboard", small(over(cut[n], "dark"))), ("cutout, magenta", small(over(cut[n], "magenta")))]
        rows.append(row(f"1  {g}: photo and SAM 2.1 cutout", cells))
    op = rd(C + "jacket_front_opening_mask_2k.png", 0)
    ln = rd(C + "jacket_front_lining_mask_2k.png", 0)
    t = op[..., None] / 255.0
    ov = np.uint8(big["jacket_front"] * (1 - 0.55 * t) + np.array([255, 230, 0]) * 0.55 * t)
    cv2.drawContours(ov, cv2.findContours((op > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, (0, 0, 255), 3)
    lit, al_ = m["jacket_opening"]["lining_colour"]["srgb_hex_lit_half"], m["jacket_opening"]["lining_colour"]["srgb_hex_median_all"]
    hexa = lambda h: [int(h[i:i + 2], 16) for i in (5, 3, 1)]
    sw = np.full((2688, 1500, 3), 250, np.uint8)
    sw[:1300], sw[1388:] = hexa(lit), hexa(al_)
    shell = rd(C + "jacket_front_shell_delit_2k.png")
    keep = ((al["jacket_front"] > 127) & (op <= 127))[..., None]
    j = m["jacket_opening"]
    rows.append(row("2  Open front of the jacket", [("opening on the photo", small(ov)), ("jacket_front_opening_mask_2k", small(cv2.cvtColor(op, cv2.COLOR_GRAY2BGR))), ("lining only", small(cv2.cvtColor(ln, cv2.COLOR_GRAY2BGR))),
                ("shell texture, opening cut out", small(np.where(keep, shell, 255).astype(np.uint8))), (f"lining: lit {lit}, all {al_}", small(sw))],
                f"opening {j['photo_px']} photo px = {j['share_of_garment_pct']} % of the garment; one piece = lining + inside back neck + inside hem strip"))
    dim = lambda im, k: np.where(k[..., None] > 127, im, np.uint8(im * 0.4))
    lab = lambda n: f"{n}: L-R dL* {m['images'][n]['lr_delta_L']['photo']:+.2f} -> {m['images'][n]['lr_delta_L']['delit']:+.3f}"
    rows.append(row("3  De-lit textures, 2304 x 2688 (area outside the garment dimmed)", [(lab(n), small(dim(de[n], al[n]))) for n in FILES]))

    def crop(im, n, x, y, w=460, h=340):              # centre in photo px
        X, Y = (np.array([x, y]) * can[n]["scale"] + can[n]["translate"]).astype(int)
        X, Y = int(np.clip(X - w // 2, 0, 2304 - w)), int(np.clip(Y - h // 2, 0, 2688 - h))
        return im[Y:Y + h, X:X + w]

    def details(title, items):
        for part, src in (("photo", big), ("cutout", {n: over(cut[n], "magenta") for n in {i[1] for i in items}}), ("de-lit", de)):
            rows.append(row(f"{title}: {part}", [(c, crop(src[n], n, x * (1 if n.startswith("top") else K), y * (1 if n.startswith("top") else K), *z)) for c, n, x, y, *z in items]))
    bx = meta["top"]["front"]["lettering"]["bbox_canvas_xyxy"]
    inv = lambda n, x, y: ((x - can[n]["translate"][0]) / can[n]["scale"], (y - can[n]["translate"][1]) / can[n]["scale"])
    at = lambda u, v: inv("top_front", bx[0] + u * (bx[2] - bx[0]), bx[1] + v * (bx[3] - bx[1]))
    big_w = (820, 560)
    details("4  Lettering", [("lower left", "top_front", *at(.2, .84), *big_w), ("middle", "top_front", *at(.5, .5), *big_w), ("upper right", "top_front", *at(.78, .2), *big_w)])
    details("5  Trousers", [("waistband, loop, button", "bottom_front", 829, 300, 900, 500), ("pleats", "bottom_front", 690, 420, 620, 500), ("back pocket, button", "bottom_back", 660, 450, 620, 500), ("side of the hip", "bottom_front", 560, 450, 400, 500), ("hem", "bottom_front", 640, 1950, 620, 500)])
    details("6  Jacket front", [("notch and lapel", "jacket_front", 1010, 540, 620, 500), ("button at the lapel roll", "jacket_front", 800, 1215, 620, 500), ("cuff buttons on the outline", "jacket_front", 160, 1600, 400, 500), ("flap pocket", "jacket_front", 1165, 1430, 620, 500), ("hem of the open front", "jacket_front", 830, 1800, 900, 500)])
    details("7  Jacket back", [("collar", "jacket_back", 829, 370, 900, 500), ("cuff buttons", "jacket_back", 170, 1620, 400, 500), ("vent top", "jacket_back", 829, 1470, 620, 500), ("vent at the hem", "jacket_back", 829, 1840, 620, 500), ("side, flap", "jacket_back", 420, 1420, 500, 500)])
    cells, lit_cells = [], []
    for g, q in pre["garments"].items():
        nm = q["pbr"]["normal_map"]
        im = rd(f"{a.gate1}/{nm['file']}")
        px = int(0.010 / nm["tile_m"] * 2048)
        z = im[:px, :int(px * 1.6)]
        n = z[..., ::-1].astype(np.float32) / 127.5 - 1
        n[..., :2] *= nm["strength"]
        n /= np.linalg.norm(n, axis=2, keepdims=True)
        d = np.clip(n @ (np.array([-0.55, 0.45, 0.70]) / np.linalg.norm([-0.55, 0.45, 0.70])), 0, 1)[..., None]
        base = np.array(q["pbr"]["fabric_srgb"])[::-1]
        lin = (base ** 2.2) * d * 1.35
        f = 700 / z.shape[0]
        up = lambda x: cv2.resize(x, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC if f > 1 else cv2.INTER_AREA)
        cells.append((f"{nm['file'].split('/')[1]}: {nm['threads_per_cm']:g} threads per cm, tilt p50 {nm['tilt_deg_p50_p95'][0]} deg", up(z)))
        x = q["xpbd"]
        lit_cells.append((f"{g}: rough {q['pbr']['roughness']}, sheen {q['pbr']['sheen_weight']}, bend {x['bend']:.1e} N m ({pre['bending_ratio_to_top'][g]:g} x top)", up(np.uint8(np.clip(lin, 0, 1) ** (1 / 2.2) * 255))))
    rows += [row("8  Micro-normal maps, 10 mm of cloth from top to bottom", cells), row("8  The same with the measured cloth colour, plain diffuse light from the upper left", lit_cells)]
    sheet = np.vstack(rows)
    cv2.imwrite(f"{a.gate1}/preprocess_sheet.png", sheet)
    print("sheet", sheet.shape)


if __name__ == "__main__":
    main()
