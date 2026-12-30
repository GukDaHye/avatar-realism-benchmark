#!/usr/bin/env python3
"""Fabric presets of the three garments (PBR + Warp XPBD) and tileable 2K micro-normal maps. envs/prep, CPU only.

  fabric_presets.py --gate1 <outputs/multi_layer/gate1> --contract specs/multi_layer/contract.json
Weaves are procedural: density and relief are chosen, not measured from the photos. Colours come from the de-lit textures.
"""
import argparse
import json
import os
import sys
from multiprocessing.pool import ThreadPool

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "..", "overfit_tee", "remote", "phase1")]
import ml_image as mi  # noqa: E402

N = 2048
WEAVES = {   # tile size in metres; threads across one tile (multiples of 4 for the twill); median surface tilt; fibre noise share
    "top": dict(file="top_jersey_normal_2k.png", kind="jersey", tile_m=0.045, across=64, along=88, tilt=9.0, fuzz=0.10, strength=0.55),
    "bottom": dict(file="bottom_twill_normal_2k.png", kind="twill", tile_m=0.040, across=128, along=128, tilt=6.5, fuzz=0.10, strength=0.45),
    "jacket": dict(file="jacket_wool_normal_2k.png", kind="twill", tile_m=0.040, across=88, along=88, tilt=9.0, fuzz=0.34, strength=0.60)}
PBR = {
    "top": dict(roughness=0.84, sheen_weight=0.32, sheen_roughness=0.62, specular_ior_level=0.22, metallic=0.0, solidify_mm=1.4),
    "bottom": dict(roughness=0.79, sheen_weight=0.26, sheen_roughness=0.58, specular_ior_level=0.30, metallic=0.0, solidify_mm=1.8),
    "jacket": dict(roughness=0.85, sheen_weight=0.40, sheen_roughness=0.70, specular_ior_level=0.24, metallic=0.0, solidify_mm=2.4)}
# density kg/m2, bending N m, membrane N/m, friction, air drag 1/s: the parameters of the two earlier Warp solvers of this project
XPBD = {
    "top": dict(density=0.170, bend=1.8e-6, stretch=5000.0, friction=0.15, drag=2.0, zones={"print_static": 8.0, "print_dynamic": 60.0, "neck_rib": 8.0, "sleeve_and_bottom_hem": 3.0},
                source="Part 3 Track C values, used there for the settled tee"),
    "bottom": dict(density=0.270, bend=4.0e-5, stretch=8000.0, friction=0.25, drag=1.2, zones={"waistband": 12.0, "belt_loops_fly": 6.0, "front_pleats_and_creases": 4.0, "hems": 3.0},
                   source="chosen between the Part 2 shirt (1.4e-5) and blazer (1.6e-4); not yet draped"),
    "jacket": dict(density=0.420, bend=1.6e-4, stretch=9000.0, friction=0.30, drag=1.0, zones={"shoulder_and_sleeve_head": 12.0, "collar": 12.0, "lapel": 10.0, "chest_canvas": 5.0, "front_edges": 5.0, "hem_and_cuffs": 4.0},
                   source="Part 2 blazer bending; density raised for cloth plus lining, zones raised for padding and canvas; not yet draped")}


def spectrum(rng, lo, hi, aniso=1.0):
    """Tileable noise of unit variance with wavelengths between lo and hi pixels. aniso > 1 stretches it along y (fibres)."""
    F = np.fft.rfft2(rng.normal(size=(N, N)))
    fy, fx = np.fft.fftfreq(N)[:, None] * aniso, np.fft.rfftfreq(N)[None]
    f = np.hypot(fx, fy)
    out = np.fft.irfft2(F * np.exp(-(f * lo) ** 2) * (1 - np.exp(-(f * hi) ** 2)), (N, N))
    return out / out.std()


def height(w, rng):
    y, x = np.mgrid[0:N, 0:N] / N
    if w["kind"] == "jersey":                        # wales of V-shaped stitches
        u, v = (x * w["across"]) % 1 - 0.5, y * w["along"]
        leg = np.exp(-((np.abs(u) - 0.25) / 0.14) ** 2)
        h = leg * (0.62 + 0.38 * np.cos(2 * np.pi * (v + 1.1 * np.abs(u))))
    else:                                            # 2/2 twill: warp over two, under two, shifted by one
        X, Y = x * w["across"], y * w["along"]
        ix, iy = np.floor(X).astype(int), np.floor(Y).astype(int)
        s = (ix + iy) % 4
        over = s < 2
        fx, fy = X % 1 - 0.5, Y % 1 - 0.5
        pw, pf = ((iy + ix) % 4 + fy + 0.5) / 2, (((iy + ix) % 4 - 2) + fx + 0.5) / 2          # position inside the float, 0..1
        h = np.where(over, np.cos(np.pi * fx) * (0.55 + 0.45 * np.sin(np.pi * np.clip(pw, 0, 1))), np.cos(np.pi * fy) * (0.45 + 0.45 * np.sin(np.pi * np.clip(pf, 0, 1))))
        gx, gy = rng.normal(0, 1, w["across"]), rng.normal(0, 1, w["along"])
        h = h * (1 + 0.10 * np.where(over, gx[ix], gy[iy]))                                    # yarns are not equally thick
        h = np.fft.irfft2(np.fft.rfft2(h) * np.exp(-((np.hypot(np.fft.fftfreq(N)[:, None], np.fft.rfftfreq(N)[None]) * 2.2) ** 2)), (N, N))
    h = (h - h.mean()) / h.std()
    return h + w["fuzz"] * (0.7 * spectrum(rng, 5, 30, 0.35) + 0.5 * spectrum(rng, 12, 90))


def normal_map(w, seed):
    h = height(w, np.random.default_rng(seed))
    gx, gy = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / 2, (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / 2
    k = np.tan(np.radians(w["tilt"])) / np.median(np.hypot(gx, gy))
    n = np.dstack([-gx * k, gy * k, np.ones_like(h)])        # OpenGL / glTF: +Y up, image rows run down
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return np.uint8(np.round((n * 0.5 + 0.5) * 255))


def measure(im):
    n = im.astype(float) / 255 * 2 - 1
    t = np.degrees(np.arccos(np.clip(n[..., 2] / np.linalg.norm(n, axis=2), -1, 1)))
    d = lambda a, b: float(np.abs(a.astype(float) - b.astype(float)).mean())
    # a border may fall between two yarns, where every step is large: compare with the largest step inside the tile
    q = im.astype(np.int16)
    rows, cols = np.abs(np.diff(q, axis=0)).mean((1, 2)), np.abs(np.diff(q, axis=1)).mean((0, 2))
    border = max(d(im[0], im[-1]) / rows.max(), d(im[:, 0], im[:, -1]) / cols.max())
    return {"tilt_deg_p50_p95": [round(float(v), 2) for v in np.percentile(t, [50, 95])], "mean_rgb": [round(float(v), 1) for v in im.reshape(-1, 3).mean(0)], "border_step_over_largest_inner_step": round(float(border), 3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gate1", required=True)
    ap.add_argument("--contract", required=True)
    a = ap.parse_args()
    con = json.load(open(a.contract))["garments"]
    met = json.load(open(f"{a.gate1}/preprocess_metrics.json"))
    os.makedirs(f"{a.gate1}/normals", exist_ok=True)
    with ThreadPool(3) as pool:
        maps = dict(zip(WEAVES, pool.map(lambda q: normal_map(WEAVES[q[1]], 20 + q[0]), enumerate(WEAVES))))
    out = {"units": {"density": "kg/m2", "bend": "N m (discrete shell: energy bend * 3 |e|^2 / A * angle^2 / 2)", "stretch": "N/m", "drag": "1/s", "zones": "bending factor on top of bend"},
           "solver": {"engine": "NVIDIA Warp XPBD", "substeps": 64, "iterations": 24, "order": "sequential, settled layers become frozen colliders"},
           "note": "PBR values lie inside the contract ranges by choice. Stiffness is not measured on real cloth. See preset_cantilever.json for what the values do in Warp.", "garments": {}}
    for g, w in WEAVES.items():
        c, p, im = con[g], PBR[g], maps[g]
        for k, b in (("roughness", c["roughness_range"]), ("sheen_weight", c["sheen_weight_range"]), ("metallic", [0, c["metallic_max"]]), ("solidify_mm", [c["solidify_thickness_mm"]] * 2)):
            if not b[0] <= p[k] <= b[1]:
                raise SystemExit(f"{g}: {k} = {p[k]} is outside the contract range {b}")
        cv2.imwrite(f"{a.gate1}/normals/{w['file']}", im[..., ::-1])
        lab = (np.array(met["images"][f"{g}_front"]["delit"]["fabric_lab_median"]) + met["images"][f"{g}_back"]["delit"]["fabric_lab_median"]) / 2
        rgb = mi.rgb_from_lab(np.array([[lab]], np.float32))[0, 0].astype(float)
        x = XPBD[g]
        out["garments"][g] = {
            "fabric_profile": c["fabric_profile"],
            "pbr": {**p, "base_color_textures": [f"cutouts/{g}_front_delit_2k.png", f"cutouts/{g}_back_delit_2k.png"], "fabric_lab": [round(float(v), 2) for v in lab], "fabric_srgb": [round(float(v), 4) for v in rgb],
                    "sheen_tint_srgb": [round(float(v), 4) for v in rgb / rgb.max()], "normal_map": {"file": f"normals/{w['file']}", "tile_m": w["tile_m"], "threads_per_cm": round(w["across"] / w["tile_m"] / 100, 1), "strength": w["strength"], "convention": "OpenGL +Y", "color_space": "Non-Color", **measure(im)}},
            "xpbd": {**{k: v for k, v in x.items() if k != "zones"}, "bending_length_cm": round(100 * (x["bend"] / (x["density"] * 9.81)) ** (1 / 3), 2), "zones_bending_factor": x["zones"],
                     "stiffest_zone_bending_length_cm": round(100 * (x["bend"] * max(x["zones"].values()) / (x["density"] * 9.81)) ** (1 / 3), 2)}}
    ln = met["jacket_opening"]["lining_colour"]
    rgb = mi.rgb_from_lab(np.array([[ln["lab_median_lit_half"]]], np.float32))[0, 0]
    out["garments"]["jacket"]["lining"] = {"material": "taupe satin", "lab_lit": ln["lab_median_lit_half"], "lab_all": ln["lab_median_all"], "base_color_srgb": [round(float(v), 4) for v in rgb], "roughness": 0.38, "sheen_weight": 0.0, "specular_ior_level": 0.45, "anisotropic": 0.4,
                                           "note": "use the lit half as albedo: the overall median still contains the shade inside the jacket. Gloss values are chosen from the look of the highlights."}
    b = {g: XPBD[g]["bend"] for g in XPBD}
    out["bending_ratio_to_top"] = {g: round(v / b["top"], 1) for g, v in b.items()}
    json.dump(out, open(f"{a.gate1}/fabric_presets.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
