#!/usr/bin/env python3
"""Stage 3: masks, layered albedo, normals, roughness, SSS, specular and eye textures from _work.npz.

CPU only, .venv-ai. Applies specs/skin_spec.json: keep / weaken by 13.5 % / off.
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree

from common import (RES, blur, gnm_topology, lab_to_lin, lin_to_lab, masked_blur, noise3, pad, save_gray, save_rgb,
                    smoothstep)

WEAKEN = 0.135  # inside the binding 10-15 % (12-15 % per task) band
LUM = np.array([0.2126, 0.7152, 0.0722], np.float32)


def normal_from_height(h_mm, mm):
    """Tangent-space normal of a height map in mm. mm = texel size (u, v). OpenGL convention (+Y up)."""
    dx = cv2.Sobel(h_mm, cv2.CV_32F, 1, 0, ksize=3) / 8 / mm[..., 0]
    dy = cv2.Sobel(h_mm, cv2.CV_32F, 0, 1, ksize=3) / 8 / mm[..., 1]
    n = np.stack([-dx, dy, np.ones_like(dx)], -1)  # image rows run downward, V upward
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def save_normal(path, n):
    x = (n * 0.5 + 0.5) * 65535
    cv2.imwrite(path, np.round(np.clip(x, 0, 65535)).astype(np.uint16)[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 2])


def micro_tile(n=1024, size_mm=11.0, seed=5):
    """Seamless skin micro-relief: polygonal groove network at two scales, pores, and fine irregularity."""
    rng = np.random.default_rng(seed)
    g = (np.arange(n) + 0.5) / n * size_mm
    X, Y = np.meshgrid(g, g)
    # Warp the lookup so that groove lines are not straight Voronoi edges.
    wob = []
    for k in range(2):
        f = np.fft.fft2(rng.standard_normal((n, n)))
        fx = np.hypot(*np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n))) * n / size_mm  # cycles/mm
        w = np.fft.ifft2(f * np.exp(-((fx - 1.2) / 0.9) ** 2)).real
        wob.append(w / w.std())
    q = np.stack([X + 0.045 * wob[0], Y + 0.045 * wob[1]], -1).reshape(-1, 2) % size_mm

    def cells(spacing, width, jitter=0.42):
        m = int(round(size_mm / spacing))
        c = (np.stack(np.meshgrid(np.arange(m), np.arange(m)), -1).reshape(-1, 2) + 0.5
             + rng.uniform(-jitter, jitter, (m * m, 2))) * size_mm / m
        d, i = cKDTree(c % size_mm, boxsize=size_mm).query(q, k=2, workers=-1)
        depth = rng.uniform(0.35, 1.0, m * m)
        edge = (d[:, 1] - d[:, 0]).reshape(n, n)
        amp = (0.5 * (depth[i[:, 0]] + depth[i[:, 1]])).reshape(n, n)
        plate = rng.standard_normal(m * m)[i[:, 0]].reshape(n, n) * (1 - np.exp(-((edge / (2 * width)) ** 2)))
        return -amp * np.exp(-((edge / width) ** 2)), plate

    g1, p1 = cells(0.62, 0.085)
    g2, _ = cells(0.27, 0.05)
    h = 0.030 * g1 + 0.012 * g2 + 0.0035 * p1
    # Pores: irregular spacing (blue noise by dart throwing), 0.10-0.24 mm wide.
    pts = []
    for p in rng.uniform(0, size_mm, (6000, 2)):
        if all((((p - o + size_mm / 2) % size_mm - size_mm / 2) ** 2).sum() > 0.62**2 for o in pts):
            pts.append(p)
    pts = np.array(pts)
    r = rng.uniform(0.05, 0.12, len(pts))
    dep = rng.uniform(0.25, 1.0, len(pts)) ** 1.5
    d, i = cKDTree(pts, boxsize=size_mm).query(q, workers=-1)
    h -= (0.045 * dep[i] * np.exp(-((d / r[i]) ** 2))).reshape(n, n)
    f = np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) / np.maximum(fx, 0.5) ** 1.1 * (fx < 14)).real
    h += 0.0025 * f / f.std()
    h = np.fft.ifft2(np.fft.fft2(h) * np.exp(-(fx / 26) ** 2)).real  # grooves have soft shoulders
    big = np.pad(h, 4, mode="wrap").astype(np.float32)
    return normal_from_height(big, np.full(big.shape + (2,), size_mm / n, np.float32))[4:-4, 4:-4], h


def eye_textures(out, n=2048):
    """GNM eye UV: centred at (0.5, 0.5), iris geometry radius 0.185, pupil 0.05, eyeball equator ~0.46."""
    rng = np.random.default_rng(3)
    g = (np.arange(n) + 0.5) / n - 0.5
    X, Y = np.meshgrid(g, g)
    r, th = np.hypot(X, Y), np.arctan2(Y, X)
    ring = lambda k, seed: np.interp((th / (2 * np.pi)) % 1, np.arange(k + 1) / k,
                                     (lambda a: np.append(a, a[0]))(np.random.default_rng(seed).standard_normal(k)))
    IR, PU = 0.207, 0.054  # painted iris reaches slightly onto the sclera ring: 11.8 mm visible iris
    t = np.clip((r - PU) / (IR - PU), 0, 1)
    fib = 0
    for k, s, a in ((90, 1, 0.5), (190, 2, 0.5), (360, 3, 0.35)):  # radial stroma, wandering with radius
        w = th + 0.05 * np.sin(6 * t + 3 * ring(24, s + 40))
        ph = (w / (2 * np.pi)) % 1
        val = np.random.default_rng(s).standard_normal(k)
        fib = fib + a * np.interp(ph, np.arange(k + 1) / k, np.append(val, val[0]))
    fib *= np.sin(np.pi * np.clip(t, 0.02, 1)) ** 0.5
    base = np.array([0.034, 0.0150, 0.0080])
    inner = np.array([0.062, 0.0270, 0.0120])
    collar = np.exp(-(((t - 0.30 - 0.03 * ring(40, 9)) / 0.10) ** 2))
    iris = base + (inner - base) * (0.85 * collar + 0.25 * (1 - t))[..., None]
    iris = iris * np.exp(0.33 * fib)[..., None]
    crypt = np.exp(-(((t - 0.45) / 0.14) ** 2)) * np.clip(-ring(30, 12), 0, 2)
    iris *= (1 - 0.18 * crypt)[..., None]
    iris *= (1 - 0.80 * smoothstep(t + 0.006 * ring(40, 14), 0.80, 1.0))[..., None]  # limbal ring
    pupil = 1 - smoothstep(r + 0.0012 * ring(60, 15), PU - 0.004, PU + 0.004)
    iris = iris * (1 - pupil[..., None]) + 0.0025 * pupil[..., None]

    # Sclera: warm off-white, pinker toward the corners, thin branching vessels away from the iris.
    out_t = np.clip((r - IR) / (0.36 - IR), 0, 1)
    horiz = np.abs(np.cos(th))
    white = np.array([0.76, 0.70, 0.645])
    pink = np.array([0.70, 0.46, 0.40])
    k = (0.06 + 0.50 * smoothstep(out_t, 0.35, 1.0) * (0.35 + 0.65 * horiz**2))[..., None]
    scl = white * (1 - k) + pink * k
    ves = np.zeros((n, n), np.float32)
    for _ in range(110):
        ang = rng.choice([0, np.pi]) + rng.normal(0, 0.55)
        rad, wid, st = rng.uniform(0.36, 0.44), rng.uniform(0.7, 2.0), rng.uniform(0.25, 0.8)
        end = rng.uniform(0.225, 0.31)
        p = []
        drift = 0
        while rad > end:
            p.append([(0.5 + rad * np.cos(ang)) * n, (0.5 + rad * np.sin(ang)) * n])
            drift = 0.85 * drift + rng.normal(0, 0.012)
            ang += drift
            rad -= rng.uniform(0.002, 0.005)
        for i in range(len(p) - 1):
            cv2.line(ves, tuple(np.int32(np.array(p[i]) * 8)), tuple(np.int32(np.array(p[i + 1]) * 8)),
                     float(st * (1 - 0.6 * i / len(p))), max(1, int(round(wid * (1 - 0.5 * i / len(p))))), cv2.LINE_AA, 3)
    ves = blur(ves, 1.2)[..., None] * smoothstep(out_t, 0.10, 0.6)[..., None]
    scl = scl * (1 - ves * np.array([0.12, 0.42, 0.42]))
    lim = smoothstep(r + 0.0006 * ring(40, 16), IR - 0.014, IR + 0.014)[..., None]
    full = iris * (1 - lim) + scl * lim
    save_rgb(f"{out}/eye_iris_albedo.png", full.astype(np.float32))
    save_rgb(f"{out}/eye_sclera_albedo.png", full.astype(np.float32))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    t0 = time.time()
    say = lambda s: print(f"[{time.time() - t0:5.1f}s] {s}", flush=True)
    out, out2 = f"{a.dir}/textures", f"{a.dir}/textures_2k"
    os.makedirs(out2, exist_ok=True)
    w = {k: (v.astype(np.float32) if v.dtype == np.float16 else v) for k, v in np.load(f"{a.dir}/_work.npz").items()}
    alb, cov, R, mm, ppm = w["alb"], w["cov"], w["R"], w["mm"], float(w["ppm"])
    rest = np.load(f"{a.dir}/gnm_head_params.npz")["unposed_expression_verts"] * 1000
    *_, G, _ = gnm_topology()
    mole, brow, lips, wd = w["mole"], w["brow"], w["lips"], w["w_detail"]
    x, y, z = R[..., 0], R[..., 1], R[..., 2]
    ctr = lambda g: rest[G[g] > 0.5].mean(0)
    nose, chin, fore = ctr("nose_region"), ctr("chin_region"), ctr("forehead_region")
    eyes = [ctr("right_eye"), ctr("left_eye")]
    tip = rest[G["nose_region"] > 0.5][np.argmax(rest[G["nose_region"] > 0.5, 2])]
    crown = rest[:, 1].max()
    ell = lambda cx, cy, sx, sy: np.exp(-0.5 * (((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2)) * smoothstep(z, 40, 70) * cov
    lip = blur((lips > 0.4).astype(np.float32), 0.35 * ppm)

    # --- element masks -------------------------------------------------------------------------
    tz = np.max([ell(0, fore[1] + 6, 26, 16), ell(0, (nose[1] + eyes[0][1]) / 2, 9, 24), ell(tip[0], tip[1], 13, 9),
                 ell(0, chin[1] + 4, 14, 9), 0.6 * ell(-24, nose[1] - 2, 9, 10), 0.6 * ell(24, nose[1] - 2, 9, 10)], 0)
    tz = np.clip(tz * 1.15, 0, 1) * (1 - lip)
    cheeks = np.maximum(ell(-42, nose[1] - 4, 17, 17), ell(42, nose[1] - 4, 17, 17))
    wing = np.maximum(ell(-17, tip[1] - 3, 6, 7), ell(17, tip[1] - 3, 6, 7))
    redness = np.clip(np.maximum(cheeks, wing) * (1 - lip) * (1 - mole), 0, 1)
    dark = np.max([ell(e[0] - np.sign(e[0]) * 3, e[1] - 11.5, 11, 4.2) for e in eyes], 0) * (1 - w["lid"] * 0.5)
    dark = np.clip(dark * 1.1, 0, 1)

    lg = np.log(np.maximum(alb, 0.003)) @ LUM
    protect = np.clip(np.max([mole * 3, brow * 2, lip * 2, w["lid"] * 2, w["nostril"] * 2, w["sock"] * 2], 0), 0, 1)
    band = blur(lg, 0.12 * ppm) - masked_blur(lg, np.maximum(1 - protect, 0.02) * cov, 0.55 * ppm)[0]
    pw = np.clip(-band / 0.05, 0, 1) * (1 - protect) * cov
    # Transient spots: small, darker or redder than their surroundings, and not one of the crisp dark moles.
    lab = lin_to_lab(alb)
    ref = np.stack([masked_blur(lab[..., i], np.maximum(1 - protect, 0.02) * cov, 2.5 * ppm)[0] for i in range(3)], -1)
    d = np.stack([blur(lab[..., i], 0.35 * ppm) for i in range(3)], -1) - ref
    score = np.maximum(-d[..., 0] / 2.6, d[..., 1] / 2.2)
    keep_small = blur((w["spots"] > 0.3).astype(np.float32) * (d[..., 0] < -4), 0.3 * ppm)
    blem = smoothstep(score, 0.75, 1.3) * (1 - protect) * (1 - np.clip(keep_small * 2, 0, 1)) * (wd > 0.3)
    blem = blur(cv2.dilate(blem, np.ones((3, 3))), 0.25 * ppm) * (1 - np.clip(mole * 3, 0, 1))
    say(f"blemish area {(blem > .3).sum() / (wd > .5).sum():.3f} of photographed skin")

    # --- albedo layers ---------------------------------------------------------------------------
    healed = lab.copy()
    fine = lab - np.stack([blur(lab[..., i], 0.35 * ppm) for i in range(3)], -1)
    healed = healed * (1 - blem[..., None]) + (ref + fine) * blem[..., None]  # keep pore texture, drop the spot
    bare = lab_to_lin(healed)
    save = {"bare_albedo": bare}
    c = healed.copy()
    skin = (1 - protect) * cov
    wide = np.stack([masked_blur(c[..., i], np.maximum(skin, 1e-3), 14 * ppm)[0] for i in range(3)], -1)
    mid = np.stack([masked_blur(c[..., i], np.maximum(skin, 1e-3), 2 * ppm)[0] for i in range(3)], -1)
    tone_mask = skin
    c -= WEAKEN * (mid - wide) * tone_mask[..., None]                               # tone evenness
    base_a = float(np.median(mid[..., 1][(wd > .5) & (skin > .9)]))
    c[..., 1] -= WEAKEN * np.maximum(mid[..., 1] - base_a, 0) * redness             # redness
    dd = np.minimum(mid - wide, 0) * np.array([1, 0, 0]) + (mid - wide) * np.array([0, 1, 1])
    c -= WEAKEN * dd * dark[..., None]                                               # dark circles
    melasma = smoothstep(-(mid - wide)[..., 0], 0.8, 3.0) * smoothstep((mid - wide)[..., 2], -0.5, 1.5) * skin
    c[..., 0] -= WEAKEN * np.minimum(mid - wide, 0)[..., 0] * melasma                # melasma
    c[..., 0] += WEAKEN * pw * np.maximum(-(healed[..., 0] - blur(healed[..., 0], 0.55 * ppm)), 0)  # pores, wrinkles
    c = c * (1 - np.clip(mole * 3, 0, 1))[..., None] + lab * np.clip(mole * 3, 0, 1)[..., None]     # mole untouched
    comp = lab_to_lin(c)
    save["composite_albedo"] = comp
    core = w["core"]
    say(f"mole albedo L*: source {lab[core][:, 0].mean():.2f} composite {lin_to_lab(comp)[core][:, 0].mean():.2f}")

    # --- height -> macro normal --------------------------------------------------------------------
    lgb = np.log(np.maximum(bare, 0.003)) @ LUM
    smooth = masked_blur(lgb, np.maximum(1 - protect, 0.02) * cov, 1.0 * ppm)[0]
    rel = blur(lgb, 0.10 * ppm) - smooth
    h = 0.42 * np.clip(rel, -0.2, 0.12) * wd * (1 - protect) * (1 - 0.5 * w["gloss"])
    h = np.where(h < 0, h * (1 - WEAKEN * pw), h)
    pts = R[cov]
    syn = np.zeros_like(h)
    syn[cov] = 0.007 * noise3(pts, 0.35, 31) + 0.007 * noise3(pts, 0.8, 32) + 0.008 * noise3(pts, 2.2, 33)
    h += syn * (1 - 0.75 * wd) * (1 - np.clip(protect, 0, 1) * 0.7)
    rl = blur(lgb, 0.08 * ppm) - blur(lgb, 0.7 * ppm)                                # photographed lip creases
    h += 0.30 * np.clip(rl, -0.2, 0.05) * lip * wd
    la = np.zeros_like(h)
    lm = lip > 0.01
    lx = np.stack([x[lm] * 1.0, y[lm] * 0.13, z[lm] * 0.13], -1)                      # vertically stretched noise
    la[lm] = -np.abs(noise3(lx, 0.55, 41)) * 0.030 + 0.010 * noise3(lx, 0.25, 42)
    h += la * lip * (1 - 0.4 * wd)
    h += 0.30 * np.clip(-(blur(lg, 0.15 * ppm) - blur(lg, 1.0 * ppm)), 0, 0.25) * np.clip(brow * 1.5, 0, 1)  # brow hair
    md = blur(core.astype(np.float32), 0.7 * ppm)
    h += 0.38 * md + 0.02 * blur(core * np.random.default_rng(1).standard_normal(core.shape).astype(np.float32), 0.25 * ppm) * ppm * 0.25
    h *= cov
    macro = normal_from_height(pad(h, cov), mm)
    macro[~cov] = (0, 0, 1)
    slope = np.degrees(np.arccos(np.clip(macro[..., 2], 0, 1)))
    say(f"macro normal tilt: median {np.median(slope[wd > .5]):.1f} deg, p95 {np.percentile(slope[wd > .5], 95):.1f} deg")
    save_normal(f"{out}/macro_normal.png", macro)
    save_normal(f"{out2}/macro_normal.png", cv2.resize(macro.astype(np.float32), (2048, 2048), interpolation=cv2.INTER_AREA))
    tile, hm = micro_tile()
    save_normal(f"{out}/micro_normal_tile.png", tile)
    save_normal(f"{out2}/micro_normal_tile.png", tile)
    ts = np.degrees(np.arccos(np.clip(tile[..., 2], 0, 1)))
    say(f"micro tile tilt: median {np.median(ts):.1f} deg, p95 {np.percentile(ts, 95):.1f} deg, depth {np.ptp(hm) * 1000:.0f} um")

    # --- roughness, SSS, specular ---------------------------------------------------------------------
    forehead = ell(0, fore[1] + 4, 48, 22) * (1 - tz)
    scalp = smoothstep(y + 0.35 * (90 - z), fore[1] + 30, fore[1] + 52) * cov
    cavity = np.clip(rel / 0.06, -1, 1) * wd + (1 - wd) * np.clip(syn / 0.03, -1, 1)
    mott = np.zeros_like(h)
    mott[cov] = 0.6 * noise3(pts, 1.1, 51) + 0.4 * noise3(pts, 4.5, 52)
    mott = np.clip(mott, -2.2, 2.2)
    rough = 0.532 + (0.482 - 0.532) * forehead + (0.440 - 0.532) * np.clip(tz, 0, 1)
    rough = rough + 0.008 * mott - 0.007 * cavity
    lo = 0.422 + 0.078 * (1 - np.clip(np.maximum(tz, forehead * 0.55), 0, 1))
    rough = np.clip(rough, np.minimum(lo, 0.5), 0.56)
    rough = rough * (1 - lip) + np.clip(0.368 + 0.010 * mott, 0.34, 0.40) * lip
    ears = np.clip(w["ears"], 0, 1)
    warm = np.clip(np.max([cheeks, ears, wing, ell(tip[0], tip[1], 12, 10)], 0), 0, 1)
    sss = 0.315 + 0.085 * warm - 0.040 * np.clip(np.maximum(scalp, forehead), 0, 1) + 0.004 * mott
    sss = np.clip(sss * (1 - lip) + 0.42 * lip, 0.255, 0.42)
    spec = np.clip(0.466 + 0.014 * cavity + 0.012 * tz + 0.004 * mott, 0.43, 0.50)
    grey = {"roughness_map": rough, "sss_weight_map": sss, "specular_map": spec,
            "micro_normal_weight": np.clip(1 - 0.55 * lip - 0.55 * w["lid"] - 0.8 * np.clip(mole * 2, 0, 1), 0.2, 1)}
    masks = {"mole_mask": np.clip(mole, 0, 1), "blemish_mask": np.clip(blem, 0, 1), "redness_mask": redness,
             "dark_circle_mask": dark, "tzone_oil_mask": tz, "pore_wrinkle_mask": pw, "lip_mask": lip,
             "freckle_mask": np.clip(keep_small * 1.5, 0, 1), "melasma_mask": melasma, "tone_evenness_mask": tone_mask}
    fill = np.median(comp[cov & (wd < 0.1)], 0)
    for k, v in save.items():
        v = pad(v, cov) if cov.any() else np.where(cov[..., None], v, fill)
        save_rgb(f"{out}/{k}.png", v)
        save_rgb(f"{out2}/{k}.png", cv2.resize(v, (2048, 2048), interpolation=cv2.INTER_AREA))
    for k, v in grey.items():
        v = pad(v, cov).astype(np.float32)
        save_gray(f"{out}/{k}.png", v, 16)
        save_gray(f"{out2}/{k}.png", cv2.resize(v, (2048, 2048), interpolation=cv2.INTER_AREA), 16)
    for k, v in masks.items():
        v = (v * cov).astype(np.float32)
        save_gray(f"{out}/{k}.png", v)
        save_gray(f"{out2}/{k}.png", cv2.resize(v, (2048, 2048), interpolation=cv2.INTER_AREA))
    eye_textures(out)
    for k in ("eye_iris_albedo", "eye_sclera_albedo"):
        cv2.imwrite(f"{out2}/{k}.png", cv2.imread(f"{out}/{k}.png"))
    Lb, Lc = lin_to_lab(bare), lin_to_lab(comp)
    face = (wd > 0.5) & (skin > 0.9)
    rep = {"weaken_fraction": WEAKEN, "mole_L_bare": float(Lb[core][:, 0].mean()), "mole_L_composite": float(Lc[core][:, 0].mean()),
           "surround_L_composite": float(Lc[(blur(core.astype(np.float32), 3 * ppm) > 0.02) & (mole < 0.01)][:, 0].mean()),
           "tone_lowfreq_std_L_bare": float(mid[..., 0][face].std()), "face_mean_lab_composite": [float(q) for q in Lc[face].mean(0)],
           "blemish_area_pct_of_photo_skin": float(100 * (blem > .3).sum() / (wd > .5).sum()),
           "roughness_mean": {"cheek": float(rough[cheeks > .7].mean()), "tzone": float(rough[tz > .8].mean()),
                              "forehead_side": float(rough[forehead > .3].mean()), "lips": float(rough[lip > .9].mean()),
                              "scalp": float(rough[scalp > .9].mean())},
           "sss_mean": {"cheek": float(sss[cheeks > .7].mean()), "scalp": float(sss[scalp > .9].mean()), "all": float(sss[cov].mean())},
           "runtime_sec": time.time() - t0}
    with open(f"{a.dir}/layers_report.json", "w") as f:
        json.dump(rep, f, indent=2)
    say(json.dumps(rep))


if __name__ == "__main__":
    main()
