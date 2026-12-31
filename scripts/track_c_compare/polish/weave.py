#!/usr/bin/env python3
"""Seamless 512 px textile tiles: normal (OpenGL +Y) and metallic-roughness (G roughness, B metallic = 0). Everything is built from periodic functions and
periodic (FFT) noise, so the left/right and top/bottom borders continue exactly. One tile is TILE metres of cloth; the GLB repeats it with KHR_texture_transform.
  weave.py       -> outputs/build/weave/*.png, weave.json (border check, tilt, roughness range), sheet.png"""
import json
import os

import common as co
import numpy as np
from PIL import Image

S = 512
# repeat per metre of cloth (TEXCOORD_1 is in metres), threads per tile, target slope, roughness range
KNIT = dict(repeat=72, wales=12, courses=14)          # 13.9 mm per tile: 8.6 wales/cm, a midweight jersey seen slightly enlarged
TWILL = {"trouser": dict(repeat=76, ends=28), "blazer": dict(repeat=68, ends=24)}      # 13.2 and 14.7 mm per tile, 21 and 16 ends/cm
RIB = dict(repeat=70, ribs=6, courses=16)

yy, xx = (np.mgrid[0:S, 0:S] + 0.5) / S
_k = np.hypot(*np.meshgrid(np.fft.fftfreq(S) * S, np.fft.fftfreq(S) * S))


def noise(cut, seed):
    f = np.fft.fft2(np.random.default_rng(seed).normal(0, 1, (S, S)))
    a = np.real(np.fft.ifft2(f * np.exp(-(_k / cut) ** 2)))
    return a / a.std()


def normal(h, p95):
    """Height -> normal map, scaled so that 95 % of the texels tilt less than p95 degrees."""
    gx, gy = ((np.roll(h, -1, k) - np.roll(h, 1, k)) for k in (1, 0))
    t = np.hypot(gx, gy)
    s = np.tan(np.radians(p95)) / np.percentile(t, 95)
    n = np.dstack([-gx * s, gy * s, np.ones_like(h)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    n[..., :2] -= n[..., :2].mean((0, 1))                              # no overall tilt when the tile is averaged at a distance
    return n / np.linalg.norm(n, axis=2, keepdims=True)


def jersey():
    """Face of single jersey: every wale is a chain of V loops; the two legs of a loop are round yarns that lean towards each other."""
    u, v = xx * KNIT["wales"] + 0.018 * noise(8, 1), yy * KNIT["courses"] + 0.03 * noise(10, 2)
    f = u % 1 - 0.5
    leg = np.sqrt(np.clip(1 - ((np.abs(f) - 0.245) / 0.235) ** 2, 0, 1))                         # yarn cross-section, dark groove between wales and in the middle of the V
    loop = 0.5 + 0.5 * np.cos(2 * np.pi * (v - 1.5 * np.abs(f)))
    ply = 0.5 + 0.5 * np.cos(2 * np.pi * (3 * v + 2.0 * np.abs(f)))                               # twist of the yarn
    return leg * (0.34 + 0.66 * loop ** 0.7) + 0.05 * ply * leg + 0.035 * noise(70, 3)


def rib():
    u, v = xx * RIB["ribs"], yy * RIB["courses"]
    f = np.abs(np.sin(np.pi * u))
    return 1.5 * f ** 0.6 + 0.35 * f * (0.5 + 0.5 * np.cos(2 * np.pi * (v - 0.8 * np.abs(u * 2 % 1 - 0.5)))) + 0.03 * noise(60, 4)


def twill(n, seed):
    """2/2 twill: warp yarn i lies over two weft yarns and under two, shifted by one from yarn to yarn: diagonal ribs."""
    u, v = xx * n + 0.05 * noise(10, seed), yy * n + 0.05 * noise(10, seed + 1)
    i, j = np.floor(u), np.floor(v)
    fu, fv = u - i - 0.5, v - j - 0.5
    round_ = lambda t: np.sqrt(np.clip(1 - (t / 0.52) ** 2, 0, 1))
    wave = lambda a: 0.5 + 0.5 * np.clip(1.5 * np.cos(np.pi / 2 * (a - 0.5)), -1, 1)             # 1 where the yarn floats on top, period 4
    warp = round_(fu) * (0.35 + 0.65 * wave((v + i) % 4))
    weft = round_(fv) * (0.35 + 0.65 * wave((u + j + 2.0) % 4))
    fibre = 0.05 * np.cos(2 * np.pi * (3 * v + u)) * (warp > weft) + 0.05 * np.cos(2 * np.pi * (3 * u + v)) * (warp <= weft)
    return np.maximum(warp, weft) + fibre + 0.05 * noise(80, seed + 2)


def rough(h, lo, hi, seed):
    """Yarn crests are a little smoother than the fuzzy grooves; mean in the middle of lo..hi."""
    r = np.argsort(np.argsort(h.ravel())).reshape(h.shape) / h.size
    a = 0.75 * (1 - r) + 0.25 * (0.5 + 0.18 * noise(40, seed))
    a = (a - a.min()) / np.ptp(a)
    return lo + (hi - lo) * a


def border(a):
    """Step across the border when the tile repeats, over the median step of 60 tiles cut 3-62 px short (known not to continue), columns and rows. Well below 1 = seamless."""
    a = a.astype(float).reshape(S, S, -1)
    step = lambda k, n: np.abs(np.take(a, 0, k) - np.take(a, n, k)).mean()
    return [round(float(step(k, S - 1) / np.median([step(k, S - 1 - c) for c in range(3, 63)])), 3) for k in (1, 0)]


def main():
    o = f"{co.OUT}/weave"
    os.makedirs(o, exist_ok=True)
    out, info = {}, {}
    for name, h, p95, (lo, hi), rep in (("jersey", jersey(), 38, (0.86, 0.94), KNIT["repeat"]), ("rib", rib(), 40, (0.86, 0.94), RIB["repeat"]),
                                        ("twill_trouser", twill(TWILL["trouser"]["ends"], 11), 36, (0.80, 0.90), TWILL["trouser"]["repeat"]), ("twill_blazer", twill(TWILL["blazer"]["ends"], 21), 36, (0.80, 0.90), TWILL["blazer"]["repeat"])):
        h = np.roll(h, (9, 10), (0, 1))                                                         # the border runs over a yarn, not along a groove
        n, r = normal(h, p95), rough(h, lo + 0.002, hi - 0.002, 7)
        N = np.round((n * 0.5 + 0.5) * 255).astype(np.uint8)
        R = np.dstack([np.full((S, S), 255, np.uint8), np.round(r * 255).astype(np.uint8), np.zeros((S, S), np.uint8)])
        Image.fromarray(N).save(f"{o}/{name}_normal.png", optimize=True), Image.fromarray(R).save(f"{o}/{name}_mr.png", optimize=True)
        t = np.degrees(np.arccos(np.clip(n[..., 2], -1, 1)))
        info[name] = dict(px=S, repeat_per_m=rep, tile_mm=round(1000 / rep, 2), border_step_over_cut_tiles_normal=border(N), border_step_over_cut_tiles_roughness=border(R[..., 1]), tilt_deg_p50_p95=np.percentile(t, [50, 95]).round(1).tolist(),
                          roughness_min_mean_max=[round(float(f(R[..., 1] / 255)), 4) for f in (np.min, np.mean, np.max)], bytes=[os.path.getsize(f"{o}/{name}_{k}.png") for k in ("normal", "mr")])
        l = np.clip(n @ np.array([-0.62, 0.55, 0.56]), 0, 1)
        out[name] = np.tile(l, (2, 2))
    Image.fromarray((np.concatenate(list(out.values()), 1) * 255).astype(np.uint8)).save(f"{o}/sheet.png")
    json.dump(info, open(f"{o}/weave.json", "w"), indent=1)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
