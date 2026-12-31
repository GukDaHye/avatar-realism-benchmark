#!/usr/bin/env python3
"""studio_raking.hdr: neutral 5600 K studio as Radiance RGBE, 768 x 384, run-length coded.
<model-viewer> keeps the environment fixed to the model while the camera moves. One key would therefore leave the back in the dark. The room has the same raking key twice,
point-symmetric about the vertical axis: whoever stands in front or behind sees ONE softbox from the upper left; the other one is behind the garment and only rims it."""
import json
import sys

import common as co
import numpy as np

W, H = 768, 384
LEVEL = float(sys.argv[2]) if len(sys.argv) > 2 else 0.42
KEY_AZ, KEY_EL, KEY_HALF = 64.0, 42.0, (17.0, 15.0)      # degrees left of the viewer, above the horizon, half size of the softbox
KEY, FILL, WALL, FLOOR, RIM = [LEVEL * x for x in (60.0, 2.3, 0.115, 0.07, 2.2)]


def direction():
    v, u = (np.mgrid[0:H, 0:W] + 0.5) / [[[H]], [[W]]]
    el, ph = np.pi * (0.5 - v), 2 * np.pi * (u - 0.5)
    return np.stack([np.cos(el) * np.cos(ph), np.sin(el), np.cos(el) * np.sin(ph)], -1), el   # three.js: u = atan2(z, x) / 2 pi + 0.5


def towards(az, el):
    """az: degrees from the front (+Z) to the viewer's left (-X)."""
    a, e = np.radians(az), np.radians(el)
    return np.array([-np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])


def box(d, az, el, ha, he, soft=4.0):
    c = towards(az, el)
    r = np.cross([0, 1, 0], c)
    r /= np.linalg.norm(r)
    u = np.cross(c, r)
    f = d @ c
    x, y = np.degrees(np.arctan2(d @ r, f)), np.degrees(np.arctan2(d @ u, f))
    s = lambda t, h: 1 / (1 + np.exp((np.abs(t) - h) / soft * 2.5))
    return s(x, ha) * s(y, he) * (f > 0)


def room(d, el, key=True, rest=True):
    neutral, cool = np.array([1.0, 1.0, 1.0]), np.array([0.94, 0.985, 1.06])
    L = np.zeros(d.shape)
    for back in (0, 180):
        if key:
            L += KEY * box(d, KEY_AZ + back, KEY_EL, *KEY_HALF)[..., None] * neutral
        if rest:
            L += FILL * box(d, -58 + back, 12, 34, 26, 9)[..., None] * neutral                 # large, weak, opposite side
            L += RIM * box(d, 104 + back, 20, 5, 34, 3)[..., None] * cool                      # narrow cool strip: edge of the silhouette
    if rest:
        L += (FLOOR + (WALL - FLOOR) * (0.5 + 0.5 * np.sin(el)))[..., None] * neutral
    return L


def irradiance(L, d, el, n):
    w = np.cos(el) * (np.pi / H) * (2 * np.pi / W)
    return float((L[..., 1] * np.clip(d @ n, 0, None) * w).sum() / np.pi)


def rgbe(L):
    m = L.max(2)
    f, e = np.frexp(m)
    s = np.where(m > 1e-32, f * 256 / np.maximum(m, 1e-32), 0)
    return np.dstack([np.clip(L * s[..., None], 0, 255).astype(np.uint8), np.where(m > 1e-32, e + 128, 0).astype(np.uint8)])


def rle(row):
    out, i, n = bytearray(), 0, len(row)
    while i < n:
        j = i
        while j + 1 < n and row[j + 1] == row[i] and j - i < 126:
            j += 1
        if j - i >= 3:
            out += bytes([128 + j - i + 1, row[i]])
            i = j + 1
            continue
        k = i
        while k < n and k - i < 128 and not (k + 3 < n and row[k] == row[k + 1] == row[k + 2] == row[k + 3]):
            k += 1
        out += bytes([k - i]) + bytes(row[i:k])
        i = k
    return out


def main():
    d, el = direction()
    L = room(d, el)
    q = rgbe(L)
    b = bytearray(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n" + f"-Y {H} +X {W}\n".encode())
    for y in range(H):
        b += bytes([2, 2, W >> 8, W & 255])
        for c in range(4):
            b += rle(q[y, :, c].tolist())
    open(sys.argv[1], "wb").write(b)
    k, r = room(d, el, rest=False), room(d, el, key=False)
    left, right, front = towards(KEY_AZ, KEY_EL), towards(-58, 12), towards(0, 0)
    fill = room(d, el, key=False)
    info = dict(px=[W, H], bytes=len(b), white_point_K=5600, neutral_rgb_ratio=(L.sum((0, 1)) / L[..., 1].sum()).round(4).tolist(), key_azimuth_left_deg=KEY_AZ, key_elevation_deg=KEY_EL, key_half_size_deg=KEY_HALF, key_copies="same key turned by 180 degrees for the back view",
                irradiance=dict(facing_key=round(irradiance(L, d, el, left), 4), facing_viewer=round(irradiance(L, d, el, front), 4), facing_fill=round(irradiance(L, d, el, right), 4), key_alone_facing_key=round(irradiance(k, d, el, left), 4), fill_and_room_facing_fill=round(irradiance(fill, d, el, right), 4)))
    info["fill_over_key"] = round(info["irradiance"]["fill_and_room_facing_fill"] / info["irradiance"]["key_alone_facing_key"], 4)
    json.dump(info, open(f"{co.OUT}/hdr.json", "w"), indent=1)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
