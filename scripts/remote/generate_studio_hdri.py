#!/usr/bin/env python3
"""Deterministic neutral studio HDRI (equirectangular, float32 EXR). Needs numpy + bpy, CPU only.

R=G=B everywhere: the light IS the white point (a white-balanced 5600K softbox set),
so it adds no tint. Directions are in Blender world space; the subject faces -Y and
subject-left is +X. "Right" below means viewer's right for a front camera (+X).
"""
import argparse
import hashlib
import json
import os

import numpy as np

AMBIENT = 0.18
# name, azimuth deg (0 = front, + = viewer right), elevation deg, half-size az/el deg, edge sigma deg, radiance
LIGHTS = [
    ("key_softbox", 42, 38, 20, 16, 7, 6.0),
    ("fill_softbox", -48, 22, 20, 16, 7, 3.3),  # 55 % of key
    ("rim_left", -148, 48, 11, 16, 5, 3.6),
    ("rim_right", 148, 48, 11, 16, 5, 3.6),
    ("catchlight_key", 20, 26, 2.0, 2.0, 0.6, 45.0),
    ("catchlight_fill", -24, 18, 1.4, 1.4, 0.5, 25.0),
]


def build(w=2048, h=1024):
    # Inverse of Cycles' direction_to_equirectangular: u = 0.5 - atan2(y, x)/2pi, v = 0.5 + elevation/pi.
    phi = -((np.arange(w) + 0.5) / w - 0.5) * 2 * np.pi
    el = ((np.arange(h) + 0.5) / h - 0.5) * np.pi  # row 0 = bottom, Blender's pixel order
    phi, el = np.meshgrid(phi, el)
    d = np.stack([np.cos(el) * np.cos(phi), np.cos(el) * np.sin(phi), np.sin(el)], -1)
    # Slightly brighter ceiling than floor: studio bounce.
    img = AMBIENT * (0.85 + 0.25 * d[..., 2])
    for _, az, elv, haz, hel, sig, rad in LIGHTS:
        a, e = np.radians(az), np.radians(elv)
        c = np.array([np.cos(e) * np.sin(a), -np.cos(e) * np.cos(a), np.sin(e)])
        right = np.array([np.cos(a), np.sin(a), 0.0])
        up = np.cross(c, right)
        up *= np.sign(up[2])
        fwd = d @ c
        x = np.degrees(np.arctan2(d @ right, fwd))
        y = np.degrees(np.arctan2(d @ up, np.hypot(fwd, d @ right)))
        ox = np.maximum(np.abs(x) - haz, 0)
        oy = np.maximum(np.abs(y) - hel, 0)
        img += rad * np.exp(-(ox**2 + oy**2) / (2 * sig**2)) * (fwd > 0)
    # Normalise so a white Lambertian surface facing the front camera has radiance 1.
    solid = np.cos(el) * (np.pi / h) * (2 * np.pi / w)
    img /= (img * np.maximum(-d[..., 1], 0) * solid).sum() / np.pi
    return img.astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="assets/hdri/neutral_studio.exr")
    ap.add_argument("--width", type=int, default=2048)
    a = ap.parse_args()
    w, h = a.width, a.width // 2
    lum = build(w, h)
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., :3] = lum[..., None]

    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    im = bpy.data.images.new("neutral_studio", w, h, float_buffer=True, is_data=True)
    im.pixels.foreach_set(rgba.ravel())
    s = bpy.context.scene.render.image_settings
    s.file_format, s.color_mode, s.color_depth, s.exr_codec = "OPEN_EXR", "RGB", "32", "ZIP"
    out = os.path.abspath(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    im.file_format = "OPEN_EXR"
    bpy.context.scene.view_settings.view_transform = "Raw"
    im.save_render(out, scene=bpy.context.scene)

    back = bpy.data.images.load(out)
    back.colorspace_settings.name = "Non-Color"
    px = np.empty(w * h * 4, np.float32)
    back.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)[..., :3]
    err = float(np.abs(px - rgba[..., :3]).max())
    if err > 1e-3:
        raise SystemExit(f"EXR round trip mismatch: {err}")
    info = {"path": out, "size": [w, h], "pixel_sha256": hashlib.sha256(lum.tobytes()).hexdigest(),
            "white_balance_k": 5600, "max_channel_spread": float(np.ptp(px, axis=2).max()),
            "radiance_min": float(lum.min()), "radiance_max": float(lum.max()),
            "fill_to_key_ratio": LIGHTS[1][6] / LIGHTS[0][6], "lights": [l[0] for l in LIGHTS]}
    with open(os.path.splitext(out)[0] + ".json", "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
