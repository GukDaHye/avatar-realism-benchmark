#!/usr/bin/env python3
"""Neutral 5600K studio HDRI for a WHITE tee: one soft key from the side and above, weak fill, slight rim. CPU, render-python.

It reuses the generator of the first benchmark with another light table. The key is 13 times the radiance of the (larger) fill,
instead of 1.8 times, so that white folds get a shadow side. LEVEL was set by eye and by the garment's luminance: 0.62 shows white
cotton (sRGB 0.86) as mid grey, 1.15 washes out the skin.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "remote"))
import generate_studio_hdri as g  # noqa: E402

LEVEL = 1.0  # radiance of a white Lambertian surface facing the front camera
g.AMBIENT = 0.10
g.LIGHTS = [  # name, azimuth, elevation, half-size az/el, edge sigma (deg), radiance
    ("key_softbox", 52, 38, 11, 10, 5, 17.0),
    ("fill_softbox", -50, 18, 22, 18, 9, 1.3),
    ("rim_left", -145, 42, 13, 13, 6, 7.0),
    ("rim_right", 150, 45, 11, 14, 6, 2.6),
    ("back_fill", 180, 20, 25, 14, 10, 0.7),
]
_build = g.build
g.build = lambda w=2048, h=1024: (_build(w, h) * LEVEL).astype(np.float32)

if __name__ == "__main__":
    g.main()
