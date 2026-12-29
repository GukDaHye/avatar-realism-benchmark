#!/usr/bin/env python3
"""Overlay of the photo regions used by bake_panels.py (torso side lines, sleeve strips) plus the synthetic cloth.  debug_regions.py out.png"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bake_panels as bp  # noqa: E402

meta, rows = json.load(open(f"{bp.SHARED}/garment_meta.json")), []
for g in ("blazer", "shirt", "skirt"):
    row = []
    for v in ("front", "back"):
        p = bp.Photo(g, v, meta)
        im = p.rgb.copy()
        for b in np.linspace(-1, 1, 9):
            t = p.ty if p.sleeved else p.y0
            y = np.r_[np.arange(p.y0, t), p.down(t, np.linspace(0, 1, 200), np.full(200, b))]
            x, y = p.torso_xy(y, np.full(len(y), b))
            cv2.polylines(im, [np.c_[x, y].astype(np.int32)], False, (0, 0.9, 1), 2)
        for j in range(2) if p.sleeved else []:
            for b in (-1, 0, 1):
                t = np.linspace(0, 1, 60)
                x, y = p.sleeve_xy(j, t, np.full(60, float(b)))
                cv2.polylines(im, [np.c_[x, y].astype(np.int32)], False, (1, 0.4, 0) if b < 1 else (0, 0, 1), 3)
            for t in np.linspace(0, 1, 9):
                x, y = p.sleeve_xy(j, np.full(2, t), np.array([-1.0, 1.0]))
                cv2.polylines(im, [np.c_[x, y].astype(np.int32)], False, (1, 0.4, 0), 2)
        row.append(cv2.resize(im[p.y0 - 40:p.y1 + 40], (560, 520)))
        if v == "front":
            q, _ = bp.quilt(p, 520, 520, np.random.default_rng(0))
            row.append(q)
    rows.append(np.hstack(row))
cv2.imwrite(sys.argv[1], np.clip(np.vstack(rows) * 255, 0, 255).astype(np.uint8))
