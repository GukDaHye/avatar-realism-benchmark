#!/usr/bin/env python3
"""Quick CPU look at raw SwiftTailor results: pattern SVG/PNG, flat front/back depth-shaded view, silhouette IoU with the photo.

  render-python preview.py <dir with <name>/<name>.obj> --out sheet.png
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np

GB = "/home/higgs/garment-bench"
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("dir")
ap.add_argument("--out", required=True)
a = ap.parse_args()
H = 420


def load(p):
    v, f = [], []
    for l in open(p):
        if l.startswith("v "):
            v.append(l.split()[1:4])
        elif l.startswith("f "):
            f.append([x.split("/")[0] for x in l.split()[1:4]])
    return np.array(v, float), np.array(f, int) - 1


def shade(v, f, sgn, h=H):
    """Painter's algorithm, orthographic from +Z (sgn 1) or -Z."""
    s = (h - 10) / np.ptp(v[:, 1])
    x = v[:, 0] * sgn
    p = np.c_[(x - (x.max() + x.min()) / 2) * s + h * 0.6, (v[:, 1].max() - v[:, 1]) * s + 5]
    z = v[:, 2] * sgn
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    c = 60 + 180 * np.abs(n[:, 2] * 0.8 + n[:, 1] * 0.3 * np.sign(n[:, 2])) ** 1.0
    im = np.full((h, int(h * 1.2), 3), 25, np.uint8)
    for i in np.argsort(z[f].mean(1)):
        cv2.fillConvexPoly(im, np.round(p[f[i]] * 8).astype(np.int32), (float(c[i]),) * 3, shift=3)
    return im


rows, res = [], {}
for obj in sorted(glob.glob(f"{a.dir}/*/*.obj")):
    if obj.endswith("_boxmesh.obj"):
        continue
    stem = obj[:-4]
    name = os.path.basename(stem)
    v, f = load(obj)
    tiles = [shade(v, f, 1), shade(v, f, -1)]
    pat = next(iter(glob.glob(stem + "_pattern.png")), None)
    if pat:
        q = cv2.imread(pat, cv2.IMREAD_UNCHANGED)
        if q.shape[2] == 4:
            al = q[..., 3:] / 255
            q = (q[..., :3] * al + 255 * (1 - al)).astype(np.uint8)
        s = min(H / q.shape[0], 620 / q.shape[1])
        q = cv2.resize(q, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        t = np.full((H, 620, 3), 255, np.uint8)
        t[:q.shape[0], :q.shape[1]] = q
        tiles.append(t)
    r = np.hstack(tiles)
    spec = json.load(open(stem + "_specification.json"))["pattern"]
    size = np.ptp(v, 0).round(1).tolist()
    e = np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
    res[name] = {"triangles": len(f), "size_cm": size, "panels": sorted(spec["panels"]), "stitches": len(spec.get("stitches", []))}
    cv2.putText(r, f"{name}  {len(f)} tris  {size} cm  {len(spec['panels'])} panels", (8, 16), 0, 0.5, (0, 160, 255), 1, cv2.LINE_AA)
    rows.append(r)
w = max(r.shape[1] for r in rows)
cv2.imwrite(a.out, np.vstack([cv2.copyMakeBorder(r, 0, 4, 0, w - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]))
json.dump(res, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
print(json.dumps(res))
