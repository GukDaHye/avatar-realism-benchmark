#!/usr/bin/env python3
"""Remove the pixel-scale noise of the predicted geometry image: Taubin smoothing (no shrinkage) of an OBJ. Faces and UVs stay as they are.

  render-python denoise_obj.py in.obj out.obj [--rounds 30]

Open edges are smoothed along themselves only, so hems, cuffs and necklines keep their place.
"""
import argparse
import json

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("src")
ap.add_argument("dst")
ap.add_argument("--rounds", type=int, default=30)
a = ap.parse_args()
lines = open(a.src).read().split("\n")
iv = [i for i, l in enumerate(lines) if l.startswith("v ")]
v = np.array([lines[i].split()[1:4] for i in iv], float)
f = np.array([[x.split("/")[0] for x in l.split()[1:4]] for l in lines if l.startswith("f ")], int) - 1
# Stitching errors of the predicted mesh: a few triangles span centimetres between panels that do not touch (normal edge: 0.2 cm).
torn = np.linalg.norm(v[f] - v[np.roll(f, 1, 1)], axis=2).max(1) > 2.5
fl = [i for i, l in enumerate(lines) if l.startswith("f ")]
for i in np.flatnonzero(torn):
    lines[fl[i]] = "# torn"
# Parts that the stitching left unattached (small cuff pieces) would float around the wrist.
_, part = connected_components(coo_matrix((np.ones(2 * (~torn).sum()), (np.r_[f[~torn, 0], f[~torn, 1]], np.r_[f[~torn, 1], f[~torn, 2]])), (len(v),) * 2), directed=False)
size = np.bincount(part[f[~torn, 0]], minlength=part.max() + 1)
loose = ~torn & (size[part[f[:, 0]]] < 0.1 * size.max())
for i in np.flatnonzero(loose):
    lines[fl[i]] = "# loose"
f = f[~torn & ~loose]
e, n = np.unique(np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1), axis=0, return_counts=True)
rim = np.zeros(len(v), bool)
rim[e[n == 1]] = True
use = (n == 1) | ~(rim[e].any(1))  # rim vertices see rim neighbours only
half = (n > 1) & (rim[e].sum(1) == 1)  # inner vertices still see the rim
i, j = e[use].T
inner, edge = np.where(rim[e[half]][:, 0], e[half][:, 1], e[half][:, 0]), np.where(rim[e[half]][:, 0], e[half][:, 0], e[half][:, 1])
A = coo_matrix((np.ones(2 * len(i) + len(inner)), (np.r_[i, j, inner], np.r_[j, i, edge])), (len(v),) * 2).tocsr()
deg = np.asarray(A.sum(1)).ravel()
M = diags(1 / np.maximum(deg, 1)) @ A
q = v.copy()
# Open edges follow the pixels of the geometry image like stairs: straighten them first, then let the cloth next to them follow.
i, j = e[n == 1].T
B = coo_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), (len(v),) * 2).tocsr()
db = np.asarray(B.sum(1)).ravel()
line = db == 2  # loop vertices only
for _ in range(40):
    q[line] += 0.5 * ((B @ q)[line] / 2 - q[line])
for _ in range(20):
    x = ~rim & (deg > 0)
    q[x] += 0.5 * ((M @ q)[x] - q[x]) * (np.asarray(A @ (np.linalg.norm(q - v, axis=1) > 1e-3).astype(float)).ravel()[x] > 0)[:, None]
for _ in range(a.rounds):
    for k in (0.5, -0.53):
        q = q + k * np.where(deg[:, None] > 0, M @ q - q, 0)
for i, p in zip(iv, q):
    lines[i] = "v %.5f %.5f %.5f" % tuple(p)
open(a.dst, "w").write("\n".join(lines))
d = np.linalg.norm(q - v, axis=1)
print(json.dumps({"torn_faces_removed": int(torn.sum()), "loose_faces_removed": int(loose.sum()), "rounds": a.rounds, "moved_cm_p50_p95_max": [round(float(x), 3) for x in np.quantile(d, [0.5, 0.95, 1])]}))
