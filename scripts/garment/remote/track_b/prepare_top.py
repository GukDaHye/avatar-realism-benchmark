#!/usr/bin/env python3
"""Adapter between a sewn SwiftTailor top and fit_garment.py. CPU, render-python.

  prepare_top.py --stem DIR/name --obj denoised.obj --garment blazer|shirt --out raw.obj --report grade.json

1. Length grading: PatternMaker crops both tops at the waist. The cloth below the armpit is stretched vertically to the garment height below, to a level hem.
2. Sleeve pose: GarmentSewer sews in a 45 degree A-pose, the fitter expects sleeves that hang as in a product photo. Every sleeve is turned down
   about its armhole; edge vectors are rotated and the positions solved from them (least squares), so the cloth bends instead of shearing.
Faces and UVs stay as they are. bake_panels.py reads the grading from the report, so photo and cloth stay aligned.
"""
import argparse
import json
import os
import re
import sys

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bake_panels as bp  # noqa: E402

HEIGHT_CM = {"blazer": 68.0, "shirt": 70.0}  # collar to hem: the photo proportions with a 42-43 cm shoulder
HANG = {"blazer": 9.0, "shirt": 22.0}  # like the photo (axis search of the fitter), but clear of the torso, or the fitter welds the cuffs to it
step = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
for x in ("stem", "obj", "garment", "out", "report"):
    ap.add_argument("--" + x, required=True)
a = ap.parse_args()
HANG_DEG = HANG[a.garment]

lines = open(a.obj).read().split("\n")
iv = [i for i, l in enumerate(lines) if l.startswith("v ")]
v0 = np.array([lines[i].split()[1:4] for i in iv], float)
vt = np.array([l.split()[1:3] for l in lines if l.startswith("vt ")], float)
fc = [[x.split("/") for x in l.split()[1:4]] for l in lines if l.startswith("f ")]
f = np.array([[int(x[0]) for x in t] for t in fc]) - 1
ft = np.array([[int(x[1]) for x in t] for t in fc]) - 1

# Panel and flat position of every vertex, voted by its corners.
lab, flat = np.load(a.stem + "_gim.npz")["label"], np.load(a.stem + "_flat.npz")["flat"]
rc = np.clip((vt * bp.GRID).astype(int), 0, bp.GRID - 1)
near = bp.distance_transform_edt((lab == 0) | (flat[..., 1] < -200), return_distances=False, return_indices=True)
rr, cc = near[0][rc[:, 0], rc[:, 1]], near[1][rc[:, 0], rc[:, 1]]
is_sleeve = np.array([False] + [bool(re.search(r"_sleeve_|_cuff_", n)) for n in bp.NAMES])
corner_sleeve, corner_y = is_sleeve[lab[rr, cc]][ft], flat[rr, cc, 1][ft]

# Weld for the topology only.
tree = cKDTree(v0)
pairs = tree.query_pairs(1e-3, output_type="ndarray")
from scipy.sparse.csgraph import connected_components  # noqa: E402
_, weld = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), (len(v0),) * 2), directed=False)
n = weld.max() + 1
v = np.zeros((n, 3))
v[weld] = v0
F = weld[f]
sv, sc, tv = np.zeros(n), np.zeros(n), np.full(n, np.nan)
np.add.at(sv, F.ravel(), corner_sleeve.ravel()), np.add.at(sc, F.ravel(), 1)
tor = ~corner_sleeve.ravel()
tv[F.ravel()[tor]] = corner_y.ravel()[tor]
frac = sv / np.maximum(sc, 1)
sleeve, seam = frac > 0.5, (frac > 0) & (frac < 1)

# 1. length
c = np.median(v[~sleeve], 0)
seam &= np.abs(v[:, 0] - c[0]) > 8  # the armholes
arm3d, armflat = (float(np.quantile(q[seam & np.isfinite(tv)], 0.02)) for q in (v[:, 1], tv))
H = float(np.ptp(v[~sleeve, 1]))
low = v[~sleeve, 1].min()
k = max(1.0, 1 + (HEIGHT_CM[a.garment] - H) / (arm3d - low))
g = v.copy()
s = ~sleeve & (v[:, 1] < arm3d)
# The predicted hem rides up at the back: every direction around the body gets its own stretch, so that the hem ends level.
end = arm3d - (arm3d - low) * k
az = np.arctan2(v[:, 0] - c[0], v[:, 2] - np.median(v[s, 2]))
bins = ((az[s] + np.pi) / (2 * np.pi) * 72).astype(int) % 72
lo = np.array([np.quantile(v[s][bins == q, 1], 0.002) if (bins == q).any() else np.nan for q in range(72)])
lo = np.where(np.isnan(lo), np.nanmedian(lo), lo)
lo = bp.gaussian_filter1d(lo, 1.5, mode="wrap")
at = np.interp((az[s] + np.pi) / (2 * np.pi) * 72 - 0.5, np.arange(-1, 73), np.r_[lo[-1], lo, lo[0]])
g[s, 1] = arm3d - (arm3d - v[s, 1]) * (arm3d - end) / (arm3d - at)
hem_rise = float(np.ptp(lo))

# 2. sleeves
e = np.unique(np.sort(F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1), axis=0)
e = e[e[:, 0] != e[:, 1]]
theta, rigid = np.zeros(n), g.copy()
rep = {"height_cm_predicted": round(H, 1), "height_cm_after": round(H + (k - 1) * (arm3d - low), 1), "hem_unevenness_cm_predicted": round(hem_rise, 1), "stretch_below_armpit": round(k, 3), "armpit_flat_y_cm": round(armflat, 2), "armpit_3d_y_cm": round(arm3d, 2)}
for sg, name in ((1, "left"), (-1, "right")):
    side = np.sign(v[:, 0] - c[0]) == sg
    S, ring = sleeve & side, seam & side
    p = v[ring].mean(0)
    far = v[S][np.argsort(-np.abs(v[S, 0] - p[0]))[: max(50, S.sum() // 30)]].mean(0)
    d = (far - p)[:2] / np.linalg.norm((far - p)[:2])
    now = np.degrees(np.arctan2(abs(d[0]), -d[1]))
    t = (v[:, :2] - p[:2]) @ d
    theta[S] = -sg * np.radians(now - HANG_DEG) * step((t[S] + 3) / 11)
    r_ = g[S, :2] - p[:2]
    co, si = np.cos(theta[S]), np.sin(theta[S])
    rigid[S, 0], rigid[S, 1] = p[0] + co * r_[:, 0] - si * r_[:, 1], p[1] + si * r_[:, 0] + co * r_[:, 1]
    rep[f"{name}_sleeve_deg_from_vertical"] = [round(float(now), 1), HANG_DEG]
i, j = e.T
th = (theta[i] + theta[j]) / 2
E = g[i] - g[j]
R = np.c_[np.cos(th) * E[:, 0] - np.sin(th) * E[:, 1], np.sin(th) * E[:, 0] + np.cos(th) * E[:, 1], E[:, 2]]
free = sleeve & (theta != 0)
W = coo_matrix((np.ones(2 * len(e)), (np.r_[i, j], np.r_[j, i])), (n, n)).tocsr()
L = diags(np.asarray(W.sum(1)).ravel()) - W
b = np.zeros((n, 3))
np.add.at(b, i, R), np.add.at(b, j, -R)
A = L[free]
q = g.copy()
q[free] = splu((A[:, free] + 1e-4 * diags(np.ones(free.sum()))).tocsc()).solve(b[free] - A[:, ~free] @ g[~free] + 1e-4 * rigid[free])  # cuffs that are not sewn on keep the plain rotation
new = q[weld]
for i_, p in zip(iv, new):
    lines[i_] = "v %.5f %.5f %.5f" % tuple(p)
open(a.out, "w").write("\n".join(lines))
l0, l1 = np.linalg.norm(E, axis=1), np.linalg.norm(q[i] - q[j], axis=1)
m = free[i] & free[j] & (l0 > 0.05)
rep["sleeve_edge_length_ratio_p5_p95"] = [round(float(x), 3) for x in np.quantile(l1[m] / l0[m], [0.05, 0.95])]
json.dump(rep, open(a.report, "w"), indent=1)
print(json.dumps(rep))
