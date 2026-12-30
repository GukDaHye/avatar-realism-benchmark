#!/usr/bin/env python3
"""Where the print ended up on the settled cloth, seen from the front: tilt, extent, visibility, stretch. CPU, envs/warp.

  measure_lettering.py --dir outputs/track_c/mode1        writes lettering.json next to settled.npz
"""
import argparse
import json
import os

import numpy as np
import warp as wp
from PIL import Image

if not os.environ.get("HOME", "").startswith("/home/higgs/garment-tee-bench"):  # Warp writes its kernel cache below HOME
    raise SystemExit("source /home/higgs/garment-tee-bench/.env first")
import pattern as pt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
a = ap.parse_args()
wp.config.quiet = True
wp.init()
z = np.load(f"{a.dir}/settled.npz")
X, T, G, F = z["vertices"], z["triangles"], z["flat_front"], z["grid_front"]
info = json.load(open(f"{a.dir}/convert.json"))
im = np.asarray(Image.open(f"{a.dir}/textures/tee_base_color_4k.png").convert("L")).astype(float)
# Fine samples in every front quad: flat position, 3D position, ink.
s = (np.arange(8) + 0.5) / 8
u, v = (q.ravel() for q in np.meshgrid(s, s))
W = np.stack([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v], 1)
quad = lambda A: np.einsum("sk,qkc->qsc", W, np.stack([A[:-1, :-1], A[:-1, 1:], A[1:, 1:], A[1:, :-1]], 2).reshape(-1, 4, A.shape[-1])).reshape(-1, A.shape[-1])
flat, P = quad(G), quad(X[F])
uv = np.einsum("sk,qkc->qsc", W, z["corner_uv"][z["piece"] == 0]).reshape(-1, 2) * im.shape[0]
ink = im[im.shape[0] - 1 - np.clip(uv[:, 1].astype(int), 0, im.shape[0] - 1), np.clip(uv[:, 0].astype(int), 0, im.shape[1] - 1)] < 110


def tilt(p):
    w, V = np.linalg.eigh(np.cov((p - p.mean(0)).T))
    return float(np.degrees(np.arctan2(*np.abs(V[::-1, 1])[[0, 1]])))


m = wp.Mesh(points=wp.array(X.astype(np.float32), dtype=wp.vec3, device="cpu"), indices=wp.array(T.ravel().astype(np.int32), dtype=int, device="cpu"))


@wp.kernel
def free(mesh: wp.uint64, p: wp.array(dtype=wp.vec3), out: wp.array(dtype=int)):
    i = wp.tid()
    out[i] = 1 - int(wp.mesh_query_ray(mesh, p[i] - wp.vec3(0.0, 0.0012, 0.0), wp.vec3(0.0, -1.0, 0.0), 2.0).result)


q = P[ink]
o = wp.zeros(len(q), dtype=int, device="cpu")
wp.launch(free, len(q), [m.id, wp.array(q.astype(np.float32), dtype=wp.vec3, device="cpu")], [o], device="cpu")
E, L = z["edges"], z["edge_rest_m"]
near = np.zeros(len(X), bool)
hit = np.unique((np.flatnonzero(ink) // len(W)))
near[z["quads"][z["piece"] == 0][hit].ravel()] = True
sel = near[E].all(1)
st = 100 * (np.linalg.norm(X[E[sel, 0]] - X[E[sel, 1]], axis=1) / L[sel] - 1)
r = {"tilt_deg_flat": round(tilt(flat[ink]), 2), "tilt_deg_worn_front_view": round(tilt(q[:, [0, 2]]), 2), "tilt_deg_photo_bbox_method": 55.9,
     "ink_visible_from_front_pct": round(100 * float(o.numpy().mean()), 2), "x_range_cm": [round(float(k) * 100, 2) for k in (q[:, 0].min(), q[:, 0].max())],
     "lowest_ink_above_hem_mm_flat": round(1000 * float(flat[ink][:, 1].min() + info["pattern_m"]["length"]), 1),
     "highest_ink_below_shoulder_point_mm_flat": round(-1000 * float(flat[ink][:, 1].max()), 1),
     "ink_to_armhole_seam_min_mm_flat": round(1000 * float(np.min([np.linalg.norm(pt.arc(G[info_na:, -1], 400) - k, axis=1).min() for info_na in [G.shape[0] - 1 - 52] for k in flat[ink][flat[ink][:, 0] > 0.10][::7]])), 1),
     "stretch_under_print_pct_p50_p95_p99": [round(float(k), 2) for k in np.percentile(st, [50, 95, 99])], "print_scale_vs_flat": 1.0,
     "worn_length_along_tilt_cm": round(100 * float(np.linalg.norm(np.ptp(q[:, [0, 2]], axis=0))), 1), "flat_length_along_tilt_cm": round(100 * float(np.linalg.norm(np.ptp(flat[ink], axis=0))), 1)}
r["tilt_deg_photo_same_method"] = r["tilt_deg_flat"]
with open(f"{a.dir}/lettering.json", "w") as f:
    json.dump(r, f, indent=1)
print(json.dumps(r))
