#!/usr/bin/env python3
"""Fast orthographic look at a mesh with plain PyTorch (no renderer, seconds). Not gate evidence.
  look.py --out x.png --views 0,180,90,top a.npz|ovoxel.pt ...      npz keys: v (Z up, -Y front), f, optional c (vertex RGB 0..1)"""
import argparse
import math
import sys
import os

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from uv_bake import covered, vertex_normals  # noqa: E402


def frame(v, f, c, az, el, size, centre, span):
    a, e = math.radians(az), math.radians(el)
    d = torch.tensor([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)], device=v.device)
    r = torch.tensor([math.cos(a), math.sin(a), 0.0], device=v.device)
    u = torch.linalg.cross(d, r)
    q = v - centre
    xy = torch.stack([(q @ r) / span + 0.5, 0.5 - (q @ u) / span], 1) * size
    z, n, f = q @ d, vertex_normals(v, f.long()), f.long()
    zb = torch.full((size * size,), -1e9, device=v.device)
    for p, i, b in covered(xy[f], f, size):
        zb.scatter_reduce_(0, p, (z[f[i]] * b).sum(1), "amax")
    img = torch.full((size * size, 3), 0.25, device=v.device)
    lt = torch.nn.functional.normalize(d + 0.7 * r + 0.8 * u, dim=0)
    for p, i, b in covered(xy[f], f, size):
        ok = (z[f[i]] * b).sum(1) > zb[p] - 1e-4 * span
        p, i, b = p[ok], i[ok], b[ok]
        nn = torch.nn.functional.normalize((n[f[i]] * b[..., None]).sum(1), dim=1)
        front = (nn @ d) > 0
        s = (0.25 + 0.75 * (nn @ lt).abs().clamp(0, 1))[:, None]
        col = (c[f[i]] * b[..., None]).sum(1) if c is not None else torch.where(front[:, None], torch.tensor([0.8, 0.8, 0.8], device=v.device), torch.tensor([0.8, 0.3, 0.2], device=v.device))
        img[p] = col * s
    return (img.view(size, size, 3).clamp(0, 1) * 255).byte().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--views", default="0,180,90,top,bottom")
    ap.add_argument("--size", type=int, default=700)
    ap.add_argument("--clay", action="store_true")
    ap.add_argument("--zoom", help="x,y,z,span")
    a = ap.parse_args()
    rows = []
    for p in a.files:
        if p.endswith(".pt"):
            d = torch.load(p, weights_only=True, map_location="cuda")
            v, f, c = d["v"], d["f"], None
            if not a.clay:
                from flex_gemm.ops.grid_sample import grid_sample_3d
                co = torch.cat([torch.zeros_like(d["coords"][:, :1]), d["coords"]], -1).int()
                c = grid_sample_3d(d["attrs"].float() / 255, co, shape=torch.Size(d["shape"]), grid=((v + 0.5) / d["voxel_size"]).reshape(1, -1, 3), mode="trilinear")[0][:, :3]
        else:
            d = np.load(p)
            v, f = (torch.from_numpy(d[k]).cuda() for k in ("v", "f"))
            v, c = v.float(), torch.from_numpy(d["c"]).float().cuda() if "c" in d and not a.clay else None
        centre, span = (v.amax(0) + v.amin(0)) / 2, float((v.amax(0) - v.amin(0)).max()) * 1.05
        if a.zoom:
            x = [float(k) for k in a.zoom.split(",")]
            centre, span = torch.tensor(x[:3], device=v.device), x[3]
        ang = {"top": (0, 65), "bottom": (0, -65)}
        rows.append(np.concatenate([frame(v, f, c, *ang.get(k, (float(k) if k not in ang else 0, 0)), a.size, centre, span) for k in a.views.split(",")], 1))
        print(p, "bbox", (v.amax(0) - v.amin(0)).cpu().numpy().round(3), len(f))
    Image.fromarray(np.concatenate(rows)).save(a.out)


if __name__ == "__main__":
    main()
