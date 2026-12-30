#!/usr/bin/env python3
"""Second, independent penetration test: winding number of the posed body at every cloth vertex, both methods, dense and web, 24 frames. CPU.

  check_inside.py       writes work/inside.json. Positive control: the same cloth pushed 8 mm against its normal must be found inside.
"""
import json
import multiprocessing as mp
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np  # noqa: E402

import geom  # noqa: E402
from motion import vertex_normals  # noqa: E402

W = "/home/higgs/garment-tee-bench/outputs/phase25/work"
MO, G = dict(np.load(f"{W}/body_motion.npz")), dict(np.load(f"{W}/grid.npz"))


def one(job):
    m, k = job
    v, t, r = MO["verts"][k].astype(float), MO["triangles"], {}
    for part in ("dense", "web"):
        x = np.load(f"{W}/{m}_{part}.npy", mmap_mode="r")[k].astype(float)
        r[part] = int(geom.inside(x, v, t).sum())
        if part == "web":
            r["control"] = int(geom.inside(x - 0.008 * vertex_normals(x, G["web_tri"]), v, t).sum())
    return m, k, r


if __name__ == "__main__":
    with mp.get_context("spawn").Pool(12) as p:
        res = p.map(one, [(m, k) for m in ("rwt", "warp") for k in range(24)], chunksize=1)
    out = {m: {q: [r[q] for n, _, r in res if n == m] for q in ("dense", "web", "control")} for m in ("rwt", "warp")}
    with open(f"{W}/inside.json", "w") as f:
        json.dump(out, f)
    print({m: {q: (sum(v), max(v)) for q, v in d.items()} for m, d in out.items()})
