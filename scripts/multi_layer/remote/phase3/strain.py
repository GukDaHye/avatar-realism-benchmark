#!/usr/bin/env python3
"""Tension of both architectures against the SAME pattern rest lengths, simulation grid, all 24 frames. envs/warp python under gpu_lock_h200.sh (small set-up job). -> work/strain.json"""
import json
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import warp_multi as wm  # first: paths and guard
import layers as ly
import numpy as np

w = wm.World(2)
G = {n: w.G[n][1] for n in ly.OUTFIT}
G["top_untucked"] = w.tee(2, False)[1]
out = {}
for a, names in (("a", ly.SOURCES), ("b", ly.OUTFIT)):
    for n in names:
        S = G[n]
        X = np.load(f"{ly.WORK}/{a}_{n}_dense.npy").astype(float)[:, :S.n]
        e = np.stack([100 * (np.linalg.norm(x[S.e[:, 0]] - x[S.e[:, 1]], axis=1) / S.l - 1) for x in X])
        q = lambda v: [round(float(z), 2) for z in np.percentile(v, [50, 95, 99, 100])]
        p = np.percentile(e, 99, axis=1)
        out[f"{a}_{n}"] = dict(all_edges_pct_p50_p95_p99_max=q(e), grain_pct_p50_p95_p99_max=q(e[:, ~S.diag]), added_to_f00_pct_p99=round(float(np.percentile(e - e[:1], 99)), 2), p99_per_frame=p.round(2).tolist(), p99_worst_frame=int(p.argmax()), edges_over_50_pct_per_frame=(e > 50).sum(1).tolist(), edges=e.shape[1])
        print(a, n, {k: v for k, v in out[f"{a}_{n}"].items() if "per_frame" not in k}, flush=True)
json.dump(out, open(f"{ly.WORK}/strain.json", "w"), indent=1)
