#!/usr/bin/env python3
"""Development: where the simulated garment is stretched most.  hot.py [tag] [layer]"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys  # noqa: E402

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import layers as ly  # noqa: E402
import numpy as np  # noqa: E402

tag, n = (sys.argv[1:] + ["b", "jacket"][len(sys.argv) - 1:])[:2]
L = ly.Layer(n)
e, l = L.raw["edges"], L.raw["edge_rest_m"]
X = np.load(f"{ly.WORK}/{tag}_{n}_raw.npy")
for k in range(len(X)):
    s = np.linalg.norm(X[k][e[:, 0]] - X[k][e[:, 1]], axis=1) / l - 1
    bad = np.flatnonzero(s > 0.5)
    v = e[bad].ravel()
    where = {p: int(np.isin(v, a).sum()) for p, a in L.g1.items() if np.isin(v, a).any()}
    out = "" if not len(bad) else (X[k][v].mean(0).round(3).tolist(), "rest place", L.X1[v].mean(0).round(3).tolist(), "std", L.X1[v].std(0).round(3).tolist())
    print(f"F{k:02d} edges > 50 %: {len(bad)} max {100 * s.max():.0f} %", where, out)
