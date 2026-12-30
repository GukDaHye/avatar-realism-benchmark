#!/usr/bin/env python3
"""Clipping of the geometry that Chrome displayed (work/web/<method>/positions.bin), and live spring solver against the baked clip.

  measure_web.py        render-python, CPU; writes work/measure_web.json
"""
import json
import multiprocessing as mp

import numpy as np

import measure_dynamic as md

METHODS = ("physics1_live", "physics1_baked", "physics2_cache")


def load(m):
    d = f"{md.W}/web/{m}"
    p = np.fromfile(f"{d}/positions.bin", np.float32).reshape(md.FRAMES, -1, 3)
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1), np.fromfile(f"{d}/index.bin", np.uint32).reshape(-1, 3)


def one(job):
    m, k = job
    x, t = load(m)
    return m, md.vm.clipping(md.Posed(md.MO["verts"][k]), x[k].astype(float), t.astype(int))


if __name__ == "__main__":
    with mp.get_context("fork").Pool(12) as p:
        res = p.map(one, [(m, k) for m in METHODS for k in range(md.FRAMES)], chunksize=1)
    out = {m: {"clipping_browser_geometry": md.summary([c for n, c in res if n == m])} for m in METHODS}
    live, baked = load("physics1_live")[0], load("physics1_baked")[0]
    d = np.linalg.norm(live - baked, axis=2) * 1000
    out["live_vs_baked_vertices_mm"] = {"p50": round(float(np.median(d)), 3), "p99": round(float(np.percentile(d, 99)), 3), "max": round(float(d.max()), 3)}
    with open(f"{md.W}/measure_web.json", "w") as f:
        json.dump(out, f, indent=1)
    print({m: (v["clipping_browser_geometry"]["mean"], v["clipping_browser_geometry"]["peak"]) for m, v in out.items() if "clipping_browser_geometry" in v}, out["live_vs_baked_vertices_mm"])
