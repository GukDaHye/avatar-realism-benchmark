#!/usr/bin/env python3
"""Single tee settled again: softer jersey, relaxed ease that falls into folds, a finer grid. H200, Warp XPBD 64 x 24, body only.
  tee_drape.py [--name tee] [--bend 0.8e-6] [--print 3.0] [--ease 0.10]      -> outputs/states/<name>.npz, <name>.json"""
import argparse
import json
import time

import common as co
import numpy as np
import cloth as cl
import drape as dr
import finish as fi
import grid as gr
import tee_pattern as tp

tp.GRID.update(nx=80, ns=50, na=32, nsh=18, nl=20, nr=2)          # web level; the solver runs at twice this (3.9 mm cells)
FRAMES = (70, 40)
LOW = 0.6                                                        # share of the chest firmness that stays under the lower letters


def relax(P, back, front):
    """Extra width that starts below the shoulder blades and grows towards the hem. It is not visible as a wider shirt: gravity lays it in folds."""
    P["cells"] = dict(P.get("cells", {}))
    for n, e in (("back", back), ("front", front)):
        x = P["flat"][n]
        v, u = x[..., 1], np.abs(x[..., 0]) / np.abs(x[:, -1:, 0])
        w = e * gr.smooth((-0.12 - v) / 0.30) * (1 if n == "back" else 0.45 + 0.55 * gr.smooth((u - 0.35) / 0.4))
        c, q = gr.corners(x).copy(), gr.corners((1 + w)[..., None])
        c[..., 0] = (c[..., 0] - c[..., 0].mean(2, keepdims=True)) * q[..., 0]
        P["cells"][n] = gr.even_cells(c)
    return P


def seeds(P, X, N, amp, seed, calm):
    """Start ripples along the grain, uneven in width, strongest at the hem and under the shoulder blades; the solver keeps what gravity supports."""
    rng, D, hit = np.random.default_rng(seed), np.zeros(P["n"]), np.zeros(P["n"])
    for n in ("front", "back", "sleeve_left", "sleeve_right"):
        x = P["flat"][n]
        u, v = x[..., 0], x[..., 1]
        s = sum(a * np.cos(2 * np.pi * (u / l + t * v) + p) for a, l, t, p in zip((1, 0.8, 0.6, 0.5), rng.uniform(0.075, 0.150, 4), rng.normal(0, 0.7, 4), rng.uniform(0, 6.28, 4)))
        if n in ("front", "back"):
            edge = np.abs(u) - (np.abs(u).max(1, keepdims=True) - 0.06)
            w = gr.smooth((-0.09 - v) / 0.20) * (1 - gr.smooth(edge / 0.05) * gr.smooth((v + 0.40) / 0.08))
        else:
            w = 0.0 * u                                                                          # sleeves fold by themselves
        if n == "front":                                                                         # the script runs from the wearer's lower right to the upper left: ripples only beside it
            w = w * 0.45 * gr.smooth((u - 0.02) / 0.08)
        np.add.at(D, P["ids"][n], np.clip(s / 1.6, -0.3, 1.4) * w), np.add.at(hit, P["ids"][n], 1)
    return X + N * (amp * D / np.maximum(hit, 1) * (1 - calm))[:, None]


def chest(b):
    """The chest pad of Part 3 (12.5 mm of air over the bust) with a soft lower edge: its short ramp was a shelf from which the front hung like a smock."""
    z, x, zb, up = b.v[:, 2], np.abs(b.v[:, 0]), b.lm["rings"]["bust"]["center"][2], gr.smooth
    a = np.array(b.lm["shoulder_left"]["acromion_surface"])
    pad = dr.CHEST_PAD * up((zb + 0.13 - z) / 0.09) * up((z - zb + 0.24) / 0.20) * up((0.175 - x) / 0.07) * (b.v[:, 1] < -0.02)
    return cl.Collider(b.v, b.t, b.dev, cl.CONTACT, pad, np.where((z > a[2] - 0.030) & (x < a[0] + 0.045) & (z < 1.43), 3.0, 0.8))


def firm(P, k):
    """Factor k over the front of the chest: jersey under the print's upper half falls in a few wide folds instead of many gathers."""
    f = np.ones(P["n"])
    v = P["flat"]["front"][..., 1]
    f[P["ids"]["front"]] = 1 + (k - 1) * np.maximum(gr.smooth((v + 0.52) / 0.14), LOW) * gr.smooth((-0.10 - v) / 0.08)
    return f


def underarm(P, k, sleeve):
    """Soft jersey crumples where it is trapped between arm and chest. Factor k within 13 cm of the underarm seam cross; along the whole armhole and in the sleeve
    the bending stays near that of the earlier tee (factor `sleeve`), so the softer cloth shows where it hangs freely."""
    f, g = np.ones(P["n"]), P["grid"]
    for n in ("front", "back", "sleeve_left", "sleeve_right"):
        x, body = P["flat"][n], n in ("front", "back")
        c = x[g["ns"], -1] if body else x[0, -1]
        d = np.hypot(np.abs(x[..., 0]) - abs(c[0]), x[..., 1] - c[1])
        if body:
            hole = x[g["ns"]:, -1]
            e = np.sqrt(((np.stack([np.abs(x[..., 0]), x[..., 1]], -1)[..., None, :] - hole) ** 2).sum(-1)).min(-1)
            w = 1 + (sleeve - 1) * (1 - gr.smooth((e - 0.02) / 0.05))
        else:
            w = np.full(x.shape[:2], sleeve)
        f[P["ids"][n]] = np.maximum(f[P["ids"][n]], np.maximum(w, 1 + (k - 1) * (1 - gr.smooth((d - 0.03) / 0.10))))
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="tee"), ap.add_argument("--bend", type=float, default=0.8e-6), ap.add_argument("--print", type=float, default=3.5, dest="ink")
    ap.add_argument("--back", type=float, default=0.05), ap.add_argument("--front", type=float, default=-0.07), ap.add_argument("--firm", type=float, default=6.0), ap.add_argument("--underarm", type=float, default=4.0), ap.add_argument("--sleeve", type=float, default=3.0), ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    t0 = time.time()
    b = dr.Bench(co.GATE1)
    b.out = co.STATES
    top = b.presets["top"]["xpbd"]
    top["bend"], top["zones_bending_factor"]["print_static"] = a.bend, a.ink
    build = tp.build
    tp.build = lambda *k, **q: relax(build(*k, **q), a.back, a.front)
    bend = tp.bend_factors
    tp.bend_factors = lambda P: bend(P) * firm(P, a.firm) * underarm(P, a.underarm, a.sleeve)
    (P0, S0, q0), (P1, S1, q1) = b.tee(1, False), b.tee(2, False)
    c = [chest(b)]
    X = tp.initial_shape(P0, b.lm["joints"]) + np.random.default_rng(1).normal(0, 2e-4, (P0["n"], 3))
    X, s0 = S0.settle(seeds(P0, X, gr.vertex_normals(X, S0.T), 0.022, a.seed, q0), c, FRAMES[0], grow=12, level=1.0)
    t1 = time.time()
    X = gr.upsample(P0, P1, X)
    X, s1 = S1.settle(X, c, FRAMES[1], damp=((0, 0.2, 0.75, 1), (30, 5, 5, 40)), level=1.0)
    b.save(a.name, P1, S1, X)
    b.log = {}
    b.note(a.name, S1, X, [s0, s1], c)
    r = dict(args=vars(a), sec_coarse_fine=[round(t1 - t0, 1), round(time.time() - t1, 1)], substeps=[S0.sub, S1.sub], iterations=S1.it, frames=FRAMES, vertices=P1["n"], **b.log)
    json.dump(r, open(f"{co.STATES}/{a.name}.json", "w"), indent=1)
    print(json.dumps(r))


if __name__ == "__main__":
    main()
