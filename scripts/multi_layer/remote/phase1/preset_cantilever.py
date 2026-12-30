#!/usr/bin/env python3
"""What the bending presets do in Warp XPBD: cloth strips clamped at one end sag under gravity. envs/warp, CPU only (no GPU context).

  preset_cantilever.py --presets fabric_presets.json --out preset_cantilever.json
Same stretch and dihedral constraints, 64 substeps and 24 iterations as the drape solver; a strip is so small that one ordered
Gauss-Seidel sweep on the CPU replaces the coloured GPU sweep. Two strips per fabric:
  1  overhang = 2 bending lengths. Theory (Peirce): the chord hangs 41.5 deg below horizontal.
  2  overhang 8 cm for every fabric: how far the tip drops, to compare the fabrics with each other.
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""              # before Warp is imported: it would open a GPU context
import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from multiprocessing import get_context  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import ml_guard  # noqa: E402,F401
import numpy as np  # noqa: E402
import warp as wp  # noqa: E402

SUB, IT, FPS = 64, 24, 24


@wp.kernel
def run(steps: int, its: int, dt: float, damp0: float, damp1: float, x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), w: wp.array(dtype=float), e: wp.array2d(dtype=int), rest: wp.array(dtype=float), ae: wp.array(dtype=float),
        s: wp.array2d(dtype=int), ab: wp.array(dtype=float), le: wp.array(dtype=float), lb: wp.array(dtype=float), x0: wp.array(dtype=wp.vec3)):
    for t in range(steps):
        damp = wp.exp(-(damp0 + (damp1 - damp0) * float(t) / float(steps)) * dt)
        for i in range(x.shape[0]):
            x0[i] = x[i]
            if w[i] > 0.0:
                v[i] = v[i] * damp + wp.vec3(0.0, 0.0, -9.81) * dt
                x[i] = x[i] + v[i] * dt
        for k in range(e.shape[0]):
            le[k] = 0.0
        for k in range(s.shape[0]):
            lb[k] = 0.0
        for it in range(its):
            for k in range(s.shape[0]):
                a, b, c, d = s[k, 0], s[k, 1], s[k, 2], s[k, 3]
                xa, xb, xc, xd = x[a], x[b], x[c], x[d]
                ed = xb - xa
                l = wp.length(ed)
                n0, n1 = wp.cross(ed, xc - xa), wp.cross(xd - xa, ed)
                q0, q1 = wp.dot(n0, n0), wp.dot(n1, n1)
                if q0 < 1.0e-24 or q1 < 1.0e-24:
                    continue
                C = wp.atan2(wp.dot(wp.cross(n0, n1), ed) / l, wp.dot(n0, n1))
                gc, gd = -l / q0 * n0, -l / q1 * n1
                ga = -(wp.dot(xc - xb, ed) / (l * q0) * n0 + wp.dot(xd - xb, ed) / (l * q1) * n1)
                gb = -(gc + gd + ga)
                s2 = w[a] * wp.dot(ga, ga) + w[b] * wp.dot(gb, gb) + w[c] * wp.dot(gc, gc) + w[d] * wp.dot(gd, gd)
                at = ab[k] / (dt * dt)
                if s2 + at <= 0.0:
                    continue
                dl = (-C - at * lb[k]) / (s2 + at)
                lb[k] = lb[k] + dl
                x[a] = xa + ga * dl * w[a]
                x[b] = xb + gb * dl * w[b]
                x[c] = xc + gc * dl * w[c]
                x[d] = xd + gd * dl * w[d]
            for k in range(e.shape[0]):
                p = int(e[k, 0])
                q = int(e[k, 1])
                sw = w[p] + w[q]
                if sw == 0.0:
                    continue
                d2 = x[p] - x[q]
                l2 = wp.length(d2)
                at2 = ae[k] / (dt * dt)
                dl2 = (-(l2 - rest[k]) - at2 * le[k]) / (sw + at2)
                le[k] = le[k] + dl2
                g = d2 / l2 * dl2
                x[p] = x[p] + g * w[p]
                x[q] = x[q] - g * w[q]
        for i in range(x.shape[0]):
            v[i] = (x[i] - x0[i]) / dt


def strip(job):
    name, bend, density, stretch, L = job
    wp.config.quiet = True
    wp.init()
    nx, ny = 14, 4                                   # 2 clamped columns + 12 free cells
    h = L / 12
    X = np.array([[(i - 1) * h, (j - ny / 2) * h, 0] for i in range(nx) for j in range(ny + 1)])
    at = lambda i, j: i * (ny + 1) + j
    T = []
    for i in range(nx - 1):
        for j in range(ny):
            a, b, c, d = at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)
            T += [(a, b, c), (a, c, d)] if (i + j) % 2 else [(a, b, d), (b, c, d)]
    opp = {(t[k], t[(k + 1) % 3]): t[(k + 2) % 3] for t in T for k in range(3)}
    E = np.array(sorted({(min(p), max(p)) for p in opp}))
    S = np.array([(a, b, c, opp[(b, a)]) for (a, b), c in opp.items() if a < b and (b, a) in opp])
    area = h * h / 2
    m = np.zeros(len(X))
    for t in T:
        m[list(t)] += area * density / 3
    w = np.where(X[:, 0] < h / 2, 0, 1 / m)          # columns at -h and 0 are clamped
    l = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1)
    ls = np.linalg.norm(X[S[:, 0]] - X[S[:, 1]], axis=1)
    V, F, I = (lambda q: wp.array(np.asarray(q, np.float32), dtype=wp.vec3, device="cpu")), (lambda q: wp.array(np.asarray(q, np.float32), dtype=float, device="cpu")), (lambda q: wp.array(np.asarray(q, np.int32), dtype=int, ndim=2, device="cpu"))
    x, v = V(X), V(0 * X)
    sec, last = 0.0, None
    a = dict(e=I(E), rest=F(l), ae=F(np.full(len(E), 1 / stretch)), s=I(S), ab=F(1 / (bend * 3 * ls**2 / (2 * area))), le=F(0 * l), lb=F(0 * ls), x0=V(X))
    tip = lambda: float(x.numpy()[-(ny + 1):, 2].mean())
    for k in range(12):                              # quarter seconds; damping falls from 12 to 4 per second
        wp.launch(run, 1, [SUB * FPS // 4, IT, 1 / (FPS * SUB), 12.0, 4.0, x, v, F(w), a["e"], a["rest"], a["ae"], a["s"], a["ab"], a["le"], a["lb"], a["x0"]], device="cpu")
        sec += 0.25
        if last is not None and abs(tip() - last) < 2e-4 * L:
            break
        last = tip()
    Y = x.numpy()
    end = Y[-(ny + 1):].mean(0)
    return {"fabric": name, "overhang_cm": round(100 * L, 2), "tip_drop_cm": round(-100 * float(end[2]), 2), "tip_drop_pct_of_length": round(-100 * float(end[2]) / L, 1), "chord_angle_deg": round(float(np.degrees(np.arctan2(-end[2], end[0]))), 1),
            "simulated_sec": sec, "last_quarter_second_move_pct": round(100 * abs(tip() - last) / L, 3) if last is not None else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--presets", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    P = json.load(open(a.presets))["garments"]
    jobs = []
    for g, q in P.items():
        x = q["xpbd"]
        zone, f = max(x["zones_bending_factor"].items() if g != "top" else [("print_static", x["zones_bending_factor"]["print_static"])], key=lambda z: z[1])
        for name, b in ((g, x["bend"]), (f"{g}:{zone}", x["bend"] * f)):
            c = (b / (x["density"] * 9.81)) ** (1 / 3)
            jobs += [(name, b, x["density"], x["stretch"], 2 * c), (name, b, x["density"], x["stretch"], 0.08)]
    wp.config.quiet = True
    wp.init()
    wp.load_module(device="cpu")                     # compile once, the workers read the cache
    with get_context("spawn").Pool(12) as pool:
        r = pool.map(strip, jobs, chunksize=1)
    out = {"warp": wp.config.version, "device": "cpu", "substeps": SUB, "iterations": IT, "theory_chord_angle_deg_at_two_bending_lengths": 41.5, "two_bending_lengths": r[0::2], "overhang_8cm": r[1::2]}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
