#!/usr/bin/env python3
"""Layer 3: the open blazer over the FROZEN Gate 2 outfits, Warp XPBD. Conversion path: numpy, scipy, Pillow, Warp.

  drape3.py --gate1 <dir> --gate2 <states dir> --out <states dir> [--once] [--only 3a,3b] [--form]

  3a  body + bottom_on_body_finished + top_untucked_finished                -> jacket_over_untucked.npz
  3b  body + top_tucked_finished + bottom_over_tucked_top_finished          -> jacket_over_tucked.npz
One jacket for both: its form is built around both outfits together. Nothing below the jacket moves. --form: save the rest form and stop.
"""
import time

T0 = time.time()
import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "phase2"), os.path.join(HERE, "..")]
import ml_guard  # noqa: E402
import numpy as np  # noqa: E402
import warp as wp  # noqa: E402

import cloth as cl  # noqa: E402
import drape as dr  # noqa: E402
import finish as fi  # noqa: E402
import grid as gr  # noqa: E402
import jacket_pattern as jp  # noqa: E402
import trouser_pattern as tr  # noqa: E402

GB = ml_guard.GB
JACKET_T, FRAMES, NECK_LIFT = 0.0024, 40, 0.004
OUTFITS = {"3a": ("untucked", "top_untucked", "bottom_on_body"), "3b": ("tucked", "top_tucked", "bottom_over_tucked_top")}


class Bench3(dr.Bench):
    def __init__(self, gate1, gate2):
        super().__init__(gate1)
        self.g2, self.worn_below = gate2, {}
        self.trim = fi.trim_height(tr.build(2))
        for _, top, bottom in OUTFITS.values():
            for n in (top, bottom):
                z, raw = np.load(f"{gate2}/{n}_finished.npz"), np.load(f"{gate2}/{n}.npz")
                h = np.broadcast_to(z["thickness_m"] + (self.trim if n.startswith("bottom") else 0), len(z["vertices"]))
                self.worn_below[n] = dict(out=z["vertices"] + z["normals"] * h[:, None], tri=z["triangles"], raw=raw, X=z["vertices"], N=z["normals"], h=h)

    def form(self):
        """Everything the torso of the jacket encloses, mirrored; below the tee hem its widest section goes on straight down."""
        pts = []
        for n, w in self.worn_below.items():
            sel = np.ones(len(w["out"]), bool)
            if n.startswith("top"):
                for p in ("sleeve_left", "sleeve_right", "rib"):
                    sel[w["raw"][f"grid_{p}"]] = False
            p = w["out"][sel]
            pts.append(p[(abs(p[:, 0]) < 0.198) | (p[:, 2] < 1.24)])
        p = np.concatenate(pts)
        p = p[(p[:, 2] > 0.64) & ~((abs(p[:, 0]) < 0.085) & (p[:, 2] > 1.355))]
        low = p[(p[:, 2] > 0.80) & (p[:, 2] < 0.90)]
        q = np.concatenate([p, low * [0.985, 0.97, 1] - [0, 0, 0.19]])
        y, x = np.meshgrid(np.linspace(-0.030, 0.042, 9), np.linspace(0.12, 0.214, 9))     # the shoulder pads: a straight, slightly lifted shoulder line
        z = np.interp(x, [0.12, 0.214], [1.390, 1.358]) - 0.35 * np.abs(y - 0.006) ** 1.3
        q = np.concatenate([q, np.stack([x, y, z], -1).reshape(-1, 3)])
        self.shape = jp.Form(np.concatenate([q, q * [-1, 1, 1]]))
        return self.shape

    def jacket(self):
        P = jp.build(self.form(), self.lm["joints"], 2)
        fab, zones = self.fabric("jacket")
        S = cl.Cloth(P, self.dev, fab, jp.bend_factors(P, zones), 64)
        q = S.S.numpy()                                                                      # pressed angles: those of the form
        S.RB.assign(angles(P["form"], q).astype(np.float32))
        return P, S

    def colliders(self, case):
        body = self.body("bottom")
        out = [body]
        for n in OUTFITS[case][1:]:
            w = self.worn_below[n]
            V, T = gr.solid(w["out"], w["tri"])
            pad = np.zeros(len(V))
            if n.startswith("top"):                                                          # shoulder pads sewn into the jacket
                x, z = np.abs(V[:, 0]), V[:, 2]
                pad = np.clip(self.shape.ease(V) - self.shape.value(V)[0] - cl.LAYER, 0, 0.045) * gr.smooth((x - 0.080) / 0.030) * gr.smooth((0.212 - x) / 0.012) * gr.smooth((z - 1.29) / 0.03)
                self.pad_max = float(pad.max())
            out.append(cl.Collider(V, T, self.dev, cl.LAYER, pad=pad, grip=np.full(len(V), 1.0)))
        return out

    def run3(self, only, out):
        self.out, self.clock, self.log = out, {}, {}
        t = time.time()
        P, S = self.jacket()
        self.lap("pattern_and_constraints", t)
        for case in only:
            t = time.time()
            cols = self.colliders(case)
            # The interlined neckline (collar stand and the first 30 mm around it) keeps its pressed shape and rests on the pads 4 mm above the form, clear of the tee;
            # everything else hangs from it. Left free, its fine stiff cells buckle and never come to rest.
            c = jp.canvas(P)
            fixed = c > 0.98
            X, v = S.settle(P["form"] + c[:, None] * [0, 0, NECK_LIFT], cols, self.frames, grow=6, damp=((0, 0.25, 0.7, 1), (40, 10, 8, 40)), level=1.0, frozen=fixed)
            name = f"jacket_over_{OUTFITS[case][0]}"
            self.lap(f"{case}_L3_jacket", t)
            self.save(name, P, S, X, form=P["form"], level=P["level"])
            self.note(name, S, X, [v], cols[:1])
            for n, c in zip(("tee", "trousers"), cols[1:]):
                g = fi.gaps(X, c.mesh, self.dev)[0]
                self.log[name]["gap"][n] = {"min_mm": round(1000 * float(g.min()), 3), "vertices_inside": int((g < 0).sum())}
            d = np.linalg.norm(X - P["form"], axis=1)
            sp = np.linalg.norm(S.v.numpy(), axis=1)
            self.log[name]["fastest"] = {m: round(float(np.percentile(sp[a], 95)), 3) for m, a in P["ids"].items()}
            self.log[name]["fastest_at"] = [[round(float(sp[i]), 2)] + X[i].round(3).tolist() for i in np.argsort(-sp)[:200:25]]
            e = S.e[np.isin(S.e, P["ids"]["stand"]).any(1)]
            self.log[name]["collar_strain_pct_min_max"] = [round(100 * float(f((np.linalg.norm(X[e[:, 0]] - X[e[:, 1]], axis=1) / np.linalg.norm(P["form"][e[:, 0]] - P["form"][e[:, 1]], axis=1) - 1))), 1) for f in (np.min, np.max)]
            self.log[name]["neckline_fixed_vertices"] = int(fixed.sum())
            self.log[name]["pad_max_mm"] = round(1000 * self.pad_max, 1)
            self.log[name]["moved_from_form_mm_p50_p95_max"] = [round(1000 * float(q), 1) for q in np.percentile(d, [50, 95, 100])]


def angles(X, S):
    a, b, c, d = (X[S[:, k]] for k in range(4))
    e = b - a
    n0, n1 = np.cross(e, c - a), np.cross(d - a, e)
    return np.arctan2((np.cross(n0, n1) * e).sum(1) / np.linalg.norm(e, axis=1), (n0 * n1).sum(1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("gate1", "gate2", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--form", action="store_true")
    ap.add_argument("--only", default="3a,3b")
    ap.add_argument("--frames", type=int, default=FRAMES, help="fewer for a quick look")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.form:
        b = Bench3(a.gate1, a.gate2)
        b.out = a.out
        P, S = b.jacket()
        b.save("jacket_form", P, S, P["form"])
        g = {n: fi.gaps(P["form"], cl.Collider(*gr.solid(w["out"], w["tri"]), b.dev, 0).mesh, b.dev)[0] for n, w in b.worn_below.items()}
        g["body"] = fi.gaps(P["form"], b.body("bottom").mesh, b.dev)[0]
        for n, q in g.items():
            i = int(np.argmin(q))
            print(n, "min mm", round(1000 * q[i], 2), "inside", int((q < 0).sum()), "at", P["form"][i].round(3).tolist(), [m for m, x in P["ids"].items() if i in x])
        q = np.degrees(np.abs(S.RB.numpy()))
        for i in np.argsort(-q)[:400:40]:
            print("sharp rest angle", q[i].round(), P["form"][S.S.numpy()[i, 0]].round(3).tolist())
        i = S.e[np.argmin(S.l)][0]
        print("shortest edge at", P["form"][i].round(3).tolist(), "short edges < 2.5 mm:", {m: int(((S.l < 0.0025) & np.isin(S.e, x).all(1)).sum()) for m, x in P["ids"].items()})
        for i in np.argsort(-S.l)[:60:12]:
            print("long edge", round(1000 * S.l[i], 1), bool(S.diag[i]), P["form"][S.e[i]].round(3).tolist())
        for m in ("front_left", "back_left", "sleeve_left"):
            x = P["form"][P["ids"][m]]
            r, c = np.linalg.norm(np.diff(x, axis=0), axis=2) * 1000, np.linalg.norm(np.diff(x, axis=1), axis=2) * 1000
            print(m, "row steps min", r.min().round(2), "at", np.unravel_index(r.argmin(), r.shape), "column steps min", c.min().round(2), "at", np.unravel_index(c.argmin(), c.shape))
        print("vertices", P["n"], "triangles", len(S.T), "edge mm min/max", (S.l.min() * 1000).round(2), (S.l.max() * 1000).round(2), "rest angle deg p99", np.degrees(np.percentile(abs(S.RB.numpy()), 99)).round(1), "collar top z", round(P["zt"], 3))
        for n, x in P["flat"].items():
            print(n, P["ids"][n].shape, "flat", x.min((0, 1)).round(3), x.max((0, 1)).round(3), P["sign"][n])
        return
    kernels = f"{GB}/tmp/gate3_kernels_{os.getpid()}"
    wp.config.kernel_cache_dir = kernels
    try:
        b = Bench3(a.gate1, a.gate2)
        b.frames = a.frames
        only = a.only.split(",")
        b.run3(only, a.out)
        cold, cold_clock, warm = time.time() - T0, b.clock, None
        if not a.once:
            keep = {n: np.load(f"{a.out}/{n}")["vertices"] for n in os.listdir(a.out) if n.endswith(".npz")}
            t = time.time()
            b.run3(only, a.out)
            warm = time.time() - t
            b.log["rerun_difference_max_mm"] = {n: round(1000 * float(np.abs(np.load(f"{a.out}/{n}")["vertices"] - v).max()), 3) for n, v in keep.items()}
    finally:
        shutil.rmtree(kernels, ignore_errors=True)
    fab, zones = b.fabric("jacket")
    r = dict(cold_start_sec=round(cold, 2), warm_infer_sec=None if warm is None else round(warm, 2), cold_layers_sec=cold_clock, warm_layers_sec=b.clock if warm else None, warp=wp.config.version,
             solver=dict(substeps=64, iterations=24, fps=cl.FPS, frames=a.frames, contact_mm=1000 * cl.CONTACT, layer_mm=1000 * cl.LAYER, self_mm=1000 * cl.SELF_R),
             fabric=fab, zones=zones, size=jp.SIZE, height_m=jp.H, **b.log, loaded_modules=sorted({m.split(".")[0] for m in sys.modules if not m.startswith("_")}))
    json.dump(r, open(f"{a.out}/drape3{'' if a.only == '3a,3b' else '_' + a.only}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in r.items() if k not in ("loaded_modules", "fabric", "solver", "zones", "size")}, indent=1))


if __name__ == "__main__":
    main()
