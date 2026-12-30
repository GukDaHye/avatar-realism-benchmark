#!/usr/bin/env python3
"""Sequential Warp XPBD of tee and trousers on the GNM body: Case 2A (untucked) and Case 2B (tucked in). Conversion path: numpy, scipy, Pillow, Warp.

  drape.py --gate1 <dir> --out <states dir> [--once] [--only bottom,2a,2b]

  L1 bottom   trousers over the body                                                     -> bottom_on_body.npz
  2A          tee over body + frozen trousers                                            -> top_untucked.npz
  2B  L1      tee over the body, taken in below the waist and kept inside the settled trousers; the blouse rests on their rim
      L2      trousers over body + frozen tucked tee                                     -> bottom_over_tucked_top.npz
      L1b     only the blouse above the waistband settles once more against the final waistband; everything below is frozen
      then    the hidden part of the tee is pushed 3 mm towards the skin, never closer than 2.5 mm       -> top_tucked.npz
Never two moving garments at once. The whole run happens twice: cold (kernel compilation included) and warm.
"""
import time

T0 = time.time()
import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import ml_guard  # noqa: E402
import numpy as np  # noqa: E402
import warp as wp  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.spatial import ConvexHull  # noqa: E402

import cloth as cl  # noqa: E402
import finish as fi  # noqa: E402
import grid as gr  # noqa: E402
import tee_pattern as tp  # noqa: E402
import trouser_pattern as tr  # noqa: E402

GB = ml_guard.GB
CHEST_PAD = 0.0125           # m, extra clearance over the front of the bust (Part 3 Track C)
TEE_T, BOTTOM_T = 0.0014, 0.0018  # cloth thickness (contract solidify)
RIM_Y = -0.425               # pattern height of the tee that lies at the top of the waistband when tucked in
PUSH_IN, MIN_SKIN = 0.003, 0.0025
COARSE, FINE = 60, 24        # frames
SUB = {1: 32, 2: 64}         # substeps per refinement; the coarse grid only supplies the start shape


class Bench:
    def __init__(self, gate1):
        wp.config.quiet = True
        wp.init()
        self.dev, self.g1 = wp.get_device("cuda:0"), gate1
        load = lambda p: json.load(open(p))
        self.lm = load(f"{GB}/outputs/mannequin/mannequin_landmarks.json")["presets"]["base"]
        z = np.load(f"{GB}/outputs/mannequin/mannequin_presets.npz")
        q = z["quads"][z["skin_exterior"][z["quads"]].all(1)]
        self.v, self.t = z["base"].astype(float), np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        self.meta, self.presets = load(f"{gate1}/garment_meta.json"), load(f"{gate1}/fabric_presets.json")["garments"]
        self.log, self.clock = {}, {}

    # --- colliders
    def body(self, kind):
        a, x, z = np.array(self.lm["shoulder_left"]["acromion_surface"]), np.abs(self.v[:, 0]), self.v[:, 2]
        if kind == "bottom":
            return cl.Collider(self.v, self.t, self.dev, cl.CONTACT)
        carry = (z > a[2] - 0.030) & (x < a[0] + 0.045) & (z < 1.43)  # only neck and shoulder caps carry the shirt
        zb, up = self.lm["rings"]["bust"]["center"][2], gr.smooth
        pad = CHEST_PAD * up((zb + 0.13 - z) / 0.07) * up((z - zb + 0.13) / 0.07) * up((0.175 - x) / 0.05) * (self.v[:, 1] < -0.02)
        return cl.Collider(self.v, self.t, self.dev, cl.CONTACT, pad, np.where(carry, 3.0, 0.8))

    def worn(self, P, S, X, thick, offset, on=None, grip=0.8):
        """A settled garment as collider: its outer face, all openings capped."""
        N = gr.vertex_normals(X, S.T)
        h = thick + (fi.trim_height(P) if "band" in P["ids"] else 0)
        V, T = gr.solid(X + N * np.broadcast_to(h, len(X))[:, None], S.T)
        return cl.Collider(V, T, self.dev, offset, grip=np.full(len(V), grip), on=on)

    def girth(self, extra):
        """Convex girth of the body between hip and waist plus the distance to the skin, split at the side seams: {front, back} -> width(z)."""
        zs, g, seam_y = np.linspace(0.76, 1.10, 35), {"front": [], "back": []}, -0.022
        P = self.v[self.t]
        P = P[(abs(P[..., 0]) < 0.26).all(1)]
        for h in zs:
            s, pts = P[..., 2] - h, []
            for a, b in ((0, 1), (1, 2), (2, 0)):
                m = s[:, a] * s[:, b] < 0
                u = s[m, a] / (s[m, a] - s[m, b])
                pts.append(P[m, a, :2] + u[:, None] * (P[m, b, :2] - P[m, a, :2]))
            p = np.concatenate(pts)
            p = p[abs(p[:, 0]) < 0.20]
            c = p[ConvexHull(p).vertices]
            c = np.concatenate([np.linspace(q, r, 50, endpoint=False) for q, r in zip(c, np.roll(c, -1, 0))])
            l, y = np.linalg.norm(np.roll(c, -1, 0) - c, axis=1), c[:, 1]
            g["front"].append(l[y < seam_y].sum()), g["back"].append(l[y >= seam_y].sum())
        return {k: (lambda z, w=w: np.interp(z, zs, w) + np.pi * extra) for k, w in g.items()}

    # --- garments
    def fabric(self, layer):
        x = self.presets[layer]["xpbd"]
        return {k: x[k] for k in ("density", "bend", "stretch", "friction", "drag")}, x["zones_bending_factor"]

    def bottom(self, refine):
        P = tr.build(refine)
        fab, zones = self.fabric("bottom")
        return P, cl.Cloth(P, self.dev, fab, tr.bend_factors(P, zones), SUB[refine])

    def tee(self, refine, tucked):
        f, b = self.meta["top"]["front"], self.meta["top"]["back"]
        P = tp.build(refine, f["hem_width"] / f["chest_width"], b["chest_width"] / f["chest_width"])
        if tucked:
            tp.tuck(P, RIM_Y, self.girth(0.0046), tr.SIZE["rim_z"])
            tucked = tp.pattern_y(P) < RIM_Y
        fab, zones = self.fabric("top")
        ink = np.asarray(Image.open(f"{self.g1}/cutouts/top_ink_mask_2k.png").convert("RGB")).astype(np.float32) / 255
        pr = fi.printed(P, (ink, fi.photo_frame(f))) * (1 - 1.0 * np.asarray(tucked))          # hidden print need not keep its shape
        return P, cl.Cloth(P, self.dev, fab, tp.bend_factors(P) * (1 + (zones["print_static"] - 1) * pr), SUB[refine]), pr

    def waist_hold(self, P, X=None):
        """A fastened waistband stays at its height; everything else of the trousers is carried by it."""
        z, k = np.zeros(P["n"]), np.zeros(P["n"])
        a, s = P["ids"]["band"], P["size"]
        z[a] = s["rim_z"] - s["band"] + P["flat"]["band"][..., 1]
        k[a] = 0.2
        return z, k

    def lap(self, name, t):
        wp.synchronize_device(self.dev)
        self.clock[name] = round(time.time() - t, 3)

    # --- cases
    def run_bottom(self):
        t = time.time()
        (P0, S0), (P1, S1) = self.bottom(1), self.bottom(2)
        c = [self.body("bottom")]
        self.P0b, self.S0b, self.Pb, self.Sb = P0, S0, P1, S1
        if self.resume:
            self.Xb = np.load(f"{self.out}/bottom_on_body.npz")["vertices"]
            return self.Xb
        X, a = S0.settle(tr.initial_shape(P0), c, COARSE, grow=15, level=1.0, held=self.waist_hold(P0))
        X, b = S1.settle(gr.upsample(P0, P1, X), c, FINE, damp=((0, 0.2, 0.7, 1), (30, 8, 8, 40)), level=1.0, held=self.waist_hold(P1))
        self.lap("L1_bottom", t)
        self.Xb = X
        self.note("bottom_on_body", S1, X, [a, b], c)
        return X

    def run_2a(self):
        t = time.time()
        (P0, S0, q0), (P1, S1, q1) = self.tee(1, False), self.tee(2, False)
        c = [self.body("top"), self.worn(self.Pb, self.Sb, self.Xb, BOTTOM_T, cl.LAYER)]
        X = self.tee_start(P0, S0, q0)
        X, a = S0.settle(X, c, COARSE, grow=12, level=1.0)
        X, b = S1.settle(self.seeded(P0, P1, S1, X, q1, 0.004), c, FINE, damp=((0, 0.2, 0.7, 1), (30, 6, 6, 40)), level=1.0)
        self.lap("2A_L2_top", t)
        self.save("top_untucked", P1, S1, X)
        self.note("top_untucked", S1, X, [a, b], c)

    def tee_start(self, P, S, pr):
        X = tp.initial_shape(P, self.lm["joints"]) + np.random.default_rng(1).normal(0, 2e-4, (P["n"], 3))
        return tp.fold_seeds(P, X, gr.vertex_normals(X, S.T), 0.020, calm=pr)

    def seeded(self, P0, P1, S1, X, pr, amp=0.008):
        X = gr.upsample(P0, P1, X)
        return tp.fold_seeds(P1, X, gr.vertex_normals(X, S1.T), amp, 6, calm=pr)

    def run_2b(self):
        t = time.time()
        (P0, S0, q0), (P1, S1, q1) = self.tee(1, True), self.tee(2, True)
        rim = tr.SIZE["rim_z"]

        def setup(P):
            y = tp.pattern_y(P)
            z, k = rim - (RIM_Y - y), np.zeros(P["n"])
            k[(y <= RIM_Y) & (y > RIM_Y - tr.SIZE["band"])] = 0.02                            # the belt line: this cloth stays behind the waistband
            return y, (z - 0.002, k)
        (y0, h0), (y1, h1) = setup(P0), setup(P1)
        shelf = lambda y: self.worn(self.Pb, self.Sb, self.Xb, BOTTOM_T, cl.LAYER, on=y > RIM_Y + 0.004)
        V, F = gr.solid(self.Xb, self.Sb.T)                                                    # inner face of the settled trousers, capped
        wrap = lambda y: cl.Collider(V, F, self.dev, TEE_T + 0.0004, grip=np.zeros(len(V)), on=y < RIM_Y - 0.004, inside=True)
        body = self.body("top")
        X, a = S0.settle(self.tee_start(P0, S0, q0), [body, shelf(y0), wrap(y0)], COARSE, grow=12, level=1.0, held=h0)
        X, b = S1.settle(self.seeded(P0, P1, S1, X, q1, 0.004), [body, shelf(y1), wrap(y1)], FINE, damp=((0, 0.2, 0.7, 1), (30, 6, 6, 40)), level=1.0, held=h1)
        self.lap("2B_L1_top", t)
        self.note("top_tucked_L1", S1, X, [a, b], [body])

        t = time.time()
        Pb, Sb = self.Pb, self.Sb
        inner = self.worn(P1, S1, X, TEE_T, 0.0022, grip=1.0)
        cb = [self.body("bottom"), inner]
        Xb, c = Sb.settle(self.Xb, cb, 40, damp=((0, 0.3, 0.7, 1), (45, 12, 8, 40)), level=1.0, held=self.waist_hold(Pb))
        self.lap("2B_L2_bottom", t)
        self.note("bottom_over_tucked_top", Sb, Xb, [c], cb)

        t = time.time()
        frozen = y1 <= RIM_Y + 0.002
        final = self.worn(Pb, Sb, Xb, BOTTOM_T, cl.LAYER, on=~frozen)
        X, d = S1.settle(X, [body, final], 24, damp=((0, 0.7, 1), (12, 6, 40)), level=1.0, held=h1, frozen=frozen)
        X, info = self.push_in(X, y1)
        self.lap("2B_L1b_blouse_and_push_in", t)
        self.save("top_tucked", P1, S1, X, pattern_y=y1, tucked=y1 <= RIM_Y)
        self.save("bottom_over_tucked_top", Pb, Sb, Xb)
        self.note("top_tucked", S1, X, [d], [body, final])
        self.log["push_in"] = info

    def push_in(self, X, y):
        """Hidden cloth, from 6 mm below the rim downwards, towards the nearest skin."""
        i = np.flatnonzero(y < RIM_Y)
        w = gr.smooth((RIM_Y - 0.006 - y[i]) / 0.02)
        body = self.body("bottom")
        gap, away = fi.gaps(X[i], body.mesh, self.dev)
        move = np.clip(np.minimum(PUSH_IN * w, gap - MIN_SKIN), 0, None)
        X = X.copy()
        X[i] -= away * move[:, None]
        after, _ = fi.gaps(X[i], body.mesh, self.dev)
        q = lambda v: [round(1000 * float(a), 2) for a in np.percentile(v, [0, 50, 95, 100])]
        return X, {"vertices": len(i), "requested_mm": -1000 * PUSH_IN, "applied_mm_min_p50_p95_max": q(move), "skin_gap_after_mm_min_p50_p95_max": q(after), "min_skin_mm": 1000 * MIN_SKIN,
                   "stopped_by_skin_limit_pct": round(100 * float((move < PUSH_IN * w - 1e-6).mean()), 1)}

    # --- output
    def note(self, name, S, X, speed, cols):
        g = {}
        for k, c in zip(("skin", "layer_below"), cols):
            on = np.ones(len(X), bool) if c.on is None else np.asarray(c.on, bool)
            q = fi.gaps(X[on], c.mesh, self.dev)[0]
            g[k] = {"min_mm": round(1000 * float(q.min()), 3), "vertices_inside": int((q < 0).sum())}
        self.log[name] = {"settle_speed_p99_m_s": speed, "strain_pct": S.strain(X), "vertices": len(X), "triangles": len(S.T), "gap": g,
                          "z_min_max": [round(float(X[:, 2].min()), 4), round(float(X[:, 2].max()), 4)]}

    def save(self, name, P, S, X, **more):
        if not self.out:
            return
        f = P.get("folds", ())
        np.savez_compressed(f"{self.out}/{name}.npz", vertices=X, normals=gr.vertex_normals(X, S.T), quads=P["quads"], piece=P["piece"], pieces=np.array(list(P["ids"])), triangles=S.T, edges=S.e, edge_rest_m=S.l,
                            edge_is_bias=S.diag, bend_factor=S.factors, fold_edges=np.array([[int(a), int(b)] for a, b, _ in f]).reshape(-1, 2), fold_angle=np.array([x for *_, x in f], float),
                            **{f"grid_{n}": a for n, a in P["ids"].items()}, **{f"flat_{n}": a for n, a in P["flat"].items()}, **more)

    def run(self, only, out):
        self.out, self.clock, self.log = out, {}, {}
        X = self.run_bottom()
        if not self.resume:
            self.save("bottom_on_body", self.Pb, self.Sb, X)
        if "2a" in only:
            self.run_2a()
        if "2b" in only:
            self.run_2b()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gate1", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--only", default="2a,2b")
    ap.add_argument("--resume", action="store_true", help="development: take the trousers from --out instead of settling them")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    kernels = f"{GB}/tmp/gate2_kernels_{os.getpid()}"  # empty kernel cache: the cold start contains the compilation
    wp.config.kernel_cache_dir = kernels
    try:
        b = Bench(a.gate1)
        b.resume = a.resume
        b.run(a.only.split(","), a.out)
        cold, cold_clock, warm = time.time() - T0, b.clock, None
        if not a.once:
            keep = {n: np.load(f"{a.out}/{n}")["vertices"] for n in os.listdir(a.out) if n.endswith(".npz")}
            t = time.time()
            b.run(a.only.split(","), a.out)
            warm = time.time() - t
            b.log["rerun_difference_max_mm"] = {n: round(1000 * float(np.abs(np.load(f"{a.out}/{n}")["vertices"] - v).max()), 3) for n, v in keep.items()}
    finally:
        shutil.rmtree(kernels, ignore_errors=True)
    r = dict(cold_start_sec=round(cold, 2), warm_infer_sec=None if warm is None else round(warm, 2), cold_layers_sec=cold_clock, warm_layers_sec=b.clock if warm else None, warp=wp.config.version,
             solver=dict(substeps=b.Sb.sub, substeps_coarse_start_shape=SUB[1], iterations=b.Sb.it, fps=cl.FPS, frames_coarse_fine=[COARSE, FINE], contact_mm=1000 * cl.CONTACT, layer_mm=1000 * cl.LAYER, self_mm=1000 * cl.SELF_R),
             fabrics={k: b.fabric(k) for k in ("top", "bottom")}, chest_pad_mm=1000 * CHEST_PAD, tuck_line_pattern_m=RIM_Y, trousers={k: v for k, v in tr.SIZE.items()}, **b.log,
             loaded_modules=sorted({m.split(".")[0] for m in sys.modules if not m.startswith("_")}))
    json.dump(r, open(f"{a.out}/drape{'_' + a.only if a.resume else ''}.json", "w"), indent=1)
    if os.environ.get("ML_STATS_JSON"):
        json.dump({k: r[k] for k in ("cold_start_sec", "warm_infer_sec")}, open(os.environ["ML_STATS_JSON"], "w"))
    print(json.dumps({k: v for k, v in r.items() if k not in ("loaded_modules", "fabrics", "solver", "trousers")}, indent=1))


if __name__ == "__main__":
    main()
