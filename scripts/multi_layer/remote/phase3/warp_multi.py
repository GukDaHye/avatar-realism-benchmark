#!/usr/bin/env python3
"""Arch B: the three garments on the moving body, one after the other, GPU XPBD in NVIDIA Warp (warp-lang, Apache-2.0; warp.sim is not used).

  warp_multi.py --out <work dir> [--once] [--only top,bottom,jacket] [--frames 24]

L0 moving GNM body -> L1 tucked tee -> L2 trousers (over the recorded tee) -> L3 open blazer (over the recorded tee and trousers).
A settled layer is recorded every 4 substeps as a closed volume and is a moving collider for the next one; two layers are never solved together.
Fastened parts follow the shared skeleton (weights of rig.py): the tucked part of the tee, the waistband, the interlined neckline of the blazer.
Everything else is free. Runs twice: cold (empty kernel cache, process start included) and warm.
"""
import time

T0 = time.time()
import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "phase25"), os.path.join(HERE, "..", "phase2"), os.path.join(HERE, "..")]
import ml_guard  # noqa: E402
import numpy as np  # noqa: E402
import warp as wp  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

import cloth as cl  # noqa: E402
import drape3 as d3  # noqa: E402
import finish as fi  # noqa: E402
import grid as gr  # noqa: E402
import jacket_pattern as jp  # noqa: E402
import layers as ly  # noqa: E402
from motion import FPS, FRAMES, Motion  # noqa: E402

GB = ml_guard.GB
SUB, ITER, REC = 64, 24, 4                 # substeps, iterations, substeps between two recorded shapes
VMAX = 12.0                                # m/s
DEPTH = 0.008                              # m, largest correction per substep
PRINT = 60.0                               # bending factor of the printed cloth in motion (static drape: 8): folds of a fast twist swallow letters
MOVE = {"top": dict(damp=8.0, drag=4.0), "bottom": dict(damp=14.0, drag=3.0), "jacket": dict(damp=16.0, drag=3.0)}
# 1/s. damp: loss of the motion RELATIVE to the wearer (cloth that rubs on the wearer calms down without lagging behind); drag: air drag across the cloth
CANVAS = 0.12                              # pull per substep of the interlined blazer shoulder (canvas, pads, sleeve head) towards the skeleton, times its weight squared.
# It replaces the shoulder pads of the static drape: 45 mm of extra clearance over a MOVING tee fights the fastened neckline and tears its cells.
SKIN, HEM_SKIN, CLOTH, RIM = 0.0030, 0.0022, 0.0014, 0.0008   # clearances after the simulation (m)


@wp.kernel
def skin(step: wp.array(dtype=int), T: wp.array2d(dtype=wp.mat44), rest: wp.array(dtype=wp.vec3), J: wp.array2d(dtype=int), W: wp.array2d(dtype=float), out: wp.array(dtype=wp.vec3), prev: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    p = wp.vec3(0.0, 0.0, 0.0)
    for k in range(W.shape[1]):
        p = p + W[i, k] * wp.transform_point(T[step[0], J[i, k]], rest[i])
    prev[i] = out[i]
    out[i] = p


@wp.func
def between(lift: wp.array2d(dtype=wp.vec3), step: int, sub: int, i: int):
    k = wp.min(step / sub, lift.shape[0] - 2)
    u = float(step - k * sub) / float(sub)
    return lift[k, i] * (1.0 - u) + lift[k + 1, i] * u


@wp.kernel
def fasten(step: wp.array(dtype=int), T: wp.array2d(dtype=wp.mat44), rest: wp.array(dtype=wp.vec3), J: wp.array2d(dtype=int), W: wp.array2d(dtype=float), lift: wp.array2d(dtype=wp.vec3), sub: int, idx: wp.array(dtype=int), x: wp.array(dtype=wp.vec3)):
    n = wp.tid()
    i = idx[n]
    p = between(lift, step[0], sub, i)
    for k in range(W.shape[1]):
        p = p + W[i, k] * wp.transform_point(T[step[0], J[i, k]], rest[i])
    x[i] = p


@wp.kernel
def carry(step: wp.array(dtype=int), T: wp.array2d(dtype=wp.mat44), rest: wp.array(dtype=wp.vec3), J: wp.array2d(dtype=int), W: wp.array2d(dtype=float), lift: wp.array2d(dtype=wp.vec3), sub: int, soft: wp.array(dtype=float), w: wp.array(dtype=float), keep: float, dt: float,
          x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3)):
    """Damps v towards the velocity of the skeleton at this place, and pulls interlined cloth softly towards the skeleton."""
    i = wp.tid()
    if w[i] < 1.0e-6:
        return
    a = between(lift, step[0] - 1, sub, i)
    b = between(lift, step[0], sub, i)
    for k in range(W.shape[1]):
        a = a + W[i, k] * wp.transform_point(T[step[0] - 1, J[i, k]], rest[i])
        b = b + W[i, k] * wp.transform_point(T[step[0], J[i, k]], rest[i])
    u = (b - a) / dt
    d = (v[i] - u) * (keep - 1.0)
    v[i] = v[i] + d
    x[i] = x[i] + d * dt + soft[i] * (b - x[i])


@wp.kernel
def replay(step: wp.array(dtype=int), every: int, hist: wp.array2d(dtype=wp.vec3), out: wp.array(dtype=wp.vec3), prev: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    k = step[0] / every
    u = float(step[0] - k * every) / float(every)
    a = hist[k, i]
    prev[i] = out[i]
    if u > 0.0:
        a = a + (hist[k + 1, i] - a) * u
    out[i] = a


@wp.kernel
def record(step: wp.array(dtype=int), every: int, x: wp.array(dtype=wp.vec3), n: wp.array(dtype=wp.vec3), h: wp.array(dtype=float), hist: wp.array2d(dtype=wp.vec3)):
    i = wp.tid()
    hist[step[0] / every, i] = x[i] + n[i] * h[i]


@wp.kernel
def record_cap(step: wp.array(dtype=int), every: int, first: wp.array(dtype=int), loop: wp.array(dtype=int), base: int, hist: wp.array2d(dtype=wp.vec3)):
    c = wp.tid()
    r = step[0] / every
    s = wp.vec3(0.0, 0.0, 0.0)
    for k in range(first[c], first[c + 1]):
        s = s + hist[r, loop[k]]
    hist[r, base + c] = s / float(first[c + 1] - first[c])


@wp.kernel
def contacts(mesh: wp.uint64, prev: wp.array(dtype=wp.vec3), x: wp.array(dtype=wp.vec3), pad: wp.array(dtype=float), grip: wp.array(dtype=float), par: wp.array(dtype=float), on: wp.array(dtype=float), offset: float,
             cp: wp.array(dtype=wp.vec3), cn: wp.array(dtype=wp.vec3), cd: wp.array(dtype=wp.vec3), ch: wp.array(dtype=float), mu: wp.array(dtype=float)):
    i = wp.tid()
    ch[i] = -1.0e6
    if on[i] == 0.0:
        return
    q = wp.mesh_query_point_sign_winding_number(mesh, x[i], 0.06)
    if not q.result:
        return
    m = wp.mesh_get(mesh)
    a, b, c = m.indices[3 * q.face], m.indices[3 * q.face + 1], m.indices[3 * q.face + 2]
    w = 1.0 - q.u - q.v
    p = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
    d = x[i] - p
    l = wp.length(d)
    nn = wp.mesh_eval_face_normal(mesh, q.face)
    if l > 5.0e-4:
        nn = d / l * q.sign
    cp[i] = p
    cn[i] = nn
    cd[i] = p - (prev[a] * q.u + prev[b] * q.v + prev[c] * w)          # how far the ground moved in this substep
    ch[i] = offset + pad[a] * q.u + pad[b] * q.v + pad[c] * w
    mu[i] = par[3] * (grip[a] * q.u + grip[b] * q.v + grip[c] * w)


@wp.kernel
def contact_solve(x: wp.array(dtype=wp.vec3), x0: wp.array(dtype=wp.vec3), cp: wp.array(dtype=wp.vec3), cn: wp.array(dtype=wp.vec3), cd: wp.array(dtype=wp.vec3), ch: wp.array(dtype=float), mu: wp.array(dtype=float), depth: float):
    i = wp.tid()
    c = wp.dot(x[i] - cp[i], cn[i]) - ch[i]
    if c >= 0.0 or ch[i] < -1.0:
        return
    c = wp.max(c, -depth)
    p = x[i] - c * cn[i]
    t = p - x0[i] - cd[i]
    t = t - wp.dot(t, cn[i]) * cn[i]
    l = wp.length(t)
    if l > 1.0e-9:
        p = p - t * wp.min(1.0, mu[i] * (-c) / l)
    x[i] = p


@wp.kernel
def velocity(x: wp.array(dtype=wp.vec3), x0: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), dt: float, vmax: float):
    i = wp.tid()
    u = (x[i] - x0[i]) / dt
    s = wp.length(u)
    if s > vmax:
        u = u * (vmax / s)
    v[i] = u


@wp.kernel
def advance(step: wp.array(dtype=int), last: int):
    step[0] = wp.min(step[0] + 1, last)


def top4(W):
    t = np.argsort(-W, 1)[:, :4]
    w = np.take_along_axis(W, t, 1)
    return t.astype(np.int32), (w / w.sum(1, keepdims=True)).astype(np.float32)


class Mover:
    """Moving collider: skinned by the skeleton, or a recorded garment. Same contact fields as cloth.Collider."""

    def __init__(self, W, v, tri, offset, pad=None, grip=None, on=None, hist=None):
        d, self.W_, self.offset, self.on, self.hist, self.n = W.dev, W, offset, on, hist, len(v)
        V = lambda q: wp.array(np.asarray(q, np.float32), dtype=wp.vec3, device=d)
        self.mesh = wp.Mesh(points=V(v), indices=wp.array(tri.ravel().astype(np.int32), dtype=int, device=d), support_winding_number=True)
        self.rest, self.prev = V(v), V(v)
        self.pad, self.grip = (q if isinstance(q, wp.array) else wp.array(np.full(len(v), z) if q is None else np.asarray(q, np.float32), dtype=float, device=d) for q, z in ((pad, 0.0), (grip, 1.0)))

    def skinned(self, weights):
        J, w = top4(weights)
        d = self.W_.dev
        self.J, self.w = wp.array(J, dtype=int, ndim=2, device=d), wp.array(w, dtype=float, ndim=2, device=d)
        return self

    def pose(self):
        s = self.W_
        if self.hist is None:
            wp.launch(skin, self.n, [s.step, s.Tm, self.rest, self.J, self.w], [self.mesh.points, self.prev], device=s.dev)
        else:
            wp.launch(replay, self.n, [s.step, REC, self.hist], [self.mesh.points, self.prev], device=s.dev)
        self.mesh.refit()


class World(d3.Bench3):
    def __init__(self, frames):
        super().__init__("outputs/multi_layer/gate1", f"{GB}/outputs/gate2/states")
        self.m, self.frames, self.last = Motion(), frames, (frames - 1) * SUB
        T = np.stack([self.m.fk(k / SUB) for k in range(self.last + 1)])
        self.Tm, self.step = wp.array(T.astype(np.float32), dtype=wp.mat44, ndim=2, device=self.dev), wp.zeros(1, dtype=int, device=self.dev)
        self.presets["top"]["xpbd"]["zones_bending_factor"] = {**self.presets["top"]["xpbd"]["zones_bending_factor"], "print_static": PRINT}
        self.L = {n: ly.Layer(n) for n in ly.OUTFIT}
        self.WB = self.m.W
        n = len(self.m.names)
        self.Wg = {}
        for k in ly.OUTFIT:                                                                  # weights without springs
            w = np.load(f"{ly.WORK}/a_{k}.npz")["W_dense"][:, :n]
            self.Wg[k] = w / np.maximum(w.sum(1, keepdims=True), 1e-9)
        jacket = self.jacket()                                                               # builds the form, which the shoulder pads need
        g = {}
        for k in ("top", "bottom"):                                                          # solver set-up as in Gate 2, start shape = finished state
            g[k] = (self.tee(2, True) if k == "top" else self.bottom(2))[:2]
        g["jacket"] = jacket
        self.G = g
        y = self.L["top"].raw["pattern_y"]
        band = np.zeros(len(self.L["bottom"].X1), bool)
        band[self.L["bottom"].g1["band"]] = True
        self.fast = {"top": y <= -0.425, "bottom": band, "jacket": jp.canvas(g["jacket"][0]) > 0.98}
        self.pat_y = y
        # the tee is held between skin and blazer around the blazer's neckline: loose cloth that bunched up there (57 mm) went through the collar
        d = cKDTree(jacket[0]["form"][jacket[0]["ids"]["stand"][0]]).query(self.L["top"].X1)[0]
        self.soft = {"top": CANVAS * (1 - gr.smooth((d - 0.04) / 0.10)) ** 2, "bottom": np.zeros(len(band)), "jacket": CANVAS * self.interlining(g["jacket"][0]) ** 2}
        self.h = {"top": np.full(len(y), 0.0014), "bottom": 0.0018 + self.trim, "jacket": np.full(len(self.L["jacket"].X1), 0.0024)}
        self.graphs, self.loops = {}, {}

    def interlining(self, P):
        """1 at the neckline, falling to 0 at 200 mm from it; the sleeve head follows with the shoulder it is sewn to."""
        X = P["form"]
        d = cKDTree(X[P["ids"]["stand"][0]]).query(X)[0]
        w = 1 - gr.smooth((d - 0.03) / 0.19)
        head = gr.smooth((X[:, 2] - 1.25) / 0.08) * gr.smooth((0.31 - np.abs(X[:, 0])) / 0.06)
        for n, a in P["ids"].items():
            if n.startswith("sleeve"):
                w[a] = 0
        return np.maximum(w, 0.55 * head * (np.abs(X[:, 0]) > 0.12))

    def body_mover(self, kind):
        c = self.body(kind)
        return Mover(self, c.v, c.tri, c.offset, c.pad, c.grip).skinned(self.WB)

    def solid_skinned(self, n, offset, on=None, grip=0.8):
        """Closed volume of a garment that follows the skeleton: only what lies at the waistband matters here."""
        L = self.L[n]
        V, F = gr.solid(L.X1 + ly.normals(L.X1, L.T1) * self.h[n][:, None], L.T1)
        W = np.concatenate([self.Wg[n]] + [self.Wg[n][np.array(q)].mean(0, keepdims=True) for q in gr.boundary_loops(L.T1)])
        return Mover(self, V, F, offset, grip=np.full(len(V), grip), on=on).skinned(W)

    def solid_recorded(self, n, offset, pad=None, grip=1.0):
        L = self.L[n]
        V, F = gr.solid(L.X1 + ly.normals(L.X1, L.T1) * self.h[n][:, None], L.T1)
        return Mover(self, V, F, offset, pad=pad, grip=np.full(len(V), grip), hist=self.hist[n])

    # --- one garment
    def prepare(self, n):
        P, S = self.G[n]
        d, L, N = self.dev, self.L[n], S.n
        if n == "top":
            cols = [self.body_mover("top"), self.solid_skinned("bottom", cl.LAYER, on=self.pat_y > -0.421)]
        elif n == "bottom":
            cols = [self.body_mover("bottom"), self.solid_recorded("top", 0.0022)]
        else:
            cols = [self.body_mover("bottom"), self.solid_recorded("top", cl.LAYER), self.solid_recorded("bottom", cl.LAYER)]
        free = ~self.fast[n]
        buf = []
        for c in cols:
            on = free if c.on is None else free & np.asarray(c.on, bool)
            V = lambda: wp.zeros(N, dtype=wp.vec3, device=d)
            buf.append([V(), V(), V(), wp.zeros(N, dtype=float, device=d), wp.zeros(N, dtype=float, device=d), S.F(on.astype(float))])
        w = S.w.numpy()
        S.w.assign(np.where(self.fast[n], 1e-9, w).astype(np.float32))
        J, W = top4(self.Wg[n])
        rest, J, W, idx = S.V(L.X1), wp.array(J, dtype=int, ndim=2, device=d), wp.array(W, dtype=float, ndim=2, device=d), wp.array(np.flatnonzero(self.fast[n]).astype(np.int32), dtype=int, device=d)
        loops = gr.boundary_loops(L.T1)
        lift = wp.array(self.path(n), dtype=wp.vec3, ndim=2, device=d)
        first, flat = np.r_[0, np.cumsum([len(q) for q in loops])], np.concatenate(loops)
        self.hist = getattr(self, "hist", {})
        self.hist[n] = wp.zeros((self.last // REC + 1, N + len(loops)), dtype=wp.vec3, device=d)
        first, flat, h = wp.array(first.astype(np.int32), dtype=int, device=d), wp.array(flat.astype(np.int32), dtype=int, device=d), S.F(self.h[n])
        q = MOVE[n]
        par, soft, keep = S.F([1.0, 0.0, 1.0, S.fab["friction"]]), S.F(self.soft[n]), float(np.exp(-q["damp"] * S.dt))
        X = wp.launch

        def normals():
            S.nrm.zero_()
            X(cl.face_n, len(S.f), [S.f, S.x], [S.nrm], device=d)
            X(cl.unit_n, N, [S.nrm], device=d)

        def rec():
            normals()
            X(record, N, [self.step, REC, S.x, S.nrm, h], [self.hist[n]], device=d)
            X(record_cap, len(loops), [self.step, REC, first, flat, N], [self.hist[n]], device=d)

        def substep():
            X(advance, 1, [self.step, self.last], device=d)
            for c in cols:
                c.pose()
            normals()
            X(cl.predict, N, [S.x, S.v, S.x0, S.nrm, S.w, par, q["drag"], S.dt], device=d)
            X(carry, N, [self.step, self.Tm, rest, J, W, lift, SUB, soft, S.w, keep, S.dt], [S.x, S.v], device=d)
            X(fasten, len(idx), [self.step, self.Tm, rest, J, W, lift, SUB, idx], [S.x], device=d)
            S.grid.build(S.x, cl.SELF_R)
            X(cl.self_contact, N, [S.grid.id, S.x, S.rest, S.w, cl.SELF_R], [S.dx], device=d)
            X(cl.add, N, [S.x, S.dx], device=d)
            S.LE.zero_(), S.LB.zero_()

            def find():
                for c, b in zip(cols, buf):
                    X(contacts, N, [c.mesh.id, c.prev, S.x, c.pad, c.grip, par, b[5], c.offset], b[:5], device=d)

            def solve():
                for b in reversed(buf):                                                      # the skin has the last word
                    X(contact_solve, N, [S.x, S.x0, *b[:5], DEPTH], device=d)
            half = max(1, ITER // 2)
            for i in range(ITER):
                if i % half == 0:
                    find()
                for a, b in zip(S.bc[:-1], S.bc[1:]):
                    X(cl.bend, int(b - a), [int(a), S.S, S.RB, S.AB, S.LB, S.x, S.w, S.dt], device=d)
                for a, b in zip(S.ec[:-1], S.ec[1:]):
                    X(cl.stretch, int(b - a), [int(a), S.E, S.R, S.AE, S.LE, S.x, S.w, S.dt], device=d)
                solve()
            find(), solve()
            X(velocity, N, [S.x, S.x0, S.v, S.dt, VMAX], device=d)
        with wp.ScopedCapture(device=d) as c0:
            for c in cols:
                c.pose()
                c.pose()
            rec()
        with wp.ScopedCapture(device=d) as c1:
            for _ in range(REC):
                substep()
            rec()
        self.graphs[n] = (c0.graph, c1.graph, cols, buf, (rest, J, W, idx, first, flat, h, par, soft), lift)

    def path(self, n):
        """Offsets (frames, n, 3) from the plain skeleton path to the path of Arch A, which is clear of skin and of the other layers in all frames. F00 keeps the finished static state."""
        L, (J, W) = self.L[n], top4(self.Wg[n])
        d = np.c_[np.load(f"{ly.WORK}/a_{n}.npz")["X_dense"] - L.X1, np.zeros(len(L.X1))]
        return np.stack([gr.smooth(np.array(k / 3.0)) * np.einsum("vk,vkab,vb->va", W, self.m.fk(float(k))[J][:, :, :3], d) for k in range(self.frames)]).astype(np.float32)

    def simulate(self, n):
        if n not in self.graphs:
            self.prepare(n)
        S = self.G[n][1]
        for q in (S.x, S.x0, S.rest):
            q.assign(self.L[n].X1.astype(np.float32))
        S.v.zero_(), self.step.zero_()
        wp.capture_launch(self.graphs[n][0])
        wp.synchronize_device(self.dev)
        t, out, sp = time.time(), [self.L[n].X1.astype(np.float32)], []
        for _ in range(1, self.frames):
            for _ in range(SUB // REC):
                wp.capture_launch(self.graphs[n][1])
            out.append(S.x.numpy().copy())
            sp.append(round(float(np.percentile(np.linalg.norm(S.v.numpy(), axis=1), 99)), 2))
        sec = time.time() - t
        X = np.stack(out).astype(float)
        if not np.isfinite(X).all():
            raise SystemExit(f"{n}: simulation diverged")
        return X, sec, sp

    # --- clearance of the finished frames, wearing order, both grids
    def finish(self, X):
        t0, names = time.time(), list(X)
        D, W, log = {n: [] for n in names}, {n: [] for n in names}, {f"{n}_{g}": [] for n in names for g in ("dense", "web")}
        body = self.body("bottom")
        y1 = self.pat_y
        P0h = {n: self.h[n][self.L[n].sub] for n in names}

        ride, tris, self.pieces = {}, {}, {0: [], 1: []}
        if "jacket" in names:                                                                # sewn-on pieces of the blazer: the vent underlap hangs up to 12 mm inside the shell and has to clear the trousers itself
            J = self.L["jacket"].web()
            t, q = J.dense_trims()
            ride = {0: ly.Ride(J.X0, J.T0, J.h, J.trim0, J.trim_t0), 1: ly.Ride(J.X1, J.T1, J.h, t, q)}
            tris = {0: J.trim_t0, 1: np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])}
            log["jacket_pieces_dense"], log["jacket_pieces_web"] = [], []

        def clear(x, T, layers, k, thick, both=True):
            N = ly.normals(x, T)
            near = np.zeros(len(x), bool)
            for c, target, _ in layers:
                near |= fi.gaps(x, c.mesh, self.dev)[0] < np.max(target) + 0.012
            f = T[near[T].any(1)]
            if not len(f):
                return x, 0.0
            y, i = fi.clear(x, f, layers, self.dev, k=k, normals=N if both else None, thick=thick)
            return y, round(1000 * float(np.linalg.norm(y - x, axis=1).max()), 2)
        for k in range(self.frames):
            body.mesh.points.assign(self.m.skin(self.m.fk(float(k))).astype(np.float32))
            body.mesh.refit()
            for lev, out in ((1, D), (0, W)):
                T = {n: self.L[n].T1 if lev else self.L[n].T0 for n in names}
                x = {n: X[n][k] if lev else D[n][k][self.L[n].sub] for n in names}
                h = {n: self.h[n] if lev else P0h[n] for n in names}
                solid = lambda n: cl.Collider(*gr.solid(x[n] + ly.normals(x[n], T[n]) * h[n][:, None], T[n]), self.dev, 0.0)
                g, kk = ("dense", 2) if lev else ("web", 6)
                moved = {}
                skin_t = HEM_SKIN if "top" in names else SKIN
                if "top" in names:
                    x["top"], moved["top"] = clear(x["top"], T["top"], [(body, HEM_SKIN, None), (body, SKIN, (y1 if lev else y1[self.L["top"].sub]) > -0.42)], kk, 0.0014)
                if "bottom" in names:
                    x["bottom"], moved["bottom"] = clear(x["bottom"], T["bottom"], [(body, SKIN, None), (solid("top"), CLOTH, None)], kk, 0.0018)
                    band = cl.Collider(*gr.shell(x["bottom"], ly.normals(x["bottom"], T["bottom"]), h["bottom"], T["bottom"]), self.dev, 0.0)
                    x["top"], q = clear(x["top"], T["top"], [(band, RIM, None), (body, skin_t, None)], kk + 1, 0.0014)
                    moved["top"] = max(moved["top"], q)
                if "jacket" in names:
                    under = [(solid("top"), CLOTH, None), (solid("bottom"), CLOTH, None)]
                    x["jacket"], moved["jacket"] = clear(x["jacket"], T["jacket"], [(body, SKIN, None), *under], kk, 0.0024)
                    p0 = ride[lev].at(x["jacket"])
                    p, _ = fi.clear(p0, tris[lev], under, self.dev, k=kk)
                    self.pieces[lev].append(p), log[f"jacket_pieces_{g}"].append(round(1000 * float(np.linalg.norm(p - p0, axis=1).max()), 2))
                for n in names:
                    out[n].append(x[n]), log[f"{n}_{g}"].append(moved.get(n, 0.0))
        return {n: np.stack(v) for n, v in D.items()}, {n: np.stack(v) for n, v in W.items()}, log, time.time() - t0

    def strain(self, n, X):
        """Tension (%) against the rest lengths of the pattern, all frames."""
        S = self.G[n][1]
        e = np.stack([100 * (np.linalg.norm(x[S.e[:, 0]] - x[S.e[:, 1]], axis=1) / S.l - 1) for x in X])
        q = lambda a: [round(float(v), 2) for v in np.percentile(a, [50, 95, 99, 100])]
        p = np.percentile(e, 99, axis=1)
        return dict(all_edges_pct_p50_p95_p99_max=q(e), grain_pct_p50_p95_p99_max=q(e[:, ~S.diag]), p99_per_frame=p.round(2).tolist(), p99_worst_frame=int(p.argmax()), max_per_frame=e.max(1).round(1).tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=ly.WORK)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--only", default="top,bottom,jacket")
    ap.add_argument("--frames", type=int, default=FRAMES)
    ap.add_argument("--tag", default="b")
    ap.add_argument("--reuse", action="store_true", help="development: blazer only, over the raw frames of the last run (recorded shapes interpolated between frames)")
    ap.add_argument("--clear-only", action="store_true", help="development: only the clearance step, from the raw frames of the last run")
    a = ap.parse_args()
    kernels = f"{GB}/tmp/phase3_kernels_{os.getpid()}"
    wp.config.kernel_cache_dir = kernels
    names = a.only.split(",")
    try:
        w = World(a.frames)
        t_setup = time.time() - T0

        def run():
            X, sec, sp = {}, {}, {}
            for n in ("top", "bottom") if a.reuse and not a.clear_only else ():
                X[n], sp[n] = np.load(f"{a.out}/b_{n}_raw.npy").astype(float), []
                L = w.L[n]
                V = np.stack([gr.solid(x + ly.normals(x, L.T1) * w.h[n][:, None], L.T1)[0] for x in X[n]])
                t = np.arange(w.last // REC + 1) / (SUB // REC)
                k = np.minimum(t.astype(int), len(V) - 2)
                w.hist = getattr(w, "hist", {})
                w.hist[n] = wp.array((V[k] + (t - k)[:, None, None] * (V[k + 1] - V[k])).astype(np.float32), dtype=wp.vec3, ndim=2, device=w.dev)
            if a.clear_only:
                X, sp = {n: np.load(f"{a.out}/b_{n}_raw.npy").astype(float) for n in names}, {n: [] for n in names}
            for n in [] if a.clear_only else ["jacket"] if a.reuse else names:
                t = time.time()
                X[n], s, sp[n] = w.simulate(n)
                sec[n] = dict(simulation=round(s, 2), with_setup=round(time.time() - t, 2))
            t = time.time()
            D, W, log, fin = w.finish(X)
            return X, D, W, log, dict(layers=sec, clearance_and_web=round(fin, 2)), sp
        t = time.time()
        X, D, W, log, clock, speed = run()
        cold, warm, warm_clock, rerun = time.time() - T0, None, None, None
        if not a.once:
            t = time.time()
            X2, D, W, log, warm_clock, speed = run()
            warm = time.time() - t
            rerun = {n: dict(zip(("p50", "p99", "max"), (round(float(q), 2) for q in np.percentile(np.linalg.norm(X2[n] - X[n], axis=2) * 1000, [50, 99, 100])))) for n in names}
            X = X2
    finally:
        shutil.rmtree(kernels, ignore_errors=True)
    for n in names:
        L = w.L[n].web()
        r0, r1 = ly.Ride(L.X0, L.T0, L.h, L.trim0, L.trim_t0), ly.Ride(L.X1, L.T1, L.h, *L.dense_trims())
        own = w.pieces if n == "jacket" else {0: [r0.at(x) for x in W[n]], 1: [r1.at(x) for x in D[n]]}
        np.save(f"{a.out}/{a.tag}_{n}_web.npy", np.stack([np.concatenate(q) for q in zip(W[n], own[0])]).astype(np.float32))
        np.save(f"{a.out}/{a.tag}_{n}_dense.npy", np.stack([np.concatenate(q) for q in zip(D[n], own[1])]).astype(np.float32))
        np.save(f"{a.out}/{a.tag}_{n}_raw.npy", X[n].astype(np.float32))
    r = dict(warp=wp.config.version, device=w.dev.name, substeps=SUB, iterations=ITER, fps=FPS, frames=a.frames, contact_mm=1000 * cl.CONTACT, layer_mm=1000 * cl.LAYER, recorded_every_substeps=REC,
             fabrics={n: w.G[n][1].fab for n in names}, motion_parameters=MOVE, canvas_pull_per_substep=CANVAS, print_bending_factor=PRINT, fastened_vertices={n: int(w.fast[n].sum()) for n in names}, vertices={n: w.G[n][1].n for n in names},
             cold_start_sec=round(cold, 2), cold_setup_sec=round(t_setup, 2), cold_layers_sec=clock, warm_total_sec=None if warm is None else round(warm, 2), warm_layers_sec=warm_clock,
             timing_scope="simulation: 23 frame intervals (F00 is the finished Gate 3 state). Joint matrices are precomputed input; cold contains imports, set-up, kernel compilation, simulation and clearance.",
             strain={n: w.strain(n, D[n]) for n in names}, speed_p99_m_s=speed, rerun_difference_mm=rerun, clearance_moved_max_mm=log, loaded_modules=sorted({x.split(".")[0] for x in sys.modules if not x.startswith("_")}))
    with open(f"{a.out}/{a.tag}_stats.json", "w") as f:
        json.dump(r, f, indent=1)
    if os.environ.get("ML_STATS_JSON"):
        json.dump({"cold_start_sec": r["cold_start_sec"], "warm_infer_sec": r["warm_total_sec"]}, open(os.environ["ML_STATS_JSON"], "w"))
    print(json.dumps({k: v for k, v in r.items() if k not in ("loaded_modules", "fabrics", "timing_scope")}))


if __name__ == "__main__":
    main()
