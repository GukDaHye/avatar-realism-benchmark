#!/usr/bin/env python3
"""GPU XPBD cloth on the animated GNM Body, written in NVIDIA Warp. Run under gpu_lock_h200.sh + vram_monitor_h200.py.

  warp_xpbd_cloth.py --garment c_blazer [--substeps 64] [--iterations 24]

Per substep: skin the body from the continuous motion curves, refit its BVH, predict (gravity, air drag), then Gauss-Seidel
sweeps over graph-coloured constraints: edge stretch, dihedral bending (discrete shells: stiffness k * 3 |e|^2 / area, rest
angle = prepared shape), links between stacked layers (lapel, collar), body contact with friction. Only anchor vertices are
kinematic: they follow the skin weights of the body point below them. Self contact is a particle repulsion once per substep.
Everything is captured in one CUDA graph per substep. The first simulation includes kernel compilation (cold), the second is warm.

Writes work/<garment>/warp_sim.npy (24, sim vertices, 3), warp_display.npy (24, display vertices, 3) and warp_stats.json.
"""
import time

T0 = time.time()
import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402
import warp as wp  # noqa: E402

import p25  # noqa: E402
from build_dynamic_motion import FPS, FRAMES, Motion  # noqa: E402

FABRICS = {  # density kg/m2 (cloth + lining), bending N m, membrane N/m, friction, air drag 1/s
    "wool_blazer": dict(density=0.38, bend=1.6e-4, stretch=6000.0, friction=0.35, drag=1.2),
    "tweed_skirt": dict(density=0.45, bend=3.0e-4, stretch=6000.0, friction=0.12, drag=1.2),
    "cotton_shirt": dict(density=0.14, bend=1.4e-5, stretch=4000.0, friction=0.30, drag=2.0)}
STIFF = 8.0       # bending factor of waistband, collar, lapel, cuff edges
THICKNESS = 0.0032  # contact offset of the cloth from the skin
SELF_R = 0.0055


def colour(cons, n):
    """Greedy colouring: no two constraints of one colour share a vertex. Returns the order and the colour offsets."""
    used = [0] * n
    col = np.empty(len(cons), int)
    for i, c in enumerate(cons.tolist()):
        b = 0
        for k in c:
            b |= used[k]
        x = (~b & (b + 1)).bit_length() - 1
        col[i] = x
        for k in c:
            used[k] |= 1 << x
    order = np.argsort(col, kind="stable")
    return order, np.r_[0, np.cumsum(np.bincount(col))]


@wp.kernel
def skin(step: wp.array(dtype=int), T: wp.array2d(dtype=wp.mat44), rest: wp.array(dtype=wp.vec3), J: wp.array2d(dtype=int),
         W: wp.array2d(dtype=float), out: wp.array(dtype=wp.vec3), prev: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    p = wp.vec3(0.0, 0.0, 0.0)
    for k in range(W.shape[1]):
        p = p + W[i, k] * wp.transform_point(T[step[0], J[i, k]], rest[i])
    prev[i] = out[i]
    out[i] = p


@wp.kernel
def predict(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), w: wp.array(dtype=float), x0: wp.array(dtype=wp.vec3),
            pin: wp.array(dtype=int), pinpos: wp.array(dtype=wp.vec3), n: wp.array(dtype=wp.vec3), drag: float, damp: wp.array(dtype=float), dt: float):
    i = wp.tid()
    x0[i] = x[i]
    if pin[i] >= 0:
        x[i] = pinpos[pin[i]]
        return
    vn = wp.dot(v[i], n[i]) * n[i]
    vel = (v[i] - vn) * wp.exp(-0.25 * drag * dt) + vn * wp.exp(-drag * dt)  # air resists motion across the cloth
    vel = vel * damp[0] + wp.vec3(0.0, 0.0, -9.81) * dt
    v[i] = vel
    x[i] = x[i] + vel * dt


@wp.kernel
def contacts(mesh: wp.uint64, prev: wp.array(dtype=wp.vec3), x: wp.array(dtype=wp.vec3), pin: wp.array(dtype=int),
             cp: wp.array(dtype=wp.vec3), cn: wp.array(dtype=wp.vec3), cd: wp.array(dtype=wp.vec3), on: wp.array(dtype=int)):
    i = wp.tid()
    on[i] = 0
    if pin[i] >= 0:
        return
    q = wp.mesh_query_point_sign_normal(mesh, x[i], 0.05)
    if not q.result:
        return
    m = wp.mesh_get(mesh)
    a, b, c = m.indices[3 * q.face], m.indices[3 * q.face + 1], m.indices[3 * q.face + 2]
    p = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
    d = x[i] - p
    l = wp.length(d)
    nf = wp.mesh_eval_face_normal(mesh, q.face)
    nn = nf
    if l > 5.0e-4:
        nn = d / l * q.sign
    cp[i] = p
    cn[i] = nn
    cd[i] = p - (prev[a] * q.u + prev[b] * q.v + prev[c] * (1.0 - q.u - q.v))
    on[i] = 1


@wp.kernel
def contact_solve(x: wp.array(dtype=wp.vec3), x0: wp.array(dtype=wp.vec3), cp: wp.array(dtype=wp.vec3), cn: wp.array(dtype=wp.vec3),
                  cd: wp.array(dtype=wp.vec3), on: wp.array(dtype=int), h: float, mu: float):
    i = wp.tid()
    if on[i] == 0:
        return
    c = wp.dot(x[i] - cp[i], cn[i]) - h
    if c >= 0.0:
        return
    p = x[i] - c * cn[i]
    t = (p - x0[i]) - cd[i]
    t = t - wp.dot(t, cn[i]) * cn[i]
    l = wp.length(t)
    if l > 1.0e-9:
        p = p - t * wp.min(1.0, mu * (-c) / l)
    x[i] = p


@wp.kernel
def stretch(off: int, e: wp.array2d(dtype=int), rest: wp.array(dtype=float), alpha: wp.array(dtype=float), lam: wp.array(dtype=float),
            x: wp.array(dtype=wp.vec3), w: wp.array(dtype=float), dt: float):
    k = off + wp.tid()
    i, j = e[k, 0], e[k, 1]
    s = w[i] + w[j]
    if s == 0.0:
        return
    d = x[i] - x[j]
    l = wp.length(d)
    if l < 1.0e-9:
        return
    c = l - rest[k]
    a = alpha[k]
    if c < 0.0:
        a = a * 40.0   # woven cloth buckles easily under compression
    at = a / (dt * dt)
    dl = (-c - at * lam[k]) / (s + at)
    lam[k] += dl
    g = d / l * dl
    x[i] = x[i] + g * w[i]
    x[j] = x[j] - g * w[j]


@wp.kernel
def bend(off: int, s: wp.array2d(dtype=int), rest: wp.array(dtype=float), alpha: wp.array(dtype=float), lam: wp.array(dtype=float),
         x: wp.array(dtype=wp.vec3), w: wp.array(dtype=float), dt: float):
    k = off + wp.tid()
    a, b, c, d = s[k, 0], s[k, 1], s[k, 2], s[k, 3]
    xa, xb, xc, xd = x[a], x[b], x[c], x[d]
    e = xb - xa
    l = wp.length(e)
    n0 = wp.cross(e, xc - xa)
    n1 = wp.cross(xd - xa, e)
    q0, q1 = wp.dot(n0, n0), wp.dot(n1, n1)
    if l < 1.0e-7 or q0 < 1.0e-18 or q1 < 1.0e-18:
        return
    ang = wp.atan2(wp.dot(wp.cross(n0, n1), e) / l, wp.dot(n0, n1))
    C = ang - rest[k]
    if C > 3.14159265:
        C = C - 6.2831853
    if C < -3.14159265:
        C = C + 6.2831853
    # gradients of the dihedral angle (Bridson et al. 2003)
    gc = -l / q0 * n0
    gd = -l / q1 * n1
    ga = -(wp.dot(xc - xb, e) / (l * q0) * n0 + wp.dot(xd - xb, e) / (l * q1) * n1)
    gb = -(gc + gd + ga)
    s2 = w[a] * wp.dot(ga, ga) + w[b] * wp.dot(gb, gb) + w[c] * wp.dot(gc, gc) + w[d] * wp.dot(gd, gd)
    at = alpha[k] / (dt * dt)
    if s2 + at <= 0.0:
        return
    dl = (-C - at * lam[k]) / (s2 + at)
    lam[k] += dl
    x[a] = xa + ga * dl * w[a]
    x[b] = xb + gb * dl * w[b]
    x[c] = xc + gc * dl * w[c]
    x[d] = xd + gd * dl * w[d]


@wp.kernel
def self_contact(grid: wp.uint64, x: wp.array(dtype=wp.vec3), rest: wp.array(dtype=wp.vec3), w: wp.array(dtype=float), r: float,
                 dx: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    out = wp.vec3(0.0, 0.0, 0.0)
    cnt = int(0)
    for j in wp.hash_grid_query(grid, x[i], r):
        if j == i or wp.length(rest[i] - rest[j]) < 2.5 * r:
            continue
        d = x[i] - x[j]
        l = wp.length(d)
        if l < r and l > 1.0e-8:
            s = w[i] + w[j]
            if s > 0.0:
                out = out + d / l * (r - l) * (w[i] / s)
                cnt += 1
    if cnt > 0:
        out = out / float(cnt)
    dx[i] = out


@wp.kernel
def add(x: wp.array(dtype=wp.vec3), dx: wp.array(dtype=wp.vec3)):
    x[wp.tid()] += dx[wp.tid()]


@wp.kernel
def velocity(x: wp.array(dtype=wp.vec3), x0: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), dt: float):
    i = wp.tid()
    u = (x[i] - x0[i]) / dt
    s = wp.length(u)
    if s > 12.0:
        u = u * (12.0 / s)
    v[i] = u


@wp.kernel
def clear_n(n: wp.array(dtype=wp.vec3)):
    n[wp.tid()] = wp.vec3(0.0, 0.0, 0.0)


@wp.kernel
def face_n(f: wp.array2d(dtype=int), x: wp.array(dtype=wp.vec3), n: wp.array(dtype=wp.vec3)):
    k = wp.tid()
    a, b, c = f[k, 0], f[k, 1], f[k, 2]
    m = wp.cross(x[b] - x[a], x[c] - x[a])
    wp.atomic_add(n, a, m)
    wp.atomic_add(n, b, m)
    wp.atomic_add(n, c, m)


@wp.kernel
def unit_n(n: wp.array(dtype=wp.vec3)):
    n[wp.tid()] = wp.normalize(n[wp.tid()])


@wp.kernel
def advance(step: wp.array(dtype=int), last: int):
    step[0] = wp.min(step[0] + 1, last)


class Cloth:
    def __init__(self, name, motion, a, dev):
        z = np.load(f"{p25.WORK}/{name}/prepared.npz")
        self.fab = dict(FABRICS[p25.FABRIC[name[2:]]])
        for k in ("bend", "stretch", "density", "friction", "drag"):
            if getattr(a, k, None) is not None:
                self.fab[k] = getattr(a, k)
        fab, self.dev = self.fab, dev
        self.x_rest, f = z["sv"], z["sf"]
        n = self.n = len(self.x_rest)
        pinned = z["s_anchor"]
        fa = np.linalg.norm(p25.face_normals(self.x_rest, f, False), axis=1) / 2
        area = np.zeros(n)
        for k in range(3):
            np.add.at(area, f[:, k], fa / 3)
        w = np.where(pinned, 0, 1 / np.maximum(area * fab["density"], 2e-6))
        # stretch + layer links
        e, _ = p25.edges(f)
        L = np.linalg.norm(self.x_rest[e[:, 0]] - self.x_rest[e[:, 1]], axis=1)
        pr = z["s_layer"]
        Lp = np.linalg.norm(self.x_rest[pr[:, 0]] - self.x_rest[pr[:, 1]], axis=1)
        E, R = np.concatenate([e, pr]), np.r_[L, Lp]
        al = np.r_[np.full(len(e), 1 / fab["stretch"]), np.full(len(pr), 1 / 400.0)]
        o, self.ec = colour(E, n)
        self.nstretch = len(E)
        E, R, al = E[o], R[o], al[o]
        # bending
        s = p25.dihedral_setup(f)
        th, wgt = p25.dihedral(self.x_rest, s)
        stiff = np.zeros(n, bool)
        stiff[pr.ravel()] = True
        for lp in p25.boundary_loops(f, n):
            stiff[lp] = True
        kb = fab["bend"] * np.where(stiff[s[:, :2]].all(1), STIFF, 1.0)
        ab = 1 / (kb * np.minimum(wgt, 60))
        o, self.bc = colour(s, n)
        s, th, ab = s[o], th[o], ab[o]
        self.nbend = len(s)
        V = lambda q: wp.array(np.asarray(q, np.float32), dtype=wp.vec3, device=dev)
        F = lambda q: wp.array(np.asarray(q, np.float32), dtype=float, device=dev)
        I = lambda q, d=1: wp.array(np.asarray(q, np.int32), dtype=int, ndim=d, device=dev)
        self.x, self.v, self.x0, self.normal, self.dx = V(self.x_rest), V(0 * self.x_rest), V(self.x_rest), V(0 * self.x_rest), V(0 * self.x_rest)
        self.rest, self.w = V(self.x_rest), F(w)
        self.E, self.R, self.AE, self.LE = I(E, 2), F(R), F(al), F(0 * R)
        self.S, self.TH, self.AB, self.LB = I(s, 2), F(th), F(ab), F(0 * th)
        self.f = I(f, 2)
        self.cp, self.cn, self.cd, self.on = V(0 * self.x_rest), V(0 * self.x_rest), V(0 * self.x_rest), I(np.zeros(n))
        # body
        self.S_, self.dt, self.it = a.substeps, 1.0 / (FPS * a.substeps), a.iterations
        steps = (FRAMES - 1) * a.substeps
        T = np.stack([motion.fk(k / a.substeps) for k in range(steps + 1)])
        self.T = wp.array(T.astype(np.float32), dtype=wp.mat44, ndim=2, device=dev)
        top = np.argsort(-motion.W, 1)[:, :10]
        W = np.take_along_axis(motion.W, top, 1)
        self.bodyJ, self.bodyW = I(top, 2), wp.array((W / W.sum(1, keepdims=True)).astype(np.float32), dtype=float, ndim=2, device=dev)
        q = motion.quads[motion.ext[motion.quads].all(1)]
        tri = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        self.b_rest, self.b, self.bprev = V(motion.v0), V(motion.v0), V(motion.v0)
        self.mesh = wp.Mesh(points=self.b, indices=wp.array(tri.ravel().astype(np.int32), dtype=int, device=dev))
        # pins follow the interpolated skin weights of the body point below them
        pid = np.flatnonzero(pinned)
        surf = p25.Surface(motion.v0, tri)
        t, bary, _ = surf.query(self.x_rest[pid])
        Wp = np.einsum("nk,nkj->nj", bary, motion.W[tri[t]])
        top = np.argsort(-Wp, 1)[:, :10]
        W = np.take_along_axis(Wp, top, 1)
        pi = np.full(n, -1)
        pi[pid] = np.arange(len(pid))
        self.pin, self.pinJ = I(pi), I(top, 2)
        self.pinW = wp.array((W / W.sum(1, keepdims=True)).astype(np.float32), dtype=float, ndim=2, device=dev)
        self.p_rest, self.p, self.pprev, self.npin = V(self.x_rest[pid]), V(self.x_rest[pid]), V(self.x_rest[pid]), len(pid)
        self.step, self.last = I([0]), steps
        self.damp = F([1.0])
        self.grid = wp.HashGrid(128, 128, 128, device=dev)
        self.graph = None

    def reset(self):
        for q in (self.x, self.x0):
            q.assign(self.rest)
        self.v.zero_()
        self.step.zero_()

    def substep(self):
        L, d, n = wp.launch, self.dev, self.n
        L(skin, len(self.b), [self.step, self.T, self.b_rest, self.bodyJ, self.bodyW], [self.b, self.bprev], device=d)
        self.mesh.refit()
        L(skin, self.npin, [self.step, self.T, self.p_rest, self.pinJ, self.pinW], [self.p, self.pprev], device=d)
        L(clear_n, n, [self.normal], device=d)
        L(face_n, len(self.f), [self.f, self.x], [self.normal], device=d)
        L(unit_n, n, [self.normal], device=d)
        L(predict, n, [self.x, self.v, self.w, self.x0, self.pin, self.p, self.normal, self.fab["drag"], self.damp, self.dt], device=d)
        self.grid.build(self.x, SELF_R)
        L(self_contact, n, [self.grid.id, self.x, self.rest, self.w, SELF_R], [self.dx], device=d)
        L(add, n, [self.x, self.dx], device=d)
        self.LE.zero_()
        self.LB.zero_()
        half = max(1, self.it // 2)
        for i in range(self.it):
            if i % half == 0:
                L(contacts, n, [self.mesh.id, self.bprev, self.x, self.pin], [self.cp, self.cn, self.cd, self.on], device=d)
            for a, b in zip(self.bc[:-1], self.bc[1:]):
                L(bend, int(b - a), [int(a), self.S, self.TH, self.AB, self.LB, self.x, self.w, self.dt], device=d)
            for a, b in zip(self.ec[:-1], self.ec[1:]):
                L(stretch, int(b - a), [int(a), self.E, self.R, self.AE, self.LE, self.x, self.w, self.dt], device=d)
            L(contact_solve, n, [self.x, self.x0, self.cp, self.cn, self.cd, self.on, THICKNESS, self.fab["friction"]], device=d)
        L(contacts, n, [self.mesh.id, self.bprev, self.x, self.pin], [self.cp, self.cn, self.cd, self.on], device=d)
        L(contact_solve, n, [self.x, self.x0, self.cp, self.cn, self.cd, self.on, THICKNESS, 0.0], device=d)
        L(velocity, n, [self.x, self.x0, self.v, self.dt], device=d)

    def run(self, settle_frames):
        """Settle on the resting body, then 24 frames. Returns positions per frame and timings."""
        if self.graph is None:
            with wp.ScopedCapture(device=self.dev) as c:
                self.substep()
            self.graph = c.graph
            with wp.ScopedCapture(device=self.dev) as c:
                wp.launch(advance, 1, [self.step, self.last], device=self.dev)
            self.adv = c.graph
        self.reset()
        wp.synchronize_device(self.dev)
        t0 = time.time()
        speed = []
        for k in range(settle_frames):
            # heavy damping first, then almost free, so that the drape is an equilibrium and not a frozen fall
            self.damp.fill_(float(np.interp(k / max(settle_frames - 1, 1), [0, 0.6, 1], [0.97, 0.985, 0.995])))
            for _ in range(self.S_):
                wp.capture_launch(self.graph)
            if k % 10 == 9 or k == settle_frames - 1:
                speed.append(round(float(np.percentile(np.linalg.norm(self.v.numpy(), axis=1), 99)), 4))
        self.damp.fill_(1.0)
        wp.synchronize_device(self.dev)
        t1 = time.time()
        out = [self.x.numpy().copy()]
        for _ in range(1, FRAMES):
            for _ in range(self.S_):
                wp.capture_launch(self.adv)
                wp.capture_launch(self.graph)
            out.append(self.x.numpy().copy())
        t2 = time.time()
        return np.stack(out), dict(settle_sec=round(t1 - t0, 3), motion_sec=round(t2 - t1, 3), settle_speed_p99_m_s=speed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--garment", required=True)
    ap.add_argument("--substeps", type=int, default=64)
    ap.add_argument("--iterations", type=int, default=24)
    ap.add_argument("--settle-frames", type=int, default=30)
    for k in ("bend", "stretch", "density", "friction", "drag"):
        ap.add_argument(f"--{k}", type=float)
    ap.add_argument("--fresh-kernels", action="store_true", help="compile into an empty kernel cache, so cold_start is honest")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    if a.fresh_kernels:
        import shutil
        c = os.path.abspath("tmp/warp_cold_cache")
        shutil.rmtree(c, ignore_errors=True)
        wp.config.kernel_cache_dir = c
    wp.config.quiet = True
    wp.init()
    dev = wp.get_device("cuda:0")
    m = Motion()
    d = f"{p25.WORK}/{a.garment}"
    cl = Cloth(a.garment, m, a, dev)
    X, t = cl.run(a.settle_frames)
    cold = time.time() - T0
    warm = None
    if not a.once:
        t1 = time.time()
        X2, t = cl.run(a.settle_frames)
        warm = time.time() - t1
        rep = float(np.linalg.norm(X2 - X, axis=2).max() * 1000)
    assert np.isfinite(X).all(), "simulation diverged"
    z = np.load(f"{d}/prepared.npz")
    v, f, comp = z["v"], z["f"], z["comp"]
    # display mesh: the cloth itself (Track C) or bound to the simulation mesh (Track B); parts ride on the cloth
    vn = p25.vertex_normals(v, f)
    emb = p25.Embedding(v, vn, z["sv"], z["sf"])
    D = np.stack([emb(x) for x in X])
    parts = [k for k in range(1, comp.max() + 1)]
    for k in parts:  # buttons are rigid
        i = np.flatnonzero(comp == k)
        if len(i) <= 130 and np.ptp(v[i], axis=0).max() < 0.035:
            c = v[i].mean(0)
            near = np.argsort(np.linalg.norm(z["sv"] - c, axis=1))[:14]
            for q in range(FRAMES):
                R, tr = p25.rigid_fit(z["sv"][near], X[q][near])
                D[q][i] = v[i] @ R.T + tr
    # parts inside the cloth (vent underlay) and the denser display mesh: lift whatever ends up within 1.2 mm of the skin
    q = m.quads[m.ext[m.quads].all(1)]
    tri = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    lifted = 0
    for k in range(FRAMES):
        surf = p25.Surface(m.skin(m.fk(float(k))), tri)
        for _ in range(2):
            g, o, *_ = surf.gap(D[k])
            bad = g < 0.0012
            D[k][bad] += o[bad] * (0.0012 - g[bad])[:, None]
            lifted = max(lifted, int(bad.sum()))
    e, _ = p25.edges(z["sf"])
    l0 = np.linalg.norm(z["sv"][e[:, 0]] - z["sv"][e[:, 1]], axis=1)
    strain = np.stack([np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1) / l0 - 1 for x in X])
    np.save(f"{d}/warp_sim.npy", X.astype(np.float32))
    np.save(f"{d}/warp_display.npy", D.astype(np.float32))
    st = dict(garment=a.garment, warp=wp.config.version, device=dev.name, substeps_per_frame=a.substeps, iterations=a.iterations, settle_frames=a.settle_frames,
              fabric=cl.fab, sim_vertices=cl.n, sim_triangles=len(z["sf"]), pinned=cl.npin, stretch_constraints=cl.nstretch, stretch_colours=len(cl.ec) - 1,
              bending_constraints=cl.nbend, bending_colours=len(cl.bc) - 1, cold_start_sec=round(cold, 3), warm_infer_sec=None if warm is None else round(warm, 3),
              warm_settle_sec=t["settle_sec"], warm_sim_sec_total=t["motion_sec"], warm_sim_ms_per_frame=round(t["motion_sec"] / (FRAMES - 1) * 1000, 2),
              settle_speed_p99_m_s=t["settle_speed_p99_m_s"], rerun_difference_max_mm=None if warm is None else round(rep, 4),
              edge_strain_pct_p50_p95_p99_max=[round(float(x) * 100, 2) for x in np.percentile(strain, [50, 95, 99, 100])],
              edge_strain_pct_p99_worst_frame=round(float(np.percentile(strain, 99, axis=1).max()) * 100, 2), display_vertices_lifted_max=lifted,
              embed_distance_max_mm=round(float(emb.distance[comp == 0].max() * 1000), 3))
    with open(f"{d}/warp_stats.json", "w") as fh:
        json.dump(st, fh, indent=1)
    if os.environ.get("GARMENT_STATS_JSON"):
        with open(os.environ["GARMENT_STATS_JSON"], "w") as fh:
            json.dump(st, fh)
    print(json.dumps(st), flush=True)


if __name__ == "__main__":
    main()
