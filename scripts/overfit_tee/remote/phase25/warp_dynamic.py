#!/usr/bin/env python3
"""Physics 2: the settled tee on the moving GNM body, GPU XPBD in NVIDIA Warp (warp-lang, Apache-2.0; warp.sim is not used).

  warp_dynamic.py --staged <dir> --out <dir> [--once] [--control]

Same cloth as the static drape (flat pattern lengths, jersey bending, stiffer print). New here: the collider is skinned on the
GPU from the continuous motion every substep, friction works against the moving skin, nothing is pinned or mirrored.
Runs twice: cold (empty kernel cache, process start included) and warm. --control: same run with a body that stands still.
Writes warp_dense.npy (24, 41326, 3), warp_web.npy (24, web grid, 3), warp_stats.json.
"""
import time

T0 = time.time()
import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import warp as wp  # noqa: E402

from motion import FPS, FRAMES, Motion  # noqa: E402
from tee_state import GB, State, cloth, fi, pt  # noqa: E402

DAMP = 6.0        # 1/s, on top of air drag
PRINT = 60.0      # bending factor of the printed cloth (static drape: 8): with 8, folds of the fast twist swallow letters
DRAG = 5.0        # 1/s, air drag across the cloth (static drape: 2)
VMAX = 12.0       # m/s
FAR = 0.012       # m, no real penetration is deeper; checked with winding numbers in check_inside.py
CLEAR = 0.0025    # m, both cloth faces, after the simulation


@wp.kernel
def skin(step: wp.array(dtype=int), T: wp.array2d(dtype=wp.mat44), rest: wp.array(dtype=wp.vec3), J: wp.array2d(dtype=int), W: wp.array2d(dtype=float),
         out: wp.array(dtype=wp.vec3), prev: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    p = wp.vec3(0.0, 0.0, 0.0)
    for k in range(W.shape[1]):
        p = p + W[i, k] * wp.transform_point(T[step[0], J[i, k]], rest[i])
    prev[i] = out[i]
    out[i] = p


@wp.kernel
def moved(mesh: wp.uint64, prev: wp.array(dtype=wp.vec3), x: wp.array(dtype=wp.vec3), cd: wp.array(dtype=wp.vec3)):
    """Displacement of the skin below every cloth vertex in this substep."""
    i = wp.tid()
    cd[i] = wp.vec3(0.0, 0.0, 0.0)
    q = wp.mesh_query_point_sign_normal(mesh, x[i], 0.08)
    if q.result:
        m = wp.mesh_get(mesh)
        a, b, c = m.indices[3 * q.face], m.indices[3 * q.face + 1], m.indices[3 * q.face + 2]
        cd[i] = wp.mesh_eval_position(mesh, q.face, q.u, q.v) - (prev[a] * q.u + prev[b] * q.v + prev[c] * (1.0 - q.u - q.v))


@wp.kernel
def contact_solve(x: wp.array(dtype=wp.vec3), x0: wp.array(dtype=wp.vec3), cp: wp.array(dtype=wp.vec3), cn: wp.array(dtype=wp.vec3), cd: wp.array(dtype=wp.vec3), ch: wp.array(dtype=float), mu: wp.array(dtype=float)):
    i = wp.tid()
    g = wp.dot(x[i] - cp[i], cn[i])
    c = g - ch[i]
    if c >= 0.0 or ch[i] < -1.0 or g < -FAR:      # g < -FAR: wrong sign of the query, see signed_gap
        return
    c = wp.max(c, -0.008)
    p = x[i] - c * cn[i]
    t = p - x0[i] - cd[i]
    t = t - wp.dot(t, cn[i]) * cn[i]
    l = wp.length(t)
    if l > 1.0e-9:
        p = p - t * wp.min(1.0, mu[i] * (-c) / l)
    x[i] = p


@wp.kernel
def signed_gap(mesh: wp.uint64, p: wp.array(dtype=wp.vec3), gap: wp.array(dtype=float), away: wp.array(dtype=wp.vec3)):
    """finish.signed_gap with a guard: near the armpit crease the face-normal sign is wrong for a few points 20-60 mm outside the skin,
    which pulled single vertices through the cloth (edges at +1200 %). Contact keeps cloth from being FAR deep, so such a sign is an error."""
    i = wp.tid()
    gap[i] = 1.0
    q = wp.mesh_query_point_sign_normal(mesh, p[i], 0.06)
    if q.result:
        d = p[i] - wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        l = wp.length(d)
        s = q.sign
        if l > FAR:
            s = 1.0
        gap[i] = l * s
        away[i] = wp.mesh_eval_face_normal(mesh, q.face)
        if l > 2.0e-4:
            away[i] = d / l * s


fi.signed_gap = signed_gap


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


class Moving(cloth.Tee):
    def __init__(self, st, m, dev, substeps, iterations, control=False, fabric=None, damp=DAMP, print_factor=PRINT):
        self.st, self.m = st, m
        pad, grip = st.zones(m.v0)
        super().__init__(st.P1, cloth.Body(m.v0, m.skin_quads, dev, pad, grip), dev, fabric, substeps, iterations, 1 + (st.stiffer - 1) / 7 * (print_factor - 1))
        top = np.argsort(-m.W, 1)[:, :4]                                    # GNM uses at most 4 joints per vertex: nothing is cut
        self.bJ = wp.array(top.astype(np.int32), dtype=int, ndim=2, device=dev)
        self.bW = wp.array(np.take_along_axis(m.W, top, 1).astype(np.float32), dtype=float, ndim=2, device=dev)
        V = lambda q: wp.array(np.asarray(q, np.float32), dtype=wp.vec3, device=dev)
        self.b0, self.bprev, self.cd, self.b = V(m.v0), V(m.v0), V(np.zeros((self.n, 3))), self.body.mesh.points
        self.last = (FRAMES - 1) * substeps
        T = np.stack([m.fk(0.0 if control else k / substeps) for k in range(self.last + 1)])
        self.Tm, self.step = wp.array(T.astype(np.float32), dtype=wp.mat44, ndim=2, device=dev), wp.zeros(1, dtype=int, device=dev)
        self.par.assign(np.array([np.exp(-damp * self.dt), cloth.CONTACT, 1.0, self.fab["friction"]], np.float32))

    def pose(self):
        wp.launch(skin, len(self.b0), [self.step, self.Tm, self.b0, self.bJ, self.bW], [self.b, self.bprev], device=self.dev)
        self.body.mesh.refit()

    def substep(self):
        L, d, n, k = wp.launch, self.dev, self.n, cloth
        L(advance, 1, [self.step, self.last], device=d)
        self.pose()
        self.nrm.zero_()
        L(k.face_n, len(self.f), [self.f, self.x], [self.nrm], device=d)
        L(k.unit_n, n, [self.nrm], device=d)
        L(k.predict, n, [self.x, self.v, self.x0, self.nrm, self.par, self.fab["drag"], self.dt], device=d)
        self.grid.build(self.x, k.SELF_R)
        L(k.self_contact, n, [self.grid.id, self.x, self.rest, self.w, k.SELF_R], [self.dx], device=d)
        L(k.add, n, [self.x, self.dx], device=d)
        self.LE.zero_(), self.LB.zero_()

        def con():
            L(k.contacts, n, [self.body.mesh.id, self.x, self.body.pad, self.body.grip, self.par], [self.cp, self.cn, self.ch, self.mu], device=d)
            L(moved, n, [self.body.mesh.id, self.bprev, self.x], [self.cd], device=d)
        touch = lambda: L(contact_solve, n, [self.x, self.x0, self.cp, self.cn, self.cd, self.ch, self.mu], device=d)
        half = max(1, self.it // 2)
        for i in range(self.it):
            if i % half == 0:
                con()
            for a, b in zip(self.bc[:-1], self.bc[1:]):
                L(k.bend, int(b - a), [int(a), self.S, self.AB, self.LB, self.x, self.w, self.dt], device=d)
            for a, b in zip(self.ec[:-1], self.ec[1:]):
                L(k.stretch, int(b - a), [int(a), self.E, self.R, self.AE, self.LE, self.x, self.w, self.dt], device=d)
            touch()
        con()
        touch()
        L(velocity, n, [self.x, self.x0, self.v, self.dt, VMAX], device=d)

    def simulate(self):
        if self.graph is None:
            with wp.ScopedCapture(device=self.dev) as c:
                self.substep()
            self.graph = c.graph
        for q in (self.x, self.x0, self.rest):
            q.assign(self.st.X.astype(np.float32))
        self.v.zero_(), self.step.zero_()
        self.pose(), self.pose()
        wp.synchronize_device(self.dev)
        t, out = time.time(), [self.x.numpy().copy()]
        for _ in range(1, FRAMES):
            for _ in range(self.sub):
                wp.capture_launch(self.graph)
            out.append(self.x.numpy().copy())
        sec = time.time() - t
        X = np.stack(out).astype(float)
        if not np.isfinite(X).all():
            raise SystemExit("simulation diverged")
        return X, sec

    def finish(self, X):
        """Both cloth faces clear of the posed skin, on the dense mesh and on the web grid (larger faces cut corners)."""
        t, D, W, info = time.time(), [], [], []
        for k in range(FRAMES):
            self.step.assign(np.array([k * self.sub], np.int32))
            self.pose()
            x, i = fi.clear_skin(X[k], self.T, self.body, self.dev, CLEAR, k=3, normals=pt.vertex_normals(X[k], self.T))
            w = x[self.st.sub]
            w, j = fi.clear_skin(w, self.st.T0, self.body, self.dev, CLEAR, k=6, normals=pt.vertex_normals(w, self.st.T0))
            D.append(x), W.append(w)
            info.append(dict(frame=k, dense_moved_max_mm=round(float(np.linalg.norm(x - X[k], axis=1).max() * 1000), 2), dense_moved_vertices=int((np.linalg.norm(x - X[k], axis=1) > 1e-4).sum()),
                             web_moved_max_mm=round(float(np.linalg.norm(w - x[self.st.sub], axis=1).max() * 1000), 2), dense=i, web=j))
        return np.stack(D), np.stack(W), info, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--staged", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--substeps", type=int, default=64)
    ap.add_argument("--iterations", type=int, default=24)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--damp", type=float, default=DAMP)
    ap.add_argument("--print-factor", type=float, default=PRINT)
    ap.add_argument("--stretch", type=float)
    ap.add_argument("--drag", type=float, default=DRAG)
    ap.add_argument("--tag")
    a = ap.parse_args()
    kernels = f"{GB}/tmp/phase25_kernels_{os.getpid()}"
    wp.config.kernel_cache_dir, wp.config.quiet = kernels, True
    os.makedirs(a.out, exist_ok=True)
    try:
        wp.init()
        dev = wp.get_device("cuda:0")
        st, m = State(a.staged), Motion()
        s = Moving(st, m, dev, a.substeps, a.iterations, a.control, {k: getattr(a, k) for k in ("stretch", "drag") if getattr(a, k)}, a.damp, a.print_factor)
        X, sec = s.simulate()
        D, W, info, fin = s.finish(X)
        cold, warm, rerun, cold_sim = time.time() - T0, None, None, sec
        if not a.once:
            t = time.time()
            X2, sec = s.simulate()
            D, W, info, fin = s.finish(X2)
            warm = time.time() - t
            d = np.linalg.norm(X2 - X, axis=2) * 1000
            rerun = {"p50": round(float(np.median(d)), 3), "p99": round(float(np.percentile(d, 99)), 2), "max": round(float(d.max()), 2)}
            X = X2
    finally:
        shutil.rmtree(kernels, ignore_errors=True)
    F = st.P1["ids"]["front"]
    r = dict(warp=wp.config.version, device=dev.name, substeps=a.substeps, iterations=a.iterations, fabric=s.fab, extra_damping_per_s=a.damp, print_bending_factor=a.print_factor, contact_offset_mm=cloth.CONTACT * 1000, control_without_motion=a.control,
             vertices=s.n, triangles=len(s.T), stretch_constraints=len(s.e), bending_constraints=int(s.bc[-1]), pinned_vertices=0,
             cold_start_sec=round(cold, 3), cold_sim_24f_sec=round(cold_sim, 3), warm_total_sec=None if warm is None else round(warm, 3), warm_sim_24f_sec=round(sec, 3), warm_sim_ms_per_frame=round(sec / (FRAMES - 1) * 1000, 1), warm_clearance_and_web_sec=round(fin, 3),
             timing_scope="warm_sim_24f_sec: 23 simulated frame intervals (F00 is the settled start). Body joint matrices are precomputed input; cold_start includes them, imports, kernel compilation, simulation and clearance.",
             **st.strain_report(D),
             rerun_difference_mm=rerun, clearance=info, drop_shoulder_drift_mm=[[round(float(np.linalg.norm(x[F[-1, c]] - X[0][F[-1, c]]) * 1000), 1) for c in (-1, 0)] for x in (X[7], X[23])],
             loaded_modules=sorted({x.split(".")[0] for x in sys.modules if not x.startswith("_")}))
    n = a.tag or ("control" if a.control else "warp")
    np.save(f"{a.out}/{n}_dense.npy", D.astype(np.float32)), np.save(f"{a.out}/{n}_web.npy", W.astype(np.float32)), np.save(f"{a.out}/{n}_raw.npy", X.astype(np.float32))
    with open(f"{a.out}/{n}_stats.json", "w") as f:
        json.dump(r, f, indent=1)
    if os.environ.get("TEE_STATS_JSON"):
        with open(os.environ["TEE_STATS_JSON"], "w") as f:
            json.dump({"cold_start_sec": r["cold_start_sec"], "warm_infer_sec": r["warm_sim_24f_sec"]}, f)
    print(json.dumps({k: v for k, v in r.items() if k not in ("clearance", "loaded_modules", "fabric", "timing_scope")}))
    print("moved vertices dense", [i["dense_moved_vertices"] for i in info])
    print("moved mm dense", [i["dense_moved_max_mm"] for i in info], "web", [i["web_moved_max_mm"] for i in info], "min after", min(i["web"]["min_after_mm"] for i in info), min(i["dense"]["min_after_mm"] for i in info))


if __name__ == "__main__":
    main()
